"""Tests for the Universal External Asset Import & Geo-Pinned Replacement subsystem."""

from __future__ import annotations

import json
import math
import struct
import sys
import types
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon

from ivanovo2beam.assets import (
    ArtifactCache,
    AssetIntegrityError,
    AssetProvenanceRecord,
    ExternalAssetEntry,
    LODLevelSpec,
    RedistributionGateError,
    add_foundation_skirt,
    augment_attribution_manifest,
    build_ac_export_spec,
    build_collision_proxy,
    build_lod_tiers,
    compute_obb_2d,
    compute_suppression_plan,
    consolidate_submeshes,
    cook_texture,
    dsf_heading_deg_to_beamng_yaw_rad,
    evaluate_license_gate,
    export_external_assets,
    filter_suppressed_buildings,
    load_asset_manifest,
    load_nvx2,
    mip_dimensions,
    next_mip_rgba,
    parse_asset_manifest,
    parse_ccd_n2,
    parse_collada_dae,
    parse_dsf_placements,
    parse_xplane_obj8,
    sha256_file,
    transform_positions_y_up_to_z_up,
    transform_positions_z_up_to_y_up,
    verify_source_sha256,
    write_asset_dae,
)
from ivanovo2beam.assets.texture_cook import (
    DXGI_FORMAT_BC7_UNORM,
    DXGI_FORMAT_R8G8B8A8_UNORM,
    decode_image_rgba,
    encode_png_rgba,
)
from ivanovo2beam.buildings.footprints import BuildingFootprint
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "assets"
UUBI_ROOT = Path(r"E:\SteamLibrary\steamapps\common\X-Plane 12\Custom Scenery\UUBI_Ivanovo")
COLLADA_NS = "{http://www.collada.org/2005/11/COLLADASchema}"
BBOX = BBox(west=39.0, south=56.1, east=43.2, north=57.8)


@pytest.fixture(scope="module")
def projection():
    return make_projection(BBOX, origin_lon=40.97393, origin_lat=56.99987)


def _flat_or_sloped_build(*, slope_x: float = 0.0, base_z: float = 120.0):
    grid = np.zeros((32, 32), dtype=np.float64)
    origin_x, origin_y, cell = -1000.0, -1000.0, 100.0
    for r in range(32):
        for c in range(32):
            wx = origin_x + c * cell
            grid[r, c] = base_z + slope_x * wx
    return SimpleNamespace(elevations=grid, origin_x=origin_x, origin_y=origin_y, cell_size_m=cell)


def _write_synthetic_nvx2(path: Path, *, stride_bytes: int = 2) -> None:
    """Create a valid 2XVN binary NVX2 mesh (Y-up, position+normal+uv0)."""
    # vertex_components = position(1) | normal(2) | uv0(4) = 0x7, width = 8 floats
    verts = np.array(
        [
            [-1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            [1.0, 2.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            [-1.0, 2.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        ],
        dtype="<f4",
    )
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype="<u2" if stride_bytes == 2 else "<u4")
    header = struct.pack("<4s6i", b"2XVN", 1, 4, 8, 2, 0, 0x7)
    group = struct.pack("<6i", 0, 4, 0, 2, 0, 0)
    path.write_bytes(header + group + verts.tobytes() + tris.tobytes())


class TestTransformsAndGeometry:
    def test_det_plus_one_roundtrip(self) -> None:
        pts_yup = np.array([[3.0, 5.0, -2.0], [-1.5, 0.0, 4.25]], dtype=np.float64)
        pts_zup = transform_positions_y_up_to_z_up(pts_yup)
        assert np.allclose(pts_zup, [[3.0, 2.0, 5.0], [-1.5, -4.25, 0.0]])
        back_yup = transform_positions_z_up_to_y_up(pts_zup)
        assert np.allclose(back_yup, pts_yup)

    def test_dsf_heading_conversion(self) -> None:
        assert dsf_heading_deg_to_beamng_yaw_rad(0.0) == pytest.approx(0.0)
        assert dsf_heading_deg_to_beamng_yaw_rad(90.0) == pytest.approx(-math.pi / 2.0)

    def test_yaw_to_rot_matrix_beamng_row_vector_convention(self) -> None:
        from ivanovo2beam.assets.ir import yaw_to_rot_matrix

        # BeamNG applies rotationMatrix via row-vector multiplication: v_world = v_local * M.
        # Local +X = (1, 0, 0) -> (M[0], M[1]), local -Y = (0, -1, 0) -> (-M[3], -M[4]).
        for deg in (0.0, 35.0, 90.0, -90.0, 135.0, -135.0, 180.0):
            yaw = math.radians(deg)
            m = yaw_to_rot_matrix(yaw)
            assert m == pytest.approx(
                [math.cos(yaw), math.sin(yaw), 0.0, -math.sin(yaw), math.cos(yaw), 0.0, 0.0, 0.0, 1.0],
                abs=1e-5,
            )
            # Row-vector rotation of local +X = (cos(yaw), sin(yaw))
            assert math.atan2(m[1], m[0]) == pytest.approx(math.atan2(math.sin(yaw), math.cos(yaw)), abs=1e-5)
            # Row-vector rotation of local -Y = (sin(yaw), -cos(yaw))
            assert (-m[3], -m[4]) == pytest.approx((math.sin(yaw), -math.cos(yaw)), abs=1e-5)

    def test_watertight_colmesh_proxy_hull_and_boxes(self) -> None:
        ir = parse_xplane_obj8(FIXTURES_DIR / "pilot_pavilion.obj", asset_id="pav")
        hull = build_collision_proxy(ir, mode="proxy_hull", max_triangles=64)
        assert 4 <= hull.triangle_count <= 64
        sub = hull.submeshes[0]

        # Check closed 2-manifold: every undirected edge appears twice with opposite orientation
        edge_dirs: Counter[tuple[int, int]] = Counter()
        for a, b, c in sub.indices:
            edge_dirs[(int(a), int(b))] += 1
            edge_dirs[(int(b), int(c))] += 1
            edge_dirs[(int(c), int(a))] += 1
        assert all(cnt == 1 for cnt in edge_dirs.values())
        for (u, v) in edge_dirs:
            assert edge_dirs[(v, u)] == 1

        # Outward normal check against centroid
        center = sub.positions.mean(axis=0)
        for a, b, c in sub.indices:
            va, vb, vc = sub.positions[a], sub.positions[b], sub.positions[c]
            fn = np.cross(vb - va, vc - va)
            assert float(np.dot(fn, va - center)) > 0.0

        boxes = build_collision_proxy(ir, mode="proxy_boxes", max_triangles=64)
        assert 12 <= boxes.triangle_count <= 64

    def test_lod_tiers_decimate_and_collada_schema(self, tmp_path: Path) -> None:
        ir = parse_xplane_obj8(FIXTURES_DIR / "pilot_pavilion.obj", asset_id="pav")
        raw_tris = ir.total_visual_triangles
        assert len(ir.submeshes) >= 2
        ir.submeshes = consolidate_submeshes(ir.submeshes)
        assert len(ir.submeshes) == 1  # consolidated multiple TRIS runs into 1 draw call

        tiers = build_lod_tiers(
            ir,
            [
                LODLevelSpec("lod0", 120, 1.0),
                LODLevelSpec("lod1", 35, 0.35),
                LODLevelSpec("lod2", 8, 0.08),
            ],
        )
        assert len(tiers) == 3
        assert tiers[0].triangle_count == raw_tris
        assert tiers[1].triangle_count < tiers[0].triangle_count
        assert tiers[2].triangle_count <= 24

        build_collision_proxy(ir, mode="proxy_hull", max_triangles=64)
        add_foundation_skirt(ir, 3.0)
        assert ir.bounds_min[2] <= -2.9

        dae_path = tmp_path / "pav.dae"
        write_asset_dae(ir, dae_path, nulldetail_px=4)
        root = ET.parse(dae_path).getroot()
        assert root.findtext(f"{COLLADA_NS}asset/{COLLADA_NS}up_axis") == "Z_UP"
        # Torque3D rejects <accessor size="...">
        for acc in root.findall(f".//{COLLADA_NS}accessor"):
            assert "size" not in acc.attrib
        node_names = {n.attrib.get("name") for n in root.findall(f".//{COLLADA_NS}node")}
        assert {"base00", "start01", "detail_pav_120", "detail_pav_35", "detail_pav_8", "Colmesh-1", "collision-1", "nulldetail4"}.issubset(node_names)
        bvi = root.find(f".//{COLLADA_NS}bind_vertex_input")
        assert bvi is not None and bvi.attrib.get("semantic") == "CHANNEL1"


class TestFormatImporters:
    def test_xplane_obj8_and_dsf_parser(self) -> None:
        ir = parse_xplane_obj8(FIXTURES_DIR / "pilot_pavilion.obj", asset_id="pav")
        assert ir.up_axis_source == "Y_UP"
        assert ir.total_visual_triangles > 80
        assert len(ir.collision_submeshes) == 1  # ATTR_draw_disable block extracted
        mat = next(iter(ir.materials.values()))
        assert mat.albedo_path is not None and mat.albedo_path.name == "pilot_pavilion.png"
        assert mat.lit_emissive_path is not None and mat.lit_emissive_path.name == "pilot_pavilion_LIT.png"

        placements = parse_dsf_placements(FIXTURES_DIR / "pilot_dsf.txt")
        assert len(placements) == 3
        assert placements[0].resource_path == "pilot_pavilion.obj"
        assert placements[1].heading_cw_deg == pytest.approx(135.0)

    def test_collada_importer_yup_polylist(self) -> None:
        ir = parse_collada_dae(FIXTURES_DIR / "pilot_kiosk.dae", asset_id="kiosk")
        assert ir.up_axis_source == "Y_UP"
        assert ir.total_visual_triangles == 12
        # Y-up [0, 3] became Z-up [0, 3]
        assert ir.bounds_min[2] == pytest.approx(0.0, abs=1e-6)
        assert ir.bounds_max[2] == pytest.approx(3.0, abs=1e-6)
        mat = next(iter(ir.materials.values()))
        assert mat.albedo_path is not None and mat.albedo_path.name == "pilot_kiosk.png"

    @pytest.mark.parametrize("stride_bytes", [2, 4])
    def test_ccd_nvx2_and_n2_clean_room(self, tmp_path: Path, stride_bytes: int) -> None:
        nvx_path = tmp_path / "export" / "meshes" / "prop.nvx2"
        nvx_path.parent.mkdir(parents=True)
        _write_synthetic_nvx2(nvx_path, stride_bytes=stride_bytes)

        nvx = load_nvx2(nvx_path)
        assert nvx.triangles.shape == (2, 3)

        tex_path = tmp_path / "export" / "texturesdds" / "sign.dds"
        tex_path.parent.mkdir(parents=True)
        tex_path.write_bytes(b"DDS " + b"\x00" * 124)

        n2_path = tmp_path / "export" / "gfxlib" / "prop.n2"
        n2_path.parent.mkdir(parents=True)
        n2_path.write_text(
            "\n".join(
                [
                    "# $parser:ntclserver$",
                    "new ntransformnode root_xform",
                    "  .setposition 1.0 2.0 3.0",
                    "  new nshapenode mesh0",
                    '    .setmesh "home:export/meshes/prop.nvx2"',
                    "    .setgroupindex 0",
                    '    .setshader "SolidLuminescent"',
                    '    .settexture "DiffMap0" "textures:sign.dds"',
                    "  sel ..",
                    "sel ..",
                ]
            ),
            encoding="utf-8",
        )
        ir = parse_ccd_n2(n2_path, asset_id="ccd_prop", ccd_root=tmp_path / "export")
        assert ir.total_visual_triangles == 2
        # Top-origin DX UV v=1.0 flipped to OpenGL bottom-origin v=0.0
        uvs = ir.submeshes[0].uvs
        assert float(uvs[:, 1].min()) == pytest.approx(0.0)
        assert float(uvs[:, 1].max()) == pytest.approx(1.0)
        # Y-up offset (1, 2, 3) -> Z-up (1, -3, 2); vertex z=+1 -> Z-up y=-1 -> total y=-4
        assert ir.bounds_min[1] == pytest.approx(-4.0, abs=1e-5)
        mat = next(iter(ir.materials.values()))
        assert mat.albedo_path == tex_path.resolve()
        assert mat.emissive_factor == (1.0, 1.0, 1.0)


class TestTextureCookAndCache:
    def test_mip_chain_and_normal_renormalization(self) -> None:
        assert mip_dimensions(8, 4) == [(8, 4), (4, 2), (2, 1), (1, 1)]
        # Diagonal opposing-ish normals still produce unit length on mip downsample
        norm_img = np.zeros((4, 4, 4), dtype=np.uint8)
        norm_img[..., 0] = 180
        norm_img[..., 1] = 128
        norm_img[..., 2] = 230
        norm_img[..., 3] = 255
        mip = next_mip_rgba(norm_img, normal=True)
        assert mip.shape == (2, 2, 4)
        vec = mip[0, 0, :3].astype(np.float64) * (2.0 / 255.0) - 1.0
        assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=0.03)

    def test_rgba8_dds_fallback_and_artifact_cache(self, tmp_path: Path) -> None:
        src = FIXTURES_DIR / "pilot_pavilion.png"
        decoded = decode_image_rgba(src)
        assert decoded.shape == (16, 16, 4)

        cache = ArtifactCache(tmp_path / "cache")
        out_dir = tmp_path / "out"
        res1 = cook_texture(src, out_dir, cook_bc7_dds=True, fallback="rgba8_dds", cache=cache)
        assert res1.output_path.suffix == ".dds"
        assert res1.mip_count == 5  # 16 -> 8 -> 4 -> 2 -> 1
        assert not res1.reused_from_cache
        blob = res1.output_path.read_bytes()
        assert blob[:4] == b"DDS "
        dxgi_fmt = struct.unpack_from("<I", blob, 128)[0]
        assert dxgi_fmt == DXGI_FORMAT_R8G8B8A8_UNORM

        # Second call hits SHA-256 ArtifactCache
        res2 = cook_texture(src, out_dir, cook_bc7_dds=True, fallback="rgba8_dds", cache=cache)
        assert res2.reused_from_cache
        assert cache.stats["artifact_cache_hits"] == 1

    def test_bc7_dds_cooking_with_ispc_texcomp(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_mod = types.ModuleType("ispc_texcomp")

        class _Settings:
            @staticmethod
            def from_profile(name: str):
                return {"profile": name}

        class _RGBASurface:
            def __init__(self, data: bytes, width: int, height: int, stride: int) -> None:
                self.data = data
                self.width = width
                self.height = height
                self.stride = stride

        def _compress(surface: _RGBASurface, _settings: object) -> bytes:
            blocks = ((surface.width + 3) // 4) * ((surface.height + 3) // 4)
            return b"\xab" * (blocks * 16)

        fake_mod.BC7EncSettings = _Settings  # type: ignore[attr-defined]
        fake_mod.RGBASurface = _RGBASurface  # type: ignore[attr-defined]
        fake_mod.compress_blocks_bc7 = _compress  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "ispc_texcomp", fake_mod)

        png_path = tmp_path / "tex.png"
        png_path.write_bytes(encode_png_rgba(np.full((8, 8, 4), 200, dtype=np.uint8)))
        res = cook_texture(png_path, tmp_path / "out", cook_bc7_dds=True)
        assert res.codec == "bc7_ispc"
        assert res.mip_count == 4
        blob = res.output_path.read_bytes()
        assert struct.unpack_from("<I", blob, 128)[0] == DXGI_FORMAT_BC7_UNORM


class TestGeoPinnedManifestSuppressionAndProvenance:
    def test_standalone_cc0_pilot_end_to_end(self, tmp_path: Path, projection) -> None:
        manifest = load_asset_manifest(FIXTURES_DIR / "pilot_manifest.yaml")
        build = _flat_or_sloped_build(slope_x=0.05, base_z=120.0)

        # Target footprint rotated 35 deg CCW so auto_osm_obb yaw alignment is exercised
        wx, wy = projection.geo_to_world(40.973930, 56.999870)
        ang = math.radians(35.0)
        c, s = math.cos(ang), math.sin(ang)
        local_rect = [(-12, -5), (12, -5), (12, 5), (-12, 5), (-12, -5)]
        rot_ring = np.array(
            [[wx + x * c - y * s, wy + x * s + y * c] for x, y in local_rect],
            dtype=np.float64,
        )
        # Adjacent building inside suppression radius & relation building
        other_ring = np.array(
            [
                [wx + 180.0, wy + 180.0],
                [wx + 190.0, wy + 180.0],
                [wx + 190.0, wy + 190.0],
                [wx + 180.0, wy + 190.0],
                [wx + 180.0, wy + 180.0],
            ],
            dtype=np.float64,
        )
        footprints = [
            BuildingFootprint(
                osm_id=1001,
                ring=rot_ring,
                klass="commercial",
                height_m=7.0,
                levels=2.0,
                name="Target Pavilion",
                area_m2=240.0,
                height_source="levels",
            ),
            BuildingFootprint(
                osm_id=2002,
                ring=other_ring,
                klass="house",
                height_m=4.0,
                levels=1.0,
                name="Untouched House",
                area_m2=100.0,
                height_source="default",
            ),
        ]

        plan = compute_suppression_plan(manifest, projection, footprints=footprints)
        assert 1001 in plan.osm_ids
        kept, suppressed_count = filter_suppressed_buildings(
            footprints, plan.osm_ids, plan.polygons
        )
        assert suppressed_count == 1
        assert [b.osm_id for b in kept] == [2002]

        level_dir = tmp_path / "level"
        objs, stats = export_external_assets(
            manifest,
            build,
            level_id="pilot_test",
            level_dir=level_dir,
            projection=projection,
            footprints=footprints,
            cache_dir=tmp_path / "cache",
        )
        assert stats.redistributable is True
        # pavilion (geo_pinned) + kiosk (geo_pinned) + 1 non-overlapping DSF pavilion (1 duplicate suppressed!)
        assert stats.placements_emitted == 3
        assert stats.duplicates_suppressed == 1
        assert len(objs) == 3

        pav_obj = next(o for o in objs if o["name"] == "pilot_pavilion")
        assert pav_obj["collisionType"] == "Collision Mesh"
        assert pav_obj["meshCulling"] is True
        # Verify rotation matrix matches ~35 deg CCW alignment under BeamNG row-vector convention (v * M)
        rot_m = pav_obj["rotationMatrix"]
        placed_yaw = math.atan2(rot_m[1], rot_m[0])
        assert abs(math.sin(placed_yaw - ang)) < 0.05

        # Verify day + _LIT emissive material in main.materials.json v1.5
        mat_json = json.loads(
            (level_dir / "art" / "shapes" / "external" / "pilot_pavilion" / "main.materials.json").read_text(
                encoding="utf-8"
            )
        )
        mat_def = next(iter(mat_json.values()))
        assert mat_def["version"] == 1.5
        stage0 = mat_def["Stages"][0]
        assert "baseColorMap" in stage0
        assert "emissiveMap" in stage0 and "_LIT" in stage0["emissiveMap"]
        assert stage0["glow"] is True

        # Verify Assetto Corsa simulator-neutral adapter
        pav_ir = parse_xplane_obj8(FIXTURES_DIR / "pilot_pavilion.obj", asset_id="pilot_pavilion")
        build_collision_proxy(pav_ir, mode="proxy_hull", max_triangles=64)
        ac_spec = build_ac_export_spec(pav_ir, ac_origin_xy=(wx, wy), world_xy=(wx, wy), world_z=120.0)
        assert ac_spec.collider_nodes[0]["node_name"].startswith("1WALL_")
        assert ac_spec.materials[0]["shader"].startswith("ksPerPixel")

    def test_osm_tag_rule_and_relation_suppression(self, tmp_path: Path, projection) -> None:
        wx, wy = projection.geo_to_world(40.974, 57.000)
        lon, lat = projection.world_to_geo(wx, wy)
        osm = OsmData(nodes={555: (lon, lat)}, node_tags={555: {"highway": "bus_stop"}})
        manifest = parse_asset_manifest(
            {
                "version": 1,
                "sources": {"pilot": str(FIXTURES_DIR)},
                "assets": [
                    {
                        "id": "custom_bus",
                        "source": "${pilot}/pilot_kiosk.dae",
                        "format": "dae",
                        "license": "cc0",
                        "category": "prop",
                        "placement": {
                            "mode": "osm_tag_rule",
                            "osm_selector": {"highway": "bus_stop"},
                        },
                        "replaces": {"osm_ids": ["relation/777"]},
                    }
                ],
            }
        )
        plan = compute_suppression_plan(manifest, projection)
        assert -777 in plan.osm_ids
        assert len(plan.prop_rules) == 1
        objs, stats = export_external_assets(
            manifest,
            _flat_or_sloped_build(),
            level_id="bus_test",
            level_dir=tmp_path / "lvl",
            projection=projection,
            osm_data=osm,
        )
        assert stats.placements_emitted == 1
        assert objs[0]["name"] == "custom_bus_555"

    def test_optional_missing_source_and_fit_footprint_clamp(self, tmp_path: Path, projection) -> None:
        wx, wy = projection.geo_to_world(40.974, 57.000)
        lon, lat = projection.world_to_geo(wx, wy)
        # Stretched 40m x 4m OSM footprint vs 4m x 3m kiosk -> distortion clamped <= 1.35
        ring = np.array(
            [
                [wx - 20.0, wy - 2.0],
                [wx + 20.0, wy - 2.0],
                [wx + 20.0, wy + 2.0],
                [wx - 20.0, wy + 2.0],
                [wx - 20.0, wy - 2.0],
            ],
            dtype=np.float64,
        )
        fp = BuildingFootprint(
            osm_id=9001,
            ring=ring,
            klass="commercial",
            height_m=4.0,
            levels=1.0,
            name="Long Footprint",
            area_m2=160.0,
            height_source="default",
        )
        manifest = parse_asset_manifest(
            {
                "version": 1,
                "sources": {"pilot": str(FIXTURES_DIR)},
                "assets": [
                    {
                        "id": "missing_optional",
                        "source": "${pilot}/does_not_exist.obj",
                        "format": "xplane_obj8",
                        "optional": True,
                        "placement": {"mode": "geo_pinned", "lon": lon, "lat": lat},
                    },
                    {
                        "id": "fitted_kiosk",
                        "source": "${pilot}/pilot_kiosk.dae",
                        "format": "dae",
                        "license": "cc0",
                        "placement": {
                            "mode": "geo_pinned",
                            "lon": lon,
                            "lat": lat,
                            "yaw_deg": "auto_osm_obb",
                            "scale_mode": "fit_footprint_xy",
                            "max_aspect_distortion": 1.35,
                        },
                        "replaces": {"osm_ids": ["way/9001"]},
                    },
                ],
            }
        )
        level_dir = tmp_path / "fit_lvl"
        objs, stats = export_external_assets(
            manifest,
            _flat_or_sloped_build(),
            level_id="fit_test",
            level_dir=level_dir,
            projection=projection,
            footprints=[fp],
        )
        assert stats.assets_skipped_optional == 1
        assert stats.placements_emitted == 1
        assert len(objs) == 1
        # Verify exported DAE bounds did not distort > 1.35x relative to original 4:3 (1.333)
        fitted_ir = parse_collada_dae(
            level_dir / "art" / "shapes" / "external" / "fitted_kiosk" / "fitted_kiosk.dae",
            asset_id="fitted_kiosk",
        )
        dx = fitted_ir.bounds_max[0] - fitted_ir.bounds_min[0]
        dy = fitted_ir.bounds_max[1] - fitted_ir.bounds_min[1]
        assert dx / max(dy, 1e-6) <= (4.0 / 3.0) * 1.36

    def test_provenance_and_redistribution_gate(self, tmp_path: Path) -> None:
        sample = tmp_path / "asset.obj"
        sample.write_text("I\n800\nOBJ\n", encoding="utf-8")
        digest = sha256_file(sample)
        actual, verified = verify_source_sha256(sample, digest)
        assert actual == digest and verified is True

        with pytest.raises(AssetIntegrityError):
            verify_source_sha256(sample, "0" * 64)

        prop_rec = AssetProvenanceRecord(
            id="uubi_terminal",
            source_path=str(sample),
            format="xplane_obj8",
            license="proprietary_local_only",
            redistributable=False,
            actual_sha256=digest,
            placements=1,
        )
        attr: dict = {"schema_version": "1.0", "sources": [], "summary_notice": "OSM + DEM"}
        report = augment_attribution_manifest(attr, [prop_rec], require_redistributable=False)
        assert report.redistributable is False
        assert attr["redistributable"] is False
        assert "LOCAL PLAY ONLY" in attr["summary_notice"]

        with pytest.raises(RedistributionGateError):
            evaluate_license_gate([prop_rec], require_redistributable=True)


@pytest.mark.skipif(
    not (UUBI_ROOT / "objects" / "terminal.obj").is_file(),
    reason="Local X-Plane UUBI_Ivanovo scenery not installed on this machine",
)
def test_p6_pilot_local_uubi_ivanovo_import(tmp_path: Path, projection) -> None:
    """P6 pilot: locally import UUBI terminal, tower & ivcity objects via manifest."""
    manifest = parse_asset_manifest(
        {
            "version": 1,
            "sources": {"uubi": str(UUBI_ROOT)},
            "assets": [
                {
                    "id": "uubi_terminal",
                    "source": "${uubi}/objects/terminal.obj",
                    "format": "xplane_obj8",
                    "license": "proprietary_local_only",
                    "category": "building",
                    "placement": {
                        "mode": "geo_pinned",
                        "lon": 40.94170,
                        "lat": 56.94225,
                        "yaw_deg": 212.0,
                        "anchor": "terrain_max_corner",
                        "foundation_skirt_m": 3.0,
                    },
                    "replaces": {"suppression_radius_m": 65.0},
                    "lod": {
                        "enabled": True,
                        "levels": [
                            {"name": "lod0", "detail_px": 120, "decimate_ratio": 1.0},
                            {"name": "lod1", "detail_px": 35, "decimate_ratio": 0.35},
                            {"name": "lod2", "detail_px": 8, "decimate_ratio": 0.08},
                        ],
                        "null_detail_px": 4,
                    },
                    "collision": {"mode": "proxy_boxes", "max_triangles": 256},
                },
                {
                    "id": "uubi_tower",
                    "source": "${uubi}/objects/tower.obj",
                    "format": "xplane_obj8",
                    "license": "proprietary_local_only",
                    "category": "aeroway",
                    "placement": {"mode": "geo_pinned", "lon": 40.94320, "lat": 56.94290, "yaw_deg": 212.0},
                    "collision": {"mode": "proxy_hull", "max_triangles": 128},
                },
                {
                    "id": "uubi_ivcity_dsf",
                    "source": "${uubi}/Earth nav data/+50+040/+56+040.txt",
                    "format": "dsf",
                    "license": "proprietary_local_only",
                    "category": "landmark",
                    "placement": {
                        "mode": "dsf_import",
                        "dsf_filter_defs": ["*ivcity*"],
                        "foundation_skirt_m": 2.0,
                    },
                    "collision": {"mode": "proxy_hull", "max_triangles": 128},
                },
                {
                    "id": "uubi_ivcity_0085",
                    "source": "${uubi}/objects/ab42f275dd8d664aa44e49c7e7a55ee9-ivcity_0085.obj",
                    "format": "xplane_obj8",
                    "license": "proprietary_local_only",
                    "category": "landmark",
                    "placement": {
                        "mode": "geo_pinned",
                        "lon": 40.97400,
                        "lat": 56.99900,
                        "yaw_deg": 0.0,
                        "foundation_skirt_m": 2.0,
                    },
                    "collision": {"mode": "proxy_hull", "max_triangles": 128},
                },
            ],
        }
    )

    build = SimpleNamespace(
        elevations=np.full((64, 64), 125.0, dtype=np.float64),
        origin_x=-10000.0,
        origin_y=-10000.0,
        cell_size_m=500.0,
    )
    level_dir = tmp_path / "uubi_pilot"
    objs, stats = export_external_assets(
        manifest,
        build,
        level_id="ivanovo_uubi_pilot",
        level_dir=level_dir,
        projection=projection,
        cache_dir=tmp_path / "cache",
    )
    assert stats.redistributable is False
    assert stats.assets_loaded >= 3
    assert stats.placements_emitted >= 3
    assert stats.triangles_collision <= 600
    assert (level_dir / "art" / "shapes" / "external" / "uubi_terminal" / "uubi_terminal.dae").is_file()
    mat_term = json.loads(
        (level_dir / "art" / "shapes" / "external" / "uubi_terminal" / "main.materials.json").read_text(
            encoding="utf-8"
        )
    )
    first_stage = next(iter(mat_term.values()))["Stages"][0]
    assert "baseColorMap" in first_stage and "emissiveMap" in first_stage


def test_ccd_resolve_texture_prefers_appended_dds(tmp_path: Path) -> None:
    """CCD keeps original extension before ``.dds`` (``foo.tga`` -> ``foo.tga.dds``)."""
    from ivanovo2beam.assets.ccd_n2 import _resolve_ccd_virtual_path

    tex_dir = tmp_path / "export" / "texturesdds"
    tex_dir.mkdir(parents=True)
    appended = tex_dir / "stolbik.tga.dds"
    replaced = tex_dir / "stolbik.dds"
    appended.write_bytes(b"appended")
    replaced.write_bytes(b"replaced")

    resolved = _resolve_ccd_virtual_path(
        "textures:stolbik.tga",
        base_dir=tmp_path,
        ccd_root=tmp_path / "export",
    )
    assert resolved == appended.resolve()


def test_export_external_assets_road_prop_role_wiring(tmp_path: Path) -> None:
    """``export_external_assets`` resolves ``road_prop_role`` slots with exact position & yaw."""
    from types import SimpleNamespace

    from ivanovo2beam.assets.manifest import (
        ExternalAssetEntry,
        AssetManifest,
        PlacementSpec,
        LODConfig,
        CollisionConfig,
        MaterialsConfig,
        export_external_assets,
    )

    dae_src = tmp_path / "sign_2_1.dae"
    dae_src.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
  <library_geometries>
    <geometry id="g" name="g">
      <mesh>
        <source id="p"><float_array id="pa" count="9">0 0 0 1 0 0 0 1 0</float_array>
          <technique_common><accessor source="#pa" count="3" stride="3">
            <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
          </accessor></technique_common>
        </source>
        <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
        <triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="s"><node id="n"><instance_geometry url="#g"/></node></visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#s"/></scene>
</COLLADA>""",
        encoding="utf-8",
    )
    entry = ExternalAssetEntry(
        id="ccd_sign_2_1",
        source=str(dae_src),
        format="collada",
        license="cc0",
        category="prop",
        placement=PlacementSpec(mode="osm_tag_rule", road_prop_role="sign_2_1", yaw_deg=0.0, dedupe_radius_m=2.0),
        lod=LODConfig(enabled=False),
        collision=CollisionConfig(mode="none"),
        materials=MaterialsConfig(cook_bc7_dds=False),
    )
    manifest = AssetManifest(version=1, assets=(entry,))
    build = SimpleNamespace(
        origin_x=0.0,
        origin_y=0.0,
        size_m=500.0,
        cell_size_m=1.0,
        elevations=np.full((500, 500), 100.0, dtype=np.float32),
    )
    target_yaw = 0.75

    # Without road_prop_placements -> 0 emitted (clean public fallback)
    objs_empty, stats_empty = export_external_assets(
        manifest, build, level_id="test_lvl", level_dir=tmp_path / "lvl_empty"
    )
    assert objs_empty == []
    assert stats_empty.placements_emitted == 0

    # With road_prop_placements -> emitted with exact position & yaw
    objs, stats = export_external_assets(
        manifest,
        build,
        level_id="test_lvl",
        level_dir=tmp_path / "lvl_wired",
        road_prop_placements={"sign_2_1": [("sig_a", 120.0, 240.0, target_yaw)]},
    )
    assert stats.placements_emitted == 1
    assert len(objs) == 1
    assert objs[0]["position"][0] == pytest.approx(120.0, abs=1e-3)
    assert objs[0]["position"][1] == pytest.approx(240.0, abs=1e-3)
    rm = objs[0]["rotationMatrix"]
    assert math.atan2(rm[1], rm[0]) == pytest.approx(target_yaw, abs=1e-4)
    assert "sign_2_1" in stats.replaced_road_prop_roles
    assert len(stats.replaced_road_prop_slots) == 1


def test_collect_road_prop_placements_road_clearance_safety() -> None:
    """Centerline OSM nodes are never emitted inside lanes; dynamic signals & AZS are skipped."""
    from types import SimpleNamespace

    from ivanovo2beam.build import _collect_road_prop_placements

    class _FakeProj:
        def geo_to_world(self, lon: float, lat: float) -> tuple[float, float]:
            return (lon, lat)

    # Straight east-west road along y = 100.0 with half_width_m = 4.0 (asphalt y in [96, 104])
    road = SimpleNamespace(
        points=np.array([[0.0, 100.0], [200.0, 100.0]], dtype=np.float64),
        half_width_m=4.0,
        width_m=8.0,
    )
    osm_data = SimpleNamespace(
        nodes={
            1: (50.0, 100.0),   # centerline crossing -> MUST be dropped
            2: (60.0, 100.0),   # centerline level_crossing -> MUST be dropped
            3: (70.0, 100.0),   # centerline give_way -> MUST be dropped
            4: (80.0, 100.0),   # centerline bus_stop -> MUST be offset to outer shoulder
            5: (90.0, 100.0),   # speed_bump -> allowed on road, perpendicular yaw (~pi/2)
            6: (100.0, 108.0),  # clear kiosk -> MUST be kept
            7: (110.0, 100.0),  # inside road kiosk -> MUST be dropped
        },
        node_tags={
            1: {"highway": "crossing"},
            2: {"railway": "level_crossing"},
            3: {"highway": "give_way"},
            4: {"highway": "bus_stop"},
            5: {"traffic_calming": "bump"},
            6: {"shop": "kiosk"},
            7: {"shop": "kiosk"},
        },
    )
    tree = SimpleNamespace(
        objects={
            ("level_objects", "road_props"): [
                # Road-cleared sign_2_1 -> MUST be kept
                {
                    "class": "TSStatic",
                    "name": "sig_ok",
                    "shapeName": "/art/shapes/sign_2_1.dae",
                    "position": [40.0, 106.0, 100.0],
                    "rotationMatrix": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                },
                # Traffic light TSStatic -> MUST be skipped when dynamic signal_report is present
                {
                    "class": "TSStatic",
                    "name": "tl_dup",
                    "shapeName": "/art/shapes/traffic_light.dae",
                    "position": [45.0, 106.0, 100.0],
                    "rotationMatrix": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                },
                # Fuel prop -> MUST be skipped when native fuel_sites is present
                {
                    "class": "TSStatic",
                    "name": "fuel_dup",
                    "shapeName": "/art/shapes/fuel.dae",
                    "position": [48.0, 112.0, 100.0],
                },
            ]
        }
    )
    signal_report = SimpleNamespace(placed_signals=[SimpleNamespace(signal_id="dyn_0", position=[45.0, 106.0, 100.0])])
    fuel_sites = [SimpleNamespace(center=(48.0, 112.0))]

    buckets = _collect_road_prop_placements(
        tree,
        roads=[road],
        signal_report=signal_report,
        fuel_sites=fuel_sites,
        osm_data=osm_data,
        projection=_FakeProj(),
    )
    assert "sign_pedestrian_crossing" not in buckets
    assert "railway_barrier" not in buckets
    assert "sign_2_4" not in buckets
    assert "traffic_light" not in buckets
    assert "fuel" not in buckets
    assert len(buckets.get("sign_2_1", ())) == 1
    # Bus stop must be offset strictly outside carriageway (|y - 100| >= 4.5)
    assert len(buckets.get("bus_stop", ())) == 1
    _, bx, by, byaw = buckets["bus_stop"][0]
    assert abs(by - 100.0) >= 4.5
    assert byaw is not None
    # Speed bump perpendicular to E-W road -> yaw ~ +pi/2
    assert len(buckets.get("speed_bump", ())) == 1
    assert abs(buckets["speed_bump"][0][3] - 0.5 * math.pi) < 1e-4
    # Only off-road kiosk kept
    assert [k[0] for k in buckets.get("kiosk", ())] == ["osm_n_6_kiosk"]


def test_export_external_assets_drops_in_lane_road_props(tmp_path: Path) -> None:
    """Final safety gate in ``export_external_assets`` rejects non-exempt props inside lanes."""
    from types import SimpleNamespace

    from ivanovo2beam.assets.manifest import (
        AssetManifest,
        CollisionConfig,
        ExternalAssetEntry,
        LODConfig,
        MaterialsConfig,
        PlacementSpec,
        export_external_assets,
    )

    dae_src = tmp_path / "sign_ok.dae"
    dae_src.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
  <library_geometries>
    <geometry id="g" name="g">
      <mesh>
        <source id="p"><float_array id="pa" count="9">0 0 0 1 0 0 0 1 0</float_array>
          <technique_common><accessor source="#pa" count="3" stride="3">
            <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
          </accessor></technique_common>
        </source>
        <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
        <triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="s"><node id="n"><instance_geometry url="#g"/></node></visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#s"/></scene>
</COLLADA>""",
        encoding="utf-8",
    )
    entry = ExternalAssetEntry(
        id="ccd_sign_2_4",
        source=str(dae_src),
        format="collada",
        license="cc0",
        category="prop",
        placement=PlacementSpec(mode="osm_tag_rule", road_prop_role="sign_2_4", yaw_deg=0.0, dedupe_radius_m=2.0),
        lod=LODConfig(enabled=False),
        collision=CollisionConfig(mode="none"),
        materials=MaterialsConfig(cook_bc7_dds=False),
    )
    manifest = AssetManifest(version=1, assets=(entry,))
    build = SimpleNamespace(
        origin_x=0.0,
        origin_y=0.0,
        size_m=500.0,
        cell_size_m=1.0,
        elevations=np.full((500, 500), 100.0, dtype=np.float32),
    )
    road = SimpleNamespace(
        points=np.array([[0.0, 100.0], [200.0, 100.0]], dtype=np.float64),
        half_width_m=4.0,
        width_m=8.0,
    )
    objs, stats = export_external_assets(
        manifest,
        build,
        level_id="safe_lvl",
        level_dir=tmp_path / "safe_lvl",
        roads=[road],
        road_prop_placements={
            "sign_2_4": [
                ("in_lane", 50.0, 100.0, 0.0),
                ("shoulder_ok", 50.0, 106.0, 0.2),
            ]
        },
    )
    assert stats.placements_emitted == 1
    assert len(objs) == 1
    assert objs[0]["position"][1] == pytest.approx(106.0, abs=1e-3)


def test_export_external_assets_drops_osm_selector_inside_carriageway(tmp_path: Path) -> None:
    """``osm_selector`` CCD placements inside a drivable carriageway must be dropped."""
    from types import SimpleNamespace

    from ivanovo2beam.assets.manifest import (
        AssetManifest,
        CollisionConfig,
        ExternalAssetEntry,
        LODConfig,
        MaterialsConfig,
        PlacementSpec,
        export_external_assets,
    )

    class _IdentityProj:
        def geo_to_world(self, lon: float, lat: float) -> tuple[float, float]:
            return lon, lat

    dae_src = tmp_path / "barrier.dae"
    dae_src.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
  <library_geometries>
    <geometry id="g" name="g">
      <mesh>
        <source id="p"><float_array id="pa" count="9">0 0 0 1 0 0 0 1 0</float_array>
          <technique_common><accessor source="#pa" count="3" stride="3">
            <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
          </accessor></technique_common>
        </source>
        <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
        <triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="s"><node id="n"><instance_geometry url="#g"/></node></visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#s"/></scene>
</COLLADA>""",
        encoding="utf-8",
    )
    entry = ExternalAssetEntry(
        id="ccd_railway_barrier",
        source=str(dae_src),
        format="collada",
        license="cc0",
        category="prop",
        placement=PlacementSpec(
            mode="osm_tag_rule",
            osm_selector={"railway": "level_crossing"},
            osm_targets=("node",),
            yaw_deg=0.0,
            dedupe_radius_m=2.0,
        ),
        lod=LODConfig(enabled=False),
        collision=CollisionConfig(mode="none"),
        materials=MaterialsConfig(cook_bc7_dds=False),
    )
    manifest = AssetManifest(version=1, assets=(entry,))
    build = SimpleNamespace(
        origin_x=0.0,
        origin_y=0.0,
        size_m=500.0,
        cell_size_m=1.0,
        elevations=np.full((500, 500), 100.0, dtype=np.float32),
    )
    road = SimpleNamespace(
        points=np.array([[0.0, 100.0], [200.0, 100.0]], dtype=np.float64),
        half_width_m=4.0,
        width_m=8.0,
    )
    osm_data = SimpleNamespace(
        nodes={1022724814: (50.0, 100.0), 1022724815: (60.0, 108.0)},
        node_tags={
            1022724814: {"railway": "level_crossing"},
            1022724815: {"railway": "level_crossing"},
        },
        ways=(),
    )
    objs, stats = export_external_assets(
        manifest,
        build,
        level_id="safe_lvl2",
        level_dir=tmp_path / "safe_lvl2",
        projection=_IdentityProj(),
        osm_data=osm_data,
        roads=[road],
    )
    assert stats.placements_emitted == 1
    assert len(objs) == 1
    assert objs[0]["position"][1] == pytest.approx(108.0, abs=1e-3)
