"""Tests for Wave 3 Hybrid Local CCD Asset Pipeline & P0 ccd_n2.py fixes."""

from __future__ import annotations

import importlib.util
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ivanovo2beam.assets.ccd_n2 import (
    BEAMNG_TRANSLUCENT_BLEND_OP,
    is_dummy_ccd_texture,
    mat3_to_column_major,
    normalize_beamng_blend_op,
    normalize_ccd_shader_name,
    normalize_mat_diffuse,
    parse_ccd_n2,
    parse_n2_script,
)
from ivanovo2beam.assets.manifest import (
    compute_suppression_plan,
    export_external_assets,
    parse_asset_manifest,
    resolve_role_bindings,
    select_variant_index,
)
from ivanovo2beam.assets.texture_cook import cook_texture, resolve_seasonal_texture_path
from ivanovo2beam.buildings.footprints import BuildingFootprint
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData, OsmWay

BBOX = BBox(west=39.0, south=56.1, east=43.2, north=57.8)
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "assets"


@pytest.fixture(scope="module")
def projection():
    return make_projection(BBOX, origin_lon=40.97393, origin_lat=56.99987)


def _flat_build():
    return SimpleNamespace(
        elevations=np.full((32, 32), 120.0, dtype=np.float64),
        origin_x=-1000.0,
        origin_y=-1000.0,
        cell_size_m=100.0,
    )


def _write_nvx2(path: Path) -> None:
    verts = np.array(
        [
            [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            [1.0, 2.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            [-1.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        ],
        dtype="<f4",
    )
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype="<u2")
    header = struct.pack("<4s6i", b"2XVN", 1, 4, 8, 2, 0, 0x7)
    group = struct.pack("<6i", 0, 4, 0, 2, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + group + verts.tobytes() + tris.tobytes())


def _write_dds(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"DDS " + b"\x00" * 124)


class TestCcdN2P0Fixes:
    def test_tga_dds_appended_preferred_over_stripped_suffix(self, tmp_path: Path) -> None:
        exp = tmp_path / "export"
        _write_nvx2(exp / "meshes" / "sign.nvx2")
        appended = exp / "texturesdds" / "universal" / "stolbik.tga.dds"
        stripped = exp / "texturesdds" / "universal" / "stolbik.dds"
        _write_dds(appended)
        _write_dds(stripped)

        n2 = exp / "gfxlib" / "sign.n2"
        n2.parent.mkdir(parents=True, exist_ok=True)
        n2.write_text(
            "\n".join(
                [
                    "new nshapenode body",
                    '  .setmesh "home:export/meshes/sign.nvx2"',
                    "  .setgroupindex 0",
                    '  .setshader "static"',
                    '  .settexture "DiffMap0" "textures:universal/stolbik.tga"',
                    "sel ..",
                ]
            ),
            encoding="utf-8",
        )
        ir = parse_ccd_n2(n2, ccd_root=exp)
        mat = next(iter(ir.materials.values()))
        assert mat.albedo_path == appended.resolve()

    def test_tga_dds_fallback_to_stripped_when_appended_absent(self, tmp_path: Path) -> None:
        exp = tmp_path / "export"
        _write_nvx2(exp / "meshes" / "sign.nvx2")
        stripped = exp / "texturesdds" / "universal" / "alt.dds"
        _write_dds(stripped)

        n2 = exp / "gfxlib" / "alt.n2"
        n2.parent.mkdir(parents=True, exist_ok=True)
        n2.write_text(
            "\n".join(
                [
                    "new nshapenode body",
                    '  .setmesh "home:export/meshes/sign.nvx2"',
                    "  .setgroupindex 0",
                    '  .setshader "static"',
                    '  .settexture "DiffMap0" "textures:universal/alt.tga"',
                    "sel ..",
                ]
            ),
            encoding="utf-8",
        )
        ir = parse_ccd_n2(n2, ccd_root=exp)
        mat = next(iter(ir.materials.values()))
        assert mat.albedo_path == stripped.resolve()

    def test_diffmap2_night_mask_and_matdiffuse_normalization(self, tmp_path: Path) -> None:
        exp = tmp_path / "export"
        _write_nvx2(exp / "meshes" / "bldg.nvx2")
        diff = exp / "texturesdds" / "wall.tga.dds"
        night = exp / "texturesdds" / "wall_night.tga.dds"
        bump = exp / "texturesdds" / "wall_bump.tga.dds"
        _write_dds(diff)
        _write_dds(night)
        _write_dds(bump)

        n2 = exp / "gfxlib" / "bldg.n2"
        n2.parent.mkdir(parents=True, exist_ok=True)
        n2.write_text(
            "\n".join(
                [
                    "new nshapenode facade",
                    '  .setmesh "home:export/meshes/bldg.nvx2"',
                    "  .setgroupindex 0",
                    '  .setshader "shaders:Building.fx"',
                    '  .settexture "DiffMap0" "textures:wall.tga"',
                    '  .settexture "DiffMap2" "textures:wall_night.tga"',
                    '  .settexture "BumpMap0" "textures:wall_bump.tga"',
                    "  .setvector MatDiffuse 255.0 127.5 0.0 255.0",
                    "  .setfloat BumpScale 1.25",
                    "  .setint CullMode 1",
                    "  .setint AlphaTestEnable 1",
                    "  .setint AlphaRef 96",
                    "sel ..",
                ]
            ),
            encoding="utf-8",
        )
        ir = parse_ccd_n2(n2, ccd_root=exp)
        mat = next(iter(ir.materials.values()))
        assert mat.albedo_path == diff.resolve()
        assert mat.lit_emissive_path == night.resolve()
        assert mat.normal_path == bump.resolve()
        assert mat.emissive_factor == (1.0, 1.0, 1.0)
        assert mat.base_color_factor == pytest.approx((1.0, 0.5, 0.0, 1.0), abs=1e-4)
        assert mat.double_sided is True
        assert mat.alpha_test is True
        assert mat.alpha_ref == 96

    def test_matdiffuse_valid_01_untouched(self) -> None:
        assert normalize_mat_diffuse((0.2, 0.5, 0.8, 1.0)) == (0.2, 0.5, 0.8, 1.0)
        assert normalize_mat_diffuse((255.0, 255.0, 255.0, 255.0)) == (1.0, 1.0, 1.0, 1.0)

    def test_dummy_textures_and_zero_bumpscale_filtered(self, tmp_path: Path) -> None:
        assert is_dummy_ccd_texture("textures:no_bump.JPG") is True
        assert is_dummy_ccd_texture("textures:common/no_emissive.jpg") is True
        assert is_dummy_ccd_texture("no_bump.tga.dds") is True
        assert is_dummy_ccd_texture("brick_wall.tga.dds") is False

        exp = tmp_path / "export"
        _write_nvx2(exp / "meshes" / "prop.nvx2")
        _write_dds(exp / "texturesdds" / "no_bump.JPG.dds")
        _write_dds(exp / "texturesdds" / "no_emissive.jpg.dds")
        _write_dds(exp / "texturesdds" / "real.tga.dds")

        n2 = exp / "gfxlib" / "prop.n2"
        n2.parent.mkdir(parents=True, exist_ok=True)
        n2.write_text(
            "\n".join(
                [
                    "new nshapenode body",
                    '  .setmesh "home:export/meshes/prop.nvx2"',
                    "  .setgroupindex 0",
                    '  .setshader "universal"',
                    '  .settexture "DiffMap0" "textures:real.tga"',
                    '  .settexture "BumpMap0" "textures:no_bump.JPG"',
                    '  .settexture "DiffMap2" "textures:no_emissive.jpg"',
                    "  .setfloat BumpScale 0.0",
                    "sel ..",
                ]
            ),
            encoding="utf-8",
        )
        ir = parse_ccd_n2(n2, ccd_root=exp)
        mat = next(iter(ir.materials.values()))
        assert mat.normal_path is None
        assert mat.lit_emissive_path is None
        assert mat.emissive_factor == (0.0, 0.0, 0.0)

    def test_setint_setfloat_parsing_and_shader_aliases(self, tmp_path: Path) -> None:
        tree = parse_n2_script(
            "\n".join(
                [
                    "new nshapenode leaf_mesh",
                    '  .setshader "TreeLeaf"',
                    "  .setfloat BumpScale 0.5",
                    "  .setint CullMode 1",
                    "  .setint AlphaRef 64",
                    "sel ..",
                ]
            )
        )
        node = tree.children[0]
        assert node.floats["BumpScale"] == pytest.approx(0.5)
        assert node.ints["CullMode"] == 1
        assert node.ints["AlphaRef"] == 64
        assert normalize_ccd_shader_name("shaders:TreeLeaf.fx") == "treeleaf"

        # Verify foliage never emits at night & billboard anchors recorded
        exp = tmp_path / "export"
        _write_nvx2(exp / "meshes" / "m.nvx2")
        _write_dds(exp / "texturesdds" / "leaf.tga.dds")
        _write_dds(exp / "texturesdds" / "leaf_night.tga.dds")
        n2 = exp / "gfxlib" / "tree.n2"
        n2.parent.mkdir(parents=True, exist_ok=True)
        n2.write_text(
            "\n".join(
                [
                    "new nshapenode canopy",
                    '  .setmesh "home:export/meshes/m.nvx2"',
                    "  .setgroupindex 0",
                    '  .setshader "TreeLeaf"',
                    '  .settexture "DiffMap0" "textures:leaf.tga"',
                    '  .settexture "DiffMap2" "textures:leaf_night.tga"',
                    "sel ..",
                    "new nshapenode lamp_halo",
                    '  .setmesh "home:export/meshes/m.nvx2"',
                    "  .setgroupindex 0",
                    '  .setshader "stolb_bilboard"',
                    "sel ..",
                ]
            ),
            encoding="utf-8",
        )
        ir = parse_ccd_n2(n2, ccd_root=exp, skip_billboard_helpers=True)
        assert len(ir.submeshes) == 1
        assert ir.materials[ir.submeshes[0].material_name].emissive_factor == (0.0, 0.0, 0.0)
        assert ir.materials[ir.submeshes[0].material_name].lit_emissive_path is None
        assert len(ir.metadata["light_anchors"]) == 1
        assert ir.metadata["light_anchors"][0]["shader"] == "stolb_bilboard"

    def test_beamng_041_compliance_helpers(self) -> None:
        assert normalize_beamng_blend_op("Lerp") == BEAMNG_TRANSLUCENT_BLEND_OP == "LerpAlpha"
        assert normalize_beamng_blend_op("Add") == "Add"
        mat = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        assert mat3_to_column_major(mat) == [1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0]


class TestManifestHybridAndSeasonal:
    def test_way_matching_role_bindings_variants_and_allow_redistribute(
        self, tmp_path: Path, projection
    ) -> None:
        wx, wy = projection.geo_to_world(40.974, 57.000)
        coords_w = [(wx - 10, wy - 5), (wx + 10, wy - 5), (wx + 10, wy + 5), (wx - 10, wy + 5)]
        nodes = {}
        w_ids = []
        for idx, (x, y) in enumerate(coords_w, start=1):
            nodes[idx] = projection.world_to_geo(x, y)
            w_ids.append(idx)
        w_ids.append(1)

        osm = OsmData(
            nodes=nodes,
            ways=[OsmWay(id=888, nodes=tuple(w_ids), tags={"amenity": "fuel"})],
        )
        fp = BuildingFootprint(
            osm_id=999,
            ring=np.array(
                [
                    [wx + 120.0, wy],
                    [wx + 130.0, wy],
                    [wx + 130.0, wy + 8.0],
                    [wx + 120.0, wy + 8.0],
                    [wx + 120.0, wy],
                ],
                dtype=np.float64,
            ),
            klass="garages",
            height_m=3.5,
            levels=1.0,
            name="GSK",
            area_m2=80.0,
            height_source="default",
        )
        manifest = parse_asset_manifest(
            {
                "version": 1,
                "sources": {"pilot": str(FIXTURES_DIR)},
                "assets": [
                    {
                        "id": "fuel_pool",
                        "source": "${pilot}/pilot_kiosk.dae",
                        "variants": [
                            "${pilot}/pilot_kiosk.dae",
                            "${pilot}/pilot_pavilion.obj",
                        ],
                        "format": "auto",
                        "license": "cc0",
                        "allow_redistribute": False,
                        "category": "building",
                        "placement": {
                            "mode": "osm_tag_rule",
                            "osm_selector": {"amenity": "fuel"},
                            "osm_targets": ["node", "way"],
                            "building_role": "garages",
                            "road_prop_role": "azs_station",
                            "yaw_deg": "auto_osm_obb",
                            "variant_seed": 42,
                        },
                        "materials": {"season": "winter", "translucent_blend_op": "Lerp"},
                    },
                    {
                        "id": "missing_ccd",
                        "source": "${pilot}/missing_ccd_file.n2",
                        "format": "ccd_n2",
                        "license": "proprietary_local_only",
                        "allow_redistribute": False,
                        "optional": True,
                        "placement": {"mode": "geo_pinned", "world_xy": [0.0, 0.0]},
                    },
                ],
            }
        )
        bindings = resolve_role_bindings(manifest)
        assert "building:garages" in bindings
        assert "road_prop:azs_station" in bindings
        assert manifest.assets[0].materials.translucent_blend_op == "LerpAlpha"

        # Deterministic variant selection
        assert select_variant_index("w_888", 2, seed=42) == select_variant_index("w_888", 2, seed=42)

        plan = compute_suppression_plan(manifest, projection)
        assert any(r.road_prop_role == "azs_station" for r in plan.prop_rules)

        objs, stats = export_external_assets(
            manifest,
            _flat_build(),
            level_id="hybrid_test",
            level_dir=tmp_path / "lvl",
            projection=projection,
            footprints=[fp],
            osm_data=osm,
        )
        assert stats.redistributable is False
        assert stats.assets_skipped_optional == 1
        assert stats.placements_emitted == 2
        names = {o["name"] for o in objs}
        assert "fuel_pool_w_888" in names
        assert "fuel_pool_b_999" in names

    def test_seasonal_texture_override_hook(self, tmp_path: Path) -> None:
        tex_dir = tmp_path / "texturesdds"
        summer = tex_dir / "Shpala_01.tga.dds"
        winter = tex_dir / "(winter)_Shpala_01.tga.dds"
        _write_dds(summer)
        _write_dds(winter)

        assert resolve_seasonal_texture_path(summer, "summer") == summer
        assert resolve_seasonal_texture_path(summer, "winter") == winter
        assert resolve_seasonal_texture_path(summer, "autumn") == summer

        res = cook_texture(summer, tmp_path / "out", season="winter")
        assert res.source_path == winter
        assert res.output_path.name == "(winter)_Shpala_01.tga.dds"


class TestBuildCcdManifestScript:
    def test_dry_run_and_schema_validation(self, tmp_path: Path) -> None:
        import sys

        script_path = Path(__file__).resolve().parent.parent / "scripts" / "build_ccd_manifest.py"
        spec = importlib.util.spec_from_file_location("build_ccd_manifest", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["build_ccd_manifest"] = mod
        spec.loader.exec_module(mod)

        fake_ccd = tmp_path / "ccd_export"
        for rel in (
            "gfxlib/universal/PDD_objects/sign_1_34_2_(1)_lod1.n2",
            "gfxlib/universal/PDD_objects/sign_1_34_3_(1)_small.n2",
            "gfxlib/universal/produce/bus_station_glas_02_final.n2",
            "gfxlib/universal/industrial/AZS_1_blue.n2",
        ):
            p = fake_ccd / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("# stub\n", encoding="utf-8")

        manifest_dict, _missing = mod.build_ccd_manifest_dict(fake_ccd, season="winter")
        parsed = parse_asset_manifest(manifest_dict)
        assert len(parsed.assets) == 4
        assert all(a.allow_redistribute is False for a in parsed.assets)
        assert all(a.optional is True for a in parsed.assets)
        assert all(a.materials.season == "winter" for a in parsed.assets)

        rc = mod.main(
            [
                "--ccd-root",
                str(fake_ccd),
                "--manifest-out",
                str(tmp_path / "m.yaml"),
                "--config-out",
                str(tmp_path / "c.yaml"),
                "--dry-run",
            ]
        )
        assert rc == 0
        assert not (tmp_path / "m.yaml").exists()
