"""Tests for Russian Architecture V2, multi-typology Orthodox churches,
non-Orthodox OSM tag guards, night lighting emissive contract #13, and fences.
"""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from ivanovo2beam.buildings.export import export_buildings
from ivanovo2beam.buildings.fences import FenceSegment, emit_fence_segment_geometry
from ivanovo2beam.buildings.footprints import (
    BuildingFootprint,
    extract_buildings,
    is_orthodox_church_footprint,
)
from ivanovo2beam.buildings.grammar import classify_building_grammar
from ivanovo2beam.buildings.materials import (
    DOME_MATERIALS,
    build_building_materials_json,
    write_building_textures,
)
from ivanovo2beam.buildings.mesh import (
    MeshBuilder,
    _strip_floor_u_phases,
    build_procedural_building_mesh,
    map_atlas_uv_safe,
)
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData, OsmWay

BBOX = BBox(west=39.0, south=56.1, east=43.2, north=57.8)


@pytest.fixture(scope="module")
def projection():
    return make_projection(BBOX, origin_lon=40.97393, origin_lat=56.99987)


def _rect(w: float, h: float, x: float = 0.0, y: float = 0.0) -> np.ndarray:
    return np.array(
        [[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]],
        dtype=np.float64,
    )


def _decode_png(path: Path) -> np.ndarray:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    width = height = color_type = 0
    idat: list[bytes] = []
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", payload)
            assert bit_depth == 8
        elif ctype == b"IDAT":
            idat.append(payload)
        elif ctype == b"IEND":
            break
    raw = zlib.decompress(b"".join(idat))
    channels = {0: 1, 2: 3, 6: 4}[color_type]
    arr = np.frombuffer(raw, dtype=np.uint8).reshape((height, 1 + width * channels))
    return arr[:, 1:].reshape((height, width) if channels == 1 else (height, width, channels)).copy()


def _make_osm(projection, shapes):
    nodes: dict[int, tuple[float, float]] = {}
    node_ids: dict[tuple[float, float], int] = {}
    ways: list[OsmWay] = []
    next_id = 1
    for osm_id, (coords, tags) in enumerate(shapes, start=1):
        refs = []
        for x, y in coords:
            key = (round(float(x), 6), round(float(y), 6))
            if key not in node_ids:
                lon, lat = projection.world_to_geo(x, y)
                nodes[next_id] = (lon, lat)
                node_ids[key] = next_id
                next_id += 1
            refs.append(node_ids[key])
        ways.append(OsmWay(id=osm_id, nodes=tuple(refs), tags=dict(tags)))
    return OsmData(nodes=nodes, node_tags={}, ways=ways, relations=[], source="test")


class _FlatBuild:
    def __init__(self, z: float = 100.0) -> None:
        self.elevations = np.full((64, 64), z)
        self.origin_x = -320.0
        self.origin_y = -320.0
        self.cell_size_m = 10.0


class TestIvanovoLandmarks:
    @pytest.mark.parametrize("lod,tier", [(0, "A"), (0, "B"), (1, "A")])
    def test_sheremetevsky_loggias_turn_the_southern_corner(self, lod, tier):
        # Actual U-shaped footprint, clockwise and translated as in a chunk.
        ring = np.array([
            (411.97, -242.29), (443.37, -275.95), (408.61, -308.24), (375.75, -273.02),
            (388.16, -261.49), (411.16, -286.14), (422.34, -275.76), (400.8, -252.67),
            (411.97, -242.29),
        ])
        fp = BuildingFootprint(
            88559633, ring, "yes", 16.8, 6, "Администрация г. Иваново", 1650, "levels",
            tags={"building:architecture": "constructivism", "amenity": "townhall"},
        )
        gram = classify_building_grammar(fp)
        mesh = build_procedural_building_mesh(ring, grammar=gram, height_m=fp.height_m, lod=lod, detail_tier=tier)
        corner = ring[2] - (ring.min(0) + ring.max(0)) / 2
        positions = np.asarray(mesh.positions)
        positions[:, :2] -= corner
        # Both faces must meet at the same four elevations, with opaque red piers
        # behind them rather than an uncut grey facade hiding the recess.
        bands = []
        for v in (ring[1] - ring[2], ring[3] - ring[2]):
            axis = v / np.linalg.norm(v)
            along = positions[:, :2] @ axis
            depth = abs(positions[:, :2] @ [-axis[1], axis[0]])
            floors, red = set(), set()
            for tri, mat in zip(mesh.triangles, mesh.triangle_materials, strict=True):
                ix = [i for i, _ in tri]
                z = positions[ix, 2]
                if depth[ix].max() < 0.01 and along[ix].min() < 0.01 and along[ix].max() > 10:
                    if mat == "bld_pbr_plaster_church" and np.ptp(z) > 0.7:
                        floors.add(min(z))
                if mat == "bld_pbr_plaster_oxide" and depth[ix].min() > 1 and depth[ix].max() < 1.6:
                    red.update(z)
                if z.min() > 6 and z.max() < 16 and depth[ix].max() < 0.2 and along[ix].max() < 9:
                    assert mat != "bld_pbr_plaster_grey"
            assert len(floors) == 4 and min(red) < 6 and max(red) > 16
            bands.append(floors)
        assert bands[0] == bands[1]

    @pytest.mark.parametrize("lod", [0, 1, 2])
    def test_preobrazhensky_west_tower_and_kolotilova_gate(self, lod):
        # West doorway at (0, 0), positive x towards the altar.
        ring = np.array([
            (0, -3.7), (5.5, -3.7), (5.5, -7.4), (10.3, -7.4), (10.3, -3.4),
            (20.4, -3.4), (20.4, -11), (44, -11), (44, -3), (48, -3), (48, 3),
            (44, 3), (44, 11), (20.5, 11), (20.5, 3.4), (10.3, 3.4), (10.3, 7.4),
            (5.5, 7.4), (5.5, 3.7), (0, 3.7), (0, -3.7),
        ])
        fp = BuildingFootprint(
            123304196, ring, "church", 12, 1, "Преображенский собор", 740, "default",
            building_tag="cathedral", religion="christian", denomination="russian_orthodox",
        )
        mesh = build_procedural_building_mesh(
            ring, grammar=classify_building_grammar(fp), height_m=fp.height_m, lod=lod,
            ground_z_fn=lambda x, y: 0.04 * y,
        )
        pos = np.asarray(mesh.positions) + [24, 0, 0]
        highest = pos[np.argmax(pos[:, 2])]
        assert 6 < highest[0] < 10 and abs(highest[1]) < 1 and highest[2] > 30
        if lod == 2:
            return
        # A street-level sightline through the gate must not hit a curb, wall or railing.
        # The ground there is ~1 m above the building anchor.
        crowns = []
        for tri in mesh.triangles:
            face = pos[[i for i, _ in tri]]
            x, y, z = face.T
            if min(y) > 23 and min(x) <= 23 < max(x):
                crowns.append(min(z))
        assert 5 < min(crowns) < 6.5
        rails = np.asarray([
            pos[i] for tri, mat in zip(mesh.triangles, mesh.triangle_materials, strict=True)
            if mat == "bld_atlas_fence" for i, _ in tri if pos[i, 1] > 24
        ])
        assert rails[:, 0].min() < 0 and rails[:, 0].max() > 60
        assert np.min(rails[:, 2] - 0.04 * rails[:, 1]) > 1.0


class TestOrthodoxChurchTypologiesAndFarLOD:
    def test_single_dome_chapel_has_onion_dome_and_cross(self) -> None:
        ring = _rect(10.0, 9.0)
        fp = BuildingFootprint(
            5001, ring, "church", 9.5, 1.0, "Часовня", 90.0, "height",
            building_tag="chapel", religion="christian", denomination="russian_orthodox",
        )
        assert is_orthodox_church_footprint(fp) is True
        gram = classify_building_grammar(fp)
        assert gram.typology == "church"
        assert gram.is_orthodox_church is True
        assert gram.church_typology == "single_dome"
        assert gram.dome_material in DOME_MATERIALS
        assert gram.night_role == "landmark"

        m0 = build_procedural_building_mesh(ring, grammar=gram, height_m=9.5, lod=0)
        m1 = build_procedural_building_mesh(ring, grammar=gram, height_m=9.5, lod=1)
        m2 = build_procedural_building_mesh(ring, grammar=gram, height_m=9.5, lod=2)
        assert gram.dome_material in set(m0.unique_materials())
        assert gram.dome_material in set(m1.unique_materials())
        assert gram.dome_material in set(m2.unique_materials())
        # Dome + orb + cross rise well above nave eave
        assert m0.bounds_z()[1] > 14.0
        assert m1.bounds_z()[1] > 13.0
        assert m2.bounds_z()[1] > 12.0

    def test_five_dome_cathedral_geometry(self) -> None:
        ring = _rect(24.0, 20.0)
        fp = BuildingFootprint(
            5002, ring, "church", 18.0, 1.0, "Воскресенский собор", 480.0, "height",
            building_tag="cathedral", religion="christian", denomination="orthodox", roof_colour="blue",
        )
        gram = classify_building_grammar(fp)
        assert gram.church_typology == "five_dome"
        assert gram.dome_material == "bld_dome_blue"

        m0 = build_procedural_building_mesh(ring, grammar=gram, height_m=18.0, lod=0)
        m2 = build_procedural_building_mesh(ring, grammar=gram, height_m=18.0, lod=2)
        # 5 drums + onion domes + crosses produce rich multi-dome triangle count
        assert m0.triangle_count > 600
        assert "bld_dome_blue" in set(m0.unique_materials())
        assert "bld_dome_blue" in set(m2.unique_materials())
        # Decomposed nave height keeps drums, onion domes & crosses prominently above roofline
        assert m0.bounds_z()[1] > 22.0

    def test_tent_roof_church(self) -> None:
        ring = _rect(14.0, 12.0)
        fp = BuildingFootprint(
            5003, ring, "church", 12.0, 1.0, "Шатровая церковь", 168.0, "height",
            building_tag="church", roof_shape="pyramidal", religion="christian", denomination="russian_orthodox",
        )
        gram = classify_building_grammar(fp)
        assert gram.church_typology == "tent_roof"
        m0 = build_procedural_building_mesh(ring, grammar=gram, height_m=12.0, lod=0)
        assert gram.dome_material in set(m0.unique_materials())
        # Tall tent spire + onion dome + cross rise far above base eave
        assert m0.bounds_z()[1] > 24.0

    def test_shuya_106m_bell_tower_height_and_far_lod(self) -> None:
        ring = _rect(14.0, 14.0)
        fp = BuildingFootprint(
            5004, ring, "church", 106.0, 1.0, "Колокольня Воскресенского собора", 196.0, "height",
            building_tag="bell_tower", religion="christian", denomination="russian_orthodox",
            roof_colour="gold", tags={"tower:type": "bell_tower"},
        )
        gram = classify_building_grammar(fp)
        assert gram.church_typology == "bell_tower"
        assert gram.dome_material == "bld_dome_gold"

        m0 = build_procedural_building_mesh(ring, grammar=gram, height_m=106.0, lod=0)
        m1 = build_procedural_building_mesh(ring, grammar=gram, height_m=106.0, lod=1)
        m2 = build_procedural_building_mesh(ring, grammar=gram, height_m=106.0, lod=2)
        # Cross apex accurately matches real ~106 m Shuya bell tower height
        assert 100.0 <= m0.bounds_z()[1] <= 112.0
        assert 100.0 <= m1.bounds_z()[1] <= 112.0
        assert 100.0 <= m2.bounds_z()[1] <= 112.0
        assert "bld_dome_gold" in set(m0.unique_materials())
        assert "bld_dome_gold" in set(m1.unique_materials())


class TestNonOrthodoxTagGuard:
    @pytest.mark.parametrize(
        ("tags", "desc"),
        [
            ({"building": "mosque", "amenity": "place_of_worship", "religion": "muslim"}, "mosque"),
            ({"building": "yes", "amenity": "place_of_worship", "religion": "muslim"}, "place_of_worship muslim"),
            ({"building": "synagogue", "amenity": "place_of_worship", "religion": "jewish"}, "synagogue"),
            ({"building": "temple", "amenity": "place_of_worship", "religion": "buddhist"}, "buddhist temple"),
            ({"building": "church", "religion": "christian", "denomination": "catholic"}, "catholic church"),
            ({"building": "church", "religion": "christian", "denomination": "lutheran"}, "lutheran church"),
            ({"building": "church", "religion": "christian", "denomination": "protestant"}, "protestant church"),
            ({"building": "church", "name": "Соборная мечеть"}, "untagged named mosque"),
            ({"building": "church", "name": "Синагога"}, "untagged named synagogue"),
        ],
    )
    def test_non_orthodox_never_gets_onion_domes_or_crosses(self, projection, tags: dict[str, str], desc: str) -> None:
        osm = _make_osm(projection, [(_rect(18.0, 14.0).tolist(), tags)])
        fps, _ = extract_buildings(osm, projection)
        assert len(fps) == 1, desc
        fp = fps[0]
        assert is_orthodox_church_footprint(fp) is False, desc

        gram = classify_building_grammar(fp)
        assert gram.is_orthodox_church is False, desc
        assert gram.church_typology == "none", desc
        assert gram.roof_shape != "church_cupola", desc

        m0 = build_procedural_building_mesh(fp.ring, grammar=gram, height_m=fp.height_m, lod=0)
        mats = set(m0.unique_materials())
        assert not (mats & set(DOME_MATERIALS)), f"{desc} wrongly emitted Orthodox dome material: {mats}"


class TestRussianArchitectureV2AndFences:
    def test_garage_cooperative_has_zero_residential_windows(self) -> None:
        ring = _rect(24.0, 6.0)
        fp = BuildingFootprint(6001, ring, "garage", 2.8, 1.0, "ГСК-12", 144.0, "default", building_tag="garages")
        gram = classify_building_grammar(fp)
        assert gram.typology == "garage"
        assert gram.night_role == "none"
        assert gram.window_region == "door_garage_metal"

        m0 = build_procedural_building_mesh(ring, grammar=gram, height_m=2.8, lod=0)
        mats = set(m0.unique_materials())
        # Must NOT emit residential strip windows
        assert "bld_atlas_strips" not in mats
        assert "bld_atlas_facade" in mats  # weathered metal garage doors

    def test_stalinka_modern_balconies_and_izba_nalichniki(self) -> None:
        # Stalinka (tall storeys)
        s_ring = _rect(32.0, 13.0)
        s_fp = BuildingFootprint(6002, s_ring, "apartments", 16.5, 4.0, "", 416.0, "height")
        s_gram = classify_building_grammar(s_fp)
        assert s_gram.typology == "stalinka"
        assert s_gram.has_pilasters is True
        assert s_gram.has_balconies is True
        assert s_gram.has_ac_units is True
        assert s_gram.has_downspouts is True
        assert s_gram.has_street_plaque is True
        s_mesh = build_procedural_building_mesh(s_ring, grammar=s_gram, height_m=16.5, lod=0)
        assert s_mesh.triangle_count > 120
        assert "bld_atlas_facade" in set(s_mesh.unique_materials())
        assert "bld_roof_metal" in set(s_mesh.unique_materials())  # downspouts + rooftop vent caps

        # Modern residential tower (>= 10 levels)
        mod_fp = BuildingFootprint(6003, _rect(26.0, 16.0), "apartments", 36.0, 12.0, "", 416.0, "levels")
        mod_gram = classify_building_grammar(mod_fp)
        assert mod_gram.typology == "modern_residential"
        assert mod_gram.has_rooftop_penthouse is True

        # Private wooden izba with 3D carved nalichniki & porch
        i_ring = _rect(10.0, 8.0)
        i_fp = BuildingFootprint(6004, i_ring, "house", 3.6, 1.0, "", 80.0, "default", material="wood")
        i_gram = classify_building_grammar(i_fp)
        assert i_gram.typology == "izba_wood"
        assert i_gram.has_nalichniki is True
        assert i_gram.has_porch is True
        i_mesh = build_procedural_building_mesh(i_ring, grammar=i_gram, height_m=3.6, lod=0)
        # Lean 3D carved nalichnik header/sill + grounded porch + chimney produce rich detail
        assert i_mesh.triangle_count > 140

    def test_fences_emit_3d_posts_and_top_rail(self) -> None:
        seg = FenceSegment(
            osm_id=7001,
            points=np.array([[0.0, 0.0], [16.0, 0.0]], dtype=np.float64),
            style="fence_concrete_po2",
            height_m=2.2,
        )
        b = MeshBuilder()
        col = MeshBuilder()
        emit_fence_segment_geometry(
            b, col, seg,
            chunk_offset=(0.0, 0.0),
            ground_z_fn=lambda _x, _y: 0.0,
            atlas_uv_fn=map_atlas_uv_safe,
            lod=0,
        )
        m = b.build()
        assert "bld_atlas_fence" in set(m.unique_materials())
        assert "bld_plinth_stone" in set(m.unique_materials())  # 3D posts & top coping cap
        assert m.triangle_count > 20  # far richer than a single flat 2-tri sheet


class TestNightLightingContract13:
    def test_emissive_stages_and_dome_pbr_maps(self, tmp_path: Path) -> None:
        shapes_dir = tmp_path / "art" / "shapes" / "buildings"
        write_building_textures(shapes_dir, tex_size=64, atlas_size=256)
        doc = build_building_materials_json("test_lvl")

        # Dome metallic PBR materials present & valid on disk
        for key, spec in DOME_MATERIALS.items():
            assert key in doc
            s0 = doc[key]["Stages"][0]
            assert "metallicMap" in s0
            assert (shapes_dir / f"{spec.texture_stem}_b.color.png").is_file()
            assert (shapes_dir / f"{spec.texture_stem}_m.data.png").is_file()

        # BeamNG 0.41 single-layer Stages[0] instanceEmissive contract (no Stages[1] layer)
        for mat_key in ("bld_atlas_facade", "bld_atlas_strips"):
            mat = doc[mat_key]
            s0, s1 = mat["Stages"][0], mat["Stages"][1]
            assert s0["emissive"] is True
            assert s0["instanceEmissive"] is True
            assert "instanceBaseColor" not in s0
            assert s0["emissiveIntensityNits"] == pytest.approx(950.0)
            assert s1 == {}
            em_name = Path(s0["emissiveMap"]).name
            eo_name = em_name.replace("_e.color.png", "_eo.data.png")
            em_arr = _decode_png(shapes_dir / em_name)
            eo_arr = _decode_png(shapes_dir / eo_name)
            # Some windows glow, walls/roofs/doors remain strictly black (0)
            assert int(np.min(em_arr)) == 0
            assert int(np.max(em_arr)) > 120
            assert int(np.min(eo_arr)) == 0
            assert int(np.max(eo_arr)) > 120
            assert float(np.mean(eo_arr == 0)) > 0.45  # majority wall/frame stays unlit

        # Facade row 2-3 (doors, garage, balcony, trims, shop signs) MUST stay strictly black
        fac_em = _decode_png(shapes_dir / "t_bld_atlas_facade_e.color.png")
        half_h = fac_em.shape[0] // 2
        assert int(np.max(fac_em[half_h:, :, :])) == 0

    def test_export_splits_lit_chunks_across_roles_and_phase_buckets(self, tmp_path: Path) -> None:
        blds: list[BuildingFootprint] = []
        # 14 residential houses/blocks inside chunk (0, 0) -> must split across multiple _g0.._g5 buckets
        for i in range(14):
            blds.append(
                BuildingFootprint(
                    8000 + i, _rect(12.0, 9.0, 10.0 + i * 20.0, 10.0),
                    "house", 3.6, 1.0, "", 108.0, "default",
                )
            )
        # Commercial shop, industrial mill, church landmark, and garage
        blds.append(BuildingFootprint(8100, _rect(18.0, 12.0, 20.0, 40.0), "commercial", 7.0, 2.0, "", 216.0, "height", shop="supermarket"))
        blds.append(BuildingFootprint(8101, _rect(30.0, 18.0, 60.0, 40.0), "industrial", 10.0, 2.0, "Мануфактура", 540.0, "height"))
        blds.append(BuildingFootprint(8102, _rect(20.0, 18.0, 120.0, 40.0), "church", 16.0, 1.0, "Собор", 360.0, "height", building_tag="cathedral"))
        blds.append(BuildingFootprint(8103, _rect(20.0, 6.0, 160.0, 40.0), "garage", 2.8, 1.0, "ГСК", 120.0, "default", building_tag="garages"))

        objs, stats = export_buildings(
            blds,
            _FlatBuild(),
            level_id="test_night",
            level_dir=tmp_path,
            generate_fences=False,
            generate_textures=False,
        )
        assert stats.buildings == 18
        names = [o["name"] for o in objs]
        res_names = [n for n in names if n.startswith("rusng_bldg_lit_")]
        shop_names = [n for n in names if n.startswith("rusng_shop_lit_")]
        ind_names = [n for n in names if n.startswith("rusng_ind_lit_")]
        lm_names = [n for n in names if n.startswith("rusng_landmark_lit_")]
        nonlit_names = [n for n in names if n.startswith("chunk_")]

        assert len(res_names) >= 4  # staggered across _g0.._g5 phase buckets
        assert any(n.endswith(f"_g{k}") for k in range(6) for n in res_names)
        assert len(shop_names) >= 1
        assert len(ind_names) >= 1
        assert len(lm_names) >= 1
        assert len(nonlit_names) >= 1  # garages stay non-lit

        for obj in objs:
            assert obj["useInstanceRenderData"] is True
            if obj["name"].startswith("rusng_"):
                assert obj["instanceColor"] == [0.0, 0.0, 0.0, 1.0]  # zero daytime glow
                assert "rusngNightRole" in obj
                assert "rusngNightGroup" in obj
                tint_parts = obj["rusngNightTint"].split()
                assert len(tint_parts) == 3
                assert all(0.0 < float(c) <= 1.0 for c in tint_parts)
            else:
                assert "rusngNightRole" not in obj
                if "instanceColor" in obj:
                    assert obj["instanceColor"] == [0.0, 0.0, 0.0, 1.0]

        # Ensure generated main.materials.json exists and uses single-layer Stages[0] instanceEmissive
        mat_doc = json.loads((tmp_path / "art" / "shapes" / "buildings" / "main.materials.json").read_text(encoding="utf-8"))
        for mat_key in ("bld_atlas_facade", "bld_atlas_strips"):
            assert mat_doc[mat_key]["Stages"][0]["instanceEmissive"] is True
            assert "instanceBaseColor" not in mat_doc[mat_key]["Stages"][0]
            assert mat_doc[mat_key]["Stages"][1] == {}

    def test_export_large_map_one_phase_bucket_per_chunk_role(self, tmp_path: Path) -> None:
        blds: list[BuildingFootprint] = []
        for i in range(14):
            blds.append(
                BuildingFootprint(
                    9000 + i, _rect(12.0, 9.0, 10.0 + i * 20.0, 10.0),
                    "house", 3.6, 1.0, "", 108.0, "default",
                )
            )
        blds.append(BuildingFootprint(9100, _rect(18.0, 12.0, 20.0, 40.0), "commercial", 7.0, 2.0, "", 216.0, "height", shop="supermarket"))
        blds.append(BuildingFootprint(9101, _rect(30.0, 18.0, 60.0, 40.0), "industrial", 10.0, 2.0, "Мануфактура", 540.0, "height"))
        blds.append(BuildingFootprint(9102, _rect(20.0, 18.0, 120.0, 40.0), "church", 16.0, 1.0, "Собор", 360.0, "height", building_tag="cathedral"))
        blds.append(BuildingFootprint(9103, _rect(20.0, 6.0, 160.0, 40.0), "garage", 2.8, 1.0, "ГСК", 120.0, "default", building_tag="garages"))

        objs, stats = export_buildings(
            blds,
            _FlatBuild(),
            level_id="test_night_large",
            level_dir=tmp_path,
            generate_fences=False,
            generate_textures=False,
            split_phase_per_chunk=False,
        )
        assert stats.buildings == 18
        names = [o["name"] for o in objs]
        res_names = [n for n in names if n.startswith("rusng_bldg_lit_")]
        shop_names = [n for n in names if n.startswith("rusng_shop_lit_")]
        ind_names = [n for n in names if n.startswith("rusng_ind_lit_")]
        lm_names = [n for n in names if n.startswith("rusng_landmark_lit_")]
        nonlit_names = [n for n in names if n.startswith("chunk_")]

        assert len(res_names) == 1
        assert len(shop_names) == 1
        assert len(ind_names) == 1
        assert len(lm_names) == 1
        assert len(nonlit_names) == 1
        assert len(objs) == 5

    def test_strips_emissive_window_coverage_and_950_nits(self, tmp_path: Path) -> None:
        shapes_dir = tmp_path / "art" / "shapes" / "buildings"
        write_building_textures(shapes_dir, tex_size=128, atlas_size=512)
        doc = build_building_materials_json("test_w8")

        for mat_key in ("bld_atlas_facade", "bld_atlas_strips"):
            s0 = doc[mat_key]["Stages"][0]
            assert s0["emissiveIntensityNits"] == pytest.approx(950.0)
            assert s0["instanceEmissive"] is True
            assert "instanceBaseColor" not in s0
            assert doc[mat_key]["Stages"][1] == {}

        strips_em = _decode_png(shapes_dir / "t_bld_atlas_strips_e.color.png").astype(np.float32)
        strips_eo = _decode_png(shapes_dir / "t_bld_atlas_strips_eo.data.png").astype(np.float32)
        # Natural apartment sparsity: ~6-12% non-zero atlas coverage with wide cozy-to-bright spread
        nz_frac = float(np.mean(np.max(strips_em, axis=-1) > 0.0))
        assert 0.055 <= nz_frac <= 0.13
        assert float(np.mean(strips_em)) > 3.5
        assert float(np.mean(strips_eo == 0.0)) > 0.85
        lit_eo = strips_eo[strips_eo > 0.0]
        assert float(np.std(lit_eo)) > 30.0
        # Ensure cool blue-white TV glow appears occasionally alongside dominant warm tungsten
        lit_rgb = strips_em[np.max(strips_em, axis=-1) > 10.0]
        assert bool(np.any(lit_rgb[:, 2] > lit_rgb[:, 0]))
        assert float(np.mean(lit_rgb[:, 0] > lit_rgb[:, 2])) > 0.65

    def test_strip_wall_u_phase_offsets_break_vertical_and_block_repetition(self) -> None:
        # Adjacent floors on the same edge never share the same 4-bay U-phase
        phases_a = _strip_floor_u_phases(1001, 0, 9)
        phases_b = _strip_floor_u_phases(1002, 0, 9)
        assert phases_a == _strip_floor_u_phases(1001, 0, 9)  # strictly deterministic
        assert all(p in {0.0, 0.25, 0.5, 0.75} for p in phases_a)
        assert all(phases_a[i] != phases_a[i + 1] for i in range(len(phases_a) - 1))
        assert phases_a != phases_b

        # Multi-storey panel blocks at different positions emit distinct strip UV phases per floor (LOD1 uses bld_atlas_strips)
        ring_a = _rect(24.0, 12.0, 0.0, 0.0)
        ring_b = _rect(24.0, 12.0, 40.0, 15.0)
        fp_a = BuildingFootprint(7201, ring_a, "apartments", 27.0, 9.0, "", 288.0, "levels")
        fp_b = BuildingFootprint(7202, ring_b, "apartments", 27.0, 9.0, "", 288.0, "levels")
        gram = classify_building_grammar(fp_a)
        m_a = build_procedural_building_mesh(ring_a, grammar=gram, height_m=27.0, lod=1)
        m_b = build_procedural_building_mesh(ring_b, grammar=classify_building_grammar(fp_b), height_m=27.0, lod=1)
        # Compare per-(floor z-band, edge) minimum strip U so we verify floor-by-floor phase differs
        def _strip_floor_u_map(mesh) -> dict[tuple[float, float, float, float], float]:
            out: dict[tuple[float, float, float, float], float] = {}
            for tri, tri_uv, mat in zip(mesh.triangles, mesh.triangle_uvs, mesh.triangle_materials):
                if mat != "bld_atlas_strips":
                    continue
                pts = [mesh.positions[vi] for vi, _ni in tri]
                zs = [p[2] for p in pts]
                z_lo, z_hi = round(min(zs), 2), round(max(zs), 2)
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                # Identify facade edge plane regardless of which diagonal triangle of the quad we hit
                x_key = round(min(xs), 1) if (max(xs) - min(xs)) < 0.05 else 999.0
                y_key = round(min(ys), 1) if (max(ys) - min(ys)) < 0.05 else 999.0
                u_min = round(min(mesh.uvs[uvi][0] for uvi in tri_uv), 4)
                key = (x_key, y_key, z_lo, z_hi)
                out[key] = min(out.get(key, u_min), u_min)
            return out

        map_a = _strip_floor_u_map(m_a)
        map_b = _strip_floor_u_map(m_b)
        assert len(map_a) >= 16  # 4 edges * >=4 LOD1 strip bands
        assert map_a != map_b
        # Confirm adjacent bands on the south facade (y == -6.0) never share the same U-phase
        south_floors = sorted((k[2], u) for k, u in map_a.items() if abs(k[1] + 6.0) < 0.05)
        assert len(south_floors) >= 4
        assert all(south_floors[i][1] != south_floors[i + 1][1] for i in range(len(south_floors) - 1))

    def test_orthodox_five_dome_has_lod1_drum_windows_and_triple_apse(self) -> None:
        ring = _rect(24.0, 20.0)
        fp = BuildingFootprint(
            5099, ring, "church", 18.0, 1.0, "Собор", 480.0, "height",
            building_tag="cathedral", religion="christian", denomination="russian_orthodox",
        )
        gram = classify_building_grammar(fp)
        m0 = build_procedural_building_mesh(ring, grammar=gram, height_m=18.0, lod=0)
        m1 = build_procedural_building_mesh(ring, grammar=gram, height_m=18.0, lod=1)
        # Triple eastern apses + 3D zakomary + drum pilasters + arched windows
        assert m0.triangle_count > 1200
        # LOD1 preserves drum windows via bld_atlas_facade
        assert "bld_atlas_facade" in set(m1.unique_materials())
        assert gram.dome_material in set(m1.unique_materials())

    @pytest.mark.parametrize(
        ("ctype", "height_m"),
        [
            ("single_dome", 22.0),
            ("five_dome", 32.0),
            ("tent_roof", 28.0),
            ("bell_tower", 60.0),
        ],
    )
    @pytest.mark.parametrize("lod", [0, 1, 2])
    def test_orthodox_church_zero_inverted_winding_all_typologies_and_lods(
        self, ctype: str, height_m: float, lod: int
    ) -> None:
        from dataclasses import replace

        from shapely.geometry import Polygon

        from ivanovo2beam.buildings.mesh import MeshBuilder, _emit_orthodox_church

        ring = _rect(24.0, 16.0)
        poly = Polygon(ring)
        fp = BuildingFootprint(
            5199, ring, "church", height_m, 1.0, "Храм", float(poly.area), "height",
            building_tag="cathedral", religion="christian", denomination="russian_orthodox",
        )
        gram = replace(classify_building_grammar(fp), church_typology=ctype, dome_material="bld_dome_blue")
        mb = MeshBuilder()
        _emit_orthodox_church(
            mb, poly, ring, grammar=gram, height_m=height_m, z_skirt=0.0, z_eave=10.0,
            wall_mat="bld_church_plaster", roof_mat="bld_roof_metal_green",
            tile_w=4.0, tile_h=4.0, roof_tw=4.0, lod=lod,
        )
        m = mb.mesh
        pos = np.asarray(m.positions, dtype=np.float64).reshape(-1, 3)
        nrms = np.asarray(m.normals, dtype=np.float64).reshape(-1, 3)
        inverted: list[str] = []
        for tri, mat in zip(m.triangles, m.triangle_materials):
            i0, i1, i2 = tri
            p0, p1, p2 = pos[i0[0]], pos[i1[0]], pos[i2[0]]
            fn = np.cross(p1 - p0, p2 - p0)
            if float(np.linalg.norm(fn)) < 1e-8:
                continue
            nv = (nrms[i0[1]] + nrms[i1[1]] + nrms[i2[1]]) / 3.0
            if float(np.dot(fn, nv)) < 0.0:
                inverted.append(mat)
        assert not inverted, f"{ctype} lod={lod} has {len(inverted)} inverted triangles: {set(inverted)}"

    def test_church_plaster_texture_is_isotropic(self) -> None:
        from ivanovo2beam.buildings.materials import _synth_church_plaster

        alb, nrm, rgh = _synth_church_plaster(256, "bld_church_plaster")
        # No vertical micro-stripes in albedo, normal, or roughness
        assert float(alb[:, :, 0].mean(axis=0).std()) < 2.0
        assert float(alb[:, :, 0].mean(axis=1).std()) < 2.0
        assert float(nrm[:, :, 0].std()) < 3.0
        assert float(nrm[:, :, 1].std()) < 3.0
        assert float(rgh.std()) < 6.0

    def test_tiered_photo_pbr_lod0_cuts_triangles_without_pillow_strips(self) -> None:
        ring = _rect(30.0, 12.0)
        fp = BuildingFootprint(
            7001, ring, "commercial", 7.0, 2.0, "", float(30.0 * 12.0), "osm",
            tags={"building": "commercial"},
        )
        gram = classify_building_grammar(fp)
        mesh_a = build_procedural_building_mesh(ring, grammar=gram, height_m=7.0, lod=0, detail_tier="A")
        mesh_b = build_procedural_building_mesh(ring, grammar=gram, height_m=7.0, lod=0, detail_tier="B")

        assert mesh_a.triangle_count >= 2.5 * mesh_b.triangle_count, (
            f"Tier B ({mesh_b.triangle_count}) must be >= 2.5x lighter than Tier A ({mesh_a.triangle_count})"
        )
        mats_b = set(mesh_b.unique_materials())
        assert "bld_glass_interiors" in mats_b
        assert any(m.startswith("bld_pbr_") for m in mats_b)
        assert "bld_atlas_strips" not in mats_b

    def test_cathedral_v2_smooth_24seg_domes_and_royal_blue_roof(self) -> None:
        from dataclasses import replace

        ring = _rect(22.0, 16.0)
        fp = BuildingFootprint(
            7002, ring, "church", 32.0, 1.0, "Преображенский собор", float(22.0 * 16.0), "height",
            building_tag="cathedral", religion="christian", denomination="russian_orthodox",
        )
        gram = replace(classify_building_grammar(fp), church_typology="five_dome", dome_material="bld_dome_blue")
        m0 = build_procedural_building_mesh(ring, grammar=gram, height_m=32.0, lod=0)
        mats = set(m0.unique_materials())
        assert "bld_pbr_plaster_church" in mats
        assert "bld_pbr_roof_metal_blue" in mats
        assert "bld_dome_blue" in mats
        assert "bld_dome_gold" in mats
        # Verify smooth per-vertex normals on onion domes (different normal indices across a dome triangle)
        smooth_dome_tris = sum(
            1
            for tri, mat in zip(m0.triangles, m0.triangle_materials)
            if mat == "bld_dome_blue" and len({tri[0][1], tri[1][1], tri[2][1]}) >= 2
        )
        assert smooth_dome_tris >= 200, f"Expected smooth 24-seg dome triangles, got {smooth_dome_tris}"
        # Zero inverted triangles
        pos = np.asarray(m0.positions, dtype=np.float64).reshape(-1, 3)
        nrms = np.asarray(m0.normals, dtype=np.float64).reshape(-1, 3)
        for tri in m0.triangles:
            p0, p1, p2 = pos[tri[0][0]], pos[tri[1][0]], pos[tri[2][0]]
            fn = np.cross(p1 - p0, p2 - p0)
            if float(np.linalg.norm(fn)) < 1e-8:
                continue
            nv = (nrms[tri[0][1]] + nrms[tri[1][1]] + nrms[tri[2][1]]) / 3.0
            assert float(np.dot(fn, nv)) >= 0.0
