"""Tests for urban dressing (curbs, sidewalks, bus pads, aprons, C1/C2 delineators)
and orphan/zigzag fence filtering + Russian building material contrast.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

from ivanovo2beam.buildings.fences import (
    FenceSegment,
    extract_osm_barriers,
    filter_valid_yard_fences,
    generate_private_sector_yards,
)
from ivanovo2beam.buildings.footprints import BuildingFootprint
from ivanovo2beam.buildings.grammar import classify_building_grammar
from ivanovo2beam.buildings.materials import write_building_textures
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData, OsmWay
from ivanovo2beam.roads.semantics import (
    BusBayAnchorIR,
    BusStopIR,
    CarriagewayEdgeIR,
    ConfidenceLevel,
    DrivewayAnchorIR,
    LaneDirection,
    LaneSpec,
    PedestrianCrossingIR,
    ReservationKind,
    RoadNetworkIR,
    RoadRole,
    RoadSegmentIR,
    RuleProvenance,
    SettlementZoneIR,
    SidewalkCorridorIR,
    SpatialReservationIndex,
    UrbanExportIR,
)
from ivanovo2beam.urban import (
    DEFAULT_CHUNK_SIZE_M,
    URBAN_MATERIALS,
    UrbanDressingStats,
    build_urban_materials_json,
    export_urban_dressing,
)

COLLADA_NS = "{http://www.collada.org/2005/11/COLLADASchema}"
BBOX = BBox(west=40.8, south=56.8, east=41.5, north=57.1)


def _rect_ring(w: float, h: float, x0: float = 0.0, y0: float = 0.0) -> np.ndarray:
    return np.array(
        [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h], [x0, y0]],
        dtype=np.float64,
    )


def _make_segment(
    seg_id: str,
    osm_way_id: int,
    pts_xy: list[tuple[float, float]],
    *,
    role: str = RoadRole.URBAN_STREET.value,
    highway: str = "residential",
    width_m: float = 7.0,
    bridge: bool = False,
    in_settlement: bool = True,
) -> RoadSegmentIR:
    arr = np.asarray(pts_xy, dtype=np.float64)
    deltas = np.diff(arr, axis=0)
    length_m = float(np.sum(np.hypot(deltas[:, 0], deltas[:, 1])))
    prov = RuleProvenance("test", ConfidenceLevel.EXPLICIT, "test segment", osm_way_id)
    speed = 60.0 if in_settlement else 90.0
    lane_w = width_m * 0.5
    return RoadSegmentIR(
        segment_id=seg_id,
        osm_way_id=osm_way_id,
        start_node_id=osm_way_id * 10 + 1,
        end_node_id=osm_way_id * 10 + 2,
        node_ids=tuple(osm_way_id * 10 + i + 1 for i in range(len(pts_xy))),
        points_xy=arr,
        points_z=None,
        length_m=length_m,
        highway=highway,
        role=role,
        surface="asphalt",
        paved=True,
        drivable=True,
        bridge=bridge,
        tunnel=False,
        layer=1 if bridge else 0,
        oneway=False,
        roundabout=False,
        divided=False,
        width_m=width_m,
        lanes_forward=1,
        lanes_backward=1,
        lanes=(
            LaneSpec(0, 0, LaneDirection.FORWARD.value, ("through",), speed, lane_w, False, False, prov),
            LaneSpec(1, 0, LaneDirection.BACKWARD.value, ("through",), speed, lane_w, False, False, prov),
        ),
        speed_limit_kph=speed,
        overtaking_zones=(),
        marking_zones=(),
        in_settlement=in_settlement,
        settlement_name="Иваново" if in_settlement else "",
        settlement_kind="city" if in_settlement else "",
        road_ref="",
        street_name="ул. Ленина",
        priority_rank=50,
    )


def _make_urban_and_network() -> tuple[RoadNetworkIR, list[BuildingFootprint]]:
    res_idx = SpatialReservationIndex(cell_size_m=16.0)
    # Main east-west urban avenue x = 0..450, y = 0 (with a bridge segment 200..260 and junction at x=120)
    seg_w = _make_segment("seg_w", 101, [(0.0, 0.0), (120.0, 0.0)], role=RoadRole.ARTERIAL.value, highway="primary", width_m=8.0)
    seg_e = _make_segment("seg_e", 102, [(120.0, 0.0), (200.0, 0.0)], role=RoadRole.ARTERIAL.value, highway="primary", width_m=8.0)
    seg_br = _make_segment("seg_br", 103, [(200.0, 0.0), (260.0, 0.0)], role=RoadRole.ARTERIAL.value, highway="primary", width_m=8.0, bridge=True)
    # Side street heading north from junction x=120, y=0..90
    seg_n = _make_segment("seg_n", 104, [(120.0, 0.0), (120.0, 90.0)], role=RoadRole.RESIDENTIAL.value, highway="residential", width_m=6.0)
    # Rural highway far east x=650..1150 with a gentle curve for delineator posts
    curve_pts = [
        (650.0, 0.0),
        (720.0, 0.0),
        (790.0, 12.0),
        (860.0, 36.0),
        (930.0, 68.0),
        (1020.0, 88.0),
        (1140.0, 92.0),
    ]
    seg_rural = _make_segment(
        "seg_rural",
        105,
        curve_pts,
        role=RoadRole.HIGHWAY.value,
        highway="trunk",
        width_m=9.0,
        in_settlement=False,
    )
    seg_r_bridge = _make_segment(
        "seg_rbr",
        106,
        [(1140.0, 92.0), (1190.0, 92.0)],
        role=RoadRole.HIGHWAY.value,
        highway="trunk",
        width_m=9.0,
        bridge=True,
        in_settlement=False,
    )

    segments = (seg_w, seg_e, seg_br, seg_n, seg_rural, seg_r_bridge)
    for seg in segments:
        kind = ReservationKind.BRIDGE.value if seg.bridge else ReservationKind.CARRIAGEWAY.value
        res_idx.reserve_polyline(f"road_{seg.segment_id}", kind, seg.points_xy, seg.half_width_m, layer=seg.layer, owner_id=seg.segment_id)

    cw_edges = (
        CarriagewayEdgeIR("seg_w", "left", np.array([[0.0, 4.0], [120.0, 4.0]]), 0.2, True, False, True, "raised"),
        CarriagewayEdgeIR("seg_w", "right", np.array([[0.0, -4.0], [120.0, -4.0]]), 0.2, True, False, True, "raised"),
        CarriagewayEdgeIR("seg_e", "left", np.array([[120.0, 4.0], [200.0, 4.0]]), 0.2, True, False, True, "raised"),
        CarriagewayEdgeIR("seg_e", "right", np.array([[120.0, -4.0], [200.0, -4.0]]), 0.2, True, False, True, "raised"),
        CarriagewayEdgeIR("seg_br", "left", np.array([[200.0, 4.0], [260.0, 4.0]]), 0.0, False, True, True, "none"),
        CarriagewayEdgeIR("seg_n", "left", np.array([[117.0, 0.0], [117.0, 90.0]]), 0.2, True, False, True, "raised"),
        CarriagewayEdgeIR("seg_n", "right", np.array([[123.0, 0.0], [123.0, 90.0]]), 0.2, True, False, True, "raised"),
    )

    # Crosswalk across seg_w at x=50..54, y=-4..+4
    cw_poly = ((50.0, -4.5), (54.0, -4.5), (54.0, 4.5), (50.0, 4.5))
    res_idx.reserve_polygon("cw_1", ReservationKind.CROSSWALK.value, cw_poly, owner_id="seg_w")
    crosswalk = PedestrianCrossingIR(
        "cw_1", None, "seg_w", 52.0, (52.0, 0.0), (0.0, 1.0), 4.0, "uncontrolled", True, False, "1.14.1", ("5.19.1",), cw_poly,
        RuleProvenance("test", ConfidenceLevel.EXPLICIT, "crosswalk"),
    )

    # Junction box at (120, 0)
    j_poly = ((112.0, -6.0), (128.0, -6.0), (128.0, 8.0), (112.0, 8.0))

    # Bus stop on seg_e right side at x=165, y = -(4.0 + 1.8) = -5.8
    bus_stop = BusStopIR(
        "bus_1", None, "seg_e", 45.0, (165.0, -5.8), "right", (1.0, 0.0), "Остановка", True, True, "5.16", "1.17.1",
        RuleProvenance("test", ConfidenceLevel.EXPLICIT, "bus stop"),
    )
    res_idx.reserve_circle("bus_1", ReservationKind.BUS_STOP.value, 165.0, -5.8, 2.0, owner_id="seg_e")

    # Guardrail along part of rural highway to ensure delineator posts skip occupied guardrail spans
    res_idx.reserve_polyline("gr_test", ReservationKind.GUARDRAIL.value, np.array([[780.0, 5.0], [820.0, 14.0]]), 0.4)

    urban = UrbanExportIR(
        carriageway_edges=cw_edges,
        crosswalk_polys=(cw_poly,),
        junction_polys=(j_poly,),
        island_polys=(),
        sidewalk_corridors=(
            SidewalkCorridorIR("sw_w_L", "seg_w", "left", np.array([[0.0, 6.5], [120.0, 6.5]]), 2.0, 1.5),
        ),
        driveway_anchors=(
            DrivewayAnchorIR("drv_1", "seg_w", (85.0, 4.0), (0.0, 1.0), 3.5, "driveway", 4.5),
        ),
        bus_bay_anchors=(
            BusBayAnchorIR("bay_bus_1", "bus_1", "seg_e", (165.0, -5.8), (1.0, 0.0), "right", 14.0, 3.0),
        ),
        reservation_index=res_idx,
    )

    net = RoadNetworkIR(
        segments=segments,
        junctions=(),
        crosswalks=(crosswalk,),
        bus_stops=(bus_stop,),
        level_crossings=(),
        settlements=(
            SettlementZoneIR(
                "s_iv", 1, "Иваново", "city",
                ((-10.0, -50.0), (300.0, -50.0), (300.0, 120.0), (-10.0, 120.0)),
                (-10.0, -50.0, 300.0, 120.0), 60.0, True,
                RuleProvenance("test", ConfidenceLevel.EXPLICIT, "city"),
            ),
        ),
        rules=(),
        turn_restrictions=(),
        urban=urban,
    )

    buildings = [
        # 5-story apartment block north of seg_w -> gets courtyard apron + entry walkway
        BuildingFootprint(1001, _rect_ring(36.0, 14.0, 20.0, 12.0), "apartments", 15.0, 5.0, "Дом 1", 504.0, "levels"),
        # 3-story civic school south of seg_w -> gets courtyard apron
        BuildingFootprint(1002, _rect_ring(28.0, 18.0, 20.0, -32.0), "school", 10.8, 3.0, "Школа", 504.0, "levels"),
        # Small rural shed near rural highway -> should NOT get apartment courtyard apron
        BuildingFootprint(1003, _rect_ring(5.0, 4.0, 700.0, 25.0), "shed", 2.6, 1.0, "", 20.0, "default"),
    ]
    return net, buildings


class TestUrbanDressingExport:
    @pytest.mark.parametrize("reverse", [False, True])
    def test_shop_entrance_faces_street_not_courtyard(self, tmp_path: Path, reverse: bool) -> None:
        from types import SimpleNamespace

        from ivanovo2beam.urban.dressing import export_street_frontages

        ring = _rect_ring(24, 10, 30, 18)
        shop = BuildingFootprint(
            603, ring[::-1] if reverse else ring, "commercial", 7.2, 2, "", 240, "levels", shop="bakery",
        )
        street = SimpleNamespace(
            points=[(15, 5), (80, 5)], highway="residential", width_m=7.0, name="Советская улица",
            drivable=True, bridge=False, tunnel=False,
        )
        build = SimpleNamespace(origin_x=0, origin_y=0, cell_size_m=1, elevations=np.full((100, 100), 117.5))
        objs, count = export_street_frontages([shop], [street], terrain_build=build, level_id="test", level_dir=tmp_path)
        assert count == 1
        (obj,) = objs
        root = ET.parse(tmp_path / obj["shapeName"].removeprefix("/levels/test/"))
        pos = root.find(f".//{COLLADA_NS}geometry[1]//{COLLADA_NS}float_array")
        vertices = np.fromstring(pos.text, sep=" ").reshape(-1, 3) + obj["position"]
        assert vertices[:, 1].max() == pytest.approx(18)
        assert 15 < vertices[:, 1].min() < 17.5
        assert vertices[:, 2].min() < 117.5 < vertices[:, 2].max() - 3
        assert obj["collisionType"] == "None"
        # A detached storefront must not survive the loss of its host at the terrain boundary.
        cropped, _ = export_street_frontages(
            [shop], [street], terrain_build=build, level_id="test", level_dir=tmp_path, terrain_bounds=(0, 0, 50, 50),
        )
        assert not cropped

    def test_shop_lightbox_letters_are_lit_but_frame_is_not(self, tmp_path: Path) -> None:
        from PIL import Image

        from ivanovo2beam.urban.dressing import _FRONTAGE_UVS

        net, _ = _make_urban_and_network()
        shop = BuildingFootprint(704, _rect_ring(20, 10, 30, 16), "commercial", 7.2, 2, "", 200, "levels", shop="florist")
        objects, stats = export_urban_dressing(net, buildings=[shop], level_dir=tmp_path, tex_size=64)
        assert stats.street_frontages == 1
        folder = tmp_path / "art" / "shapes" / "urban" / "frontages"
        materials = json.loads((folder / "main.materials.json").read_text())
        (key,) = materials
        stage = materials[key]["Stages"][0]
        assert any(
            key in (tmp_path / obj["shapeName"].removeprefix("/levels/level/")).read_text(encoding="utf-8")
            for obj in objects
        )
        with Image.open(tmp_path / stage["emissiveMap"].removeprefix("/levels/level/")) as light:
            pixels = np.asarray(light)

        def brightness(region: str) -> np.ndarray:
            u0, v0, u1, v1 = _FRONTAGE_UVS[region]
            h, w = pixels.shape[:2]
            return pixels[round(h * (1 - v1)):round(h * (1 - v0)), round(w * u0):round(w * u1), 0]

        lettering = brightness("ЦВЕТЫ")
        assert 0.05 < np.mean(lettering > 200) < 0.6
        assert brightness("metal").max() == 0

    def test_shop_rejects_occluded_and_tight_frontages(self, tmp_path: Path) -> None:
        net, _ = _make_urban_and_network()
        buildings = [
            BuildingFootprint(704, _rect_ring(20, 10, 30, 16), "commercial", 7.2, 2, "", 200, "levels", shop="florist"),
            BuildingFootprint(705, _rect_ring(26, 6, 27, 7), "garage", 3.2, 1, "", 156, "levels"),
            BuildingFootprint(706, _rect_ring(15, 8, 60, 5), "commercial", 7.2, 2, "", 120, "levels", shop="bakery"),
        ]
        _, stats = export_urban_dressing(net, buildings=buildings, level_dir=tmp_path, generate_textures=False)
        assert stats.street_frontages == 0

    def test_500m_chunks_lods_colmesh_and_materials(self, tmp_path: Path) -> None:
        net, buildings = _make_urban_and_network()
        assert DEFAULT_CHUNK_SIZE_M == 750.0

        # Sloped terrain z = 100 + 0.02 * x
        def slope_z(x: float, _y: float) -> float:
            return 100.0 + 0.02 * x

        objects, stats = export_urban_dressing(
            net,
            buildings=buildings,
            terrain_sampler=slope_z,
            level_id="test_lvl",
            level_dir=tmp_path,
            tex_size=64,
        )
        assert isinstance(stats, UrbanDressingStats)
        assert stats.chunks >= 2
        assert stats.curb_segments > 0
        assert stats.sidewalk_segments > 0
        assert stats.bus_stop_pads == 1
        assert stats.courtyard_aprons == 2
        assert stats.entry_walkways >= 1
        assert stats.delineator_posts >= 4
        assert stats.max_batches_per_chunk <= 16
        assert len(objects) == stats.chunks

        prefix = "/levels/test_lvl/"
        for obj in objects:
            assert obj["class"] == "TSStatic"
            assert obj["__parent"] == "urban_dressing"
            assert obj["shapeName"].startswith(f"{prefix}art/shapes/urban/urban_chunk_")
            assert obj["collisionType"] == "Collision Mesh"
            assert obj["meshCulling"] is True
            assert obj["useInstanceRenderData"] is True

            dae_path = tmp_path / obj["shapeName"].removeprefix(prefix)
            assert dae_path.is_file()
            root = ET.fromstring(dae_path.read_text(encoding="utf-8"))
            assert root.tag == f"{COLLADA_NS}COLLADA"
            up = root.find(f"{COLLADA_NS}asset/{COLLADA_NS}up_axis")
            assert up is not None and up.text == "Z_UP"

            node_ids = {n.attrib.get("id") for n in root.findall(f".//{COLLADA_NS}node")}
            assert "Colmesh-1" in node_ids
            assert "nulldetail3" in node_ids
            assert any(nid and nid.endswith("_a60") for nid in node_ids)
            assert any(nid and nid.endswith("_a18") for nid in node_ids)

            geoms = root.findall(f".//{COLLADA_NS}geometry")
            assert len(geoms) == 3  # LOD0(60), LOD1(18), Colmesh-1
            lod0_tris = sum(int(t.attrib["count"]) for t in geoms[0].findall(f".//{COLLADA_NS}triangles"))
            lod1_tris = sum(int(t.attrib["count"]) for t in geoms[1].findall(f".//{COLLADA_NS}triangles"))
            col_tris = sum(int(t.attrib["count"]) for t in geoms[2].findall(f".//{COLLADA_NS}triangles"))
            assert 0 < lod1_tris <= lod0_tris
            assert col_tris > 0

        # Verify main.materials.json & all referenced textures exist on disk
        mat_path = tmp_path / "art" / "shapes" / "urban" / "main.materials.json"
        assert mat_path.is_file()
        mats = json.loads(mat_path.read_text(encoding="utf-8"))
        assert set(URBAN_MATERIALS).issubset(set(mats))
        for shared_key in (
            "urb_courtyard_epdm_red",
            "urb_courtyard_epdm_slate",
            "urb_courtyard_sand",
            "urb_courtyard_timber",
            "urb_courtyard_metal_dark",
            "urb_courtyard_metal_painted",
        ):
            assert shared_key in mats
        for key, entry in mats.items():
            assert entry["version"] == 1.5
            stage = entry["Stages"][0]
            for slot in ("baseColorMap", "normalMap", "roughnessMap"):
                tex_vfs = stage[slot]
                assert tex_vfs.startswith(f"{prefix}art/shapes/urban/") or tex_vfs.startswith("/assets/materials/")
                if tex_vfs.startswith(prefix):
                    assert (tmp_path / tex_vfs.removeprefix(prefix)).is_file(), f"missing {tex_vfs} for {key}"

    def test_bridge_junction_and_crosswalk_exclusions_and_slope_snapping(self, tmp_path: Path) -> None:
        net, buildings = _make_urban_and_network()

        def slope_z(x: float, y: float) -> float:
            return 50.0 + 0.05 * x + 0.01 * y

        objects, _ = export_urban_dressing(
            net.urban,
            network_ir=net,
            buildings=buildings,
            terrain_sampler=slope_z,
            level_id="excl_lvl",
            level_dir=tmp_path,
            generate_textures=False,
        )
        # Inspect chunk_0_0 (covers 0..500 m)
        c0 = next(o for o in objects if o["name"] == "urban_chunk_0_0")
        cx, cy = c0["position"][0], c0["position"][1]
        dae = tmp_path / c0["shapeName"].removeprefix("/levels/excl_lvl/")
        root = ET.fromstring(dae.read_text(encoding="utf-8"))
        pos_el = root.find(f".//{COLLADA_NS}geometry[1]//{COLLADA_NS}float_array")
        assert pos_el is not None and pos_el.text
        vals = [float(v) for v in pos_el.text.split()]
        pts_world = [(cx + vals[i], cy + vals[i + 1], vals[i + 2]) for i in range(0, len(vals), 3)]

        # 1. No urban dressing vertices inside the bridge deck [202..258] x [-4.5..4.5]
        bridge_intrusions = [p for p in pts_world if 202.0 <= p[0] <= 258.0 and abs(p[1]) <= 4.5]
        assert not bridge_intrusions, f"urban geometry intruded on bridge: {bridge_intrusions[:3]}"

        # 2. No urban dressing vertices inside the intersection carriageway box [115..125] x [-3.5..3.5]
        junc_intrusions = [p for p in pts_world if 115.0 <= p[0] <= 125.0 and -3.5 <= p[1] <= 3.5]
        assert not junc_intrusions, f"urban geometry intruded on junction: {junc_intrusions[:3]}"

        # 3. Every vertex z tracks slope_z within [-1.60, +4.30] (dynamic max(0.65, relief+0.35) slab skirt on 5% slope up to 4.14 m lamp post)
        for wx, wy, wz in pts_world:
            gz = slope_z(wx, wy)
            assert gz - 1.60 <= wz <= gz + 4.30

    def test_delineator_posts_clear_carriageways_and_deterministic_output(self, tmp_path: Path) -> None:
        net, buildings = _make_urban_and_network()
        objs_a, stats_a = export_urban_dressing(
            net, buildings=buildings, level_id="det", level_dir=tmp_path / "a", tex_size=64
        )
        objs_b, stats_b = export_urban_dressing(
            net, buildings=buildings, level_id="det", level_dir=tmp_path / "b", tex_size=64
        )
        assert stats_a.delineator_posts == stats_b.delineator_posts
        assert [o["persistentId"] for o in objs_a] == [o["persistentId"] for o in objs_b]
        for o in objs_a:
            rel = o["shapeName"].removeprefix("/levels/det/")
            assert (tmp_path / "a" / rel).read_bytes() == (tmp_path / "b" / rel).read_bytes()

        # Verify rural chunk (chunk_1_0 / chunk_2_0) has posts outside rural trunk carriageway
        rural_seg = next(s for s in net.segments if s.segment_id == "seg_rural")
        rural_line = LineString(rural_seg.points_xy)
        for o in objs_a:
            if o["name"] == "urban_chunk_0_0":
                continue
            cx, cy = o["position"][0], o["position"][1]
            root = ET.fromstring((tmp_path / "a" / o["shapeName"].removeprefix("/levels/det/")).read_text(encoding="utf-8"))
            pos_el = root.find(f".//{COLLADA_NS}geometry[1]//{COLLADA_NS}float_array")
            assert pos_el is not None and pos_el.text
            vals = [float(v) for v in pos_el.text.split()]
            for i in range(0, len(vals), 3):
                wx, wy = cx + vals[i], cy + vals[i + 1]
                assert rural_line.distance(Point(wx, wy)) >= rural_seg.half_width_m + 0.6

    def test_empty_inputs_write_nothing(self, tmp_path: Path) -> None:
        objs, stats = export_urban_dressing(None, level_id="empty", level_dir=tmp_path)
        assert objs == []
        assert stats.chunks == 0
        assert not (tmp_path / "art" / "shapes" / "urban").exists()


class TestFenceFilteringAndMaterialContrast:
    class _DummyRoad:
        def __init__(self, points, width_m: float = 6.0, highway: str = "residential", drivable: bool = True) -> None:
            self.points = np.asarray(points, dtype=np.float64)
            self.width_m = width_m
            self.highway = highway
            self.drivable = drivable

    def test_all_valid_osm_barriers_retained_with_russian_styles_while_zigzags_and_roads_filtered(self) -> None:
        proj = make_projection(BBOX, origin_lon=41.0, origin_lat=56.95)
        # Build OsmData containing barriers across diverse Russian urban landuses + zigzag noise + road crossing:
        # 1) Private house at (10..20, 10..18) + yard fence (way 2)
        # 2) Open-field / railway perimeter fence at (150..180, 150..165) (way 3) -> retained!
        # 3) Stair-step zigzag artifact (way 4) -> still dropped!
        # 4) Industrial warehouse (80..110, 10..30) + concrete wall (way 6) -> ПО-2 concrete diamond panel (2.2 m)!
        # 5) School / park (130..160, 10..30) + fence (way 8) -> wrought-steel vertical picket railing (1.5 m)!
        # 6) Apartment block (180..210, 10..26) + yard fence (way 10) -> low Russian tubular yard railing (0.75 m)!
        # 7) Clipped hedge (way 11) -> fence_hedge (1.35 m)!
        # 8) Fence crossing straight over drivable road at y=-5..+5 -> clipped strictly clear of road!
        shapes = [
            ([(10.0, 10.0), (20.0, 10.0), (20.0, 18.0), (10.0, 18.0), (10.0, 10.0)], {"building": "house"}),
            ([(6.0, 6.0), (24.0, 6.0), (24.0, 22.0), (6.0, 22.0)], {"barrier": "fence"}),
            ([(150.0, 150.0), (180.0, 150.0), (180.0, 165.0)], {"barrier": "fence"}),
            (
                [(10.0, 24.0), (14.0, 24.0), (14.0, 28.0), (18.0, 28.0), (18.0, 32.0), (22.0, 32.0)],
                {"barrier": "fence"},
            ),
            ([(80.0, 10.0), (110.0, 10.0), (110.0, 30.0), (80.0, 30.0), (80.0, 10.0)], {"building": "industrial"}),
            ([(76.0, 8.0), (114.0, 8.0), (114.0, 34.0)], {"barrier": "wall"}),
            ([(130.0, 10.0), (160.0, 10.0), (160.0, 30.0), (130.0, 30.0), (130.0, 10.0)], {"building": "school"}),
            ([(126.0, 8.0), (164.0, 8.0), (164.0, 34.0)], {"barrier": "fence"}),
            (
                [(180.0, 10.0), (210.0, 10.0), (210.0, 26.0), (180.0, 26.0), (180.0, 10.0)],
                {"building": "apartments", "building:levels": "5"},
            ),
            ([(176.0, 8.0), (214.0, 8.0), (214.0, 28.0)], {"barrier": "fence"}),
            ([(35.0, 12.0), (55.0, 12.0)], {"barrier": "hedge"}),
            ([(50.0, -4.0), (50.0, 4.0)], {"barrier": "fence"}),
        ]
        nodes: dict[int, tuple[float, float]] = {}
        ways: list[OsmWay] = []
        nid = 1
        for wid, (coords, tags) in enumerate(shapes, start=1):
            refs = []
            for x, y in coords:
                lon, lat = proj.world_to_geo(x, y)
                nodes[nid] = (lon, lat)
                refs.append(nid)
                nid += 1
            ways.append(OsmWay(id=wid, nodes=tuple(refs), tags=tags))
        osm = OsmData(nodes=nodes, node_tags={}, ways=ways, relations=[], source="test")
        road = self._DummyRoad([[-20.0, 0.0], [230.0, 0.0]], width_m=6.0)

        barriers = extract_osm_barriers(osm, proj, roads=[road])
        by_id = {b.osm_id: b for b in barriers}

        # All 6 valid non-road barriers survive; zigzag (way 4) and road-crossing stub (way 12) are dropped!
        assert set(by_id) == {2, 3, 6, 8, 10, 11}
        assert by_id[6].style == "fence_concrete_po2"
        assert by_id[6].height_m == pytest.approx(2.2)
        assert by_id[8].style == "fence_wrought_picket"
        assert by_id[8].height_m == pytest.approx(1.5)
        assert by_id[10].style == "fence_yard_railing"
        assert by_id[10].height_m == pytest.approx(0.75)
        assert by_id[11].style == "fence_hedge"
        assert by_id[11].height_m == pytest.approx(1.35)

    def test_filter_valid_yard_fences_drops_junction_and_isolated_fragments(self) -> None:
        house = BuildingFootprint(1, _rect_ring(10.0, 8.0, 10.0, 10.0), "house", 3.6, 1.0, "", 80.0, "default")
        road = self._DummyRoad([[0.0, 0.0], [100.0, 0.0]], width_m=6.0)
        j_poly = [(8.0, -4.0), (22.0, -4.0), (22.0, 8.0), (8.0, 8.0)]

        valid_seg = FenceSegment(10, np.array([[7.0, 10.0], [7.0, 22.0], [23.0, 22.0]]), "fence_wood_picket", 1.5)
        orphan_seg = FenceSegment(11, np.array([[90.0, 80.0], [110.0, 80.0]]), "fence_wood_solid", 1.8)
        zigzag_seg = FenceSegment(
            12,
            np.array([[10.0, 19.0], [13.0, 19.0], [13.0, 22.0], [16.0, 22.0], [16.0, 25.0]]),
            "fence_profnastil_galv",
            2.0,
        )
        road_crossing_seg = FenceSegment(13, np.array([[15.0, -3.0], [15.0, 7.0]]), "fence_wood_solid", 1.8)

        kept = filter_valid_yard_fences(
            [valid_seg, orphan_seg, zigzag_seg, road_crossing_seg],
            buildings=[house],
            roads=[road],
            junction_polys=[j_poly],
        )
        assert [s.osm_id for s in kept] == [10]

    def test_synthetic_yards_skip_isolated_remote_houses(self) -> None:
        road = self._DummyRoad([[0.0, 0.0], [50.0, 0.0]], width_m=6.0)
        near_h = BuildingFootprint(201, _rect_ring(10.0, 8.0, 10.0, 10.0), "house", 3.6, 1.0, "", 80.0, "default")
        far_h = BuildingFootprint(202, _rect_ring(10.0, 8.0, 10.0, 120.0), "house", 3.6, 1.0, "", 80.0, "default")
        grams = {b.osm_id: classify_building_grammar(b) for b in (near_h, far_h)}
        yards = generate_private_sector_yards([near_h, far_h], grams, roads=[road])
        assert [y.owner_osm_id for y in yards] == [201]

    def test_russian_building_materials_have_warm_brick_ochre_panel_contrast(self, tmp_path: Path) -> None:
        shapes = tmp_path / "bld"
        write_building_textures(shapes, tex_size=128, atlas_size=512)
        # Ensure Khrushchevka brick has warmer red-ochre channel bias than precast concrete panel
        try:
            from tests.test_building_materials import _decode_png
        except ModuleNotFoundError:
            from test_building_materials import _decode_png

        kh = _decode_png(shapes / "t_bld_brick_khrushchevka_b.color.png").astype(np.float32)
        pan = _decode_png(shapes / "t_bld_concrete_panel_b.color.png").astype(np.float32)
        plaster = _decode_png(shapes / "t_bld_plaster_civic_b.color.png").astype(np.float32)
        plinth = _decode_png(shapes / "t_bld_plinth_stone_b.color.png").astype(np.float32)

        kh_warmth = float(np.mean(kh[..., 0] - kh[..., 2]))
        pan_warmth = float(np.mean(pan[..., 0] - pan[..., 2]))
        plaster_warmth = float(np.mean(plaster[..., 0] - plaster[..., 2]))
        assert kh_warmth > pan_warmth + 12.0
        assert plaster_warmth > 20.0
        # Plinth should be weathered dark stone (tsokol, not crushed near-black)
        assert 65.0 < float(np.mean(plinth)) < 160.0

    def test_pedestrian_guardrails_benches_bins_and_yard_bollards_in_urban_chunks(self, tmp_path: Path) -> None:
        net, buildings = _make_urban_and_network()
        objects, stats = export_urban_dressing(
            net,
            buildings=buildings,
            terrain_sampler=lambda _x, _y: 100.0,
            level_id="street_life_lvl",
            level_dir=tmp_path,
            tex_size=64,
        )
        assert "urb_ped_guardrail" in URBAN_MATERIALS
        assert stats.ped_guardrail_bays >= 4
        assert stats.benches >= 1
        assert stats.trash_bins >= 1
        assert stats.yard_bollards >= 2
        assert stats.max_batches_per_chunk <= 16

        mat_doc = json.loads((tmp_path / "art" / "shapes" / "urban" / "main.materials.json").read_text(encoding="utf-8"))
        assert "urb_ped_guardrail" in mat_doc

        # Verify crosswalk dropped-curb opening [58..62] x [-4..4] stays clear of pedestrian guardrail posts
        c0 = next(o for o in objects if o["name"] == "urban_chunk_0_0")
        cx, cy = c0["position"][0], c0["position"][1]
        dae = tmp_path / c0["shapeName"].removeprefix("/levels/street_life_lvl/")
        root = ET.fromstring(dae.read_text(encoding="utf-8"))
        pos_el = root.find(f".//{COLLADA_NS}geometry[1]//{COLLADA_NS}float_array")
        assert pos_el is not None and pos_el.text
        vals = [float(v) for v in pos_el.text.split()]
        rail_pts = [
            (cx + vals[i], cy + vals[i + 1], vals[i + 2])
            for i in range(0, len(vals), 3)
            if 100.50 <= vals[i + 2] <= 100.98 and 58.2 <= cx + vals[i] <= 61.8 and abs(cy + vals[i + 1]) <= 4.2
        ]
        assert not rail_pts, f"Pedestrian guardrail intruded into crosswalk opening: {rail_pts[:3]}"


class TestUrbanFabricStitchingAndAzs:
    def test_gutter_apron_curb_ramps_and_bus_sidewalk_connector(self, tmp_path: Path) -> None:
        from dataclasses import replace as _dc_replace

        net, buildings = _make_urban_and_network()
        # Add a setback sidewalk behind bus_1 (y=-9.5 vs pad outer edge y=-7.3) to verify pedestrian connector
        sw_behind_bus = SidewalkCorridorIR("sw_e_R_setback", "seg_e", "right", np.array([[140.0, -9.5], [190.0, -9.5]]), 2.0, 5.5)
        net = _dc_replace(
            net,
            urban=_dc_replace(
                net.urban,
                sidewalk_corridors=(*net.urban.sidewalk_corridors, sw_behind_bus),
            ),
        )
        objects, stats = export_urban_dressing(
            net,
            buildings=buildings,
            terrain_sampler=lambda _x, _y: 100.0,
            level_id="stitch_lvl",
            level_dir=tmp_path,
            generate_textures=False,
        )
        assert stats.bus_connectors >= 1
        c0 = next(o for o in objects if o["name"] == "urban_chunk_0_0")
        cx, cy = c0["position"][0], c0["position"][1]
        dae = tmp_path / c0["shapeName"].removeprefix("/levels/stitch_lvl/")
        root = ET.fromstring(dae.read_text(encoding="utf-8"))
        pos_el = root.find(f".//{COLLADA_NS}geometry[1]//{COLLADA_NS}float_array")
        assert pos_el is not None and pos_el.text
        vals = [float(v) for v in pos_el.text.split()]
        pts = [(cx + vals[i], cy + vals[i + 1], vals[i + 2]) for i in range(0, len(vals), 3)]

        # Gutter apron on seg_w left edge (y=4.0) extends -0.20 m inward to y=3.80 at ~ground z
        gutter_pts = [p for p in pts if 10.0 <= p[0] <= 40.0 and 3.78 <= p[1] <= 3.85 and 99.98 <= p[2] <= 100.02]
        assert gutter_pts, "Expected 0.25 m concrete gutter apron extending -0.20 m inward beneath DecalRoad edge"

        # Curb ramp near crosswalk cut (x ~ 49.65, y ~ 4.08..4.20) tapers down to ~100.02 (0.02 m above ground)
        ramp_low_pts = [p for p in pts if 49.0 <= p[0] <= 50.2 and 4.04 <= p[1] <= 4.25 and 100.01 <= p[2] <= 100.04]
        assert ramp_low_pts, "Expected smoothly tapered 0.02 m curb drop at crosswalk cut"

    def test_private_driveways_azs_landuse_aprons_and_local_overrides(self, tmp_path: Path) -> None:
        proj = make_projection(BBOX, origin_lon=41.0, origin_lat=56.95)
        net, base_buildings = _make_urban_and_network()

        # Private-sector house facing seg_w from y=14..22 (x=68..78) -> generates yard + gate_anchor + 3.6 m driveway
        priv_house = BuildingFootprint(2001, _rect_ring(10.0, 8.0, 68.0, 14.0), "house", 3.6, 1.0, "", 80.0, "default")
        # Industrial hall -> gets industrial apron
        ind_hall = BuildingFootprint(2002, _rect_ring(24.0, 14.0, 150.0, 18.0), "industrial", 8.0, 2.0, "", 336.0, "levels")
        # Commercial building -> excluded via local_overrides
        comm_excl = BuildingFootprint(2003, _rect_ring(14.0, 10.0, 85.0, -24.0), "commercial", 4.5, 1.0, "", 140.0, "default")

        grams = {priv_house.osm_id: classify_building_grammar(priv_house)}
        road_proxy = TestFenceFilteringAndMaterialContrast._DummyRoad([[0.0, 0.0], [200.0, 0.0]], width_m=8.0)
        yards = generate_private_sector_yards([priv_house], grams, roads=[road_proxy])
        assert len(yards) == 1
        assert yards[0].gate_anchor is not None

        # Verify no non-gate fence blocks the sole driveway corridor
        gx, gy = yards[0].gate_anchor
        drv_line = LineString([(gx, gy), (gx, 4.0)])
        for seg in yards[0].fences:
            if not seg.has_gate:
                assert not LineString(seg.points).intersects(drv_line), "Fence blocked sole driveway!"

        # OSM data with two real amenity=fuel stations: one node and one closed way
        fuel_node_lon, fuel_node_lat = proj.world_to_geo(165.0, 22.0)
        way_coords = [(10.0, -24.0), (20.0, -24.0), (20.0, -16.0), (10.0, -16.0), (10.0, -24.0)]
        nodes = {9001: (fuel_node_lon, fuel_node_lat)}
        refs = []
        for idx, (wx, wy) in enumerate(way_coords, start=9010):
            lon, lat = proj.world_to_geo(wx, wy)
            nodes[idx] = (lon, lat)
            refs.append(idx)
        osm = OsmData(
            nodes=nodes,
            node_tags={9001: {"amenity": "fuel", "name": "Тест-АЗС"}},
            ways=[OsmWay(id=9501, nodes=tuple(refs), tags={"amenity": "fuel"})],
            relations=[],
            source="test",
        )

        objects, stats = export_urban_dressing(
            net,
            buildings=[*base_buildings, priv_house, ind_hall, comm_excl],
            terrain_sampler=lambda _x, _y: 100.0,
            level_id="azs_lvl",
            level_dir=tmp_path,
            generate_textures=False,
            osm_data=osm,
            projection=proj,
            private_yards=yards,
            local_overrides={
                "excluded_building_ids": [2003],
                "building_overrides": {"2002": {"apron_material": "urb_sidewalk_paving"}},
            },
        )
        assert stats.driveways == 1
        assert stats.fuel_stations == 2
        assert stats.courtyard_aprons >= 3  # 1001, 1002, 2002 (2003 excluded!)
        assert stats.overrides_applied >= 2
        assert stats.max_batches_per_chunk <= 16
        assert len(objects) >= 1

    def test_upgraded_azs_parking_stall_lines_shelter_schedule_citylights_and_colmesh_clearance(
        self, tmp_path: Path
    ) -> None:
        from ivanovo2beam.urban.dressing import _AZS_PALETTES, _URBAN_ATLAS_REGIONS

        proj = make_projection(BBOX, origin_lon=41.0, origin_lat=56.95)
        net, base_buildings = _make_urban_and_network()

        # Add an apartment with osm_id divisible by 3 so it gets parking bay + stall lines + waste enclosure
        apt_waste = BuildingFootprint(
            3003, _rect_ring(32.0, 12.0, 145.0, 16.0), "apartments", 15.0, 5.0, "Дом 3", 384.0, "levels"
        )
        # Add 2 AZS stations with distinct IDs -> vivid palettes, price totem, soffit, bollards & clean driveways
        n1_lon, n1_lat = proj.world_to_geo(55.0, -24.0)
        n2_lon, n2_lat = proj.world_to_geo(165.0, -26.0)
        osm = OsmData(
            nodes={8001: (n1_lon, n1_lat), 8002: (n2_lon, n2_lat)},
            node_tags={
                8001: {"amenity": "fuel", "name": "АЗС-1"},
                8002: {"amenity": "fuel", "name": "АЗС-2"},
            },
            ways=[],
            relations=[],
            source="test",
        )

        objects, stats = export_urban_dressing(
            net,
            buildings=[*base_buildings, apt_waste],
            terrain_sampler=lambda _x, _y: 100.0,
            level_id="rich_urban_lvl",
            level_dir=tmp_path,
            tex_size=64,
            osm_data=osm,
            projection=proj,
        )
        assert len(_AZS_PALETTES) == 4
        assert {"azs_totem_0", "azs_totem_3", "azs_soffit", "bus_schedule", "shelter_accent", "white_stripe"}.issubset(
            _URBAN_ATLAS_REGIONS
        )
        assert stats.fuel_stations == 2
        assert stats.parking_bays >= 1
        assert stats.parking_stall_lines >= 4
        assert stats.bus_shelters >= 1
        assert stats.waste_enclosures >= 1
        assert stats.citylight_frames >= 1
        assert stats.max_batches_per_chunk <= 16
        assert len(URBAN_MATERIALS) == 7
        assert "urb_courtyard_atlas" in URBAN_MATERIALS

        # Verify urban atlas texture was synthesized cleanly with rich colorful variation (not monochrome grey)
        try:
            from tests.test_building_materials import _decode_png
        except ModuleNotFoundError:
            from test_building_materials import _decode_png

        atlas = _decode_png(tmp_path / "art" / "shapes" / "urban" / "t_urb_ped_guardrail_b.color.png").astype(np.float32)
        cmax = np.max(atlas, axis=-1)
        cmin = np.min(atlas, axis=-1)
        chroma = cmax - cmin
        assert float(np.max(chroma)) > 80.0, "Expected vivid AZS palettes, transit accents & Cyrillic price boards"

        # Verify ZERO Colmesh-1 vertices land strictly inside any drivable carriageway interior at angled/dual crossings
        seg_a = _make_segment("dc_eb", 701, [(0.0, 0.0), (140.0, 0.0)], role=RoadRole.ARTERIAL.value, highway="primary", width_m=8.0)
        seg_b = _make_segment("dc_wb", 702, [(0.0, 12.0), (140.0, 12.0)], role=RoadRole.ARTERIAL.value, highway="primary", width_m=8.0)
        seg_cross = _make_segment("dc_x", 703, [(50.0, -35.0), (85.0, 45.0)], role=RoadRole.URBAN_STREET.value, highway="secondary", width_m=7.0)
        res_x = SpatialReservationIndex(cell_size_m=16.0)
        cw_edges_x = (
            CarriagewayEdgeIR("dc_eb", "left", np.array([[0.0, 4.0], [140.0, 4.0]]), 0.2, True, False, True, "raised"),
            CarriagewayEdgeIR("dc_eb", "right", np.array([[0.0, -4.0], [140.0, -4.0]]), 0.2, True, False, True, "raised"),
            CarriagewayEdgeIR("dc_wb", "left", np.array([[0.0, 16.0], [140.0, 16.0]]), 0.2, True, False, True, "raised"),
            CarriagewayEdgeIR("dc_wb", "right", np.array([[0.0, 8.0], [140.0, 8.0]]), 0.2, True, False, True, "raised"),
            CarriagewayEdgeIR("dc_x", "left", np.array([[46.8, -33.6], [81.8, 46.4]]), 0.2, True, False, True, "raised"),
            CarriagewayEdgeIR("dc_x", "right", np.array([[53.2, -36.4], [88.2, 43.6]]), 0.2, True, False, True, "raised"),
        )
        net_x = RoadNetworkIR(
            segments=(seg_a, seg_b, seg_cross),
            junctions=(),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR(
                carriageway_edges=cw_edges_x,
                crosswalk_polys=(),
                junction_polys=(),
                island_polys=(),
                sidewalk_corridors=(),
                driveway_anchors=(),
                bus_bay_anchors=(),
                reservation_index=res_x,
            ),
        )
        objs_x, _ = export_urban_dressing(
            net_x,
            terrain_sampler=lambda _x, _y: 100.0,
            level_id="dual_cw_lvl",
            level_dir=tmp_path / "dual_cw",
            generate_textures=False,
        )
        strict_interiors = [
            LineString(s.points_xy).buffer(s.half_width_m - 0.16, cap_style="round", quad_segs=6)
            for s in (seg_a, seg_b, seg_cross)
        ]
        for obj in objs_x:
            cx, cy = obj["position"][0], obj["position"][1]
            root = ET.fromstring((tmp_path / "dual_cw" / obj["shapeName"].removeprefix("/levels/dual_cw_lvl/")).read_text(encoding="utf-8"))
            col_geom = root.findall(f".//{COLLADA_NS}geometry")[-1]
            pos_el = col_geom.find(f".//{COLLADA_NS}float_array")
            assert pos_el is not None and pos_el.text
            vals = [float(v) for v in pos_el.text.split()]
            for i in range(0, len(vals), 3):
                pt_w = Point(cx + vals[i], cy + vals[i + 1])
                for cw_int in strict_interiors:
                    assert not cw_int.contains(pt_w), f"Colmesh-1 intruded into carriageway interior at {pt_w}"

    def test_sloped_curved_building_apron_densified_no_terrain_poke_through_or_long_skirt(
        self, tmp_path: Path
    ) -> None:
        # Curved hillside with a convex terrain ridge (~4 cm cell-center bulge, exercising the 4-triangle fan branch!)
        def curved_hill(x: float, y: float) -> float:
            ridge = 0.14 * math.exp(-((x - 55.0) ** 2 + (y - 33.5) ** 2) / 2.2)
            return 100.0 + 0.08 * y + 0.55 * math.sin(0.11 * x) + ridge

        net, _ = _make_urban_and_network()
        # 48 x 14 m rotated apartment block north of seg_w
        angle = math.radians(22.0)
        ca, sa = math.cos(angle), math.sin(angle)
        raw = [(-24.0, -7.0), (24.0, -7.0), (24.0, 7.0), (-24.0, 7.0), (-24.0, -7.0)]
        rot_ring = np.array([[55.0 + x * ca - y * sa, 24.0 + x * sa + y * ca] for x, y in raw], dtype=np.float64)
        rot_apt = BuildingFootprint(6101, rot_ring, "apartments", 15.0, 5.0, "Дом на склоне", 672.0, "levels")

        objs, stats = export_urban_dressing(
            net,
            buildings=[rot_apt],
            terrain_sampler=curved_hill,
            level_id="curved_apron_lvl",
            level_dir=tmp_path,
            generate_textures=False,
        )
        assert stats.courtyard_aprons >= 1
        c0 = next(o for o in objs if o["name"] == "urban_chunk_0_0")
        cx, cy = c0["position"][0], c0["position"][1]
        root = ET.fromstring(
            (tmp_path / c0["shapeName"].removeprefix("/levels/curved_apron_lvl/")).read_text(encoding="utf-8")
        )
        g0 = root.findall(f".//{COLLADA_NS}geometry")[0]
        vals = [float(v) for v in g0.find(f".//{COLLADA_NS}float_array").text.split()]
        pts = np.array(vals, dtype=np.float64).reshape(-1, 3)
        pts[:, 0] += cx
        pts[:, 1] += cy

        checked_tris = 0
        max_horiz_edge = 0.0
        for tri_el in g0.findall(f".//{COLLADA_NS}triangles"):
            if tri_el.attrib.get("material") != "urb_courtyard_asphalt":
                continue
            p_idx = np.fromstring(tri_el.find(f"{COLLADA_NS}p").text, sep=" ", dtype=int).reshape(-1, 9)[:, [0, 3, 6]]
            tpts = pts[p_idx]
            # Restrict to the rotated apartment's perimeter apron zone (y >= 10)
            in_zone = np.all(tpts[:, :, 1] >= 10.0, axis=1)
            for tri in tpts[in_zone]:
                checked_tris += 1
                e_max = max(
                    math.hypot(tri[1, 0] - tri[0, 0], tri[1, 1] - tri[0, 1]),
                    math.hypot(tri[2, 0] - tri[1, 0], tri[2, 1] - tri[1, 1]),
                    math.hypot(tri[0, 0] - tri[2, 0], tri[0, 1] - tri[2, 1]),
                )
                max_horiz_edge = max(max_horiz_edge, e_max)
                # For upward top triangles, verify centroid & edge midpoints stay strictly above curved terrain
                nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                nl = float(np.linalg.norm(nrm))
                if nl > 1e-9 and (nrm[2] / nl) > 0.7:
                    for wa, wb, wc in ((1 / 3, 1 / 3, 1 / 3), (0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)):
                        qx = wa * tri[0, 0] + wb * tri[1, 0] + wc * tri[2, 0]
                        qy = wa * tri[0, 1] + wb * tri[1, 1] + wc * tri[2, 1]
                        qz = wa * tri[0, 2] + wb * tri[1, 2] + wc * tri[2, 2]
                        assert qz >= curved_hill(qx, qy) + 0.010, (
                            f"Curved terrain poked near/through apron at ({qx:.2f},{qy:.2f}): dz={qz - curved_hill(qx, qy):.4f}"
                        )
        assert checked_tris >= 40
        # Skirt AND top edges must all be densified (diagonal of 10.0 m cell is ~14.14 m — NEVER 48 m!)
        assert max_horiz_edge <= 14.5, f"Found un-densified apron/skirt edge of {max_horiz_edge:.2f} m"

    def test_epdm_pad_guard_and_courtyard_slab_grounding_skirt(self) -> None:
        """Oversized/elongated/steep riverbank polygons must NOT get EPDM pads; valid slabs get -0.65 m skirts."""
        from shapely.geometry import Polygon as ShpPolygon
        from ivanovo2beam.urban.courtyards import CourtyardZone
        from ivanovo2beam.urban.dressing import _ChunkBuilders, _emit_courtyard_zone_geometry

        flat_z = lambda _x, _y: 110.0
        steep_z = lambda x, _y: 110.0 + 0.15 * x

        # 1) Oversized riverbank polygon (area > 1800, max_dim > 60) -> rejected
        big_poly = ShpPolygon([(0, 0), (120, 0), (120, 25), (0, 25)])
        big_zone = CourtyardZone(
            zone_id="z_big", block_id="b1", kind="playground", source="osm", polygon=big_poly,
            center_xy=(60.0, 12.5), tangent_xy=(1.0, 0.0), ground_z=110.0,
        )
        b_big = _ChunkBuilders(chunk_size_m=500.0)
        assert _emit_courtyard_zone_geometry(b_big, big_zone, flat_z) is False
        assert sum(b[0].mesh.triangle_count for b in b_big.chunks.values()) == 0

        # 2) Elongated strip (aspect ratio > 3.5) -> rejected
        long_poly = ShpPolygon([(0, 0), (40, 0), (40, 8), (0, 8)])
        long_zone = CourtyardZone(
            zone_id="z_long", block_id="b1", kind="pitch", source="osm", polygon=long_poly,
            center_xy=(20.0, 4.0), tangent_xy=(1.0, 0.0), ground_z=110.0,
        )
        b_long = _ChunkBuilders(chunk_size_m=500.0)
        assert _emit_courtyard_zone_geometry(b_long, long_zone, flat_z) is False
        assert sum(b[0].mesh.triangle_count for b in b_long.chunks.values()) == 0

        # 3) Large sloped polygon (area > 420 m², relief > 1.8 m) -> still rejected (keeps riverbank clean)
        large_steep_poly = ShpPolygon([(0, 0), (30, 0), (30, 20), (0, 20)])
        large_steep_zone = CourtyardZone(
            zone_id="z_large_steep", block_id="b1", kind="playground", source="osm", polygon=large_steep_poly,
            center_xy=(15.0, 10.0), tangent_xy=(1.0, 0.0), ground_z=112.25,
        )
        b_large_steep = _ChunkBuilders(chunk_size_m=500.0)
        assert _emit_courtyard_zone_geometry(b_large_steep, large_steep_zone, steep_z) is False
        assert sum(b[0].mesh.triangle_count for b in b_large_steep.chunks.values()) == 0

        # 3b) Compact playground on moderate courtyard slope (area=216 <= 420, max_dim=18 <= 30, relief=2.7 <= 3.5)
        #     -> accepted with dynamically scaled grounding skirt >= relief + 0.35 m
        sloped_poly = ShpPolygon([(0, 0), (18, 0), (18, 12), (0, 12)])
        sloped_zone = CourtyardZone(
            zone_id="z_sloped", block_id="b1", kind="playground", source="osm", polygon=sloped_poly,
            center_xy=(9.0, 6.0), tangent_xy=(1.0, 0.0), ground_z=111.35,
        )
        b_sloped = _ChunkBuilders(chunk_size_m=500.0)
        assert _emit_courtyard_zone_geometry(b_sloped, sloped_zone, steep_z) is True
        sloped_lod0, _, _ = next(iter(b_sloped.chunks.values()))
        sloped_mats = set(sloped_lod0.mesh.triangle_materials)
        assert ("urb_courtyard_epdm_red" in sloped_mats) or ("urb_courtyard_epdm_slate" in sloped_mats)
        assert "urb_courtyard_sand" in sloped_mats
        assert "urb_courtyard_timber" in sloped_mats
        assert "urb_courtyard_metal_dark" in sloped_mats
        sloped_curb_zs = [
            sloped_lod0.mesh.positions[vi][2]
            for tri, mat in zip(sloped_lod0.mesh.triangles, sloped_lod0.mesh.triangle_materials)
            if mat == "urb_curb_concrete"
            for vi, _ in tri
        ]
        assert sloped_curb_zs
        # z_top = gz + 0.02 = 111.37, relief = 2.70, skirt = 3.05 => z_bot = 108.32 (well below min ground 110.0)
        assert min(sloped_curb_zs) <= 110.0 - 0.30, (
            f"Expected sloped skirt well below lowest corner (110.0), got {min(sloped_curb_zs)}"
        )

        # 3c) Extremely steep compact polygon (relief > 3.5 m) -> rejected
        cliff_z = lambda x, _y: 110.0 + 0.30 * x
        cliff_zone = CourtyardZone(
            zone_id="z_cliff", block_id="b1", kind="playground", source="osm", polygon=sloped_poly,
            center_xy=(9.0, 6.0), tangent_xy=(1.0, 0.0), ground_z=112.70,
        )
        b_cliff = _ChunkBuilders(chunk_size_m=500.0)
        assert _emit_courtyard_zone_geometry(b_cliff, cliff_zone, cliff_z) is False
        assert sum(b[0].mesh.triangle_count for b in b_cliff.chunks.values()) == 0

        # 4) Valid compact flat courtyard playground -> emitted with EPDM pad AND -0.65 m concrete skirt
        ok_poly = ShpPolygon([(10, 10), (24, 10), (24, 20), (10, 20)])
        ok_zone = CourtyardZone(
            zone_id="z_ok", block_id="b1", kind="playground", source="osm", polygon=ok_poly,
            center_xy=(17.0, 15.0), tangent_xy=(1.0, 0.0), ground_z=110.0,
        )
        b_ok = _ChunkBuilders(chunk_size_m=500.0)
        assert _emit_courtyard_zone_geometry(b_ok, ok_zone, flat_z) is True
        lod0, _, _ = next(iter(b_ok.chunks.values()))
        flat_mats = set(lod0.mesh.triangle_materials)
        assert ("urb_courtyard_epdm_red" in flat_mats) or ("urb_courtyard_epdm_slate" in flat_mats)
        curb_zs = [
            lod0.mesh.positions[vi][2]
            for tri, mat in zip(lod0.mesh.triangles, lod0.mesh.triangle_materials)
            if mat == "urb_curb_concrete"
            for vi, _ in tri
        ]
        assert curb_zs
        assert min(curb_zs) <= 110.0 - 0.15, f"Expected compact downward grounding skirt <= 109.85, got {min(curb_zs)}"




