"""Tests for P4 GOST R 52290 signage, P5 Cyrillic atlas baking, Dijkstra & props integration."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ivanovo2beam.beamng.level import SceneTree
from ivanovo2beam.config import RoadSettings
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData, OsmRelation, OsmWay
from ivanovo2beam.roads.build import build_carriageway_index
from ivanovo2beam.roads.network import Road
from ivanovo2beam.roads.props import (
    POLE_LIGHT_SINGLE,
    POLE_WOOD_OLD,
    ROAD_PROPS_GROUP,
    RUSNG_POLE_MATERIAL,
    add_roadside_props_to_scene,
)
from ivanovo2beam.roads.semantics import (
    ConfidenceLevel,
    JunctionApproachIR,
    JunctionIR,
    JunctionKind,
    LaneDirection,
    LaneSpec,
    ReservationKind,
    RoadNetworkIR,
    RoadRole,
    RoadSegmentIR,
    RuleProvenance,
    SettlementZoneIR,
    SpatialReservationIndex,
    UrbanExportIR,
    build_road_network_ir,
)
from ivanovo2beam.roads.signage import (
    DEFAULT_SIGNAGE_CHUNK_SIZE_M,
    GOST_ATLAS_GUTTER_PX,
    GOST_ATLAS_SIZE,
    GOST_P4_MATERIAL,
    GOST_SIGN_CATALOG,
    P5_ATLAS_GUTTER_PX,
    P5_ATLAS_HEIGHT,
    P5_ATLAS_WIDTH,
    SIGN_NULLDETAIL_PX,
    CyrillicBoardSpec,
    build_gost_p4_atlas_images,
    build_sign_chunk_xml,
    build_sign_mesh_xml,
    compute_settlement_distances,
    emit_p4_sign_assets,
    emit_p5_cyrillic_atlases,
    extract_signage_poi_metadata,
    extract_waterway_names_for_bridges,
    pack_cyrillic_boards,
    place_gost_signage_for_network,
    plan_gost_signage,
)

_COLLADA_NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


def _count_colmesh_tris(dae_path: Path, *, expected_nulldetail: str = f"nulldetail{SIGN_NULLDETAIL_PX}") -> int:
    root = ET.parse(dae_path).getroot()
    node_ids = {n.attrib.get("id") for n in root.findall(".//c:node", _COLLADA_NS)}
    assert "Colmesh-1" in node_ids
    assert "collision-1" in node_ids
    assert expected_nulldetail in node_ids
    assert any(nid and nid.endswith("_a40") for nid in node_ids)
    assert any(nid and nid.endswith("_a12") for nid in node_ids)
    col_geom = next(
        (g for g in root.findall(".//c:geometry", _COLLADA_NS) if g.attrib.get("id", "").endswith("-colmesh")),
        None,
    )
    assert col_geom is not None
    tris = col_geom.find(".//c:triangles", _COLLADA_NS)
    assert tris is not None
    return int(tris.attrib["count"])


def _make_seg(
    seg_id: str,
    way_id: int,
    u: int,
    v: int,
    pts: np.ndarray,
    *,
    role: str = RoadRole.HIGHWAY.value,
    highway: str = "primary",
    width_m: float = 7.5,
    lanes_fwd: int = 1,
    lanes_bwd: int = 1,
    oneway: bool = False,
    speed_kph: float = 90.0,
    in_settlement: bool = False,
    settlement_name: str = "",
    street_name: str = "",
    road_ref: str = "",
    bridge: bool = False,
) -> RoadSegmentIR:
    diffs = np.diff(pts[:, :2], axis=0)
    length_m = float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())
    prov = RuleProvenance("test", ConfidenceLevel.EXPLICIT, "test")
    lanes = []
    for i in range(lanes_fwd):
        lanes.append(
            LaneSpec(
                i,
                i,
                LaneDirection.FORWARD.value,
                ("through",),
                speed_kph,
                3.75,
                i > 0,
                i < lanes_fwd - 1,
                prov,
            )
        )
    for i in range(lanes_bwd):
        lanes.append(
            LaneSpec(
                lanes_fwd + i,
                i,
                LaneDirection.BACKWARD.value,
                ("through",),
                speed_kph,
                3.75,
                i > 0,
                i < lanes_bwd - 1,
                prov,
            )
        )
    return RoadSegmentIR(
        segment_id=seg_id,
        osm_way_id=way_id,
        start_node_id=u,
        end_node_id=v,
        node_ids=(u, v),
        points_xy=pts,
        points_z=None,
        length_m=length_m,
        highway=highway,
        role=role,
        surface="asphalt",
        paved=True,
        drivable=True,
        bridge=bridge,
        tunnel=False,
        layer=(1 if bridge else 0),
        oneway=oneway,
        roundabout=False,
        divided=False,
        width_m=width_m,
        lanes_forward=lanes_fwd,
        lanes_backward=lanes_bwd,
        lanes=tuple(lanes),
        speed_limit_kph=speed_kph,
        overtaking_zones=(),
        marking_zones=(),
        in_settlement=in_settlement,
        settlement_name=settlement_name,
        settlement_kind=("city" if in_settlement else ""),
        road_ref=road_ref,
        street_name=street_name,
        priority_rank=80,
        provenance={"speed_limit_kph": prov},
    )


class TestGostP4AtlasAndTemplates:
    def test_p4_atlas_categories_and_yellow_green_crosswalk(self, tmp_path: Path) -> None:
        required_codes = {
            "2.1", "2.3.1", "2.3.2", "2.3.3", "2.4", "2.5",
            "3.20", "3.22", "3.24_40", "3.24_50", "3.24_60", "3.24_70", "3.24_80", "3.24_90", "3.27",
            "4.1.1", "4.1.2", "4.1.3", "4.1.4", "4.1.5", "4.1.6", "4.2.1", "4.2.2", "4.3",
            "5.5", "5.6", "5.15.1", "5.15.2", "5.16", "5.19.1", "5.19.2",
            "5.23.1", "5.24.1", "5.23.2", "5.24.2",
            "1.1", "1.2", "1.11.1", "1.11.2", "1.15", "1.20", "1.22",
        }
        assert required_codes.issubset(GOST_SIGN_CATALOG.keys())

        base_img, rough_img, metal_img = build_gost_p4_atlas_images()
        assert base_img.size == (GOST_ATLAS_SIZE, GOST_ATLAS_SIZE)
        assert rough_img.size == (GOST_ATLAS_SIZE, GOST_ATLAS_SIZE)
        assert metal_img.size == (GOST_ATLAS_SIZE, GOST_ATLAS_SIZE)

        # Verify 5.19.1 fluorescent yellow-green frame pixels exist in its cell
        s519 = GOST_SIGN_CATALOG["5.19.1"]
        cx0 = s519.grid_col * 256 + GOST_ATLAS_GUTTER_PX + 8
        cy0 = s519.grid_row * 256 + GOST_ATLAS_GUTTER_PX + 8
        r, g, b, a = base_img.getpixel((cx0, cy0))
        assert a == 255
        assert g > 200 and r > 180 and b < 60

        templates, mat_path = emit_p4_sign_assets(tmp_path, "test_lvl")
        assert len(templates) == len(GOST_SIGN_CATALOG)
        mat_doc = json.loads(mat_path.read_text(encoding="utf-8"))
        assert list(mat_doc.keys()) == [GOST_P4_MATERIAL]

        for code in ("2.1", "2.4", "2.5", "3.24_60", "4.3", "5.19.1", "1.11.1"):
            tris = _count_colmesh_tris(templates[code])
            assert 1 <= tris <= 24


class TestCyrillicP5AtlasPacking:
    def test_pack_50_unique_cyrillic_signs_under_material_cap(self, tmp_path: Path) -> None:
        boards: list[CyrillicBoardSpec] = []
        cities = ["Иваново", "Кохма", "Шуя", "Лежнево", "Кинешма", "Вичуга", "Родники", "Фурманов", "Тейково", "Палех"]
        streets = ["ул. Лежневская", "Кохомское шоссе", "пр. Ленина", "ул. Станкостроителей", "ул. Куконковых"]
        rivers = ["р. Уводь", "р. Теза", "р. Востра", "р. Талка", "р. Вязьма"]

        for i in range(25):
            c1 = cities[i % len(cities)]
            c2 = cities[(i + 3) % len(cities)]
            boards.append(
                CyrillicBoardSpec(
                    board_id=f"b6101_{i}",
                    gost_code="6.10.1",
                    lines=(c1, c2),
                    width_m=2.0,
                    height_m=0.9,
                    is_blue=True,
                    arrow=("right" if i % 2 == 0 else "left"),
                    distances_km=(4 + i, 12 + i),
                    px_width=320,
                    px_height=140,
                )
            )
        for i in range(15):
            st = f"{streets[i % len(streets)]} {i + 1}"
            boards.append(
                CyrillicBoardSpec(
                    board_id=f"b6102_{i}",
                    gost_code="6.10.2",
                    lines=(st,),
                    width_m=1.6,
                    height_m=0.5,
                    is_blue=False,
                    arrow="straight",
                    px_width=280,
                    px_height=96,
                )
            )
        for i in range(5):
            boards.append(
                CyrillicBoardSpec(
                    board_id=f"b613_{i}",
                    gost_code="6.13",
                    lines=(str(10 + i * 5),),
                    width_m=0.45,
                    height_m=0.55,
                    is_blue=True,
                    px_width=96,
                    px_height=116,
                )
            )
        for i, rv in enumerate(rivers):
            boards.append(
                CyrillicBoardSpec(
                    board_id=f"riv_{i}",
                    gost_code="river",
                    lines=(rv,),
                    width_m=1.2,
                    height_m=0.45,
                    is_blue=True,
                    px_width=240,
                    px_height=90,
                )
            )

        assert len(boards) == 50
        packed, dae_paths = emit_p5_cyrillic_atlases(boards, tmp_path, "test_lvl")
        assert 1 <= len(packed.pages) <= 4
        assert len(packed.material_names) <= 4
        assert len(packed.slots_by_key) == 50
        assert len(dae_paths) == 50
        for img in packed.pages:
            assert img.size == (P5_ATLAS_WIDTH, P5_ATLAS_HEIGHT)

        # Verify 4 px gutters: no two slots on the same page overlap or violate 4 px padding
        by_page: dict[int, list[tuple[int, int, int, int]]] = {}
        for slot in packed.slots_by_key.values():
            by_page.setdefault(slot.page_index, []).append(slot.pixel_box)
        for boxes in by_page.values():
            for i in range(len(boxes)):
                ax0, ay0, ax1, ay1 = boxes[i]
                for j in range(i + 1, len(boxes)):
                    bx0, by0, bx1, by1 = boxes[j]
                    sep_x = (ax1 + P5_ATLAS_GUTTER_PX <= bx0) or (bx1 + P5_ATLAS_GUTTER_PX <= ax0)
                    sep_y = (ay1 + P5_ATLAS_GUTTER_PX <= by0) or (by1 + P5_ATLAS_GUTTER_PX <= ay0)
                    assert sep_x or sep_y

        # Verify Colmesh-1 <= 24 tris on generated P5 board DAE
        sample_dae = next(iter(dae_paths.values()))
        assert _count_colmesh_tris(sample_dae) <= 24

    def test_pack_cyrillic_boards_never_drops_on_page_overflow(self) -> None:
        from ivanovo2beam.roads.signage import CyrillicBoardSpec

        boards = [
            CyrillicBoardSpec(
                board_id=f"b_{i}",
                gost_code="6.10.1",
                lines=(f"Населённый пункт {i}",),
                width_m=2.0,
                height_m=0.8,
                px_width=320,
                px_height=140,
            )
            for i in range(60)
        ]
        packed = pack_cyrillic_boards(boards, atlas_width=512, atlas_height=512, max_pages=1)
        assert len(packed.slots_by_key) == 60
        assert len(packed.pages) >= 2


class TestDijkstraAndZeroHallucination:
    def test_shuya_route_markers_follow_current_road_not_old_kitovo_fork(self) -> None:
        proj = make_projection(BBox(40.98, 56.98, 41.05, 57.02))
        osm = OsmData(
            nodes={i: proj.world_to_geo(i * 1100.0, 0.0) for i in range(5)},
            ways=[
                OsmWay(1, (0, 1), {"highway": "primary", "ref": "24К-260", "old_ref": "Р152"}),
                OsmWay(2, (1, 2), {"highway": "primary", "old_ref": "Р152"}),
                OsmWay(3, (2, 3), {"highway": "primary", "old_ref": "P152"}),
                OsmWay(4, (3, 4), {"highway": "primary", "ref": "Р152"}),
            ],
            relations=[
                OsmRelation(
                    id=10, members=(("way", 1, ""), ("way", 2, "forward")),
                    tags={"type": "route", "route": "road", "ref": "24К-260"},
                ),
            ],
        )
        network = build_road_network_ir(osm, proj)
        markers = [p.label_text for p in plan_gost_signage(network) if p.gost_code == "6.13"]
        assert markers == ["24К-260 1 км", "24К-260 2 км", "Р152 1 км"]
        streets = extract_signage_poi_metadata(network)["streets"]
        assert {street["road_ref"] for street in streets} == {"24К-260", "Р152"}

    def test_dijkstra_distances_and_unnamed_road_zero_hallucination(self) -> None:
        # Graph: node 1 -> node 2 (4000 m, Кохма) and node 1 -> node 3 -> node 2 (15000 m detour)
        # Also node 1 -> node 4 (12000 m, Шуя)
        seg_short = _make_seg(
            "s_short", 1, 1, 2, np.array([[0.0, 0.0], [4000.0, 0.0]]),
            road_ref="Р-152",
        )
        seg_detour_a = _make_seg(
            "s_det_a", 2, 1, 3, np.array([[0.0, 0.0], [0.0, 7500.0]]),
        )
        seg_detour_b = _make_seg(
            "s_det_b", 3, 3, 2, np.array([[0.0, 7500.0], [4000.0, 0.0]]),
        )
        seg_shuya = _make_seg(
            "s_shuya", 4, 1, 4, np.array([[0.0, 0.0], [0.0, -12000.0]]),
            road_ref="24К-172",
        )
        # Settlement zones
        prov = RuleProvenance("osm", ConfidenceLevel.EXPLICIT, "settlement")
        kokhma = SettlementZoneIR(
            "set_kokhma", 101, "Кохма", "town",
            ((3900.0, -100.0), (4100.0, -100.0), (4100.0, 100.0), (3900.0, 100.0)),
            (3900.0, -100.0, 4100.0, 100.0), 60.0, True, prov,
        )
        shuya = SettlementZoneIR(
            "set_shuya", 102, "Шуя", "town",
            ((-100.0, -12100.0), (100.0, -12100.0), (100.0, -11900.0), (-100.0, -11900.0)),
            (-100.0, -12100.0, 100.0, -11900.0), 60.0, True, prov,
        )

        # Junction at node 1 with approach from west
        seg_in = _make_seg("s_in", 5, 10, 1, np.array([[-500.0, 0.0], [0.0, 0.0]]), road_ref="Р-152")
        junc = JunctionIR(
            junction_id="junc_1",
            node_id=1,
            xy=(0.0, 0.0),
            z=0.0,
            kind=JunctionKind.FOUR_WAY.value,
            approaches=(
                JunctionApproachIR("s_in", 5, True, 270.0, (-1.0, 0.0), RoadRole.HIGHWAY.value, "primary", 1, 1, 7.5, 80, "main"),
                JunctionApproachIR("s_short", 1, False, 90.0, (1.0, 0.0), RoadRole.HIGHWAY.value, "primary", 1, 1, 7.5, 80, "main"),
                JunctionApproachIR("s_shuya", 4, False, 180.0, (0.0, -1.0), RoadRole.HIGHWAY.value, "primary", 1, 1, 7.5, 80, "main"),
            ),
            maneuvers=(),
            turn_restrictions=(),
            conflict_pairs=(),
            stop_lines=(),
            crosswalks=(),
            islands=(),
            signalized=False,
            signal_groups=(),
        )
        urban = UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex())
        ir = RoadNetworkIR(
            segments=(seg_in, seg_short, seg_detour_a, seg_detour_b, seg_shuya),
            junctions=(junc,),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(kokhma, shuya),
            rules=(),
            turn_restrictions=(),
            urban=urban,
        )
        dists = compute_settlement_distances(ir)
        assert dists["Кохма"][1] == pytest.approx(4000.0, abs=5.0)
        assert dists["Шуя"][1] == pytest.approx(12000.0, abs=5.0)

        plans = plan_gost_signage(ir)
        dir_plans = [p for p in plans if p.gost_code == "6.10.1" and p.segment_id == "s_in"]
        assert len(dir_plans) == 1
        board = dir_plans[0].board
        assert board is not None
        assert "Кохма" in board.lines
        assert 4 in board.distances_km

        # Zero hallucination: unnamed roads, no settlements, unnamed bridge -> ZERO directional/river plates
        unnamed_bridge = _make_seg("s_br", 20, 20, 21, np.array([[0.0, 0.0], [60.0, 0.0]]), bridge=True)
        unnamed_a = _make_seg("s_ua", 21, 21, 22, np.array([[60.0, 0.0], [160.0, 0.0]]))
        unnamed_b = _make_seg("s_ub", 22, 21, 23, np.array([[60.0, 0.0], [60.0, 100.0]]))
        j_unnamed = JunctionIR(
            junction_id="junc_21",
            node_id=21,
            xy=(60.0, 0.0),
            z=0.0,
            kind=JunctionKind.T_JUNCTION.value,
            approaches=(
                JunctionApproachIR("s_br", 20, True, 270.0, (-1.0, 0.0), RoadRole.HIGHWAY.value, "primary", 1, 1, 7.5, 80, "main"),
                JunctionApproachIR("s_ua", 21, False, 90.0, (1.0, 0.0), RoadRole.HIGHWAY.value, "primary", 1, 1, 7.5, 80, "main"),
                JunctionApproachIR("s_ub", 22, False, 0.0, (0.0, 1.0), RoadRole.HIGHWAY.value, "primary", 1, 1, 7.5, 80, "main"),
            ),
            maneuvers=(), turn_restrictions=(), conflict_pairs=(), stop_lines=(), crosswalks=(), islands=(), signalized=False, signal_groups=(),
        )
        ir_unnamed = RoadNetworkIR(
            segments=(unnamed_bridge, unnamed_a, unnamed_b),
            junctions=(j_unnamed,),
            crosswalks=(), bus_stops=(), level_crossings=(), settlements=(), rules=(), turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        osm_unnamed = OsmData(
            nodes={9001: (41.0, 57.0), 9002: (41.001, 57.001)},
            ways=[OsmWay(id=888, nodes=(9001, 9002), tags={"waterway": "river"})],  # no name tag!
        )
        proj = make_projection(BBox(40.9, 56.9, 41.1, 57.1))
        assert extract_waterway_names_for_bridges(ir_unnamed, osm_unnamed, proj) == {}
        plans_unnamed = plan_gost_signage(ir_unnamed, osm_data=osm_unnamed, projection=proj)
        assert not any(p.gost_code in {"6.10.1", "6.10.2", "river"} for p in plans_unnamed)


class TestPropsIntegrationAndClearance:
    def test_full_signage_placement_orientation_clearance_and_poi_export(self, tmp_path: Path) -> None:
        bbox = BBox(40.98, 56.98, 41.02, 57.02)
        proj = make_projection(bbox)
        cfg = RoadSettings()

        def _ll(x: float, y: float) -> tuple[float, float]:
            return proj.world_to_geo(x, y)

        nodes = {
            1: _ll(-200.0, 0.0),
            2: _ll(0.0, 0.0),
            3: _ll(180.0, 0.0),
            4: _ll(260.0, 0.0),
            5: _ll(450.0, 0.0),
            6: _ll(0.0, 140.0),
            7: _ll(260.0, -25.0),  # 1-lane fork split
            8: _ll(330.0, -35.0),
            10: _ll(210.0, -50.0),  # river south
            11: _ll(210.0, 50.0),   # river north
            20: _ll(90.0, -7.5),    # bus stop
            # Settlement polygon (Кохма) covering x in [-260, 80]
            30: _ll(-260.0, -150.0),
            31: _ll(80.0, -150.0),
            32: _ll(80.0, 150.0),
            33: _ll(-260.0, 150.0),
        }
        node_tags = {
            2: {"highway": "traffic_signals"},
            20: {"highway": "bus_stop", "name": "Ул. Лежневская", "shelter": "yes"},
            # Crosswalk node at x=-70
            21: {"highway": "crossing", "crossing": "uncontrolled", "crossing:markings": "zebra"},
        }
        nodes[21] = _ll(-70.0, 0.0)

        ways = [
            OsmWay(100, (1, 2), {"highway": "primary", "name": "ул. Лежневская", "lanes": "2", "maxspeed": "60", "surface": "asphalt"}),
            OsmWay(101, (2, 3), {"highway": "primary", "name": "ул. Лежневская", "lanes": "2", "maxspeed": "60", "surface": "asphalt"}),
            OsmWay(102, (3, 4), {"highway": "primary", "bridge": "yes", "layer": "1", "lanes": "2", "surface": "asphalt"}),
            OsmWay(103, (4, 5), {"highway": "primary", "ref": "Р-152", "lanes": "2", "maxspeed": "90", "surface": "asphalt"}),
            OsmWay(104, (2, 6), {"highway": "secondary", "name": "Кохомское шоссе", "lanes": "2", "surface": "asphalt"}),
            # way55544193-like 1-lane oneway fork right next to bridge/east approach
            OsmWay(55544193, (4, 7, 8), {"highway": "primary", "oneway": "yes", "lanes": "1", "surface": "asphalt"}),
            # Real named waterway crossing bridge at x=210
            OsmWay(200, (10, 11), {"waterway": "river", "name": "Уводь"}),
            # Settlement boundary
            OsmWay(300, (30, 31, 32, 33, 30), {"place": "town", "name": "Кохма"}),
        ]
        osm = OsmData(nodes=nodes, node_tags=node_tags, ways=ways)
        elev = np.full((32, 32), 100.0, dtype=np.float64)
        elev[:8, :] = 94.0  # steep drop south of y=-40 for embankment guardrail test
        build = SimpleNamespace(elevations=elev, origin_x=-300.0, origin_y=-200.0, cell_size_m=30.0)

        ir = build_road_network_ir(osm, proj, cfg)
        # Reserve a building right on the south shoulder at x=-120 to verify SpatialReservationIndex avoids it
        ir.urban.reservation_index.reserve_polygon(
            "bld_obstacle",
            ReservationKind.BUILDING.value,
            [(-125.0, -12.0), (-115.0, -12.0), (-115.0, -4.0), (-125.0, -4.0)],
            margin_m=0.5,
        )

        # Build matching Road list for add_roadside_props_to_scene
        roads = [
            Road(
                osm_id=s.osm_way_id,
                highway=s.highway,
                points=s.points_xy,
                width_m=s.width_m,
                lanes=s.total_lanes,
                surface=s.surface,
                oneway=s.oneway,
                bridge=s.bridge,
                tunnel=s.tunnel,
                layer=s.layer,
                name=s.street_name,
                maxspeed_kph=s.speed_limit_kph,
                priority=s.priority_rank,
                drivable=True,
                material_key="Asphalt",
                decal_material="road_asphalt_2lane",
            )
            for s in ir.segments
        ]

        tree = SceneTree(level_id="ivanovo_test")
        counts = add_roadside_props_to_scene(
            tree,
            roads,
            build,
            level_dir=tmp_path,
            osm_data=osm,
            projection=proj,
            network_ir=ir,
        )
        assert counts["signs"] >= 4
        assert counts["sign_chunks"] >= 1
        assert counts["guardrails"] >= 1

        objs = tree.objects[ROAD_PROPS_GROUP]
        gost_signs = [o for o in objs if o["name"].startswith("gost_sign_chunk_")]
        assert len(gost_signs) == counts["sign_chunks"]
        sign_mat_doc = json.loads((tmp_path / "art" / "shapes" / "signage" / "main.materials.json").read_text(encoding="utf-8"))
        for o in gost_signs:
            rel = o["shapeName"].split("/ivanovo_test/", 1)[1]
            dae_p = tmp_path / rel
            assert dae_p.is_file()
            assert _count_colmesh_tris(dae_p, expected_nulldetail="nulldetail2") >= 12
            root = ET.parse(dae_p).getroot()
            for tri in root.findall(".//c:triangles", _COLLADA_NS):
                mat = tri.attrib.get("material")
                if mat:
                    assert mat in sign_mat_doc

        # 1. Verify every placed sign clears all carriageways by >= 0.5 m and avoids reserved building
        idx = build_carriageway_index(roads)
        unchunked_tree = SceneTree(level_id="ivanovo_unchunked")
        placed_unchunked, unchunked_stats = place_gost_signage_for_network(
            unchunked_tree,
            ir,
            build,
            level_dir=tmp_path / "unchunked",
            osm_data=osm,
            projection=proj,
            reservation_index=SpatialReservationIndex(),
            batch_chunks=False,
        )
        assert len(placed_unchunked) >= 4
        assert unchunked_stats["chunked"] is False
        for ps in placed_unchunked:
            px, py = ps.x, ps.y
            for seg in idx.segments:
                dx, dy = seg.bx - seg.ax, seg.by - seg.ay
                l2 = dx * dx + dy * dy
                t = max(0.0, min(1.0, ((px - seg.ax) * dx + (py - seg.ay) * dy) / l2))
                d = math.hypot(seg.ax + t * dx - px, seg.ay + t * dy - py)
                assert d >= seg.half_width + 0.49, f"{ps.sign_id} too close to road: d={d:.2f} hw={seg.half_width}"

        # Also verify building obstacle [-125..-115, -12..-4] was avoided in the main chunked build
        poi_path = tmp_path / "art" / "shapes" / "signage" / "signage_poi_metadata.json"
        assert poi_path.is_file()
        poi = json.loads(poi_path.read_text(encoding="utf-8"))
        for sp in poi["sign_pois"]:
            px, py = sp["xy"]
            assert not (-125.5 <= px <= -114.5 and -12.5 <= py <= -3.5)

        # 2. Verify signalized junction suppresses 2.1 priority sign near x=0
        assert not any(
            ps.gost_code == "2.1" and abs(ps.x) < 40.0 for ps in placed_unchunked
        )

        # 3. Verify named river plate ("р. Уводь") & POI metadata JSON exported
        assert any(s["name"] == "Кохма" for s in poi["settlements"])
        assert any(st["street_name"] == "ул. Лежневская" for st in poi["streets"])
        assert any("Уводь" in sp["label_text"] for sp in poi["sign_pois"])

        # 4. Verify zero guardrail vertices intrude into any carriageway (incl. 1-lane fork)
        for o in objs:
            if "guardrail_" in o["name"]:
                px, py, _ = o["position"]
                rel = o["shapeName"].split("/ivanovo_test/", 1)[1]
                root = ET.parse(tmp_path / rel).getroot()
                fa = root.find(".//c:float_array", _COLLADA_NS)
                assert fa is not None and fa.text
                vals = [float(v) for v in fa.text.split()]
                for k in range(0, len(vals), 3):
                    vx, vy = px + vals[k], py + vals[k + 1]
                    for seg in idx.segments:
                        dx, dy = seg.bx - seg.ax, seg.by - seg.ay
                        l2 = dx * dx + dy * dy
                        t = max(0.0, min(1.0, ((vx - seg.ax) * dx + (vy - seg.ay) * dy) / l2))
                        d = math.hypot(seg.ax + t * dx - vx, seg.ay + t * dy - vy)
                        assert d >= seg.half_width - 0.01, f"{o['name']} vertex inside road at d={d:.2f}"

        # 5. Direct extract_signage_poi_metadata check
        placed_list, stats = place_gost_signage_for_network(
            SceneTree(level_id="poi_chk"),
            ir,
            build,
            osm_data=osm,
            projection=proj,
            reservation_index=SpatialReservationIndex(),
        )
        assert len(placed_list) > 0
        # Verify sign orientation faces oncoming traffic (local -Y in world = (sin(yaw), -cos(yaw)))
        for ps in placed_list:
            seg = ir.get_segment(ps.segment_id)
            assert seg is not None
            front_dir = (math.sin(ps.yaw_rad), -math.cos(ps.yaw_rad))
            assert math.hypot(front_dir[0], front_dir[1]) == pytest.approx(1.0, abs=1e-4)
            if seg.osm_way_id in {100, 101, 102, 103}:
                if ps.y < -0.5:
                    # South shoulder -> Eastbound (+X) traffic -> face must point West (-X)
                    assert front_dir[0] < -0.99, f"{ps.sign_id} on south shoulder faces {front_dir}"
                elif ps.y > 0.5:
                    # North shoulder -> Westbound (-X) traffic -> face must point East (+X)
                    assert front_dir[0] > 0.99, f"{ps.sign_id} on north shoulder faces {front_dir}"

        # 6. Dedicated embankment guardrail + 1-lane fork clearance check (way55544193-style)
        fork_elev = np.full((32, 32), 100.0, dtype=np.float64)
        fork_elev[:10, :] = 92.0  # steep embankment drop south of y=-12.5
        fork_build = SimpleNamespace(elevations=fork_elev, origin_x=-100.0, origin_y=-200.0, cell_size_m=20.0)
        main_curve = Road(
            osm_id=501,
            highway="primary",
            points=np.array([[0.0, 0.0], [80.0, 0.0], [160.0, 20.0], [220.0, 60.0]]),
            width_m=7.5,
            lanes=2,
            surface="asphalt",
            oneway=False,
            bridge=False,
            tunnel=False,
            layer=0,
            name="Main Curve",
            maxspeed_kph=90.0,
            priority=80,
            drivable=True,
            material_key="Asphalt",
            decal_material="road_asphalt_2lane",
        )
        fork_ramp = Road(
            osm_id=55544193,
            highway="primary",
            points=np.array([[80.0, 0.0], [115.0, -4.5], [150.0, -14.0]]),
            width_m=4.2,
            lanes=1,
            surface="asphalt",
            oneway=True,
            bridge=False,
            tunnel=False,
            layer=0,
            name="Fork Ramp",
            maxspeed_kph=60.0,
            priority=80,
            drivable=True,
            material_key="Asphalt",
            decal_material="road_asphalt_2lane",
        )
        fork_tree = SceneTree(level_id="fork_lvl")
        fork_dir = tmp_path / "fork_check"
        fork_counts = add_roadside_props_to_scene(fork_tree, [main_curve, fork_ramp], fork_build, level_dir=fork_dir)
        assert fork_counts["guardrails"] >= 1
        fork_idx = build_carriageway_index([main_curve, fork_ramp])
        for o in fork_tree.objects[ROAD_PROPS_GROUP]:
            if "guardrail_" in o["name"]:
                px, py, _ = o["position"]
                rel = o["shapeName"].split("/fork_lvl/", 1)[1]
                root = ET.parse(fork_dir / rel).getroot()
                fa = root.find(".//c:float_array", _COLLADA_NS)
                assert fa is not None and fa.text
                vals = [float(v) for v in fa.text.split()]
                for k in range(0, len(vals), 3):
                    vx, vy = px + vals[k], py + vals[k + 1]
                    for seg in fork_idx.segments:
                        dx, dy = seg.bx - seg.ax, seg.by - seg.ay
                        l2 = dx * dx + dy * dy
                        t = max(0.0, min(1.0, ((vx - seg.ax) * dx + (vy - seg.ay) * dy) / l2))
                        d = math.hypot(seg.ax + t * dx - vx, seg.ay + t * dy - vy)
                        assert d >= seg.half_width + 0.04, f"{o['name']} intrudes fork carriageway at d={d:.2f}"

        meta = extract_signage_poi_metadata(ir, placed_list)
        assert meta["schema_version"] == 1
        assert stats["p5_atlas_pages"] <= 4


def _parse_lod0_triangle_normals(xml_text: str) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """Return ``(declared_normal, geometric_cross_normal)`` for every triangle in LOD0."""
    root = ET.fromstring(xml_text)
    geom = next(
        g for g in root.findall(".//c:geometry", _COLLADA_NS) if g.attrib.get("id", "").endswith("_a40-mesh")
    )
    pos_fa = next(s.find("c:float_array", _COLLADA_NS) for s in geom.findall(".//c:source", _COLLADA_NS) if s.attrib["id"].endswith("-pos"))
    nrm_fa = next(s.find("c:float_array", _COLLADA_NS) for s in geom.findall(".//c:source", _COLLADA_NS) if s.attrib["id"].endswith("-nrm"))
    assert pos_fa is not None and pos_fa.text
    assert nrm_fa is not None and nrm_fa.text
    pvals = [float(v) for v in pos_fa.text.split()]
    nvals = [float(v) for v in nrm_fa.text.split()]
    positions = [(pvals[i], pvals[i + 1], pvals[i + 2]) for i in range(0, len(pvals), 3)]
    normals = [(nvals[i], nvals[i + 1], nvals[i + 2]) for i in range(0, len(nvals), 3)]

    out: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for tri_el in geom.findall(".//c:triangles", _COLLADA_NS):
        p_el = tri_el.find("c:p", _COLLADA_NS)
        assert p_el is not None and p_el.text
        idxs = [int(v) for v in p_el.text.split()]
        stride = 3 if tri_el.find("c:input[@semantic='TEXCOORD']", _COLLADA_NS) is not None else 2
        for k in range(0, len(idxs), 3 * stride):
            ia, na = idxs[k], idxs[k + 1]
            ib, _ = idxs[k + stride], idxs[k + stride + 1]
            ic, _ = idxs[k + 2 * stride], idxs[k + 2 * stride + 1]
            pa, pb, pc = positions[ia], positions[ib], positions[ic]
            ab = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
            ac = (pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])
            gx = ab[1] * ac[2] - ab[2] * ac[1]
            gy = ab[2] * ac[0] - ab[0] * ac[2]
            gz = ab[0] * ac[1] - ab[1] * ac[0]
            glen = math.sqrt(gx * gx + gy * gy + gz * gz)
            assert glen > 1e-9
            out.append((normals[na], (gx / glen, gy / glen, gz / glen)))
    return out


class TestSignageBatchingWindingAndReadability:
    def test_front_face_winding_and_oncoming_normals_all_shapes(self) -> None:
        # All GOST shapes must wind CCW toward -Y in local space (zero backface culling)
        for code in ("2.1", "2.3.1", "2.4", "2.5", "3.24_60", "5.19.1", "6.16", "1.11.1"):
            spec = GOST_SIGN_CATALOG[code]
            xml = build_sign_mesh_xml(
                f"chk_{spec.slug}",
                shape=spec.shape,
                width_m=spec.width_m,
                height_m=spec.height_m,
                mount_z_m=1.95,
                front_uv_rect=spec.uv_rect,
                steel_uv_rect=(0.88, 0.0, 0.99, 0.11),
                material_name=GOST_P4_MATERIAL,
            )
            tri_norms = _parse_lod0_triangle_normals(xml)
            front_tris = [(dn, gn) for dn, gn in tri_norms if abs(dn[1] + 1.0) < 1e-4 and abs(dn[0]) < 1e-4]
            back_tris = [(dn, gn) for dn, gn in tri_norms if abs(dn[1] - 1.0) < 1e-4 and abs(dn[0]) < 1e-4]
            assert front_tris, f"{code} ({spec.shape}) missing front face"
            assert back_tris, f"{code} ({spec.shape}) missing back face"
            for dn, gn in front_tris + back_tris:
                dot = dn[0] * gn[0] + dn[1] * gn[1] + dn[2] * gn[2]
                assert dot > 0.99, f"{code} ({spec.shape}) inverted winding: declared={dn} geom={gn}"

        # Chunked sign oriented for Northbound (+Y) travel must face South (-Y) toward approaching driver
        yaw_north = math.atan2(0.0, 1.0)
        spec_tri = GOST_SIGN_CATALOG["2.4"]
        chunk_xml = build_sign_chunk_xml(
            "sign_chunk_0_0",
            [
                {
                    "shape": spec_tri.shape,
                    "width_m": spec_tri.width_m,
                    "height_m": spec_tri.height_m,
                    "mount_z_m": 1.95,
                    "front_uv_rect": spec_tri.uv_rect,
                    "steel_uv_rect": (0.88, 0.0, 0.99, 0.11),
                    "material_name": GOST_P4_MATERIAL,
                    "double_post": False,
                    "x": 10.0,
                    "y": 20.0,
                    "z": 0.0,
                    "yaw_rad": yaw_north,
                },
                {
                    "shape": "triangle",
                    "width_m": 0.90,
                    "height_m": 0.78,
                    "mount_z_m": 1.95,
                    "front_uv_rect": GOST_SIGN_CATALOG["1.11.1"].uv_rect,
                    "steel_uv_rect": (0.88, 0.0, 0.99, 0.11),
                    "material_name": GOST_P4_MATERIAL,
                    "double_post": False,
                    "x": 15.0,
                    "y": 40.0,
                    "z": 0.0,
                    # Eastbound (+X) travel -> face must point West (-X)
                    "yaw_rad": math.atan2(-1.0, 0.0),
                },
            ],
            chunk_origin=(250.0, 250.0, 0.0),
        )
        tri_norms = _parse_lod0_triangle_normals(chunk_xml)
        # Filter horizontal-normal plate triangles (excluding vertical pole sides with uv/normal mix)
        plate_faces = [(dn, gn) for dn, gn in tri_norms if abs(dn[2]) < 1e-4 and (abs(dn[0]) > 0.99 or abs(dn[1]) > 0.99)]
        assert any(gn[1] < -0.99 and dn[1] < -0.99 for dn, gn in plate_faces)
        assert any(gn[0] < -0.99 and dn[0] < -0.99 for dn, gn in plate_faces)
        for dn, gn in plate_faces:
            assert dn[0] * gn[0] + dn[1] * gn[1] + dn[2] * gn[2] > 0.99

    def test_500m_spatial_chunking_for_signs_and_poles_and_backward_compat(self, tmp_path: Path) -> None:
        prov = RuleProvenance("osm", ConfidenceLevel.EXPLICIT, "test")
        # 1,800 m highway + 900 m tertiary road spanning >= 4 x 500 m cells
        seg_h1 = _make_seg("sh1", 10, 1, 2, np.array([[0.0, 0.0], [900.0, 0.0]]), highway="primary", speed_kph=90.0, road_ref="Р-152")
        seg_h2 = _make_seg("sh2", 11, 2, 3, np.array([[900.0, 0.0], [1800.0, 0.0]]), highway="primary", speed_kph=70.0, road_ref="Р-152")
        seg_t1 = _make_seg("st1", 12, 2, 4, np.array([[900.0, 0.0], [900.0, 900.0]]), role=RoadRole.COLLECTOR.value, highway="tertiary", speed_kph=60.0, street_name="ул. Центральная")
        shuya = SettlementZoneIR(
            "set_sh", 201, "Шуя", "town",
            ((1750.0, -50.0), (1850.0, -50.0), (1850.0, 50.0), (1750.0, 50.0)),
            (1750.0, -50.0, 1850.0, 50.0), 60.0, True, prov,
        )
        junc = JunctionIR(
            junction_id="j_2",
            node_id=2,
            xy=(900.0, 0.0),
            z=0.0,
            kind=JunctionKind.T_JUNCTION.value,
            approaches=(
                JunctionApproachIR("sh1", 10, True, 270.0, (-1.0, 0.0), RoadRole.HIGHWAY.value, "primary", 1, 1, 7.5, 80, "main"),
                JunctionApproachIR("sh2", 11, False, 90.0, (1.0, 0.0), RoadRole.HIGHWAY.value, "primary", 1, 1, 7.5, 80, "main"),
                JunctionApproachIR("st1", 12, False, 0.0, (0.0, 1.0), RoadRole.COLLECTOR.value, "tertiary", 1, 1, 7.5, 50, "yield"),
            ),
            maneuvers=(), turn_restrictions=(), conflict_pairs=(), stop_lines=(), crosswalks=(), islands=(), signalized=False, signal_groups=(),
        )
        ir = RoadNetworkIR(
            segments=(seg_h1, seg_h2, seg_t1),
            junctions=(junc,),
            crosswalks=(), bus_stops=(), level_crossings=(), settlements=(shuya,), rules=(), turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        roads = [
            Road(
                osm_id=s.osm_way_id, highway=s.highway, points=s.points_xy, width_m=s.width_m,
                lanes=s.total_lanes, surface=s.surface, oneway=s.oneway, bridge=False, tunnel=False,
                layer=0, name=s.street_name, maxspeed_kph=s.speed_limit_kph, priority=s.priority_rank,
                drivable=True, material_key="Asphalt", decal_material="road_asphalt_2lane",
            )
            for s in ir.segments
        ]
        elev = np.full((64, 64), 100.0, dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-200.0, origin_y=-200.0, cell_size_m=50.0)

        # Chunked build (default 500 m grid)
        chunk_dir = tmp_path / "chunked"
        tree_c = SceneTree(level_id="chunk_lvl")
        counts_c = add_roadside_props_to_scene(tree_c, roads, build, level_dir=chunk_dir, network_ir=ir)
        assert counts_c["signs"] >= 6
        assert counts_c["poles"] >= 10
        assert 2 <= counts_c["sign_chunks"] < counts_c["signs"]
        assert 2 <= counts_c["pole_chunks"] < counts_c["poles"]

        objs_c = tree_c.objects[ROAD_PROPS_GROUP]
        sign_chunks = [o for o in objs_c if "/art/shapes/signage/sign_chunk_" in o.get("shapeName", "")]
        pole_chunks = [o for o in objs_c if "/art/shapes/props/rusng_pole_chunk_" in o.get("shapeName", "")]
        spot_lights_c = [o for o in objs_c if o.get("class") == "SpotLight"]
        assert len(sign_chunks) == counts_c["sign_chunks"]
        assert len(pole_chunks) == counts_c["pole_chunks"]
        assert len(spot_lights_c) == counts_c["spot_lights"]
        assert len(objs_c) == counts_c["sign_chunks"] + counts_c["pole_chunks"] + counts_c["spot_lights"]

        # Verify props materials + pole textures + Colmesh-1 + LODs
        props_mat_path = chunk_dir / "art" / "shapes" / "props" / "main.materials.json"
        assert props_mat_path.is_file()
        props_mats = json.loads(props_mat_path.read_text(encoding="utf-8"))
        assert RUSNG_POLE_MATERIAL in props_mats
        for suffix in ("b.color.png", "r.data.png", "m.data.png"):
            assert (chunk_dir / "art" / "shapes" / "props" / f"rusng_pole_atlas_{suffix}").is_file()
        for pc in pole_chunks:
            rel = pc["shapeName"].split("/chunk_lvl/", 1)[1]
            assert _count_colmesh_tris(chunk_dir / rel, expected_nulldetail="nulldetail4") >= 12

        # Unchunked backward compatibility (batch_chunks=False) with fresh reservation index
        flat_dir = tmp_path / "flat"
        tree_f = SceneTree(level_id="flat_lvl")
        counts_f = add_roadside_props_to_scene(
            tree_f,
            roads,
            build,
            level_dir=flat_dir,
            network_ir=ir,
            reservation_index=SpatialReservationIndex(),
            batch_chunks=False,
        )
        assert counts_f["sign_chunks"] == 0
        assert counts_f["pole_chunks"] == 0
        assert counts_f["signs"] == counts_c["signs"]
        assert counts_f["poles"] == counts_c["poles"]
        objs_f = tree_f.objects[ROAD_PROPS_GROUP]
        assert len(objs_f) == counts_f["signs"] + counts_f["poles"] + counts_f["spot_lights"]
        assert any(o.get("shapeName") == POLE_LIGHT_SINGLE for o in objs_f)
        # The untagged side street uses bare utility poles, not floating lights.
        side_street = [o for o in objs_f if o["position"][1] > 30]
        assert any(o.get("shapeName") == POLE_WOOD_OLD for o in side_street)
        assert not any(o["class"] == "SpotLight" for o in side_street)

    def test_p5_highway_board_scale_lod_and_overflow_integrity(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import ivanovo2beam.roads.signage as signage_mod

        prov = RuleProvenance("osm", ConfidenceLevel.EXPLICIT, "test")
        seg_in = _make_seg("sin", 1, 10, 1, np.array([[-300.0, 0.0], [0.0, 0.0]]), road_ref="Р-152")
        seg_out = _make_seg("sout", 2, 1, 2, np.array([[0.0, 0.0], [2000.0, 0.0]]), road_ref="Р-152")
        seg_side = _make_seg("sside", 3, 1, 3, np.array([[0.0, 0.0], [0.0, 1500.0]]), road_ref="24К-172")
        set_a = SettlementZoneIR("sa", 101, "Кинешма", "town", ((1950.0, -50.0), (2050.0, -50.0), (2050.0, 50.0), (1950.0, 50.0)), (1950.0, -50.0, 2050.0, 50.0), 60.0, True, prov)
        set_b = SettlementZoneIR("sb", 102, "Палех", "town", ((-50.0, 1450.0), (50.0, 1450.0), (50.0, 1550.0), (-50.0, 1550.0)), (-50.0, 1450.0, 50.0, 1550.0), 60.0, True, prov)
        junc = JunctionIR(
            junction_id="j_1", node_id=1, xy=(0.0, 0.0), z=0.0, kind=JunctionKind.T_JUNCTION.value,
            approaches=(
                JunctionApproachIR("sin", 1, True, 270.0, (-1.0, 0.0), RoadRole.HIGHWAY.value, "primary", 1, 1, 7.5, 80, "main"),
                JunctionApproachIR("sout", 2, False, 90.0, (1.0, 0.0), RoadRole.HIGHWAY.value, "primary", 1, 1, 7.5, 80, "main"),
                JunctionApproachIR("sside", 3, False, 0.0, (0.0, 1.0), RoadRole.HIGHWAY.value, "primary", 1, 1, 7.5, 80, "main"),
            ),
            maneuvers=(), turn_restrictions=(), conflict_pairs=(), stop_lines=(), crosswalks=(), islands=(), signalized=False, signal_groups=(),
        )
        ir = RoadNetworkIR(
            segments=(seg_in, seg_out, seg_side), junctions=(junc,),
            crosswalks=(), bus_stops=(), level_crossings=(), settlements=(set_a, set_b), rules=(), turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        plans = plan_gost_signage(ir)
        b6101 = [p.board for p in plans if p.gost_code == "6.10.1" and p.board is not None]
        assert len(b6101) >= 1
        for b in b6101:
            assert 2.40 <= b.width_m <= 3.40
            assert b.height_m >= 0.85
            assert b.px_width >= 360

        # Force multi-page P5 atlas overflow (> 1 page) and verify chunked DAE + material integrity
        orig_pack = signage_mod.pack_cyrillic_boards
        monkeypatch.setattr(
            signage_mod,
            "pack_cyrillic_boards",
            lambda boards: orig_pack(boards, atlas_width=360, atlas_height=220, max_pages=1),
        )
        tree = SceneTree(level_id="p5_lvl")
        placed, stats = place_gost_signage_for_network(
            tree, ir, level_dir=tmp_path, chunk_size_m=DEFAULT_SIGNAGE_CHUNK_SIZE_M
        )
        assert stats["sign_chunks"] >= 1
        assert len(placed) >= 1
        assert stats["p5_atlas_pages"] >= 2
        mat_doc = json.loads((tmp_path / "art" / "shapes" / "signage" / "main.materials.json").read_text(encoding="utf-8"))
        assert GOST_P4_MATERIAL in mat_doc
        for mname in stats["p5_materials"]:
            assert mname in mat_doc
        referenced_mats: set[str] = set()
        for obj in tree.objects[ROAD_PROPS_GROUP]:
            rel = obj["shapeName"].split("/p5_lvl/", 1)[1]
            dae_p = tmp_path / rel
            assert dae_p.is_file()
            _count_colmesh_tris(dae_p, expected_nulldetail="nulldetail2")
            root = ET.parse(dae_p).getroot()
            for tri in root.findall(".//c:triangles", _COLLADA_NS):
                mat = tri.attrib.get("material")
                if mat:
                    assert mat in mat_doc
                    referenced_mats.add(mat)
        assert any(m.startswith("gost_p5_cyrillic_") for m in referenced_mats)

    def test_p4_and_p5_back_faces_use_dark_galvanized_metal_uv(self) -> None:
        from ivanovo2beam.roads.signage import (
            _GALV_CELL,
            CyrillicBoardSpec,
            _cell_uv_rect,
            pack_cyrillic_boards,
        )

        # 1. P4 atlas galvanized cell (7, 7) must be matte light galvanized steel, not blank white
        base_img, rough_img, _metal_img = build_gost_p4_atlas_images()
        gx0 = _GALV_CELL[0] * 256 + 16
        gy0 = _GALV_CELL[1] * 256 + 16
        r, g, b, a = base_img.getpixel((gx0, gy0))
        assert a == 255
        assert 175 <= r <= 225 and 180 <= g <= 230 and 185 <= b <= 235
        assert rough_img.getpixel((gx0, gy0)) >= 95

        # 2. P5 Cyrillic atlas galvanized swatch must also be matte light galvanized steel
        board = CyrillicBoardSpec(
            board_id="back_chk",
            gost_code="6.10.1",
            lines=("Иваново",),
            width_m=2.0,
            height_m=0.8,
            px_width=320,
            px_height=128,
        )
        packed = pack_cyrillic_boards([board])
        slot = packed.slots_by_key[board.content_key]
        su0, sv0, su1, sv1 = slot.steel_uv_rect
        px_sw = int(((su0 + su1) * 0.5) * P5_ATLAS_WIDTH)
        py_sw = int((1.0 - (sv0 + sv1) * 0.5) * P5_ATLAS_HEIGHT)
        pr, pg, pb, pa = packed.pages[slot.page_index].getpixel((px_sw, py_sw))
        assert pa == 255
        assert 175 <= pr <= 225 and 180 <= pg <= 230 and 185 <= pb <= 235

        # 3. Both P4 & P5 plates emit back-facing quads at y=-0.032 with UVs inside steel_uv_rect
        p4_spec = GOST_SIGN_CATALOG["5.19.1"]
        p4_steel = _cell_uv_rect(*_GALV_CELL)
        for xml, st_uv in (
            (
                build_sign_mesh_xml(
                    "chk_p4_back",
                    shape=p4_spec.shape,
                    width_m=p4_spec.width_m,
                    height_m=p4_spec.height_m,
                    mount_z_m=2.1,
                    front_uv_rect=p4_spec.uv_rect,
                    steel_uv_rect=p4_steel,
                    material_name=GOST_P4_MATERIAL,
                ),
                p4_steel,
            ),
            (
                build_sign_mesh_xml(
                    "chk_p5_back",
                    shape="rect_wide",
                    width_m=board.width_m,
                    height_m=board.height_m,
                    mount_z_m=2.5,
                    front_uv_rect=slot.uv_rect,
                    steel_uv_rect=slot.steel_uv_rect,
                    material_name=slot.material_name,
                ),
                slot.steel_uv_rect,
            ),
        ):
            root = ET.fromstring(xml)
            for suffix in ("_a40-mesh", "_a12-mesh"):
                geom = next(g for g in root.findall(".//c:geometry", _COLLADA_NS) if g.attrib["id"].endswith(suffix))
                pos_arr = [float(v) for v in geom.find(".//c:source[1]/c:float_array", _COLLADA_NS).text.split()]
                nrm_arr = [float(v) for v in geom.find(".//c:source[2]/c:float_array", _COLLADA_NS).text.split()]
                uv_arr = [float(v) for v in geom.find(".//c:source[3]/c:float_array", _COLLADA_NS).text.split()]
                p_vals = [int(v) for v in geom.find(".//c:triangles/c:p", _COLLADA_NS).text.split()]
                back_uvs = []
                for k in range(0, len(p_vals), 9):
                    for vi in (0, 3, 6):
                        pi, ni, ui = p_vals[k + vi], p_vals[k + vi + 1], p_vals[k + vi + 2]
                        ny = nrm_arr[ni * 3 + 1]
                        py = pos_arr[pi * 3 + 1]
                        if abs(ny - 1.0) < 1e-4 and abs(py + 0.032) < 1e-4:
                            back_uvs.append((uv_arr[ui * 2], uv_arr[ui * 2 + 1]))
                assert back_uvs, f"Missing back plate vertices in {suffix}"
                for u, v in back_uvs:
                    assert st_uv[0] - 1e-5 <= u <= st_uv[2] + 1e-5
                    assert st_uv[1] - 1e-5 <= v <= st_uv[3] + 1e-5

    def test_urban_6102_scale_sidewalk_verge_clearance_z_anchor_and_separation(self, tmp_path: Path) -> None:
        from ivanovo2beam.roads.semantics import SidewalkCorridorIR

        prov = RuleProvenance("osm", ConfidenceLevel.EXPLICIT, "test")
        seg_in = _make_seg(
            "urb_in", 10, 1, 2, np.array([[-120.0, 0.0], [0.0, 0.0]]),
            role=RoadRole.ARTERIAL.value, highway="secondary", width_m=7.0, speed_kph=60.0,
            in_settlement=True, settlement_name="Иваново", street_name="ул. Лежневская",
        )
        seg_out = _make_seg(
            "urb_out", 11, 2, 3, np.array([[0.0, 0.0], [120.0, 0.0]]),
            role=RoadRole.ARTERIAL.value, highway="secondary", width_m=7.0, speed_kph=60.0,
            in_settlement=True, settlement_name="Иваново", street_name="ул. Лежневская",
        )
        seg_side = _make_seg(
            "urb_side", 12, 2, 4, np.array([[0.0, 0.0], [0.0, 100.0]]),
            role=RoadRole.COLLECTOR.value, highway="tertiary", width_m=6.5, speed_kph=60.0,
            in_settlement=True, settlement_name="Иваново", street_name="ул. Станкостроителей",
        )
        junc = JunctionIR(
            junction_id="j_urb", node_id=2, xy=(0.0, 0.0), z=0.0, kind=JunctionKind.T_JUNCTION.value,
            approaches=(
                JunctionApproachIR("urb_in", 10, True, 270.0, (-1.0, 0.0), RoadRole.ARTERIAL.value, "secondary", 1, 1, 7.0, 60, "main"),
                JunctionApproachIR("urb_out", 11, False, 90.0, (1.0, 0.0), RoadRole.ARTERIAL.value, "secondary", 1, 1, 7.0, 60, "main"),
                JunctionApproachIR("urb_side", 12, False, 0.0, (0.0, 1.0), RoadRole.COLLECTOR.value, "tertiary", 1, 1, 6.5, 60, "yield"),
            ),
            maneuvers=(), turn_restrictions=(), conflict_pairs=(), stop_lines=(), crosswalks=(), islands=(), signalized=False, signal_groups=(),
        )
        sw = SidewalkCorridorIR("sw_urb_in_R", "urb_in", "right", np.array([[-120.0, -5.75], [0.0, -5.75]]), 2.0, 1.5)
        res_idx = SpatialReservationIndex()
        urban = UrbanExportIR((), (), (sw,), (), (), (), (), res_idx)
        ir = RoadNetworkIR(
            segments=(seg_in, seg_out, seg_side), junctions=(junc,),
            crosswalks=(), bus_stops=(), level_crossings=(), settlements=(), rules=(), turn_restrictions=(),
            urban=urban,
        )

        # 1. Verify urban 6.10.2 board dimensions are compact driver-eye scale & placed on outer verge behind sidewalk
        plans = plan_gost_signage(ir)
        b6102 = [p for p in plans if p.gost_code == "6.10.2"]
        assert b6102
        for p in b6102:
            assert p.board is not None
            assert 1.35 <= p.board.width_m <= 2.25
            assert 0.55 <= p.board.height_m <= 0.95
            assert p.has_sidewalk is True
            # Outer verge offset behind sidewalk: >= half_width_m + 2.8 m
            assert abs(p.xy[1]) >= p.half_width_m + 2.80 - 1e-4

        elev = np.full((16, 16), 100.0, dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-200.0, origin_y=-200.0, cell_size_m=40.0)
        tree = SceneTree(level_id="urb_lvl")
        placed, _ = place_gost_signage_for_network(
            tree, ir, build, level_dir=tmp_path / "outer", batch_chunks=False
        )
        # No placed sign occludes another same-direction sign within 5.5 m
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                d = math.hypot(placed[i].x - placed[j].x, placed[i].y - placed[j].y)
                assert d >= 2.5
                if abs(placed[i].yaw_rad - placed[j].yaw_rad) < 0.35:
                    assert d >= 5.5 - 1e-4
        # Outer verge signs anchor directly to terrain (100.0 - 0.04)
        urb_6102 = next(ps for ps in placed if ps.gost_code == "6.10.2")
        assert abs(urb_6102.y) >= 3.5 + 2.80 - 1e-4
        assert urb_6102.z == pytest.approx(99.96, abs=1e-3)

        # 2. Block outer verge along urb_in with a building; compact signs fall back to curb verge with +0.15 m Z
        res_blocked = SpatialReservationIndex()
        res_blocked.reserve_polygon(
            "facade_block",
            ReservationKind.BUILDING.value,
            [(-120.0, -10.0), (0.0, -10.0), (0.0, -5.8), (-120.0, -5.8)],
            margin_m=0.0,
        )
        tree_fb = SceneTree(level_id="urb_fb")
        placed_fb, _ = place_gost_signage_for_network(
            tree_fb, ir, build, level_dir=tmp_path / "fallback", reservation_index=res_blocked, batch_chunks=False
        )
        # Compact 3.24 speed sign falls back onto sidewalk/curb band and anchors at +0.15 m sidewalk surface
        fb_spd = next(ps for ps in placed_fb if ps.segment_id == "urb_in" and ps.gost_code.startswith("3.24_"))
        assert 3.5 + 0.20 <= abs(fb_spd.y) <= 3.5 + 2.25
        assert fb_spd.z == pytest.approx(100.0 + 0.15 - 0.04, abs=1e-3)
        # Wide 6.10.2 board NEVER falls back onto the middle of the sidewalk
        assert not any(ps.gost_code == "6.10.2" and 3.5 + 0.20 <= abs(ps.y) <= 3.5 + 2.25 for ps in placed_fb)

    def test_unchunked_sign_rotation_matrix_matches_row_vector_convention(self, tmp_path: Path) -> None:
        from ivanovo2beam.roads.signage import _sign_yaw_for_travel, _yaw_to_rot_matrix

        for tx, ty in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
            yaw = _sign_yaw_for_travel(tx, ty)
            rm = _yaw_to_rot_matrix(yaw)
            # Under BeamNG row-vector multiplication v_world = v_local * M, local -Y = (-rm[3], -rm[4])
            front_xy = (-rm[3], -rm[4])
            assert front_xy == pytest.approx((-tx, -ty), abs=1e-5)

        # Also verify urban 28 m arterial block populates 6.10.2 white directional sign
        seg_in = _make_seg(
            "short_urb_in", 20, 1, 2, np.array([[-28.0, 0.0], [0.0, 0.0]]),
            role=RoadRole.ARTERIAL.value, highway="secondary", width_m=7.0, speed_kph=60.0,
            in_settlement=True, settlement_name="Иваново", street_name="ул. Лежневская",
        )
        seg_out = _make_seg(
            "short_urb_out", 21, 2, 3, np.array([[0.0, 0.0], [100.0, 0.0]]),
            role=RoadRole.ARTERIAL.value, highway="secondary", width_m=7.0, speed_kph=60.0,
            in_settlement=True, settlement_name="Иваново", street_name="пр. Ленина",
        )
        seg_side = _make_seg(
            "short_urb_side", 22, 2, 4, np.array([[0.0, 0.0], [0.0, 80.0]]),
            role=RoadRole.COLLECTOR.value, highway="tertiary", width_m=6.5, speed_kph=60.0,
            in_settlement=True, settlement_name="Иваново", street_name="ул. 8 Марта",
        )
        junc = JunctionIR(
            junction_id="j_short_urb", node_id=2, xy=(0.0, 0.0), z=0.0, kind=JunctionKind.T_JUNCTION.value,
            approaches=(
                JunctionApproachIR("short_urb_in", 20, True, 270.0, (-1.0, 0.0), RoadRole.ARTERIAL.value, "secondary", 1, 1, 7.0, 60, "main"),
                JunctionApproachIR("short_urb_out", 21, False, 90.0, (1.0, 0.0), RoadRole.ARTERIAL.value, "secondary", 1, 1, 7.0, 60, "main"),
                JunctionApproachIR("short_urb_side", 22, False, 0.0, (0.0, 1.0), RoadRole.COLLECTOR.value, "tertiary", 1, 1, 6.5, 60, "yield"),
            ),
            maneuvers=(), turn_restrictions=(), conflict_pairs=(), stop_lines=(), crosswalks=(), islands=(), signalized=False, signal_groups=(),
        )
        ir = RoadNetworkIR(
            segments=(seg_in, seg_out, seg_side), junctions=(junc,),
            crosswalks=(), bus_stops=(), level_crossings=(), settlements=(), rules=(), turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        plans = plan_gost_signage(ir)
        assert any(p.gost_code == "6.10.2" and p.segment_id == "short_urb_in" for p in plans)

    def test_urban_avenues_use_thin_dark_wire_spans_not_truss_gantries(self, tmp_path: Path) -> None:
        from ivanovo2beam.roads.semantics import PedestrianCrossingIR
        from ivanovo2beam.roads.signage import (
            OverheadGantryPlan,
            OverheadSignMount,
            _DARK_WIRE_CELL,
            _POLE_CONCRETE_CELL,
            _cell_uv_rect,
            build_gost_p4_atlas_images,
            build_overhead_gantry_xml,
            place_gost_signage_for_network,
            plan_overhead_gantries,
        )

        prov = RuleProvenance("osm", ConfidenceLevel.EXPLICIT, "test")

        # 1. Urban 4-lane primary avenue junction approach + crosswalk -> ALWAYS wire_span (never truss portal/cantilever)
        seg_in = _make_seg(
            "urb_ave_in", 41, 1, 2, np.array([[-120.0, 0.0], [0.0, 0.0]]),
            role=RoadRole.ARTERIAL.value, highway="primary", width_m=14.0,
            lanes_fwd=2, lanes_bwd=2, speed_kph=60.0, in_settlement=True,
            settlement_name="Иваново", street_name="Шереметевский пр.",
        )
        seg_out = _make_seg(
            "urb_ave_out", 42, 2, 3, np.array([[0.0, 0.0], [120.0, 0.0]]),
            role=RoadRole.ARTERIAL.value, highway="primary", width_m=14.0,
            lanes_fwd=2, lanes_bwd=2, speed_kph=60.0, in_settlement=True,
            settlement_name="Иваново", street_name="Шереметевский пр.",
        )
        seg_side = _make_seg(
            "urb_side", 43, 2, 4, np.array([[0.0, 0.0], [0.0, 90.0]]),
            role=RoadRole.COLLECTOR.value, highway="tertiary", width_m=8.0,
            lanes_fwd=1, lanes_bwd=1, speed_kph=60.0, in_settlement=True,
            settlement_name="Иваново", street_name="ул. Пушкина",
        )
        cw = PedestrianCrossingIR(
            "cw_urb_sig", 4101, "urb_ave_in", 95.0, (-25.0, 0.0), (1.0, 0.0), 4.0,
            "traffic_signals", True, True, "1.14.1", ("5.19.1", "5.19.2"), (), prov,
        )
        junc = JunctionIR(
            junction_id="j_urb_ave", node_id=2, xy=(0.0, 0.0), z=0.0, kind=JunctionKind.T_JUNCTION.value,
            approaches=(
                JunctionApproachIR("urb_ave_in", 41, True, 270.0, (-1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 2, 2, 14.0, 60, "signal"),
                JunctionApproachIR("urb_ave_out", 42, False, 90.0, (1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 2, 2, 14.0, 60, "signal"),
                JunctionApproachIR("urb_side", 43, False, 0.0, (0.0, 1.0), RoadRole.COLLECTOR.value, "tertiary", 1, 1, 8.0, 60, "signal"),
            ),
            maneuvers=(), turn_restrictions=(), conflict_pairs=(), stop_lines=(),
            crosswalks=("cw_urb_sig",), islands=(), signalized=True, signal_groups=(),
        )
        ir_urb = RoadNetworkIR(
            segments=(seg_in, seg_out, seg_side), junctions=(junc,),
            crosswalks=(cw,), bus_stops=(), level_crossings=(), settlements=(),
            rules=(), turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        g_plans = plan_overhead_gantries(ir_urb)
        assert g_plans, "Expected overhead wire spans on urban avenue"
        assert all(p.kind == "wire_span" for p in g_plans), f"Unexpected truss gantry on urban avenue: {g_plans}"
        assert any(p.category == "crosswalk" and p.has_signal for p in g_plans)

        # 2. Rural primary 90 km/h outside built-up area -> NO heavy truss gantry
        seg_rur = _make_seg(
            "rur_prim_90", 44, 1, 2, np.array([[-120.0, 0.0], [0.0, 0.0]]),
            role=RoadRole.HIGHWAY.value, highway="primary", width_m=14.0,
            lanes_fwd=2, lanes_bwd=2, speed_kph=90.0, in_settlement=False,
        )
        cw_rur = PedestrianCrossingIR(
            "cw_rur", 4401, "rur_prim_90", 60.0, (-60.0, 0.0), (1.0, 0.0), 4.0,
            "uncontrolled", True, False, "1.14.1", ("5.19.1",), (), prov,
        )
        ir_rur = RoadNetworkIR(
            segments=(seg_rur,), junctions=(), crosswalks=(cw_rur,),
            bus_stops=(), level_crossings=(), settlements=(), rules=(), turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        assert plan_overhead_gantries(ir_rur) == []

        # 3. Rural trunk 90 km/h outside built-up area -> heavy truss gantry allowed
        seg_trunk = _make_seg(
            "rur_trunk_90", 45, 1, 2, np.array([[-120.0, 0.0], [0.0, 0.0]]),
            role=RoadRole.HIGHWAY.value, highway="trunk", width_m=14.0,
            lanes_fwd=2, lanes_bwd=2, speed_kph=90.0, in_settlement=False,
        )
        cw_trunk = PedestrianCrossingIR(
            "cw_trunk", 4501, "rur_trunk_90", 60.0, (-60.0, 0.0), (1.0, 0.0), 4.0,
            "traffic_signals", True, True, "1.14.1", ("5.19.1",), (), prov,
        )
        ir_trunk = RoadNetworkIR(
            segments=(seg_trunk,), junctions=(), crosswalks=(cw_trunk,),
            bus_stops=(), level_crossings=(), settlements=(), rules=(), turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        trunk_plans = plan_overhead_gantries(ir_trunk)
        assert any(p.kind == "g_cantilever" for p in trunk_plans)

        # 4. Verify dark wire & weathered pole atlas cells + thin sagging cable geometry + pole reuse
        base_img, _, _ = build_gost_p4_atlas_images()
        wx = _DARK_WIRE_CELL[0] * 256 + 128
        wy = _DARK_WIRE_CELL[1] * 256 + 128
        wire_rgb = base_img.getpixel((wx, wy))[:3]
        assert max(wire_rgb) <= 65, f"Expected dark steel cable color, got {wire_rgb}"
        px = _POLE_CONCRETE_CELL[0] * 256 + 128
        py = _POLE_CONCRETE_CELL[1] * 256 + 128
        pole_rgb = base_img.getpixel((px, py))[:3]
        assert 120 <= pole_rgb[0] <= 170, f"Expected weathered concrete pole color, got {pole_rgb}"

        ws_plan = OverheadGantryPlan(
            gantry_id="ws_test", kind="wire_span", segment_id="urb_ave_in", category="crosswalk",
            anchor_xy=(0.0, 0.0), travel_xy=(1.0, 0.0), road_half_width_m=7.0, verge_margin_m=1.25,
            clearance_z_m=5.5,
            mounts=(OverheadSignMount(3.0, "5.19.1", 0.95, 0.95, None, True),),
            has_signal=True,
        )
        xml_new = build_overhead_gantry_xml(
            "ws_new", ws_plan,
            mounts_uv=[(GOST_P4_MATERIAL, _cell_uv_rect(0, 6), _cell_uv_rect(7, 7))],
        )
        # Reusing both existing streetlight poles must omit both pole Colmesh boxes
        elev = np.full((32, 32), 100.0, dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-200.0, origin_y=-200.0, cell_size_m=20.0)
        tree = SceneTree(level_id="ws_reuse_lvl")
        _, stats = place_gost_signage_for_network(
            tree, ir_urb, build, level_dir=tmp_path, batch_chunks=False,
            existing_pole_positions=[(-25.0, -8.25), (-25.0, 8.25)],
        )
        assert stats["overhead_gantries"] >= 1
        assert "ws_new" in xml_new
        ws_reused_plan = OverheadGantryPlan(
            gantry_id="ws_reused", kind="wire_span", segment_id="urb_ave_in", category="crosswalk",
            anchor_xy=(0.0, 0.0), travel_xy=(1.0, 0.0), road_half_width_m=7.0, verge_margin_m=1.25,
            clearance_z_m=5.5,
            mounts=(OverheadSignMount(3.0, "5.19.1", 0.95, 0.95, None, True),),
            reuse_left_pole=True, reuse_right_pole=True,
        )
        assert ws_reused_plan.new_column_world_xy() == []
        assert len(ws_reused_plan.column_world_xy()) == 2




