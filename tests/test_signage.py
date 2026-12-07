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
from ivanovo2beam.osm.types import OsmData, OsmWay
from ivanovo2beam.roads.build import build_carriageway_index
from ivanovo2beam.roads.network import Road
from ivanovo2beam.roads.props import ROAD_PROPS_GROUP, add_roadside_props_to_scene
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
    GOST_ATLAS_GUTTER_PX,
    GOST_ATLAS_SIZE,
    GOST_P4_MATERIAL,
    GOST_SIGN_CATALOG,
    P5_ATLAS_GUTTER_PX,
    P5_ATLAS_HEIGHT,
    P5_ATLAS_WIDTH,
    CyrillicBoardSpec,
    build_gost_p4_atlas_images,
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


def _count_colmesh_tris(dae_path: Path) -> int:
    root = ET.parse(dae_path).getroot()
    node_ids = {n.attrib.get("id") for n in root.findall(".//c:node", _COLLADA_NS)}
    assert "Colmesh-1" in node_ids
    assert "collision-1" in node_ids
    assert "nulldetail4" in node_ids
    assert any(nid and nid.endswith("_40") for nid in node_ids)
    assert any(nid and nid.endswith("_12") for nid in node_ids)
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
        assert counts["guardrails"] >= 1

        objs = tree.objects[ROAD_PROPS_GROUP]
        gost_signs = [o for o in objs if o["name"].startswith("gost_")]
        assert gost_signs

        # 1. Verify every placed sign clears all carriageways by >= 0.5 m and avoids reserved building
        idx = build_carriageway_index(roads)
        for o in gost_signs:
            px, py, _ = o["position"]
            for seg in idx.segments:
                dx, dy = seg.bx - seg.ax, seg.by - seg.ay
                l2 = dx * dx + dy * dy
                t = max(0.0, min(1.0, ((px - seg.ax) * dx + (py - seg.ay) * dy) / l2))
                d = math.hypot(seg.ax + t * dx - px, seg.ay + t * dy - py)
                assert d >= seg.half_width + 0.49, f"{o['name']} too close to road: d={d:.2f} hw={seg.half_width}"
            # Must not sit inside building [-125..-115, -12..-4]
            assert not (-125.5 <= px <= -114.5 and -12.5 <= py <= -3.5)

        # 2. Verify signalized junction suppresses 2.1 priority sign
        assert not any("gost_main_" in o["name"] and abs(o["position"][0]) < 40.0 for o in gost_signs)

        # 3. Verify named river plate ("р. Уводь") & POI metadata JSON exported
        poi_path = tmp_path / "art" / "shapes" / "signage" / "signage_poi_metadata.json"
        assert poi_path.is_file()
        poi = json.loads(poi_path.read_text(encoding="utf-8"))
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
