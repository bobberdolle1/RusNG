"""Offline unit tests for P6 intersections, Russian traffic signals & P7 urban export."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from ivanovo2beam.config import RoadSettings
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData, OsmRelation, OsmWay
from ivanovo2beam.roads.junctions import (
    DEFAULT_ALL_RED_S,
    DEFAULT_GREEN_BLINK_HALF_PERIOD_S,
    DEFAULT_GREEN_BLINK_S,
    DEFAULT_PLANNER_STOP_CLEARANCE_M,
    DEFAULT_RED_YELLOW_S,
    DEFAULT_YELLOW_S,
    MAX_COLMESH_TRIS,
    MAT_SIGNAL_BACKBOARD,
    MAT_SIGNAL_POLE,
    MIN_ALL_RED_S,
    MIN_CROSSWALK_MARGIN_M,
    MIN_PEDESTRIAN_POLE_SPACING_M,
    MIN_PED_TO_VEHICLE_POLE_SPACING_M,
    SignalConflictError,
    SignalControllerPlan,
    SignalPhaseState,
    build_intersection_models,
    build_signal_controller_plan,
    build_signal_mesh,
    emit_signal_assets,
    export_beamng_traffic_signals,
    export_urban_interface,
    place_traffic_signals,
    select_mount_style,
    select_signal_type,
    verify_controller_conflict_free,
)
from ivanovo2beam.roads.railways import Railway
from ivanovo2beam.roads.semantics import (
    ConfidenceLevel,
    ControlType,
    JunctionKind,
    ReservationKind,
    RuleOverrideSet,
    RuleProvenance,
    build_road_network_ir,
    parse_rule_overrides,
)

BBOX = BBox(west=39.0, south=56.1, east=43.2, north=57.8)


@pytest.fixture(scope="module")
def projection():
    return make_projection(BBOX, origin_lon=40.97393, origin_lat=56.99987)


def _build_osm(
    projection,
    *,
    ways: list[tuple[list[tuple[float, float]], dict[str, str], int, list[int] | None]] | None = None,
    tagged_nodes: list[tuple[int, tuple[float, float], dict[str, str]]] | None = None,
    relations: list[OsmRelation] | None = None,
) -> OsmData:
    nodes: dict[int, tuple[float, float]] = {}
    node_tags: dict[int, dict[str, str]] = {}
    coord_to_nid: dict[tuple[int, int], int] = {}
    next_nid = 5000

    def _get_nid(x: float, y: float, explicit_nid: int | None = None) -> int:
        nonlocal next_nid
        if explicit_nid is not None:
            if explicit_nid not in nodes:
                nodes[explicit_nid] = projection.world_to_geo(x, y)
            return explicit_nid
        key = (round(x * 100), round(y * 100))
        if key not in coord_to_nid:
            next_nid += 1
            coord_to_nid[key] = next_nid
            nodes[next_nid] = projection.world_to_geo(x, y)
        return coord_to_nid[key]

    if tagged_nodes:
        for nid, (x, y), tags in tagged_nodes:
            nodes[nid] = projection.world_to_geo(x, y)
            node_tags[nid] = dict(tags)
            coord_to_nid[(round(x * 100), round(y * 100))] = nid

    osm_ways: list[OsmWay] = []
    if ways:
        for coords, tags, way_id, explicit_nids in ways:
            refs = []
            for idx, (x, y) in enumerate(coords):
                enid = explicit_nids[idx] if explicit_nids and idx < len(explicit_nids) else None
                refs.append(_get_nid(x, y, enid))
            osm_ways.append(OsmWay(id=way_id, nodes=tuple(refs), tags=dict(tags)))

    return OsmData(
        nodes=nodes,
        node_tags=node_tags,
        ways=osm_ways,
        relations=list(relations or ()),
        source="synthetic_junctions_test",
    )


class TestAllSixJunctionTypesAndProvenance:
    def test_six_junction_types_and_confidence_flags(self, projection) -> None:
        # 1. T-junction (primary vs residential) at node 100 (0, 0)
        # 2. Four-way signalized with turn:lanes at node 200 (200, 0)
        # 3. Multilane 4+ lane arterial junction at node 300 (400, 0)
        # 4. Oneway split/merge (way55544193-like 1-lane fork) at node 400 (600, 0)
        # 5. Roundabout at nodes 500..503 around (800, 0)
        # 6. Rail level crossing at node 600 (1000, 0)
        ways = [
            # --- 1. T-junction (0, 0) ---
            ([(-60.0, 0.0), (0.0, 0.0)], {"highway": "primary", "lanes": "2"}, 101, [None, 100]),
            ([(0.0, 0.0), (60.0, 0.0)], {"highway": "primary", "lanes": "2"}, 102, [100, None]),
            ([(0.0, 0.0), (0.0, -50.0)], {"highway": "residential", "lanes": "2"}, 103, [100, None]),
            # --- 2. Four-way 2-lane junction at (200, 120) ---
            ([(150.0, 120.0), (200.0, 120.0)], {"highway": "secondary", "lanes": "2"}, 251, [None, 250]),
            ([(200.0, 120.0), (250.0, 120.0)], {"highway": "secondary", "lanes": "2"}, 252, [250, None]),
            ([(200.0, 70.0), (200.0, 120.0)], {"highway": "tertiary", "lanes": "2"}, 253, [None, 250]),
            ([(200.0, 120.0), (200.0, 170.0)], {"highway": "tertiary", "lanes": "2"}, 254, [250, None]),
            # --- 2b. Four-way signalized multilane at (200, 0) with left/right pockets & crosswalks ---
            (
                [(140.0, 0.0), (190.0, 0.0), (200.0, 0.0)],
                {"highway": "secondary", "lanes:forward": "3", "lanes:backward": "1", "turn:lanes:forward": "left|through|right"},
                201,
                [None, 211, 200],
            ),
            ([(200.0, 0.0), (260.0, 0.0)], {"highway": "secondary", "lanes": "2"}, 202, [200, None]),
            ([(200.0, -60.0), (200.0, -10.0), (200.0, 0.0)], {"highway": "tertiary", "lanes": "2"}, 203, [None, 212, 200]),
            ([(200.0, 0.0), (200.0, 60.0)], {"highway": "tertiary", "lanes": "2"}, 204, [200, None]),
            # --- 3. Multilane at (400, 0) ---
            ([(340.0, 0.0), (400.0, 0.0)], {"highway": "trunk", "lanes": "4", "lanes:forward": "2", "lanes:backward": "2"}, 301, [None, 300]),
            ([(400.0, 0.0), (460.0, 0.0)], {"highway": "trunk", "lanes": "4", "lanes:forward": "2", "lanes:backward": "2"}, 302, [300, None]),
            ([(400.0, -60.0), (400.0, 0.0)], {"highway": "secondary", "lanes": "2"}, 303, [None, 300]),
            # --- 4. Oneway split/merge fork like way55544193 at (600, 0) ---
            ([(540.0, 0.0), (600.0, 0.0)], {"highway": "primary", "lanes": "2"}, 401, [None, 400]),
            ([(600.0, 0.0), (660.0, 8.0)], {"highway": "primary", "lanes": "1", "oneway": "yes"}, 55544193, [400, None]),
            ([(600.0, 0.0), (660.0, -25.0)], {"highway": "primary", "lanes": "1", "oneway": "yes"}, 403, [400, None]),
            # --- 5. Roundabout around (800, 0), radius 15m ---
            (
                [(785.0, 0.0), (800.0, 15.0), (815.0, 0.0), (800.0, -15.0), (785.0, 0.0)],
                {"highway": "secondary", "junction": "roundabout", "lanes": "2", "oneway": "yes"},
                501,
                [500, 502, 503, 504, 500],
            ),
            ([(735.0, 0.0), (785.0, 0.0)], {"highway": "secondary", "lanes": "2"}, 510, [None, 500]),
            ([(815.0, 0.0), (865.0, 0.0)], {"highway": "secondary", "lanes": "2"}, 511, [503, None]),
            ([(800.0, 65.0), (800.0, 15.0)], {"highway": "tertiary", "lanes": "2"}, 512, [None, 502]),
            # --- 6. Rail crossing at (1000, 0) ---
            ([(950.0, 0.0), (1000.0, 0.0), (1050.0, 0.0)], {"highway": "secondary", "lanes": "2"}, 601, [None, 600, None]),
        ]
        tagged_nodes = [
            (200, (200.0, 0.0), {"highway": "traffic_signals"}),
            (211, (190.0, 0.0), {"highway": "crossing", "crossing": "marked"}),
            (212, (200.0, -10.0), {"highway": "crossing", "crossing": "marked"}),
            (600, (1000.0, 0.0), {"railway": "level_crossing"}),
        ]
        osm = _build_osm(projection, ways=ways, tagged_nodes=tagged_nodes)

        import numpy as np

        rail = Railway(
            osm_id=9901,
            railway="rail",
            points=np.array([[1000.0, -50.0], [1000.0, 50.0]], dtype=np.float64),
        )
        overrides = parse_rule_overrides(
            {"junctions": {"junc_100": {"junction_control": "stop", "reason": "manual stop sign"}}}
        )
        network = build_road_network_ir(
            osm,
            projection,
            RoadSettings(),
            railways=[rail],
            overrides=overrides,
        )
        models = build_intersection_models(network)
        by_node = {m.node_id: m for m in models}

        # Verify all 6 JunctionKinds are present and modeled
        kinds = {m.kind for m in models}
        assert JunctionKind.T_JUNCTION.value in kinds
        assert JunctionKind.FOUR_WAY.value in kinds
        assert JunctionKind.MULTILANE.value in kinds
        assert JunctionKind.ONEWAY_SPLIT_MERGE.value in kinds
        assert JunctionKind.ROUNDABOUT.value in kinds
        assert JunctionKind.RAIL_CROSSING.value in kinds

        # 1. Manual override confidence on T-junction junc_100
        m_t = by_node[100]
        assert m_t.priority_confidence == ConfidenceLevel.MANUAL_OVERRIDE
        assert all(a.control == ControlType.STOP.value for a in m_t.approaches)

        # 2. Four-way signalized: explicit confidence, turn pockets, crosswalk clearance >= 1.0m
        m_4 = by_node[200]
        assert m_4.signalized is True
        assert m_4.priority_confidence == ConfidenceLevel.EXPLICIT
        assert len(m_4.crosswalks) == 2
        assert any(pk.turn_kind == "left" for a in m_4.approaches for pk in a.turn_pockets)
        assert any(pk.turn_kind == "right" for a in m_4.approaches for pk in a.turn_pockets)
        for cw in m_4.crosswalks:
            if cw.stop_line_clearance_m is not None:
                assert cw.stop_line_clearance_m >= MIN_CROSSWALK_MARGIN_M - 1e-3
        for a in m_4.approaches:
            if a.stop_line is not None and a.ai_stop_xy is not None:
                dist = math.hypot(a.ai_stop_xy[0] - a.stop_line.xy[0], a.ai_stop_xy[1] - a.stop_line.xy[1])
                assert dist >= DEFAULT_PLANNER_STOP_CLEARANCE_M - 0.1

        # 3. Multilane: inferred hierarchy, median splitter island
        m_ml = by_node[300]
        assert m_ml.priority_confidence == ConfidenceLevel.INFERRED
        assert any(isl.kind == "median_splitter" for isl in m_ml.islands)
        assert any("MAIN" in h for h in m_ml.priority_hierarchy)
        assert any("YIELD" in h for h in m_ml.priority_hierarchy)

        # 4. Oneway split/merge (way55544193): 1.16.2 splitter gore island
        m_split = by_node[400]
        assert m_split.kind == JunctionKind.ONEWAY_SPLIT_MERGE.value
        assert any(isl.gost_code == "1.16.2" and isl.kind == "splitter" for isl in m_split.islands)

        # 5. Roundabout: incoming yields to ring, central island present
        m_rb = by_node[500]
        assert m_rb.kind == JunctionKind.ROUNDABOUT.value
        assert any(isl.kind == "roundabout_center" for isl in m_rb.islands)
        non_rb_app = next(a for a in m_rb.approaches if a.osm_way_id == 510)
        assert non_rb_app.control == ControlType.YIELD.value

        # 6. Rail crossing: unbarriered 1.12 stop line >= 5m upstream
        m_rail = by_node[600]
        assert m_rail.kind == JunctionKind.RAIL_CROSSING.value
        assert len(m_rail.stop_lines) >= 1
        assert all(sl.gost_code == "1.12" and sl.offset_from_junction_m >= 5.0 for sl in m_rail.stop_lines)


class TestSignalControllerAndConflictInvariants:
    def test_zero_concurrent_conflicting_greens_and_safe_ped_phase(self, projection) -> None:
        # Four-way signalized junction with all arms two-way + crosswalks
        ways = [
            ([(0.0, -70.0), (0.0, -10.0), (0.0, 0.0)], {"highway": "secondary", "lanes:forward": "2", "lanes:backward": "1", "turn:lanes:forward": "left|through;right"}, 1, [None, 11, 10]),
            ([(0.0, 0.0), (0.0, 70.0)], {"highway": "secondary", "lanes": "2"}, 2, [10, None]),
            ([(-70.0, 0.0), (0.0, 0.0)], {"highway": "tertiary", "lanes": "2"}, 3, [None, 10]),
            ([(0.0, 0.0), (70.0, 0.0)], {"highway": "tertiary", "lanes": "2"}, 4, [10, None]),
        ]
        tagged_nodes = [
            (10, (0.0, 0.0), {"highway": "traffic_signals"}),
            (11, (0.0, -10.0), {"highway": "crossing", "crossing": "traffic_signals"}),
        ]
        osm = _build_osm(projection, ways=ways, tagged_nodes=tagged_nodes)
        network = build_road_network_ir(osm, projection, RoadSettings())
        models = build_intersection_models(network)
        model = next(m for m in models if m.node_id == 10)

        plan = build_signal_controller_plan(model)
        assert plan.verified_conflict_free is True
        assert plan.cycle_s > 0.0

        # Verify GOST timing constants on all vehicle and pedestrian phases
        for ph in plan.phases:
            assert ph.green_blink_s == pytest.approx(DEFAULT_GREEN_BLINK_S)
            assert ph.green_blink_half_period_s == pytest.approx(DEFAULT_GREEN_BLINK_HALF_PERIOD_S)
            assert ph.all_red_s >= MIN_ALL_RED_S
            if not ph.is_pedestrian_only:
                assert ph.yellow_s == pytest.approx(DEFAULT_YELLOW_S)
                assert ph.red_yellow_s == pytest.approx(DEFAULT_RED_YELLOW_S)

        # Verify crosswalk is covered safely (never concurrent with vehicle on way 1)
        assert any("cw_11" in ph.pedestrian_crossing_ids for ph in plan.phases)
        way1_segs = {s.segment_id for s in network.segments if s.osm_way_id == 1}
        for ph in plan.phases:
            if "cw_11" in ph.pedestrian_crossing_ids:
                for mid in ph.maneuver_ids:
                    man = next(m for m in model.maneuvers if m.maneuver_id == mid)
                    assert man.from_segment_id not in way1_segs and man.to_segment_id not in way1_segs

        # Explicitly verify that violating conflict invariants raises SignalConflictError
        if model.conflict_pairs:
            cp = model.conflict_pairs[0]
            bad_phase = SignalPhaseState(
                phase_index=0,
                name="bad",
                approach_segment_ids=(),
                maneuver_ids=(cp.maneuver_a_id, cp.maneuver_b_id),
                pedestrian_crossing_ids=(),
                active_arrows=(),
                red_yellow_s=2.0,
                green_s=15.0,
                green_blink_s=3.0,
                green_blink_half_period_s=0.5,
                yellow_s=3.0,
                all_red_s=1.0,
                is_pedestrian_only=False,
            )
            bad_plan = SignalControllerPlan(
                controller_id="bad_ctrl",
                junction_id=model.junction_id,
                node_id=model.node_id,
                cycle_s=bad_phase.total_duration_s,
                phases=(bad_phase,),
                signal_groups=(),
                pedestrian_crossing_ids=(),
                verified_conflict_free=False,
                provenance=RuleProvenance("test", ConfidenceLevel.INFERRED, "bad"),
            )
            with pytest.raises(SignalConflictError):
                verify_controller_conflict_free(bad_plan, model)


class TestSignalMeshesCantileverAndPlacement:
    def test_t1_t1l_p1_dae_generation_and_colmesh_cap(self, tmp_path: Path) -> None:
        specs = emit_signal_assets(tmp_path, "test_level")
        signals_dir = tmp_path / "art" / "shapes" / "signals"
        mat_path = signals_dir / "main.materials.json"
        assert mat_path.exists()
        mats = json.loads(mat_path.read_text(encoding="utf-8"))
        assert "rusng_signal_lenses" in mats
        lens_stage = mats["rusng_signal_lenses"]["Stages"][0]
        assert lens_stage["instanceDiffuse"] is True
        assert lens_stage["instanceEmissive"] is True
        assert lens_stage["emissive"] is True
        assert lens_stage["emissiveIntensityNits"] == 5000
        assert "colorPaletteMap" in lens_stage
        assert "baseColorMap" in lens_stage
        assert mats["rusng_signal_lenses"]["alphaRef"] == 0
        assert "instanceEmissive" not in mats["rusng_signal_housing"]["Stages"][0]
        assert (signals_dir / "rusng_signal_lenses_b.color.png").is_file()
        assert (signals_dir / "rusng_signal_lenses_p.color.png").is_file()

        # Check T.1 post, T.1.l cantilever, T.1.p, P.1 post
        for key in (("T.1", "post"), ("T.1.l", "cantilever"), ("T.1.p", "post"), ("P.1", "post")):
            spec = specs[key]
            assert 1 <= spec.colmesh_tris <= MAX_COLMESH_TRIS
            assert spec.colmesh_tris == 12
            dae_path = tmp_path / spec.rel_shape_path.lstrip("/")
            assert dae_path.exists()
            root = ET.fromstring(dae_path.read_bytes())
            node_ids = {el.attrib.get("id") for el in root.iter() if el.tag.endswith("node")}
            assert "Colmesh-1" in node_ids
            assert "nulldetail6" in node_ids
            assert f"{spec.asset_key}_a12" in node_ids

        # T.1.l must have white contrast backboard & left_green channel
        t1l_mesh = build_signal_mesh("T.1.l", "cantilever")
        assert t1l_mesh.has_backboard is True
        assert "left_green" in t1l_mesh.channels
        assert t1l_mesh.cantilever_reach_m > 0.0
        assert t1l_mesh.lens_diameter_m == pytest.approx(0.30)

        # P.1 must have ped_red / ped_green channels
        p1_mesh = build_signal_mesh("P.1", "post")
        assert p1_mesh.channels == ("ped_red", "ped_green")
        assert p1_mesh.colmesh_tris <= 24

        # T.1.lp must have both left_green and right_green channels + backboard
        t1lp_mesh = build_signal_mesh("T.1.lp", "cantilever")
        assert t1lp_mesh.has_backboard is True
        assert "left_green" in t1lp_mesh.channels
        assert "right_green" in t1lp_mesh.channels
        assert t1lp_mesh.colmesh_tris <= MAX_COLMESH_TRIS

    def test_oneway_merge_island_and_blocked_pole_skip(self, projection, tmp_path: Path) -> None:
        # Two 1-lane oneway ramps merging into one 2-lane road at node 700,
        # plus a signalized node 800 completely enclosed by a building polygon.
        ways = [
            ([(-60.0, 12.0), (0.0, 0.0)], {"highway": "primary", "lanes": "1", "oneway": "yes"}, 701, [None, 700]),
            ([(-60.0, -12.0), (0.0, 0.0)], {"highway": "primary", "lanes": "1", "oneway": "yes"}, 702, [None, 700]),
            ([(0.0, 0.0), (60.0, 0.0)], {"highway": "primary", "lanes": "2", "oneway": "yes"}, 703, [700, None]),
            ([(200.0, -40.0), (200.0, 0.0)], {"highway": "residential", "lanes": "1", "oneway": "yes"}, 801, [None, 800]),
            ([(200.0, 0.0), (200.0, 40.0)], {"highway": "residential", "lanes": "1", "oneway": "yes"}, 802, [800, None]),
            ([(160.0, 0.0), (240.0, 0.0)], {"highway": "residential", "lanes": "2"}, 803, [None, None]),
        ]
        tagged_nodes = [(800, (200.0, 0.0), {"highway": "traffic_signals"})]
        osm = _build_osm(projection, ways=ways, tagged_nodes=tagged_nodes)

        class _BoxBuilding:
            osm_id = 999
            ring = ((180.0, -25.0), (220.0, -25.0), (220.0, 25.0), (180.0, 25.0))

        network = build_road_network_ir(osm, projection, RoadSettings(), buildings=[_BoxBuilding()])
        models = build_intersection_models(network)
        m_merge = next(m for m in models if m.node_id == 700)
        assert m_merge.kind == JunctionKind.ONEWAY_SPLIT_MERGE.value
        assert any(isl.gost_code == "1.16.3" for isl in m_merge.islands)

        report = place_traffic_signals(network, models, level_dir=tmp_path, level_id="ivanovo_test")
        assert len(report.skipped_reasons) >= 1
        assert all(s.junction_id != "junc_800" for s in report.placed_signals)

    def test_cantilever_vs_post_selection(self) -> None:
        assert select_mount_style(lanes_in=1, width_m=4.0) == "post"
        assert select_mount_style(lanes_in=1, width_m=6.5) == "post"
        assert select_mount_style(lanes_in=2, width_m=6.5) == "cantilever"
        assert select_mount_style(lanes_in=1, width_m=7.0) == "cantilever"

    def test_spatial_reservation_clearance_and_exports(self, projection, tmp_path: Path) -> None:
        # Narrow 1-lane street crossing a wide 2-lane-in arterial
        ways = [
            (
                [(-80.0, 0.0), (-15.0, 0.0), (0.0, 0.0)],
                {"highway": "primary", "lanes:forward": "2", "lanes:backward": "1", "turn:lanes:forward": "left|through"},
                10,
                [None, 102, 100],
            ),
            ([(0.0, 0.0), (80.0, 0.0)], {"highway": "primary", "lanes": "2"}, 11, [100, None]),
            ([(0.0, -70.0), (0.0, 0.0)], {"highway": "residential", "lanes": "1", "oneway": "yes", "width": "4.0"}, 12, [None, 100]),
        ]
        tagged_nodes = [
            (100, (0.0, 0.0), {"highway": "traffic_signals"}),
            (102, (-15.0, 0.0), {"highway": "crossing", "crossing": "traffic_signals"}),
        ]
        osm = _build_osm(projection, ways=ways, tagged_nodes=tagged_nodes)

        # Pre-populate a building near one corner to verify SpatialReservationIndex avoids it
        class _DummyBuilding:
            osm_id = 888
            ring = ((4.0, -4.0), (14.0, -4.0), (14.0, -14.0), (4.0, -14.0))

        network = build_road_network_ir(osm, projection, RoadSettings(), buildings=[_DummyBuilding()])
        # Add an existing sign near the arterial approach to verify sign-clearance
        network.urban.reservation_index.reserve_circle("existing_sign_1", ReservationKind.SIGN.value, -9.0, -6.0, 0.6)

        models = build_intersection_models(network)
        report = place_traffic_signals(network, models, level_dir=tmp_path, level_id="ivanovo_test")

        ctrl_ids = {c.controller_id for c in report.controllers}
        assert "ctrl_100" in ctrl_ids
        assert len(report.placed_signals) >= 2
        assert len(report.tsstatic_objects) == len(report.placed_signals)

        # Verify cantilever on 2-lane primary (T.1.l) and post on 1-lane narrow residential (T.1)
        seg10_id = next(s.segment_id for s in network.segments if s.osm_way_id == 10 and s.end_node_id == 100)
        seg12_id = next(s.segment_id for s in network.segments if s.osm_way_id == 12 and s.end_node_id == 100)
        veh_sigs = {
            s.segment_id: s
            for s in report.placed_signals
            if s.signal_type != "P.1" and s.junction_id == "junc_100"
        }
        assert veh_sigs[seg10_id].mount_style == "cantilever"
        assert veh_sigs[seg10_id].signal_type == "T.1.l"
        assert veh_sigs[seg12_id].mount_style == "post"
        assert veh_sigs[seg12_id].signal_type == "T.1"

        # Verify P.1 pedestrian heads were placed at the signalized crosswalk
        ped_sigs = [s for s in report.placed_signals if s.signal_type == "P.1"]
        assert len(ped_sigs) >= 1

        # Verify zero placed signals overlap carriageways, crosswalks, buildings, or existing signs
        res_idx = network.urban.reservation_index
        for sig in report.placed_signals:
            conflicts = res_idx.query_conflicts(
                sig.x,
                sig.y,
                0.15,
                kinds=(
                    ReservationKind.CARRIAGEWAY.value,
                    ReservationKind.CROSSWALK.value,
                    ReservationKind.BUILDING.value,
                    ReservationKind.BRIDGE.value,
                    ReservationKind.GUARDRAIL.value,
                    ReservationKind.SIGN.value,
                ),
            )
            assert conflicts == [], f"Signal {sig.signal_id} overlaps {conflicts}"

        # Verify BeamNG trafficSignals.json & traffic_interface.json export
        ts_path, iface_path = export_beamng_traffic_signals(
            report.controllers,
            report.placed_signals,
            models,
            tmp_path,
            level_id="ivanovo_test",
        )
        assert ts_path.exists()
        assert iface_path.exists()
        ts_doc = json.loads(ts_path.read_text(encoding="utf-8"))
        assert ts_doc["engineNotes"]["useCurrentLaneSupported"] is False
        assert "ctrl_100" in ts_doc["controllers"]
        assert len(ts_doc["instances"]) == len(report.placed_signals)
        assert ts_doc["instances"][0]["aiStopClearanceM"] == DEFAULT_PLANNER_STOP_CLEARANCE_M

        iface_doc = json.loads(iface_path.read_text(encoding="utf-8"))
        assert iface_doc["schema"] == "rusng.traffic_interface.v1"
        assert iface_doc["controllers"][0]["verifiedConflictFree"] is True

        # Verify native BeamNG 0.40 signals.json at level_dir / "signals.json"
        native_path = tmp_path / "signals.json"
        assert native_path.is_file()
        native_doc = json.loads(native_path.read_text(encoding="utf-8"))
        assert len(native_doc["controllers"]) >= 1
        assert len(native_doc["sequences"]) == 1
        assert len(native_doc["sequences"][0]["phases"]) >= 2
        assert all(p["totalDuration"] <= 20.0 for p in native_doc["sequences"][0]["phases"])
        assert len(native_doc["instances"]) == len(report.placed_signals)

        # Globally unique IDs across controllers + sequences + instances (elementsById)
        all_ids = (
            [c["id"] for c in native_doc["controllers"]]
            + [s["id"] for s in native_doc["sequences"]]
            + [i["id"] for i in native_doc["instances"]]
        )
        assert len(all_ids) == len(set(all_ids))
        for ctrl in native_doc["controllers"]:
            assert ctrl["isSimple"] is False
            assert ctrl["states"][ctrl["defaultIndex"] - 1]["state"] == "redTrafficLight"
        ts_by_name = {o["name"]: o for o in report.tsstatic_objects}
        for inst in native_doc["instances"]:
            ts_obj = ts_by_name[inst["name"]]
            assert ts_obj["signalInstance"] == inst["name"]
            assert ts_obj["instanceColor"] == "1 1 1 1"
            assert ts_obj["instanceColor1"] == "0 0 0 1"
            assert ts_obj["instanceColor2"] == "0 0 0 1"
        # Vehicle instances come before P.1 instances so AI road lookup selects vehicle signal
        seen_ped = False
        ped_names = {s.signal_id for s in ped_sigs}
        for inst in native_doc["instances"]:
            if inst["name"] in ped_names:
                seen_ped = True
            else:
                assert not seen_ped
                assert inst["dir"][0] != 0.0 or inst["dir"][1] != 0.0

        # Verify P7 UrbanExportIR serialization includes updated signal reservations
        urban_path = export_urban_interface(
            network,
            tmp_path,
            intersection_models=models,
            signal_report=report,
        )
        assert urban_path.exists()
        assert urban_path.name == "urban_interface.json"
        urban_doc = json.loads(urban_path.read_text(encoding="utf-8"))
        assert urban_doc["schema"] == "rusng.urban_interface.v1"
        assert len(urban_doc["carriagewayEdges"]) > 0
        assert len(urban_doc["crosswalkPolys"]) == len(network.crosswalks)
        assert len(urban_doc["junctionPolys"]) > 0
        assert urban_doc["reservationSummary"][ReservationKind.SIGNAL.value] == len(report.placed_signals)
        assert len(urban_doc["placedSignalIds"]) == len(report.placed_signals)

    def test_signal_controller_deduplication_by_spacing(self, projection, tmp_path: Path) -> None:
        # 4-arm junction at node 900 (0, 0), 3-arm junction at node 901 (12, 0) (12 m apart),
        # and 3-arm junction at node 902 (50, 0) (50 m from 900, 38 m from 901).
        ways = [
            ([(-60.0, 0.0), (0.0, 0.0)], {"highway": "primary", "lanes": "2"}, 911, [None, 900]),
            ([(0.0, 0.0), (12.0, 0.0)], {"highway": "primary", "lanes": "2"}, 912, [900, 901]),
            ([(0.0, -60.0), (0.0, 0.0)], {"highway": "secondary", "lanes": "2"}, 913, [None, 900]),
            ([(0.0, 0.0), (0.0, 60.0)], {"highway": "secondary", "lanes": "2"}, 914, [900, None]),
            ([(12.0, 0.0), (50.0, 0.0)], {"highway": "primary", "lanes": "2"}, 915, [901, 902]),
            ([(12.0, 0.0), (12.0, 60.0)], {"highway": "residential", "lanes": "2"}, 916, [901, None]),
            ([(50.0, 0.0), (110.0, 0.0)], {"highway": "primary", "lanes": "2"}, 917, [902, None]),
            ([(50.0, -60.0), (50.0, 0.0)], {"highway": "secondary", "lanes": "2"}, 918, [None, 902]),
        ]
        tagged_nodes = [
            (900, (0.0, 0.0), {"highway": "traffic_signals"}),
            (901, (12.0, 0.0), {"highway": "traffic_signals"}),
            (902, (50.0, 0.0), {"highway": "traffic_signals"}),
        ]
        osm = _build_osm(projection, ways=ways, tagged_nodes=tagged_nodes)
        network = build_road_network_ir(osm, projection, RoadSettings())
        models = build_intersection_models(network)

        report = place_traffic_signals(network, models, level_dir=tmp_path, level_id="ivanovo_test")
        ctrl_ids = {c.controller_id for c in report.controllers}
        assert ctrl_ids == {"ctrl_900", "ctrl_902"}
        assert all(s.junction_id != "junc_901" for s in report.placed_signals)
        assert any(s.junction_id == "junc_900" for s in report.placed_signals)
        assert any(s.junction_id == "junc_902" for s in report.placed_signals)
        assert any("ctrl_901" in reason for reason in report.skipped_reasons)

    def test_p1_deduplication_within_10m_and_rotated_minus_y_facing(self, projection, tmp_path: Path) -> None:
        # Four-way signalized junction with narrow 6m arms + crosswalks on all 4 arms
        # so adjacent corner P.1 poles would land < 10m apart without deduplication.
        ways = [
            ([(-60.0, 0.0), (-6.0, 0.0), (0.0, 0.0)], {"highway": "secondary", "lanes": "2", "width": "6.0"}, 1001, [None, 1011, 1000]),
            ([(0.0, 0.0), (6.0, 0.0), (60.0, 0.0)], {"highway": "secondary", "lanes": "2", "width": "6.0"}, 1002, [1000, 1012, None]),
            ([(0.0, -60.0), (0.0, -6.0), (0.0, 0.0)], {"highway": "secondary", "lanes": "2", "width": "6.0"}, 1003, [None, 1013, 1000]),
            ([(0.0, 0.0), (0.0, 6.0), (0.0, 60.0)], {"highway": "secondary", "lanes": "2", "width": "6.0"}, 1004, [1000, 1014, None]),
        ]
        tagged_nodes = [
            (1000, (0.0, 0.0), {"highway": "traffic_signals"}),
            (1011, (-6.0, 0.0), {"highway": "crossing", "crossing": "traffic_signals"}),
            (1012, (6.0, 0.0), {"highway": "crossing", "crossing": "traffic_signals"}),
            (1013, (0.0, -6.0), {"highway": "crossing", "crossing": "traffic_signals"}),
            (1014, (0.0, 6.0), {"highway": "crossing", "crossing": "traffic_signals"}),
        ]
        osm = _build_osm(projection, ways=ways, tagged_nodes=tagged_nodes)
        network = build_road_network_ir(osm, projection, RoadSettings())
        models = build_intersection_models(network)
        report = place_traffic_signals(network, models, level_dir=tmp_path, level_id="ped_test")

        ped_sigs = [s for s in report.placed_signals if s.signal_type == "P.1"]
        veh_sigs = [s for s in report.placed_signals if s.signal_type != "P.1"]
        assert len(ped_sigs) >= 2
        assert len(ped_sigs) <= 4
        # Verify zero P.1 pairs are stacked closer than MIN_PEDESTRIAN_POLE_SPACING_M (10.0 m)
        for i in range(len(ped_sigs)):
            for j in range(i + 1, len(ped_sigs)):
                d = math.hypot(ped_sigs[i].x - ped_sigs[j].x, ped_sigs[i].y - ped_sigs[j].y)
                assert d >= MIN_PEDESTRIAN_POLE_SPACING_M - 1e-6, (
                    f"Stacked P.1 poles {ped_sigs[i].signal_id} & {ped_sigs[j].signal_id} at d={d:.2f}m"
                )
        # Verify every P.1 pole stays >= 2.5 m from every T.1 vehicle pole
        for ps in ped_sigs:
            for vs in veh_sigs:
                d_pv = math.hypot(ps.x - vs.x, ps.y - vs.y)
                assert d_pv >= MIN_PED_TO_VEHICLE_POLE_SPACING_M - 1e-6, (
                    f"P.1 {ps.signal_id} too close to T.1 {vs.signal_id}: d={d_pv:.2f}m"
                )

        # Verify rotated local -Y front and -X cantilever arm under BeamNG row-vector v_local * M:
        # local -Y = (0, -1, 0) * M = (-rm[3], -rm[4])
        # local -X = (-1, 0, 0) * M = (-rm[0], -rm[1])
        for sig in report.placed_signals:
            rm = sig.tsstatic["rotationMatrix"]
            front_xy = (-rm[3], -rm[4])
            arm_xy = (-rm[0], -rm[1])
            assert math.hypot(front_xy[0], front_xy[1]) == pytest.approx(1.0, abs=1e-4)
            if sig.signal_type == "P.1":
                # Front must match P.1 crosswalk-facing dir_xy and point across road toward cw center
                assert front_xy[0] * sig.dir_xy[0] + front_xy[1] * sig.dir_xy[1] > 0.99
                cw = next(c for c in network.crosswalks if c.crossing_id == sig.crossing_id)
                to_cw = (cw.xy[0] - sig.x, cw.xy[1] - sig.y)
                assert front_xy[0] * to_cw[0] + front_xy[1] * to_cw[1] > 0.0
            else:
                # Vehicle signal faces oncoming traffic (away from junction center)
                assert front_xy[0] * sig.dir_xy[0] + front_xy[1] * sig.dir_xy[1] > 0.99
                to_junc = (-sig.x, -sig.y)
                assert front_xy[0] * to_junc[0] + front_xy[1] * to_junc[1] < 0.0
                # Local -X cantilever arm must point LEFT of travel (inward over roadway)
                tx, ty = -sig.dir_xy[0], -sig.dir_xy[1]
                assert arm_xy[0] * (-ty) + arm_xy[1] * tx > 0.99

    def test_signal_rotation_matrix_row_vector_cardinals_and_diagonals(self) -> None:
        from ivanovo2beam.roads.props import yaw_to_rot_matrix

        s2 = math.sqrt(0.5)
        cases = [
            ("N", (0.0, 1.0)),
            ("S", (0.0, -1.0)),
            ("E", (1.0, 0.0)),
            ("W", (-1.0, 0.0)),
            ("NE", (s2, s2)),
            ("NW", (-s2, s2)),
        ]
        for label, (tx, ty) in cases:
            yaw = math.atan2(-tx, ty)
            rm = yaw_to_rot_matrix(yaw)
            # Row-vector v_world = v_local * M
            front_xy = (-rm[3], -rm[4])  # (0, -1, 0) * M
            arm_xy = (-rm[0], -rm[1])    # (-1, 0, 0) * M
            assert front_xy == pytest.approx((-tx, -ty), abs=1e-5), f"{label} front wrong: {front_xy}"
            assert arm_xy == pytest.approx((-ty, tx), abs=1e-5), f"{label} arm wrong: {arm_xy}"

        # Explicit Ivanovo eastbound regression (sig_506236214): tx=+1, ty=0 -> front West (-1,0), arm North (0,+1)
        rm_e = yaw_to_rot_matrix(math.atan2(-1.0, 0.0))
        assert rm_e == pytest.approx([0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], abs=1e-6)

    def test_backboard_front_only_white_and_rear_galvanized(self, tmp_path: Path) -> None:
        emit_signal_assets(tmp_path, "bb_test")
        mat_doc = json.loads((tmp_path / "art" / "shapes" / "signals" / "main.materials.json").read_text(encoding="utf-8"))
        pole_s0 = mat_doc[MAT_SIGNAL_POLE]["Stages"][0]
        # Matte galvanized metal ~#7a7e82
        assert 0.42 <= pole_s0["baseColorFactor"][0] <= 0.55
        assert pole_s0["roughnessFactor"] >= 0.55
        # Toned-down muted light-grey front backboard (never glaring white)
        bb_s0 = mat_doc[MAT_SIGNAL_BACKBOARD]["Stages"][0]
        assert bb_s0["baseColorFactor"] == pytest.approx([0.62, 0.62, 0.62, 1.0])
        assert bb_s0["roughnessFactor"] >= 0.85

        for sig_type in ("T.1.l", "T.1.p", "T.1.lp"):
            mesh = build_signal_mesh(sig_type, "cantilever")
            bb_sm = next(sm for sm in mesh.lod0_submeshes if sm.material_name == MAT_SIGNAL_BACKBOARD)
            # Only the front -Y border face (2 tris) uses MAT_SIGNAL_BACKBOARD
            assert len(bb_sm.triangles) == 2
            bb_zs = []
            for tri in bb_sm.triangles:
                for vi, ni, _ in tri:
                    assert mesh.normals[ni] == (0.0, -1.0, 0.0)
                    bb_zs.append(mesh.positions[vi][2])
            # Narrower 0.06 m margin around housing (half-height = head_hz + 0.06 <= 0.68 m)
            assert (max(bb_zs) - min(bb_zs)) * 0.5 <= 0.68
            # Rear +Y face of the backboard is on pole_sm (MAT_SIGNAL_POLE)
            pole_sm = next(sm for sm in mesh.lod0_submeshes if sm.material_name == MAT_SIGNAL_POLE)
            assert any(
                mesh.normals[ni] == (0.0, 1.0, 0.0)
                for tri in pole_sm.triangles
                for _, ni, _ in tri
            )

    def test_place_traffic_signals_clips_out_of_bounds_junctions(self, projection, tmp_path: Path) -> None:
        from types import SimpleNamespace
        import numpy as np

        # Two 4-way signalized junctions: node 3000 inside slice at (0, 0),
        # node 3010 outside slice at (-1599, 0) (reproducing out-of-bounds BeamNG signal log error).
        ways = [
            ([(-60.0, 0.0), (0.0, 0.0)], {"highway": "secondary", "lanes": "2"}, 3001, [None, 3000]),
            ([(0.0, 0.0), (60.0, 0.0)], {"highway": "secondary", "lanes": "2"}, 3002, [3000, None]),
            ([(0.0, -60.0), (0.0, 0.0)], {"highway": "secondary", "lanes": "2"}, 3003, [None, 3000]),
            ([(0.0, 0.0), (0.0, 60.0)], {"highway": "secondary", "lanes": "2"}, 3004, [3000, None]),
            ([(-1660.0, 0.0), (-1599.0, 0.0)], {"highway": "secondary", "lanes": "2"}, 3011, [None, 3010]),
            ([(-1599.0, 0.0), (-1540.0, 0.0)], {"highway": "secondary", "lanes": "2"}, 3012, [3010, None]),
            ([(-1599.0, -60.0), (-1599.0, 0.0)], {"highway": "secondary", "lanes": "2"}, 3013, [None, 3010]),
            ([(-1599.0, 0.0), (-1599.0, 60.0)], {"highway": "secondary", "lanes": "2"}, 3014, [3010, None]),
        ]
        tagged_nodes = [
            (3000, (0.0, 0.0), {"highway": "traffic_signals"}),
            (3010, (-1599.0, 0.0), {"highway": "traffic_signals"}),
        ]
        osm = _build_osm(projection, ways=ways, tagged_nodes=tagged_nodes)

        # (a) Bounds inferred automatically from build.py-style elevation_sampler closure
        mock_build = SimpleNamespace(
            elevations=np.full((4096, 4096), 120.0, dtype=np.float32),
            origin_x=-1397.5,
            origin_y=-1547.5,
            cell_size_m=1.0,
        )
        net_a = build_road_network_ir(osm, projection, RoadSettings())
        models_a = build_intersection_models(net_a)
        rep_a = place_traffic_signals(
            net_a,
            models_a,
            level_dir=tmp_path / "closure_bounds",
            level_id="slice_clip",
            elevation_sampler=lambda x, y: float(mock_build.elevations[0, 0]),
        )
        assert {c.controller_id for c in rep_a.controllers} == {"ctrl_3000"}
        assert all(s.junction_id == "junc_3000" for s in rep_a.placed_signals)
        assert any("ctrl_3010" in r and "outside terrain bounds" in r for r in rep_a.skipped_reasons)

        export_beamng_traffic_signals(
            rep_a.controllers, rep_a.placed_signals, models_a, tmp_path / "closure_bounds", level_id="slice_clip"
        )
        native_doc = json.loads((tmp_path / "closure_bounds" / "signals.json").read_text(encoding="utf-8"))
        assert len(native_doc["instances"]) == len(rep_a.placed_signals)
        assert all(inst["group"] == "junc_3000" for inst in native_doc["instances"])

        # (b) Explicit terrain_bounds parameter
        net_b = build_road_network_ir(osm, projection, RoadSettings())
        models_b = build_intersection_models(net_b)
        rep_b = place_traffic_signals(
            net_b,
            models_b,
            level_dir=tmp_path / "explicit_bounds",
            level_id="slice_clip2",
            terrain_bounds=(-500.0, -500.0, 500.0, 500.0),
        )
        assert {c.controller_id for c in rep_b.controllers} == {"ctrl_3000"}
        assert all(-500.0 <= s.x <= 500.0 and -500.0 <= s.y <= 500.0 for s in rep_b.placed_signals)

    def test_global_p1_dedup_across_dual_carriageway_and_zero_unsupported_schemes(
        self, projection, tmp_path: Path
    ) -> None:
        from ivanovo2beam.roads.junctions import verify_native_signals_export

        # Two signalized 4-way intersections 20 m apart (dual carriageway) with crosswalks on all arms,
        # plus opposing T.1.l / T.1.lp approaches to verify global P.1 dedup & 0 unsupportedSchemes.
        ways = [
            # Westbound carriageway y = +10
            ([(-80.0, 10.0), (-8.0, 10.0), (0.0, 10.0)], {"highway": "primary", "lanes:forward": "2", "lanes:backward": "1", "turn:lanes:forward": "left|through;right"}, 2001, [None, 2101, 2000]),
            ([(0.0, 10.0), (8.0, 10.0), (80.0, 10.0)], {"highway": "primary", "lanes:forward": "2", "lanes:backward": "1", "turn:lanes:forward": "left|through;right"}, 2002, [2000, 2102, None]),
            # Eastbound carriageway y = -10 (20 m south)
            ([(-80.0, -10.0), (-8.0, -10.0), (0.0, -10.0)], {"highway": "primary", "lanes:forward": "3", "lanes:backward": "1", "turn:lanes:forward": "left|through|right"}, 2003, [None, 2103, 2010]),
            ([(0.0, -10.0), (8.0, -10.0), (80.0, -10.0)], {"highway": "primary", "lanes": "2"}, 2004, [2010, 2104, None]),
            # Cross street x = 0 connecting both nodes
            ([(0.0, -80.0), (0.0, -16.0), (0.0, -10.0)], {"highway": "secondary", "lanes": "2"}, 2005, [None, 2105, 2010]),
            ([(0.0, -10.0), (0.0, 0.0), (0.0, 10.0)], {"highway": "secondary", "lanes": "2"}, 2006, [2010, 2106, 2000]),
            ([(0.0, 10.0), (0.0, 16.0), (0.0, 80.0)], {"highway": "secondary", "lanes": "2"}, 2007, [2000, 2107, None]),
        ]
        tagged_nodes = [
            (2000, (0.0, 10.0), {"highway": "traffic_signals"}),
            (2010, (0.0, -10.0), {"highway": "traffic_signals"}),
            (2101, (-8.0, 10.0), {"highway": "crossing", "crossing": "traffic_signals"}),
            (2102, (8.0, 10.0), {"highway": "crossing", "crossing": "traffic_signals"}),
            (2103, (-8.0, -10.0), {"highway": "crossing", "crossing": "traffic_signals"}),
            (2104, (8.0, -10.0), {"highway": "crossing", "crossing": "traffic_signals"}),
            (2105, (0.0, -16.0), {"highway": "crossing", "crossing": "traffic_signals"}),
            (2106, (0.0, 0.0), {"highway": "crossing", "crossing": "traffic_signals"}),
            (2107, (0.0, 16.0), {"highway": "crossing", "crossing": "traffic_signals"}),
        ]
        osm = _build_osm(projection, ways=ways, tagged_nodes=tagged_nodes)
        network = build_road_network_ir(osm, projection, RoadSettings())
        models = build_intersection_models(network)
        report = place_traffic_signals(network, models, level_dir=tmp_path, level_id="dual_cw")

        ped_sigs = [s for s in report.placed_signals if s.signal_type == "P.1"]
        veh_sigs = [s for s in report.placed_signals if s.signal_type != "P.1"]
        assert len(report.controllers) == 2
        assert len(ped_sigs) >= 2
        # Globally across BOTH intersections: zero P.1 pairs < 10.0 m, zero clusters >= 3 within 10 m
        for i in range(len(ped_sigs)):
            neighbors_10m = [
                j
                for j in range(len(ped_sigs))
                if math.hypot(ped_sigs[i].x - ped_sigs[j].x, ped_sigs[i].y - ped_sigs[j].y) < 10.0 - 1e-6
            ]
            assert len(neighbors_10m) == 1
        # Globally across BOTH intersections: every P.1 >= 2.5 m from every T.1 vehicle pole
        for ps in ped_sigs:
            for vs in veh_sigs:
                assert math.hypot(ps.x - vs.x, ps.y - vs.y) >= MIN_PED_TO_VEHICLE_POLE_SPACING_M - 1e-6

        _, iface_path = export_beamng_traffic_signals(
            report.controllers, report.placed_signals, models, tmp_path, level_id="dual_cw"
        )
        iface_doc = json.loads(iface_path.read_text(encoding="utf-8"))
        assert iface_doc["unsupportedSchemes"] == []
        native_doc = json.loads((tmp_path / "signals.json").read_text(encoding="utf-8"))
        assert len(native_doc["sequences"]) <= 12
        summary = verify_native_signals_export(native_doc, report.placed_signals, models)
        assert summary["vehicle_conflicts"] == 0
        assert summary["pedestrian_conflicts"] == 0
