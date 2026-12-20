"""Tests for Wave 2: Traffic, Signals, Navgraph & Unified WorldFeatureIR."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ivanovo2beam.beamng.level import SceneTree
from ivanovo2beam.config import RoadSettings
from ivanovo2beam.roads.build import (
    MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M,
    _enforce_marking_slice_limits,
    add_network_to_scene,
    road_to_decal_object,
    roads_to_corridors,
)
from ivanovo2beam.roads.junctions import (
    IntersectionModelIR,
    ManeuverIR,
    _refine_stop_line_for_approach,
    build_intersection_models,
    export_beamng_traffic_signals,
    place_traffic_signals,
)
from ivanovo2beam.roads.navgraph import write_navigation_artifacts
from ivanovo2beam.roads.network import Road
from ivanovo2beam.roads.semantics import (
    ConfidenceLevel,
    ControlType,
    JunctionApproachIR,
    JunctionIR,
    JunctionKind,
    LaneDirection,
    LaneSpec,
    RoadNetworkIR,
    RoadSegmentIR,
    RuleProvenance,
    SpatialReservationIndex,
)
from ivanovo2beam.world_ir import WorldFeatureIR, WorldFeatureRegistry


def _make_road(
    osm_id: int,
    pts: list[tuple[float, float]],
    *,
    highway: str = "residential",
    name: str = "Ленина",
    lanes: int = 2,
    width_m: float = 7.0,
    oneway: bool = False,
    bridge: bool = False,
    maxspeed_kph: float = 60.0,
    access: str = "",
    service: str = "",
) -> Road:
    return Road(
        osm_id=osm_id,
        highway=highway,
        points=np.asarray(pts, dtype=np.float64),
        width_m=width_m,
        lanes=lanes,
        surface="asphalt",
        oneway=oneway,
        bridge=bridge,
        tunnel=False,
        layer=1 if bridge else 0,
        name=name,
        maxspeed_kph=maxspeed_kph,
        priority=3,
        drivable=True,
        material_key="Asphalt",
        decal_material="m_asphalt_road",
        access=access,
        service=service,
    )


def _make_seg_ir(
    segment_id: str,
    osm_way_id: int,
    start_node_id: int,
    end_node_id: int,
    pts: list[tuple[float, float]],
    *,
    highway: str = "primary",
    lanes_forward: int = 1,
    lanes_backward: int = 1,
    oneway: bool = False,
    oneway_reversed: bool = False,
    speed_limit_kph: float = 60.0,
    width_m: float = 7.0,
    bridge: bool = False,
    access: str = "",
    service: str = "",
    street_name: str = "проспект Ленина",
    settlement_name: str = "Иваново",
) -> RoadSegmentIR:
    pts_arr = np.asarray(pts, dtype=np.float64)
    length_m = float(np.hypot(np.diff(pts_arr[:, 0]), np.diff(pts_arr[:, 1])).sum())
    lanes: list[LaneSpec] = []
    total = max(1, lanes_forward + lanes_backward)
    lane_w = width_m / float(total)
    idx = 0
    prov = RuleProvenance("test", ConfidenceLevel.INFERRED, "test")
    for b_i in range(lanes_backward):
        lanes.append(
            LaneSpec(
                index=idx,
                direction_index=b_i,
                direction=LaneDirection.BACKWARD.value,
                turn_allowances=("through",),
                speed_limit_kph=speed_limit_kph,
                width_m=lane_w,
                can_change_left=True,
                can_change_right=True,
                provenance=prov,
            )
        )
        idx += 1
    for f_i in range(lanes_forward):
        lanes.append(
            LaneSpec(
                index=idx,
                direction_index=f_i,
                direction=LaneDirection.FORWARD.value,
                turn_allowances=("through",),
                speed_limit_kph=speed_limit_kph,
                width_m=lane_w,
                can_change_left=True,
                can_change_right=True,
                provenance=prov,
            )
        )
        idx += 1

    return RoadSegmentIR(
        segment_id=segment_id,
        osm_way_id=osm_way_id,
        start_node_id=start_node_id,
        end_node_id=end_node_id,
        node_ids=(start_node_id, end_node_id),
        points_xy=pts_arr,
        points_z=None,
        length_m=length_m,
        highway=highway,
        role="arterial",
        surface="asphalt",
        paved=True,
        drivable=True,
        bridge=bridge,
        tunnel=False,
        layer=1 if bridge else 0,
        oneway=oneway,
        roundabout=False,
        divided=False,
        width_m=width_m,
        lanes_forward=lanes_forward,
        lanes_backward=lanes_backward,
        lanes=tuple(lanes),
        speed_limit_kph=speed_limit_kph,
        overtaking_zones=(),
        marking_zones=(),
        in_settlement=bool(settlement_name),
        settlement_name=settlement_name,
        settlement_kind="city" if settlement_name else "",
        road_ref="Р-132",
        street_name=street_name,
        priority_rank=2,
        access=access,
        service=service,
        oneway_reversed=oneway_reversed,
    )


class TestCorridorsAndDecalRoadSync:
    def test_roads_to_corridors_carries_highway_and_name(self) -> None:
        roads = [
            _make_road(101, [(0.0, 0.0), (50.0, 0.0)], highway="primary", name="Шереметевский проспект"),
            _make_road(102, [(0.0, 20.0), (50.0, 20.0)], highway="service", name=""),
        ]
        corridors = roads_to_corridors(roads, RoadSettings())
        assert len(corridors) == 2
        assert corridors[0].highway == "primary"
        assert corridors[0].name == "Шереметевский проспект"
        assert corridors[1].highway == "service"
        assert corridors[1].name == ""

    def test_decal_road_sync_from_segment_ir(self) -> None:
        road = _make_road(201, [(0.0, 0.0), (40.0, 0.0)], lanes=3, width_m=10.5, oneway=False)

        # Asymmetric 2+1
        seg_asym = _make_seg_ir("seg_201", 201, 1, 2, [(0.0, 0.0), (40.0, 0.0)], lanes_forward=2, lanes_backward=1, speed_limit_kph=40.0)
        obj_asym = road_to_decal_object(road, "ivanovo", segment_ir=seg_asym)
        assert obj_asym is not None
        assert obj_asym["oneWay"] is False
        assert obj_asym["lanesRight"] == 2
        assert obj_asym["lanesLeft"] == 1
        assert obj_asym["speedLimit"] == pytest.approx(round(40.0 / 3.6, 2))
        assert obj_asym["drivability"] == 1.0

        # oneway=-1 (reversed)
        seg_rev = _make_seg_ir("seg_202", 202, 1, 2, [(0.0, 0.0), (40.0, 0.0)], lanes_forward=0, lanes_backward=2, oneway=True, oneway_reversed=True)
        obj_rev = road_to_decal_object(road, "ivanovo", segment_ir=seg_rev)
        assert obj_rev is not None
        assert obj_rev["oneWay"] is True
        assert obj_rev["lanesLeft"] == 2
        assert obj_rev["lanesRight"] == 0

        # Restricted courtyard drive
        seg_priv = _make_seg_ir("seg_203", 203, 1, 2, [(0.0, 0.0), (40.0, 0.0)], access="private", service="driveway", speed_limit_kph=20.0)
        obj_priv = road_to_decal_object(road, "ivanovo", segment_ir=seg_priv)
        assert obj_priv is not None
        assert obj_priv["gatedRoad"] is True
        assert obj_priv["drivability"] == pytest.approx(0.25)

    def test_bridge_portal_snap_and_marking_slice_limit(self) -> None:
        # Bridge from x=50 to x=150, approach from x=0 to x=50.3 (within 2m portal snap)
        approach = _make_road(301, [(0.0, 0.0), (25.0, 0.0), (50.3, 0.0)], highway="primary", bridge=False)
        bridge = _make_road(302, [(50.0, 0.0), (100.0, 0.0), (150.0, 0.0)], highway="primary", bridge=True)
        tree = SceneTree(level_id="ivanovo")
        add_network_to_scene(tree, [approach, bridge], build=None, include_props=False)

        decal_roads = [o for o in tree.objects[("level_objects", "road_network")] if o.get("class") == "DecalRoad"]
        app_obj = next(o for o in decal_roads if o.get("name") == "way301")
        br_obj = next(o for o in decal_roads if str(o.get("name", "")).startswith("way302"))
        dist = float(np.hypot(app_obj["nodes"][-1][0] - br_obj["nodes"][0][0], app_obj["nodes"][-1][1] - br_obj["nodes"][0][1]))
        assert dist <= 0.05
        assert app_obj["autoJunction"] is True

        # Long bridge marking (> 45m / > 48 nodes / > 2048m) must be split safely
        long_nodes = [[float(x * 2.0), 0.0, 5.0, 0.15] for x in range(1200)]
        oversized_mark = {
            "class": "DecalRoad",
            "name": "way488516208_0_mark_1_2",
            "Material": "m_line_white_discontinue",
            "overObjects": True,
            "drivability": 0.0,
            "nodes": long_nodes,
        }
        split_marks = _enforce_marking_slice_limits([oversized_mark], level_id="ivanovo")
        assert len(split_marks) > 1
        for m in split_marks:
            pts = np.asarray(m["nodes"], dtype=np.float64)[:, :3]
            arc = float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())
            assert arc <= MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M + 1e-6
            assert len(m["nodes"]) <= 48


class TestStopLineAndSignalExport:
    def test_refine_stop_line_strictly_incoming_and_export_on_carriageway(self, tmp_path: Path) -> None:
        # Two-way road going East (0,0) -> (60,0), junction at (60,0)
        seg = _make_seg_ir(
            "seg_w",
            401,
            10,
            1,
            [(0.0, 0.0), (60.0, 0.0)],
            lanes_forward=2,
            lanes_backward=2,
            width_m=14.0,
        )
        app = JunctionApproachIR(
            segment_id="seg_w",
            osm_way_id=401,
            at_end=True,
            bearing_deg=270.0,
            dir_xy=(-1.0, 0.0),
            road_role="arterial",
            highway="primary",
            lanes_in=2,
            lanes_out=2,
            width_m=14.0,
            priority_rank=2,
            control=ControlType.SIGNAL.value,
        )
        junc = JunctionIR(
            junction_id="j_1",
            node_id=1,
            xy=(60.0, 0.0),
            z=0.0,
            kind=JunctionKind.FOUR_WAY.value,
            approaches=(app,),
            maneuvers=(),
            turn_restrictions=(),
            conflict_pairs=(),
            stop_lines=(),
            crosswalks=(),
            islands=(),
            signal_groups=(),
            signalized=True,
        )
        sl, ai_xy = _refine_stop_line_for_approach(junc, app, seg, None, ())
        assert sl is not None
        assert ai_xy is not None
        # Russian RHT forward (East) incoming lanes are on the RIGHT (y < 0), never centerline (y == 0)
        assert sl.xy[1] < -1.0
        assert ai_xy[1] < -1.0
        assert sl.width_m < 7.0

        # Also test export_beamng_traffic_signals places pos on stop-line (y < 0), not roadside pole
        seg_n = _make_seg_ir("seg_n", 402, 20, 1, [(60.0, 60.0), (60.0, 0.0)], lanes_forward=1, lanes_backward=1, width_m=7.0)
        seg_e = _make_seg_ir("seg_e", 403, 30, 1, [(120.0, 0.0), (60.0, 0.0)], lanes_forward=2, lanes_backward=2, width_m=14.0)
        junc_2 = JunctionIR(
            junction_id="j_1",
            node_id=1,
            xy=(60.0, 0.0),
            z=0.0,
            kind=JunctionKind.T_JUNCTION.value,
            approaches=(
                app,
                JunctionApproachIR(
                    segment_id="seg_n",
                    osm_way_id=402,
                    at_end=True,
                    bearing_deg=0.0,
                    dir_xy=(0.0, 1.0),
                    road_role="arterial",
                    highway="primary",
                    lanes_in=1,
                    lanes_out=1,
                    width_m=7.0,
                    priority_rank=2,
                    control=ControlType.SIGNAL.value,
                ),
                JunctionApproachIR(
                    segment_id="seg_e",
                    osm_way_id=403,
                    at_end=True,
                    bearing_deg=90.0,
                    dir_xy=(1.0, 0.0),
                    road_role="arterial",
                    highway="primary",
                    lanes_in=2,
                    lanes_out=2,
                    width_m=14.0,
                    priority_rank=2,
                    control=ControlType.SIGNAL.value,
                ),
            ),
            maneuvers=(
                ManeuverIR("m_we", "seg_w", "seg_e", "through", 0.0, True, (2, 3), (0, 1)),
                ManeuverIR("m_ew", "seg_e", "seg_w", "through", 0.0, True, (2, 3), (0, 1)),
                ManeuverIR("m_nw", "seg_n", "seg_w", "right", -90.0, True, (1,), (0,)),
            ),
            turn_restrictions=(),
            conflict_pairs=(),
            stop_lines=(),
            crosswalks=(),
            islands=(),
            signal_groups=(),
            signalized=True,
        )
        net = RoadNetworkIR(
            segments=(seg, seg_n, seg_e),
            junctions=(junc_2,),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=SimpleNamespace(reservation_index=SpatialReservationIndex()),
        )
        models = build_intersection_models(net)
        report = place_traffic_signals(net, models, level_id="ivanovo")
        export_beamng_traffic_signals(report.controllers, report.placed_signals, models, tmp_path, level_id="ivanovo")

        native_doc = json.loads((tmp_path / "signals.json").read_text(encoding="utf-8"))
        veh_insts = [i for i in native_doc["instances"] if "sig_1_seg_w" in i["name"]]
        assert len(veh_insts) == 1
        inst = veh_insts[0]
        # Must sit on incoming carriageway stop line (y ~ -3.5), NOT roadside pole (y < -7.8)
        assert -6.5 < inst["pos"][1] < -1.0
        # Exact incoming travel unit vector East (+1, 0, 0)
        assert inst["dir"] == pytest.approx([1.0, 0.0, 0.0], abs=1e-4)


class TestNavgraphMapIndexAndWorldIR:
    def test_navgraph_lua_map_index_and_world_ir(self, tmp_path: Path) -> None:
        seg_a = _make_seg_ir("seg_a", 501, 1, 2, [(0.0, 0.0), (50.0, 0.0)], lanes_forward=1, lanes_backward=1, street_name="улица Мира")
        seg_b = _make_seg_ir("seg_b", 502, 2, 3, [(50.0, 0.0), (50.0, 50.0)], lanes_forward=1, lanes_backward=1, street_name="улица Строителей")
        net = RoadNetworkIR(
            segments=(seg_a, seg_b),
            junctions=(),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=SimpleNamespace(reservation_index=SpatialReservationIndex()),
        )

        model = IntersectionModelIR(
            junction_id="j_2",
            node_id=2,
            xy=(50.0, 0.0),
            z=0.0,
            kind=JunctionKind.T_JUNCTION.value,
            signalized=False,
            priority_hierarchy="equal",
            priority_confidence=ConfidenceLevel.INFERRED.value,
            provenance=RuleProvenance("test", ConfidenceLevel.INFERRED, "test"),
            approaches=(),
            maneuvers=(
                ManeuverIR("m_allow", "seg_a", "seg_b", "left", 90.0, True, (1,), (1,)),
                ManeuverIR("m_ban", "seg_b", "seg_a", "right", -90.0, False, (1,), (1,)),
            ),
            turn_restrictions=(),
            conflict_pairs=(),
            conflict_matrix={},
            islands=(),
            stop_lines=(),
            crosswalks=(),
        )

        azs = WorldFeatureIR(
            stable_id="azs_1",
            osm_id=9001,
            lon=40.97,
            lat=57.0,
            world_xy=(25.0, 10.0),
            z=120.5,
            category="fuel",
            name="АЗС Газпромнефть",
            address={"street": "улица Мира", "housenumber": "12"},
            tags={"amenity": "fuel"},
            gameplay_role="refuel",
            interactable=True,
        )
        reg = WorldFeatureRegistry([azs], level_id="ivanovo_test")
        reg_path = reg.export_json(tmp_path / "world_features.json")
        reg_loaded = WorldFeatureRegistry.import_json(reg_path)
        assert len(reg_loaded) == 1
        assert len(reg_loaded.query_by_category("fuel")) == 1
        assert len(reg_loaded.query_by_osm_id(9001)) == 1
        assert len(reg_loaded.query_by_bbox(20.0, 5.0, 30.0, 15.0)) == 1

        out = write_navigation_artifacts(
            tmp_path,
            net,
            (model,),
            level_id="ivanovo-test",
            world_features=list(reg_loaded),
            railway_features=[{"id": "rail_1", "name": "Иваново—Шуя"}],
        )
        nav_doc = json.loads(Path(out["navigation_path"]).read_text(encoding="utf-8"))
        assert nav_doc["schema_version"] == 2
        assert nav_doc["counts"]["nodes"] > 0
        assert nav_doc["counts"]["edges"] > 0
        assert len(nav_doc["sources"]) > 0
        # Compact v2 nodes: [x, y, z, radius, src_idx] with 1-based integer IDs
        assert all(isinstance(n, list) and len(n) == 5 for n in nav_doc["nodes"])
        # No parallel/opposing edges on same node pair
        pairs = [frozenset((e[0], e[1])) for e in nav_doc["edges"]]
        assert len(pairs) == len(set(pairs))
        # Banned maneuver must not appear
        man_ids = {e[3]["m"] for e in nav_doc["edges"] if len(e) >= 4 and isinstance(e[3], dict) and "m" in e[3]}
        assert "m_allow" in man_ids
        assert "m_ban" not in man_ids

        idx_doc = json.loads(Path(out["map_index_path"]).read_text(encoding="utf-8"))
        assert len(idx_doc["settlements"]) == 1
        assert len(idx_doc["streets"]) == 2
        assert "primary" in idx_doc["road_classes"]
        assert len(idx_doc["pois"]) == 1
        assert len(idx_doc["railway"]) == 1

        lua_text = Path(out["lua_path"]).read_text(encoding="utf-8")
        assert "map.reset" in lua_text
        assert "ui_apps_minimap_roads" in lua_text
        assert "settings.setValue" not in lua_text
        # Basic Lua block balance check (excluding comments and string literals)
        code_only = re.sub(r"--[^\n]*", "", lua_text)
        code_only = re.sub(r"'[^']*'", "''", code_only)
        opens = len(re.findall(r"\b(function|if|for)\b", code_only))
        ends = len(re.findall(r"\bend\b", code_only))
        assert opens == ends
