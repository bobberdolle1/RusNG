"""Unit tests for conflict-free signal planning and native BeamNG signals.json export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ivanovo2beam.config import RoadSettings
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData, OsmWay
from ivanovo2beam.roads.junctions import (
    _NATIVE_GREEN_STATES,
    PlacedSignalProp,
    SignalConflictError,
    SignalControllerPlan,
    SignalPhaseState,
    _simulate_sequence_timeline,
    build_intersection_models,
    build_signal_controller_plan,
    export_beamng_traffic_signals,
    place_traffic_signals,
    verify_native_signals_export,
)
from ivanovo2beam.roads.semantics import (
    ConfidenceLevel,
    RuleProvenance,
    build_road_network_ir,
)

BBOX = BBox(west=39.0, south=56.1, east=43.2, north=57.8)


@pytest.fixture(scope="module")
def projection():
    return make_projection(BBOX, origin_lon=40.97393, origin_lat=56.99987)


def _build_osm(
    projection,
    *,
    ways: list[tuple[list[tuple[float, float]], dict[str, str], int, list[int] | None]],
    tagged_nodes: list[tuple[int, tuple[float, float], dict[str, str]]],
) -> OsmData:
    nodes: dict[int, tuple[float, float]] = {}
    node_tags: dict[int, dict[str, str]] = {}
    coord_to_nid: dict[tuple[int, int], int] = {}
    next_nid = 50000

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

    for nid, (x, y), tags in tagged_nodes:
        nodes[nid] = projection.world_to_geo(x, y)
        node_tags[nid] = dict(tags)
        coord_to_nid[(round(x * 100), round(y * 100))] = nid

    osm_ways: list[OsmWay] = []
    for coords, tags, way_id, explicit_nids in ways:
        refs = [
            _get_nid(x, y, explicit_nids[idx] if explicit_nids and idx < len(explicit_nids) else None)
            for idx, (x, y) in enumerate(coords)
        ]
        osm_ways.append(OsmWay(id=way_id, nodes=tuple(refs), tags=dict(tags)))

    return OsmData(
        nodes=nodes,
        node_tags=node_tags,
        ways=osm_ways,
        relations=[],
        source="synthetic_signal_export_integrity_test",
    )


def _make_four_way_osm(
    projection,
    *,
    node_id: int = 100,
    cx: float = 0.0,
    cy: float = 0.0,
    arm_tags: dict[str, dict[str, str]] | None = None,
    with_crosswalk: bool = False,
) -> OsmData:
    tags = arm_tags or {}
    base_id = node_id * 10
    ways = [
        ([(cx - 60.0, cy), (cx - 10.0, cy), (cx, cy)], {"highway": "secondary", "lanes": "2", **tags.get("W", {})}, base_id + 1, [None, base_id + 101, node_id]),
        ([(cx, cy), (cx + 60.0, cy)], {"highway": "secondary", "lanes": "2", **tags.get("E", {})}, base_id + 2, [node_id, None]),
        ([(cx, cy - 60.0), (cx, cy)], {"highway": "tertiary", "lanes": "2", **tags.get("S", {})}, base_id + 3, [None, node_id]),
        ([(cx, cy), (cx, cy + 60.0)], {"highway": "tertiary", "lanes": "2", **tags.get("N", {})}, base_id + 4, [node_id, None]),
    ]
    tagged_nodes = [(node_id, (cx, cy), {"highway": "traffic_signals"})]
    if with_crosswalk:
        tagged_nodes.append((base_id + 101, (cx - 10.0, cy), {"highway": "crossing", "crossing": "traffic_signals"}))
    return _build_osm(projection, ways=ways, tagged_nodes=tagged_nodes)


class TestAtomicT1GroupingAndArrowSeparation:
    def test_unarrowed_t1_approach_never_split_across_phases(self, projection, tmp_path: Path) -> None:
        # 4-way junction with all un-arrowed T.1 approaches (including 2-lane arms without turn:lanes).
        # Even when an opposing right turn does not conflict with a cross movement, all allowed
        # maneuvers of an un-arrowed T.1 approach must stay in a single phase.
        osm = _make_four_way_osm(projection, node_id=200)
        network = build_road_network_ir(osm, projection, RoadSettings())
        models = build_intersection_models(network)
        model = next(m for m in models if m.node_id == 200)

        plan = build_signal_controller_plan(model)
        seg_phase_map: dict[str, set[int]] = {}
        man_by_id = {m.maneuver_id: m for m in model.maneuvers}
        for ph in plan.phases:
            for mid in ph.maneuver_ids:
                seg_phase_map.setdefault(man_by_id[mid].from_segment_id, set()).add(ph.phase_index)

        for seg_id, ph_set in seg_phase_map.items():
            assert len(ph_set) == 1, f"Un-arrowed T.1 approach {seg_id} split across phases {ph_set}"

        report = place_traffic_signals(network, models, level_dir=tmp_path, level_id="t1_atomic")
        for sig in report.placed_signals:
            if sig.signal_type == "T.1":
                assert len(sig.phase_indices) == 1

        ts_path, iface_path = export_beamng_traffic_signals(
            report.controllers, report.placed_signals, models, tmp_path, level_id="t1_atomic"
        )
        assert ts_path.is_file() and iface_path.is_file()
        native_doc = json.loads((tmp_path / "signals.json").read_text(encoding="utf-8"))
        summary = verify_native_signals_export(native_doc, report.placed_signals, models)
        assert summary["vehicle_conflicts"] == 0
        assert summary["pedestrian_conflicts"] == 0

    def test_t1l_keeps_right_bundled_with_main_and_separates_only_left_pocket(self, projection) -> None:
        # West arm has ONLY a dedicated left pocket (T.1.l); right turn must stay with straight/u_turn.
        osm = _make_four_way_osm(
            projection,
            node_id=210,
            arm_tags={"W": {"lanes:forward": "2", "lanes:backward": "1", "turn:lanes:forward": "left|through;right"}},
        )
        network = build_road_network_ir(osm, projection, RoadSettings())
        models = build_intersection_models(network)
        model = next(m for m in models if m.node_id == 210)
        plan = build_signal_controller_plan(model)

        w_seg = next(a.segment_id for a in model.approaches if a.osm_way_id == 2101)
        man_by_id = {m.maneuver_id: m for m in model.maneuvers}
        phase_by_turn: dict[str, int] = {}
        for ph in plan.phases:
            for mid in ph.maneuver_ids:
                man = man_by_id[mid]
                if man.from_segment_id == w_seg:
                    phase_by_turn[man.turn_kind] = ph.phase_index

        assert "straight" in phase_by_turn and "right" in phase_by_turn and "left" in phase_by_turn
        assert phase_by_turn["right"] == phase_by_turn["straight"]
        assert phase_by_turn["left"] != phase_by_turn["straight"]

    def test_dedicated_left_and_right_arrow_pockets_preserve_separation(self, projection, tmp_path: Path) -> None:
        osm = _make_four_way_osm(
            projection,
            node_id=220,
            arm_tags={"W": {"lanes:forward": "3", "lanes:backward": "1", "turn:lanes:forward": "left|through|right"}},
        )
        network = build_road_network_ir(osm, projection, RoadSettings())
        models = build_intersection_models(network)
        report = place_traffic_signals(network, models, level_dir=tmp_path, level_id="t1lp_sep")

        w_sig = next(s for s in report.placed_signals if s.signal_type == "T.1.lp")
        assert len(w_sig.phase_indices) >= 2
        export_beamng_traffic_signals(
            report.controllers, report.placed_signals, models, tmp_path, level_id="t1lp_sep"
        )
        native_doc = json.loads((tmp_path / "signals.json").read_text(encoding="utf-8"))
        summary = verify_native_signals_export(native_doc, report.placed_signals, models)
        assert summary["vehicle_conflicts"] == 0


class TestArbitraryNPhaseAndMultiphaseExport:
    @pytest.mark.parametrize("n_phases", [2, 3, 4, 5, 6, 7])
    def test_n_phase_export_no_slot_compression_and_zero_conflicts(self, projection, tmp_path: Path, n_phases: int) -> None:
        # Build a 4-way model and construct a valid N-phase controller plan with N in 2..6
        # (including a P.1 pedestrian phase on the last phase index).
        osm = _make_four_way_osm(projection, node_id=300 + n_phases, with_crosswalk=True)
        network = build_road_network_ir(osm, projection, RoadSettings())
        models = build_intersection_models(network)
        model = next(m for m in models if m.node_id == 300 + n_phases)

        in_apps = [a for a in model.approaches if a.lanes_in > 0]
        cw = model.crosswalks[0]
        veh_phases = n_phases - 1
        phases: list[SignalPhaseState] = []
        placed: list[PlacedSignalProp] = []

        for idx in range(veh_phases):
            app = in_apps[idx % len(in_apps)]
            app_mans = tuple(m.maneuver_id for m in model.maneuvers if m.allowed and m.from_segment_id == app.segment_id)
            phases.append(
                SignalPhaseState(
                    phase_index=idx,
                    name=f"ph_{idx}",
                    approach_segment_ids=(app.segment_id,),
                    maneuver_ids=app_mans,
                    pedestrian_crossing_ids=(),
                    active_arrows=(),
                    red_yellow_s=2.0,
                    green_s=12.0,
                    green_blink_s=3.0,
                    green_blink_half_period_s=0.5,
                    yellow_s=3.0,
                    all_red_s=1.5,
                )
            )
            # Only emit one signal per distinct approach; reuse phase indices if n_phases > 5
            if idx < len(in_apps):
                placed.append(
                    PlacedSignalProp(
                        signal_id=f"sig_{model.node_id}_{app.segment_id}",
                        junction_id=model.junction_id,
                        segment_id=app.segment_id,
                        crossing_id=None,
                        signal_type="T.1",
                        mount_style="post",
                        shape_name="/levels/test/t1.dae",
                        x=float(idx * 5),
                        y=0.0,
                        z=0.0,
                        yaw_rad=0.0,
                        dir_xy=(1.0, 0.0),
                        controller_id=f"ctrl_{model.node_id}",
                        phase_indices=(
                            (0, *range(4, veh_phases))
                            if (idx == 0 and veh_phases > len(in_apps))
                            else (idx,)
                        ),
                        stop_line_xy=None,
                        ai_stop_xy=None,
                        tsstatic={"name": f"sig_{model.node_id}_{app.segment_id}", "signalInstance": f"sig_{model.node_id}_{app.segment_id}"},
                    )
                )

        # Final phase is dedicated P.1 crosswalk phase
        ped_ph_idx = n_phases - 1
        phases.append(
            SignalPhaseState(
                phase_index=ped_ph_idx,
                name="ph_ped",
                approach_segment_ids=(),
                maneuver_ids=(),
                pedestrian_crossing_ids=(cw.crossing_id,),
                active_arrows=(),
                red_yellow_s=0.0,
                green_s=10.0,
                green_blink_s=3.0,
                green_blink_half_period_s=0.5,
                yellow_s=0.0,
                all_red_s=1.5,
                is_pedestrian_only=True,
            )
        )
        placed.append(
            PlacedSignalProp(
                signal_id=f"ped_{model.node_id}_{cw.crossing_id}_L",
                junction_id=model.junction_id,
                segment_id=cw.segment_id,
                crossing_id=cw.crossing_id,
                signal_type="P.1",
                mount_style="post",
                shape_name="/levels/test/p1.dae",
                x=-10.0,
                y=4.0,
                z=0.0,
                yaw_rad=0.0,
                dir_xy=(0.0, 1.0),
                controller_id=f"ctrl_{model.node_id}",
                phase_indices=(ped_ph_idx,),
                stop_line_xy=None,
                ai_stop_xy=None,
                tsstatic={"name": f"ped_{model.node_id}_{cw.crossing_id}_L", "signalInstance": f"ped_{model.node_id}_{cw.crossing_id}_L"},
            )
        )

        plan = SignalControllerPlan(
            controller_id=f"ctrl_{model.node_id}",
            junction_id=model.junction_id,
            node_id=model.node_id,
            cycle_s=sum(p.total_duration_s for p in phases),
            phases=tuple(phases),
            signal_groups=(),
            pedestrian_crossing_ids=(cw.crossing_id,),
            verified_conflict_free=True,
            provenance=RuleProvenance("test", ConfidenceLevel.INFERRED, "n-phase test"),
        )

        export_beamng_traffic_signals([plan], placed, [model], tmp_path, level_id=f"nph_{n_phases}")
        native_doc = json.loads((tmp_path / "signals.json").read_text(encoding="utf-8"))

        assert len(native_doc["sequences"]) == 1
        seq = native_doc["sequences"][0]
        assert len(seq["phases"]) == n_phases
        assert all(p["startTime"] == pytest.approx(i * seq["phases"][0]["totalDuration"]) for i, p in enumerate(seq["phases"]))

        # Verify P.1 is NOT compressed onto any vehicle slot
        ped_inst = next(i for i in native_doc["instances"] if i["name"].startswith("ped_"))
        veh_cids = {i["controllerId"] for i in native_doc["instances"] if not i["name"].startswith("ped_")}
        assert ped_inst["controllerId"] not in veh_cids
        assert ped_inst["controllerId"] in seq["phases"][ped_ph_idx]["controllerIds"]

        summary = verify_native_signals_export(native_doc, placed, [model])
        assert summary["verified"] is True
        assert summary["vehicle_conflicts"] == 0
        assert summary["pedestrian_conflicts"] == 0

    def test_multiphase_phase_indices_merged_contiguous_greens_and_phase0_binding(self, projection, tmp_path: Path) -> None:
        osm = _make_four_way_osm(projection, node_id=400, with_crosswalk=True)
        network = build_road_network_ir(osm, projection, RoadSettings())
        models = build_intersection_models(network)
        model = next(m for m in models if m.node_id == 400)
        in_apps = [a for a in model.approaches if a.lanes_in > 0]
        cw = model.crosswalks[0]

        # 5-phase sequence testing BOTH:
        # - sig_veh_contig active in contiguous phases (0, 1) -> merged green block
        # - sig_veh_single active in phase (2,)
        # - ped_contig active in contiguous dedicated phases (3, 4) -> merged ped green block
        phases = tuple(
            SignalPhaseState(
                phase_index=i,
                name=f"ph_{i}",
                approach_segment_ids=(in_apps[i].segment_id,) if i < 3 else (),
                maneuver_ids=tuple(m.maneuver_id for m in model.maneuvers if m.allowed and m.from_segment_id == in_apps[i].segment_id) if i < 3 else (),
                pedestrian_crossing_ids=(cw.crossing_id,) if i >= 3 else (),
                active_arrows=(),
                red_yellow_s=2.0 if i < 3 else 0.0,
                green_s=12.0,
                green_blink_s=3.0,
                green_blink_half_period_s=0.5,
                yellow_s=3.0 if i < 3 else 0.0,
                all_red_s=1.5,
                is_pedestrian_only=(i >= 3),
            )
            for i in range(5)
        )
        placed = [
            PlacedSignalProp(
                signal_id="sig_veh_contig",
                junction_id=model.junction_id,
                segment_id=in_apps[0].segment_id,
                crossing_id=None,
                signal_type="T.1.l",
                mount_style="cantilever",
                shape_name="/levels/test/t1l.dae",
                x=0.0, y=0.0, z=0.0, yaw_rad=0.0, dir_xy=(1.0, 0.0),
                controller_id="ctrl_400",
                phase_indices=(0, 1),
                stop_line_xy=None, ai_stop_xy=None,
                tsstatic={"name": "sig_veh_contig", "signalInstance": "sig_veh_contig"},
            ),
            PlacedSignalProp(
                signal_id="sig_veh_single",
                junction_id=model.junction_id,
                segment_id=in_apps[1].segment_id,
                crossing_id=None,
                signal_type="T.1",
                mount_style="post",
                shape_name="/levels/test/t1.dae",
                x=5.0, y=0.0, z=0.0, yaw_rad=0.0, dir_xy=(0.0, 1.0),
                controller_id="ctrl_400",
                phase_indices=(2,),
                stop_line_xy=None, ai_stop_xy=None,
                tsstatic={"name": "sig_veh_single", "signalInstance": "sig_veh_single"},
            ),
            PlacedSignalProp(
                signal_id="ped_contig",
                junction_id=model.junction_id,
                segment_id=cw.segment_id,
                crossing_id=cw.crossing_id,
                signal_type="P.1",
                mount_style="post",
                shape_name="/levels/test/p1.dae",
                x=-10.0, y=4.0, z=0.0, yaw_rad=0.0, dir_xy=(0.0, 1.0),
                controller_id="ctrl_400",
                phase_indices=(3, 4),
                stop_line_xy=None, ai_stop_xy=None,
                tsstatic={"name": "ped_contig", "signalInstance": "ped_contig"},
            ),
        ]

        plan = SignalControllerPlan(
            controller_id="ctrl_400",
            junction_id=model.junction_id,
            node_id=model.node_id,
            cycle_s=sum(p.total_duration_s for p in phases),
            phases=phases,
            signal_groups=(),
            pedestrian_crossing_ids=(cw.crossing_id,),
            verified_conflict_free=True,
            provenance=RuleProvenance("test", ConfidenceLevel.INFERRED, "multiphase"),
        )

        export_beamng_traffic_signals([plan], placed, [model], tmp_path, level_id="multi_contig")
        native_doc = json.loads((tmp_path / "signals.json").read_text(encoding="utf-8"))
        ctrl_by_id = {c["id"]: c for c in native_doc["controllers"]}
        seq = native_doc["sequences"][0]
        inst_by_name = {i["name"]: i for i in native_doc["instances"]}

        veh_multi_cid = inst_by_name["sig_veh_contig"]["controllerId"]
        ped_multi_cid = inst_by_name["ped_contig"]["controllerId"]
        assert veh_multi_cid in seq["phases"][0]["controllerIds"]
        assert ped_multi_cid in seq["phases"][0]["controllerIds"]
        assert seq["phases"][0]["startTime"] == 0.0
        veh_ctrl = ctrl_by_id[veh_multi_cid]
        ped_ctrl = ctrl_by_id[ped_multi_cid]
        # Contiguous green over phases 0 & 1 merges into a single greenTrafficLight block > 1 phase
        green_blocks = [st for st in veh_ctrl["states"] if st["state"] == "greenTrafficLight"]
        assert len(green_blocks) == 1
        assert green_blocks[0]["duration"] > seq["phases"][0]["totalDuration"]
        assert veh_ctrl["states"][veh_ctrl["defaultIndex"] - 1]["state"] == "redTrafficLight"
        ped_green_blocks = [st for st in ped_ctrl["states"] if st["state"] == "greenTrafficLight"]
        assert len(ped_green_blocks) == 1
        assert ped_green_blocks[0]["duration"] > seq["phases"][0]["totalDuration"]

        # Simulate BeamNG timeline and assert sig_veh_contig is green during BOTH slot 0 and slot 1,
        # and ped_contig is green during BOTH slot 3 and slot 4.
        _, dur, _, intervals = _simulate_sequence_timeline(seq, ctrl_by_id)
        slot_d = seq["phases"][0]["totalDuration"]
        assert dur == pytest.approx(5 * slot_d)
        veh_green_times = [
            0.5 * (t0 + t1)
            for t0, t1, st in intervals
            if st[veh_multi_cid] in _NATIVE_GREEN_STATES
        ]
        assert any(0.0 <= t < slot_d for t in veh_green_times)
        assert any(slot_d <= t < 2 * slot_d for t in veh_green_times)
        assert not any(2 * slot_d <= t < dur for t in veh_green_times)

        ped_green_times = [
            0.5 * (t0 + t1)
            for t0, t1, st in intervals
            if st[ped_multi_cid] in _NATIVE_GREEN_STATES
        ]
        assert any(3 * slot_d <= t < 4 * slot_d for t in ped_green_times)
        assert any(4 * slot_d <= t < 5 * slot_d for t in ped_green_times)
        assert not any(0.0 <= t < 3 * slot_d for t in ped_green_times)

        summary = verify_native_signals_export(native_doc, placed, [model])
        assert summary["vehicle_conflicts"] == 0
        assert summary["pedestrian_conflicts"] == 0

    def test_staggered_sequence_start_times_across_many_controllers(self, projection, tmp_path: Path) -> None:
        plans = []
        placed = []
        models = []
        for idx in range(10):
            nid = 500 + idx
            osm = _make_four_way_osm(projection, node_id=nid, cx=float(idx * 200), cy=0.0)
            net = build_road_network_ir(osm, projection, RoadSettings())
            ms = build_intersection_models(net)
            rep = place_traffic_signals(net, ms, level_id="stagger")
            plans.extend(rep.controllers)
            placed.extend(rep.placed_signals)
            models.extend(ms)

        export_beamng_traffic_signals(plans, placed, models, tmp_path, level_id="stagger")
        native_doc = json.loads((tmp_path / "signals.json").read_text(encoding="utf-8"))
        start_times = {seq["startTime"] for seq in native_doc["sequences"]}
        assert len(start_times) >= 4
        assert 0 in start_times
        verify_native_signals_export(native_doc, placed, models)


class TestUnsupportedSchemesAndVerifierRejection:
    def test_shared_arrow_phase_recorded_in_unsupported_schemes_and_exported_safely(self, projection, tmp_path: Path) -> None:
        # Two conflicting T.1.p approaches sharing phase 2 (their right-turn arrow phase) in SignalControllerPlan.
        # BeamNG 0.40 ignores useCurrentLane, so export must record this in unsupportedSchemes and avoid
        # emitting concurrent conflicting whole-approach greens in signals.json.
        osm = _make_four_way_osm(
            projection,
            node_id=600,
            arm_tags={
                "W": {"lanes:forward": "2", "lanes:backward": "1", "turn:lanes:forward": "through;left|right"},
                "S": {"lanes:forward": "2", "lanes:backward": "1", "turn:lanes:forward": "through;left|right"},
            },
        )
        network = build_road_network_ir(osm, projection, RoadSettings())
        models = build_intersection_models(network)
        model = next(m for m in models if m.node_id == 600)
        in_apps = [a for a in model.approaches if a.lanes_in > 0]
        app_w, app_s = in_apps[0], in_apps[1]

        phases = (
            SignalPhaseState(
                phase_index=0, name="w_main", approach_segment_ids=(app_w.segment_id,),
                maneuver_ids=(), pedestrian_crossing_ids=(), active_arrows=(),
                red_yellow_s=2.0, green_s=15.0, green_blink_s=3.0, green_blink_half_period_s=0.5,
                yellow_s=3.0, all_red_s=1.5,
            ),
            SignalPhaseState(
                phase_index=1, name="s_main", approach_segment_ids=(app_s.segment_id,),
                maneuver_ids=(), pedestrian_crossing_ids=(), active_arrows=(),
                red_yellow_s=2.0, green_s=15.0, green_blink_s=3.0, green_blink_half_period_s=0.5,
                yellow_s=3.0, all_red_s=1.5,
            ),
            SignalPhaseState(
                phase_index=2, name="shared_right_arrow", approach_segment_ids=(app_w.segment_id, app_s.segment_id),
                maneuver_ids=(), pedestrian_crossing_ids=(), active_arrows=("right",),
                red_yellow_s=2.0, green_s=10.0, green_blink_s=3.0, green_blink_half_period_s=0.5,
                yellow_s=3.0, all_red_s=1.5,
            ),
        )
        plan = SignalControllerPlan(
            controller_id="ctrl_600", junction_id=model.junction_id, node_id=model.node_id,
            cycle_s=sum(p.total_duration_s for p in phases), phases=phases,
            signal_groups=(), pedestrian_crossing_ids=(), verified_conflict_free=True,
            provenance=RuleProvenance("test", ConfidenceLevel.INFERRED, "shared arrow"),
        )
        placed = [
            PlacedSignalProp(
                signal_id=f"sig_600_{app_w.segment_id}", junction_id=model.junction_id,
                segment_id=app_w.segment_id, crossing_id=None, signal_type="T.1.p",
                mount_style="cantilever", shape_name="/levels/test/t1p.dae",
                x=0.0, y=0.0, z=0.0, yaw_rad=0.0, dir_xy=(1.0, 0.0),
                controller_id="ctrl_600", phase_indices=(0, 2),
                stop_line_xy=None, ai_stop_xy=None,
                tsstatic={"name": f"sig_600_{app_w.segment_id}", "signalInstance": f"sig_600_{app_w.segment_id}"},
            ),
            PlacedSignalProp(
                signal_id=f"sig_600_{app_s.segment_id}", junction_id=model.junction_id,
                segment_id=app_s.segment_id, crossing_id=None, signal_type="T.1.p",
                mount_style="cantilever", shape_name="/levels/test/t1p.dae",
                x=5.0, y=0.0, z=0.0, yaw_rad=0.0, dir_xy=(0.0, 1.0),
                controller_id="ctrl_600", phase_indices=(1, 2),
                stop_line_xy=None, ai_stop_xy=None,
                tsstatic={"name": f"sig_600_{app_s.segment_id}", "signalInstance": f"sig_600_{app_s.segment_id}"},
            ),
        ]

        _, iface_path = export_beamng_traffic_signals([plan], placed, [model], tmp_path, level_id="exotic")
        iface_doc = json.loads(iface_path.read_text(encoding="utf-8"))
        assert len(iface_doc["unsupportedSchemes"]) >= 1
        assert iface_doc["unsupportedSchemes"][0]["reason"] == "beamng_040_shared_arrow_phase_unsupported_per_lane"

        native_doc = json.loads((tmp_path / "signals.json").read_text(encoding="utf-8"))
        summary = verify_native_signals_export(native_doc, placed, [model])
        assert summary["vehicle_conflicts"] == 0

    def test_verify_native_signals_export_rejects_vehicle_and_pedestrian_conflicts(self, projection, tmp_path: Path) -> None:
        osm = _make_four_way_osm(projection, node_id=700, with_crosswalk=True)
        network = build_road_network_ir(osm, projection, RoadSettings())
        models = build_intersection_models(network)
        report = place_traffic_signals(network, models, level_dir=tmp_path, level_id="neg_test")
        export_beamng_traffic_signals(
            report.controllers, report.placed_signals, models, tmp_path, level_id="neg_test"
        )
        base_doc = json.loads((tmp_path / "signals.json").read_text(encoding="utf-8"))

        # (a) Vehicle-vs-vehicle conflict: bind second vehicle signal onto first vehicle signal's controllerId
        veh_bad = json.loads(json.dumps(base_doc))
        veh_insts = [i for i in veh_bad["instances"] if not i["name"].startswith("ped_")]
        veh_insts[1]["controllerId"] = veh_insts[0]["controllerId"]
        with pytest.raises(SignalConflictError, match="concurrently green"):
            verify_native_signals_export(veh_bad, report.placed_signals, models)

        # (b) Pedestrian-vs-vehicle conflict: bind P.1 onto a vehicle signal's phase/controller
        ped_bad = json.loads(json.dumps(base_doc))
        ped_inst = next(i for i in ped_bad["instances"] if i["name"].startswith("ped_"))
        ped_inst["controllerId"] = veh_insts[0]["controllerId"]
        with pytest.raises(SignalConflictError, match="pedestrian conflict"):
            verify_native_signals_export(ped_bad, report.placed_signals, models)

        # (c) Duplicate ID rejection
        dup_bad = json.loads(json.dumps(base_doc))
        dup_bad["instances"][1]["id"] = dup_bad["instances"][0]["id"]
        with pytest.raises(SignalConflictError, match="Duplicate"):
            verify_native_signals_export(dup_bad, report.placed_signals, models)

        # (d) Multi-sequence conflict when two conflicting vehicle signals run in staggered sequences
        stagger_bad = json.loads(json.dumps(base_doc))
        seq0 = stagger_bad["sequences"][0]
        seq1 = json.loads(json.dumps(seq0))
        seq1["id"] = 99901
        seq1["name"] = "seq_overlap_bad"
        seq1["startTime"] = 2.0
        stagger_bad["sequences"].append(seq1)
        veh_bad2 = [i for i in stagger_bad["instances"] if not i["name"].startswith("ped_")]
        veh_bad2[1]["sequenceId"] = seq1["id"]
        veh_bad2[1]["controllerId"] = veh_bad2[0]["controllerId"]
        with pytest.raises(SignalConflictError, match="concurrently green"):
            verify_native_signals_export(stagger_bad, report.placed_signals, models)

    def test_ped_sharing_phase_with_multiphase_arrow_recorded_and_safe(self, projection, tmp_path: Path) -> None:
        # P.1 sharing phase 0 with a multi-phase T.1.l whose phase 2 crosses cw:
        # BeamNG 0.40 ignores useCurrentLane so P.1 must be relocated cleanly and logged.
        osm = _make_four_way_osm(
            projection,
            node_id=750,
            arm_tags={"W": {"lanes:forward": "2", "lanes:backward": "1", "turn:lanes:forward": "left|through;right"}},
            with_crosswalk=True,
        )
        network = build_road_network_ir(osm, projection, RoadSettings())
        models = build_intersection_models(network)
        model = next(m for m in models if m.node_id == 750)
        in_apps = [a for a in model.approaches if a.lanes_in > 0]
        cw = model.crosswalks[0]
        w_seg_id = cw.approach_segment_id or cw.segment_id
        app_w = next(a for a in in_apps if a.segment_id == w_seg_id)
        app_other = next(a for a in in_apps if a.segment_id != w_seg_id)

        phases = (
            SignalPhaseState(
                phase_index=0, name="main", approach_segment_ids=(app_w.segment_id,),
                maneuver_ids=(), pedestrian_crossing_ids=(cw.crossing_id,), active_arrows=(),
                red_yellow_s=2.0, green_s=15.0, green_blink_s=3.0, green_blink_half_period_s=0.5,
                yellow_s=3.0, all_red_s=1.5,
            ),
            SignalPhaseState(
                phase_index=1, name="other", approach_segment_ids=(app_other.segment_id,),
                maneuver_ids=(), pedestrian_crossing_ids=(), active_arrows=(),
                red_yellow_s=2.0, green_s=15.0, green_blink_s=3.0, green_blink_half_period_s=0.5,
                yellow_s=3.0, all_red_s=1.5,
            ),
            SignalPhaseState(
                phase_index=2, name="w_left", approach_segment_ids=(app_w.segment_id,),
                maneuver_ids=(), pedestrian_crossing_ids=(), active_arrows=("left",),
                red_yellow_s=2.0, green_s=10.0, green_blink_s=3.0, green_blink_half_period_s=0.5,
                yellow_s=3.0, all_red_s=1.5,
            ),
        )
        plan = SignalControllerPlan(
            controller_id="ctrl_750", junction_id=model.junction_id, node_id=model.node_id,
            cycle_s=sum(p.total_duration_s for p in phases), phases=phases,
            signal_groups=(), pedestrian_crossing_ids=(cw.crossing_id,), verified_conflict_free=True,
            provenance=RuleProvenance("test", ConfidenceLevel.INFERRED, "ped arrow"),
        )
        placed = [
            PlacedSignalProp(
                signal_id=f"sig_750_{app_w.segment_id}", junction_id=model.junction_id,
                segment_id=app_w.segment_id, crossing_id=None, signal_type="T.1.l",
                mount_style="cantilever", shape_name="/levels/test/t1l.dae",
                x=0.0, y=0.0, z=0.0, yaw_rad=0.0, dir_xy=(1.0, 0.0),
                controller_id="ctrl_750", phase_indices=(0, 2),
                stop_line_xy=None, ai_stop_xy=None,
                tsstatic={"name": f"sig_750_{app_w.segment_id}", "signalInstance": f"sig_750_{app_w.segment_id}"},
            ),
            PlacedSignalProp(
                signal_id=f"sig_750_{app_other.segment_id}", junction_id=model.junction_id,
                segment_id=app_other.segment_id, crossing_id=None, signal_type="T.1",
                mount_style="post", shape_name="/levels/test/t1.dae",
                x=5.0, y=0.0, z=0.0, yaw_rad=0.0, dir_xy=(0.0, 1.0),
                controller_id="ctrl_750", phase_indices=(1,),
                stop_line_xy=None, ai_stop_xy=None,
                tsstatic={"name": f"sig_750_{app_other.segment_id}", "signalInstance": f"sig_750_{app_other.segment_id}"},
            ),
            PlacedSignalProp(
                signal_id=f"ped_750_{cw.crossing_id}_L", junction_id=model.junction_id,
                segment_id=cw.segment_id, crossing_id=cw.crossing_id, signal_type="P.1",
                mount_style="post", shape_name="/levels/test/p1.dae",
                x=-10.0, y=4.0, z=0.0, yaw_rad=0.0, dir_xy=(0.0, 1.0),
                controller_id="ctrl_750", phase_indices=(0,),
                stop_line_xy=None, ai_stop_xy=None,
                tsstatic={"name": f"ped_750_{cw.crossing_id}_L", "signalInstance": f"ped_750_{cw.crossing_id}_L"},
            ),
        ]

        _, iface_path = export_beamng_traffic_signals([plan], placed, [model], tmp_path, level_id="ped_exotic")
        iface_doc = json.loads(iface_path.read_text(encoding="utf-8"))
        assert any(u["reason"] == "beamng_040_per_lane_ped_arrow_conflict" for u in iface_doc["unsupportedSchemes"])
        native_doc = json.loads((tmp_path / "signals.json").read_text(encoding="utf-8"))
        summary = verify_native_signals_export(native_doc, placed, [model])
        assert summary["vehicle_conflicts"] == 0
        assert summary["pedestrian_conflicts"] == 0
