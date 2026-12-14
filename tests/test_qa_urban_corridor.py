"""Offline unit tests for scripts/qa_urban_corridor.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

import scripts.qa_urban_corridor as qa_uc


def test_locked_poses_and_corridor_waypoints_valid() -> None:
    pose_ids = {p.pose_id for p in qa_uc.LOCKED_CORRIDOR_POSES}
    assert pose_ids == {
        "shuya_sidewalk",
        "gs_sidewalk",
        "ivanovo_azs",
        "ivanovo_bus_stop",
        "ivanovo_courtyard",
        "ivanovo_junction",
    }
    total_euclid = 0.0
    for a, b in zip(qa_uc.URBAN_CORRIDOR_WAYPOINTS, qa_uc.URBAN_CORRIDOR_WAYPOINTS[1:]):
        total_euclid += math.hypot(b["xy"][0] - a["xy"][0], b["xy"][1] - a["xy"][1])
    assert total_euclid >= 2200.0


def test_perf_ablation_measures_all_conditions_and_restores_signals_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_dir = tmp_path / "beamng_user"
    lvl_dir = user_dir / "levels" / "ivanovo_shuya_v2"
    lvl_dir.mkdir(parents=True)
    sig_file = lvl_dir / "signals.json"
    sig_file.write_text('{"controllers": [], "sequences": [], "instances": []}', encoding="utf-8")

    clock = [0.0]

    def _fake_clock() -> float:
        clock[0] += 5.5
        return clock[0]

    monkeypatch.setattr(qa_uc.time, "sleep", lambda _s: None)
    monkeypatch.setattr(qa_uc.time, "perf_counter", _fake_clock)
    monkeypatch.setattr(qa_uc, "_resolve_git_commit", lambda: "ab12345")
    monkeypatch.setattr(qa_uc, "inspect_settings", lambda _u: {"GraphicDisplayResolutions": "1920 1080"})
    monkeypatch.setattr(qa_uc, "_place_vehicle", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_uc, "_place_vehicle_facing", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_uc, "_start_frame_dt_recorder", lambda _m: None)
    monkeypatch.setattr(
        qa_uc,
        "stop_frame_dt_recorder_with_histogram",
        lambda _m: {"frames_total": 600, "fps_avg_exact": 98.5, "fps_1pct_low_exact": 72.1, "hitches_gt_33ms": 0},
    )
    monkeypatch.setattr(
        qa_uc,
        "sample_live_telemetry",
        lambda _m, _t0: {
            "fps_inst": 98.0,
            "cpu_ms": 9.8,
            "gpu_ms": 6.1,
            "perf_lua_ms": 5.4,
            "nv_vram_used_mib": 4100.0,
            "vram_usage": 3800 * 1024 * 1024,
            "proc_working_set_mib": 5200.0,
            "proc_private_mib": 4900.0,
        },
    )

    class _FakeBridge:
        def __init__(self) -> None:
            self.restarts = 0

        def post(self, path: str, payload: dict[str, Any] | None = None, timeout: float = 20.0) -> dict[str, Any]:
            if path == "/beamng/restart":
                self.restarts += 1
                # During Condition C (2nd restart), signals.json must be temporarily absent
                if self.restarts == 2:
                    assert not sig_file.exists()
                return {"ok": True, "start": {"world_ready_s": 50.0 + self.restarts, "mcp_url": "http://127.0.0.1:29292/mcp"}}
            return {"ok": True}

    class _FakeMcp:
        def __init__(self, url: str = "", timeout: float = 15.0) -> None:
            self.url = url

        def initialize(self) -> bool:
            return True

        def call_tool(self, name: str, args: dict[str, Any] | None = None) -> str:
            if name == "run_lua":
                code = str((args or {}).get("code", ""))
                if "core_trafficSignals.setActive(false)" in code:
                    return json.dumps({"has_module": True, "active": False, "controller_count": 14, "instance_count": 846})
                if "core_trafficSignals.setActive(true)" in code:
                    return json.dumps({"has_module": True, "active": True, "controller_count": 14, "instance_count": 846})
                if "scenetree.findObject" in code:
                    return json.dumps({"found": True, "toggled_objects": 758, "hidden": True})
            return "{}"

    monkeypatch.setattr(qa_uc, "BeamNgMcpClient", _FakeMcp)
    out_json = tmp_path / "perf_ablation.json"
    res = qa_uc.run_perf_ablation(
        _FakeBridge(),  # type: ignore[arg-type]
        user_dir=user_dir,
        out_path=out_json,
    )
    assert sig_file.is_file()
    assert res["signals_json_restored"] is True
    assert set(res["conditions"].keys()) == {
        "A_baseline",
        "B_signals_lua_disabled",
        "A_warm",
        "D1_hide_urban_dressing",
        "D2_hide_road_props",
        "D3_hide_both_signals_off",
        "C_no_signals_json_cold",
    }
    fe = res["conditions"]["A_baseline"]["first_entry_0_10s"]
    assert fe["dxgi_vram_peak_mib"] == 3800.0
    assert fe["nvidia_smi_vram_peak_mib"] == 4100.0
    assert fe["proc_working_set_peak_mib"] == 5200.0
    assert fe["proc_private_mib_peak"] == 4900.0

    # Verify signals.json is STILL restored even if Condition C raises mid-run
    class _CrashOnSecondRestart(_FakeBridge):
        def post(self, path: str, payload: dict[str, Any] | None = None, timeout: float = 20.0) -> dict[str, Any]:
            if path == "/beamng/restart" and self.restarts >= 1:
                raise RuntimeError("simulated restart crash")
            return super().post(path, payload, timeout)

    with pytest.raises(RuntimeError, match="simulated restart crash"):
        qa_uc.run_perf_ablation(_CrashOnSecondRestart(), user_dir=user_dir)  # type: ignore[arg-type]
    assert sig_file.is_file()


def test_stock_urban_and_locked_poses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]

    def _fake_clock() -> float:
        clock[0] += 5.5
        return clock[0]

    monkeypatch.setattr(qa_uc.time, "sleep", lambda _s: None)
    monkeypatch.setattr(qa_uc.time, "perf_counter", _fake_clock)
    monkeypatch.setattr(qa_uc, "_resolve_git_commit", lambda: "st9999")
    monkeypatch.setattr(qa_uc, "inspect_settings", lambda _u: {"GraphicDisplayResolutions": "1920 1080"})
    monkeypatch.setattr(qa_uc, "_query_surface_z", lambda _m, _x, _y, fb: fb)
    monkeypatch.setattr(qa_uc, "look_at", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_uc, "_place_vehicle", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_uc, "_place_vehicle_facing", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_uc, "_start_frame_dt_recorder", lambda _m: None)
    monkeypatch.setattr(
        qa_uc,
        "stop_frame_dt_recorder_with_histogram",
        lambda _m: {"frames_total": 400, "fps_avg_exact": 132.0, "fps_1pct_low_exact": 102.0, "hitches_gt_33ms": 0},
    )
    monkeypatch.setattr(qa_uc, "sample_live_telemetry", lambda _m, _t0: {"fps_inst": 131.0, "draw_calls": 1800, "vram_usage": 3100 * 1024 * 1024})
    monkeypatch.setattr(qa_uc, "snap_screenshot", lambda _m, d, fn, _s: str((d / fn).write_bytes(b"png") and (d / fn)))

    class _FakeBridge:
        def get(self, path: str, timeout: float = 10.0) -> dict[str, Any]:
            return {"running": False}

        def post(self, path: str, payload: dict[str, Any] | None = None, timeout: float = 20.0) -> dict[str, Any]:
            return {"ok": True, "start": {"world_ready_s": 28.4, "mcp_url": "http://127.0.0.1:29292/mcp"}}

    class _FakeMcp:
        def __init__(self, url: str = "", timeout: float = 15.0) -> None:
            self.url = url

        def initialize(self) -> bool:
            return True

        def call_tool(self, name: str, args: dict[str, Any] | None = None) -> str:
            if name == "run_lua":
                code = str((args or {}).get("code", ""))
                if "belasco_downtown_block" in code:
                    return json.dumps(
                        {
                            "scenes": [
                                {"scene_id": "belasco_signalized_intersection", "cam_xy": [10.0, 20.0], "target_xy": [40.0, 20.0], "z_hint": 100.0, "heading_deg": 0.0},
                                {"scene_id": "belasco_downtown_block", "cam_xy": [200.0, 220.0], "target_xy": [240.0, 220.0], "z_hint": 100.0, "heading_deg": 0.0},
                            ]
                        }
                    )
                if "setTimeOfDay" in code:
                    return json.dumps({"ok": True, "requested": 0.24, "actual": 0.24})
            return "{}"

    monkeypatch.setattr(qa_uc, "BeamNgMcpClient", _FakeMcp)
    stock_out = tmp_path / "stock_urban.json"
    stock_res = qa_uc.run_stock_urban_reference(
        _FakeBridge(),  # type: ignore[arg-type]
        screenshot_dir=tmp_path / "shots",
        swarm_shot_dir=tmp_path / "swarm",
        out_path=stock_out,
    )
    assert stock_res["level_id"] == "west_coast_usa"
    assert len(stock_res["shots"]) == 2
    assert stock_res["urban_drive_perf"]["first_entry_0_10s"]["fps_avg_dt"] == 132.0

    poses_json = tmp_path / "poses.json"
    qa_uc.capture_locked_poses(
        _FakeBridge(),  # type: ignore[arg-type]
        phase="before",
        screenshot_dir=tmp_path / "shots",
        swarm_shot_dir=tmp_path / "swarm",
        poses_json=poses_json,
    )
    qa_uc.capture_locked_poses(
        _FakeBridge(),  # type: ignore[arg-type]
        phase="after",
        screenshot_dir=tmp_path / "shots",
        swarm_shot_dir=tmp_path / "swarm",
        poses_json=poses_json,
    )
    saved = json.loads(poses_json.read_text(encoding="utf-8"))
    assert len(saved["before_shots"]) == 6
    assert len(saved["after_shots"]) == 6


def test_corridor_drive_and_signal_obedience(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qa_uc.time, "sleep", lambda _s: None)
    monkeypatch.setattr(qa_uc, "_query_surface_z", lambda _m, _x, _y, fb: fb)
    monkeypatch.setattr(qa_uc, "_place_vehicle", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_uc, "_place_vehicle_facing", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_uc, "_look_at_fast", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_uc, "look_at", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_uc, "_start_frame_dt_recorder", lambda _m: None)
    monkeypatch.setattr(
        qa_uc,
        "stop_frame_dt_recorder_with_histogram",
        lambda _m: {"frames_total": 500, "fps_avg_exact": 95.0, "fps_1pct_low_exact": 70.0, "hitches_gt_33ms": 0},
    )
    monkeypatch.setattr(qa_uc, "sample_live_telemetry", lambda _m, _t0: {"fps_inst": 94.0})
    monkeypatch.setattr(qa_uc, "snap_screenshot", lambda _m, d, fn, _s: str((d / fn).write_bytes(b"png") or (d / fn)))

    # Corridor drive: step directly through waypoint targets
    wp_iter = iter(qa_uc.URBAN_CORRIDOR_WAYPOINTS[1:])
    cur_target = [next(wp_iter)]

    class _DriveMcp:
        def call_tool(self, name: str, args: dict[str, Any] | None = None) -> str:
            if name == "run_lua":
                code = str((args or {}).get("code", ""))
                if "getDirectionVector" in code:
                    tx, ty = cur_target[0]["xy"]
                    return json.dumps({"x": tx, "y": ty, "z": 115.0, "vz": 0.01, "speed_ms": 12.0, "fx": 1.0, "fy": 0.0})
            if name == "drive_to":
                pos = (args or {}).get("pos", {})
                cur_target[0] = {"xy": (pos["x"], pos["y"])}
            if name == "get_vehicle_damage":
                return json.dumps({"damageSum": 0.0})
            return "{}"

    drive_res = qa_uc.run_urban_corridor_drive(
        _DriveMcp(),  # type: ignore[arg-type]
        screenshot_dir=tmp_path / "shots",
        swarm_shot_dir=tmp_path / "swarm",
    )
    assert drive_res["all_reached_target"] is True
    assert drive_res["damage_sum"] == 0.0
    assert drive_res["zero_damage"] is True
    assert len(drive_res["legs"]) == len(qa_uc.URBAN_CORRIDOR_WAYPOINTS) - 1

    # Multi-junction signals + AI obedience
    clock = [0.0]

    def _fake_perf_counter() -> float:
        clock[0] += 0.6
        return clock[0]

    monkeypatch.setattr(qa_uc.time, "perf_counter", _fake_perf_counter)

    class _SigMcp:
        def __init__(self) -> None:
            self.calls = 0
            self.obed_calls = 0

        def call_tool(self, name: str, args: dict[str, Any] | None = None) -> str:
            if name == "run_lua":
                code = str((args or {}).get("code", ""))
                if "by_bucket" in code:
                    return json.dumps(
                        {
                            "by_bucket": {
                                "2phase": {"bucket": "2phase", "phase_count": 2, "total_duration_s": 28.0, "center_xy": [100.0, 200.0], "z_hint": 115.0},
                                "3phase": {"bucket": "3phase", "phase_count": 3, "total_duration_s": 36.0, "center_xy": [300.0, 400.0], "z_hint": 115.0},
                                "4plus_phase": {"bucket": "4plus_phase", "phase_count": 4, "total_duration_s": 48.0, "center_xy": [1041.3, 696.6], "z_hint": 118.0},
                            }
                        }
                    )
                if "nearby_instances" in code:
                    self.calls += 1
                    st = "greenTrafficLight" if self.calls % 2 == 0 else "redTrafficLight"
                    return json.dumps(
                        {
                            "has_module": True,
                            "active": True,
                            "controller_count": 1,
                            "instance_count": 2,
                            "nearby_controllers": [{"id": "c1", "currPhase": self.calls % 2}],
                            "nearby_instances": [
                                {"name": "sig_1", "state": st, "pos": [1026.0, 696.5, 117.5]},
                                {"name": "sig_2", "state": "redTrafficLight", "pos": [1040.0, 710.0, 117.5]},
                            ],
                        }
                    )
                if "signal_state=" in code:
                    self.obed_calls += 1
                    if self.obed_calls == 1:
                        return json.dumps({"x": -15.5, "y": 95.0, "z": 113.0, "speed_kmh": 0.0, "signal_state": "greenTrafficLight", "rem_s": 1.0})
                    if self.obed_calls <= 4:
                        return json.dumps({"x": -18.0, "y": 55.0, "z": 113.0, "speed_kmh": 18.0, "signal_state": "redTrafficLight", "rem_s": 14.0})
                    if self.obed_calls <= 18:
                        return json.dumps({"x": -19.8, "y": 33.0, "z": 113.0, "speed_kmh": 0.4, "signal_state": "redTrafficLight", "rem_s": 12.0})
                    return json.dumps({"x": -22.5, "y": -35.0, "z": 115.0, "speed_kmh": 34.0, "signal_state": "greenTrafficLight", "rem_s": 18.0})
            return "{}"

    sig_mcp = _SigMcp()
    multi = qa_uc.run_multi_junction_signal_cycles(sig_mcp, screenshot_dir=tmp_path / "shots")  # type: ignore[arg-type]
    assert multi["junctions_tested"] == ["2phase", "3phase", "4plus_phase"]
    sig_mcp.calls = 0
    obed = qa_uc.run_ai_signal_obedience_test(sig_mcp, screenshot_dir=tmp_path / "shots", swarm_shot_dir=tmp_path / "swarm")  # type: ignore[arg-type]
    assert obed["obeyed_red_stop"] is True
    assert obed["red_ran_light"] is False
    assert obed["proceeded_on_green"] is True


def test_visual_defect_audit_poses_complete_and_within_city_slice() -> None:
    from ivanovo2beam.config import REPO_ROOT, ProjectConfig

    expected_ids = [
        "01_junction_east_signals_arrows",
        "02_junction_west_signals_arrows",
        "03_junction_north_signals_arrows",
        "04_junction_south_ped_signals",
        "05_pr_lenina_surface_arrows",
        "06_tekstilshchikov_arrows",
        "07_azs_opti_forecourt",
        "08_courtyard_sheremetevsky",
        "09_bus_stop_sovremennik_streetlights",
        "10_ul_8_marta_bridge_clearance",
        "11_downtown_street_skyline",
        "12_private_sector_fences_canopy",
    ]
    poses = qa_uc.VISUAL_DEFECT_AUDIT_POSES
    assert [p.pose_id for p in poses] == expected_ids
    for p in poses:
        assert p.cam_z_offset == pytest.approx(1.45)
        assert p.fov == pytest.approx(62.0)

    # Every audit pose camera & target sits comfortably inside ivanovo_city_slice (>= 400 m margin)
    cfg = ProjectConfig.load(REPO_ROOT / "configs" / "ivanovo_city_slice.yaml")
    assert cfg.level is not None
    ox, oy = cfg.level_terrain_origin()
    extent = cfg.level.grid.extent_m
    for p in poses:
        for pt in (p.cam_xy, p.target_xy):
            margin = min(pt[0] - ox, (ox + extent) - pt[0], pt[1] - oy, (oy + extent) - pt[1])
            assert margin >= 400.0, f"{p.pose_id} point {pt} margin {margin:.1f} m < 400 m"


def _write_synthetic_level(
    lvl_dir: Path,
    *,
    p1_positions: list[tuple[str, float, float]],
    unsupported_schemes: list[dict[str, Any]],
    woody_trees: list[tuple[float, float]],
    ferns: list[tuple[float, float]],
    fences_count: int,
    road_records: list[dict[str, Any]],
    terrain_origin: tuple[float, float] | None = None,
    terrain_size: int = 128,
    terrain_sq: float = 1.0,
) -> None:
    road_props = lvl_dir / "main" / "MissionGroup" / "level_objects" / "road_props" / "items.level.json"
    road_props.parent.mkdir(parents=True, exist_ok=True)
    prop_lines = [
        json.dumps(
            {
                "class": "TSStatic",
                "name": name,
                "shapeName": "/levels/test/art/shapes/signals/p1_post.dae",
                "position": [x, y, 120.0],
            }
        )
        for name, x, y in p1_positions
    ]
    prop_lines.append(
        json.dumps(
            {
                "class": "TSStatic",
                "name": "sig_vehicle_1",
                "shapeName": "/levels/test/art/shapes/signals/t1_cantilever.dae",
                "position": [1000.0, 700.0, 120.0],
            }
        )
    )
    road_props.write_text("\n".join(prop_lines) + "\n", encoding="utf-8")

    road_net = lvl_dir / "main" / "MissionGroup" / "level_objects" / "road_network" / "items.level.json"
    road_net.parent.mkdir(parents=True, exist_ok=True)
    road_net.write_text("\n".join(json.dumps(r) for r in road_records) + "\n", encoding="utf-8")

    if terrain_origin is not None:
        ter_items = lvl_dir / "main" / "MissionGroup" / "level_objects" / "terrain" / "items.level.json"
        ter_items.parent.mkdir(parents=True, exist_ok=True)
        ter_items.write_text(
            json.dumps(
                {
                    "class": "TerrainBlock",
                    "name": "theTerrain",
                    "position": [terrain_origin[0], terrain_origin[1], 0.0],
                    "squareSize": terrain_sq,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (lvl_dir / "theTerrain.terrain.json").write_text(
            json.dumps({"size": terrain_size, "squareSize": terrain_sq}),
            encoding="utf-8",
        )

    ti_path = lvl_dir / "signals" / "traffic_interface.json"
    ti_path.parent.mkdir(parents=True, exist_ok=True)
    ti_path.write_text(json.dumps({"unsupportedSchemes": unsupported_schemes}), encoding="utf-8")

    forest_dir = lvl_dir / "forest"
    forest_dir.mkdir(parents=True, exist_ok=True)
    (forest_dir / "tree_aspen_forest_a.forest4.json").write_text(
        "\n".join(json.dumps({"pos": [x, y, 120.0], "type": "tree_aspen_forest_a"}) for x, y in woody_trees) + "\n",
        encoding="utf-8",
    )
    if ferns:
        (forest_dir / "lush_ferns_01_a.forest4.json").write_text(
            "\n".join(json.dumps({"pos": [x, y, 120.0], "type": "lush_ferns_01_a"}) for x, y in ferns) + "\n",
            encoding="utf-8",
        )

    (lvl_dir / "urban_interface.json").write_text(
        json.dumps(
            {
                "reservationSummary": {"fence": fences_count},
                "reservedSlots": [{"kind": "fence", "x": 100.0, "y": 100.0} for _ in range(min(fences_count, 5))],
            }
        ),
        encoding="utf-8",
    )


def test_audit_deployed_level_defects_failing_and_passing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        qa_uc.audit_deployed_level_defects(tmp_path / "does_not_exist")

    # 1. Defective level: 1 bad P.1 cluster of 3 (plus a clean pair of 2), 2 unsupported schemes,
    #    low woody density (ferns must not inflate it), surface bias 0.00105 (< 0.012)
    bad_dir = tmp_path / "bad_level"
    _write_synthetic_level(
        bad_dir,
        p1_positions=[
            ("ped_a1", 100.0, 100.0),
            ("ped_a2", 104.0, 100.0),
            ("ped_a3", 106.0, 102.0),
            ("ped_ok1", 500.0, 500.0),
            ("ped_ok2", 508.0, 500.0),
        ],
        unsupported_schemes=[{"reason": "shared_arrow"}, {"reason": "ped_conflict"}],
        woody_trees=[(10.0, 10.0), (20.0, 20.0)],
        ferns=[(30.0, 30.0)] * 500,
        fences_count=42,
        road_records=[
            {"class": "DecalRoad", "name": "way1", "material": "road_asphalt_2lane", "decalBias": 0.00105, "renderPriority": 13},
            {"class": "DecalRoad", "name": "way1_edge_left", "material": "m_road_asphalt_edge_grass", "decalBias": 0.0008, "renderPriority": 25},
            {"class": "DecalRoad", "name": "way1_line", "material": "m_line_white", "decalBias": 0.005, "renderPriority": 1},
            {"class": "DecalRoad", "name": "way_ai", "material": "road_invisible", "decalBias": 0.0005, "renderPriority": 26},
        ],
    )
    bad_res = qa_uc.audit_deployed_level_defects(bad_dir)
    assert bad_res["p1_clusters_gt2_within_10m"] == 1
    assert bad_res["p1_total_count"] == 5
    assert bad_res["unsupported_signal_schemes"] == 2
    assert bad_res["core_ivanovo_woody_trees"] == 2
    assert bad_res["core_ivanovo_trees_per_ha"] < 1.0
    assert bad_res["osm_fences_count"] == 42
    assert bad_res["min_surface_decal_bias"] == pytest.approx(0.00105)
    assert bad_res["all_passed"] is False
    assert bad_res["checks"] == {
        "p1_clusters_gt2_within_10m_zero": False,
        "unsupported_signal_schemes_zero": False,
        "core_ivanovo_trees_per_ha_ge_30": False,
        "min_surface_decal_bias_ge_0_012": False,
    }

    # 2. Clean level: 0 P.1 clusters, 0 unsupported schemes, >= 30 woody trees/ha inside
    #    127x127m terrain tile (~1.61 ha -> 60 trees ~= 37.2/ha), surface bias >= 0.015
    good_dir = tmp_path / "good_level"
    _write_synthetic_level(
        good_dir,
        p1_positions=[
            ("ped_1", 10.0, 10.0),
            ("ped_2", 18.0, 10.0),
            ("ped_3", 80.0, 80.0),
            ("ped_4", 88.0, 80.0),
        ],
        unsupported_schemes=[],
        woody_trees=[(5.0 + (i % 10) * 10.0, 5.0 + (i // 10) * 15.0) for i in range(60)],
        ferns=[],
        fences_count=185,
        road_records=[
            {"class": "DecalRoad", "name": "way10", "material": "road_asphalt_2lane", "decalBias": 0.018, "renderPriority": 13},
            {"class": "DecalRoad", "name": "way11", "material": "m_dirt_road", "decalBias": 0.015, "renderPriority": 20},
            {"class": "DecalRoad", "name": "way_bridge", "material": "road_asphalt_2lane", "decalBias": 0.008, "overObjects": True, "renderPriority": 13},
            {"class": "DecalRoad", "name": "way10_edge_right", "material": "m_road_asphalt_edge_grass", "decalBias": 0.0008, "renderPriority": 25},
            {"class": "DecalRoad", "name": "way10_arrow", "material": "m_marking_arrow_right", "decalBias": 0.025, "renderPriority": 3},
        ],
        terrain_origin=(0.0, 0.0),
        terrain_size=128,
        terrain_sq=1.0,
    )
    good_res = qa_uc.audit_deployed_level_defects(good_dir)
    assert good_res["p1_clusters_gt2_within_10m"] == 0
    assert good_res["unsupported_signal_schemes"] == 0
    assert good_res["core_ivanovo_trees_per_ha"] >= 30.0
    assert good_res["osm_fences_count"] == 185
    assert good_res["min_surface_decal_bias"] == pytest.approx(0.015)
    assert good_res["surface_decal_roads_count"] == 2
    assert good_res["min_bridge_surface_decal_bias"] == pytest.approx(0.008)
    assert good_res["bridge_surface_decal_roads_count"] == 1
    assert good_res["all_passed"] is True


def test_is_surface_decal_road_skips_over_objects_bridges() -> None:
    bridge_road = {
        "class": "DecalRoad",
        "name": "way464659359_0",
        "material": "road_asphalt_2lane",
        "overObjects": True,
        "decalBias": 0.008,
        "renderPriority": 13,
    }
    ground_road = {
        "class": "DecalRoad",
        "name": "way1217995058",
        "material": "road_asphalt_2lane",
        "overObjects": False,
        "decalBias": 0.022,
        "renderPriority": 13,
    }
    assert qa_uc._is_surface_decal_road(bridge_road) is False
    assert qa_uc._is_surface_decal_road(bridge_road, include_bridges=True) is True
    assert qa_uc._is_surface_decal_road(ground_road) is True


def test_run_visual_defect_audit_and_cli_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    # CLI flag checks for both ivanovo_city_slice and ivanovo_shuya_v2
    parser = qa_uc.build_arg_parser()
    args_slice = parser.parse_args(["--visual-defect-audit", "--level", "ivanovo_city_slice"])
    assert args_slice.visual_defect_audit is True
    assert args_slice.level == "ivanovo_city_slice"
    args_v2 = parser.parse_args(["--visual-defect-audit", "--level", "ivanovo_shuya_v2"])
    assert args_v2.visual_defect_audit is True
    assert args_v2.level == "ivanovo_shuya_v2"
    args_mode = parser.parse_args(["--mode", "visual-defect-audit", "--level", "ivanovo_city_slice"])
    assert args_mode.mode == "visual-defect-audit"
    with pytest.raises(SystemExit):
        qa_uc.main(["--level", "ivanovo_city_slice"])

    # Synthetic deployed ivanovo_city_slice directory
    user_dir = tmp_path / "beamng_user"
    lvl_dir = user_dir / "levels" / "ivanovo_city_slice"
    _write_synthetic_level(
        lvl_dir,
        p1_positions=[("ped_1", 1012.5, 706.2), ("ped_2", 1012.5, 686.7)],
        unsupported_schemes=[],
        woody_trees=[(10.0 + (i % 10) * 10.0, 10.0 + (i // 10) * 15.0) for i in range(60)],
        ferns=[],
        fences_count=231,
        road_records=[
            {"class": "DecalRoad", "name": "way_main", "material": "road_asphalt_2lane", "decalBias": 0.016, "renderPriority": 13},
        ],
        terrain_origin=(0.0, 0.0),
        terrain_size=128,
        terrain_sq=1.0,
    )

    # Offline-only CLI mode executes end-to-end without Host Bridge
    offline_out = tmp_path / "offline_audit.json"
    rc = qa_uc.main(
        [
            "--visual-defect-audit",
            "--offline-only",
            "--level",
            "ivanovo_city_slice",
            "--user-dir",
            str(user_dir),
            "--out",
            str(offline_out),
        ]
    )
    assert rc == 0
    offline_doc = json.loads(offline_out.read_text(encoding="utf-8"))
    assert offline_doc["level_id"] == "ivanovo_city_slice"
    assert offline_doc["offline_defect_audit"]["all_passed"] is True

    # Full live audit run with mocked MCP and real tiny PNG frames -> 12 JPEGs + 3x4 1080p montage
    monkeypatch.setattr(qa_uc.time, "sleep", lambda _s: None)
    monkeypatch.setattr(qa_uc, "_resolve_git_commit", lambda: "abc1234")
    monkeypatch.setattr(qa_uc, "inspect_settings", lambda _u: {"GraphicDisplayResolutions": "1920 1080"})
    monkeypatch.setattr(qa_uc, "_query_surface_z", lambda _m, _x, _y, fb: fb)
    monkeypatch.setattr(qa_uc, "look_at", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_uc, "sample_live_telemetry", lambda _m, _t0: {"fps_inst": 96.4, "draw_calls": 1420})

    shot_counter = [0]

    def _fake_snap(_mcp: Any, out_dir: Path, fname: str, _summary: str) -> str:
        shot_counter[0] += 1
        p = out_dir / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (320, 180), ((shot_counter[0] * 19) % 255, 80, 140))
        img.save(p, format="PNG")
        return str(p)

    monkeypatch.setattr(qa_uc, "snap_screenshot", _fake_snap)

    class _DummyMcp:
        def call_tool(self, name: str, args: dict[str, Any] | None = None) -> str:
            return "{}"

    out_json = tmp_path / "visual_defect_audit_ivanovo_city_slice.json"
    swarm_dir = tmp_path / "swarm_shots"
    res = qa_uc.run_visual_defect_audit(
        _DummyMcp(),  # type: ignore[arg-type]
        level_id="ivanovo_city_slice",
        screenshot_dir=tmp_path / "shots",
        swarm_shot_dir=swarm_dir,
        user_dir=user_dir,
        out_path=out_json,
    )
    assert res["level_id"] == "ivanovo_city_slice"
    assert res["pose_count"] == 12
    assert res["height_m"] == pytest.approx(1.45)
    assert res["fov"] == pytest.approx(62.0)
    assert res["offline_defect_audit"]["all_passed"] is True
    assert res["offline_defect_audit"]["osm_fences_count"] == 231
    assert out_json.is_file()

    # Check all 12 individual JPEGs and the 3x4 1080p contact-sheet montage
    audit_dir = tmp_path / "shots" / "visual_defect_audit" / "ivanovo_city_slice"
    for pose in qa_uc.VISUAL_DEFECT_AUDIT_POSES:
        jpg = audit_dir / f"{pose.pose_id}.jpg"
        assert jpg.is_file(), f"Missing individual JPEG: {jpg}"
    sheet = audit_dir / "visual_defect_audit_sheet.jpg"
    assert sheet.is_file()
    with Image.open(sheet) as im:
        assert im.size == (1920, 1080)
    assert (swarm_dir / "ivanovo_city_slice_visual_defect_audit_sheet.jpg").is_file()
