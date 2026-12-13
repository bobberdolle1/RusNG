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
