"""Urban Corridor, Performance Ablation & Signal Obedience Live QA Harness.

Provides:
1. Controlled performance ablation on ``ivanovo_shuya_v2`` along ``urban_ivanovo``
   measuring BOTH first-entry (0..10 s) and steady-state (12..32 s) windows
   across Condition A (baseline), B (``core_trafficSignals.setActive(false)``),
   C (``signals.json`` temporarily moved aside + cold reload, always restored in
   ``finally:``), and D (``urban_dressing`` / ``road_props`` Lua visibility toggles).
2. True Urban Stock Reference on ``west_coast_usa`` (Belasco downtown/residential/
   service station) with matching 1080p Ultra DLSS settings and first-entry vs
   steady-state telemetry + memory counters.
3. Locked BEFORE / AFTER pose capture (``docs/benchmarks/urban_corridor_poses.json``)
   for Shuya sidewalk, Golden Sector sidewalk, AZS «Опти», Bus Stop «Кинотеатр
   Современник», Apartment Courtyard, and ``p9_ivanovo_junction``.
4. Continuous ~2.5 km driver-eye AI corridor drive across Ivanovo
   (Pl. Revolyutsii -> ul. 8 Marta -> p9_ivanovo_junction -> AZS ->
   Sheremetevsky Pr / Sovremennik -> Pl. Lenina) with sequential keyframes,
   independent ``reached_target`` and ``damage_sum``, and first-entry vs
   steady-state FPS.
5. Multi-junction (2-phase, 3-phase, 4/5-phase) full signal-cycle recorder +
   active AI red-vs-green obedience test.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import shutil
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for _p in (SCRIPTS_DIR, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from beamng_host_bridge import BeamNgBridgeClient  # noqa: E402
from benchmark_level import (  # noqa: E402
    DEFAULT_BEAMNG_EXE,
    DEFAULT_MCP_URL,
    DEFAULT_USER_DIR,
    BeamNgMcpClient,
    inspect_settings,
    query_nvidia_smi,
)
from qa_arch_benchmark import (  # noqa: E402
    _query_surface_z,
    stop_frame_dt_recorder_with_histogram,
)
from qa_road_system import (  # noqa: E402
    _evaluate_signal_frame_conflict,
    _resolve_git_commit,
    _resolve_level_paths,
    _resolve_level_seed,
    build_shot_metadata,
    ensure_safe_output_path,
    poll_traffic_signals_state,
    set_beamng_time_of_day,
)
from qa_scaling_experiment import (  # noqa: E402
    _place_vehicle,
    _start_frame_dt_recorder,
    anonymize_obj,
    classify_beamng_log,
    get_beamng_memory_stats,
    look_at,
    sample_live_telemetry,
    snap_screenshot,
    summarize_samples,
)

DEFAULT_SWARM_SHOT_DIR = (
    Path.home() / ".gemini" / "antigravity" / "brain" / "e20b0168-e04e-40f1-872c-b228cf756db6"
)
DEFAULT_TMP_QA_DIR = REPO_ROOT / ".tmp_qa"

URBAN_IVANOVO_START = (-20.48, 18.81, 113.13)
URBAN_IVANOVO_TARGET = (2293.2, -3063.5, 127.5)
URBAN_IVANOVO_SPEED_MS = 13.9


@dataclass(frozen=True, slots=True)
class LockedCorridorPose:
    """Locked before/after comparison pose."""

    pose_id: str
    level_id: str
    label: str
    cam_xy: tuple[float, float]
    cam_z_offset: float
    target_xy: tuple[float, float]
    target_z_offset: float
    fov: float = 62.0
    heading_deg: float = 0.0
    z_hint: float = 115.0
    match_note: str = ""


LOCKED_CORRIDOR_POSES: list[LockedCorridorPose] = [
    LockedCorridorPose(
        pose_id="shuya_sidewalk",
        level_id="ivanovo_shuya_v2",
        label="Shuya Left Sidewalk (v2_p9_shuya_historic_driver_eye_fwd match)",
        cam_xy=(24790.55, -16243.19),
        cam_z_offset=1.35,
        target_xy=(24799.83, -16287.22),
        target_z_offset=1.45,
        fov=62.0,
        heading_deg=281.9,
        z_hint=106.8,
        match_note="Matches v2_p9_shuya_historic_driver_eye_fwd",
    ),
    LockedCorridorPose(
        pose_id="gs_sidewalk",
        level_id="ivanovo_golden_sector",
        label="Golden Sector South Sidewalk (gs_sidewalk match)",
        cam_xy=(8350.0, -8472.0),
        cam_z_offset=1.65,
        target_xy=(8320.0, -8452.0),
        target_z_offset=0.90,
        fov=64.0,
        heading_deg=146.31,
        z_hint=109.0,
        match_note="Matches gs_sidewalk",
    ),
    LockedCorridorPose(
        pose_id="ivanovo_azs",
        level_id="ivanovo_shuya_v2",
        label="AZS Opti (1192.7, 638.8) approached from ul. 8 Marta",
        cam_xy=(1164.0, 668.0),
        cam_z_offset=1.55,
        target_xy=(1192.7, 638.8),
        target_z_offset=1.50,
        fov=62.0,
        heading_deg=314.5,
        z_hint=114.5,
        match_note="OSM way1212131235 approach from way491285852 / ul. 8 Marta",
    ),
    LockedCorridorPose(
        pose_id="ivanovo_bus_stop",
        level_id="ivanovo_shuya_v2",
        label="Bus Stop Kinoteatr Sovremennik (978.5, 884.7)",
        cam_xy=(974.5, 914.5),
        cam_z_offset=1.65,
        target_xy=(981.0, 882.0),
        target_z_offset=1.40,
        fov=62.0,
        heading_deg=281.3,
        z_hint=125.0,
        match_note="Sheremetevsky Pr bus_1157456847 & crosswalk approach",
    ),
    LockedCorridorPose(
        pose_id="ivanovo_courtyard",
        level_id="ivanovo_shuya_v2",
        label="Apartment Courtyard Sheremetevsky Pr 72 / 72A",
        cam_xy=(1011.0, 867.0),
        cam_z_offset=1.65,
        target_xy=(1052.0, 912.0),
        target_z_offset=2.20,
        fov=64.0,
        heading_deg=47.7,
        z_hint=125.0,
        match_note="Street-to-courtyard entrance off way488311970 along way249652409/way119677816",
    ),
    LockedCorridorPose(
        pose_id="ivanovo_junction",
        level_id="ivanovo_shuya_v2",
        label="p9_ivanovo_junction (1041.3, 696.6) ul. 8 Marta approach",
        cam_xy=(1005.0, 696.4),
        cam_z_offset=1.65,
        target_xy=(1045.0, 696.6),
        target_z_offset=1.50,
        fov=62.0,
        heading_deg=0.3,
        z_hint=118.0,
        match_note="Eastbound ul. 8 Marta approach to Sheremetevsky Pr / Sokovsky bridge",
    ),
]

URBAN_CORRIDOR_WAYPOINTS: list[dict[str, Any]] = [
    {"id": "textil_east", "label": "Pr. Tekstilshchikov eastbound entry", "xy": (819.30, -587.10), "z_hint": 124.9, "speed_ms": 11.0},
    {"id": "textil_west", "label": "Pr. Tekstilshchikov westbound", "xy": (522.40, -448.10), "z_hint": 124.2, "speed_ms": 11.0, "radius_m": 35.0},
    {"id": "kukonkovy_loop_n", "label": "Kukonkovy interchange north", "xy": (395.90, -400.50), "z_hint": 120.0, "speed_ms": 6.5, "radius_m": 28.0},
    {"id": "kukonkovy_entry", "label": "Kukonkovy ramp entry", "xy": (375.10, -422.10), "z_hint": 120.6, "speed_ms": 7.0, "radius_m": 20.0},
    {"id": "kukonkovy_exit", "label": "Kukonkovy ramp exit onto Pr. Lenina", "xy": (287.10, -451.40), "z_hint": 123.2, "speed_ms": 7.0, "radius_m": 18.0},
    {"id": "pr_lenina_sw_mid", "label": "Pr. Lenina southwest", "xy": (165.50, -309.30), "z_hint": 125.7, "speed_ms": 10.5, "radius_m": 30.0},
    {"id": "pr_lenina_south", "label": "Pr. Lenina south", "xy": (30.00, -172.20), "z_hint": 123.5, "speed_ms": 10.5, "radius_m": 30.0},
    {"id": "pr_lenina_entry", "label": "Pr. Lenina south approach", "xy": (-15.60, -55.10), "z_hint": 116.8, "speed_ms": 10.0, "radius_m": 28.0},
    {"id": "pl_revolyutsii", "label": "Pl. Revolyutsii northbound", "xy": (-10.09, 18.14), "z_hint": 112.9, "speed_ms": 9.5, "radius_m": 28.0},
    {"id": "pr_lenina_mid", "label": "Pr. Lenina northbound", "xy": (-24.10, 523.40), "z_hint": 119.6, "speed_ms": 10.5, "radius_m": 30.0},
    {"id": "ul_8_marta_corner", "label": "Pr. Lenina / ul. 8 Marta corner", "xy": (-45.85, 682.09), "z_hint": 124.7, "speed_ms": 5.0, "radius_m": 20.0},
    {"id": "ul_8_marta_turn", "label": "ul. 8 Marta eastbound entry", "xy": (35.20, 689.90), "z_hint": 128.9, "speed_ms": 6.5, "radius_m": 32.0},
    {"id": "ul_8_marta_west", "label": "ul. 8 Marta arterial", "xy": (378.10, 726.70), "z_hint": 126.2, "speed_ms": 8.5, "radius_m": 25.0},
    {"id": "gromoboya_mid", "label": "ul. Gromoboya northbound", "xy": (348.60, 1037.10), "z_hint": 131.4, "speed_ms": 10.0, "radius_m": 28.0},
    {"id": "gromoboya_north_turn", "label": "ul. Gromoboya / Zhideleva corner", "xy": (334.00, 1185.00), "z_hint": 132.4, "speed_ms": 6.0, "radius_m": 25.0},
    {"id": "zhideleva_corner", "label": "ul. Zhideleva intersection", "xy": (353.51, 1241.39), "z_hint": 130.0, "speed_ms": 6.5, "radius_m": 25.0},
]


def _summarize_window_metrics(
    samples: list[dict[str, Any]],
    frame_dt_stats: dict[str, Any],
) -> dict[str, Any]:
    """Combine 1 Hz telemetry samples + exact ``dtReal`` stats including DXGI & NV VRAM."""
    summary = summarize_samples(samples)
    dxgi_vals = [
        float(s["vram_usage"]) / (1024.0 * 1024.0)
        for s in samples
        if isinstance(s.get("vram_usage"), (int, float)) and float(s["vram_usage"]) > 0.0
    ]
    if dxgi_vals:
        summary["dxgi_vram_peak_mib"] = round(max(dxgi_vals), 1)
        summary["dxgi_vram_avg_mib"] = round(statistics.mean(dxgi_vals), 1)
    summary["nvidia_smi_vram_peak_mib"] = summary.get("vram_peak_mib")
    summary["nvidia_smi_vram_avg_mib"] = summary.get("vram_avg_mib")
    summary["proc_working_set_peak_mib"] = summary.get("proc_ram_peak_mib")
    summary["proc_private_mib_peak"] = summary.get("proc_private_peak_mib")
    summary["fps_avg_dt"] = frame_dt_stats.get("fps_avg_exact")
    summary["fps_1pct_low_dt"] = frame_dt_stats.get("fps_1pct_low_exact")
    summary["hitches_gt_33ms"] = frame_dt_stats.get("hitches_gt_33ms")
    summary["frame_dt_stats"] = frame_dt_stats
    return summary


def _collect_timed_window(
    mcp: BeamNgMcpClient,
    *,
    duration_s: float,
    t0: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Record per-frame ``dtReal`` and ~1 Hz telemetry for ``duration_s`` seconds."""
    samples: list[dict[str, Any]] = []
    _start_frame_dt_recorder(mcp)
    end_t = time.perf_counter() + float(duration_s)
    while time.perf_counter() < end_t:
        ts = time.perf_counter()
        samples.append(sample_live_telemetry(mcp, t0))
        elapsed = time.perf_counter() - ts
        rem = end_t - time.perf_counter()
        sleep_s = min(max(0.0, 1.0 - elapsed), max(0.0, rem))
        if sleep_s > 0.02:
            time.sleep(sleep_s)
    dt_stats = stop_frame_dt_recorder_with_histogram(mcp)
    return samples, dt_stats


def _place_vehicle_facing(
    mcp: BeamNgMcpClient,
    pos: tuple[float, float, float],
    dir_xy: tuple[float, float],
) -> None:
    """Place player vehicle on surface at ``pos`` and verify ``getDirectionVector()`` matches ``dir_xy``."""
    lua_place = f"""
    local d = castRayStatic(vec3({pos[0]}, {pos[1]}, 500), vec3(0, 0, -1), 600)
    local z = (d and d > 0) and (500 - d + 0.45) or {float(pos[2]) + 0.5}
    local v = be:getPlayerVehicle(0)
    if v then
        local dir = vec3({dir_xy[0]}, {dir_xy[1]}, 0):normalized()
        local q = quatFromDir(dir, vec3(0,0,1))
        v:setPosRot({pos[0]}, {pos[1]}, z, q.x, q.y, q.z, q.w)
        v:resetBrokenFlexMesh()
    end
    return "ok"
    """
    lua_verify = f"""
    local v = be:getPlayerVehicle(0)
    if v then
        local dir = vec3({dir_xy[0]}, {dir_xy[1]}, 0):normalized()
        local fwd = v:getDirectionVector()
        if fwd and (fwd.x * dir.x + fwd.y * dir.y) < 0 then
            local p = v:getPosition()
            local q2 = quatFromDir(vec3(-dir.x, -dir.y, 0), vec3(0,0,1))
            v:setPosRot(p.x, p.y, p.z, q2.x, q2.y, q2.z, q2.w)
            v:resetBrokenFlexMesh()
            return "flipped"
        end
    end
    return "aligned"
    """
    mcp.call_tool("run_lua", {"code": lua_place})
    time.sleep(0.25)
    mcp.call_tool("run_lua", {"code": lua_verify})
    time.sleep(0.65)


def _start_ablation_drive(
    mcp: BeamNgMcpClient,
    *,
    start: tuple[float, float, float],
    target: tuple[float, float, float],
    speed_ms: float,
) -> None:
    """Place vehicle at ``start`` facing ``target`` and immediately engage AI drive."""
    _place_vehicle_facing(mcp, start, (target[0] - start[0], target[1] - start[1]))
    with contextlib.suppress(Exception):
        mcp.call_tool("set_camera", {"name": "chase"})
        time.sleep(0.2)
    mcp.call_tool(
        "drive_to",
        {"pos": {"x": target[0], "y": target[1], "z": target[2]}, "speed": speed_ms, "aggression": 0.45},
    )
    with contextlib.suppress(Exception):
        mcp.call_tool(
            "run_lua",
            {
                "code": (
                    f"local v=be:getPlayerVehicle(0); "
                    f"if v then v:queueLuaCommand(\"ai.setSpeedMode('limit'); ai.setSpeed({float(speed_ms)})\") end"
                )
            },
        )


def measure_first_entry_and_steady_drive(
    mcp: BeamNgMcpClient,
    *,
    label: str,
    start: tuple[float, float, float],
    target: tuple[float, float, float],
    speed_ms: float,
    t0: float,
    first_entry_s: float = 10.0,
    warmup_gap_s: float = 2.0,
    steady_s: float = 20.0,
) -> dict[str, Any]:
    """Measure first-entry (0..10 s) AND steady-state (12..32 s) windows on a drive."""
    _start_ablation_drive(mcp, start=start, target=target, speed_ms=speed_ms)
    fe_samples, fe_dt = _collect_timed_window(mcp, duration_s=first_entry_s, t0=t0)
    if warmup_gap_s > 0.0:
        time.sleep(float(warmup_gap_s))
    ss_samples, ss_dt = _collect_timed_window(mcp, duration_s=steady_s, t0=t0)
    with contextlib.suppress(Exception):
        mcp.call_tool("set_ai", {"mode": "disabled"})

    return {
        "condition": label,
        "route": {"start": list(start), "target": list(target), "speed_ms": float(speed_ms)},
        "first_entry_0_10s": _summarize_window_metrics(fe_samples, fe_dt),
        "steady_state_12_32s": _summarize_window_metrics(ss_samples, ss_dt),
    }


def _set_signals_active_lua(mcp: BeamNgMcpClient, active: bool) -> dict[str, Any]:
    flag = "true" if active else "false"
    lua = f"""
    local res = {{has_module = false, requested = {flag}, active = nil, controller_count = 0, instance_count = 0}}
    pcall(function()
        if core_trafficSignals then
            res.has_module = true
            if core_trafficSignals.setActive then
                core_trafficSignals.setActive({flag})
            end
            if core_trafficSignals.getData then
                local d = core_trafficSignals.getData()
                if d then
                    res.active = d.active
                    if d.controllers then for _ in pairs(d.controllers) do res.controller_count = res.controller_count + 1 end end
                    if d.instances then res.instance_count = #d.instances end
                end
            end
        end
    end)
    return jsonEncode(res)
    """
    raw = mcp.call_tool("run_lua", {"code": lua})
    return json.loads(raw) if raw else {}


def _set_group_hidden_lua(mcp: BeamNgMcpClient, group_name: str, hidden: bool) -> dict[str, Any]:
    flag = "true" if hidden else "false"
    lua = f"""
    local grp = scenetree.findObject({json.dumps(group_name)})
    local count = 0
    local found = grp ~= nil
    if grp and grp.getObjects then
        for _, oid in ipairs(grp:getObjects()) do
            local obj = scenetree.findObjectById(tonumber(oid))
            if obj then
                if obj.setHidden then obj:setHidden({flag}) end
                obj.hidden = {flag}
                count = count + 1
            end
        end
    end
    return jsonEncode({{group = {json.dumps(group_name)}, found = found, toggled_objects = count, hidden = {flag}}})
    """
    raw = mcp.call_tool("run_lua", {"code": lua})
    return json.loads(raw) if raw else {}


def _restart_and_connect(
    bridge: BeamNgBridgeClient,
    *,
    level_id: str,
    vehicle: str,
    clear_cache: bool,
    load_timeout: float,
    mcp_url: str,
    settle_s: float = 3.0,
) -> tuple[BeamNgMcpClient, float]:
    rst = bridge.post(
        "/beamng/restart",
        {
            "level_id": level_id,
            "vehicle": vehicle,
            "install": False,
            "clear_cache": clear_cache,
            "wait_ready": True,
            "timeout_s": load_timeout,
        },
        timeout=load_timeout + 45.0,
    )
    start_res = rst.get("start") or {}
    wall_ready_s = float(start_res.get("world_ready_s") or start_res.get("wall_ready_s") or 0.0)
    eff_url = str(start_res.get("mcp_url") or mcp_url)
    mcp = BeamNgMcpClient(url=eff_url, timeout=15.0)
    if not mcp.initialize():
        raise RuntimeError(f"Failed to connect to BeamNG MCP at {eff_url}")
    if settle_s > 0.0:
        time.sleep(settle_s)
    with contextlib.suppress(Exception):
        mcp.call_tool("set_ui_state", {"route": "play"})
        mcp.call_tool("toggle_ui", {"show": False})
        time.sleep(0.3)
    return mcp, wall_ready_s


def run_perf_ablation(
    bridge: BeamNgBridgeClient,
    *,
    level_id: str = "ivanovo_shuya_v2",
    user_dir: Path = DEFAULT_USER_DIR,
    beamng_exe: Path = DEFAULT_BEAMNG_EXE,
    mcp_url: str = DEFAULT_MCP_URL,
    vehicle: str = "etk800",
    load_timeout: float = 300.0,
    time_of_day: float = 0.24,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run controlled ablation A / B / C / D on deployed ``ivanovo_shuya_v2``."""
    t0 = time.perf_counter()
    eff_commit = _resolve_git_commit()
    settings_info = inspect_settings(user_dir)
    conditions: dict[str, Any] = {}

    # Condition A: Cold baseline (signals active)
    mcp, wall_a = _restart_and_connect(
        bridge,
        level_id=level_id,
        vehicle=vehicle,
        clear_cache=True,
        load_timeout=load_timeout,
        mcp_url=mcp_url,
        settle_s=4.0,
    )
    set_beamng_time_of_day(mcp, time_of_day, play=False)
    sig_a_state = _set_signals_active_lua(mcp, True)
    cond_a = measure_first_entry_and_steady_drive(
        mcp,
        label="A_baseline_signals_active",
        start=URBAN_IVANOVO_START,
        target=URBAN_IVANOVO_TARGET,
        speed_ms=URBAN_IVANOVO_SPEED_MS,
        t0=t0,
    )
    cond_a["wall_load_to_ready_s"] = wall_a
    cond_a["signals_state"] = sig_a_state
    conditions["A_baseline"] = cond_a

    # Teleport far away briefly before Condition B so streaming/entry transition resets fairly
    with contextlib.suppress(Exception):
        _place_vehicle(mcp, (24790.55, -16243.19, 106.8), (1.0, 0.0))
        time.sleep(3.0)

    # Condition B: core_trafficSignals.setActive(false)
    sig_b_state = _set_signals_active_lua(mcp, False)
    cond_b = measure_first_entry_and_steady_drive(
        mcp,
        label="B_signals_lua_disabled",
        start=URBAN_IVANOVO_START,
        target=URBAN_IVANOVO_TARGET,
        speed_ms=URBAN_IVANOVO_SPEED_MS,
        t0=t0,
    )
    cond_b["wall_load_to_ready_s"] = None
    cond_b["signals_state"] = sig_b_state
    conditions["B_signals_lua_disabled"] = cond_b

    # Condition A_warm: Re-enable signals in the SAME warm session for apples-to-apples A_warm vs B
    with contextlib.suppress(Exception):
        _place_vehicle(mcp, (24790.55, -16243.19, 106.8), (1.0, 0.0))
        time.sleep(2.5)
    sig_aw_state = _set_signals_active_lua(mcp, True)
    cond_aw = measure_first_entry_and_steady_drive(
        mcp,
        label="A_warm_signals_active",
        start=URBAN_IVANOVO_START,
        target=URBAN_IVANOVO_TARGET,
        speed_ms=URBAN_IVANOVO_SPEED_MS,
        t0=t0,
    )
    cond_aw["wall_load_to_ready_s"] = None
    cond_aw["signals_state"] = sig_aw_state
    conditions["A_warm"] = cond_aw

    # Condition D1: Hide urban_dressing (with signals active to compare vs A)
    _set_signals_active_lua(mcp, True)
    with contextlib.suppress(Exception):
        _place_vehicle(mcp, (24790.55, -16243.19, 106.8), (1.0, 0.0))
        time.sleep(2.5)
    tog_ud_on = _set_group_hidden_lua(mcp, "urban_dressing", True)
    cond_d1 = measure_first_entry_and_steady_drive(
        mcp,
        label="D1_hide_urban_dressing_signals_on",
        start=URBAN_IVANOVO_START,
        target=URBAN_IVANOVO_TARGET,
        speed_ms=URBAN_IVANOVO_SPEED_MS,
        t0=t0,
    )
    _set_group_hidden_lua(mcp, "urban_dressing", False)
    cond_d1["visibility_toggle"] = tog_ud_on
    conditions["D1_hide_urban_dressing"] = cond_d1

    # Condition D2: Hide road_props (with signals active)
    with contextlib.suppress(Exception):
        _place_vehicle(mcp, (24790.55, -16243.19, 106.8), (1.0, 0.0))
        time.sleep(2.5)
    tog_rp_on = _set_group_hidden_lua(mcp, "road_props", True)
    cond_d2 = measure_first_entry_and_steady_drive(
        mcp,
        label="D2_hide_road_props_signals_on",
        start=URBAN_IVANOVO_START,
        target=URBAN_IVANOVO_TARGET,
        speed_ms=URBAN_IVANOVO_SPEED_MS,
        t0=t0,
    )
    _set_group_hidden_lua(mcp, "road_props", False)
    cond_d2["visibility_toggle"] = tog_rp_on
    conditions["D2_hide_road_props"] = cond_d2

    # Condition D3: Hide BOTH urban_dressing + road_props + signals disabled
    with contextlib.suppress(Exception):
        _place_vehicle(mcp, (24790.55, -16243.19, 106.8), (1.0, 0.0))
        time.sleep(2.5)
    sig_d3_state = _set_signals_active_lua(mcp, False)
    tog_ud_d3 = _set_group_hidden_lua(mcp, "urban_dressing", True)
    tog_rp_d3 = _set_group_hidden_lua(mcp, "road_props", True)
    cond_d3 = measure_first_entry_and_steady_drive(
        mcp,
        label="D3_hide_urban_dressing_and_road_props_signals_off",
        start=URBAN_IVANOVO_START,
        target=URBAN_IVANOVO_TARGET,
        speed_ms=URBAN_IVANOVO_SPEED_MS,
        t0=t0,
    )
    _set_group_hidden_lua(mcp, "urban_dressing", False)
    _set_group_hidden_lua(mcp, "road_props", False)
    _set_signals_active_lua(mcp, True)
    cond_d3["signals_state"] = sig_d3_state
    cond_d3["visibility_toggles"] = [tog_ud_d3, tog_rp_d3]
    conditions["D3_hide_both_signals_off"] = cond_d3

    # Condition C: Temporarily move signals.json aside & cold reload, ALWAYS restore in finally!
    signals_json = user_dir / "levels" / level_id / "signals.json"
    backup_json = user_dir / "levels" / level_id / "signals.json.ablation_bak"
    moved_aside = False
    try:
        bridge.post("/beamng/stop", timeout=25.0)
        time.sleep(1.5)
        if backup_json.exists() and not signals_json.exists():
            shutil.move(str(backup_json), str(signals_json))
        if signals_json.is_file():
            shutil.move(str(signals_json), str(backup_json))
            moved_aside = True
        mcp_c, wall_c = _restart_and_connect(
            bridge,
            level_id=level_id,
            vehicle=vehicle,
            clear_cache=True,
            load_timeout=load_timeout,
            mcp_url=mcp_url,
            settle_s=4.0,
        )
        set_beamng_time_of_day(mcp_c, time_of_day, play=False)
        sig_c_state = _set_signals_active_lua(mcp_c, True)
        cond_c = measure_first_entry_and_steady_drive(
            mcp_c,
            label="C_no_signals_json_cold_reload",
            start=URBAN_IVANOVO_START,
            target=URBAN_IVANOVO_TARGET,
            speed_ms=URBAN_IVANOVO_SPEED_MS,
            t0=t0,
        )
        cond_c["wall_load_to_ready_s"] = wall_c
        cond_c["signals_state"] = sig_c_state
        cond_c["signals_json_moved_aside"] = moved_aside
        conditions["C_no_signals_json_cold"] = cond_c
    finally:
        with contextlib.suppress(Exception):
            bridge.post("/beamng/stop", timeout=25.0)
            time.sleep(1.5)
        if backup_json.is_file():
            if signals_json.exists():
                signals_json.unlink()
            shutil.move(str(backup_json), str(signals_json))

    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "level_id": level_id,
        "commit": eff_commit,
        "time_of_day": float(time_of_day),
        "route": {
            "name": "urban_ivanovo",
            "start": list(URBAN_IVANOVO_START),
            "target": list(URBAN_IVANOVO_TARGET),
            "speed_ms": URBAN_IVANOVO_SPEED_MS,
        },
        "settings": settings_info,
        "signals_json_restored": signals_json.is_file() and not backup_json.exists(),
        "conditions": conditions,
    }
    if out_path is not None:
        ensure_safe_output_path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(anonymize_obj(report, user_dir, beamng_exe), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return report


def append_warm_a_ablation(
    mcp: BeamNgMcpClient,
    *,
    ablation_json: Path,
    user_dir: Path = DEFAULT_USER_DIR,
    beamng_exe: Path = DEFAULT_BEAMNG_EXE,
    time_of_day: float = 0.24,
) -> dict[str, Any]:
    """Run warm ``A_warm`` (signals ON) & ``B_warm_recheck`` (signals OFF) in same warm session."""
    t0 = time.perf_counter()
    set_beamng_time_of_day(mcp, time_of_day, play=False)
    sig_aw = _set_signals_active_lua(mcp, True)
    cond_aw = measure_first_entry_and_steady_drive(
        mcp,
        label="A_warm_signals_active",
        start=URBAN_IVANOVO_START,
        target=URBAN_IVANOVO_TARGET,
        speed_ms=URBAN_IVANOVO_SPEED_MS,
        t0=t0,
    )
    cond_aw["wall_load_to_ready_s"] = None
    cond_aw["signals_state"] = sig_aw

    with contextlib.suppress(Exception):
        _place_vehicle(mcp, (24790.55, -16243.19, 106.8), (1.0, 0.0))
        time.sleep(2.5)
    sig_bw = _set_signals_active_lua(mcp, False)
    cond_bw = measure_first_entry_and_steady_drive(
        mcp,
        label="B_warm_recheck_signals_off",
        start=URBAN_IVANOVO_START,
        target=URBAN_IVANOVO_TARGET,
        speed_ms=URBAN_IVANOVO_SPEED_MS,
        t0=t0,
    )
    cond_bw["wall_load_to_ready_s"] = None
    cond_bw["signals_state"] = sig_bw
    _set_signals_active_lua(mcp, True)

    data = json.loads(ablation_json.read_text(encoding="utf-8"))
    conds = data.setdefault("conditions", {})
    conds["A_warm"] = cond_aw
    conds["B_warm_recheck"] = cond_bw
    ensure_safe_output_path(ablation_json)
    ablation_json.write_text(
        json.dumps(anonymize_obj(data, user_dir, beamng_exe), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return data


def discover_belasco_urban_scenes(mcp: BeamNgMcpClient) -> list[dict[str, Any]]:
    """Discover real urban quarter scenes in stock ``west_coast_usa`` Belasco City."""
    lua = r"""
    local out = {}
    local spawns = {}
    for _, name in ipairs(scenetree.findClassObjects("SpawnSphere") or {}) do
        local o = scenetree.findObject(name)
        if o then
            local p = o:getPosition()
            if p then
                table.insert(spawns, {name = name, x = p.x, y = p.y, z = p.z})
            end
        end
    end

    local sig_centers = {}
    pcall(function()
        if core_trafficSignals and core_trafficSignals.getData then
            local d = core_trafficSignals.getData()
            if d and d.instances then
                for _, inst in ipairs(d.instances) do
                    if inst.pos then
                        table.insert(sig_centers, {name = inst.name, x = inst.pos.x, y = inst.pos.y, z = inst.pos.z})
                    end
                end
            end
        end
    end)

    local nodes = {}
    pcall(function()
        if map and map.getMap then
            local m = map.getMap()
            if m and m.nodes then nodes = m.nodes end
        end
    end)

    local function nearest_road_pair(ax, ay, az)
        local best_nid, best_d = nil, 1e9
        for nid, nd in pairs(nodes) do
            if nd and nd.pos then
                local d = math.sqrt((nd.pos.x - ax)^2 + (nd.pos.y - ay)^2)
                if d < best_d then best_d = d; best_nid = nid end
            end
        end
        if not best_nid then return nil end
        local sp = nodes[best_nid].pos
        local tp = nil
        if nodes[best_nid].links then
            for lid, _ in pairs(nodes[best_nid].links) do
                if nodes[lid] and nodes[lid].pos then tp = nodes[lid].pos; break end
            end
        end
        if not tp then tp = {x = sp.x + 35, y = sp.y, z = sp.z} end
        local vx, vy = tp.x - sp.x, tp.y - sp.y
        local vl = math.sqrt(vx*vx + vy*vy)
        if vl < 0.5 then vx, vy, vl = 1, 0, 1 end
        local ux, uy = vx / vl, vy / vl
        return {
            cam_xy = {sp.x, sp.y},
            target_xy = {sp.x + ux * 40.0, sp.y + uy * 40.0},
            z_hint = sp.z,
            heading_deg = (math.deg(math.atan2(uy, ux)) % 360.0),
        }
    end

    local function find_spawn(substr)
        for _, s in ipairs(spawns) do
            if string.find(string.lower(s.name), string.lower(substr)) then return s end
        end
        return nil
    end

    local downtown = find_spawn("chinatown") or find_spawn("city") or find_spawn("downtown")
    local service = find_spawn("service") or find_spawn("gas")
    local resid = find_spawn("residential") or find_spawn("suburb")

    if #sig_centers > 0 then
        local sc = sig_centers[1]
        local pair = nearest_road_pair(sc.x, sc.y, sc.z)
        if pair then
            pair.scene_id = "belasco_signalized_intersection"
            pair.cam_xy = {sc.x - (pair.target_xy[1] - pair.cam_xy[1]) * 0.45, sc.y - (pair.target_xy[2] - pair.cam_xy[2]) * 0.45}
            pair.target_xy = {sc.x, sc.y}
            table.insert(out, pair)
        end
    end
    if downtown then
        local pair = nearest_road_pair(downtown.x, downtown.y, downtown.z)
        if pair then pair.scene_id = "belasco_downtown_block"; table.insert(out, pair) end
    end
    if service then
        local pair = nearest_road_pair(service.x, service.y, service.z)
        if pair then
            pair.scene_id = "belasco_service_station"
            pair.target_xy = {service.x, service.y}
            table.insert(out, pair)
        end
    end
    if resid then
        local pair = nearest_road_pair(resid.x, resid.y, resid.z)
        if pair then pair.scene_id = "belasco_residential_driveways"; table.insert(out, pair) end
    end
    return jsonEncode({scenes = out, spawn_count = #spawns, signal_count = #sig_centers})
    """
    raw = mcp.call_tool("run_lua", {"code": lua})
    parsed = json.loads(raw) if raw else {}
    return list(parsed.get("scenes") or [])


def run_stock_urban_reference(
    bridge: BeamNgBridgeClient,
    *,
    screenshot_dir: Path,
    swarm_shot_dir: Path | None = None,
    user_dir: Path = DEFAULT_USER_DIR,
    beamng_exe: Path = DEFAULT_BEAMNG_EXE,
    mcp_url: str = DEFAULT_MCP_URL,
    vehicle: str = "etk800",
    load_timeout: float = 240.0,
    time_of_day: float = 0.24,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Capture true urban stock reference on ``west_coast_usa`` Belasco City."""
    t0 = time.perf_counter()
    eff_commit = _resolve_git_commit()
    settings_info = inspect_settings(user_dir)
    mcp, wall_ready_s = _restart_and_connect(
        bridge,
        level_id="west_coast_usa",
        vehicle=vehicle,
        clear_cache=False,
        load_timeout=load_timeout,
        mcp_url=mcp_url,
        settle_s=4.0,
    )
    tod_res = set_beamng_time_of_day(mcp, time_of_day, play=False)
    time.sleep(0.8)

    scenes = discover_belasco_urban_scenes(mcp)
    out_dir = screenshot_dir / "stock_reference_urban_v2" / "west_coast_usa"
    out_dir.mkdir(parents=True, exist_ok=True)
    shots: list[dict[str, Any]] = []
    shot_telemetry: list[dict[str, Any]] = []

    for sc in scenes:
        cx, cy = float(sc["cam_xy"][0]), float(sc["cam_xy"][1])
        tx, ty = float(sc["target_xy"][0]), float(sc["target_xy"][1])
        z_hint = float(sc.get("z_hint", 100.0))
        gz_cam = _query_surface_z(mcp, cx, cy, z_hint)
        gz_tgt = _query_surface_z(mcp, tx, ty, z_hint)
        cam_pos = (cx, cy, gz_cam + 1.5)
        tgt_pos = (tx, ty, gz_tgt + 1.5)
        look_at(mcp, cam_pos, tgt_pos, fov=62.0)
        time.sleep(0.9)
        shot_telemetry.append(sample_live_telemetry(mcp, t0))
        fname = f"west_coast_usa_{sc['scene_id']}.png"
        saved = snap_screenshot(mcp, out_dir, fname, f"west_coast_usa [stock_urban] {sc['scene_id']}")
        if saved and swarm_shot_dir is not None and sc["scene_id"] in ("belasco_downtown_block", "belasco_signalized_intersection"):
            swarm_shot_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(saved, swarm_shot_dir / fname)
        shots.append(
            build_shot_metadata(
                pose_id=str(sc["scene_id"]),
                kind="stock_urban_driver_eye",
                cam_pos=cam_pos,
                target_pos=tgt_pos,
                heading_deg=float(sc.get("heading_deg", 0.0)),
                fov=62.0,
                height_m=1.5,
                time_of_day=time_of_day,
                level_id="west_coast_usa",
                commit=eff_commit,
                seed="stock",
                screenshot=fname if saved else None,
            )
        )

    # Urban Belasco driving benchmark (first-entry 0..10s vs steady-state 12..32s)
    drive_perf: dict[str, Any] = {}
    if scenes:
        sc0 = scenes[0]
        sx, sy = float(sc0["cam_xy"][0]), float(sc0["cam_xy"][1])
        sz = _query_surface_z(mcp, sx, sy, float(sc0.get("z_hint", 100.0)))
        sc_end = scenes[-1] if len(scenes) > 1 else sc0
        ex, ey = float(sc_end["target_xy"][0]), float(sc_end["target_xy"][1])
        ez = _query_surface_z(mcp, ex, ey, float(sc_end.get("z_hint", 100.0)))
        if math.hypot(ex - sx, ey - sy) < 150.0:
            ex, ey = sx + 450.0, sy
        drive_perf = measure_first_entry_and_steady_drive(
            mcp,
            label="west_coast_usa_belasco_urban_drive",
            start=(sx, sy, sz),
            target=(ex, ey, ez),
            speed_ms=URBAN_IVANOVO_SPEED_MS,
            t0=t0,
        )

    with contextlib.suppress(Exception):
        mcp.call_tool("toggle_ui", {"show": True})
        mcp.call_tool("set_camera", {"name": "chase"})

    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "level_id": "west_coast_usa",
        "commit": eff_commit,
        "height_m": 1.5,
        "fov": 62.0,
        "time_of_day": float(time_of_day),
        "wall_load_to_ready_s": wall_ready_s,
        "time_of_day_result": tod_res,
        "settings": settings_info,
        "shots": shots,
        "static_shot_perf": summarize_samples(shot_telemetry),
        "urban_drive_perf": drive_perf,
    }
    if out_path is not None:
        ensure_safe_output_path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(anonymize_obj(report, user_dir, beamng_exe), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return report


def capture_locked_poses(
    bridge: BeamNgBridgeClient,
    *,
    phase: str,
    screenshot_dir: Path,
    swarm_shot_dir: Path | None = None,
    poses_json: Path | None = None,
    user_dir: Path = DEFAULT_USER_DIR,
    beamng_exe: Path = DEFAULT_BEAMNG_EXE,
    mcp_url: str = DEFAULT_MCP_URL,
    vehicle: str = "etk800",
    load_timeout: float = 240.0,
    time_of_day: float = 0.24,
    no_restart: bool = False,
    clear_cache: bool = True,
    only_levels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Capture locked before/after poses across ``ivanovo_shuya_v2`` & ``ivanovo_golden_sector``."""
    assert phase in ("before", "after")
    t0 = time.perf_counter()
    eff_commit = _resolve_git_commit()
    by_level: dict[str, list[LockedCorridorPose]] = {}
    allowed_levels = set(only_levels) if only_levels else None
    for pose in LOCKED_CORRIDOR_POSES:
        if allowed_levels is not None and pose.level_id not in allowed_levels:
            continue
        by_level.setdefault(pose.level_id, []).append(pose)

    existing: dict[str, Any] = {}
    if poses_json is not None and poses_json.is_file():
        with contextlib.suppress(Exception):
            existing = json.loads(poses_json.read_text(encoding="utf-8"))

    captured_shots: dict[str, Any] = dict(existing.get(f"{phase}_shots") or {})

    for lvl, lvl_poses in by_level.items():
        status = bridge.get("/status", timeout=10.0)
        if no_restart and status.get("running") and status.get("mcp_ready") and status.get("current_level") == lvl:
            mcp = BeamNgMcpClient(url=str(status.get("mcp_url") or mcp_url), timeout=15.0)
            if not mcp.initialize():
                raise RuntimeError(f"Failed to attach MCP to running {lvl}")
            with contextlib.suppress(Exception):
                mcp.call_tool("toggle_ui", {"show": False})
        else:
            mcp, _ = _restart_and_connect(
                bridge,
                level_id=lvl,
                vehicle=vehicle,
                clear_cache=clear_cache,
                load_timeout=load_timeout,
                mcp_url=mcp_url,
                settle_s=4.5 if clear_cache else 3.5,
            )
        set_beamng_time_of_day(mcp, time_of_day, play=False)
        time.sleep(0.5)

        out_dir = screenshot_dir / f"locked_{phase}" / lvl
        out_dir.mkdir(parents=True, exist_ok=True)
        _, _, cfg_path = _resolve_level_paths(lvl, user_dir, None)
        lvl_dir = user_dir / "levels" / lvl
        seed = _resolve_level_seed(cfg_path, lvl_dir if lvl_dir.is_dir() else None)

        for idx, pose in enumerate(lvl_poses):
            gz_cam = _query_surface_z(mcp, pose.cam_xy[0], pose.cam_xy[1], pose.z_hint)
            gz_tgt = _query_surface_z(mcp, pose.target_xy[0], pose.target_xy[1], pose.z_hint)
            cam_pos = (pose.cam_xy[0], pose.cam_xy[1], gz_cam + pose.cam_z_offset)
            tgt_pos = (pose.target_xy[0], pose.target_xy[1], gz_tgt + pose.target_z_offset)
            look_at(mcp, cam_pos, tgt_pos, fov=pose.fov)
            # Allow streaming / TextureCooker to settle after multi-km teleport
            time.sleep(6.0 if pose.pose_id == "ivanovo_azs" else (3.5 if idx == 0 else 1.2))
            tel = sample_live_telemetry(mcp, t0)
            shot_id = f"{pose.pose_id}_{phase}"
            fname = f"{shot_id}.png"
            saved = snap_screenshot(mcp, out_dir, fname, f"{lvl} [{phase}] {pose.pose_id}")
            if saved and swarm_shot_dir is not None:
                swarm_shot_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(saved, swarm_shot_dir / fname)
            meta = build_shot_metadata(
                pose_id=shot_id,
                kind=f"locked_{phase}",
                cam_pos=cam_pos,
                target_pos=tgt_pos,
                heading_deg=pose.heading_deg,
                fov=pose.fov,
                height_m=pose.cam_z_offset,
                time_of_day=time_of_day,
                level_id=lvl,
                commit=eff_commit,
                seed=seed,
                screenshot=fname if saved else None,
            )
            meta["fps_inst"] = tel.get("fps_inst")
            meta["draw_calls"] = tel.get("draw_calls")
            meta["screenshot_path"] = str(out_dir / fname) if saved else None
            captured_shots[shot_id] = meta

        with contextlib.suppress(Exception):
            mcp.call_tool("toggle_ui", {"show": True})
            mcp.call_tool("set_camera", {"name": "chase"})

    payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "poses": [asdict(p) for p in LOCKED_CORRIDOR_POSES],
        "before_shots": captured_shots if phase == "before" else dict(existing.get("before_shots") or {}),
        "after_shots": captured_shots if phase == "after" else dict(existing.get("after_shots") or {}),
    }
    if poses_json is not None:
        ensure_safe_output_path(poses_json)
        poses_json.parent.mkdir(parents=True, exist_ok=True)
        poses_json.write_text(
            json.dumps(anonymize_obj(payload, user_dir, beamng_exe), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return payload


def _look_at_fast(
    mcp: BeamNgMcpClient,
    cam_pos: tuple[float, float, float],
    target_pos: tuple[float, float, float],
    *,
    fov: float = 62.0,
    settle_s: float = 0.18,
) -> None:
    dx = target_pos[0] - cam_pos[0]
    dy = target_pos[1] - cam_pos[1]
    dz = target_pos[2] - cam_pos[2]
    lua = f"local q = quatFromDir(vec3({dx},{dy},{dz}):normalized(), vec3(0,0,1)); return jsonEncode({{x=q.x,y=q.y,z=q.z,w=q.w}})"
    rot = json.loads(mcp.call_tool("run_lua", {"code": lua}))
    mcp.call_tool("set_free_camera", {"pos": {"x": cam_pos[0], "y": cam_pos[1], "z": cam_pos[2]}, "rot": rot, "fov": fov})
    if settle_s > 0.0:
        time.sleep(settle_s)


def run_urban_corridor_drive(
    mcp: BeamNgMcpClient,
    *,
    level_id: str = "ivanovo_shuya_v2",
    screenshot_dir: Path,
    swarm_shot_dir: Path | None = None,
    t0: float | None = None,
    waypoints: Sequence[dict[str, Any]] = URBAN_CORRIDOR_WAYPOINTS,
    time_of_day: float = 0.24,
    max_leg_time_s: float = 140.0,
) -> dict[str, Any]:
    """Continuous ~2.5 km driver-eye AI drive along the Ivanovo urban corridor."""
    t_base = t0 if t0 is not None else time.perf_counter()
    eff_commit = _resolve_git_commit()
    out_dir = screenshot_dir / "urban_corridor_drive" / level_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(waypoints) < 2:
        raise ValueError("At least 2 waypoints are required for urban corridor drive")

    set_beamng_time_of_day(mcp, time_of_day, play=False)
    with contextlib.suppress(Exception):
        mcp.call_tool("toggle_ui", {"show": False})

    # Place once at start waypoint, then drive continuously across all legs without teleporting
    w0 = waypoints[0]
    w1 = waypoints[1]
    z0 = _query_surface_z(mcp, float(w0["xy"][0]), float(w0["xy"][1]), float(w0.get("z_hint", 115.0)))
    _place_vehicle_facing(
        mcp,
        (float(w0["xy"][0]), float(w0["xy"][1]), z0),
        (float(w1["xy"][0]) - float(w0["xy"][0]), float(w1["xy"][1]) - float(w0["xy"][1])),
    )
    with contextlib.suppress(Exception):
        mcp.call_tool("set_camera", {"name": "chase"})
        time.sleep(0.3)

    first_entry_samples: list[dict[str, Any]] = []
    steady_samples: list[dict[str, Any]] = []
    first_entry_dt: dict[str, Any] = {}
    steady_dt: dict[str, Any] = {}
    keyframes: list[dict[str, Any]] = []
    legs_out: list[dict[str, Any]] = []

    total_dist_km = 0.0
    t_drive0 = time.perf_counter()
    fe_recorded = False
    _start_frame_dt_recorder(mcp)
    steady_started = False

    for leg_idx in range(len(waypoints) - 1):
        src_wp = waypoints[leg_idx]
        dst_wp = waypoints[leg_idx + 1]
        tx, ty = float(dst_wp["xy"][0]), float(dst_wp["xy"][1])
        tz = _query_surface_z(mcp, tx, ty, float(dst_wp.get("z_hint", 115.0)))
        spd = float(dst_wp.get("speed_ms", 13.0))

        mcp.call_tool("drive_to", {"pos": {"x": tx, "y": ty, "z": tz}, "speed": spd, "aggression": 0.30})
        with contextlib.suppress(Exception):
            mcp.call_tool(
                "run_lua",
                {
                    "code": (
                        f"local v=be:getPlayerVehicle(0); "
                        f"if v then v:queueLuaCommand(\"ai.setSpeedMode('limit'); ai.driveInLane('on'); ai.setSpeed({spd})\") end"
                    )
                },
            )

        t_leg0 = time.perf_counter()
        last_perf = 0.0
        last_kf_dist = 0.0
        leg_dist_m = 0.0
        prev_xy: tuple[float, float] | None = None
        stuck_since: float | None = None
        reached = False
        max_spd_kmh = 0.0
        vz_vals: list[float] = []

        while time.perf_counter() - t_leg0 < max_leg_time_s:
            st = json.loads(
                mcp.call_tool(
                    "run_lua",
                    {
                        "code": """
                        local v = be:getPlayerVehicle(0)
                        local p = v:getPosition()
                        local vel = v:getVelocity()
                        local fwd = v:getDirectionVector()
                        return jsonEncode({
                            x=p.x, y=p.y, z=p.z, vz=vel.z,
                            speed_ms=vel:length(),
                            fx=fwd and fwd.x or 1, fy=fwd and fwd.y or 0
                        })
                        """
                    },
                )
            )
            cx, cy, cz = float(st["x"]), float(st["y"]), float(st["z"])
            if prev_xy is not None:
                leg_dist_m += math.hypot(cx - prev_xy[0], cy - prev_xy[1])
            prev_xy = (cx, cy)
            spd_kmh = float(st["speed_ms"]) * 3.6
            max_spd_kmh = max(max_spd_kmh, spd_kmh)
            vz_vals.append(abs(float(st["vz"])))

            elapsed_total = time.perf_counter() - t_drive0
            if not fe_recorded and elapsed_total >= 10.0:
                first_entry_dt = stop_frame_dt_recorder_with_histogram(mcp)
                fe_recorded = True
            if fe_recorded and not steady_started and elapsed_total >= 12.0:
                _start_frame_dt_recorder(mcp)
                steady_started = True

            now = time.perf_counter()
            if now - last_perf >= 1.0:
                last_perf = now
                row = sample_live_telemetry(mcp, t_base)
                if elapsed_total <= 10.0:
                    first_entry_samples.append(row)
                elif elapsed_total >= 12.0:
                    steady_samples.append(row)

            # Capture periodic driver-eye keyframe every ~420 m while rolling
            if leg_dist_m - last_kf_dist >= 420.0:
                last_kf_dist = leg_dist_m
                fx, fy = float(st.get("fx", 1.0)), float(st.get("fy", 0.0))
                cam_p = (cx + fx * 2.5, cy + fy * 2.5, cz + 1.35)
                tgt_p = (cx + fx * 38.0, cy + fy * 38.0, cz + 1.35)
                _look_at_fast(mcp, cam_p, tgt_p, fov=62.0, settle_s=0.18)
                kf_name = f"corridor_leg{leg_idx + 1}_{len(keyframes) + 1:02d}.png"
                saved = snap_screenshot(mcp, out_dir, kf_name, f"{level_id} [corridor] {dst_wp['id']}")
                keyframes.append(
                    build_shot_metadata(
                        pose_id=f"kf_{leg_idx + 1}_{len(keyframes) + 1:02d}",
                        kind="corridor_driver_eye",
                        cam_pos=cam_p,
                        target_pos=tgt_p,
                        heading_deg=math.degrees(math.atan2(fy, fx)) % 360.0,
                        fov=62.0,
                        height_m=1.35,
                        time_of_day=time_of_day,
                        level_id=level_id,
                        commit=eff_commit,
                        seed="corridor",
                        screenshot=kf_name if saved else None,
                    )
                )
                with contextlib.suppress(Exception):
                    mcp.call_tool("set_camera", {"name": "chase"})

            arrival_r = float(dst_wp.get("radius_m", 45.0))
            if math.hypot(cx - tx, cy - ty) <= arrival_r:
                reached = True
                break

            if spd_kmh < 2.0 and (time.perf_counter() - t_leg0) > 8.0:
                if stuck_since is None:
                    stuck_since = time.perf_counter()
                elif time.perf_counter() - stuck_since > 34.0:
                    break
            else:
                stuck_since = None
            time.sleep(0.15)

        dmg = json.loads(mcp.call_tool("get_vehicle_damage"))
        dmg_sum = float(dmg.get("damageSum", 0.0) or 0.0) if isinstance(dmg, dict) else 0.0
        total_dist_km += leg_dist_m / 1000.0
        if prev_xy is not None:
            with contextlib.suppress(Exception):
                st_end = json.loads(
                    mcp.call_tool(
                        "run_lua",
                        {
                            "code": "local v=be:getPlayerVehicle(0); local p=v:getPosition(); local fwd=v:getDirectionVector(); return jsonEncode({x=p.x,y=p.y,z=p.z,fx=fwd and fwd.x or 1,fy=fwd and fwd.y or 0})"
                        },
                    )
                )
                ex, ey, ez = float(st_end["x"]), float(st_end["y"]), float(st_end["z"])
                fx, fy = float(st_end.get("fx", 1.0)), float(st_end.get("fy", 0.0))
                cam_p = (ex + fx * 2.5, ey + fy * 2.5, ez + 1.35)
                tgt_p = (ex + fx * 38.0, ey + fy * 38.0, ez + 1.35)
                _look_at_fast(mcp, cam_p, tgt_p, fov=62.0, settle_s=0.18)
                kf_name = f"corridor_wp{leg_idx + 1}_{dst_wp['id']}.png"
                saved = snap_screenshot(mcp, out_dir, kf_name, f"{level_id} [corridor] arrived {dst_wp['id']}")
                keyframes.append(
                    build_shot_metadata(
                        pose_id=f"wp_{leg_idx + 1}_{dst_wp['id']}",
                        kind="corridor_driver_eye",
                        cam_pos=cam_p,
                        target_pos=tgt_p,
                        heading_deg=math.degrees(math.atan2(fy, fx)) % 360.0,
                        fov=62.0,
                        height_m=1.35,
                        time_of_day=time_of_day,
                        level_id=level_id,
                        commit=eff_commit,
                        seed="corridor",
                        screenshot=kf_name if saved else None,
                    )
                )
                mcp.call_tool("set_camera", {"name": "chase"})
        legs_out.append(
            {
                "leg_id": f"{src_wp['id']}_to_{dst_wp['id']}",
                "reached_target": reached,
                "distance_km": round(leg_dist_m / 1000.0, 3),
                "duration_s": round(time.perf_counter() - t_leg0, 2),
                "max_speed_kmh": round(max_spd_kmh, 2),
                "max_abs_vz": round(max(vz_vals), 3) if vz_vals else 0.0,
                "damage_sum": dmg_sum,
            }
        )

    if not fe_recorded:
        first_entry_dt = stop_frame_dt_recorder_with_histogram(mcp)
    elif steady_started:
        steady_dt = stop_frame_dt_recorder_with_histogram(mcp)

    with contextlib.suppress(Exception):
        mcp.call_tool("set_ai", {"mode": "disabled"})
        mcp.call_tool("toggle_ui", {"show": True})
        mcp.call_tool("set_camera", {"name": "chase"})

    if keyframes and swarm_shot_dir is not None and keyframes[0].get("screenshot"):
        mid_kf = keyframes[len(keyframes) // 2]
        src_png = out_dir / str(mid_kf["screenshot"])
        if src_png.is_file():
            swarm_shot_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_png, swarm_shot_dir / str(mid_kf["screenshot"]))

    dmg_final = json.loads(mcp.call_tool("get_vehicle_damage"))
    total_dmg = float(dmg_final.get("damageSum", 0.0) or 0.0) if isinstance(dmg_final, dict) else 0.0

    return {
        "level_id": level_id,
        "total_distance_km": round(total_dist_km, 3),
        "all_reached_target": all(lg["reached_target"] for lg in legs_out),
        "damage_sum": total_dmg,
        "zero_damage": total_dmg == 0.0,
        "legs": legs_out,
        "keyframes": keyframes,
        "first_entry_0_10s": _summarize_window_metrics(first_entry_samples, first_entry_dt),
        "steady_state_post_12s": _summarize_window_metrics(steady_samples, steady_dt),
    }


def discover_multi_phase_junctions(mcp: BeamNgMcpClient) -> list[dict[str, Any]]:
    """Query ``core_trafficSignals`` for representative 2-phase, 3-phase, and 4/5-phase intersections."""
    lua = r"""
    local res = {by_bucket = {}, total_groups = 0}
    pcall(function()
        if not core_trafficSignals or not core_trafficSignals.getData then return end
        local d = core_trafficSignals.getData()
        if not d or not d.sequences or not d.instances then return end
        local seq_by_id = {}
        for k, seq in pairs(d.sequences) do
            if type(seq) == "table" then
                seq_by_id[seq.id or k] = seq
                seq_by_id[k] = seq
            end
        end
        local grp_insts = {}
        for _, inst in ipairs(d.instances) do
            if inst.pos then
                local g = inst.group
                if not g or g == "" then
                    local seq_obj = inst.sequenceId and seq_by_id[inst.sequenceId]
                    local sname = seq_obj and seq_obj.name or tostring(inst.sequenceId or "unk")
                    local gx = math.floor(inst.pos.x / 70.0)
                    local gy = math.floor(inst.pos.y / 70.0)
                    g = tostring(sname) .. "_" .. tostring(gx) .. "_" .. tostring(gy)
                end
                grp_insts[g] = grp_insts[g] or {}
                table.insert(grp_insts[g], {
                    name = inst.name,
                    sequenceId = inst.sequenceId,
                    x = inst.pos.x, y = inst.pos.y, z = inst.pos.z,
                    dx = inst.dir and inst.dir.x or 1,
                    dy = inst.dir and inst.dir.y or 0,
                })
            end
        end
        for g, insts in pairs(grp_insts) do
            res.total_groups = res.total_groups + 1
            if #insts >= 1 then
                local max_phases = 0
                local max_dur = 0
                local seq_name = g
                for _, it in ipairs(insts) do
                    local seq = it.sequenceId and seq_by_id[it.sequenceId]
                    if seq and seq.phases then
                        local np = #seq.phases
                        if np > max_phases then
                            max_phases = np
                            seq_name = seq.name or tostring(it.sequenceId)
                            local td = 0
                            for _, ph in ipairs(seq.phases) do td = td + (tonumber(ph.totalDuration) or 10) end
                            max_dur = td
                        end
                    end
                end
                local bucket = (max_phases == 2 and "2phase") or (max_phases == 3 and "3phase") or (max_phases >= 4 and "4plus_phase") or nil
                if bucket and not res.by_bucket[bucket] then
                    local sx, sy, sz = 0, 0, 0
                    for _, it in ipairs(insts) do sx = sx + it.x; sy = sy + it.y; sz = sz + it.z end
                    local n = #insts
                    res.by_bucket[bucket] = {
                        bucket = bucket,
                        group = g,
                        sequence_name = seq_name,
                        phase_count = max_phases,
                        total_duration_s = max_dur,
                        center_xy = {sx / n, sy / n},
                        z_hint = sz / n,
                        instance_count = n,
                        sample_instance = insts[1],
                    }
                end
            end
        end
    end)
    return jsonEncode(res)
    """
    raw = mcp.call_tool("run_lua", {"code": lua})
    parsed = json.loads(raw) if raw else {}
    by_b = parsed.get("by_bucket") or {}
    return [by_b[k] for k in ("2phase", "3phase", "4plus_phase") if k in by_b]


def run_multi_junction_signal_cycles(
    mcp: BeamNgMcpClient,
    *,
    level_id: str = "ivanovo_shuya_v2",
    screenshot_dir: Path,
    time_of_day: float = 0.24,
) -> dict[str, Any]:
    """Record full signal cycles across 2-phase, 3-phase, and 4/5-phase intersections."""
    targets = discover_multi_phase_junctions(mcp)
    eff_commit = _resolve_git_commit()
    out_dir = screenshot_dir / "signal_cycles_multi" / level_id
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    with contextlib.suppress(Exception):
        mcp.call_tool("toggle_ui", {"show": False})

    for tgt in targets:
        bucket = str(tgt["bucket"])
        cx, cy = float(tgt["center_xy"][0]), float(tgt["center_xy"][1])
        z_hint = float(tgt.get("z_hint", 115.0))
        gz = _query_surface_z(mcp, cx, cy, z_hint)
        cam_pos = (cx - 28.0, cy - 28.0, gz + 8.5)
        tgt_pos = (cx, cy, gz + 2.0)
        look_at(mcp, cam_pos, tgt_pos, fov=62.0)
        time.sleep(1.5)

        total_dur = min(56.0, max(28.0, float(tgt.get("total_duration_s", 32.0))))
        step_s = max(2.0, round(total_dur / 8.0, 1))
        frames: list[dict[str, Any]] = []
        prev_sig: str | None = None
        transitions = 0
        steps = int(round(total_dur / step_s)) + 1
        for i in range(steps):
            if i > 0:
                time.sleep(step_s)
            sig_state = poll_traffic_signals_state(mcp, center_xy=(cx, cy), radius_m=140.0)
            conflict = _evaluate_signal_frame_conflict(sig_state)
            sig_key = json.dumps(
                [(ins.get("name"), ins.get("state"), ins.get("linked_color"), ins.get("linked_color2")) for ins in sig_state.get("nearby_instances") or ()],
                sort_keys=True,
            )
            if prev_sig is not None and sig_key != prev_sig:
                transitions += 1
            prev_sig = sig_key
            fname = f"{bucket}_step{i:02d}.png"
            saved = snap_screenshot(mcp, out_dir, fname, f"{level_id} [{bucket}] step {i}")
            frames.append(
                {
                    "step": i,
                    "offset_s": round(i * step_s, 1),
                    "traffic_signals_state": sig_state,
                    "conflict_check": conflict,
                    "shot": build_shot_metadata(
                        pose_id=f"{bucket}_step{i:02d}",
                        kind="multi_junction_signal_cycle",
                        cam_pos=cam_pos,
                        target_pos=tgt_pos,
                        heading_deg=45.0,
                        fov=62.0,
                        height_m=8.5,
                        time_of_day=time_of_day,
                        level_id=level_id,
                        commit=eff_commit,
                        seed="signals",
                        screenshot=fname if saved else None,
                    ),
                }
            )
        results[bucket] = {
            "sequence_name": tgt.get("sequence_name"),
            "phase_count": tgt.get("phase_count"),
            "total_duration_s": total_dur,
            "observed_transitions": transitions,
            "frames": frames,
        }

    with contextlib.suppress(Exception):
        mcp.call_tool("toggle_ui", {"show": True})
    return {"junctions_tested": list(results.keys()), "results": results}


def run_ai_signal_obedience_test(
    mcp: BeamNgMcpClient,
    *,
    level_id: str = "ivanovo_shuya_v2",
    screenshot_dir: Path,
    swarm_shot_dir: Path | None = None,
    approach_pos_xy: tuple[float, float] = (-15.5, 95.0),
    stopline_xy: tuple[float, float] = (-20.2, 27.6),
    beyond_xy: tuple[float, float] = (-23.0, -50.0),
    z_hint: float = 113.0,
    red_wait_s: float = 15.0,
    green_wait_s: float = 18.0,
    preferred_signal_name: str = "sig_1807255745_way392394937",
) -> dict[str, Any]:
    """Place AI vehicle upstream of stop line and test RED stop vs GREEN proceed."""
    out_dir = screenshot_dir / "signal_obedience" / level_id
    out_dir.mkdir(parents=True, exist_ok=True)
    _set_signals_active_lua(mcp, True)

    # Locate exact signal instance near stopline to monitor its live state
    sig_query = poll_traffic_signals_state(mcp, center_xy=stopline_xy, radius_m=55.0)
    target_inst = None
    for ins in sig_query.get("nearby_instances") or []:
        if ins.get("name") == preferred_signal_name:
            target_inst = ins
            break
    if target_inst is None:
        for ins in sig_query.get("nearby_instances") or []:
            if ins.get("pos") and str(ins.get("name") or "").startswith("sig_"):
                target_inst = ins
                break
    if target_inst is None:
        for ins in sig_query.get("nearby_instances") or []:
            if ins.get("pos"):
                target_inst = ins
                break

    def _poll_inst_and_veh() -> dict[str, Any]:
        inst_name = target_inst.get("name") if target_inst else ""
        lua = f"""
        local v = be:getPlayerVehicle(0)
        local p = v and v:getPosition() or vec3(0,0,0)
        local vel = v and v:getVelocity() or vec3(0,0,0)
        local sig_state, rem_s = nil, nil
        pcall(function()
            if core_trafficSignals and core_trafficSignals.getData then
                local d = core_trafficSignals.getData()
                if d and d.instances then
                    local seq_by_id = {{}}
                    if d.sequences then
                        for k, s in pairs(d.sequences) do
                            if type(s) == "table" then
                                seq_by_id[s.id or k] = s
                                seq_by_id[k] = s
                            end
                        end
                    end
                    for _, ins in ipairs(d.instances) do
                        if ins.name == {json.dumps(inst_name)} then
                            sig_state = (ins.getState and ins:getState()) or ins.state
                            local seq = ins.sequenceId and seq_by_id[ins.sequenceId]
                            if seq and seq.currTime and seq.phases and seq.currPhase then
                                local ph = seq.phases[seq.currPhase]
                                if ph and ph.totalDuration then
                                    rem_s = tonumber(ph.totalDuration) - tonumber(seq.currTime)
                                end
                            end
                            break
                        end
                    end
                end
            end
        end)
        return jsonEncode({{x=p.x, y=p.y, z=p.z, speed_kmh=vel:length()*3.6, signal_state=sig_state, rem_s=rem_s}})
        """
        return json.loads(mcp.call_tool("run_lua", {"code": lua}))

    # Wait strictly for green/yellow -> FIRST red transition (fresh sustained RED phase)
    wait_deadline = time.perf_counter() + 75.0
    saw_green_or_yellow = False
    observed_initial_state = None
    while time.perf_counter() < wait_deadline:
        cur = _poll_inst_and_veh()
        st_name = str(cur.get("signal_state") or "").lower()
        observed_initial_state = st_name
        if "green" in st_name or st_name == "yellowtrafficlight":
            saw_green_or_yellow = True
        elif saw_green_or_yellow and st_name == "redtrafficlight":
            break
        time.sleep(0.35)

    z_app = _query_surface_z(mcp, approach_pos_xy[0], approach_pos_xy[1], z_hint)
    z_bey = _query_surface_z(mcp, beyond_xy[0], beyond_xy[1], z_hint)
    _place_vehicle_facing(
        mcp,
        (approach_pos_xy[0], approach_pos_xy[1], z_app),
        (beyond_xy[0] - approach_pos_xy[0], beyond_xy[1] - approach_pos_xy[1]),
    )
    with contextlib.suppress(Exception):
        mcp.call_tool("set_camera", {"name": "chase"})
    mcp.call_tool("drive_to", {"pos": {"x": beyond_xy[0], "y": beyond_xy[1], "z": z_bey}, "speed": 11.1, "aggression": 0.4})
    with contextlib.suppress(Exception):
        mcp.call_tool(
            "run_lua",
            {
                "code": (
                    "local v=be:getPlayerVehicle(0); "
                    "if v then v:queueLuaCommand(\"ai.setSpeedMode('legal'); ai.setAvoidCars('on')\") end"
                )
            },
        )

    dx_axis = float(beyond_xy[0]) - float(approach_pos_xy[0])
    dy_axis = float(beyond_xy[1]) - float(approach_pos_xy[1])
    axis_len = max(1e-6, math.hypot(dx_axis, dy_axis))
    ux, uy = dx_axis / axis_len, dy_axis / axis_len

    red_trace: list[dict[str, Any]] = []
    green_trace: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    snapped_red = ""
    snapped_green = ""
    green_relaunched = False
    total_listen_s = float(red_wait_s) + float(green_wait_s)

    while time.perf_counter() - t_start < total_listen_s:
        row = _poll_inst_and_veh()
        row["t_s"] = round(time.perf_counter() - t_start, 2)
        row["dist_to_stopline_m"] = round(
            math.hypot(float(row["x"]) - stopline_xy[0], float(row["y"]) - stopline_xy[1]),
            2,
        )
        row["signed_progress_m"] = round(
            (float(row["x"]) - float(stopline_xy[0])) * ux + (float(row["y"]) - float(stopline_xy[1])) * uy,
            2,
        )
        sig_str = str(row.get("signal_state") or "").lower()
        if "green" in sig_str:
            # If the AI ran the red light and already parked past stopline, re-place once behind stopline on GREEN
            # so GREEN-phase crossing is also verified independently without altering RED results.
            if not green_relaunched and not green_trace and any(float(r.get("signed_progress_m") or -999.0) > 6.0 for r in red_trace):
                green_relaunched = True
                _place_vehicle_facing(
                    mcp,
                    (approach_pos_xy[0], approach_pos_xy[1], z_app),
                    (beyond_xy[0] - approach_pos_xy[0], beyond_xy[1] - approach_pos_xy[1]),
                )
                with contextlib.suppress(Exception):
                    mcp.call_tool("set_camera", {"name": "chase"})
                mcp.call_tool("drive_to", {"pos": {"x": beyond_xy[0], "y": beyond_xy[1], "z": z_bey}, "speed": 11.1, "aggression": 0.4})
                with contextlib.suppress(Exception):
                    mcp.call_tool(
                        "run_lua",
                        {
                            "code": (
                                "local v=be:getPlayerVehicle(0); "
                                "if v then v:queueLuaCommand(\"ai.setSpeedMode('legal'); ai.setAvoidCars('on')\") end"
                            )
                        },
                    )
                time.sleep(0.5)
                continue
            green_trace.append(row)
            if not snapped_green and (len(green_trace) >= 5 or row["t_s"] > 2.0):
                snapped_green = snap_screenshot(mcp, out_dir, "ai_obedience_green.png", f"{level_id} [ai] GREEN phase")
        else:
            red_trace.append(row)
            if not snapped_red and row["t_s"] > 3.0:
                snapped_red = snap_screenshot(mcp, out_dir, "ai_obedience_red.png", f"{level_id} [ai] RED phase")
        time.sleep(0.5)

    dmg_sum = 0.0
    with contextlib.suppress(Exception):
        dmg = json.loads(mcp.call_tool("get_vehicle_damage"))
        if isinstance(dmg, dict):
            dmg_sum = float(dmg.get("damageSum", 0.0) or 0.0)
    with contextlib.suppress(Exception):
        mcp.call_tool("set_ai", {"mode": "disabled"})

    if swarm_shot_dir is not None:
        swarm_shot_dir.mkdir(parents=True, exist_ok=True)
        for p_str in (snapped_red, snapped_green):
            if p_str and Path(p_str).is_file():
                shutil.copy2(p_str, swarm_shot_dir / Path(p_str).name)

    red_min_speed = min((r["speed_kmh"] for r in red_trace), default=None)
    red_max_speed = max((r["speed_kmh"] for r in red_trace), default=None)
    red_was_moving = any(float(r.get("speed_kmh") or 0.0) >= 8.0 for r in red_trace)
    red_ran_light = bool(red_trace and any(float(r.get("signed_progress_m") or -999.0) > 6.0 for r in red_trace))
    saw_moving = False
    stopped_near_stopline = False
    for r in red_trace:
        spd_r = float(r.get("speed_kmh") or 0.0)
        prog_r = float(r.get("signed_progress_m") or -999.0)
        if spd_r >= 8.0:
            saw_moving = True
        elif saw_moving and spd_r <= 2.5 and -25.0 <= prog_r <= 3.0:
            stopped_near_stopline = True
            break
    red_stopped = bool(red_trace and stopped_near_stopline and not red_ran_light and dmg_sum == 0.0)
    green_max_speed = max((r["speed_kmh"] for r in green_trace), default=None)
    green_crossed = bool(green_trace and any(float(r.get("signed_progress_m") or -999.0) > 6.0 for r in green_trace))

    return {
        "level_id": level_id,
        "monitored_signal_instance": target_inst.get("name") if target_inst else None,
        "observed_initial_state": observed_initial_state,
        "approach_pos_xy": list(approach_pos_xy),
        "stopline_xy": list(stopline_xy),
        "beyond_xy": list(beyond_xy),
        "damage_sum": round(dmg_sum, 3),
        "red_samples": len(red_trace),
        "green_samples": len(green_trace),
        "red_moved_before_stop": red_was_moving,
        "red_ran_light": red_ran_light,
        "red_min_speed_kmh": round(red_min_speed, 2) if red_min_speed is not None else None,
        "red_max_speed_kmh": round(red_max_speed, 2) if red_max_speed is not None else None,
        "obeyed_red_stop": red_stopped,
        "green_max_speed_kmh": round(green_max_speed, 2) if green_max_speed is not None else None,
        "proceeded_on_green": green_crossed,
        "red_screenshot": snapped_red or None,
        "green_screenshot": snapped_green or None,
        "red_trace_sample": red_trace[:10],
        "green_trace_sample": green_trace[:10],
    }


def run_phase_b_regimes(
    mcp: BeamNgMcpClient,
    *,
    level_id: str = "ivanovo_shuya_v2",
    wall_load_to_ready_s: float = 0.0,
    user_dir: Path = DEFAULT_USER_DIR,
    time_of_day: float = 0.24,
) -> dict[str, Any]:
    """Run ``urban_ivanovo`` (FE+SS), ``urban_shuya`` (SS), and ``rural_p152`` (SS) telemetry."""
    t0 = time.perf_counter()
    eff_commit = _resolve_git_commit()
    set_beamng_time_of_day(mcp, time_of_day, play=False)

    urban_ivanovo = measure_first_entry_and_steady_drive(
        mcp,
        label="urban_ivanovo",
        start=URBAN_IVANOVO_START,
        target=URBAN_IVANOVO_TARGET,
        speed_ms=URBAN_IVANOVO_SPEED_MS,
        t0=t0,
    )
    # Also measure warm second pass of urban_ivanovo for apples-to-apples steady-state comparison
    with contextlib.suppress(Exception):
        _place_vehicle(mcp, (24790.55, -16243.19, 106.8), (1.0, 0.0))
        time.sleep(2.5)
    urban_ivanovo_warm = measure_first_entry_and_steady_drive(
        mcp,
        label="urban_ivanovo_warm",
        start=URBAN_IVANOVO_START,
        target=URBAN_IVANOVO_TARGET,
        speed_ms=URBAN_IVANOVO_SPEED_MS,
        t0=t0,
    )
    urban_shuya = measure_first_entry_and_steady_drive(
        mcp,
        label="urban_shuya",
        start=(22718.39, -16745.86, 104.86),
        target=(23707.7, -14574.6, 106.8),
        speed_ms=13.9,
        t0=t0,
        first_entry_s=6.0,
        warmup_gap_s=1.0,
        steady_s=20.0,
    )
    rural_p152 = measure_first_entry_and_steady_drive(
        mcp,
        label="rural_p152_corridor",
        start=(14970.97, -12289.27, 127.87),
        target=(19869.38, -15179.29, 109.28),
        speed_ms=27.8,
        t0=t0,
        first_entry_s=6.0,
        warmup_gap_s=1.0,
        steady_s=25.0,
    )
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "level_id": level_id,
        "commit": eff_commit,
        "time_of_day": float(time_of_day),
        "wall_load_to_ready_s": wall_load_to_ready_s,
        "settings": inspect_settings(user_dir),
        "regimes": {
            "urban_ivanovo": urban_ivanovo,
            "urban_ivanovo_warm": urban_ivanovo_warm,
            "urban_shuya": urban_shuya,
            "rural_p152": rural_p152,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Urban Corridor & Performance Ablation Live QA Harness.")
    parser.add_argument(
        "--mode",
        choices=(
            "ablation",
            "append-warm-a",
            "stock-urban",
            "before-poses",
            "after-poses",
            "corridor-drive",
            "signal-obedience",
            "phase-b-regimes",
        ),
        required=True,
    )
    parser.add_argument("--level", default="ivanovo_shuya_v2")
    parser.add_argument("--only-level", action="append", default=[], help="Filter locked pose level_id(s)")
    parser.add_argument("--user-dir", type=Path, default=DEFAULT_USER_DIR)
    parser.add_argument("--beamng-exe", type=Path, default=DEFAULT_BEAMNG_EXE)
    parser.add_argument("--mcp-url", default=DEFAULT_MCP_URL)
    parser.add_argument("--vehicle", default="etk800")
    parser.add_argument("--load-timeout", type=float, default=300.0)
    parser.add_argument("--time-of-day", type=float, default=0.24)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--no-restart", action="store_true")
    parser.add_argument("--keep-running", action="store_true")
    parser.add_argument("--screenshot-dir", type=Path, default=DEFAULT_TMP_QA_DIR)
    parser.add_argument("--swarm-shot-dir", type=Path, default=DEFAULT_SWARM_SHOT_DIR)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    bridge = BeamNgBridgeClient()
    health = bridge.get("/health", timeout=5.0)
    if not health.get("ok"):
        raise RuntimeError("BeamNG Host Bridge is offline at http://127.0.0.1:29300")

    try:
        if args.mode == "ablation":
            out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / "perf_ablation_urban_ivanovo.json")
            run_perf_ablation(
                bridge,
                level_id=args.level,
                user_dir=args.user_dir,
                beamng_exe=args.beamng_exe,
                mcp_url=args.mcp_url,
                vehicle=args.vehicle,
                load_timeout=args.load_timeout,
                time_of_day=args.time_of_day,
                out_path=out_path,
            )
            print(f"ABLATION_WRITTEN: {out_path}", flush=True)
            return 0

        if args.mode == "stock-urban":
            out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / "stock_reference_urban_v2.json")
            run_stock_urban_reference(
                bridge,
                screenshot_dir=args.screenshot_dir,
                swarm_shot_dir=args.swarm_shot_dir,
                user_dir=args.user_dir,
                beamng_exe=args.beamng_exe,
                mcp_url=args.mcp_url,
                vehicle=args.vehicle,
                load_timeout=args.load_timeout,
                time_of_day=args.time_of_day,
                out_path=out_path,
            )
            print(f"STOCK_URBAN_WRITTEN: {out_path}", flush=True)
            return 0

        if args.mode in ("before-poses", "after-poses"):
            phase = "before" if args.mode == "before-poses" else "after"
            out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / "urban_corridor_poses.json")
            capture_locked_poses(
                bridge,
                phase=phase,
                screenshot_dir=args.screenshot_dir,
                swarm_shot_dir=args.swarm_shot_dir,
                poses_json=out_path,
                user_dir=args.user_dir,
                beamng_exe=args.beamng_exe,
                mcp_url=args.mcp_url,
                vehicle=args.vehicle,
                load_timeout=args.load_timeout,
                time_of_day=args.time_of_day,
                no_restart=bool(args.no_restart),
                clear_cache=bool(args.cold or phase == "after"),
                only_levels=args.only_level or None,
            )
            print(f"POSES_{phase.upper()}_WRITTEN: {out_path}", flush=True)
            return 0

        status = bridge.get("/status", timeout=10.0)
        wall_ready_s = 0.0
        if args.no_restart and status.get("running") and status.get("mcp_ready") and status.get("current_level") == args.level:
            mcp = BeamNgMcpClient(url=str(status.get("mcp_url") or args.mcp_url), timeout=15.0)
            if not mcp.initialize():
                raise RuntimeError("Failed to initialize MCP")
        else:
            mcp, wall_ready_s = _restart_and_connect(
                bridge,
                level_id=args.level,
                vehicle=args.vehicle,
                clear_cache=bool(args.cold),
                load_timeout=args.load_timeout,
                mcp_url=args.mcp_url,
                settle_s=4.5 if args.cold else 4.0,
            )

        if args.mode == "phase-b-regimes":
            out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / "urban_corridor_phase_b_regimes.json")
            ensure_safe_output_path(out_path)
            res = run_phase_b_regimes(
                mcp,
                level_id=args.level,
                wall_load_to_ready_s=wall_ready_s,
                user_dir=args.user_dir,
                time_of_day=args.time_of_day,
            )
            res["log_metrics"] = classify_beamng_log(args.user_dir / "beamng.log", args.user_dir, args.beamng_exe)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(anonymize_obj(res, args.user_dir, args.beamng_exe), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"PHASE_B_REGIMES_WRITTEN: {out_path}", flush=True)
            return 0

        if args.mode == "append-warm-a":
            out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / "perf_ablation_urban_ivanovo.json")
            append_warm_a_ablation(
                mcp,
                ablation_json=out_path,
                user_dir=args.user_dir,
                beamng_exe=args.beamng_exe,
                time_of_day=args.time_of_day,
            )
            print(f"ABLATION_WARM_A_UPDATED: {out_path}", flush=True)
            return 0

        if args.mode == "corridor-drive":
            out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / "urban_corridor_drive.json")
            ensure_safe_output_path(out_path)
            res = run_urban_corridor_drive(
                mcp,
                level_id=args.level,
                screenshot_dir=args.screenshot_dir,
                swarm_shot_dir=args.swarm_shot_dir,
                time_of_day=args.time_of_day,
            )
            res["wall_load_to_ready_s"] = wall_ready_s
            res["settings"] = inspect_settings(args.user_dir)
            res["log_metrics"] = classify_beamng_log(args.user_dir / "beamng.log", args.user_dir, args.beamng_exe)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(anonymize_obj(res, args.user_dir, args.beamng_exe), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"CORRIDOR_DRIVE_WRITTEN: {out_path}", flush=True)
            return 0

        if args.mode == "signal-obedience":
            out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / "urban_corridor_signals.json")
            ensure_safe_output_path(out_path)
            multi = run_multi_junction_signal_cycles(
                mcp,
                level_id=args.level,
                screenshot_dir=args.screenshot_dir,
                time_of_day=args.time_of_day,
            )
            obed = run_ai_signal_obedience_test(
                mcp,
                level_id=args.level,
                screenshot_dir=args.screenshot_dir,
                swarm_shot_dir=args.swarm_shot_dir,
            )
            payload = {"timestamp_utc": datetime.now(UTC).isoformat(), "multi_junction": multi, "ai_obedience": obed}
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(anonymize_obj(payload, args.user_dir, args.beamng_exe), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"SIGNALS_REPORT_WRITTEN: {out_path}", flush=True)
            return 0
    finally:
        if not args.keep_running:
            with contextlib.suppress(Exception):
                bridge.post("/beamng/stop", timeout=25.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
