"""Standalone Host-Bridge live QA runner for the RusNG 2-sector streaming prototype.

Packages ``sector_0_0`` and ``sector_1_0`` (configurable 2 km or 4 km size) with
SHA-256 manifest verification, builds ``build/levels/rusng_stream_proto`` with the
camelCase ``rusngStreamProto.lua`` extension, and (in live mode) drives a vehicle
continuously across the ``sector_0_0 -> sector_1_0`` seam through
``scripts/beamng_host_bridge.py`` and BeamNG HTTP MCP with ZERO loading screens.

Answers all 5 unverified BeamNG 0.41 questions from
``docs/research/seamless_streaming_prototype.md`` §3.3:
  1. ``TerrainBlock:importMaps()`` + ``be:reloadCollision()`` latency & stability
  2. ``veh:setClusterPosRelRot(-1, pos, quat)`` delta & velocity/damage preservation
  3. ``DecalRoad`` / ``GroundCover`` re-projection after swapped/shifted TerrainBlock
  4. ``map.reset(customMapNodes)`` latency & cross-seam ``map.getPath`` connectivity
  5. Repeated ``TSStatic``/``PrefabV2`` create/delete soak VRAM/RAM growth & budget errors

Usage:
  # Offline dry-run (NO BeamNG launch, NO bridge connection):
  python scripts/qa_stream_2sector_proto.py --dry-run

  # Live run (requires ``beamng_host_bridge.py serve`` running outside Antigravity):
  python scripts/qa_stream_2sector_proto.py --sector-size-m 4000 --soak-cycles 10
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
for _p in (SCRIPTS_DIR, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from beamng_host_bridge import BeamNgBridgeClient, find_active_mcp  # noqa: E402
from benchmark_level import DEFAULT_USER_DIR, BeamNgMcpClient, query_nvidia_smi  # noqa: E402

from ivanovo2beam.streaming.lua_streamer import (  # noqa: E402
    LUA_EXTENSION_FILENAME,
    REQUIRED_PROBE_KEYS,
    LuaStreamerConfig,
    generate_lua_streamer,
)
from ivanovo2beam.streaming.sector_pack import (  # noqa: E402
    SectorPackConfig,
    build_proto_level,
    validate_sector_cache,
)

DEFAULT_LEVEL_ID = "rusng_stream_proto"
DEFAULT_OUT_JSON = REPO_ROOT / ".scratch" / "wave5_qa" / "stream_2sector_proto.json"
DEFAULT_SHOTS_DIR = REPO_ROOT / ".scratch" / "wave5_qa" / "stream_2sector_shots"

#: Static BeamNG 0.41.0.0.332972 API audit findings (read-only inspection).
BEAMNG_041_STATIC_API_AUDIT: dict[str, dict[str, Any]] = {
    "terrain_import_maps": {
        "exists_in_041": True,
        "exe_occurrences": 1,
        "lua_refs": [
            "lua/ge/extensions/editor/terrainEditor.lua:1277",
            "lua/ge/extensions/util/terrainGenerator.lua:463",
        ],
        "signature": "terrBlock:importMaps(heightMapPath, metersPerPixel, heightScale, holeMapPath, materials, textureMaps, flipYAxis)",
    },
    "be_reload_collision": {
        "exists_in_041": True,
        "exe_occurrences": 1,
        "lua_refs": [
            "lua/ge/extensions/core/dynamicProps.lua:95",
            "lua/ge/extensions/core/dynamicProps.lua:293",
            "lua/ge/extensions/core/environment.lua:1804",
            "lua/ge/extensions/util/terrainGenerator.lua:101",
        ],
        "signature": "be:reloadCollision([bool], [bool])",
    },
    "be_reload_static_collision": {
        "exists_in_041": True,
        "exe_occurrences": 1,
        "lua_refs": [],
        "note": "Present in C++ exe binary only; 0 call sites in unpacked lua/.",
    },
    "veh_set_cluster_pos_rel_rot": {
        "exists_in_041": True,
        "exe_occurrences": 1,
        "lua_refs": [
            "lua/ge/spawn.lua:535",
            "lua/ge/server/commands.lua:134",
        ],
        "signature": "veh:setClusterPosRelRot(nodeId, x, y, z, qx, qy, qz, qw) -- -1 shifts all clusters",
        "note": "spawn.lua:536 calls applyClusterVelocityScaleAdd(...,0,0,0,0) to zero velocity; streamer omits that call.",
    },
    "veh_set_position_no_physics_reset": {
        "exists_in_041": True,
        "exe_occurrences": 1,
        "lua_refs": [],
        "note": "Present in C++ exe binary only; 0 call sites in unpacked lua/.",
    },
    "core_camera_shift": {
        "exists_in_041": True,
        "lua_refs": [
            "lua/ge/extensions/core/camera.lua:1430 (setPosition)",
            "lua/ge/extensions/core/camera.lua:1761 (setPosRot)",
            "lua/ge/extensions/core/camera.lua:1540 (resetCamera)",
            "lua/ge/extensions/core/camera.lua:2139 (getPosition)",
        ],
    },
    "prefab_v2_and_tsstatic": {
        "exists_in_041": True,
        "prefab_v2_exe_occurrences": 53,
        "load_prefab_v2_template_in_exe": False,
        "lua_refs": [
            "lua/ge/ge_utils.lua:710 (loadPrefabv2Template - Lua global)",
            "lua/ge/ge_utils.lua:744 (spawnPrefab - Lua global)",
            "lua/ge/main.lua:1725 (PrefabV2():load/registerObject/spawn/delete)",
        ],
        "caveat": "ge_utils.lua:760-773 string.match regex breaks on negative/float pos strings; call prefab:spawn(name, vec3, QuatF, vec3) directly.",
    },
    "map_reset_navgraph": {
        "exists_in_041": True,
        "lua_refs": [
            "lua/ge/map.lua:2511 (loadMap(customMapNodes))",
            "lua/ge/map.lua:2528 (map.nodes = customMapNodes; convertToSingleSided())",
            "lua/ge/map.lua:3979 (M.reset = loadMap)",
        ],
    },
    "loading_screen_guard": {
        "exists_in_041": True,
        "lua_refs": [
            "lua/ge/extensions/core/gamestate.lua:101 (requestEnterLoadingScreen)",
            "lua/ge/extensions/core/gamestate.lua:244 (M.requestEnterLoadingScreen)",
        ],
    },
}


def _anonymize_path(value: str) -> str:
    """Redact local Windows username segments before writing JSON reports."""
    return re.sub(r"([A-Za-z]:[\\/]+Users[\\/]+)[^\\/]+", r"\1<user>", value)


def _sample_process_ram_mib() -> dict[str, float | None]:
    """Query BeamNG.drive.x64 WorkingSet and PrivateMemorySize in MiB."""
    if sys.platform != "win32":
        return {"working_set_mib": None, "private_mib": None}
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "Get-Process -Name 'BeamNG.drive.x64' -ErrorAction SilentlyContinue | "
                    "Select-Object -First 1 WorkingSet64,PrivateMemorySize64 | ConvertTo-Json"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        raw = proc.stdout.strip()
        if not raw:
            return {"working_set_mib": None, "private_mib": None}
        data = json.loads(raw)
        ws = float(data.get("WorkingSet64", 0)) / (1024 * 1024)
        pv = float(data.get("PrivateMemorySize64", 0)) / (1024 * 1024)
        return {"working_set_mib": round(ws, 2), "private_mib": round(pv, 2)}
    except Exception:
        return {"working_set_mib": None, "private_mib": None}


def _sample_vram_mib() -> float | None:
    try:
        info = query_nvidia_smi()
        if isinstance(info, dict):
            for key in ("vram_used_mib", "memory_used_mib", "used_mib"):
                val = info.get(key)
                if val is not None:
                    return round(float(val), 2)
    except Exception:
        pass
    return None


def _run_lua_json(mcp: BeamNgMcpClient, code: str) -> Any:
    raw = mcp.call_tool("run_lua", {"code": code}).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"raw": raw}


def _snap_screenshot(mcp: BeamNgMcpClient, out_dir: Path, filename: str, summary: str) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = mcp.call_tool("screenshot", {"jpg": False}).strip().strip('"')
    try:
        src = Path(json.loads(raw).get("path", raw))
    except Exception:
        src = Path(raw)
    for _ in range(35):
        if src.is_file() and src.stat().st_size > 0:
            break
        time.sleep(0.2)
    dst = out_dir / filename
    if src.is_file():
        shutil.copy2(src, dst)
        print(f"Screenshot: {dst.name} | {summary}", flush=True)
        return str(dst)
    print(f"WARN: Screenshot missing at {src}", flush=True)
    return ""


def _set_camera_look_at(
    mcp: BeamNgMcpClient,
    cam_pos: tuple[float, float, float],
    target_pos: tuple[float, float, float],
    fov: float = 60.0,
) -> None:
    dx = target_pos[0] - cam_pos[0]
    dy = target_pos[1] - cam_pos[1]
    dz = target_pos[2] - cam_pos[2]
    lua = (
        f"local q = quatFromDir(vec3({dx},{dy},{dz}):normalized(), vec3(0,0,1)); "
        "return jsonEncode({x=q.x,y=q.y,z=q.z,w=q.w})"
    )
    rot = _run_lua_json(mcp, lua)
    with contextlib.suppress(Exception):
        mcp.call_tool(
            "set_free_camera",
            {"pos": {"x": cam_pos[0], "y": cam_pos[1], "z": cam_pos[2]}, "rot": rot, "fov": fov},
        )
    time.sleep(0.6)


def _check_beamng_log_for_budget_errors(user_dir: Path) -> dict[str, Any]:
    log_path = user_dir / "beamng.log"
    if not log_path.is_file():
        return {"log_exists": False, "buffer_budget_errors": 0, "error_lines": 0}
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    budget = sum(1 for ln in lines if "buffer budget exceeded" in ln.lower())
    errs = sum(1 for ln in lines if "|E|" in ln)
    stream_errs = [ln[:200] for ln in lines if "rusngStreamProto" in ln and "|E|" in ln]
    return {
        "log_exists": True,
        "buffer_budget_errors": budget,
        "error_lines": errs,
        "rusng_stream_proto_errors": stream_errs[-20:],
    }


def build_and_validate_proto(
    *,
    level_id: str,
    build_root: Path,
    sector_size_m: float,
    grid_size: int,
    rebase_threshold_m: float,
) -> dict[str, Any]:
    """Pack 2 sectors, emit ``rusngStreamProto.lua``, build level, and validate SHA-256."""
    pack_cfg = SectorPackConfig(
        size_m=sector_size_m,
        grid_size=grid_size,
        region_id=level_id,
    )
    lua_cfg = LuaStreamerConfig(
        level_id=level_id,
        sector_size_m=sector_size_m,
        grid_size=grid_size,
        base_z=pack_cfg.base_z,
        max_height=pack_cfg.max_height,
        rebase_threshold_m=rebase_threshold_m,
    )
    lua_src = generate_lua_streamer(lua_cfg)
    level_dir = build_root / level_id
    build_info = build_proto_level(
        level_dir,
        lua_extension_source=lua_src,
        level_id=level_id,
        pack_config=pack_cfg,
    )
    validation = validate_sector_cache(build_info["cache_dir"])
    if not validation.ok:
        raise RuntimeError(f"Sector cache validation failed: {validation.errors}")
    return {
        "build": build_info,
        "validation": {
            "ok": validation.ok,
            "checked_files": validation.checked_files,
            "missing_files": list(validation.missing_files),
            "mismatched_files": list(validation.mismatched_files),
            "seam": (
                None
                if validation.seam is None
                else {
                    "max_dz_m": validation.seam.max_dz_m,
                    "max_du16": validation.seam.max_du16,
                    "layer_mismatches": validation.seam.layer_mismatches,
                    "road_endpoint_gap_m": validation.seam.road_endpoint_gap_m,
                    "nav_seam_node_id": validation.seam.nav_seam_node_id,
                    "nav_connected": validation.seam.nav_connected,
                    "ok": validation.seam.ok,
                }
            ),
            "errors": list(validation.errors),
        },
        "lua_filename": LUA_EXTENSION_FILENAME,
        "lua_required_probe_keys": list(REQUIRED_PROBE_KEYS),
        "lua_bytes": len(lua_src.encode("utf-8")),
    }


def _pending_questions_skeleton() -> dict[str, Any]:
    return {
        "q1_import_maps_reload_collision": {
            "status": "pending_live",
            "question": "Runtime TerrainBlock:importMaps() + be:reloadCollision() latency and stability on BeamNG 0.41.0.0.332972.",
        },
        "q2_set_cluster_pos_rel_rot": {
            "status": "pending_live",
            "question": "Existence and exact behavior of veh:setClusterPosRelRot(-1, pos, quat) in 0.41 (velocity, damage, suspension preservation).",
        },
        "q3_decal_road_ground_cover_reprojection": {
            "status": "pending_live",
            "question": "Whether DecalRoads and GroundCover re-project cleanly onto a swapped/shifted TerrainBlock.",
        },
        "q4_map_reset_navgraph_scaling": {
            "status": "pending_live",
            "question": "Whether map.reset(nodes) updates rolling navgraph cleanly with connected cross-seam pathing.",
        },
        "q5_prefab_tsstatic_soak_leak": {
            "status": "pending_live",
            "question": "Whether repeated TSStatic/PrefabV2 create/delete cycles leak VRAM/RAM or hit buffer budget exceeded.",
        },
    }


def run_live_qa(args: argparse.Namespace, prep: dict[str, Any]) -> dict[str, Any]:
    """Install and run live BeamNG 0.41 checks exclusively via the Host Bridge."""
    level_id = args.level_id
    bridge = BeamNgBridgeClient()
    status = bridge.get("/status")
    print(f"Bridge status: running={status.get('running')} mcp_ready={status.get('mcp_ready')}", flush=True)

    # Deploy rusngStreamProto.lua into BeamNG userdir/lua/ge/extensions/ so extensions.load resolves it.
    ext_src = Path(prep["build"]["level_dir"]) / "lua" / "ge" / "extensions" / "rusngStreamProto.lua"
    ext_dst = Path(args.user_dir) / "lua" / "ge" / "extensions" / "rusngStreamProto.lua"
    if ext_src.is_file():
        ext_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ext_src, ext_dst)
        print(f"Deployed Lua extension: {ext_dst}", flush=True)

    # Install built level and restart BeamNG via host bridge.
    restart_res = bridge.post(
        "/beamng/restart",
        {
            "level_id": level_id,
            "vehicle": args.vehicle,
            "install": True,
            "clear_cache": True,
            "wait_ready": True,
            "timeout_s": args.timeout_s,
        },
        timeout=args.timeout_s + 60.0,
    )
    print(f"BeamNG started on {level_id}: {restart_res.get('start', {}).get('wall_ready_s')}s", flush=True)

    mcp_url, mcp = find_active_mcp()
    if mcp is None:
        raise RuntimeError("BeamNG MCP not reachable after host-bridge restart")
    print(f"Connected MCP: {mcp_url}", flush=True)

    # Wait briefly for extension load and vehicle settle.
    time.sleep(2.0)
    _run_lua_json(mcp, "extensions.load('rusngStreamProto'); return jsonEncode({ok=true})")
    api_probe = _run_lua_json(mcp, "return jsonEncode(rusngStreamProto.probeApis())")

    shots_dir = Path(args.shots_dir)
    screenshots: dict[str, str] = {}

    # Sample baseline memory before streaming ops.
    ram_before = _sample_process_ram_mib()
    vram_before = _sample_vram_mib()

    # Screenshot 1: approach to seam (sector_0_0).
    screenshots["01_pre_seam"] = _snap_screenshot(mcp, shots_dir, "01_pre_seam.png", "Pre-seam approach in sector_0_0")

    # Drive continuously east toward/across seam with throttle autopilot (no loading screen).
    drive_samples: list[dict[str, Any]] = []
    _run_lua_json(
        mcp,
        "local v = be:getPlayerVehicle(0); if v then v:queueLuaCommand(\"input.event('throttle', 0.65, 1)\") end; return jsonEncode({ok=v~=nil})",
    )
    seam_x = float(args.sector_size_m)
    crossed_seam = False
    t_drive0 = time.perf_counter()
    while (time.perf_counter() - t_drive0) < args.drive_timeout_s:
        sample = _run_lua_json(
            mcp,
            (
                "local v = be:getPlayerVehicle(0); if not v then return jsonEncode({veh=false}) end; "
                "local p = v:getPosition(); local vel = v:getVelocity(); "
                "local gz = rusngStreamProto.castGroundZ(p.x, p.y, p.z + 20.0); "
                "return jsonEncode({veh=true, x=p.x, y=p.y, z=p.z, vx=vel.x, vy=vel.y, gz=gz})"
            ),
        )
        if sample.get("veh"):
            drive_samples.append(sample)
            if float(sample.get("x", 0.0)) >= seam_x + 25.0:
                crossed_seam = True
                break
        time.sleep(0.25)

    # Cut throttle gently after crossing / timeout.
    _run_lua_json(
        mcp,
        "local v = be:getPlayerVehicle(0); if v then v:queueLuaCommand(\"input.event('throttle', 0.0, 1)\") end; return jsonEncode({ok=true})",
    )

    # Q1: Runtime TerrainBlock:importMaps() + be:reloadCollision() swap.
    q1_swap = _run_lua_json(mcp, 'return jsonEncode(rusngStreamProto.swapTerrainSector("sector_1_0", true))')
    time.sleep(0.5)
    screenshots["02_seam_ground"] = _snap_screenshot(mcp, shots_dir, "02_seam_ground.png", "Post-swap ground view at seam")

    # Aerial seam check (Q3 visual check).
    _set_camera_look_at(mcp, (seam_x - 80.0, seam_x * 0.5 - 60.0, 185.0), (seam_x, seam_x * 0.5, 114.0))
    screenshots["03_seam_aerial"] = _snap_screenshot(mcp, shots_dir, "03_seam_aerial.png", "Aerial view across sector_0_0 | sector_1_0 seam")
    _run_lua_json(mcp, "if core_camera and core_camera.setByName then core_camera.setByName(0, 'orbit', false) end; return jsonEncode({ok=true})")

    # Q4: Rolling navgraph update across both sectors via map.reset(customMapNodes).
    q4_nav = _run_lua_json(
        mcp,
        'return jsonEncode(rusngStreamProto.updateNavgraphWindow({"sector_0_0", "sector_1_0"}))',
    )

    # Q2: Atomic Floating Origin shift via veh:setClusterPosRelRot(-1, ...).
    q2_shift = _run_lua_json(
        mcp,
        f"return jsonEncode(rusngStreamProto.applyOriginShift({float(args.rebase_threshold_m)}, 0.0, 0.0))",
    )
    time.sleep(0.5)
    screenshots["04_post_shift"] = _snap_screenshot(mcp, shots_dir, "04_post_shift.png", "Post Floating Origin rebase view")

    # Q5: Repeated TSStatic create/delete soak (+ PrefabV2 API probe).
    soak_runs: list[dict[str, Any]] = []
    ram_soak_start = _sample_process_ram_mib()
    vram_soak_start = _sample_vram_mib()
    for cycle in range(max(1, int(args.soak_cycles))):
        target = "sector_0_0" if (cycle % 2 == 0) else "sector_1_0"
        prev = "sector_1_0" if (cycle % 2 == 0) else "sector_0_0"
        res = _run_lua_json(mcp, f'return jsonEncode(rusngStreamProto.swapSectorObjects("{target}", "{prev}"))')
        soak_runs.append(res)
        time.sleep(0.15)
    ram_soak_end = _sample_process_ram_mib()
    vram_soak_end = _sample_vram_mib()
    screenshots["05_soak_after"] = _snap_screenshot(mcp, shots_dir, "05_soak_after.png", "After object swap soak cycles")

    final_metrics = _run_lua_json(mcp, "return rusngStreamProto.getMetricsJson()")
    log_check = _check_beamng_log_for_budget_errors(Path(args.user_dir))

    ram_growth_mib = None
    if ram_soak_start["working_set_mib"] is not None and ram_soak_end["working_set_mib"] is not None:
        ram_growth_mib = round(ram_soak_end["working_set_mib"] - ram_soak_start["working_set_mib"], 2)
    vram_growth_mib = None
    if vram_soak_start is not None and vram_soak_end is not None:
        vram_growth_mib = round(vram_soak_end - vram_soak_start, 2)

    return {
        "mode": "live",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "level_id": level_id,
        "mcp_url": mcp_url,
        "crossed_seam_driving": crossed_seam,
        "drive_sample_count": len(drive_samples),
        "loading_screen_triggers": final_metrics.get("loadingScreenTriggers", -1),
        "metrics": final_metrics,
        "api_probe": api_probe,
        "static_api_audit_041": BEAMNG_041_STATIC_API_AUDIT,
        "questions_3_3": {
            "q1_import_maps_reload_collision": {
                "status": "measured_live",
                "result": q1_swap,
                "terrain_swap_ms": final_metrics.get("terrain_swap_ms"),
                "reload_collision_ms": final_metrics.get("reload_collision_ms"),
            },
            "q2_set_cluster_pos_rel_rot": {
                "status": "measured_live",
                "result": q2_shift,
                "veh_pre_post_delta": final_metrics.get("veh_pre_post_delta"),
                "camera_delta": final_metrics.get("camera_delta"),
                "velocity_delta": final_metrics.get("velocityDelta"),
                "damage_delta": final_metrics.get("damageDelta"),
            },
            "q3_decal_road_ground_cover_reprojection": {
                "status": "measured_live",
                "ground_cover_count": final_metrics.get("groundCoverCount"),
                "seam_raycast_dz": final_metrics.get("seamRaycastDz"),
                "raycast_hits": final_metrics.get("raycastHits"),
                "raycast_misses": final_metrics.get("raycastMisses"),
            },
            "q4_map_reset_navgraph_scaling": {
                "status": "measured_live",
                "result": q4_nav,
                "navgraph_reset_ms": final_metrics.get("navgraph_reset_ms"),
                "nav_seam_connected": final_metrics.get("navSeamConnected"),
            },
            "q5_prefab_tsstatic_soak_leak": {
                "status": "measured_live",
                "soak_cycles": int(args.soak_cycles),
                "ram_before_mib": ram_before,
                "ram_soak_start_mib": ram_soak_start,
                "ram_soak_end_mib": ram_soak_end,
                "ram_growth_mib": ram_growth_mib,
                "vram_before_mib": vram_before,
                "vram_soak_start_mib": vram_soak_start,
                "vram_soak_end_mib": vram_soak_end,
                "vram_growth_mib": vram_growth_mib,
                "buffer_budget_errors": log_check.get("buffer_budget_errors", 0),
                "last_swap": soak_runs[-1] if soak_runs else None,
            },
        },
        "screenshots": screenshots,
        "log_check": log_check,
        "prep": prep,
    }


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, str):
        return _anonymize_path(obj)
    if isinstance(obj, Path):
        return _anonymize_path(str(obj))
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RusNG 2-sector seamless streaming live QA runner (BeamNG 0.41 via Host Bridge)"
    )
    parser.add_argument("--level-id", default=DEFAULT_LEVEL_ID, help="Prototype level identifier")
    parser.add_argument("--build-root", type=Path, default=REPO_ROOT / "build" / "levels", help="Directory where proto level is generated")
    parser.add_argument("--sector-size-m", type=float, default=4_000.0, choices=(2_000.0, 4_000.0), help="Metric edge size of each adjacent sector")
    parser.add_argument("--grid-size", type=int, default=512, help="Power-of-2 terrain grid vertices per side (e.g. 256, 512, 1024)")
    parser.add_argument("--rebase-threshold-m", type=float, default=2_000.0, help="Floating Origin shift distance for prototype stress test")
    parser.add_argument("--vehicle", default="etk800", help="BeamNG vehicle model to spawn")
    parser.add_argument("--soak-cycles", type=int, default=10, help="A<->B object swap cycles for leak soak")
    parser.add_argument("--drive-timeout-s", type=float, default=25.0, help="Max seconds driving across seam before proceeding")
    parser.add_argument("--timeout-s", type=float, default=150.0, help="Max seconds waiting for BeamNG worldReadyState")
    parser.add_argument("--user-dir", type=Path, default=DEFAULT_USER_DIR, help="BeamNG user directory containing beamng.log")
    parser.add_argument("--shots-dir", type=Path, default=DEFAULT_SHOTS_DIR, help="Directory for seam/post-shift screenshots")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON, help="Output JSON report path")
    parser.add_argument("--dry-run", action="store_true", help="Pack, build, and validate offline without contacting Host Bridge or launching BeamNG")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    prep = build_and_validate_proto(
        level_id=args.level_id,
        build_root=args.build_root,
        sector_size_m=args.sector_size_m,
        grid_size=args.grid_size,
        rebase_threshold_m=args.rebase_threshold_m,
    )

    if args.dry_run:
        report: dict[str, Any] = {
            "mode": "dry_run",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "level_id": args.level_id,
            "beamng_launched": False,
            "host_bridge_contacted": False,
            "static_api_audit_041": BEAMNG_041_STATIC_API_AUDIT,
            "questions_3_3": _pending_questions_skeleton(),
            "prep": prep,
            "planned_live_steps": [
                "POST /beamng/restart with rusng_stream_proto (install=true, clear_cache=true, wait_ready=true)",
                "Load rusngStreamProto.lua and run probeApis()",
                "Drive continuously across sector_0_0 -> sector_1_0 seam with 0 loading screens",
                "Run swapTerrainSector('sector_1_0', true) measuring terrain_swap_ms + reload_collision_ms",
                "Run updateNavgraphWindow({'sector_0_0','sector_1_0'}) measuring navgraph_reset_ms + map.getPath",
                "Trigger applyOriginShift() measuring veh_pre_post_delta, camera_delta, velocity_delta, damage_delta",
                f"Run {args.soak_cycles}x A<->B swapSectorObjects soak measuring RAM/VRAM growth + buffer budget errors",
                "Capture 5 screenshots (pre-seam, seam ground, seam aerial, post-shift, soak after)",
            ],
        }
    else:
        report = run_live_qa(args, prep)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize_for_json(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Report written: {out_path} (mode={report['mode']})", flush=True)
    if os.environ.get("RUSNG_PRINT_REPORT") == "1":
        print(json.dumps(_sanitize_for_json(report), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
