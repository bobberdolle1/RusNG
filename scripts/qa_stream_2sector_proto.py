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

from ivanovo2beam.streaming.ground_tiles import ROAD_RIBBON_Z_OFFSET_M  # noqa: E402
from ivanovo2beam.streaming.lua_streamer import (  # noqa: E402
    LUA_EXTENSION_FILENAME,
    REQUIRED_PROBE_KEYS,
    LuaStreamerConfig,
    generate_lua_streamer,
)
from ivanovo2beam.streaming.sector_pack import (  # noqa: E402
    SectorPackConfig,
    build_proto_level,
    r152_centerline_y,
    r152_elevation_m,
    validate_sector_cache,
)

DEFAULT_LEVEL_ID = "rusng_stream_proto"
CURRENT_USER_DIR = (
    Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    / "BeamNG"
    / "BeamNG.drive"
    / "current"
)
DEFAULT_OUT_JSON = REPO_ROOT / ".scratch" / "wave5_qa" / "stream_2sector_proto.json"
DEFAULT_SHOTS_DIR = REPO_ROOT / ".scratch" / "wave5_qa" / "stream_2sector_shots"
MIN_BEAMNG_RAM_MIB = 500.0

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


def resolve_user_dir(explicit: Path | None) -> Path:
    """Resolve active BeamNG user dir; honor explicit ``--user-dir`` when provided."""
    if explicit is not None:
        return Path(explicit)
    cur_log = CURRENT_USER_DIR / "beamng.log"
    def_log = DEFAULT_USER_DIR / "beamng.log"
    if cur_log.is_file():
        if not def_log.is_file():
            return CURRENT_USER_DIR
        try:
            if cur_log.stat().st_mtime > def_log.stat().st_mtime:
                return CURRENT_USER_DIR
        except OSError:
            pass
    return DEFAULT_USER_DIR


def _sample_process_ram_mib() -> dict[str, Any]:
    """Query BeamNG.drive.x64 WorkingSet and PrivateMemorySize in MiB."""
    if sys.platform != "win32":
        return {"process_name": None, "working_set_mib": None, "private_mib": None}
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "Get-Process -ErrorAction SilentlyContinue | "
                    "Where-Object { $_.ProcessName -eq 'BeamNG.drive.x64' -or $_.ProcessName -like '*BeamNG.drive*' } | "
                    "Sort-Object WorkingSet64 -Descending | "
                    "Select-Object -First 1 ProcessName,WorkingSet64,PrivateMemorySize64 | ConvertTo-Json"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        raw = proc.stdout.strip()
        if not raw:
            return {"process_name": None, "working_set_mib": None, "private_mib": None}
        data = json.loads(raw)
        if isinstance(data, list):
            data = data[0] if data else {}
        name = data.get("ProcessName")
        ws = float(data.get("WorkingSet64", 0)) / (1024 * 1024)
        pv = float(data.get("PrivateMemorySize64", 0)) / (1024 * 1024)
        if ws <= MIN_BEAMNG_RAM_MIB:
            return {"process_name": name, "working_set_mib": None, "private_mib": None}
        return {"process_name": name, "working_set_mib": round(ws, 2), "private_mib": round(pv, 2)}
    except Exception:
        return {"process_name": None, "working_set_mib": None, "private_mib": None}


def evaluate_crossed_seam_driving(
    drive_samples: list[dict[str, Any]],
    ground_models_seen: set[str] | list[str] | tuple[str, ...],
    *,
    seam_x: float,
    base_z: float,
) -> tuple[bool, dict[str, Any]]:
    """Apply strict ``crossed_seam_driving`` validity gates."""
    count = len(drive_samples)
    first_wx = float(drive_samples[0].get("wx", float("inf"))) if drive_samples else None
    last_wx = float(drive_samples[-1].get("wx", float("-inf"))) if drive_samples else None
    min_z = min((float(s.get("z", float("-inf"))) for s in drive_samples), default=None)
    gm_upper = {str(g).strip().upper() for g in ground_models_seen if str(g).strip()}
    has_asphalt = "ASPHALT" in gm_upper

    checks = {
        "enough_samples": count >= 10,
        "started_before_seam": first_wx is not None and first_wx < (seam_x - 150.0),
        "finished_past_seam": last_wx is not None and last_wx >= (seam_x + 50.0),
        "above_base_z": min_z is not None and min_z > base_z,
        "asphalt_contact": has_asphalt,
    }
    passed = all(checks.values())
    details: dict[str, Any] = {
        "ok": passed,
        "sample_count": count,
        "first_wx": first_wx,
        "last_wx": last_wx,
        "min_z": min_z,
        "has_asphalt": has_asphalt,
        "checks": checks,
    }
    return passed, details


def validate_chunk_collision_probe(
    probe: dict[str, Any],
    *,
    sector_size_m: float,
    base_z: float,
    road_z_offset_m: float = ROAD_RIBBON_Z_OFFSET_M,
    tol_m: float = 1.5,
) -> dict[str, Any]:
    """Validate ``probeChunkCollision`` hitZ sits within ``tol_m`` of expected road height."""
    pos = probe.get("probeWorldPos") or []
    expected_z: float | None = None
    if len(pos) >= 2:
        px, py = float(pos[0]), float(pos[1])
        expected_z = float(r152_elevation_m(px, py, base_z=base_z, size_m=sector_size_m)) + float(road_z_offset_m)

    hit_z: float | None = None
    method = str(probe.get("recommendedMethod", "none"))
    if method in ("immediate", "reloadStaticCollision", "reloadCollision"):
        sub = probe.get(method) or {}
        if sub.get("hit") and sub.get("hitZ") is not None:
            hit_z = float(sub["hitZ"])
    if hit_z is None:
        for cand in ("immediate", "reloadStaticCollision", "reloadCollision"):
            sub = probe.get(cand) or {}
            if sub.get("hit") and sub.get("hitZ") is not None:
                hit_z = float(sub["hitZ"])
                break

    err_m: float | None = None
    hit_z_valid = False
    if expected_z is not None and hit_z is not None and hit_z != 0.0:
        err_m = round(abs(hit_z - expected_z), 4)
        hit_z_valid = err_m <= tol_m

    return {
        "expected_road_z": round(expected_z, 4) if expected_z is not None else None,
        "hit_z": round(hit_z, 4) if hit_z is not None else None,
        "hit_z_error_m": err_m,
        "hit_z_valid": hit_z_valid,
        "tolerance_m": tol_m,
    }


def _wait_for_rebase_settled(mcp: BeamNgMcpClient, timeout_s: float = 0.5) -> bool:
    """Poll ``rusngStreamProto.isRebaseSettled()`` up to ``timeout_s``."""
    deadline = time.perf_counter() + max(0.05, float(timeout_s))
    while time.perf_counter() < deadline:
        res = _run_lua_json(mcp, "return jsonEncode({settled=rusngStreamProto.isRebaseSettled()})")
        if res.get("settled") is True:
            return True
        time.sleep(0.05)
    return False


def _align_vehicle_to_ribbon_tangent(
    mcp: BeamNgMcpClient,
    *,
    spawn_x: float,
    sector_size_m: float,
    base_z: float,
) -> dict[str, Any]:
    """Place player vehicle strictly on the +X centerline tangent of the P152 ASPHALT ribbon."""
    sy = float(r152_centerline_y(spawn_x, sector_size_m, 0.0))
    y_prev = float(r152_centerline_y(spawn_x - 5.0, sector_size_m, 0.0))
    y_next = float(r152_centerline_y(spawn_x + 5.0, sector_size_m, 0.0))
    dy_dx = (y_next - y_prev) / 10.0
    z_prev = float(r152_elevation_m(spawn_x - 5.0, y_prev, base_z=base_z, size_m=sector_size_m))
    z_next = float(r152_elevation_m(spawn_x + 5.0, y_next, base_z=base_z, size_m=sector_size_m))
    dz_dx = (z_next - z_prev) / 10.0
    fallback_z = float(r152_elevation_m(spawn_x, sy, base_z=base_z, size_m=sector_size_m)) + ROAD_RIBBON_Z_OFFSET_M
    # BeamNG vehicle local forward axis is -Y, so orient -Y along the +X tangent (+1, dy_dx, dz_dx).
    lua = (
        "local v = be:getPlayerVehicle(0); if not v then return jsonEncode({ok=false, err='no vehicle'}) end; "
        f"local sx, sy = {spawn_x:.4f}, {sy:.4f}; "
        f"local gz = rusngStreamProto.castGroundZ(sx, sy, 220.0) or {fallback_z:.4f}; "
        "local sz = gz + 0.35; "
        f"local fwd = vec3({-1.0:.6f}, {-dy_dx:.6f}, {-dz_dx:.6f}):normalized(); "
        "local q = quatFromDir(fwd, vec3(0, 0, 1)); "
        "v:setPosRot(sx, sy, sz, q.x, q.y, q.z, q.w); "
        "v:queueLuaCommand(\"input.event('parkingbrake', 0, 1); input.event('brake', 0, 1); if controller and controller.mainController and controller.mainController.setGearboxMode then controller.mainController.setGearboxMode('arcade') end\"); "
        "return jsonEncode({ok=true, x=sx, y=sy, z=sz, gz=gz})"
    )
    return _run_lua_json(mcp, lua)


def _settle_vehicle_and_start_ai(
    mcp: BeamNgMcpClient,
    approach_node: str,
    seam_node: str,
    target_node: str,
    *,
    waypoints: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Wait until vehicle rests on the road ribbon, sync navgraph safely, then engage ``ai.driveUsingPath``."""
    settle_deadline = time.perf_counter() + 2.5
    settled = False
    while time.perf_counter() < settle_deadline:
        st = _run_lua_json(
            mcp,
            (
                "local v = be:getPlayerVehicle(0); if not v then return jsonEncode({ok=false}) end; "
                "local p = v:getPosition(); local vel = v:getVelocity(); "
                "local gz = rusngStreamProto.castGroundZ(p.x, p.y, p.z + 5.0); "
                "local nearGround = gz ~= nil and math.abs(p.z - gz) <= 1.8; "
                "return jsonEncode({ok=true, nearGround=nearGround, vz=math.abs(vel.z), mapObj=(map and map.objects and map.objects[v:getID()] ~= nil) or false})"
            ),
        )
        if st.get("ok") and st.get("nearGround") and float(st.get("vz", 99.0)) < 0.75:
            settled = True
            break
        time.sleep(0.15)

    # Push the fresh navgraph mailbox via GE map.request(vehId, -1) instead of forcing
    # mapmgr.setMap before the vehicle mailbox is populated (avoids mapmgr.lua:235 nil edge errors).
    _run_lua_json(
        mcp,
        (
            "local v = be:getPlayerVehicle(0); if not v then return jsonEncode({ok=false}) end; "
            "if map and map.request then map.request(v:getID(), -1) end; "
            "return jsonEncode({ok=true, serial=map and map.buildSerial or nil})"
        ),
    )
    time.sleep(0.45)

    wp_list = list(waypoints) if waypoints else [approach_node, seam_node, target_node]
    wp_lua = ",".join(f"'{wp}'" for wp in wp_list)
    drive_lua = (
        "local v = be:getPlayerVehicle(0); if not v then return jsonEncode({ok=false, err='no vehicle'}) end; "
        "v:queueLuaCommand(\"input.event('parkingbrake', 0, 1); input.event('brake', 0, 1); if controller and controller.mainController and controller.mainController.setGearboxMode then controller.mainController.setGearboxMode('arcade') end\"); "
        f"local ok, err = pcall(function() v:queueLuaCommand(\"ai.setSpeed(16); ai.setSpeedMode('limit'); ai.driveUsingPath{{wpTargetList={{{wp_lua}}}, noOfLaps=1, routeSpeed=16, routeSpeedMode='limit', driveInLane='off'}}\") end); "
        "return jsonEncode({ok=ok, err=err and tostring(err) or nil})"
    )
    res = _run_lua_json(mcp, drive_lua)
    if not res.get("ok"):
        time.sleep(0.5)
        res = _run_lua_json(mcp, drive_lua)
        res["retried"] = True
    res["settled_before_ai"] = settled
    res["waypoints"] = wp_list
    return res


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
        return {
            "log_exists": False,
            "missing_resource_errors": 0,
            "cube_dae_errors": 0,
            "mapmgr_errors": 0,
            "invalid_detail_errors": 0,
            "scene_static_manager_errors": 0,
            "buffer_budget_errors": 0,
            "error_lines": 0,
            "rusng_stream_proto_errors": [],
        }
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    missing_resource = sum(1 for ln in lines if "missing resource" in ln.lower())
    cube_dae = sum(1 for ln in lines if "cube.dae" in ln.lower())
    mapmgr = sum(1 for ln in lines if "mapmgr.lua" in ln.lower())
    invalid_detail = sum(1 for ln in lines if "invalid detail" in ln.lower())
    scene_static_mgr = sum(
        1 for ln in lines if "scenestaticmanager" in ln.lower() and "|e|" in ln.lower()
    )
    budget = sum(1 for ln in lines if "buffer budget exceeded" in ln.lower())
    errs = sum(1 for ln in lines if "|E|" in ln)
    stream_errs = [ln[:200] for ln in lines if "rusngStreamProto" in ln and "|E|" in ln]
    return {
        "log_exists": True,
        "missing_resource_errors": missing_resource,
        "cube_dae_errors": cube_dae,
        "mapmgr_errors": mapmgr,
        "invalid_detail_errors": invalid_detail,
        "scene_static_manager_errors": scene_static_mgr,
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
    stream_mode: str = "chunked_mesh",
) -> dict[str, Any]:
    """Pack 2 sectors, emit ``rusngStreamProto.lua``, build level, and validate SHA-256."""
    pack_cfg = SectorPackConfig(
        size_m=sector_size_m,
        grid_size=grid_size,
        region_id=level_id,
        stream_mode=stream_mode,
    )
    lua_cfg = LuaStreamerConfig(
        level_id=level_id,
        sector_size_m=sector_size_m,
        grid_size=grid_size,
        base_z=pack_cfg.base_z,
        max_height=pack_cfg.max_height,
        rebase_threshold_m=rebase_threshold_m,
        stream_mode=stream_mode,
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
            "ground_parity": (
                None
                if validation.ground_parity is None
                else {
                    "ground_tile_count": validation.ground_parity.ground_tile_count,
                    "road_ribbon_count": validation.ground_parity.road_ribbon_count,
                    "max_internal_dz_m": validation.ground_parity.max_internal_dz_m,
                    "max_seam_dz_m": validation.ground_parity.max_seam_dz_m,
                    "max_internal_normal_err": validation.ground_parity.max_internal_normal_err,
                    "max_seam_normal_err": validation.ground_parity.max_seam_normal_err,
                    "max_road_internal_gap_m": validation.ground_parity.max_road_internal_gap_m,
                    "max_road_seam_gap_m": validation.ground_parity.max_road_seam_gap_m,
                    "invalid_detail_hierarchies": list(validation.ground_parity.invalid_detail_hierarchies),
                    "ok": validation.ground_parity.ok,
                }
            ),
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
    user_dir = resolve_user_dir(args.user_dir)
    base_z = float(prep.get("build", {}).get("base_z", 100.0))
    stress_shift_m = float(getattr(args, "stress_shift_m", 2_000.0))
    bridge = BeamNgBridgeClient()
    status = bridge.get("/status")
    print(f"Bridge status: running={status.get('running')} mcp_ready={status.get('mcp_ready')}", flush=True)
    print(f"Active BeamNG user_dir: {user_dir}", flush=True)

    # Deploy rusngStreamProto.lua into BeamNG userdir/lua/ge/extensions/ so extensions.load resolves it.
    ext_src = Path(prep["build"]["level_dir"]) / "lua" / "ge" / "extensions" / "rusngStreamProto.lua"
    ext_dst = user_dir / "lua" / "ge" / "extensions" / "rusngStreamProto.lua"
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

    # Option B/C: Probe 0.41 chunk collision registration latency BEFORE any origin shift.
    chunk_col_probe = _run_lua_json(mcp, "return jsonEncode(rusngStreamProto.probeChunkCollision())")
    chunk_col_validation = validate_chunk_collision_probe(
        chunk_col_probe,
        sector_size_m=float(args.sector_size_m),
        base_z=base_z,
    )
    chunk_col_probe["validation"] = chunk_col_validation

    # Q4: Load rolling navgraph window across both sectors BEFORE driving so AI follows P152 curve cleanly.
    q4_nav = _run_lua_json(
        mcp,
        'return jsonEncode(rusngStreamProto.updateNavgraphWindow({"sector_0_0", "sector_1_0"}))',
    )

    # Enable frame-budgeted streaming queue (prefetchLeadM=600, maxCommitsPerFrame=1).
    _run_lua_json(mcp, "rusngStreamProto.setAutoStream(true); return jsonEncode({ok=true})")

    # Optional AI traffic vehicles testing map.reset continuity across the seam.
    # Preserve the player vehicle so traffic spawns never steal player focus past the seam.
    traffic_count = max(0, min(6, int(getattr(args, "traffic_count", 0))))
    traffic_spawned: list[int] = []
    if traffic_count > 0:
        orig_player_res = _run_lua_json(mcp, "return jsonEncode({id=be:getPlayerVehicleID(0)})")
        orig_player_id = orig_player_res.get("id")
        seam_x_t = float(args.sector_size_m)
        for ti in range(traffic_count):
            offset_x = -260.0 + ti * 35.0 if ti < 3 else 120.0 + (ti - 3) * 40.0
            spawn_x_t = seam_x_t + offset_x
            spawn_y_t = float(seam_x_t * 0.5)
            fallback_z_t = float(r152_elevation_m(spawn_x_t, spawn_y_t, base_z=base_z, size_m=seam_x_t)) + ROAD_RIBBON_Z_OFFSET_M + 0.35
            spawn_res = _run_lua_json(
                mcp,
                (
                    f"local sx = {spawn_x_t}; "
                    f"local sy = {seam_x_t * 0.5} + 0.08 * {seam_x_t} * math.sin(2.0 * math.pi * (sx / (2.0 * {seam_x_t}))); "
                    f"local sz = (rusngStreamProto.castGroundZ(sx, sy, 220.0) or {fallback_z_t - 0.35:.4f}) + 0.35; "
                    f"local ok, v = pcall(function() return core_vehicles.spawnNewVehicle('{args.vehicle}', {{pos=vec3(sx, sy, sz), autoEnterVehicle=false}}) end); "
                    "if ok and v then "
                    "  if map and map.request then map.request(v:getID(), -1) end; "
                    "  return jsonEncode({ok=true, id=v:getID()}) "
                    "end; return jsonEncode({ok=false})"
                ),
            )
            if spawn_res.get("ok") and spawn_res.get("id") is not None:
                traffic_spawned.append(int(spawn_res["id"]))
        if traffic_spawned:
            time.sleep(0.45)
            for vid in traffic_spawned:
                _run_lua_json(
                    mcp,
                    f"local tv = scenetree.findObjectById({vid}); if tv then tv:queueLuaCommand(\"ai.setMode('traffic')\") end; return jsonEncode({{ok=tv ~= nil}})",
                )
        if orig_player_id is not None:
            _run_lua_json(
                mcp,
                f"local orig = scenetree.findObjectById({int(orig_player_id)}); if orig then be:enterVehicle(0, orig) end; return jsonEncode({{ok=orig ~= nil}})",
            )

    shots_dir = Path(args.shots_dir)
    screenshots: dict[str, str] = {}

    # Sample baseline memory before streaming ops.
    ram_before = _sample_process_ram_mib()
    vram_before = _sample_vram_mib()

    # Screenshot 1: approach to seam (sector_0_0).
    screenshots["01_pre_seam"] = _snap_screenshot(mcp, shots_dir, "01_pre_seam.png", "Pre-seam approach in sector_0_0")

    # Drive continuously east along the curved P152 asphalt ribbon after aligning & settling on centerline.
    seam_x = float(args.sector_size_m)
    spawn_x = seam_x - 300.0
    _align_vehicle_to_ribbon_tangent(mcp, spawn_x=spawn_x, sector_size_m=seam_x, base_z=base_z)
    seam_node_idx = round(seam_x / 100.0)
    approach_node = f"p152_{seam_node_idx - 2:04d}"
    seam_node = f"p152_{seam_node_idx:04d}"
    target_node = f"p152_{seam_node_idx + 3:04d}"
    centerline_waypoints = [f"p152_{idx:04d}" for idx in range(seam_node_idx - 3, seam_node_idx + 4)]
    ai_start_result = _settle_vehicle_and_start_ai(
        mcp,
        approach_node,
        seam_node,
        target_node,
        waypoints=centerline_waypoints,
    )

    drive_samples: list[dict[str, Any]] = []
    ground_models_seen: set[str] = set()
    mid_drive_shift_done = False
    mid_drive_shift_speed_kmh: float | None = None
    rebase_settled = False
    q2_shift: dict[str, Any] = {}
    max_damage = 0.0
    ai_fallback_applied = False
    t_drive0 = time.perf_counter()

    while (time.perf_counter() - t_drive0) < args.drive_timeout_s:
        sample = _run_lua_json(
            mcp,
            (
                "local v = be:getPlayerVehicle(0); if not v then return jsonEncode({veh=false}) end; "
                "v:queueLuaCommand(\"local gm=''; local wd=wheels and wheels.wheels and wheels.wheels[0]; if wd and wd.contactMaterialID1 and wd.contactMaterialID1>=0 and particles and particles.getMaterialsParticlesTable then local mats=particles.getMaterialsParticlesTable(); local m=mats and particles.getMaterialByID(mats, wd.contactMaterialID1); if m then gm=tostring(m.name or '') end end; obj:queueGameEngineLua('_rusngLastGM=' .. string.format('%q', gm))\"); "
                "local m = rusngStreamProto.getMetrics(); "
                "local ax = (m.anchor and m.anchor[1]) or 0; "
                "local ay = (m.anchor and m.anchor[2]) or 0; "
                "local p = v:getPosition(); local vel = v:getVelocity(); "
                "local dmg = (map and map.objects and map.objects[v:getID()] and map.objects[v:getID()].damage) or 0; "
                "local gz = rusngStreamProto.castGroundZ(p.x, p.y, p.z + 20.0); "
                "local spd = math.sqrt(vel.x*vel.x + vel.y*vel.y + vel.z*vel.z) * 3.6; "
                "return jsonEncode({veh=true, wx=p.x+ax, wy=p.y+ay, x=p.x, y=p.y, z=p.z, vx=vel.x, vy=vel.y, speed_kmh=spd, damage=dmg, gz=gz, gm=_rusngLastGM or '', qDepth=m.commitQueueDepth or 0})"
            ),
        )
        if sample.get("veh"):
            drive_samples.append(sample)
            if (not ai_fallback_applied) and len(drive_samples) >= 12:
                peak_spd = max(float(s.get("speed_kmh", 0.0)) for s in drive_samples)
                if peak_spd < 5.0:
                    _run_lua_json(
                        mcp,
                        "local v = be:getPlayerVehicle(0); if v then v:queueLuaCommand(\"ai.setMode('disabled'); input.event('parkingbrake', 0, 1); input.event('brake', 0, 1); if controller and controller.mainController and controller.mainController.setGearboxMode then controller.mainController.setGearboxMode('arcade') end; input.event('throttle', 0.65, 1)\") end; return jsonEncode({ok=true})",
                    )
                    ai_fallback_applied = True
            gm = str(sample.get("gm", "")).strip()
            if gm:
                ground_models_seen.add(gm)
            max_damage = max(max_damage, float(sample.get("damage", 0.0)))
            wx = float(sample.get("wx", 0.0))
            spd = float(sample.get("speed_kmh", 0.0))

            # Trigger mid-drive Floating Origin shift while moving >= 45 km/h (capped cruise ~58 km/h, no velocity zeroing).
            if (not mid_drive_shift_done) and spd >= 45.0 and wx >= (seam_x - 80.0):
                mid_drive_shift_speed_kmh = round(spd, 2)
                q2_shift = _run_lua_json(
                    mcp,
                    f"return jsonEncode(rusngStreamProto.applyOriginShift({stress_shift_m}, 0.0, 0.0))",
                )
                rebase_settled = _wait_for_rebase_settled(mcp, timeout_s=0.5)
                mid_drive_shift_done = True
                # Re-sync vehicle mailbox and re-issue AI path for remaining waypoints after mid-drive map.reset().
                rem_wps = [wp for wp in centerline_waypoints if float(wp.split("_")[1]) * 100.0 > wx + 10.0]
                if rem_wps:
                    rem_lua = ",".join(f"'{wp}'" for wp in rem_wps)
                    _run_lua_json(
                        mcp,
                        (
                            "local v = be:getPlayerVehicle(0); "
                            "if v then "
                            "  if map and map.request then map.request(v:getID(), -1) end; "
                            f"  v:queueLuaCommand(\"ai.setSpeed(16); ai.setSpeedMode('limit'); ai.driveUsingPath{{wpTargetList={{{rem_lua}}}, noOfLaps=1, routeSpeed=16, routeSpeedMode='limit', driveInLane='off'}}\") "
                            "end; return jsonEncode({ok=true})"
                        ),
                    )
                screenshots["04_post_shift"] = _snap_screenshot(
                    mcp, shots_dir, "04_post_shift.png", f"Mid-drive Floating Origin shift at {spd:.1f} km/h"
                )

            stop_wx = seam_x + 65.0
            if wx >= stop_wx:
                _run_lua_json(
                    mcp,
                    "local v = be:getPlayerVehicle(0); if v then v:queueLuaCommand(\"ai.setMode('stop'); input.event('throttle', 0.0, 1); input.event('brake', 1.0, 1); input.event('parkingbrake', 1.0, 1)\") end; return jsonEncode({ok=true})",
                )
                if len(drive_samples) >= 10:
                    break
        time.sleep(0.25)

    crossed_seam, crossed_seam_details = evaluate_crossed_seam_driving(
        drive_samples,
        ground_models_seen,
        seam_x=seam_x,
        base_z=base_z,
    )

    # Stop AI cleanly after crossing / timeout.
    _run_lua_json(
        mcp,
        "local v = be:getPlayerVehicle(0); if v then v:queueLuaCommand(\"ai.setMode('stop'); input.event('throttle', 0.0, 1)\") end; return jsonEncode({ok=true})",
    )

    screenshots["02_seam_ground"] = _snap_screenshot(mcp, shots_dir, "02_seam_ground.png", "Post-crossing ground view across seam")

    # Aerial seam check accounting for current Floating Origin anchor.
    cur_metrics = _run_lua_json(mcp, "return rusngStreamProto.getMetricsJson()")
    anc = cur_metrics.get("anchor") or [0.0, 0.0, 0.0]
    seam_local_x = seam_x - float(anc[0])
    seam_local_y = seam_x * 0.5 - float(anc[1])
    _set_camera_look_at(
        mcp,
        (seam_local_x - 80.0, seam_local_y - 60.0, 185.0),
        (seam_local_x, seam_local_y, 114.0),
    )
    screenshots["03_seam_aerial"] = _snap_screenshot(mcp, shots_dir, "03_seam_aerial.png", "Aerial view across sector_0_0 | sector_1_0 seam")
    _run_lua_json(mcp, "if core_camera and core_camera.setByName then core_camera.setByName(0, 'orbit', false) end; return jsonEncode({ok=true})")

    # If mid-drive shift did not trigger during drive (e.g. vehicle stayed < 60 km/h), execute explicit shift now.
    if not mid_drive_shift_done:
        q2_shift = _run_lua_json(
            mcp,
            f"return jsonEncode(rusngStreamProto.applyOriginShift({stress_shift_m}, 0.0, 0.0))",
        )
        rebase_settled = _wait_for_rebase_settled(mcp, timeout_s=0.5)
        screenshots["04_post_shift"] = _snap_screenshot(mcp, shots_dir, "04_post_shift.png", "Post Floating Origin rebase view")

    # Q5: Repeated A<->B chunked ground+road+object swap soak.
    soak_runs: list[dict[str, Any]] = []
    ram_soak_start = _sample_process_ram_mib()
    vram_soak_start = _sample_vram_mib()
    for cycle in range(max(1, int(args.soak_cycles))):
        target = "sector_0_0" if (cycle % 2 == 0) else "sector_1_0"
        prev = "sector_1_0" if (cycle % 2 == 0) else "sector_0_0"
        res = _run_lua_json(mcp, f'return jsonEncode(rusngStreamProto.swapChunkSector("{target}", "{prev}"))')
        soak_runs.append(res)
        time.sleep(0.15)
    ram_soak_end = _sample_process_ram_mib()
    vram_soak_end = _sample_vram_mib()
    screenshots["05_soak_after"] = _snap_screenshot(mcp, shots_dir, "05_soak_after.png", "After chunk swap soak cycles")

    final_metrics = _run_lua_json(mcp, "return rusngStreamProto.getMetricsJson()")
    log_check = _check_beamng_log_for_budget_errors(user_dir)

    ram_growth_mib = None
    if ram_soak_start["working_set_mib"] is not None and ram_soak_end["working_set_mib"] is not None:
        ram_growth_mib = round(ram_soak_end["working_set_mib"] - ram_soak_start["working_set_mib"], 2)
    vram_growth_mib = None
    if vram_soak_start is not None and vram_soak_end is not None:
        vram_growth_mib = round(vram_soak_end - vram_soak_start, 2)

    return {
        "mode": "live",
        "stream_mode": args.stream_mode,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "level_id": level_id,
        "mcp_url": mcp_url,
        "crossed_seam_driving": crossed_seam,
        "crossed_seam_details": crossed_seam_details,
        "ai_start_result": ai_start_result,
        "user_dir": str(user_dir),
        "drive_sample_count": len(drive_samples),
        "max_damage": round(max_damage, 4),
        "ground_models_seen": sorted(ground_models_seen),
        "mid_drive_shift_done": mid_drive_shift_done,
        "mid_drive_shift_speed_kmh": mid_drive_shift_speed_kmh,
        "rebase_settled": rebase_settled,
        "stress_shift_m": stress_shift_m,
        "traffic_spawned_ids": traffic_spawned,
        "loading_screen_triggers": final_metrics.get("loadingScreenTriggers", -1),
        "chunk_collision_probe": chunk_col_probe,
        "metrics": final_metrics,
        "api_probe": api_probe,
        "static_api_audit_041": BEAMNG_041_STATIC_API_AUDIT,
        "questions_3_3": {
            "q1_import_maps_reload_collision": {
                "status": "superseded_by_chunked_mesh" if args.stream_mode == "chunked_mesh" else "measured_live",
                "result": chunk_col_probe,
                "hit_z_valid": chunk_col_validation.get("hit_z_valid"),
                "terrain_swap_ms": final_metrics.get("terrain_swap_ms"),
                "reload_collision_ms": final_metrics.get("reload_collision_ms"),
            },
            "q2_set_cluster_pos_rel_rot": {
                "status": "measured_live",
                "result": q2_shift,
                "mid_drive_shift_done": mid_drive_shift_done,
                "mid_drive_shift_speed_kmh": mid_drive_shift_speed_kmh,
                "rebase_settled": final_metrics.get("rebaseSettled", rebase_settled),
                "veh_pre_post_delta": final_metrics.get("veh_pre_post_delta"),
                "camera_delta": final_metrics.get("camera_delta"),
                "velocity_delta": final_metrics.get("velocityDelta"),
                "damage_delta": final_metrics.get("damageDelta"),
            },
            "q3_decal_road_ground_cover_reprojection": {
                "status": "measured_live",
                "ground_cover_count": final_metrics.get("groundCoverCount"),
                "ground_models_seen": sorted(ground_models_seen),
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
                "invalid_detail_errors": log_check.get("invalid_detail_errors", 0),
                "missing_resource_errors": log_check.get("missing_resource_errors", 0),
                "cube_dae_errors": log_check.get("cube_dae_errors", 0),
                "mapmgr_errors": log_check.get("mapmgr_errors", 0),
                "scene_static_manager_errors": log_check.get("scene_static_manager_errors", 0),
                "worst_commit_ms": final_metrics.get("worstCommitMs"),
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
    parser.add_argument("--rebase-threshold-m", type=float, default=8_000.0, help="Auto Floating Origin rebase distance threshold (m)")
    parser.add_argument("--stress-shift-m", type=float, default=2_000.0, help="Explicit mid-drive/post-drive Floating Origin stress shift distance (m)")
    parser.add_argument("--stream-mode", default="chunked_mesh", choices=("chunked_mesh", "legacy_terrain"), help="Primary streaming architecture mode")
    parser.add_argument("--traffic-count", type=int, default=0, help="Optional AI traffic vehicles (0-6) to test map.reset continuity across seam")
    parser.add_argument("--vehicle", default="etk800", help="BeamNG vehicle model to spawn")
    parser.add_argument("--soak-cycles", type=int, default=10, help="A<->B chunk swap cycles for leak soak")
    parser.add_argument("--drive-timeout-s", type=float, default=35.0, help="Max seconds driving across seam before proceeding")
    parser.add_argument("--timeout-s", type=float, default=150.0, help="Max seconds waiting for BeamNG worldReadyState")
    parser.add_argument("--user-dir", type=Path, default=None, help="BeamNG user directory containing beamng.log (auto-detects newer current/ log)")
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
        stream_mode=args.stream_mode,
    )

    if args.dry_run:
        report: dict[str, Any] = {
            "mode": "dry_run",
            "stream_mode": args.stream_mode,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "level_id": args.level_id,
            "beamng_launched": False,
            "host_bridge_contacted": False,
            "static_api_audit_041": BEAMNG_041_STATIC_API_AUDIT,
            "questions_3_3": _pending_questions_skeleton(),
            "prep": prep,
            "planned_live_steps": [
                "POST /beamng/restart with rusng_stream_proto (install=true, clear_cache=true, wait_ready=true)",
                "Load rusngStreamProto.lua (adopts sector_0_0 ground/road chunks) and run probeApis()",
                "Run probeChunkCollision() BEFORE any origin shift and verify hitZ within 1.5 m of expected road height",
                "Run updateNavgraphWindow({'sector_0_0','sector_1_0'}) via map.reset with full 0.41 link fields",
                "Enable setAutoStream(true) (maxCommitsPerFrame=1, prefetchLeadM=600, rebaseThresholdM=8000), settle vehicle, and drive curved P152 seam via AI waypoint",
                f"Trigger explicit applyOriginShift({args.stress_shift_m}, 0, 0) while moving >= 60 km/h and wait up to 0.5 s for isRebaseSettled()",
                f"Run {args.soak_cycles}x A<->B swapChunkSector soak measuring BeamNG RAM/VRAM growth, hitch ms, missing resource / cube.dae / mapmgr / invalid detail / budget errors",
                "Capture 5 screenshots (01_pre_seam, 02_seam_ground, 03_seam_aerial, 04_post_shift, 05_soak_after)",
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
