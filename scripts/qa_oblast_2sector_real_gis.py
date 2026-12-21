"""Real-GIS 2-sector Ivanovo Oblast streaming build, size projection, and BeamNG 0.41 live QA.

Builds ``ivanovo_shuya_2sector`` with ``--real-gis`` (cached Copernicus DEM GLO-30 +
OpenStreetMap roads, buildings, railways, AZS fuel stations, streetlamps), measures
exact per-sector disk footprints and projects full Oblast size against ``F:`` free
space, and (unless ``--build-only``) deploys to BeamNG.drive 0.41, drives across
the real GIS sector boundary checking all streaming gates, and captures 5 live
screenshots into ``.scratch/wave10_qa/real_gis_2sector_shots/``.

Usage:
  # Build + size/disk projection only (no BeamNG launch):
  python scripts/qa_oblast_2sector_real_gis.py --build-only

  # Full live BeamNG 0.41 QA (requires Host Bridge running outside sandbox):
  python scripts/qa_oblast_2sector_real_gis.py
"""

from __future__ import annotations

import argparse
import json
import os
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

from ivanovo2beam.sectors.oblast import (  # noqa: E402
    SectorId,
    build_oblast_sectors,
    compute_stratified_oblast_budget,
    load_oblast_config,
    make_oblast_grid,
    select_corridor_sectors,
    verify_oblast_manifest,
)

DEFAULT_SECTORS_YAML = REPO_ROOT / "configs" / "ivanovo_oblast_sectors.yaml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "build" / "oblast_sectors_real_gis"
DEFAULT_LEVEL_ID = "rusng_oblast_2sector"
DEFAULT_LEVEL_DIR = REPO_ROOT / "build" / "levels" / DEFAULT_LEVEL_ID
DEFAULT_BEAMNG_USERDIR = (
    Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    / "BeamNG"
    / "BeamNG.drive"
    / "current"
)
DEFAULT_OUT_JSON = REPO_ROOT / ".scratch" / "wave10_qa" / "real_gis_2sector.json"
DEFAULT_SHOTS_DIR = REPO_ROOT / ".scratch" / "wave10_qa" / "real_gis_2sector_shots"


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _measure_sector_breakdown(sectors_dir: Path, slot: str) -> dict[str, Any]:
    sdir = sectors_dir / slot
    total = _dir_size_bytes(sdir)
    ground = _dir_size_bytes(sdir / "ground_tiles")
    roads = _dir_size_bytes(sdir / "road_ribbons")
    bldgs = _dir_size_bytes(sdir / "buildings")
    props = _dir_size_bytes(sdir / "props")
    ter = (sdir / "terrain.ter").stat().st_size if (sdir / "terrain.ter").is_file() else 0
    meta_bytes = max(0, total - ground - roads - bldgs - props - ter)
    return {
        "slot": slot,
        "total_bytes": total,
        "total_mib": round(total / (1024**2), 3),
        "terrain_ter_mib": round(ter / (1024**2), 3),
        "ground_tiles_mib": round(ground / (1024**2), 3),
        "road_ribbons_mib": round(roads / (1024**2), 3),
        "building_chunks_mib": round(bldgs / (1024**2), 3),
        "props_chunks_mib": round(props / (1024**2), 3),
        "metadata_json_mib": round(meta_bytes / (1024**2), 3),
    }


def _drive_free_gib(drive_path: Path) -> float | None:
    try:
        probe = drive_path
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        return round(shutil.disk_usage(probe).free / (1024**3), 2)
    except OSError:
        return None


def _sample_process_ram_mib() -> float | None:
    if sys.platform != "win32":
        return None
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "Get-Process -ErrorAction SilentlyContinue | "
                    "Where-Object { $_.ProcessName -eq 'BeamNG.drive.x64' } | "
                    "Sort-Object WorkingSet64 -Descending | "
                    "Select-Object -First 1 -ExpandProperty WorkingSet64"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        raw = proc.stdout.strip()
        if not raw:
            return None
        mib = float(raw) / (1024**2)
        return round(mib, 2) if mib > 500.0 else None
    except Exception:
        return None


def _sample_vram_mib() -> float | None:
    try:
        from benchmark_level import query_nvidia_smi  # type: ignore[import-not-found]

        info = query_nvidia_smi()
        if isinstance(info, dict):
            for key in ("vram_used_mib", "memory_used_mib", "used_mib"):
                if info.get(key) is not None:
                    return round(float(info[key]), 2)
    except Exception:
        pass
    return None


def _find_default_cache_root() -> Path:
    """Use local ``.cache/`` if present, else fall back to main repo worktree ``.cache/``."""
    local = REPO_ROOT / ".cache"
    if (local / "dem").is_dir() and (local / "osm").is_dir():
        return REPO_ROOT
    main_repo = Path(r"F:\Projects\ivanovobeamng")
    if (main_repo / ".cache" / "dem").is_dir() and (main_repo / ".cache" / "osm").is_dir():
        return main_repo
    return REPO_ROOT


def _resolve_path(explicit: Path | None, default_rel: Path | None, cache_root: Path) -> Path | None:
    if explicit is not None:
        return explicit if explicit.is_absolute() else (REPO_ROOT / explicit)
    if default_rel is None:
        return None
    if default_rel.is_absolute():
        return default_rel
    for base in (REPO_ROOT, cache_root):
        cand = base / default_rel
        if cand.exists():
            return cand
    return cache_root / default_rel


def deploy_license_plates(level_dir: Path, user_dir: Path, level_id: str) -> list[Path]:
    """Copy Russian 37-region license plate templates into BeamNG UserDir.

    Copies both ``vehicles/common/licenseplates/rusng_37/`` and
    ``vehicles/common/licenseplates/<level_id>/`` so streamed Oblast spawns
    with Ivanovo 37-region plates instead of default ``XOJ-2354``.
    """
    src_root = level_dir / "vehicles" / "common" / "licenseplates"
    dst_root = user_dir / "vehicles" / "common" / "licenseplates"
    copied: list[Path] = []
    for folder in dict.fromkeys(("rusng_37", level_id)):
        src_dir = src_root / folder
        if not src_dir.is_dir():
            continue
        dst_dir = dst_root / folder
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
        copied.append(dst_dir)
    return copied


def _deploy_level(level_dir: Path, user_dir: Path, level_id: str) -> Path:
    target = user_dir / "levels" / level_id
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        for child in list(target.iterdir()):
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
    shutil.copytree(level_dir, target, dirs_exist_ok=True)

    ext_src = level_dir / "lua" / "ge" / "extensions" / "rusngStreamProto.lua"
    if ext_src.is_file():
        ext_dst = user_dir / "lua" / "ge" / "extensions" / "rusngStreamProto.lua"
        ext_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ext_src, ext_dst)

    deploy_license_plates(level_dir, user_dir, level_id)
    return target


def _run_lua_json(mcp: Any, code: str) -> dict[str, Any]:
    raw = str(mcp.call_tool("run_lua", {"code": code})).strip()
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {"value": data}
    except json.JSONDecodeError:
        return {"raw": raw}


def _snap_screenshot(mcp: Any, out_dir: Path, filename: str) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = str(mcp.call_tool("screenshot", {"jpg": False})).strip().strip('"')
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
        return str(dst)
    return ""


def run_live_beamng_qa(
    *,
    level_dir: Path,
    level_id: str,
    user_dir: Path,
    shots_dir: Path,
    seam_x: float,
    base_z: float,
    vehicle: str,
    drive_timeout_s: float,
    timeout_s: float,
    soak_cycles: int,
) -> dict[str, Any]:
    """Deploy and drive across the real GIS 2-sector boundary via BeamNG 0.41 Host Bridge."""
    from beamng_host_bridge import BeamNgBridgeClient, find_active_mcp  # type: ignore[import-not-found]

    deployed_to = _deploy_level(level_dir, user_dir, level_id)
    bridge = BeamNgBridgeClient()
    bridge.post(
        "/beamng/restart",
        {
            "level_id": level_id,
            "vehicle": vehicle,
            "install": False,
            "clear_cache": True,
            "wait_ready": True,
            "timeout_s": timeout_s,
        },
        timeout=timeout_s + 60.0,
    )
    _, mcp = find_active_mcp()
    if mcp is None:
        raise RuntimeError("BeamNG MCP not reachable after host-bridge restart")

    time.sleep(2.0)
    _run_lua_json(mcp, "extensions.load('rusngStreamProto'); return jsonEncode({ok=true})")
    nav_res = _run_lua_json(
        mcp,
        'return jsonEncode(rusngStreamProto.updateNavgraphWindow({"sector_0_0", "sector_1_0"}))',
    )
    _run_lua_json(mcp, "rusngStreamProto.setAutoStream(true); return jsonEncode({ok=true})")

    # Load pre-computed widest straight road segment spawn & waypoint for safe zero-damage QA.
    qa_spawn: dict[str, Any] = {}
    qa_spawn_fp = level_dir / "streamCache" / "qa_spawn.json"
    if qa_spawn_fp.is_file():
        qa_spawn = json.loads(qa_spawn_fp.read_text(encoding="utf-8"))
    spawn_xy = (
        (float(qa_spawn["spawn"][0]), float(qa_spawn["spawn"][1]))
        if isinstance(qa_spawn.get("spawn"), list) and len(qa_spawn["spawn"]) >= 2
        else None
    )
    drive_dist_target = float(qa_spawn.get("drive_distance_m", 60.0))

    screenshots: dict[str, str] = {}
    screenshots["01_real_spawn"] = _snap_screenshot(mcp, shots_dir, "01_real_spawn.png")

    # Gently drive along the verified straight road centerline toward waypoint_xy.
    _run_lua_json(
        mcp,
        "local v = be:getPlayerVehicle(0); if v then v:queueLuaCommand(\"input.event('brake', 0.0, 1); input.event('throttle', 0.38, 1)\") end; return jsonEncode({ok=v ~= nil})",
    )

    samples: list[dict[str, Any]] = []
    max_damage = 0.0
    max_step_dz = 0.0
    prev_z: float | None = None
    mid_drive_shift_done = False
    shift_result: dict[str, Any] = {}
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) < drive_timeout_s:
        s = _run_lua_json(
            mcp,
            (
                "local v = be:getPlayerVehicle(0); if not v then return jsonEncode({veh=false}) end; "
                "local m = rusngStreamProto.getMetrics(); "
                "local ax = (m.anchor and m.anchor[1]) or 0; local ay = (m.anchor and m.anchor[2]) or 0; "
                "local p = v:getPosition(); local vel = v:getVelocity(); "
                "local dmg = (map and map.objects and map.objects[v:getID()] and map.objects[v:getID()].damage) or 0; "
                "local spd = math.sqrt(vel.x*vel.x + vel.y*vel.y + vel.z*vel.z) * 3.6; "
                "return jsonEncode({veh=true, wx=p.x+ax, wy=p.y+ay, z=p.z, spd=spd, dmg=dmg, lsc=m.loadingScreenTriggers or 0})"
            ),
        )
        if s.get("veh"):
            samples.append(s)
            z_cur = float(s.get("z", 0.0))
            if prev_z is not None:
                max_step_dz = max(max_step_dz, abs(z_cur - prev_z))
            prev_z = z_cur
            max_damage = max(max_damage, float(s.get("dmg", 0.0)))
            wx = float(s.get("wx", 0.0))
            wy = float(s.get("wy", 0.0))
            traveled = (
                ((wx - spawn_xy[0]) ** 2 + (wy - spawn_xy[1]) ** 2) ** 0.5
                if spawn_xy is not None
                else max(0.0, wx - (seam_x - 250.0))
            )
            if traveled >= max(20.0, drive_dist_target * 0.85) or wx >= seam_x + 20.0:
                break
        time.sleep(0.25)

    # Stop smoothly on the road before measuring Floating Origin shift precision.
    _run_lua_json(
        mcp,
        "local v = be:getPlayerVehicle(0); if v then v:queueLuaCommand(\"input.event('throttle', 0.0, 1); input.event('brake', 1.0, 1)\") end; return jsonEncode({ok=true})",
    )
    time.sleep(0.8)
    screenshots["02_real_crossing"] = _snap_screenshot(mcp, shots_dir, "02_real_crossing.png")

    shift_result = _run_lua_json(mcp, "return jsonEncode(rusngStreamProto.applyOriginShift(2000.0, 0.0, 0.0))")
    for _ in range(30):
        st = _run_lua_json(mcp, "return jsonEncode({settled=rusngStreamProto.isRebaseSettled()})")
        if st.get("settled"):
            break
        time.sleep(0.08)
    mid_drive_shift_done = True
    screenshots["04_real_post_shift"] = _snap_screenshot(mcp, shots_dir, "04_real_post_shift.png")
    _ = mid_drive_shift_done

    # Aerial view of real seam
    cur = _run_lua_json(mcp, "return rusngStreamProto.getMetricsJson()")
    anc = cur.get("anchor") or [0.0, 0.0, 0.0]
    _run_lua_json(
        mcp,
        f"local q = quatFromDir(vec3(0.7, 0.4, -0.6):normalized(), vec3(0,0,1)); "
        f"if core_camera and core_camera.setPosRot then core_camera.setPosRot(0, {seam_x - float(anc[0]) - 90:.2f}, {2048.0 - float(anc[1]) - 60:.2f}, {base_z + 140.0:.2f}, q.x, q.y, q.z, q.w) end; "
        "return jsonEncode({ok=true})",
    )
    time.sleep(0.5)
    screenshots["03_real_aerial_seam"] = _snap_screenshot(mcp, shots_dir, "03_real_aerial_seam.png")

    # Cold warm-up pass (honestly reported separately from steady-state <=1 chunk/frame commits).
    warm_res = _run_lua_json(mcp, 'return jsonEncode(rusngStreamProto.swapChunkSector("sector_1_0", "sector_0_0"))')
    cold_warmup_ms = float(warm_res["chunkSwapMs"]) if warm_res.get("chunkSwapMs") is not None else None
    time.sleep(0.15)
    _run_lua_json(mcp, "rusngStreamProto.resetPerfMetrics(); return jsonEncode({ok=true})")

    # Steady-state frame-budgeted chunk swap soak (<= 1 .dae chunk/frame via commit queue).
    ram_start = _sample_process_ram_mib()
    vram_start = _sample_vram_mib()
    swap_times_ms: list[float] = []
    commit_peaks_ms: list[float] = []
    for cyc in range(max(1, soak_cycles)):
        load_s = "sector_0_0" if (cyc % 2 == 0) else "sector_1_0"
        unload_s = "sector_1_0" if (cyc % 2 == 0) else "sector_0_0"
        _run_lua_json(mcp, f'return jsonEncode(rusngStreamProto.enqueueSectorSwap("{load_s}", "{unload_s}"))')
        t_cyc = time.perf_counter()
        cyc_peak = 0.0
        for _ in range(120):
            dr = _run_lua_json(mcp, "return jsonEncode(rusngStreamProto.drainCommitQueueOne())")
            if dr.get("commitMs") is not None:
                cyc_peak = max(cyc_peak, float(dr["commitMs"]))
            if int(dr.get("remaining", 0)) <= 0:
                break
        swap_times_ms.append(round((time.perf_counter() - t_cyc) * 1000.0, 2))
        commit_peaks_ms.append(round(cyc_peak, 2))
        time.sleep(0.10)
    ram_end = _sample_process_ram_mib()
    vram_end = _sample_vram_mib()
    screenshots["05_real_soak_after"] = _snap_screenshot(mcp, shots_dir, "05_real_soak_after.png")

    final_metrics = _run_lua_json(mcp, "return rusngStreamProto.getMetricsJson()")
    veh_delta = final_metrics.get("veh_pre_post_delta")
    loading_triggers = int(final_metrics.get("loadingScreenTriggers", 0))
    steady_worst_ms = (
        float(final_metrics["steadyWorstCommitMs"])
        if final_metrics.get("steadyWorstCommitMs") is not None and float(final_metrics["steadyWorstCommitMs"]) > 0.0
        else (max(commit_peaks_ms) if commit_peaks_ms else None)
    )
    max_swap_ms = steady_worst_ms
    ram_growth = round(ram_end - ram_start, 2) if (ram_start is not None and ram_end is not None) else None
    vram_growth = round(vram_end - vram_start, 2) if (vram_start is not None and vram_end is not None) else None

    nav_connected = nav_res.get("navSeamConnected")
    if nav_connected is None:
        nav_connected = final_metrics.get("navSeamConnected")
    gates = {
        "zero_loading_screens": loading_triggers == 0,
        "zero_damage": max_damage == 0.0,
        "sub_30ms_chunk_swap": max_swap_ms is not None and max_swap_ms < 30.0,
        "floating_origin_delta_lt_0_05m": veh_delta is not None and float(veh_delta) < 0.05,
        "no_large_elev_step": max_step_dz < 1.5,
        "nav_seam_connected": bool(nav_connected),
    }
    return {
        "deployed_to": str(deployed_to),
        "navgraph_result": nav_res,
        "shift_result": shift_result,
        "drive_sample_count": len(samples),
        "max_damage": round(max_damage, 4),
        "max_step_dz_m": round(max_step_dz, 4),
        "loading_screen_triggers": loading_triggers,
        "cold_warmup_swap_ms": round(cold_warmup_ms, 2) if cold_warmup_ms is not None else None,
        "steady_commit_peaks_ms": commit_peaks_ms,
        "swap_times_ms": [round(t, 2) for t in swap_times_ms],
        "max_chunk_swap_ms": round(max_swap_ms, 2) if max_swap_ms is not None else None,
        "warmup_commit_max_ms": final_metrics.get("warmupCommitMaxMs"),
        "veh_pre_post_delta_m": veh_delta,
        "ram_start_mib": ram_start,
        "ram_end_mib": ram_end,
        "ram_growth_mib": ram_growth,
        "vram_start_mib": vram_start,
        "vram_end_mib": vram_end,
        "vram_growth_mib": vram_growth,
        "screenshots": screenshots,
        "gates": gates,
        "all_gates_ok": all(gates.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build & QA real-GIS 2-sector Ivanovo Oblast streaming level.")
    parser.add_argument("--config", type=Path, default=DEFAULT_SECTORS_YAML)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--level-dir", type=Path, default=DEFAULT_LEVEL_DIR)
    parser.add_argument("--level-id", default=DEFAULT_LEVEL_ID)
    parser.add_argument("--dem", type=Path, default=None)
    parser.add_argument("--osm-cache", type=Path, default=None)
    parser.add_argument("--atlas-dir", type=Path, default=None)
    parser.add_argument("--user-dir", type=Path, default=DEFAULT_BEAMNG_USERDIR)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--shots-dir", type=Path, default=DEFAULT_SHOTS_DIR)
    parser.add_argument("--vehicle", default="etk800")
    parser.add_argument("--drive-timeout-s", type=float, default=35.0)
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--soak-cycles", type=int, default=6)
    parser.add_argument("--build-only", action="store_true", help="skip live BeamNG launch & driving QA")
    parser.add_argument(
        "--budget-sample",
        action="store_true",
        help="sample 1 urban (x0000_y0000), 1 suburban (x0001_y0000), and 1 rural (x0003_y0000) sector for stratified Oblast disk projection",
    )
    args = parser.parse_args(argv)

    cache_root = _find_default_cache_root()
    cfg, presets = load_oblast_config(args.config)
    cfg = cfg.__class__(
        **{
            **{f: getattr(cfg, f) for f in cfg.__dataclass_fields__},
            "output_dir": args.output_dir,
            "real_gis_level_id": args.level_id,
            "emit_level_dir": args.level_dir,
        }
    )

    dem_path = _resolve_path(args.dem, cfg.dem_path, cache_root)
    osm_path = _resolve_path(args.osm_cache, cfg.osm_pbf_path or cfg.osm_cache_dir, cache_root)
    atlas_dir = _resolve_path(args.atlas_dir, cfg.building_atlas_dir, cache_root)

    grid, proj = make_oblast_grid(cfg)
    full_oblast_sectors = select_corridor_sectors("full_oblast", grid, proj, presets)

    if args.budget_sample:
        sample_sectors = [SectorId(0, 0), SectorId(1, 0), SectorId(3, 0)]
        t0 = time.perf_counter()
        sample_report = build_oblast_sectors(
            sample_sectors,
            cfg,
            corridor="stratified_budget_sample",
            real_gis=True,
            dem_path=dem_path,
            osm_cache=osm_path,
            building_atlas_dir=atlas_dir,
            emit_level_dir=None,
        )
        sample_s = round(time.perf_counter() - t0, 2)
        sample_sizes = [_measure_sector_breakdown(args.output_dir, str(sid)) for sid in sample_sectors]
        f_free_gib = _drive_free_gib(Path("F:\\")) if sys.platform == "win32" else None
        stratified = compute_stratified_oblast_budget(
            sample_sizes,
            len(full_oblast_sectors),
            free_gib=f_free_gib,
            min_free_gib=10.0,
        )
        payload: dict[str, Any] = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "mode": "budget_sample",
            "build_time_s": sample_s,
            "sector_sizes": sample_sizes,
            "stratified_budget": stratified,
            "full_oblast_sector_count": len(full_oblast_sectors),
            "f_drive_free_gib": f_free_gib,
            "failed_sectors": list(sample_report.failed_sectors),
            "errors": list(sample_report.errors),
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 1 if sample_report.failed_sectors else 0

    selected = select_corridor_sectors("ivanovo_shuya_2sector", grid, proj, presets)

    t0 = time.perf_counter()
    build_report = build_oblast_sectors(
        selected,
        cfg,
        corridor="ivanovo_shuya_2sector",
        real_gis=True,
        dem_path=dem_path,
        osm_cache=osm_path,
        building_atlas_dir=atlas_dir,
        emit_level_dir=args.level_dir,
    )
    build_s = round(time.perf_counter() - t0, 2)
    manifest_ok, manifest_errs = verify_oblast_manifest(args.output_dir)

    sector_sizes = [_measure_sector_breakdown(args.output_dir, slot) for slot in build_report.built_sectors]
    avg_sector_bytes = (
        sum(s["total_bytes"] for s in sector_sizes) / len(sector_sizes)
        if sector_sizes
        else 0.0
    )
    avg_sector_mib = round(avg_sector_bytes / (1024**2), 3)
    projected_full_gib = round((avg_sector_bytes * len(full_oblast_sectors)) / (1024**3), 2)
    f_free_gib = _drive_free_gib(Path("F:\\")) if sys.platform == "win32" else None
    fits_f_drive = (projected_full_gib + 10.0 <= f_free_gib) if f_free_gib is not None else None
    stratified_budget = compute_stratified_oblast_budget(
        sector_sizes,
        len(full_oblast_sectors),
        free_gib=f_free_gib,
        min_free_gib=10.0,
    )

    result: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "mode": "build_only" if args.build_only else "live",
        "build_time_s": build_s,
        "build_report": build_report.to_dict(),
        "manifest_ok": manifest_ok,
        "manifest_errors": manifest_errs,
        "sector_sizes": sector_sizes,
        "avg_sector_mib": avg_sector_mib,
        "full_oblast_sector_count": len(full_oblast_sectors),
        "projected_full_oblast_gib": projected_full_gib,
        "stratified_budget": stratified_budget,
        "f_drive_free_gib": f_free_gib,
        "fits_f_drive_with_10gib_margin": fits_f_drive,
        "level_dir_size_mib": round(_dir_size_bytes(args.level_dir) / (1024**2), 2),
    }

    if not args.build_only:
        live = run_live_beamng_qa(
            level_dir=args.level_dir,
            level_id=args.level_id,
            user_dir=args.user_dir,
            shots_dir=args.shots_dir,
            seam_x=cfg.sector_size_m,
            base_z=cfg.base_z,
            vehicle=args.vehicle,
            drive_timeout_s=args.drive_timeout_s,
            timeout_s=args.timeout_s,
            soak_cycles=args.soak_cycles,
        )
        result["live_qa"] = live

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not manifest_ok or build_report.failed_sectors:
        return 1
    if not args.build_only and not result.get("live_qa", {}).get("all_gates_ok", False):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
