"""Command line interface.

Usage::

    ivanovo2beam info      --config configs/ivanovo_mvp.yaml
    ivanovo2beam download  --config configs/ivanovo_mvp.yaml
    ivanovo2beam build     --config configs/ivanovo_mvp.yaml
    ivanovo2beam install   --config configs/ivanovo_mvp.yaml
    ivanovo2beam validate  --config configs/ivanovo_mvp.yaml

The commands mirror the pipeline stages, so a failure can be isolated to the
stage that produced it. Every stage caches its output under ``.cache/``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from ivanovo2beam import __version__
from ivanovo2beam.config import REPO_ROOT, ConfigError, ProjectConfig

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

DEFAULT_CONFIG = "configs/ivanovo_mvp.yaml"


class Console:
    """Minimal progress reporter.

    Progress goes to stderr so that ``--json`` output on stdout stays machine
    readable.
    """

    def __init__(self, *, quiet: bool = False, stream: object = None) -> None:
        self.quiet = quiet
        self.stream = stream or sys.stderr
        self._last = -1.0

    def __call__(self, fraction: float, message: str) -> None:
        if self.quiet:
            return
        # Throttle: only redraw when the percentage actually moves.
        if fraction - self._last < 0.01 and fraction < 1.0:
            return
        self._last = fraction
        bar_width = 24
        filled = round(bar_width * max(0.0, min(1.0, fraction)))
        bar = "#" * filled + "-" * (bar_width - filled)
        print(f"\r  [{bar}] {fraction * 100:5.1f}%  {message[:70]:<70}", end="", file=self.stream)
        if fraction >= 1.0:
            print(file=self.stream)


def _load(args: argparse.Namespace) -> ProjectConfig:
    """Load the project config (and any ``--overlay`` files) named on the command line."""
    overlays = getattr(args, "overlay", None) or None
    return ProjectConfig.load(args.config, root=REPO_ROOT, overlays=overlays)


def _emit(payload: object, *, as_json: bool) -> None:
    """Print a result either as JSON or as indented text."""
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    else:
        print(payload)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_info(args: argparse.Namespace) -> int:
    """Report what the configuration describes, without building anything."""
    config = _load(args)
    level = config.level
    payload: dict[str, object] = {
        "version": __version__,
        "region": {"id": config.region_id, "title": config.region_title},
        "bbox": config.bbox.as_tuple(),
        "projection": {
            "name": config.projection.name,
            "proj_string": config.projection.proj_string,
            "origin_lon": config.projection.origin_lon,
            "origin_lat": config.projection.origin_lat,
        },
        "scale": config.projection.measure_scale_error_over(config.bbox, samples=7).__str__(),
        "terrain_source": config.terrain_source,
        "terrain_resolution_m": config.terrain_resolution_m,
        "sector_size_m": config.sector_size_m,
        "road_classes": sorted(config.roads.classes),
        "cache_dir": str(config.cache_dir),
        "build_dir": str(config.build_dir),
    }
    if level is not None:
        origin_x, origin_y = config.level_terrain_origin(level)
        payload["level"] = {
            "id": level.id,
            "title": level.title,
            "centre_lonlat": [level.center_lon, level.center_lat],
            "grid_size": level.grid.grid_size,
            "square_size_m": level.grid.square_size_m,
            "extent_m": level.grid.extent_m,
            "terrain_origin_world": [origin_x, origin_y],
        }
    if args.json:
        _emit(payload, as_json=True)
        return 0

    print(f"ivanovo2beam {__version__}")
    print(f"region      {config.region_title} ({config.region_id})")
    print(f"bbox        {config.bbox.as_tuple()}")
    print(f"projection  {config.projection.name}")
    print(f"scale       {payload['scale']}")
    print(f"terrain     {config.terrain_source} @ {config.terrain_resolution_m} m")
    print(f"roads       {len(config.roads.classes)} classes")
    print(f"cache       {config.cache_dir}")
    print(f"build       {config.build_dir}")
    if level is not None:
        print(
            f"level       {level.id}: {level.grid.grid_size}x{level.grid.grid_size} @ "
            f"{level.grid.square_size_m} m = {level.grid.extent_m / 1000:.3f} km"
        )
    else:
        print("level       (none configured)")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    """Fetch and cache the geodata a level needs, without building."""
    from ivanovo2beam.build import _level_geographic_bbox, fetch_level_osm
    from ivanovo2beam.terrain.dem import fetch_dem

    config = _load(args)
    console = Console(quiet=args.quiet)
    bbox, _, _ = _level_geographic_bbox(config, margin_deg=0.004)

    console(0.02, "fetching DEM")
    dem_path = fetch_dem(
        bbox,
        config.cache_path("dem"),
        source=config.terrain_source,
        resolution_m=config.terrain_resolution_m,
        force=args.force,
    )
    console(0.4, "fetching OSM")
    _, osm_stats = fetch_level_osm(
        config,
        bbox,
        tile_km=args.osm_tile_km,
        budget_s=args.osm_budget_s,
        progress=console,
        force=args.force,
        pbf_path=args.osm_pbf,
        require_complete=args.require_complete_osm,
    )
    console(1.0, "download complete")
    _emit(
        {
            "dem": {"path": str(dem_path), "bytes": dem_path.stat().st_size},
            "osm": osm_stats,
        },
        as_json=args.json,
    )
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    """Build the level end to end."""
    from ivanovo2beam.build import build_level

    config = _load(args)
    overrides = {}
    if getattr(args, "no_buildings", False):
        overrides["buildings_enabled"] = False
    if getattr(args, "no_vegetation", False):
        overrides["vegetation_enabled"] = False
    elif getattr(args, "with_vegetation", False):
        overrides["vegetation_enabled"] = True
    if getattr(args, "no_water", False):
        overrides["water_enabled"] = False
    if getattr(args, "no_bridges", False):
        overrides["bridges_enabled"] = False
    if getattr(args, "no_railways", False):
        overrides["railways_enabled"] = False

    if overrides:
        config = dataclasses.replace(config, **overrides)

    console = Console(quiet=args.quiet)
    started = time.perf_counter()
    result = build_level(
        config,
        progress=console,
        make_zip=not args.no_zip,
        osm_tile_km=args.osm_tile_km,
        osm_budget_s=args.osm_budget_s,
        osm_pbf=args.osm_pbf,
        require_complete_osm=args.require_complete_osm,
        max_buildings=args.max_buildings,
        asset_manifest=getattr(args, "asset_manifest", None),
        force_download=args.force,
    )
    if args.json:
        _emit(
            {
                "level_id": result.level_id,
                "mod_zip": str(result.mod_zip) if result.mod_zip else None,
                "stats": result.stats,
                "durations": result.durations,
                "warnings": result.warnings,
            },
            as_json=True,
        )
    else:
        print(result.summary())
        print(f"  total       {time.perf_counter() - started:6.1f}s")
    return 0


def cmd_package(args: argparse.Namespace) -> int:
    """Package an already-built level directory into a mod zip."""
    from ivanovo2beam.build import package_level

    config = _load(args)
    if config.level is None:
        raise ConfigError("config has no 'level' block")
    target = package_level(config.build_dir, config.level.id)
    _emit({"mod_zip": str(target), "bytes": target.stat().st_size}, as_json=args.json)
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    """Install a built level into BeamNG's user data folder.

    The level is copied as a loose directory under ``levels/`` rather than
    dropped in ``mods/``. That is the documented workflow for local map
    development and it makes iteration far easier, because the game reloads a
    loose level folder without a restart.
    """
    config = _load(args)
    if config.level is None:
        raise ConfigError("config has no 'level' block")
    source = config.build_dir / "levels" / config.level.id
    if not source.is_dir():
        raise ConfigError(f"nothing built yet at {source}; run 'ivanovo2beam build' first")

    userdata = Path(args.beamng) if args.beamng else _find_beamng_userdata()
    if userdata is None:
        raise ConfigError(
            "could not find the BeamNG user data folder; pass --beamng <path>. "
            "It is normally %LOCALAPPDATA%\\BeamNG\\BeamNG.drive\\current"
        )
    target = userdata / "levels" / config.level.id
    if target.exists() or target.is_symlink():
        if not args.force:
            raise ConfigError(f"{target} already exists; pass --force to overwrite")
        try:
            if target.is_dir() and not target.is_symlink():
                # Purge children in-place instead of rmtree(target) + makedirs(target),
                # avoiding Windows NTFS pending-delete WinError 5 on immediate recreate.
                for child in list(target.iterdir()):
                    if child.is_dir() and not child.is_symlink():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
            else:
                target.unlink()
        except PermissionError as exc:
            raise ConfigError(
                f"cannot overwrite {target}: {exc}. "
                "Close BeamNG.drive first (or switch away from this level) so no file handles lock it."
            ) from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target, dirs_exist_ok=True)
    _emit(
        {
            "installed_to": str(target),
            "userdata": str(userdata),
            "level_id": config.level.id,
            "size_bytes": sum(f.stat().st_size for f in target.rglob("*") if f.is_file()),
        },
        as_json=args.json,
    )
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Check a built level for the mistakes that stop BeamNG loading it."""
    from ivanovo2beam.validation.level import validate_level

    config = _load(args)
    if config.level is None:
        raise ConfigError("config has no 'level' block")
    level_dir = config.build_dir / "levels" / config.level.id
    report = validate_level(level_dir, config, beamng_install=args.beamng)
    if args.json:
        _emit(report.as_dict(), as_json=True)
    else:
        print(report.describe())
    return 0 if report.ok else 1


def cmd_build_oblast_sectors(args: argparse.Namespace) -> int:
    """Build or dry-run seamless Ivanovo Oblast Option B/C streaming sectors."""
    from ivanovo2beam.sectors.oblast import (
        build_oblast_sectors,
        load_oblast_config,
        make_oblast_grid,
        parse_sector_list,
        select_corridor_sectors,
        select_corridors_sectors,
    )

    cfg_path = Path(args.sectors_config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg, presets = load_oblast_config(cfg_path)
    if args.output_dir is not None:
        cfg = dataclasses.replace(cfg, output_dir=Path(args.output_dir))

    use_real_gis = bool(getattr(args, "real_gis", False)) and not bool(getattr(args, "synthetic", False))
    fetch_dem = bool(getattr(args, "fetch_dem", False))
    dem_arg = getattr(args, "dem", None)
    osm_arg = getattr(args, "osm_cache", None)
    emit_level_arg = getattr(args, "emit_level_dir", None)
    level_id_arg = getattr(args, "level_id", None)
    if dem_arg is not None:
        dem_path = Path(dem_arg)
        if not dem_path.is_absolute():
            dem_path = REPO_ROOT / dem_path
    else:
        dem_path = (REPO_ROOT / cfg.dem_path) if (cfg.dem_path and not cfg.dem_path.is_absolute()) else cfg.dem_path
    if osm_arg is not None:
        osm_cache = Path(osm_arg)
        if not osm_cache.is_absolute():
            osm_cache = REPO_ROOT / osm_cache
    else:
        base_osm = cfg.osm_pbf_path or cfg.osm_cache_dir
        osm_cache = (REPO_ROOT / base_osm) if (base_osm and not base_osm.is_absolute()) else base_osm
    emit_level_dir: Path | None = None
    if emit_level_arg is not None:
        p = Path(emit_level_arg)
        emit_level_dir = p if p.is_absolute() else (REPO_ROOT / p)
    elif use_real_gis and cfg.emit_level_dir is not None:
        emit_level_dir = cfg.emit_level_dir if cfg.emit_level_dir.is_absolute() else (REPO_ROOT / cfg.emit_level_dir)
    atlas_dir = (
        (REPO_ROOT / cfg.building_atlas_dir)
        if (cfg.building_atlas_dir and not cfg.building_atlas_dir.is_absolute())
        else cfg.building_atlas_dir
    )

    grid, proj = make_oblast_grid(cfg)
    corridors_arg = getattr(args, "corridors", None)
    if args.sectors:
        selected = parse_sector_list(args.sectors)
        corridor_label = None
    elif corridors_arg:
        names = [token.strip() for token in str(corridors_arg).split(",") if token.strip()]
        selected = select_corridors_sectors(names, grid, proj, presets)
        corridor_label = ",".join(names)
    else:
        corridor_label = args.corridor or "ivanovo_shuya_2sector"
        selected = select_corridor_sectors(corridor_label, grid, proj, presets)

    # For multi-sector corridors, default to the DEM cache directory so
    # CompositeDemElevationSampler blends all matching local cached .tif files.
    if dem_arg is None and len(selected) > 2 and dem_path is not None and dem_path.is_file():
        dem_path = dem_path.parent

    try:
        report = build_oblast_sectors(
            selected,
            cfg,
            corridor=corridor_label,
            dry_run=args.dry_run,
            resume=args.resume,
            max_sectors=args.max_sectors,
            real_gis=use_real_gis,
            dem_path=dem_path if use_real_gis else None,
            osm_cache=osm_cache if use_real_gis else None,
            building_atlas_dir=atlas_dir if use_real_gis else None,
            emit_level_dir=emit_level_dir,
            level_id=level_id_arg,
            fetch_dem=fetch_dem if use_real_gis else False,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise ConfigError(str(exc)) from exc

    if args.json:
        _emit(report.to_dict(), as_json=True)
    else:
        mode = "DRY-RUN" if report.dry_run else "BUILD"
        print(f"oblast-sectors {mode}: corridor={report.corridor or 'custom'}")
        print(f"  selected  {len(report.selected_sectors)} sectors")
        print(f"  built     {len(report.built_sectors)}, skipped {len(report.skipped_sectors)}, failed {len(report.failed_sectors)}")
        print(f"  disk      {report.disk_budget.projected_bytes / (1024**3):.3f} GiB projected, {report.disk_budget.remaining_bytes / (1024**3):.2f} GiB remaining")
        if report.disk_budget.warning:
            print(f"  warning   {report.disk_budget.warning}")
    return 0 if not report.failed_sectors else 1


def _find_beamng_userdata() -> Path | None:
    """Locate BeamNG's user data folder.

    Returns:
        The active user data directory, or ``None`` when not found.
    """
    import os

    env = os.environ.get("BEAMNG_USERDATA")
    if env and Path(env).is_dir():
        return Path(env)
    local = os.environ.get("LOCALAPPDATA")
    if local:
        modern = Path(local) / "BeamNG" / "BeamNG.drive"
        if modern.is_dir():
            current = modern / "current"
            return current if current.is_dir() else modern
    documents = Path.home() / "Documents" / "BeamNG.drive"
    return documents if documents.is_dir() else None


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="rusng",
        description=(
            "RusNG — Russian World Generator: generate a 1:1 scale, drivable map "
            "from open geodata (Ivanovo Oblast initial regional profile). "
            "Legacy internal CLI alias: ivanovo2beam."
        ),
    )
    parser.add_argument("--version", action="version", version=f"RusNG / ivanovo2beam {__version__}")
    parser.add_argument(
        "-c",
        "--config",
        default=DEFAULT_CONFIG,
        help=f"region/level config file (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--overlay",
        action="append",
        default=[],
        help="optional YAML overlay file deep-merged over --config (repeatable, e.g. configs/local_ccd.yaml)",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("-q", "--quiet", action="store_true", help="suppress progress output")

    sub = parser.add_subparsers(dest="command", required=True)

    info = sub.add_parser("info", help="show what the config describes")
    info.set_defaults(func=cmd_info)

    download = sub.add_parser("download", help="fetch and cache DEM and OSM data")
    download.add_argument("--force", action="store_true", help="ignore existing caches")
    download.add_argument("--osm-tile-km", type=float, default=1.5, help="OSM fetch tile size in km")
    download.add_argument(
        "--osm-budget-s",
        type=float,
        default=240.0,
        help="seconds to spend on OSM before stopping with partial data",
    )
    download.set_defaults(func=cmd_download)

    build = sub.add_parser("build", help="build the level end to end")
    build.add_argument("--force", action="store_true", help="ignore existing caches")
    build.add_argument("--no-zip", action="store_true", help="skip packaging the mod archive")
    build.add_argument("--osm-tile-km", type=float, default=1.5, help="OSM fetch tile size in km")
    build.add_argument(
        "--osm-budget-s",
        type=float,
        default=240.0,
        help="seconds to spend on OSM before continuing with partial data",
    )
    build.add_argument(
        "--max-buildings",
        type=int,
        default=None,
        help="optional cap on exported buildings",
    )
    build.add_argument(
        "--asset-manifest",
        type=Path,
        default=None,
        help="optional YAML manifest of external geo-pinned assets and replacement rules",
    )
    build.add_argument("--no-buildings", action="store_true", help="skip building generation")
    build.add_argument("--no-vegetation", action="store_true", help="skip vegetation generation")
    build.add_argument("--with-vegetation", action="store_true", help="enable vegetation generation")
    build.add_argument("--no-water", action="store_true", help="skip water carving and objects")
    build.add_argument("--no-bridges", action="store_true", help="skip 3D procedural bridge structures")
    build.add_argument("--no-railways", action="store_true", help="skip 3D railway tracks")
    for parser_with_osm in (download, build):
        parser_with_osm.add_argument("--osm-pbf", type=Path, help="use this specific .osm.pbf extract")
        parser_with_osm.add_argument(
            "--require-complete-osm", action="store_true", help="refuse incomplete or unverified OSM coverage",
        )
    build.set_defaults(func=cmd_build)

    package = sub.add_parser("package", help="package a built level into a mod zip")
    package.set_defaults(func=cmd_package)

    install = sub.add_parser("install", help="copy a built level into BeamNG")
    install.add_argument("--beamng", help="BeamNG user data folder (auto-detected if omitted)")
    install.add_argument("--force", action="store_true", help="overwrite an existing install")
    install.set_defaults(func=cmd_install)

    validate = sub.add_parser("validate", help="validate a built level")
    validate.add_argument("--beamng", help="BeamNG install root, to check asset references")
    validate.set_defaults(func=cmd_validate)

    oblast = sub.add_parser(
        "build-oblast-sectors",
        help="build or dry-run seamless Ivanovo Oblast Option B/C streaming sectors",
    )
    oblast.add_argument(
        "--sectors-config",
        default="configs/ivanovo_oblast_sectors.yaml",
        help="oblast sector grid YAML config (default: configs/ivanovo_oblast_sectors.yaml)",
    )
    oblast.add_argument(
        "--corridor",
        default=None,
        help="named corridor preset (ivanovo_shuya_2sector, ivanovo_shuya, ivanovo_plyos, ivanovo_kineshma_yuryevets, ivanovo_teikovo, full_oblast)",
    )
    oblast.add_argument(
        "--corridors",
        default=None,
        help="comma-separated corridor presets to union and deduplicate (e.g. ivanovo_shuya,ivanovo_teikovo,ivanovo_plyos,ivanovo_kineshma_yuryevets)",
    )
    oblast.add_argument(
        "--sectors",
        default=None,
        help="comma-separated explicit SectorId list (e.g. sector_x0000_y0000,sector_x0001_y0000)",
    )
    oblast.add_argument("--dry-run", action="store_true", help="plan sectors and run disk budget check only")
    oblast.add_argument("--resume", action="store_true", help="skip sectors already built with matching SHA-256")
    oblast.add_argument("--max-sectors", type=int, default=None, help="cap number of sectors processed")
    oblast.add_argument("--output-dir", default=None, help="override output directory for built sectors")
    oblast.add_argument("--real-gis", action="store_true", help="use real Copernicus DEM + cached OSM data")
    oblast.add_argument("--synthetic", action="store_true", help="force fast synthetic fallback (overrides --real-gis)")
    oblast.add_argument("--fetch-dem", action="store_true", help="explicitly fetch missing Copernicus GLO-30 DEM tiles into DEM cache (disabled by default)")
    oblast.add_argument("--dem", default=None, help="path to cached DEM GeoTIFF or DEM cache directory")
    oblast.add_argument("--osm-cache", default=None, help="path to cached .osm.pbf, .osm XML, or .cache/osm directory")
    oblast.add_argument("--emit-level-dir", default=None, help="optional playable BeamNG level output directory")
    oblast.add_argument("--level-id", default=None, help="override BeamNG level_id (defaults to sanitized --emit-level-dir basename when provided)")
    oblast.set_defaults(func=cmd_build_oblast_sectors)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ConfigError, FileNotFoundError) as exc:
        if args.json and isinstance(exc, ConfigError):
            from ivanovo2beam.osm.acquire import IncompleteOsmCoverage

            if isinstance(exc, IncompleteOsmCoverage):
                _emit({"error": str(exc), "osm": exc.report}, as_json=True)
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:  # pragma: no cover - interactive
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
