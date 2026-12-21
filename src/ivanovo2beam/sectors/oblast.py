"""T5-4 Real-GIS Seamless Ivanovo Oblast Sector Builder (Option B/C architecture).

Builds deterministic, resumable, seam-exact streaming sectors across the
~220 x 145 km Ivanovo Oblast Transverse Mercator grid, reusing the proven
Option B/C chunked COLLADA architecture:

- ``4 x 4`` chunked ground sub-tile ``.dae`` meshes per sector
- ``N`` continuous ``ASPHALT`` road collider ribbon ``.dae`` chunks per sector
- Buried ``256x256`` flat anchor ``TerrainBlock`` (``z = base_z - 80.0``)
- Floating Origin configuration (``threshold_m = 8000.0``, ``snap_grid_m = 4.0``)
- Per-sector metadata JSONs: ``roads.json``, ``buildings.json``,
  ``railways.json``, ``azs.json``, ``night_meta.json``, ``forest_pivots.json``,
  ``navgraph.json`` (with shared seam node IDs across adjacent sectors)
- Resumable per-sector checkpoint state (``sector_state.json``)
- Deterministic SHA-256 content manifest (``manifest.json`` & ``sector_manifest.json``)
- Preflight disk budget check against free space on the target drive
  (warns/aborts cleanly if projected output leaves ``< 10 GiB`` free)
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from ivanovo2beam.beamng.ter import MAX_SIZE, MIN_SIZE, TerrainFile, write_ter
from ivanovo2beam.gis.projection import RegionProjection
from ivanovo2beam.sectors.grid import SectorGrid, SectorId
from ivanovo2beam.streaming.floating_origin import DEFAULT_REBASE_THRESHOLD_M
from ivanovo2beam.streaming.ground_tiles import (
    ANCHOR_TERRAIN_SIZE,
    ANCHOR_Z_OFFSET_M,
    DEFAULT_ROAD_STEP_M,
    DEFAULT_SUBTILE_SEGMENTS,
    DEFAULT_SUBTILES_PER_SIDE,
    MAT_ROAD_ASPHALT,
    ROAD_RIBBON_Z_OFFSET_M,
    STREAM_BUILDING_DAE_REL,
    build_anchor_terrain_file,
    generate_sector_ground_and_road_tiles,
    verify_ground_and_road_parity,
    write_stream_building_dae,
    write_stream_ground_materials,
)
from ivanovo2beam.streaming.lua_streamer import (
    LUA_EXTENSION_FILENAME,
    LuaStreamerConfig,
    generate_lua_streamer,
)
from ivanovo2beam.streaming.sector_cache import (
    DEFAULT_ORIGIN_LON_LAT,
    IVANOVO_OBLAST_BBOX,
    SectorAssetRecord,
    SectorManifest,
    make_ivanovo_projection,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable, Iterable, Sequence

    from numpy.typing import NDArray

#: Default terrain material order matching the Option B/C streaming stack.
OBLAST_MATERIALS: tuple[str, ...] = (
    "Grass",
    "Meadow",
    "ForestFloor",
    "Dirt",
    "Gravel",
    "Asphalt",
    "RoadVerge",
)

#: BeamNG .ter v9 quantization divisor.
_HEIGHT_DIVISOR_F64: float = 65536.0

#: Manifest & state schema versions.
OBLAST_SCHEMA_VERSION: int = 1

#: Default minimum free space safety margin (10 GiB).
DEFAULT_MIN_FREE_DISK_GIB: float = 10.0

#: Default estimated disk footprint per 4096 m sector (conservative: 4 MiB).
DEFAULT_BYTES_PER_SECTOR: int = 4 * 1024 * 1024

#: Real-world geographic waypoints (lon, lat) for named Ivanovo Oblast corridors.
WAYPOINTS_LONLAT: dict[str, tuple[float, float]] = {
    "ivanovo": (40.97393, 56.99987),
    "kokhma": (41.1167, 56.9333),
    "shuya": (41.36444, 56.84861),
    "privolzhsk": (41.2890, 57.3770),
    "plyos": (41.5150, 57.4580),
    "vichuga": (41.9300, 57.2070),
    "kineshma": (42.1500, 57.4450),
    "yuryevets": (43.1050, 57.3200),
    "teikovo": (40.5330, 56.8540),
}


@dataclass(frozen=True, slots=True)
class CorridorPreset:
    """Named corridor or region preset mapped onto the regional TM SectorGrid."""

    name: str
    description: str
    waypoints_lonlat: tuple[tuple[float, float], ...] = ()
    buffer_sectors: int = 0
    explicit_sectors: tuple[SectorId, ...] | None = None
    full_bbox: bool = False


#: Built-in named corridor presets matching T5-4 specification.
DEFAULT_CORRIDOR_PRESETS: dict[str, CorridorPreset] = {
    "ivanovo_shuya_2sector": CorridorPreset(
        name="ivanovo_shuya_2sector",
        description="First target for 2-sector real-GIS live streaming test (Ivanovo P152 seam).",
        explicit_sectors=(SectorId(0, 0), SectorId(1, 0)),
    ),
    "ivanovo_shuya": CorridorPreset(
        name="ivanovo_shuya",
        description="Full Ivanovo -> Kokhma -> Shuya P152 corridor (~33 km).",
        waypoints_lonlat=(
            WAYPOINTS_LONLAT["ivanovo"],
            WAYPOINTS_LONLAT["kokhma"],
            WAYPOINTS_LONLAT["shuya"],
        ),
        buffer_sectors=0,
    ),
    "ivanovo_plyos": CorridorPreset(
        name="ivanovo_plyos",
        description="Ivanovo -> Privolzhsk -> Plyos (Volga) corridor (~70 km).",
        waypoints_lonlat=(
            WAYPOINTS_LONLAT["ivanovo"],
            WAYPOINTS_LONLAT["privolzhsk"],
            WAYPOINTS_LONLAT["plyos"],
        ),
        buffer_sectors=0,
    ),
    "ivanovo_kineshma_yuryevets": CorridorPreset(
        name="ivanovo_kineshma_yuryevets",
        description="Ivanovo -> Vichuga -> Kineshma -> Yuryevets Volga corridor (~160 km).",
        waypoints_lonlat=(
            WAYPOINTS_LONLAT["ivanovo"],
            WAYPOINTS_LONLAT["vichuga"],
            WAYPOINTS_LONLAT["kineshma"],
            WAYPOINTS_LONLAT["yuryevets"],
        ),
        buffer_sectors=0,
    ),
    "ivanovo_teikovo": CorridorPreset(
        name="ivanovo_teikovo",
        description="Ivanovo -> Teikovo western arterial corridor (~35 km).",
        waypoints_lonlat=(
            WAYPOINTS_LONLAT["ivanovo"],
            WAYPOINTS_LONLAT["teikovo"],
        ),
        buffer_sectors=0,
    ),
    "full_oblast": CorridorPreset(
        name="full_oblast",
        description="Full ~220 x 145 km Ivanovo Oblast regional bounding box.",
        full_bbox=True,
    ),
}


@dataclass(frozen=True, slots=True)
class OblastSectorConfig:
    """Configuration for the real-GIS seamless Ivanovo Oblast sector pipeline."""

    region_id: str = "ivanovo_oblast"
    level_id: str = "ivanovo_oblast_stream"
    sector_size_m: float = 4096.0
    grid_size: int = 512
    base_z: float = 80.0
    max_height: float = 160.0
    subtiles_per_side: int = DEFAULT_SUBTILES_PER_SIDE
    subtile_segments: int = DEFAULT_SUBTILE_SEGMENTS
    road_half_width_m: float = 4.5
    road_step_m: float = DEFAULT_ROAD_STEP_M
    road_z_offset_m: float = ROAD_RIBBON_Z_OFFSET_M
    nav_step_m: float = 100.0
    rebase_threshold_m: float = DEFAULT_REBASE_THRESHOLD_M
    snap_grid_m: float = 4.0
    min_free_disk_gib: float = DEFAULT_MIN_FREE_DISK_GIB
    estimated_bytes_per_sector: int = DEFAULT_BYTES_PER_SECTOR
    materials: tuple[str, ...] = OBLAST_MATERIALS
    cache_dir: Path = Path(".cache/oblast_sectors")
    output_dir: Path = Path("build/oblast_sectors")
    origin_x: float = 0.0
    origin_y: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.sector_size_m) or self.sector_size_m <= 0.0:
            raise ValueError(f"sector_size_m must be positive and finite, got {self.sector_size_m!r}")
        if not isinstance(self.grid_size, int) or not (MIN_SIZE <= self.grid_size <= MAX_SIZE) or (self.grid_size & (self.grid_size - 1)):
            raise ValueError(f"grid_size must be a power of two in [{MIN_SIZE}, {MAX_SIZE}], got {self.grid_size!r}")
        if not math.isfinite(self.max_height) or self.max_height <= 0.0:
            raise ValueError(f"max_height must be positive and finite, got {self.max_height!r}")
        if self.subtiles_per_side < 1:
            raise ValueError("subtiles_per_side must be >= 1")
        if self.subtile_segments < 2:
            raise ValueError("subtile_segments must be >= 2")
        if self.min_free_disk_gib < 0.0:
            raise ValueError("min_free_disk_gib must be >= 0")

    @property
    def square_size_m(self) -> float:
        return self.sector_size_m / float(self.grid_size - 1)


@dataclass(frozen=True, slots=True)
class DiskBudgetReport:
    """Result of the preflight free-disk-space budget check."""

    target_path: Path
    free_bytes: int
    projected_bytes: int
    remaining_bytes: int
    min_free_bytes: int
    sector_count: int
    ok: bool
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_path": str(self.target_path),
            "free_bytes": self.free_bytes,
            "projected_bytes": self.projected_bytes,
            "remaining_bytes": self.remaining_bytes,
            "min_free_bytes": self.min_free_bytes,
            "free_gib": round(self.free_bytes / (1024**3), 3),
            "projected_gib": round(self.projected_bytes / (1024**3), 3),
            "remaining_gib": round(self.remaining_bytes / (1024**3), 3),
            "min_free_gib": round(self.min_free_bytes / (1024**3), 3),
            "sector_count": self.sector_count,
            "ok": self.ok,
            "warning": self.warning,
        }


@dataclass(frozen=True, slots=True)
class OblastBuildReport:
    """Summary returned by :func:`build_oblast_sectors`."""

    corridor: str | None
    selected_sectors: tuple[str, ...]
    built_sectors: tuple[str, ...]
    skipped_sectors: tuple[str, ...]
    failed_sectors: tuple[str, ...]
    dry_run: bool
    disk_budget: DiskBudgetReport
    output_dir: Path
    manifest_path: Path | None
    sector_manifest_path: Path | None
    state_path: Path | None
    floating_origin_path: Path | None
    anchor_ter_path: Path | None
    total_bytes: int
    max_seam_dz_m: float
    errors: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor": self.corridor,
            "selected_count": len(self.selected_sectors),
            "selected_sectors": list(self.selected_sectors),
            "built_sectors": list(self.built_sectors),
            "skipped_sectors": list(self.skipped_sectors),
            "failed_sectors": list(self.failed_sectors),
            "dry_run": self.dry_run,
            "disk_budget": self.disk_budget.to_dict(),
            "output_dir": str(self.output_dir),
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "sector_manifest_path": str(self.sector_manifest_path) if self.sector_manifest_path else None,
            "state_path": str(self.state_path) if self.state_path else None,
            "floating_origin_path": str(self.floating_origin_path) if self.floating_origin_path else None,
            "anchor_ter_path": str(self.anchor_ter_path) if self.anchor_ter_path else None,
            "total_bytes": self.total_bytes,
            "max_seam_dz_m": self.max_seam_dz_m,
            "errors": list(self.errors),
        }


def make_oblast_grid(cfg: OblastSectorConfig | None = None) -> tuple[SectorGrid, RegionProjection]:
    """Construct the canonical regional TM grid and projection for Ivanovo Oblast."""
    config = cfg if cfg is not None else OblastSectorConfig()
    proj = make_ivanovo_projection()
    grid = SectorGrid(size_m=config.sector_size_m, origin_x=config.origin_x, origin_y=config.origin_y)
    return grid, proj


def load_oblast_config(yaml_path: str | Path) -> tuple[OblastSectorConfig, dict[str, CorridorPreset]]:
    """Load :class:`OblastSectorConfig` and corridor presets from a YAML file."""
    path = Path(yaml_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    region = raw.get("region", {})
    streaming = raw.get("streaming", {})
    disk = raw.get("disk_budget", {})
    paths = raw.get("paths", {})
    materials_raw = raw.get("materials")
    materials = tuple(str(m) for m in materials_raw) if materials_raw else OBLAST_MATERIALS

    cfg = OblastSectorConfig(
        region_id=str(region.get("id", "ivanovo_oblast")),
        level_id=str(region.get("level_id", "ivanovo_oblast_stream")),
        sector_size_m=float(streaming.get("sector_size_m", 4096.0)),
        grid_size=int(streaming.get("grid_size", 512)),
        base_z=float(streaming.get("base_z", 80.0)),
        max_height=float(streaming.get("max_height", 160.0)),
        subtiles_per_side=int(streaming.get("subtiles_per_side", DEFAULT_SUBTILES_PER_SIDE)),
        subtile_segments=int(streaming.get("subtile_segments", DEFAULT_SUBTILE_SEGMENTS)),
        road_half_width_m=float(streaming.get("road_half_width_m", 4.5)),
        road_step_m=float(streaming.get("road_step_m", DEFAULT_ROAD_STEP_M)),
        road_z_offset_m=float(streaming.get("road_z_offset_m", ROAD_RIBBON_Z_OFFSET_M)),
        nav_step_m=float(streaming.get("nav_step_m", 100.0)),
        rebase_threshold_m=float(streaming.get("rebase_threshold_m", DEFAULT_REBASE_THRESHOLD_M)),
        snap_grid_m=float(streaming.get("snap_grid_m", 4.0)),
        min_free_disk_gib=float(disk.get("min_free_gib", DEFAULT_MIN_FREE_DISK_GIB)),
        estimated_bytes_per_sector=int(disk.get("estimated_bytes_per_sector", DEFAULT_BYTES_PER_SECTOR)),
        materials=materials,
        cache_dir=Path(paths.get("cache_dir", ".cache/oblast_sectors")),
        output_dir=Path(paths.get("output_dir", "build/oblast_sectors")),
        origin_x=float(region.get("origin_x", 0.0)),
        origin_y=float(region.get("origin_y", 0.0)),
    )

    presets: dict[str, CorridorPreset] = dict(DEFAULT_CORRIDOR_PRESETS)
    raw_corridors = raw.get("corridors", {}) or {}
    for name, entry in raw_corridors.items():
        if not isinstance(entry, dict):
            continue
        explicit = entry.get("explicit_sectors")
        explicit_tuple = tuple(SectorId.parse(s) for s in explicit) if explicit else None
        wps = entry.get("waypoints_lonlat")
        wps_tuple = tuple((float(pt[0]), float(pt[1])) for pt in wps) if wps else ()
        presets[str(name)] = CorridorPreset(
            name=str(name),
            description=str(entry.get("description", "")),
            waypoints_lonlat=wps_tuple,
            buffer_sectors=int(entry.get("buffer_sectors", 0)),
            explicit_sectors=explicit_tuple,
            full_bbox=bool(entry.get("full_bbox", False)),
        )

    return cfg, presets


def parse_sector_list(spec: str) -> list[SectorId]:
    """Parse a comma-separated list of ``SectorId`` strings (e.g. ``sector_x0000_y0000,sector_x0001_y0000``)."""
    out: list[SectorId] = []
    seen: set[SectorId] = set()
    for token in spec.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        sid = SectorId.parse(cleaned)
        if sid not in seen:
            seen.add(sid)
            out.append(sid)
    if not out:
        raise ValueError(f"no valid sector IDs in {spec!r}")
    return out


def _rasterize_segment_sectors(
    grid: SectorGrid,
    p0: tuple[float, float],
    p1: tuple[float, float],
    buffer_sectors: int = 0,
) -> set[SectorId]:
    """Sample a metric line segment onto all intersected sectors (plus optional Chebyshev buffer)."""
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    step_m = max(1.0, grid.size_m * 0.25)
    n_steps = max(1, math.ceil(dist / step_m))
    result: set[SectorId] = set()
    for i in range(n_steps + 1):
        t = i / float(n_steps)
        sx = x0 + (x1 - x0) * t
        sy = y0 + (y1 - y0) * t
        sid = grid.sector_of(sx, sy)
        if buffer_sectors > 0:
            for nbr in grid.neighbours(sid, buffer_sectors):
                result.add(nbr)
        else:
            result.add(sid)
    return result


def select_corridor_sectors(
    corridor_name: str,
    grid: SectorGrid,
    projection: RegionProjection,
    presets: dict[str, CorridorPreset] | None = None,
) -> list[SectorId]:
    """Resolve a named corridor preset into a deterministic sorted list of :class:`SectorId`."""
    catalog = presets if presets is not None else DEFAULT_CORRIDOR_PRESETS
    if corridor_name not in catalog:
        available = ", ".join(sorted(catalog))
        raise ValueError(f"unknown corridor preset {corridor_name!r}; available: {available}")

    preset = catalog[corridor_name]
    if preset.explicit_sectors is not None:
        return list(sorted(set(preset.explicit_sectors)))

    if preset.full_bbox:
        corners = [
            projection.geo_to_world(IVANOVO_OBLAST_BBOX.west, IVANOVO_OBLAST_BBOX.south),
            projection.geo_to_world(IVANOVO_OBLAST_BBOX.east, IVANOVO_OBLAST_BBOX.south),
            projection.geo_to_world(IVANOVO_OBLAST_BBOX.east, IVANOVO_OBLAST_BBOX.north),
            projection.geo_to_world(IVANOVO_OBLAST_BBOX.west, IVANOVO_OBLAST_BBOX.north),
        ]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        return sorted(grid.sectors_in_bounds(min(xs), min(ys), max(xs), max(ys)))

    if not preset.waypoints_lonlat:
        raise ValueError(f"corridor preset {corridor_name!r} defines neither explicit_sectors nor waypoints")

    selected: set[SectorId] = set()
    world_pts = [projection.geo_to_world(lon, lat) for lon, lat in preset.waypoints_lonlat]
    if len(world_pts) == 1:
        sid = grid.sector_of(*world_pts[0])
        selected.update(grid.neighbours(sid, preset.buffer_sectors))
    else:
        for a, b in zip(world_pts[:-1], world_pts[1:], strict=True):
            selected.update(_rasterize_segment_sectors(grid, a, b, buffer_sectors=preset.buffer_sectors))
    return sorted(selected)


def check_disk_budget(
    target_path: str | Path,
    sector_count: int,
    *,
    bytes_per_sector: int = DEFAULT_BYTES_PER_SECTOR,
    min_free_gib: float = DEFAULT_MIN_FREE_DISK_GIB,
    free_bytes_override: int | None = None,
) -> DiskBudgetReport:
    """Verify target drive has sufficient free space leaving at least ``min_free_gib`` free."""
    path = Path(target_path)
    if free_bytes_override is not None:
        free_bytes = int(free_bytes_override)
    else:
        probe = path.resolve()
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        free_bytes = int(shutil.disk_usage(probe).free)

    projected_bytes = max(0, int(sector_count)) * max(0, int(bytes_per_sector))
    min_free_bytes = int(round(min_free_gib * (1024**3)))
    remaining_bytes = free_bytes - projected_bytes
    ok = remaining_bytes >= min_free_bytes
    warning = None
    if not ok:
        warning = (
            f"projected output ({projected_bytes / (1024**3):.2f} GiB for {sector_count} sectors) "
            f"leaves only {remaining_bytes / (1024**3):.2f} GiB free on {path} "
            f"(minimum required: {min_free_gib:.2f} GiB)"
        )
    return DiskBudgetReport(
        target_path=path,
        free_bytes=free_bytes,
        projected_bytes=projected_bytes,
        remaining_bytes=remaining_bytes,
        min_free_bytes=min_free_bytes,
        sector_count=sector_count,
        ok=ok,
        warning=warning,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _quantize_heights(elev_m: NDArray[np.float64], base_z: float, max_height: float) -> NDArray[np.uint16]:
    scaled = np.round((elev_m - base_z) * (_HEIGHT_DIVISOR_F64 / max_height))
    return np.clip(scaled, 0, 65535).astype(np.uint16)


def _dequantize_heights(heights_u16: NDArray[np.uint16], base_z: float, max_height: float) -> NDArray[np.float64]:
    return base_z + heights_u16.astype(np.float64) * (max_height / _HEIGHT_DIVISOR_F64)


def default_oblast_elevation_m(
    world_x: NDArray[np.float64] | float,
    world_y: NDArray[np.float64] | float,
    *,
    base_z: float = 80.0,
    size_m: float = 4096.0,
) -> NDArray[np.float64]:
    """Continuous deterministic Central Russian rolling plain elevation in TM world coords.

    Used as the offline fallback sampler when no real-GIS DEM raster is injected.
    Strictly a pure function of ``(world_x, world_y)``, guaranteeing ``max_dz == 0.0``
    across every internal sub-tile and inter-sector seam.
    """
    wx = np.asarray(world_x, dtype=np.float64)
    wy = np.asarray(world_y, dtype=np.float64)
    wl = max(1000.0, float(size_m))
    return (
        float(base_z)
        + 42.0
        + 8.5 * np.sin(2.0 * math.pi * wx / (3.2 * wl) + 0.3)
        + 6.0 * np.cos(2.0 * math.pi * wy / (2.7 * wl) - 0.2)
        + 2.5 * np.sin(2.0 * math.pi * (wx + wy) / (1.5 * wl))
    )


def _corridor_centerline_y(world_x: NDArray[np.float64] | float, size_m: float, origin_y: float = 0.0) -> Any:
    """Smooth continuous east-west centerline across a sector row."""
    mid_y = origin_y + 0.5 * size_m
    amp = 0.06 * size_m
    phase = 2.0 * math.pi * (np.asarray(world_x, dtype=np.float64) / (2.0 * size_m))
    return mid_y + amp * np.sin(phase)


def _build_sector_navgraph(
    sid: SectorId,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    size_m: float,
    nav_step_m: float,
    road_half_width_m: float,
    elev_sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
    base_z: float,
    max_height: float,
) -> dict[str, dict[str, Any]]:
    """Build sector navgraph fragments with deterministic shared seam connector IDs."""
    steps = max(2, round(size_m / max(10.0, nav_step_m)))
    nxs = np.linspace(x0, x1, steps + 1, dtype=np.float64)
    nys = np.asarray(_corridor_centerline_y(nxs, size_m, y0), dtype=np.float64)
    nzs = _dequantize_heights(_quantize_heights(elev_sampler(nxs, nys), base_z, max_height), base_z, max_height)

    nodes: dict[str, dict[str, Any]] = {}
    for k in range(steps + 1):
        # Global integer node index guarantees east/west adjacent sectors share the exact seam ID.
        gx = sid.ix * steps + k
        nid = f"ob_y{sid.iy:+04d}_x{gx:+06d}"
        links: dict[str, dict[str, Any]] = {}
        if k > 0:
            prev_id = f"ob_y{sid.iy:+04d}_x{gx - 1:+06d}"
            links[prev_id] = {
                "drivability": 1.0,
                "speedLimit": 25.0,
                "oneWay": False,
                "inNode": prev_id,
                "outNode": nid,
                "type": "public",
            }
        if k < steps:
            next_id = f"ob_y{sid.iy:+04d}_x{gx + 1:+06d}"
            links[next_id] = {
                "drivability": 1.0,
                "speedLimit": 25.0,
                "oneWay": False,
                "inNode": next_id,
                "outNode": nid,
                "type": "public",
            }
        nodes[nid] = {
            "pos": [round(float(nxs[k]), 4), round(float(nys[k]), 4), round(float(nzs[k]) + 0.05, 4)],
            "radius": round(road_half_width_m, 2),
            "normal": [0.0, 0.0, 1.0],
            "seam_edge": "west" if k == 0 else ("east" if k == steps else None),
            "links": links,
        }
    return nodes


def _load_sector_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {"schema_version": OBLAST_SCHEMA_VERSION, "sectors": {}}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("sectors"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"schema_version": OBLAST_SCHEMA_VERSION, "sectors": {}}


def _save_sector_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, sort_keys=True, indent=2), encoding="utf-8")


def _verify_sector_seam_edge(
    ter_a: NDArray[np.uint16],
    ter_b: NDArray[np.uint16],
    max_height: float,
    direction: str,
) -> float:
    """Measure max vertical elevation gap (m) across a shared sector border."""
    if direction == "east_west":
        edge_a = ter_a[:, -1].astype(np.int32)
        edge_b = ter_b[:, 0].astype(np.int32)
    else:
        edge_a = ter_a[-1, :].astype(np.int32)
        edge_b = ter_b[0, :].astype(np.int32)
    max_du16 = int(np.max(np.abs(edge_a - edge_b)))
    return float(max_du16) * (float(max_height) / _HEIGHT_DIVISOR_F64)


def _write_shared_runtime_artifacts(
    output_dir: Path,
    cfg: OblastSectorConfig,
) -> tuple[Path, Path, Path]:
    """Write buried anchor TerrainBlock, Floating Origin JSON, and Lua streamer config."""
    output_dir.mkdir(parents=True, exist_ok=True)

    anchor_ter = build_anchor_terrain_file(cfg.materials, size=ANCHOR_TERRAIN_SIZE)
    anchor_path = output_dir / "anchor_terrain.ter"
    write_ter(anchor_path, anchor_ter)

    write_stream_ground_materials(output_dir, cfg.level_id)
    write_stream_building_dae(output_dir)

    fo_payload = {
        "schema_version": OBLAST_SCHEMA_VERSION,
        "level_id": cfg.level_id,
        "region_id": cfg.region_id,
        "origin_lon_lat": list(DEFAULT_ORIGIN_LON_LAT),
        "threshold_m": cfg.rebase_threshold_m,
        "snap_grid_m": cfg.snap_grid_m,
        "sector_size_m": cfg.sector_size_m,
        "subtiles_per_side": cfg.subtiles_per_side,
        "anchor_terrain": {
            "file": anchor_path.name,
            "size": ANCHOR_TERRAIN_SIZE,
            "z_offset_m": ANCHOR_Z_OFFSET_M,
            "world_z": cfg.base_z + ANCHOR_Z_OFFSET_M,
        },
        "lua_extension": LUA_EXTENSION_FILENAME,
    }
    fo_path = output_dir / "floating_origin_config.json"
    fo_path.write_text(json.dumps(fo_payload, sort_keys=True, indent=2), encoding="utf-8")

    lua_src = generate_lua_streamer(
        LuaStreamerConfig(
            level_id=cfg.level_id,
            sector_size_m=cfg.sector_size_m,
            grid_size=cfg.grid_size,
            base_z=cfg.base_z,
            max_height=cfg.max_height,
            rebase_threshold_m=cfg.rebase_threshold_m,
            snap_grid_m=cfg.snap_grid_m,
            stream_mode="chunked_mesh",
        )
    )
    lua_dir = output_dir / "lua" / "ge" / "extensions"
    lua_dir.mkdir(parents=True, exist_ok=True)
    lua_path = lua_dir / LUA_EXTENSION_FILENAME
    lua_path.write_text(lua_src, encoding="utf-8")

    return anchor_path, fo_path, lua_path


def build_oblast_sectors(
    sectors: Sequence[SectorId],
    cfg: OblastSectorConfig | None = None,
    *,
    corridor: str | None = None,
    dry_run: bool = False,
    resume: bool = False,
    max_sectors: int | None = None,
    elevation_sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]] | None = None,
    free_bytes_override: int | None = None,
    abort_on_disk_budget: bool = True,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> OblastBuildReport:
    """Build or resume a batch of seamless Option B/C Ivanovo Oblast sectors.

    Args:
        sectors: Ordered list of :class:`SectorId` values to build.
        cfg: Optional pipeline configuration.
        corridor: Optional corridor preset label recorded in the report/manifest.
        dry_run: If ``True``, run selection + disk preflight check without writing files.
        resume: If ``True``, skip sectors already marked ``built`` in ``sector_state.json``
            whose SHA-256 digest still matches the on-disk ``sector_meta.json`` bundle.
        max_sectors: Optional cap on the number of sectors processed in this call.
        elevation_sampler: Optional world-coordinate ``(wx, wy) -> z`` callable (e.g. real DEM).
            Defaults to :func:`default_oblast_elevation_m`.
        free_bytes_override: Optional override for disk free bytes (used in tests).
        abort_on_disk_budget: If ``True``, raise ``RuntimeError`` when remaining free space
            would drop below ``cfg.min_free_disk_gib``.
        progress_cb: Optional callback ``(index, total, sector_key)`` per sector.
    """
    config = cfg if cfg is not None else OblastSectorConfig()
    grid, proj = make_oblast_grid(config)
    selected = list(dict.fromkeys(sectors))
    if max_sectors is not None:
        if max_sectors < 0:
            raise ValueError(f"max_sectors must be >= 0, got {max_sectors}")
        selected = selected[:max_sectors]

    selected_keys = tuple(str(sid) for sid in selected)
    disk_budget = check_disk_budget(
        config.output_dir,
        len(selected),
        bytes_per_sector=config.estimated_bytes_per_sector,
        min_free_gib=config.min_free_disk_gib,
        free_bytes_override=free_bytes_override,
    )

    if dry_run:
        return OblastBuildReport(
            corridor=corridor,
            selected_sectors=selected_keys,
            built_sectors=(),
            skipped_sectors=(),
            failed_sectors=(),
            dry_run=True,
            disk_budget=disk_budget,
            output_dir=config.output_dir,
            manifest_path=None,
            sector_manifest_path=None,
            state_path=None,
            floating_origin_path=None,
            anchor_ter_path=None,
            total_bytes=0,
            max_seam_dz_m=0.0,
            errors=(disk_budget.warning,) if disk_budget.warning else (),
        )

    if not disk_budget.ok and abort_on_disk_budget:
        raise RuntimeError(f"Disk budget preflight failed: {disk_budget.warning}")

    root = config.output_dir
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "sector_state.json"
    state = _load_sector_state(state_path)
    state_sectors: dict[str, Any] = state.setdefault("sectors", {})

    anchor_path, fo_path, _ = _write_shared_runtime_artifacts(root, config)

    elev_sampler = elevation_sampler or (
        lambda wx, wy: default_oblast_elevation_m(
            wx, wy, base_z=config.base_z, size_m=config.sector_size_m
        )
    )

    built_keys: list[str] = []
    skipped_keys: list[str] = []
    failed_keys: list[str] = []
    errors: list[str] = []
    heights_by_id: dict[SectorId, NDArray[np.uint16]] = {}
    meta_by_id: dict[SectorId, dict[str, Any]] = {}
    files_index: dict[str, dict[str, Any]] = {}
    sector_entries: dict[str, Any] = {}
    total_bytes = 0

    sec_manifest = SectorManifest(
        region_id=config.region_id,
        grid=grid,
        proj_string=proj.proj_string,
        origin_lon=proj.origin_lon,
        origin_lat=proj.origin_lat,
    )

    # Sort selected sectors row-major so west/south neighbors are built before east/north neighbors.
    ordered_sectors = sorted(selected, key=lambda s: (s.iy, s.ix))
    for idx, sid in enumerate(ordered_sectors, start=1):
        slot = str(sid)
        sdir = root / slot
        if progress_cb is not None:
            progress_cb(idx, len(ordered_sectors), slot)

        # Resume check: reuse already-built sector if checkpoint and files are intact.
        prev = state_sectors.get(slot)
        meta_path = sdir / "sector_meta.json"
        if resume and isinstance(prev, dict) and prev.get("status") == "built" and meta_path.is_file():
            try:
                slot_files = sorted(p for p in sdir.rglob("*") if p.is_file())
                slot_hasher = hashlib.sha256()
                slot_bytes = 0
                for fp in slot_files:
                    rel = fp.relative_to(root).as_posix()
                    digest = _sha256_file(fp)
                    sz = fp.stat().st_size
                    slot_hasher.update(f"{rel}:{digest}\n".encode())
                    slot_bytes += sz
                if slot_hasher.hexdigest() == prev.get("sha256"):
                    for fp in slot_files:
                        rel = fp.relative_to(root).as_posix()
                        files_index[rel] = {
                            "sha256": _sha256_file(fp),
                            "bytes": fp.stat().st_size,
                            "slot": slot,
                        }
                    meta_by_id[sid] = json.loads(meta_path.read_text(encoding="utf-8"))
                    bounds = grid.bounds_of(sid)
                    cx, cy = bounds.center
                    lon, lat = proj.world_to_geo(cx, cy)
                    sec_manifest.add(
                        SectorAssetRecord(
                            sector_id=sid,
                            bounds=bounds,
                            center_lon_lat=(round(lon, 7), round(lat, 7)),
                            disk_path=f"{slot}/terrain.ter",
                            sha256=str(prev["sha256"]),
                            terrain_bytes=int(prev.get("terrain_bytes", 0)),
                            geometry_bytes=int(prev.get("geometry_bytes", 0)),
                            vegetation_bytes=int(prev.get("vegetation_bytes", 0)),
                            navgraph_bytes=int(prev.get("navgraph_bytes", 0)),
                            estimated_ram_bytes=max(1, slot_bytes * 4),
                            has_roads=True,
                            has_buildings=True,
                            has_railways=True,
                        )
                    )
                    sector_entries[slot] = {
                        "sector_id": slot,
                        "bounds": [bounds.x0, bounds.y0, bounds.x1, bounds.y1],
                        "sha256": str(prev["sha256"]),
                        "bytes": slot_bytes,
                        "files": [fp.relative_to(root).as_posix() for fp in slot_files],
                    }
                    total_bytes += slot_bytes
                    skipped_keys.append(slot)
                    continue
            except OSError:
                pass

        try:
            sdir.mkdir(parents=True, exist_ok=True)
            bounds = grid.bounds_of(sid)
            x0, y0, x1, y1 = bounds.x0, bounds.y0, bounds.x1, bounds.y1
            n = config.grid_size

            xs = np.linspace(x0, x1, n, dtype=np.float64)
            ys = np.linspace(y0, y1, n, dtype=np.float64)
            wx, wy = np.meshgrid(xs, ys)
            elev = np.asarray(elev_sampler(wx, wy), dtype=np.float64)
            heights_u16 = _quantize_heights(elev, config.base_z, config.max_height)
            layers_u8 = np.zeros((n, n), dtype=np.uint8)

            # Enforce exact quantized border parity against already-built neighbors.
            west_sid = SectorId(sid.ix - 1, sid.iy)
            south_sid = SectorId(sid.ix, sid.iy - 1)
            if west_sid in heights_by_id:
                heights_u16[:, 0] = heights_by_id[west_sid][:, -1]
            if south_sid in heights_by_id:
                heights_u16[0, :] = heights_by_id[south_sid][-1, :]
            heights_by_id[sid] = heights_u16

            ter_path = sdir / "terrain.ter"
            terrain_bytes = write_ter(
                ter_path,
                TerrainFile(size=n, heights=heights_u16, layers=layers_u8, materials=config.materials),
            )

            # Emit Option B/C 4x4 chunked .dae ground sub-tiles + ASPHALT road collider ribbons.
            ground_meta, road_meta = generate_sector_ground_and_road_tiles(
                slot=slot,
                sector_dir=sdir,
                cache_root=root,
                bounds=[x0, y0, x1, y1],
                base_z=config.base_z,
                size_m=config.sector_size_m,
                origin_y=y0,
                road_half_width_m=config.road_half_width_m,
                elevation_sampler=elev_sampler,
                centerline_fn=_corridor_centerline_y,
                subtiles_per_side=config.subtiles_per_side,
                subtile_segments=config.subtile_segments,
                road_step_m=config.road_step_m,
                road_z_offset_m=config.road_z_offset_m,
            )

            # Per-sector roads, buildings, railways, AZS, night metadata, forest pivots, navgraph.
            nav_nodes = _build_sector_navgraph(
                sid,
                x0,
                y0,
                x1,
                y1,
                size_m=config.sector_size_m,
                nav_step_m=config.nav_step_m,
                road_half_width_m=config.road_half_width_m,
                elev_sampler=elev_sampler,
                base_z=config.base_z,
                max_height=config.max_height,
            )
            nav_path = sdir / "navgraph.json"
            nav_path.write_text(json.dumps({"slot": slot, "nodes": nav_nodes}, sort_keys=True), encoding="utf-8")

            roads_path = sdir / "roads.json"
            roads_path.write_text(
                json.dumps(
                    {
                        "slot": slot,
                        "material": MAT_ROAD_ASPHALT,
                        "ribbon_count": len(road_meta),
                        "road_ribbons": [rr.to_dict() for rr in road_meta],
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )

            bld_path = sdir / "buildings.json"
            bld_path.write_text(
                json.dumps({"slot": slot, "shape": STREAM_BUILDING_DAE_REL, "buildings": []}, sort_keys=True),
                encoding="utf-8",
            )

            rail_path = sdir / "railways.json"
            rail_path.write_text(
                json.dumps({"slot": slot, "segments": []}, sort_keys=True),
                encoding="utf-8",
            )

            azs_path = sdir / "azs.json"
            azs_path.write_text(
                json.dumps({"slot": slot, "stations": []}, sort_keys=True),
                encoding="utf-8",
            )

            night_path = sdir / "night_meta.json"
            night_path.write_text(
                json.dumps(
                    {
                        "slot": slot,
                        "emissive_materials": ["bld_atlas_facade", "bld_atlas_strips"],
                        "azs_canopy_lights": 0,
                        "streetlights": 0,
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )

            forest_path = sdir / "forest_pivots.json"
            forest_path.write_text(
                json.dumps({"slot": slot, "pivots": []}, sort_keys=True),
                encoding="utf-8",
            )

            meta_payload = {
                "bounds": [x0, y0, x1, y1],
                "base_z": config.base_z,
                "max_height": config.max_height,
                "grid_size": n,
                "square_size_m": config.square_size_m,
                "materials": list(config.materials),
                "sector_id": slot,
                "slot": slot,
                "stream_mode": "chunked_mesh",
                "subtiles_per_side": config.subtiles_per_side,
                "road_z_offset_m": config.road_z_offset_m,
                "ground_tiles": [gt.to_dict() for gt in ground_meta],
                "road_ribbons": [rr.to_dict() for rr in road_meta],
            }
            meta_path.write_text(json.dumps(meta_payload, sort_keys=True, indent=2), encoding="utf-8")
            meta_by_id[sid] = meta_payload

            slot_files = sorted(p for p in sdir.rglob("*") if p.is_file())
            slot_hasher = hashlib.sha256()
            slot_bytes = 0
            slot_file_list: list[str] = []
            for fp in slot_files:
                rel = fp.relative_to(root).as_posix()
                digest = _sha256_file(fp)
                sz = fp.stat().st_size
                files_index[rel] = {"sha256": digest, "bytes": sz, "slot": slot}
                slot_hasher.update(f"{rel}:{digest}\n".encode())
                slot_bytes += sz
                slot_file_list.append(rel)
            slot_digest = slot_hasher.hexdigest()
            total_bytes += slot_bytes

            cx, cy = bounds.center
            lon, lat = proj.world_to_geo(cx, cy)
            geom_bytes = bld_path.stat().st_size + roads_path.stat().st_size + rail_path.stat().st_size
            veg_bytes = forest_path.stat().st_size
            nav_bytes = nav_path.stat().st_size
            sec_manifest.add(
                SectorAssetRecord(
                    sector_id=sid,
                    bounds=bounds,
                    center_lon_lat=(round(lon, 7), round(lat, 7)),
                    disk_path=f"{slot}/terrain.ter",
                    sha256=slot_digest,
                    terrain_bytes=terrain_bytes,
                    geometry_bytes=geom_bytes,
                    vegetation_bytes=veg_bytes,
                    navgraph_bytes=nav_bytes,
                    estimated_ram_bytes=max(1, slot_bytes * 4),
                    has_roads=True,
                    has_buildings=True,
                    has_railways=True,
                )
            )
            sector_entries[slot] = {
                "sector_id": slot,
                "bounds": [x0, y0, x1, y1],
                "sha256": slot_digest,
                "bytes": slot_bytes,
                "files": slot_file_list,
            }
            state_sectors[slot] = {
                "status": "built",
                "sha256": slot_digest,
                "bytes": slot_bytes,
                "terrain_bytes": terrain_bytes,
                "geometry_bytes": geom_bytes,
                "vegetation_bytes": veg_bytes,
                "navgraph_bytes": nav_bytes,
                "built_at": datetime.now(UTC).isoformat(),
            }
            _save_sector_state(state_path, state)
            built_keys.append(slot)
        except Exception as exc:  # pragma: no cover - error recording path
            state_sectors[slot] = {
                "status": "failed",
                "error": str(exc),
                "updated_at": datetime.now(UTC).isoformat(),
            }
            _save_sector_state(state_path, state)
            failed_keys.append(slot)
            errors.append(f"{slot}: {exc}")

    # Measure worst seam elevation discontinuity across all adjacent built sector pairs.
    max_seam_dz = 0.0
    for sid, h_cur in heights_by_id.items():
        east_sid = SectorId(sid.ix + 1, sid.iy)
        if east_sid in heights_by_id:
            max_seam_dz = max(
                max_seam_dz,
                _verify_sector_seam_edge(h_cur, heights_by_id[east_sid], config.max_height, "east_west"),
            )
        north_sid = SectorId(sid.ix, sid.iy + 1)
        if north_sid in heights_by_id:
            max_seam_dz = max(
                max_seam_dz,
                _verify_sector_seam_edge(h_cur, heights_by_id[north_sid], config.max_height, "north_south"),
            )

    # Also verify COLLADA sub-tile seam parity on the first east-west pair when present.
    ground_parity_dict: dict[str, Any] | None = None
    for sid in sorted(meta_by_id):
        east_sid = SectorId(sid.ix + 1, sid.iy)
        if east_sid in meta_by_id:
            gp = verify_ground_and_road_parity(root, meta_by_id[sid], meta_by_id[east_sid])
            max_seam_dz = max(max_seam_dz, gp.max_seam_dz_m)
            ground_parity_dict = {
                "pair": [str(sid), str(east_sid)],
                "max_seam_dz_m": gp.max_seam_dz_m,
                "max_internal_dz_m": gp.max_internal_dz_m,
                "invalid_detail_hierarchies": list(gp.invalid_detail_hierarchies),
                "ok": gp.ok,
            }
            break

    sector_manifest_path = root / "sector_manifest.json"
    sec_manifest.write_json(sector_manifest_path)

    manifest_payload: dict[str, Any] = {
        "schema_version": OBLAST_SCHEMA_VERSION,
        "region_id": config.region_id,
        "level_id": config.level_id,
        "corridor": corridor,
        "sector_size_m": config.sector_size_m,
        "grid_size": config.grid_size,
        "subtiles_per_side": config.subtiles_per_side,
        "base_z": config.base_z,
        "max_height": config.max_height,
        "origin_lon_lat": list(DEFAULT_ORIGIN_LON_LAT),
        "max_seam_dz_m": max_seam_dz,
        "ground_tile_parity": ground_parity_dict,
        "sectors": dict(sorted(sector_entries.items())),
        "files": dict(sorted(files_index.items())),
        "total_bytes": total_bytes,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, sort_keys=True, indent=2), encoding="utf-8")

    return OblastBuildReport(
        corridor=corridor,
        selected_sectors=selected_keys,
        built_sectors=tuple(built_keys),
        skipped_sectors=tuple(skipped_keys),
        failed_sectors=tuple(failed_keys),
        dry_run=False,
        disk_budget=disk_budget,
        output_dir=root,
        manifest_path=manifest_path,
        sector_manifest_path=sector_manifest_path,
        state_path=state_path,
        floating_origin_path=fo_path,
        anchor_ter_path=anchor_path,
        total_bytes=total_bytes,
        max_seam_dz_m=max_seam_dz,
        errors=tuple(errors),
    )


def verify_oblast_manifest(output_dir: str | Path) -> tuple[bool, list[str]]:
    """Verify SHA-256 digests of every file recorded in ``manifest.json``."""
    root = Path(output_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return False, ["missing manifest.json"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for rel, meta in sorted(manifest.get("files", {}).items()):
        fp = root / rel
        if not fp.is_file():
            errors.append(f"missing file: {rel}")
            continue
        actual = _sha256_file(fp)
        if actual != meta.get("sha256"):
            errors.append(f"sha256 mismatch: {rel}")
    return len(errors) == 0, errors


__all__ = [
    "DEFAULT_BYTES_PER_SECTOR",
    "DEFAULT_CORRIDOR_PRESETS",
    "DEFAULT_MIN_FREE_DISK_GIB",
    "OBLAST_MATERIALS",
    "OBLAST_SCHEMA_VERSION",
    "WAYPOINTS_LONLAT",
    "CorridorPreset",
    "DiskBudgetReport",
    "OblastBuildReport",
    "OblastSectorConfig",
    "build_oblast_sectors",
    "check_disk_budget",
    "default_oblast_elevation_m",
    "load_oblast_config",
    "make_oblast_grid",
    "parse_sector_list",
    "select_corridor_sectors",
    "verify_oblast_manifest",
]
