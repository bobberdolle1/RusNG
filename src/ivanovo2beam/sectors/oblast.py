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

from ivanovo2beam.beamng.level import (
    SceneTree,
    TerrainPlacement,
    add_spawn_point,
    build_info_json,
    build_sun_and_sky,
    stable_uuid,
    write_level_files,
)
from ivanovo2beam.beamng.materials import (
    DEFAULT_BASE_TEX_SIZE,
    build_materials_json,
    write_terrain_base_textures,
)
from ivanovo2beam.beamng.night_lighting import (
    NightLightingSpec,
    emit_night_lighting_runtime,
    make_lit_tsstatic_fields,
    sanitize_level_id,
)
from ivanovo2beam.beamng.ter import MAX_SIZE, MIN_SIZE, TerrainFile, write_ter
from ivanovo2beam.gis.projection import BBox, RegionProjection
from ivanovo2beam.roads.materials import write_road_materials
from ivanovo2beam.sectors.grid import SectorGrid, SectorId
from ivanovo2beam.streaming.floating_origin import DEFAULT_REBASE_THRESHOLD_M
from ivanovo2beam.streaming.ground_tiles import (
    ANCHOR_TERRAIN_SIZE,
    ANCHOR_Z_OFFSET_M,
    DEFAULT_ROAD_STEP_M,
    DEFAULT_SUBTILE_SEGMENTS,
    DEFAULT_SUBTILES_PER_SIDE,
    MAT_GRASS,
    MAT_GRAVEL,
    MAT_ROAD_ASPHALT,
    ROAD_RIBBON_Z_OFFSET_M,
    ROAD_SKIRT_DROP_M,
    ROAD_SKIRT_WIDTH_M,
    STREAM_BUILDING_DAE_REL,
    STREAM_GROUND_MATERIALS_REL,
    _sample_world_normals,
    _write_collada_mesh_with_detail_hierarchy,
    build_anchor_terrain_file,
    generate_sector_ground_and_road_tiles,
    has_valid_detail_hierarchy,
    parse_dae_mesh_world,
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
    dem_path: Path | None = None
    osm_cache_dir: Path | None = None
    osm_pbf_path: Path | None = None
    building_atlas_dir: Path | None = None
    max_buildings_per_sector: int = 2500
    real_gis_level_id: str = "rusng_oblast_2sector"
    emit_level_dir: Path | None = None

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
    real_gis: bool = False
    dem_path: str | None = None
    osm_stats: dict[str, Any] | None = None
    level_dir: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor": self.corridor,
            "selected_count": len(self.selected_sectors),
            "selected_sectors": list(self.selected_sectors),
            "built_sectors": list(self.built_sectors),
            "skipped_sectors": list(self.skipped_sectors),
            "failed_sectors": list(self.failed_sectors),
            "dry_run": self.dry_run,
            "real_gis": self.real_gis,
            "dem_path": self.dem_path,
            "osm_stats": self.osm_stats,
            "level_dir": str(self.level_dir) if self.level_dir else None,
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
    real_gis_raw = raw.get("real_gis", {}) or {}
    materials_raw = raw.get("materials")
    materials = tuple(str(m) for m in materials_raw) if materials_raw else OBLAST_MATERIALS

    def _opt_path(val: Any) -> Path | None:
        return Path(val) if val else None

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
        dem_path=_opt_path(real_gis_raw.get("dem_path")),
        osm_cache_dir=_opt_path(real_gis_raw.get("osm_cache")),
        osm_pbf_path=_opt_path(real_gis_raw.get("osm_pbf")),
        building_atlas_dir=_opt_path(real_gis_raw.get("building_atlas_dir")),
        max_buildings_per_sector=int(real_gis_raw.get("max_buildings_per_sector", 2500)),
        real_gis_level_id=str(real_gis_raw.get("level_id", "rusng_oblast_2sector")),
        emit_level_dir=_opt_path(real_gis_raw.get("emit_level_dir")),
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


def select_corridors_sectors(
    corridor_names: Sequence[str] | str,
    grid: SectorGrid,
    projection: RegionProjection,
    presets: dict[str, CorridorPreset] | None = None,
) -> list[SectorId]:
    """Resolve one or more named corridor presets into a deduplicated sorted list of :class:`SectorId`."""
    if isinstance(corridor_names, str):
        names = [token.strip() for token in corridor_names.split(",") if token.strip()]
    else:
        names = [str(token).strip() for token in corridor_names if str(token).strip()]
    if not names:
        raise ValueError("no corridor preset names provided")
    combined: set[SectorId] = set()
    for name in names:
        combined.update(select_corridor_sectors(name, grid, projection, presets))
    return sorted(combined)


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


# --------------------------------------------------------------------------- #
# Real-GIS DEM, OSM clipping, building chunks, road ribbons & playable level
# --------------------------------------------------------------------------- #

#: OSM highway classes exported as drivable sector road ribbons & navgraph edges.
REAL_GIS_DRIVABLE_HIGHWAYS: frozenset[str] = frozenset(
    {
        "motorway",
        "motorway_link",
        "trunk",
        "trunk_link",
        "primary",
        "primary_link",
        "secondary",
        "secondary_link",
        "tertiary",
        "tertiary_link",
        "unclassified",
        "residential",
        "living_street",
        "service",
        "road",
    }
)

#: Priority elevation bias (m) per highway tier to suppress z-fighting at intersections.
_HIGHWAY_PRIORITY_BIAS_M: dict[str, float] = {
    "motorway": 0.020,
    "motorway_link": 0.018,
    "trunk": 0.018,
    "trunk_link": 0.016,
    "primary": 0.016,
    "primary_link": 0.014,
    "secondary": 0.012,
    "secondary_link": 0.010,
    "tertiary": 0.008,
    "tertiary_link": 0.006,
    "unclassified": 0.004,
    "residential": 0.002,
    "living_street": 0.001,
    "service": 0.000,
    "road": 0.002,
}

#: Default carriageway width (m) when OSM ``width`` and ``lanes`` tags are absent.
_DEFAULT_HIGHWAY_WIDTH_M: dict[str, float] = {
    "motorway": 14.0,
    "motorway_link": 7.0,
    "trunk": 11.0,
    "trunk_link": 6.5,
    "primary": 9.0,
    "primary_link": 6.0,
    "secondary": 8.0,
    "secondary_link": 5.5,
    "tertiary": 7.0,
    "tertiary_link": 5.0,
    "unclassified": 6.0,
    "residential": 5.5,
    "living_street": 4.5,
    "service": 3.8,
    "road": 5.5,
}

#: Default speed limit (m/s) for BeamNG navgraph links when OSM ``maxspeed`` is absent.
_DEFAULT_HIGHWAY_SPEED_KPH: dict[str, float] = {
    "motorway": 110.0,
    "trunk": 90.0,
    "primary": 80.0,
    "secondary": 70.0,
    "tertiary": 60.0,
    "unclassified": 60.0,
    "residential": 40.0,
    "living_street": 20.0,
    "service": 20.0,
    "road": 50.0,
}

#: Railway tag values recorded in sector ``railways.json``.
_RAILWAY_TYPES: frozenset[str] = frozenset(
    {"rail", "tram", "light_rail", "subway", "narrow_gauge", "preserved", "disused"}
)

#: Atlas, roof, and plinth texture filenames copied when real building DDS files are present.
_BLD_ATLAS_TEXTURE_FILES: tuple[str, ...] = (
    "t_bld_atlas_strips_b.color.dds",
    "t_bld_atlas_strips_e.color.dds",
    "t_bld_atlas_strips_eo.data.dds",
    "t_bld_atlas_strips_m.data.dds",
    "t_bld_atlas_strips_nm.normal.dds",
    "t_bld_atlas_strips_r.data.dds",
    "t_bld_atlas_facade_b.color.dds",
    "t_bld_atlas_facade_e.color.dds",
    "t_bld_atlas_facade_eo.data.dds",
    "t_bld_atlas_facade_m.data.dds",
    "t_bld_atlas_facade_nm.normal.dds",
    "t_bld_atlas_facade_r.data.dds",
    "t_bld_roof_tar_b.color.dds",
    "t_bld_roof_tar_nm.normal.dds",
    "t_bld_roof_tar_r.data.dds",
    "t_bld_roof_slate_b.color.dds",
    "t_bld_roof_slate_nm.normal.dds",
    "t_bld_roof_slate_r.data.dds",
    "t_bld_roof_metal_b.color.dds",
    "t_bld_roof_metal_nm.normal.dds",
    "t_bld_roof_metal_r.data.dds",
    "t_bld_roof_metal_m.data.dds",
    "t_bld_plinth_stone_b.color.dds",
    "t_bld_plinth_stone_nm.normal.dds",
    "t_bld_plinth_stone_r.data.dds",
)

#: Minimum safe half-width (m) for streamed OSM road collider ribbons.
_MIN_ROAD_HALF_WIDTH_M: dict[str, float] = {
    "motorway": 5.5,
    "motorway_link": 4.0,
    "trunk": 5.5,
    "trunk_link": 4.0,
    "primary": 4.75,
    "primary_link": 3.75,
    "secondary": 4.25,
    "secondary_link": 3.5,
    "tertiary": 3.75,
    "tertiary_link": 3.25,
    "unclassified": 3.5,
    "residential": 3.5,
    "living_street": 2.75,
    "service": 2.75,
}

#: Physical repeat dimensions (width_m, height_m) for separate roof/plinth materials.
_ROOF_TILE_SIZES_M: dict[str, tuple[float, float]] = {
    "bld_roof_tar": (4.0, 4.0),
    "bld_roof_slate": (2.2, 2.2),
    "bld_roof_metal": (2.0, 2.0),
    "bld_roof_metal_green": (2.0, 2.0),
    "bld_roof_metal_red": (2.0, 2.0),
    "bld_fallback_roof": (4.0, 4.0),
}

#: Verified BeamNG 0.41 stock tree species keys matching vegetation/forest.py.
_OBLAST_FOREST_SPECIES_BROADLEAF: tuple[str, ...] = (
    "tree_aspen_forest_a",
    "tree_aspen_forest_b",
    "tree_aspen_large_a",
    "tree_beech_forest_a",
    "tree_oak_forest_a",
)
_OBLAST_FOREST_SPECIES_CONIFER: tuple[str, ...] = (
    "tree_douglasfir_large_a",
    "tree_douglasfir_small_a",
    "scots_pine_tree",
)
_OBLAST_FOREST_SPECIES_MIXED: tuple[str, ...] = (
    _OBLAST_FOREST_SPECIES_BROADLEAF + _OBLAST_FOREST_SPECIES_CONIFER
)

#: Default stratified land-cover shares across the ~220 x 145 km Ivanovo Oblast grid.
STRATIFIED_OBLAST_SHARES: dict[str, float] = {
    "urban": 0.03,
    "suburban": 0.12,
    "rural": 0.85,
}

#: Window night emissive intensity in nits (matches buildings/materials.py 950-nit standard).
OBLAST_WINDOW_EMISSIVE_NITS: float = 950.0

#: OSM highway classes eligible for procedural roadside streetlamp placement.
STREETLAMP_HIGHWAY_CLASSES: frozenset[str] = frozenset(
    {"primary", "secondary", "tertiary", "residential"}
)

_STREETLAMP_CLASS_PRIORITY: dict[str, int] = {
    "primary": 0,
    "secondary": 1,
    "tertiary": 2,
    "residential": 3,
}


class DemElevationSampler:
    """Deterministic world-coordinate elevation sampler backed by a local GeoTIFF DEM.

    Because :meth:`__call__` is a pure function of world ``(wx, wy)`` through
    ``projection.world_to_geo_array`` and bilinear interpolation on a single DEM
    raster, adjacent sectors sampling any shared boundary coordinate produce
    bit-for-bit identical elevations (``max_dz == 0.0``).
    """

    def __init__(
        self,
        dem_path: Path,
        projection: RegionProjection,
        *,
        fallback_z: float | None = None,
    ) -> None:
        from ivanovo2beam.terrain.dem import DemReader

        self.source_path = Path(dem_path)
        self.projection = projection
        self._reader = DemReader(self.source_path)
        meta = self._reader.metadata
        self.min_elevation_m: float = float(meta.get("elevation_min_m", 80.0))
        self.max_elevation_m: float = float(meta.get("elevation_max_m", 170.0))
        default_mean = float(meta.get("elevation_mean_m", 120.0))
        self.fallback_z: float = float(fallback_z) if fallback_z is not None else default_mean
        self.bounds: BBox = self._reader.bounds

    def __call__(
        self,
        world_x: NDArray[np.float64] | float,
        world_y: NDArray[np.float64] | float,
    ) -> NDArray[np.float64]:
        wx = np.asarray(world_x, dtype=np.float64)
        wy = np.asarray(world_y, dtype=np.float64)
        wx_b, wy_b = np.broadcast_arrays(wx, wy)
        lons, lats = self.projection.world_to_geo_array(wx_b, wy_b)
        sampled = self._reader.sample_array(lons, lats)
        if np.isnan(sampled).any():
            sampled = np.where(np.isfinite(sampled), sampled, self.fallback_z)
        return np.asarray(sampled, dtype=np.float64)

    def close(self) -> None:
        self._reader.close()

    def __enter__(self) -> DemElevationSampler:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _bbox_overlaps(a: BBox, b: BBox) -> bool:
    return not (a.east < b.west or a.west > b.east or a.north < b.south or a.south > b.north)


def _bbox_covers(outer: BBox, inner: BBox, tol: float = 1e-7) -> bool:
    return (
        outer.west <= inner.west + tol
        and outer.east >= inner.east - tol
        and outer.south <= inner.south + tol
        and outer.north >= inner.north - tol
    )


def _bbox_area_deg2(b: BBox) -> float:
    return max(0.0, (b.east - b.west) * (b.north - b.south))


def _smoothstep01(t: NDArray[np.float64]) -> NDArray[np.float64]:
    c = np.clip(t, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


class CompositeDemElevationSampler:
    """Deterministic multi-DEM elevation sampler combining multiple local GeoTIFF rasters.

    Rasters are sorted in strict deterministic priority order:
    1. Finer pixel resolution (smaller ``resolution_deg``)
    2. ``copernicus_glo30`` source over fallback providers
    3. Larger coverage area (prefers broad regional mosaics over small crops)
    4. Larger file size in bytes
    5. Lexicographic filename

    When ``blend_margin_deg == 0.0`` the highest-priority raster containing a
    finite sample wins strictly. When ``blend_margin_deg > 0.0`` points inside
    a raster's interior take it directly while thin overlap border strips
    smoothly blend via cubic smoothstep weights based on edge distance.

    Because :meth:`__call__` is a pure deterministic function of world
    ``(wx, wy)``, adjacent sectors querying shared boundary coordinates always
    receive bit-for-bit identical elevations (``max_dz == 0.0``).
    """

    def __init__(
        self,
        dem_paths: Sequence[str | Path],
        projection: RegionProjection,
        *,
        fallback_z: float | None = None,
        blend_margin_deg: float = 0.005,
    ) -> None:
        from ivanovo2beam.terrain.dem import DemReader

        paths = [Path(p) for p in dem_paths]
        if not paths:
            raise FileNotFoundError("CompositeDemElevationSampler requires at least one DEM GeoTIFF")
        if blend_margin_deg < 0.0:
            raise ValueError(f"blend_margin_deg must be >= 0, got {blend_margin_deg!r}")

        self.projection = projection
        self.blend_margin_deg = float(blend_margin_deg)

        entries: list[tuple[tuple[float, int, float, int, str], Any]] = []
        for p in paths:
            reader = DemReader(p)
            res_key = round(float(reader.resolution_deg), 7)
            src_rank = 0 if reader.source_key == "copernicus_glo30" else 1
            area = _bbox_area_deg2(reader.bounds)
            size_b = int(p.stat().st_size) if p.is_file() else 0
            sort_key = (res_key, src_rank, -area, -size_b, p.name)
            entries.append((sort_key, reader))

        entries.sort(key=lambda item: item[0])
        self._readers: list[Any] = [r for _, r in entries]
        self.source_paths: tuple[Path, ...] = tuple(r.path for r in self._readers)
        self.source_path: Path = self.source_paths[0]

        mins = [float(r.metadata["elevation_min_m"]) for r in self._readers if "elevation_min_m" in r.metadata]
        maxs = [float(r.metadata["elevation_max_m"]) for r in self._readers if "elevation_max_m" in r.metadata]
        means = [float(r.metadata["elevation_mean_m"]) for r in self._readers if "elevation_mean_m" in r.metadata]
        self.min_elevation_m: float = min(mins) if mins else 80.0
        self.max_elevation_m: float = max(maxs) if maxs else 170.0
        default_mean = (sum(means) / len(means)) if means else 120.0
        self.fallback_z: float = float(fallback_z) if fallback_z is not None else default_mean

        self.bounds: BBox = BBox(
            west=min(r.bounds.west for r in self._readers),
            south=min(r.bounds.south for r in self._readers),
            east=max(r.bounds.east for r in self._readers),
            north=max(r.bounds.north for r in self._readers),
        )

    @classmethod
    def from_directory(
        cls,
        cache_dir: str | Path,
        projection: RegionProjection,
        *,
        target_bbox: BBox | None = None,
        fallback_z: float | None = None,
        blend_margin_deg: float = 0.005,
    ) -> CompositeDemElevationSampler:
        """Build a composite sampler from all valid local ``.tif`` files in ``cache_dir``."""
        from ivanovo2beam.terrain.dem import DemReader

        root = Path(cache_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"DEM cache directory not found: {root}")

        matched: list[Path] = []
        for tif in sorted(root.glob("*.tif")):
            if tif.name.startswith("."):
                continue
            # Fast sidecar bbox prefilter when available.
            sidecar = tif.with_suffix(".json")
            if target_bbox is not None and sidecar.is_file():
                try:
                    meta = json.loads(sidecar.read_text(encoding="utf-8"))
                    mb = meta.get("bbox")
                    if isinstance(mb, dict):
                        sb = BBox(
                            west=float(mb["west"]),
                            south=float(mb["south"]),
                            east=float(mb["east"]),
                            north=float(mb["north"]),
                        )
                        if not _bbox_overlaps(sb, target_bbox):
                            continue
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            try:
                with DemReader(tif) as r:
                    if target_bbox is not None and not _bbox_overlaps(r.bounds, target_bbox):
                        continue
            except Exception:
                continue
            matched.append(tif)

        if not matched:
            raise FileNotFoundError(
                f"no cached DEM GeoTIFF in {root} overlaps bbox {target_bbox.as_tuple() if target_bbox else None}"
            )
        return cls(
            matched,
            projection,
            fallback_z=fallback_z,
            blend_margin_deg=blend_margin_deg,
        )

    def coverage_fraction(self, bbox: BBox, samples_per_side: int = 17) -> float:
        """Estimate fraction of ``bbox`` covered by at least one loaded DEM raster."""
        n = max(2, int(samples_per_side))
        xs = np.linspace(bbox.west, bbox.east, n, dtype=np.float64)
        ys = np.linspace(bbox.south, bbox.north, n, dtype=np.float64)
        lon_g, lat_g = np.meshgrid(xs, ys)
        covered = np.zeros(lon_g.shape, dtype=bool)
        for r in self._readers:
            b = r.bounds
            covered |= (lon_g >= b.west) & (lon_g <= b.east) & (lat_g >= b.south) & (lat_g <= b.north)
        return float(np.mean(covered))

    def __call__(
        self,
        world_x: NDArray[np.float64] | float,
        world_y: NDArray[np.float64] | float,
    ) -> NDArray[np.float64]:
        wx = np.asarray(world_x, dtype=np.float64)
        wy = np.asarray(world_y, dtype=np.float64)
        wx_b, wy_b = np.broadcast_arrays(wx, wy)
        lons, lats = self.projection.world_to_geo_array(wx_b, wy_b)
        flat_lon = lons.reshape(-1)
        flat_lat = lats.reshape(-1)
        n_pts = flat_lon.size
        if n_pts == 0:
            return np.empty(wx_b.shape, dtype=np.float64)

        if self.blend_margin_deg <= 0.0:
            out = np.full(n_pts, np.nan, dtype=np.float64)
            for reader in self._readers:
                need = np.isnan(out)
                if not need.any():
                    break
                b = reader.bounds
                cand = (
                    need
                    & (flat_lon >= b.west - 1e-9)
                    & (flat_lon <= b.east + 1e-9)
                    & (flat_lat >= b.south - 1e-9)
                    & (flat_lat <= b.north + 1e-9)
                )
                if not cand.any():
                    continue
                vals = reader.sample_array(flat_lon[cand], flat_lat[cand])
                finite = np.isfinite(vals)
                if finite.any():
                    idx = np.flatnonzero(cand)[finite]
                    out[idx] = vals[finite]
            out = np.where(np.isfinite(out), out, self.fallback_z)
            return out.reshape(wx_b.shape)

        # C1-continuous interior-priority "over" compositing:
        # For each raster in priority order, alpha ramps smoothly from 0 at its
        # outer edge to 1 at ``blend_margin_deg`` inside. Thus:
        #   - Interior of higher-priority raster -> 100% verbatim sample (stops early)
        #   - Overlap border strip -> smooth alpha*A + (1-alpha)*B with zero step
        #   - Pure function of (lon, lat) -> exact max_dz == 0.0 across all seams
        margin = self.blend_margin_deg
        rem_w = np.ones(n_pts, dtype=np.float64)
        acc = np.zeros(n_pts, dtype=np.float64)
        w_acc = np.zeros(n_pts, dtype=np.float64)
        first_edge_val = np.full(n_pts, np.nan, dtype=np.float64)

        for reader in self._readers:
            rem = rem_w > 1e-12
            if not rem.any():
                break
            b = reader.bounds
            cand = (
                rem
                & (flat_lon >= b.west - 1e-9)
                & (flat_lon <= b.east + 1e-9)
                & (flat_lat >= b.south - 1e-9)
                & (flat_lat <= b.north + 1e-9)
            )
            if not cand.any():
                continue
            c_idx = np.flatnonzero(cand)
            c_lon = flat_lon[c_idx]
            c_lat = flat_lat[c_idx]
            vals = reader.sample_array(c_lon, c_lat)
            finite = np.isfinite(vals)
            if not finite.any():
                continue
            f_idx = c_idx[finite]
            f_lon = c_lon[finite]
            f_lat = c_lat[finite]
            f_val = vals[finite]

            # Record first valid sample for extreme edge points where alpha == 0.
            unset = np.isnan(first_edge_val[f_idx])
            if unset.any():
                first_edge_val[f_idx[unset]] = f_val[unset]

            d_edge = np.minimum.reduce([f_lon - b.west, b.east - f_lon, f_lat - b.south, b.north - f_lat])
            d_edge = np.maximum(d_edge, 0.0)
            alpha = _smoothstep01(d_edge / margin)
            contrib = rem_w[f_idx] * alpha
            acc[f_idx] += contrib * f_val
            w_acc[f_idx] += contrib
            rem_w[f_idx] *= (1.0 - alpha)

        out = np.where(w_acc > 1e-12, acc / np.maximum(w_acc, 1e-12), first_edge_val)
        out = np.where(np.isfinite(out), out, self.fallback_z)
        return out.reshape(wx_b.shape)

    def close(self) -> None:
        for r in self._readers:
            r.close()

    def __enter__(self) -> CompositeDemElevationSampler:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def ensure_corridor_dem(
    bbox: BBox,
    cache_dir: str | Path,
    *,
    resolution_m: float = 30.0,
    source: str = "copernicus_glo30",
    force: bool = False,
    allow_fallback: bool = True,
    fetcher: Callable[..., Path] | None = None,
) -> Path:
    """Ensure a cached DEM GeoTIFF covering ``bbox`` exists, fetching Copernicus GLO-30 if needed.

    In offline cache-hit cases (a valid cached ``.tif`` in ``cache_dir`` already
    covers ``bbox`` and ``force=False``), returns immediately without calling
    ``fetcher`` or performing any network I/O.
    """
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    if not force:
        try:
            existing = resolve_dem_path(cdir, target_bbox=bbox)
            sidecar = existing.with_suffix(".json")
            if sidecar.is_file():
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                mb = meta.get("bbox")
                if isinstance(mb, dict):
                    eb = BBox(
                        west=float(mb["west"]),
                        south=float(mb["south"]),
                        east=float(mb["east"]),
                        north=float(mb["north"]),
                    )
                    if _bbox_covers(eb, bbox):
                        return existing
        except (FileNotFoundError, OSError, ValueError, KeyError, TypeError):
            pass

    if fetcher is None:
        from ivanovo2beam.terrain.dem import fetch_dem as _default_fetch_dem

        fetch_fn: Callable[..., Path] = _default_fetch_dem
    else:
        fetch_fn = fetcher
    return fetch_fn(
        bbox,
        cdir,
        source=source,
        resolution_m=resolution_m,
        force=force,
        allow_fallback=allow_fallback,
    )


def resolve_dem_path(dem_path: str | Path, target_bbox: BBox | None = None) -> Path:
    """Resolve either a GeoTIFF path or a DEM cache directory to a local GeoTIFF file."""
    candidate = Path(dem_path)
    if candidate.is_file():
        return candidate
    if not candidate.is_dir():
        raise FileNotFoundError(f"DEM file or directory not found: {candidate}")

    ranked: list[tuple[bool, float, bool, int, Path]] = []
    req_area = (
        max(1e-12, (target_bbox.east - target_bbox.west) * (target_bbox.north - target_bbox.south))
        if target_bbox is not None
        else 1.0
    )
    for tif in sorted(candidate.glob("*.tif")):
        if tif.name.startswith("."):
            continue
        sidecar = tif.with_suffix(".json")
        covers_full = False
        overlap_frac = 0.0
        is_copernicus = False
        if sidecar.is_file():
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                is_copernicus = str(meta.get("source", "")) == "copernicus_glo30"
                mb = meta.get("bbox")
                if target_bbox is not None and isinstance(mb, dict):
                    mw = float(mb["west"])
                    ms = float(mb["south"])
                    me = float(mb["east"])
                    mn = float(mb["north"])
                    ov_w = max(target_bbox.west, mw)
                    ov_e = min(target_bbox.east, me)
                    ov_s = max(target_bbox.south, ms)
                    ov_n = min(target_bbox.north, mn)
                    if ov_e > ov_w and ov_n > ov_s:
                        overlap_frac = ((ov_e - ov_w) * (ov_n - ov_s)) / req_area
                        covers_full = (
                            mw <= target_bbox.west
                            and me >= target_bbox.east
                            and ms <= target_bbox.south
                            and mn >= target_bbox.north
                        )
                elif target_bbox is None:
                    overlap_frac = 1.0
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if target_bbox is not None and overlap_frac <= 0.0:
            continue
        ranked.append((covers_full, round(overlap_frac, 6), is_copernicus, int(tif.stat().st_size), tif))

    if not ranked:
        raise FileNotFoundError(
            f"no cached DEM GeoTIFF in {candidate} overlaps bbox {target_bbox.as_tuple() if target_bbox else None}"
        )
    ranked.sort(key=lambda item: item[:4], reverse=True)
    return ranked[0][4]


def make_dem_elevation_sampler(
    dem_path: str | Path,
    projection: RegionProjection,
    *,
    target_bbox: BBox | None = None,
    fallback_z: float | None = None,
    blend_margin_deg: float = 0.005,
) -> DemElevationSampler | CompositeDemElevationSampler:
    """Create a deterministic world-space elevation sampler from cached GeoTIFF DEM(s).

    When ``dem_path`` is a single GeoTIFF file, returns :class:`DemElevationSampler`.
    When ``dem_path`` is a directory (e.g. ``.cache/dem``), returns
    :class:`CompositeDemElevationSampler` spanning ALL matching local cached
    ``.tif`` files seamlessly with exact seam identity (``max_dz == 0.0``).
    """
    candidate = Path(dem_path)
    if candidate.is_dir():
        return CompositeDemElevationSampler.from_directory(
            candidate,
            projection,
            target_bbox=target_bbox,
            fallback_z=fallback_z,
            blend_margin_deg=blend_margin_deg,
        )
    if not candidate.is_file():
        raise FileNotFoundError(f"DEM file or directory not found: {candidate}")
    return DemElevationSampler(candidate, projection, fallback_z=fallback_z)


def load_osm_for_bounds(osm_source: str | Path, bbox: BBox) -> Any:
    """Load real OSM data overlapping ``bbox`` from a PBF file, XML file, or cache directory."""
    from ivanovo2beam.osm.merge import merge_osm_data
    from ivanovo2beam.osm.parse import parse_osm, parse_osm_pbf

    src = Path(osm_source)
    if src.is_file():
        if src.name.lower().endswith(".pbf"):
            return parse_osm_pbf(src, bbox=bbox)
        return parse_osm(src)
    if not src.is_dir():
        raise FileNotFoundError(f"OSM source not found: {src}")

    # Prefer an existing .osm.pbf extract when present because cached XML tiles often
    # have sparse corridor coverage (e.g. Ivanovo centre only, missing east sectors).
    xml_hits: list[Path] = []
    xml_west: list[float] = []
    xml_south: list[float] = []
    xml_east: list[float] = []
    xml_north: list[float] = []
    for sidecar in sorted(src.glob("*.json")):
        osm_file = sidecar.with_suffix(".osm")
        if not osm_file.is_file():
            continue
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            mb = meta.get("request", {}).get("bbox") or meta.get("bbox")
            if not isinstance(mb, dict):
                continue
            mw, ms, me, mn = float(mb["west"]), float(mb["south"]), float(mb["east"]), float(mb["north"])
            if me >= bbox.west and mw <= bbox.east and mn >= bbox.south and ms <= bbox.north:
                xml_hits.append(osm_file)
                xml_west.append(mw)
                xml_south.append(ms)
                xml_east.append(me)
                xml_north.append(mn)
        except (OSError, ValueError, KeyError, TypeError):
            continue

    xml_covers_bbox = (
        bool(xml_hits)
        and min(xml_west) <= bbox.west
        and max(xml_east) >= bbox.east
        and min(xml_south) <= bbox.south
        and max(xml_north) >= bbox.north
    )
    if xml_covers_bbox:
        extracts = [parse_osm(p) for p in xml_hits]
        merged, _ = merge_osm_data(extracts)
        return merged

    pbfs = sorted(src.glob("*.osm.pbf"))
    if pbfs:
        return parse_osm_pbf(pbfs[0], bbox=bbox)

    if xml_hits:
        extracts = [parse_osm(p) for p in xml_hits]
        merged, _ = merge_osm_data(extracts)
        return merged

    raise FileNotFoundError(f"no OSM .osm.pbf or overlapping .osm tiles found in {src}")


def _clip_segment_liang_barsky(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
) -> tuple[float, float, float, float] | None:
    """Clip a 2D line segment to axis-aligned rect ``[rx0, ry0, rx1, ry1]``."""
    dx = x1 - x0
    dy = y1 - y0
    t0 = 0.0
    t1 = 1.0
    for p, q in (
        (-dx, x0 - rx0),
        (dx, rx1 - x0),
        (-dy, y0 - ry0),
        (dy, ry1 - y0),
    ):
        if p == 0.0:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    cx0 = x0 + t0 * dx
    cy0 = y0 + t0 * dy
    cx1 = x0 + t1 * dx
    cy1 = y0 + t1 * dy
    # Snap boundary intersections to exact rect coordinate so adjacent sectors match bit-for-bit.
    eps = 1e-6
    for val_ref, axis_is_x in ((rx0, True), (rx1, True), (ry0, False), (ry1, False)):
        if axis_is_x:
            if abs(cx0 - val_ref) <= eps:
                cx0 = val_ref
            if abs(cx1 - val_ref) <= eps:
                cx1 = val_ref
        else:
            if abs(cy0 - val_ref) <= eps:
                cy0 = val_ref
            if abs(cy1 - val_ref) <= eps:
                cy1 = val_ref
    if math.hypot(cx1 - cx0, cy1 - cy0) < 0.05:
        return None
    return (cx0, cy0, cx1, cy1)


def _clip_polyline_to_rect(
    pts: Sequence[tuple[float, float]],
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
) -> list[list[tuple[float, float]]]:
    """Clip a 2D polyline to ``[rx0, ry0, rx1, ry1]``, returning contiguous sub-polylines."""
    if len(pts) < 2:
        return []
    chains: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:], strict=True):
        clipped = _clip_segment_liang_barsky(ax, ay, bx, by, rx0, ry0, rx1, ry1)
        if clipped is None:
            if len(current) >= 2:
                chains.append(current)
            current = []
            continue
        cx0, cy0, cx1, cy1 = clipped
        if not current:
            current = [(cx0, cy0), (cx1, cy1)]
        elif math.hypot(cx0 - current[-1][0], cy0 - current[-1][1]) <= 0.05:
            current.append((cx1, cy1))
        else:
            if len(current) >= 2:
                chains.append(current)
            current = [(cx0, cy0), (cx1, cy1)]
    if len(current) >= 2:
        chains.append(current)
    return chains


def _resample_polyline_xy(
    pts: Sequence[tuple[float, float]],
    step_m: float,
    *,
    max_points: int = 240,
) -> NDArray[np.float64]:
    """Subdivide long polyline segments to roughly ``step_m`` so ribbons drape tightly onto DEM."""
    out: list[tuple[float, float]] = [pts[0]]
    eff_step = max(2.0, float(step_m))
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:], strict=True):
        dist = math.hypot(bx - ax, by - ay)
        if dist < 1e-4:
            continue
        n_sub = max(1, math.ceil(dist / eff_step))
        if len(out) + n_sub > max_points:
            n_sub = max(1, min(n_sub, max_points - len(out)))
        for k in range(1, n_sub + 1):
            t = k / float(n_sub)
            out.append((ax + (bx - ax) * t, ay + (by - ay) * t))
        if len(out) >= max_points:
            break
    return np.asarray(out, dtype=np.float64)


def extract_sector_osm_features(
    osm: Any,
    projection: RegionProjection,
    bounds: tuple[float, float, float, float],
    *,
    max_buildings: int = 2500,
) -> dict[str, Any]:
    """Extract real OSM roads, buildings, railways, AZS fuel stations, and streetlamps clipped to ``bounds``."""
    from ivanovo2beam.buildings.footprints import extract_buildings
    from ivanovo2beam.roads.network import _CLASS_TO_DECAL, parse_lanes, parse_maxspeed_kph, parse_width

    x0, y0, x1, y1 = bounds
    node_world: dict[int, tuple[float, float]] = {}

    def _to_world(nid: int) -> tuple[float, float] | None:
        cached = node_world.get(nid)
        if cached is not None:
            return cached
        coord = osm.nodes.get(nid)
        if coord is None:
            return None
        wx, wy = projection.geo_to_world(coord[0], coord[1])
        pt = (float(wx), float(wy))
        node_world[nid] = pt
        return pt

    roads: list[dict[str, Any]] = []
    railways: list[dict[str, Any]] = []
    azs: list[dict[str, Any]] = []
    streetlamps: list[dict[str, Any]] = []
    forests: list[dict[str, Any]] = []
    trees: list[dict[str, Any]] = []
    tree_rows: list[dict[str, Any]] = []

    clip_poly = None
    try:
        from shapely.geometry import Polygon as _ShpPoly
        from shapely.geometry import box as _shp_box

        clip_poly = _shp_box(x0, y0, x1, y1)
    except Exception:
        _ShpPoly = None  # type: ignore[assignment]

    def _clip_forest_ring(raw_pts: Sequence[tuple[float, float]], wid: int, leaf_type: str | None) -> None:
        if len(raw_pts) < 4 or raw_pts[0] != raw_pts[-1]:
            return
        if _ShpPoly is None or clip_poly is None:
            xs = [p[0] for p in raw_pts]
            ys = [p[1] for p in raw_pts]
            if max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1:
                return
            forests.append(
                {
                    "id": f"osm_forest_{wid}",
                    "osm_id": int(wid),
                    "leaf_type": leaf_type or "mixed",
                    "ring": [[round(p[0], 2), round(p[1], 2)] for p in raw_pts],
                }
            )
            return
        try:
            poly = _ShpPoly(raw_pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty or poly.area < 120.0:
                return
            inter = poly.intersection(clip_poly)
            if inter.is_empty:
                return
            geoms = [inter] if inter.geom_type == "Polygon" else list(getattr(inter, "geoms", ()))
            for g_idx, g in enumerate(geoms):
                if g.geom_type != "Polygon" or g.area < 120.0:
                    continue
                simp = g.simplify(2.5, preserve_topology=True)
                if simp.is_empty or simp.geom_type != "Polygon":
                    simp = g
                coords = list(simp.exterior.coords)
                if len(coords) >= 4:
                    forests.append(
                        {
                            "id": f"osm_forest_{wid}_{g_idx}",
                            "osm_id": int(wid),
                            "leaf_type": leaf_type or "mixed",
                            "ring": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in coords],
                        }
                    )
        except Exception:
            return

    for way in osm.ways:
        tags = way.tags
        hw = tags.get("highway")
        if hw in REAL_GIS_DRIVABLE_HIGHWAYS:
            raw_pts = [pt for nid in way.nodes if (pt := _to_world(nid)) is not None]
            if len(raw_pts) < 2:
                continue
            lanes = parse_lanes(tags.get("lanes")) or (2 if hw not in ("service", "living_street") else 1)
            width_m = parse_width(tags.get("width"))
            if width_m is None:
                width_m = max(3.5, lanes * 3.5) if tags.get("lanes") else _DEFAULT_HIGHWAY_WIDTH_M.get(hw, 6.0)
            maxspeed = parse_maxspeed_kph(tags.get("maxspeed")) or _DEFAULT_HIGHWAY_SPEED_KPH.get(hw, 50.0)
            oneway = str(tags.get("oneway", "")).strip().lower() in ("yes", "true", "1")
            surface = str(tags.get("surface", _CLASS_TO_DECAL.get(hw, "asphalt"))).strip().lower()
            decal = _CLASS_TO_DECAL.get(hw, "asphalt")
            name = str(tags.get("name") or tags.get("ref") or "")
            for chain_idx, chain in enumerate(_clip_polyline_to_rect(raw_pts, x0, y0, x1, y1)):
                roads.append(
                    {
                        "id": f"osm_r_{way.id}_{chain_idx}",
                        "osm_id": int(way.id),
                        "highway": hw,
                        "name": name,
                        "ref": str(tags.get("ref") or ""),
                        "width_m": round(float(width_m), 2),
                        "lanes": int(lanes),
                        "surface": surface,
                        "decal_material": decal,
                        "maxspeed_kph": round(float(maxspeed), 1),
                        "oneway": oneway,
                        "points": [[round(p[0], 4), round(p[1], 4)] for p in chain],
                    }
                )
            continue

        rw = tags.get("railway")
        if rw in _RAILWAY_TYPES:
            raw_pts = [pt for nid in way.nodes if (pt := _to_world(nid)) is not None]
            if len(raw_pts) < 2:
                continue
            for chain_idx, chain in enumerate(_clip_polyline_to_rect(raw_pts, x0, y0, x1, y1)):
                railways.append(
                    {
                        "id": f"osm_rw_{way.id}_{chain_idx}",
                        "osm_id": int(way.id),
                        "railway": rw,
                        "name": str(tags.get("name") or ""),
                        "points": [[round(p[0], 4), round(p[1], 4)] for p in chain],
                    }
                )
            continue

        nat = tags.get("natural")
        lu = tags.get("landuse")
        if nat == "wood" or lu == "forest":
            raw_pts = [pt for nid in way.nodes if (pt := _to_world(nid)) is not None]
            if len(raw_pts) >= 4:
                if raw_pts[0] != raw_pts[-1]:
                    raw_pts.append(raw_pts[0])
                leaf_t = str(tags.get("leaf_type") or "").strip().lower() or None
                _clip_forest_ring(raw_pts, int(way.id), leaf_t)
            continue

        if nat == "tree_row":
            raw_pts = [pt for nid in way.nodes if (pt := _to_world(nid)) is not None]
            if len(raw_pts) >= 2:
                leaf_t = str(tags.get("leaf_type") or "").strip().lower() or None
                for chain_idx, chain in enumerate(_clip_polyline_to_rect(raw_pts, x0, y0, x1, y1)):
                    tree_rows.append(
                        {
                            "id": f"osm_trow_{way.id}_{chain_idx}",
                            "osm_id": int(way.id),
                            "leaf_type": leaf_t or "broadleaved",
                            "points": [[round(p[0], 2), round(p[1], 2)] for p in chain],
                        }
                    )
            continue

        if tags.get("amenity") == "fuel":
            raw_pts = [pt for nid in way.nodes if (pt := _to_world(nid)) is not None]
            if raw_pts:
                cx = sum(p[0] for p in raw_pts) / len(raw_pts)
                cy = sum(p[1] for p in raw_pts) / len(raw_pts)
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    azs.append(
                        {
                            "id": f"osm_azs_w{way.id}",
                            "osm_id": int(way.id),
                            "name": str(tags.get("name") or tags.get("brand") or "AZS"),
                            "brand": str(tags.get("brand") or ""),
                            "pos_xy": [round(cx, 3), round(cy, 3)],
                        }
                    )

    for nid, tags in osm.node_tags.items():
        if tags.get("amenity") == "fuel":
            pt = _to_world(nid)
            if pt is not None and x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1:
                azs.append(
                    {
                        "id": f"osm_azs_n{nid}",
                        "osm_id": int(nid),
                        "name": str(tags.get("name") or tags.get("brand") or "AZS"),
                        "brand": str(tags.get("brand") or ""),
                        "pos_xy": [round(pt[0], 3), round(pt[1], 3)],
                    }
                )
        elif tags.get("highway") == "street_lamp":
            pt = _to_world(nid)
            if pt is not None and x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1:
                streetlamps.append({"id": f"osm_lamp_{nid}", "pos_xy": [round(pt[0], 3), round(pt[1], 3)]})
        elif tags.get("natural") == "tree":
            pt = _to_world(nid)
            if pt is not None and x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1:
                leaf_t = str(tags.get("leaf_type") or "").strip().lower() or None
                trees.append(
                    {
                        "id": f"osm_tree_{nid}",
                        "osm_id": int(nid),
                        "leaf_type": leaf_t or "broadleaved",
                        "pos_xy": [round(pt[0], 3), round(pt[1], 3)],
                    }
                )

    buildings = []
    if max_buildings != 0:
        b_res, _ = extract_buildings(
            osm,
            projection,
            clip_bounds=(x0, y0, x1, y1),
            simplify_tolerance_m=1.0,
            max_buildings=max_buildings if max_buildings > 0 else None,
        )
        buildings = list(b_res)

    return {
        "roads": roads,
        "buildings": buildings,
        "railways": railways,
        "azs": azs,
        "streetlamps": streetlamps,
        "forests": forests,
        "trees": trees,
        "tree_rows": tree_rows,
    }


def _nav_node_id_for_xy(x: float, y: float) -> str:
    """Deterministic global coordinate-quantized node ID (0.1 m grid) for exact seam stitching."""
    qx = round(float(x) * 10.0)
    qy = round(float(y) * 10.0)
    return f"obn_x{qx:+08d}_y{qy:+08d}"


def _build_osm_sector_navgraph(
    roads: Sequence[dict[str, Any]],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    elev_sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
    base_z: float,
    max_height: float,
    sample_spacing_m: float = 100.0,
) -> dict[str, dict[str, Any]]:
    """Build a BeamNG ``map.reset()`` navgraph fragment from clipped real OSM roads."""
    nodes: dict[str, dict[str, Any]] = {}
    tol = 0.05

    def _seam_edge_of(x: float, y: float) -> str | None:
        if abs(x - x0) <= tol:
            return "west"
        if abs(x - x1) <= tol:
            return "east"
        if abs(y - y0) <= tol:
            return "south"
        if abs(y - y1) <= tol:
            return "north"
        return None

    for road in roads:
        pts_raw = road.get("points") or []
        if len(pts_raw) < 2:
            continue
        hw = float(road.get("width_m", 6.0)) * 0.5
        speed_ms = max(4.0, float(road.get("maxspeed_kph", 50.0)) / 3.6)
        oneway = bool(road.get("oneway", False))
        # Simplify spacing for long straight segments while preserving endpoints/seam nodes.
        pts = [(float(p[0]), float(p[1])) for p in pts_raw]
        sampled = _resample_polyline_xy(pts, max(25.0, sample_spacing_m), max_points=64)
        xs = sampled[:, 0]
        ys = sampled[:, 1]
        zs = _dequantize_heights(_quantize_heights(elev_sampler(xs, ys), base_z, max_height), base_z, max_height)

        chain_ids: list[str] = []
        for idx in range(len(sampled)):
            px = float(xs[idx])
            py = float(ys[idx])
            pz = float(zs[idx]) + 0.05
            nid = _nav_node_id_for_xy(px, py)
            chain_ids.append(nid)
            if nid not in nodes:
                nodes[nid] = {
                    "pos": [round(px, 4), round(py, 4), round(pz, 4)],
                    "radius": round(max(2.0, hw), 2),
                    "normal": [0.0, 0.0, 1.0],
                    "seam_edge": _seam_edge_of(px, py),
                    "highway": str(road.get("highway", "road")),
                    "links": {},
                }
            else:
                nodes[nid]["radius"] = round(max(float(nodes[nid]["radius"]), hw), 2)

        for a_id, b_id in zip(chain_ids[:-1], chain_ids[1:], strict=True):
            if a_id == b_id:
                continue
            # BeamNG 0.41 map.lua:2136 convertToSingleSided() keeps ONLY links where data.inNode == lid.
            # Storing edge (a -> b) under nodes[b]["links"][a] with inNode=a, outNode=b preserves direction!
            nodes[b_id]["links"][a_id] = {
                "drivability": 1.0,
                "speedLimit": round(speed_ms, 2),
                "oneWay": oneway,
                "inNode": a_id,
                "outNode": b_id,
                "type": "public",
            }
            if not oneway:
                nodes[a_id]["links"][b_id] = {
                    "drivability": 1.0,
                    "speedLimit": round(speed_ms, 2),
                    "oneWay": False,
                    "inNode": b_id,
                    "outNode": a_id,
                    "type": "public",
                }
    return nodes


def _emit_real_osm_road_ribbons(
    *,
    slot: str,
    sector_dir: Path,
    cache_root: Path,
    bounds: tuple[float, float, float, float],
    base_z: float,
    roads: Sequence[dict[str, Any]],
    elevation_sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
    subtiles_per_side: int = DEFAULT_SUBTILES_PER_SIDE,
    road_step_m: float = DEFAULT_ROAD_STEP_M,
    road_z_offset_m: float = ROAD_RIBBON_Z_OFFSET_M,
    skirt_width_m: float = ROAD_SKIRT_WIDTH_M,
    skirt_drop_m: float = ROAD_SKIRT_DROP_M,
) -> list[dict[str, Any]]:
    """Emit column-chunked COLLADA ``ASPHALT`` + smooth beveled ``Gravel`` verge road ribbons."""
    x0, y0, x1, y1 = bounds
    col_w = (x1 - x0) / float(subtiles_per_side)
    ribbon_dir = sector_dir / "road_ribbons"
    ribbon_dir.mkdir(parents=True, exist_ok=True)
    sk = max(3.2, float(skirt_width_m))
    flat_sh = min(1.3, sk * 0.42)
    eff_drop = max(0.55, float(skirt_drop_m))
    base_edge_z = max(0.14, float(road_z_offset_m))

    ribbons_meta: list[dict[str, Any]] = []
    for col in range(subtiles_per_side):
        rx0 = x0 + col * col_w
        rx1 = x0 + (col + 1) * col_w
        origin_x = rx0
        origin_y = y0

        pos_parts: list[NDArray[np.float64]] = []
        nrm_parts: list[NDArray[np.float64]] = []
        uv_parts: list[NDArray[np.float64]] = []
        mat_tris: dict[str, list[tuple[int, int, int]]] = {MAT_ROAD_ASPHALT: [], MAT_GRAVEL: []}
        vert_offset = 0
        min_y = y1
        max_y = y0
        road_count = 0

        for road in roads:
            pts_raw = road.get("points") or []
            if len(pts_raw) < 2:
                continue
            pts = [(float(p[0]), float(p[1])) for p in pts_raw]
            chains = _clip_polyline_to_rect(pts, rx0, y0, rx1, y1)
            if not chains:
                continue
            hw_kind = str(road.get("highway", ""))
            min_hw = _MIN_ROAD_HALF_WIDTH_M.get(hw_kind, 3.0)
            hw = max(min_hw, float(road.get("width_m", 6.0)) * 0.5)
            z_edge = base_edge_z + _HIGHWAY_PRIORITY_BIAS_M.get(hw_kind, 0.002)
            # Emit 3 separate clean-UV sub-ribbons (left verge, asphalt crown, right verge)
            # so gravel verges never stretch U=0->0 barcode stripes.
            sub_specs = (
                (
                    MAT_ROAD_ASPHALT,
                    np.array([-hw, 0.0, hw], dtype=np.float64),
                    np.array([z_edge, z_edge + 0.03, z_edge], dtype=np.float64),
                    np.array([0.0, 0.5, 1.0], dtype=np.float64),
                    14.0,
                ),
                (
                    MAT_GRAVEL,
                    np.array([-(hw + sk), -(hw + flat_sh), -hw], dtype=np.float64),
                    np.array([z_edge - eff_drop, z_edge - 0.03, z_edge - 0.005], dtype=np.float64),
                    np.array([0.0, 0.5, 1.0], dtype=np.float64),
                    6.0,
                ),
                (
                    MAT_GRAVEL,
                    np.array([hw, hw + flat_sh, hw + sk], dtype=np.float64),
                    np.array([z_edge - 0.005, z_edge - 0.03, z_edge - eff_drop], dtype=np.float64),
                    np.array([0.0, 0.5, 1.0], dtype=np.float64),
                    6.0,
                ),
            )

            for chain in chains:
                arr = _resample_polyline_xy(chain, max(4.0, road_step_m), max_points=180)
                if len(arr) < 2:
                    continue
                rxs = arr[:, 0]
                rys = arr[:, 1]
                tang = np.empty_like(arr)
                if len(arr) == 2:
                    tang[:] = arr[1] - arr[0]
                else:
                    tang[0] = arr[1] - arr[0]
                    tang[-1] = arr[-1] - arr[-2]
                    tang[1:-1] = arr[2:] - arr[:-2]
                t_len = np.hypot(tang[:, 0], tang[:, 1])
                t_len = np.where(t_len > 1e-9, t_len, 1.0)
                nx_perp = -tang[:, 1] / t_len
                ny_perp = tang[:, 0] / t_len
                seg_d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rxs), np.diff(rys)))])
                n_seg = len(arr) - 1

                for mat, offsets, z_deltas, u_vals, v_repeat in sub_specs:
                    wx_grid = rxs[:, None] + nx_perp[:, None] * offsets[None, :]
                    wy_grid = rys[:, None] + ny_perp[:, None] * offsets[None, :]
                    wz_base = np.asarray(elevation_sampler(wx_grid, wy_grid), dtype=np.float64)
                    wz_grid = wz_base + z_deltas[None, :]
                    nrm_grid = _sample_world_normals(elevation_sampler, wx_grid, wy_grid, eps=0.5)

                    local_pos = np.stack(
                        [wx_grid - origin_x, wy_grid - origin_y, wz_grid - float(base_z)], axis=-1
                    ).reshape(-1, 3)
                    flat_nrm = nrm_grid.reshape(-1, 3)
                    v_grid = np.broadcast_to((seg_d / v_repeat)[:, None], wx_grid.shape)
                    u_grid = np.broadcast_to(u_vals[None, :], wx_grid.shape)
                    uvs = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 2)

                    stride = len(offsets)
                    for i in range(n_seg):
                        base_i = vert_offset + i * stride
                        next_i = vert_offset + (i + 1) * stride
                        for j in range(stride - 1):
                            a = base_i + j
                            b = next_i + j
                            c = next_i + j + 1
                            d_idx = base_i + j + 1
                            mat_tris[mat].append((a, b, c))
                            mat_tris[mat].append((a, c, d_idx))

                    pos_parts.append(local_pos)
                    nrm_parts.append(flat_nrm)
                    uv_parts.append(uvs)
                    vert_offset += len(local_pos)
                    min_y = min(min_y, float(np.min(wy_grid)))
                    max_y = max(max_y, float(np.max(wy_grid)))
                road_count += 1

        if not mat_tris[MAT_ROAD_ASPHALT] and not mat_tris[MAT_GRAVEL]:
            continue

        ribbon_id = f"{slot}_road_c{col}"
        dae_path = ribbon_dir / f"road_c{col}.dae"
        positions = np.concatenate(pos_parts, axis=0)
        normals = np.concatenate(nrm_parts, axis=0)
        uvs_all = np.concatenate(uv_parts, axis=0)
        _write_collada_mesh_with_detail_hierarchy(
            dae_path,
            shape_name=ribbon_id,
            positions=positions,
            normals=normals,
            uvs=uvs_all,
            material_triangles=mat_tris,
            detail_size_px=200,
            nulldetail_px=4,
        )
        tri_count = sum(len(ts) for ts in mat_tris.values())
        ribbons_meta.append(
            {
                "id": ribbon_id,
                "slot": slot,
                "col": col,
                "path": dae_path.relative_to(cache_root).as_posix(),
                "bounds": [round(rx0, 4), round(min_y, 4), round(rx1, 4), round(max_y, 4)],
                "origin": [round(origin_x, 4), round(origin_y, 4), round(float(base_z), 4)],
                "vertex_count": int(len(positions)),
                "triangle_count": int(tri_count),
                "road_segment_count": int(road_count),
                "materials": [m for m, ts in mat_tris.items() if ts],
            }
        )
    return ribbons_meta


def _write_rgb_png(path: Path, rgb: NDArray[np.uint8]) -> None:
    """Write a deterministic 8-bit RGB PNG using only stdlib zlib/struct."""
    import struct
    import zlib

    arr = np.asarray(rgb, dtype=np.uint8)
    h, w, c = arr.shape
    if c != 3:
        raise ValueError(f"expected RGB array, got shape {arr.shape}")
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, level=6)) + _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _periodic_value_noise(size: int, grid: int, seed: int) -> NDArray[np.float32]:
    """Generate tileable ``size x size`` smooth periodic value noise in ``[0, 1]``."""
    rng = np.random.default_rng(seed)
    coarse = rng.random((grid, grid), dtype=np.float32)
    coords = np.linspace(0.0, float(grid), size, endpoint=False, dtype=np.float32)
    ix = np.floor(coords).astype(np.int32)
    fx = coords - ix
    sx = fx * fx * (3.0 - 2.0 * fx)
    i0 = ix % grid
    i1 = (ix + 1) % grid
    c00 = coarse[np.ix_(i0, i0)]
    c10 = coarse[np.ix_(i0, i1)]
    c01 = coarse[np.ix_(i1, i0)]
    c11 = coarse[np.ix_(i1, i1)]
    top = c00 + (c10 - c00) * sx[None, :]
    bot = c01 + (c11 - c01) * sx[None, :]
    return top + (bot - top) * sx[:, None]


def _height_to_gentle_normal_rgb(height: NDArray[np.float32], strength: float) -> NDArray[np.uint8]:
    """Convert periodic scalar height field into a gentle tangent-space normal map."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * float(strength)
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * float(strength)
    nx = -dx
    ny = dy
    nz = np.ones_like(height)
    inv = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    rgb = np.stack([(nx * inv * 0.5 + 0.5), (ny * inv * 0.5 + 0.5), (nz * inv * 0.5 + 0.5)], axis=-1)
    return np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def _write_oblast_ground_and_road_materials(out_dir: Path, level_id: str) -> Path:
    """Emit crisp, seamless, matte Central Russian meadow, gravel verge, and marked asphalt PBR assets."""
    tex_dir = out_dir / "art" / "shapes" / "stream_ground"
    tex_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"/levels/{level_id}/art/shapes/stream_ground"

    # 1. Seamless muted Central Russian summer meadow grass (no harsh straw streaks or glare).
    gsz = 512
    g_lo = _periodic_value_noise(gsz, 6, 101)
    g_mid = _periodic_value_noise(gsz, 18, 202)
    g_hi = _periodic_value_noise(gsz, 64, 303)
    g_fine = _periodic_value_noise(gsz, 128, 404)
    g_mix = 0.45 * g_lo + 0.30 * g_mid + 0.16 * g_hi + 0.09 * g_fine
    clover = np.clip((g_lo - 0.52) * 2.2, 0.0, 1.0)
    grass_r = 66.0 + 34.0 * g_mix + 8.0 * clover
    grass_g = 86.0 + 40.0 * g_mix - 4.0 * clover
    grass_b = 46.0 + 22.0 * g_mix + 2.0 * clover
    grass_rgb = np.clip(np.stack([grass_r, grass_g, grass_b], axis=-1), 0.0, 255.0).astype(np.uint8)
    _write_rgb_png(tex_dir / "t_oblast_grass_b.color.png", grass_rgb)
    _write_rgb_png(
        tex_dir / "t_oblast_grass_nm.normal.png",
        _height_to_gentle_normal_rgb(0.4 * g_hi + 0.6 * g_fine, strength=0.65),
    )

    # 2. Seamless muted Russian dusty gravel verge.
    rsz = 256
    r_lo = _periodic_value_noise(rsz, 8, 505)
    r_hi = _periodic_value_noise(rsz, 48, 606)
    r_fine = _periodic_value_noise(rsz, 128, 707)
    r_mix = 0.35 * r_lo + 0.35 * r_hi + 0.30 * r_fine
    gravel_rgb = np.clip(
        np.stack([112.0 + 34.0 * r_mix, 108.0 + 32.0 * r_mix, 96.0 + 28.0 * r_mix], axis=-1),
        0.0,
        255.0,
    ).astype(np.uint8)
    _write_rgb_png(tex_dir / "t_oblast_gravel_b.color.png", gravel_rgb)
    _write_rgb_png(
        tex_dir / "t_oblast_gravel_nm.normal.png",
        _height_to_gentle_normal_rgb(0.5 * r_hi + 0.5 * r_fine, strength=0.80),
    )

    # 3. Seamless 2-lane weathered grey asphalt with tire wear tracks and crisp GOST edge/center markings.
    asz = 512
    a_lo = _periodic_value_noise(asz, 8, 808)
    a_mid = _periodic_value_noise(asz, 24, 909)
    a_fine = _periodic_value_noise(asz, 128, 1010)
    a_mix = 0.28 * a_lo + 0.28 * a_mid + 0.44 * a_fine
    u = np.linspace(0.0, 1.0, asz, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, asz, endpoint=False, dtype=np.float32)[:, None]

    wear = (
        np.exp(-((u - 0.21) / 0.055) ** 2)
        + np.exp(-((u - 0.38) / 0.055) ** 2)
        + np.exp(-((u - 0.62) / 0.055) ** 2)
        + np.exp(-((u - 0.79) / 0.055) ** 2)
    )
    asp = 82.0 + 22.0 * a_mix - 12.0 * wear
    asp_r = asp.copy()
    asp_g = asp + 1.0
    asp_b = asp + 3.0

    # Faded weathered white edge lines & dashed centerline.
    edge_mask = ((u >= 0.042) & (u <= 0.068)) | ((u >= 0.932) & (u <= 0.958))
    dash_mask = (u >= 0.486) & (u <= 0.514) & (v >= 0.08) & (v <= 0.48)
    paint = (edge_mask | dash_mask).astype(np.float32) * (0.72 + 0.20 * a_fine)
    asp_r = asp_r * (1.0 - paint) + 214.0 * paint
    asp_g = asp_g * (1.0 - paint) + 212.0 * paint
    asp_b = asp_b * (1.0 - paint) + 204.0 * paint
    asphalt_rgb = np.clip(np.stack([asp_r, asp_g, asp_b], axis=-1), 0.0, 255.0).astype(np.uint8)
    _write_rgb_png(tex_dir / "t_oblast_asphalt_2lane_b.color.png", asphalt_rgb)
    _write_rgb_png(
        tex_dir / "t_oblast_asphalt_2lane_nm.normal.png",
        _height_to_gentle_normal_rgb(0.35 * a_mid + 0.65 * a_fine, strength=0.70),
    )

    mats = {
        MAT_ROAD_ASPHALT: {
            "name": MAT_ROAD_ASPHALT,
            "mapTo": MAT_ROAD_ASPHALT,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", f"stream_{MAT_ROAD_ASPHALT}"),
            "Stages": [
                {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorMap": f"{base_url}/t_oblast_asphalt_2lane_b.color.png",
                    "metallicFactor": 0.0,
                    "normalMap": f"{base_url}/t_oblast_asphalt_2lane_nm.normal.png",
                    "normalMapStrength": 0.35,
                    "roughnessFactor": 0.86,
                },
                {},
                {},
                {},
            ],
            "annotation": "ASPHALT",
            "castShadows": False,
            "groundType": "ASPHALT",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "translucent": False,
            "version": 1.5,
        },
        MAT_GRASS: {
            "name": MAT_GRASS,
            "mapTo": MAT_GRASS,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", f"stream_{MAT_GRASS}"),
            "Stages": [
                {
                    "baseColorFactor": [0.95, 0.98, 0.92, 1.0],
                    "baseColorMap": f"{base_url}/t_oblast_grass_b.color.png",
                    "metallicFactor": 0.0,
                    "normalMap": f"{base_url}/t_oblast_grass_nm.normal.png",
                    "normalMapStrength": 0.35,
                    "roughnessFactor": 0.90,
                },
                {},
                {},
                {},
            ],
            "annotation": "GRASS",
            "castShadows": True,
            "groundType": "GRASS",
            "materialTag0": "Terrain",
            "materialTag1": "beamng",
            "translucent": False,
            "version": 1.5,
        },
        MAT_GRAVEL: {
            "name": MAT_GRAVEL,
            "mapTo": MAT_GRAVEL,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", f"stream_{MAT_GRAVEL}"),
            "Stages": [
                {
                    "baseColorFactor": [0.96, 0.94, 0.90, 1.0],
                    "baseColorMap": f"{base_url}/t_oblast_gravel_b.color.png",
                    "metallicFactor": 0.0,
                    "normalMap": f"{base_url}/t_oblast_gravel_nm.normal.png",
                    "normalMapStrength": 0.30,
                    "roughnessFactor": 0.92,
                },
                {},
                {},
                {},
            ],
            "annotation": "GRAVEL",
            "castShadows": True,
            "groundType": "GRAVEL",
            "materialTag0": "Terrain",
            "materialTag1": "beamng",
            "translucent": False,
            "version": 1.5,
        },
    }
    out_path = tex_dir / "main.materials.json"
    out_path.write_text(json.dumps(mats, indent=2, sort_keys=True), encoding="utf-8")
    return out_path


def _setup_building_materials(
    out_root: Path,
    level_id: str,
    building_atlas_dir: Path | None,
) -> tuple[str, str, bool]:
    """Copy ``bld_atlas_strips`` + real roof/plinth PBR textures when present, else zero-missing fallback."""
    bldg_art_dir = out_root / "art" / "shapes" / "buildings"
    bldg_art_dir.mkdir(parents=True, exist_ok=True)
    mats_path = bldg_art_dir / "main.materials.json"

    has_atlas = False
    if building_atlas_dir is not None and Path(building_atlas_dir).is_dir():
        src_dir = Path(building_atlas_dir)
        strips_ok = (src_dir / "t_bld_atlas_strips_b.color.dds").is_file()
        if strips_ok:
            for fname in _BLD_ATLAS_TEXTURE_FILES:
                src_fp = src_dir / fname
                if src_fp.is_file():
                    dst_fp = bldg_art_dir / fname
                    if not dst_fp.is_file() or dst_fp.stat().st_size != src_fp.stat().st_size:
                        shutil.copy2(src_fp, dst_fp)
            base_url = f"/levels/{level_id}/art/shapes/buildings"

            def _atlas_mat(name: str, prefix: str) -> dict[str, Any]:
                stage0: dict[str, Any] = {
                    "baseColorMap": f"{base_url}/{prefix}_b.color.dds",
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "roughnessFactor": 1.0,
                    "metallicFactor": 1.0 if (bldg_art_dir / f"{prefix}_m.data.dds").is_file() else 0.0,
                }
                if (bldg_art_dir / f"{prefix}_nm.normal.dds").is_file():
                    stage0["normalMap"] = f"{base_url}/{prefix}_nm.normal.dds"
                    stage0["normalMapStrength"] = 0.65
                if (bldg_art_dir / f"{prefix}_r.data.dds").is_file():
                    stage0["roughnessMap"] = f"{base_url}/{prefix}_r.data.dds"
                if (bldg_art_dir / f"{prefix}_m.data.dds").is_file():
                    stage0["metallicMap"] = f"{base_url}/{prefix}_m.data.dds"
                if (bldg_art_dir / f"{prefix}_e.color.dds").is_file():
                    stage0["emissive"] = True
                    stage0["emissiveMap"] = f"{base_url}/{prefix}_e.color.dds"
                    stage0["emissiveFactor"] = [1.0, 0.9, 0.72]
                    stage0["emissiveIntensityNits"] = OBLAST_WINDOW_EMISSIVE_NITS
                    stage0["instanceEmissive"] = True
                return {
                    "name": name,
                    "mapTo": name,
                    "class": "Material",
                    "persistentId": stable_uuid(level_id, "Material", name),
                    "Stages": [stage0, {}, {}, {}],
                    "annotation": "BUILDINGS",
                    "groundType": "CONCRETE",
                    "materialTag0": "beamng",
                    "materialTag1": "building",
                    "materialTag2": "rusng",
                    "translucentBlendOp": "None",
                    "version": 1.5,
                }

            def _surface_mat(
                name: str,
                prefix: str,
                *,
                fallback_rgb: list[float],
                roughness: float,
                metallic: float,
                normal_strength: float,
                ground_type: str,
            ) -> dict[str, Any]:
                b_fp = bldg_art_dir / f"{prefix}_b.color.dds"
                if b_fp.is_file():
                    stage0: dict[str, Any] = {
                        "baseColorMap": f"{base_url}/{prefix}_b.color.dds",
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "roughnessFactor": roughness,
                        "metallicFactor": metallic,
                    }
                    if (bldg_art_dir / f"{prefix}_nm.normal.dds").is_file():
                        stage0["normalMap"] = f"{base_url}/{prefix}_nm.normal.dds"
                        stage0["normalMapStrength"] = normal_strength
                    if (bldg_art_dir / f"{prefix}_r.data.dds").is_file():
                        stage0["roughnessMap"] = f"{base_url}/{prefix}_r.data.dds"
                        stage0["roughnessFactor"] = 1.0
                    if (bldg_art_dir / f"{prefix}_m.data.dds").is_file():
                        stage0["metallicMap"] = f"{base_url}/{prefix}_m.data.dds"
                        stage0["metallicFactor"] = 1.0
                else:
                    stage0 = {
                        "baseColorFactor": fallback_rgb,
                        "roughnessFactor": roughness,
                        "metallicFactor": metallic,
                    }
                return {
                    "name": name,
                    "mapTo": name,
                    "class": "Material",
                    "persistentId": stable_uuid(level_id, "Material", name),
                    "Stages": [stage0, {}, {}, {}],
                    "annotation": "BUILDINGS",
                    "groundType": ground_type,
                    "materialTag0": "beamng",
                    "materialTag1": "building",
                    "materialTag2": "rusng",
                    "translucentBlendOp": "None",
                    "version": 1.5,
                }

            mats: dict[str, Any] = {
                "bld_atlas_strips": _atlas_mat("bld_atlas_strips", "t_bld_atlas_strips"),
                "bld_roof_tar": _surface_mat(
                    "bld_roof_tar",
                    "t_bld_roof_tar",
                    fallback_rgb=[0.24, 0.24, 0.26, 1.0],
                    roughness=0.92,
                    metallic=0.0,
                    normal_strength=0.45,
                    ground_type="CONCRETE",
                ),
                "bld_roof_slate": _surface_mat(
                    "bld_roof_slate",
                    "t_bld_roof_slate",
                    fallback_rgb=[0.38, 0.39, 0.40, 1.0],
                    roughness=0.88,
                    metallic=0.0,
                    normal_strength=0.50,
                    ground_type="CONCRETE",
                ),
                "bld_roof_metal": _surface_mat(
                    "bld_roof_metal",
                    "t_bld_roof_metal",
                    fallback_rgb=[0.42, 0.45, 0.47, 1.0],
                    roughness=0.50,
                    metallic=0.65,
                    normal_strength=0.45,
                    ground_type="METAL",
                ),
                "bld_plinth_stone": _surface_mat(
                    "bld_plinth_stone",
                    "t_bld_plinth_stone",
                    fallback_rgb=[0.48, 0.46, 0.43, 1.0],
                    roughness=0.90,
                    metallic=0.0,
                    normal_strength=0.45,
                    ground_type="CONCRETE",
                ),
            }
            # Zero-missing-texture PBR materials for roofs, Orthodox domes, AZS canopies, and streetlamps.
            _extra_pbr_specs = (
                ("bld_roof_metal_green", [0.22, 0.34, 0.25, 1.0], 0.48, 0.62, "METAL"),
                ("bld_roof_metal_red", [0.44, 0.20, 0.17, 1.0], 0.48, 0.62, "METAL"),
                ("bld_dome_gold", [0.86, 0.67, 0.24, 1.0], 0.22, 0.94, "METAL"),
                ("bld_dome_green", [0.16, 0.38, 0.24, 1.0], 0.34, 0.65, "METAL"),
                ("bld_dome_blue", [0.14, 0.26, 0.50, 1.0], 0.34, 0.65, "METAL"),
                ("bld_azs_canopy", [0.82, 0.84, 0.86, 1.0], 0.42, 0.25, "METAL"),
                ("bld_azs_accent", [0.84, 0.32, 0.10, 1.0], 0.38, 0.18, "METAL"),
                ("bld_lamp_pole", [0.28, 0.30, 0.32, 1.0], 0.55, 0.72, "METAL"),
            )
            for _mname, _mrgb, _mrgh, _mmet, _mgtype in _extra_pbr_specs:
                mats[_mname] = {
                    "name": _mname,
                    "mapTo": _mname,
                    "class": "Material",
                    "persistentId": stable_uuid(level_id, "Material", _mname),
                    "Stages": [
                        {
                            "baseColorFactor": _mrgb,
                            "roughnessFactor": _mrgh,
                            "metallicFactor": _mmet,
                        },
                        {},
                        {},
                        {},
                    ],
                    "annotation": "BUILDINGS",
                    "groundType": _mgtype,
                    "materialTag0": "beamng",
                    "materialTag1": "building",
                    "materialTag2": "rusng",
                    "version": 1.5,
                }
            mats["bld_lamp_glow"] = {
                "name": "bld_lamp_glow",
                "mapTo": "bld_lamp_glow",
                "class": "Material",
                "persistentId": stable_uuid(level_id, "Material", "bld_lamp_glow"),
                "Stages": [
                    {
                        "baseColorFactor": [1.0, 0.90, 0.68, 1.0],
                        "roughnessFactor": 0.25,
                        "metallicFactor": 0.0,
                        "emissive": True,
                        "emissiveFactor": [1.0, 0.86, 0.58],
                        "emissiveIntensityNits": 1200.0,
                    },
                    {},
                    {},
                    {},
                ],
                "annotation": "BUILDINGS",
                "groundType": "GLASS",
                "materialTag0": "beamng",
                "materialTag1": "rusng",
                "version": 1.5,
            }
            if (bldg_art_dir / "t_bld_atlas_facade_b.color.dds").is_file():
                mats["bld_atlas_facade"] = _atlas_mat("bld_atlas_facade", "t_bld_atlas_facade")
            mats_path.write_text(json.dumps(mats, indent=2, sort_keys=True), encoding="utf-8")
            has_atlas = True
            return ("bld_atlas_strips", "bld_roof_tar", True)

    fallback_mats = {
        "bld_fallback_wall": {
            "name": "bld_fallback_wall",
            "mapTo": "bld_fallback_wall",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "bld_fallback_wall"),
            "Stages": [
                {
                    "baseColorFactor": [0.72, 0.68, 0.63, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.85,
                },
                {},
                {},
                {},
            ],
            "annotation": "BUILDINGS",
            "groundType": "CONCRETE",
            "materialTag0": "beamng",
            "materialTag1": "building",
            "materialTag2": "rusng",
            "version": 1.5,
        },
        "bld_fallback_roof": {
            "name": "bld_fallback_roof",
            "mapTo": "bld_fallback_roof",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "bld_fallback_roof"),
            "Stages": [
                {
                    "baseColorFactor": [0.30, 0.31, 0.33, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.90,
                },
                {},
                {},
                {},
            ],
            "annotation": "BUILDINGS",
            "groundType": "CONCRETE",
            "materialTag0": "beamng",
            "materialTag1": "building",
            "materialTag2": "rusng",
            "version": 1.5,
        },
        "bld_dome_gold": {
            "name": "bld_dome_gold",
            "mapTo": "bld_dome_gold",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "bld_dome_gold"),
            "Stages": [
                {
                    "baseColorFactor": [0.86, 0.67, 0.24, 1.0],
                    "metallicFactor": 0.94,
                    "roughnessFactor": 0.22,
                },
                {},
                {},
                {},
            ],
            "annotation": "BUILDINGS",
            "groundType": "METAL",
            "materialTag0": "beamng",
            "materialTag1": "rusng",
            "version": 1.5,
        },
        "bld_dome_green": {
            "name": "bld_dome_green",
            "mapTo": "bld_dome_green",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "bld_dome_green"),
            "Stages": [
                {
                    "baseColorFactor": [0.16, 0.38, 0.24, 1.0],
                    "metallicFactor": 0.65,
                    "roughnessFactor": 0.34,
                },
                {},
                {},
                {},
            ],
            "annotation": "BUILDINGS",
            "groundType": "METAL",
            "materialTag0": "beamng",
            "materialTag1": "rusng",
            "version": 1.5,
        },
        "bld_dome_blue": {
            "name": "bld_dome_blue",
            "mapTo": "bld_dome_blue",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "bld_dome_blue"),
            "Stages": [
                {
                    "baseColorFactor": [0.14, 0.26, 0.50, 1.0],
                    "metallicFactor": 0.65,
                    "roughnessFactor": 0.34,
                },
                {},
                {},
                {},
            ],
            "annotation": "BUILDINGS",
            "groundType": "METAL",
            "materialTag0": "beamng",
            "materialTag1": "rusng",
            "version": 1.5,
        },
        "bld_azs_canopy": {
            "name": "bld_azs_canopy",
            "mapTo": "bld_azs_canopy",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "bld_azs_canopy"),
            "Stages": [
                {
                    "baseColorFactor": [0.82, 0.84, 0.86, 1.0],
                    "metallicFactor": 0.25,
                    "roughnessFactor": 0.42,
                },
                {},
                {},
                {},
            ],
            "annotation": "BUILDINGS",
            "groundType": "METAL",
            "materialTag0": "beamng",
            "materialTag1": "rusng",
            "version": 1.5,
        },
        "bld_azs_accent": {
            "name": "bld_azs_accent",
            "mapTo": "bld_azs_accent",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "bld_azs_accent"),
            "Stages": [
                {
                    "baseColorFactor": [0.84, 0.32, 0.10, 1.0],
                    "metallicFactor": 0.18,
                    "roughnessFactor": 0.38,
                },
                {},
                {},
                {},
            ],
            "annotation": "BUILDINGS",
            "groundType": "METAL",
            "materialTag0": "beamng",
            "materialTag1": "rusng",
            "version": 1.5,
        },
        "bld_lamp_pole": {
            "name": "bld_lamp_pole",
            "mapTo": "bld_lamp_pole",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "bld_lamp_pole"),
            "Stages": [
                {
                    "baseColorFactor": [0.28, 0.30, 0.32, 1.0],
                    "metallicFactor": 0.72,
                    "roughnessFactor": 0.55,
                },
                {},
                {},
                {},
            ],
            "annotation": "BUILDINGS",
            "groundType": "METAL",
            "materialTag0": "beamng",
            "materialTag1": "rusng",
            "version": 1.5,
        },
        "bld_lamp_glow": {
            "name": "bld_lamp_glow",
            "mapTo": "bld_lamp_glow",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "bld_lamp_glow"),
            "Stages": [
                {
                    "baseColorFactor": [1.0, 0.90, 0.68, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.25,
                    "emissive": True,
                    "emissiveFactor": [1.0, 0.86, 0.58],
                    "emissiveIntensityNits": 1200.0,
                },
                {},
                {},
                {},
            ],
            "annotation": "BUILDINGS",
            "groundType": "GLASS",
            "materialTag0": "beamng",
            "materialTag1": "rusng",
            "version": 1.5,
        },
    }
    mats_path.write_text(json.dumps(fallback_mats, indent=2, sort_keys=True), encoding="utf-8")
    return ("bld_fallback_wall", "bld_fallback_roof", has_atlas)


def _select_oblast_building_style(
    klass: str,
    levels: float,
    seed: int,
    *,
    has_atlas: bool,
    default_roof: str,
) -> tuple[str, str | None, str]:
    """Deterministically pick ``(strip_region, ground_strip_region, roof_material)``."""
    k = str(klass or "yes").lower()
    lv = max(1, int(round(float(levels or 1.0))))
    if not has_atlas:
        return ("", None, default_roof)
    if k in ("apartments", "dormitory", "residential") and lv >= 6:
        strips = ("strip_brezhnevka_panel", "strip_brezhnevka_cream", "strip_plaster_sage")
        return (strips[seed % len(strips)], None, "bld_roof_tar")
    if k in ("apartments", "dormitory", "residential") and lv >= 3:
        strips = ("strip_khrushchevka_brick", "strip_khrushchevka_silicate", "strip_stalinka_ochre")
        return (strips[seed % len(strips)], "strip_commercial_shop" if (lv >= 4 and (seed & 3) == 0) else None, "bld_roof_tar")
    if k in ("house", "detached", "semidetached_house", "terrace", "bungalow", "cabin", "farm"):
        strips = (
            "strip_izba_wood_white",
            "strip_izba_painted_sage",
            "strip_izba_painted_blue",
            "strip_izba_painted_ochre",
            "strip_izba_brick_cottage",
        )
        roof_palette = ("bld_roof_slate", "bld_roof_slate", "bld_roof_metal", "bld_roof_metal_green", "bld_roof_metal_red")
        return (strips[seed % len(strips)], None, roof_palette[seed % len(roof_palette)])
    if k in ("commercial", "retail", "supermarket", "office", "hotel", "kiosk"):
        strips = ("strip_commercial_shop", "strip_commercial_shop_brick")
        gf = strips[seed % len(strips)]
        upper = "strip_civic_plaster" if lv >= 3 else gf
        return (upper, gf, "bld_roof_tar")
    if k in ("industrial", "warehouse", "manufacture", "factory", "hangar"):
        return ("strip_industrial_brick", None, "bld_roof_metal")
    if k in ("garage", "garages", "shed", "outbuilding", "barn"):
        return ("strip_izba_wood_white" if (seed & 1) else "strip_industrial_brick", None, "bld_roof_metal")
    if k in ("school", "kindergarten", "university", "college", "hospital", "clinic", "civic", "public", "government"):
        strips = ("strip_civic_plaster", "strip_plaster_sage", "strip_plaster_terracotta")
        return (strips[seed % len(strips)], None, "bld_roof_tar")
    if lv >= 4:
        return ("strip_khrushchevka_silicate" if (seed & 1) else "strip_brezhnevka_panel", None, "bld_roof_tar")
    return ("strip_khrushchevka_brick" if (seed & 1) else "strip_izba_brick_cottage", None, "bld_roof_slate")


def _triangulate_flat_roof(ring: Sequence[tuple[float, float]]) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    """Triangulate arbitrary concave or convex flat roof footprints cleanly via Shapely."""
    try:
        from shapely import constrained_delaunay_triangles
        from shapely.geometry import Polygon

        poly = Polygon(ring)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            return []
        geoms = [poly] if poly.geom_type == "Polygon" else list(getattr(poly, "geoms", ()))
        out: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []
        for g in geoms:
            if g.geom_type != "Polygon" or g.area < 0.1:
                continue
            cd = constrained_delaunay_triangles(g)
            for tri in getattr(cd, "geoms", ()):
                coords = list(tri.exterior.coords)
                if len(coords) < 4:
                    continue
                if not g.covers(tri.representative_point()):
                    continue
                p0, p1, p2 = (float(coords[0][0]), float(coords[0][1])), (float(coords[1][0]), float(coords[1][1])), (float(coords[2][0]), float(coords[2][1]))
                cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
                if abs(cross) < 1e-4:
                    continue
                out.append((p0, p1, p2) if cross > 0.0 else (p0, p2, p1))
        if out:
            return out
    except Exception:
        pass
    cx = sum(p[0] for p in ring) / len(ring)
    cy = sum(p[1] for p in ring) / len(ring)
    return [
        ((cx, cy), ring[i], ring[(i + 1) % len(ring)])
        for i in range(len(ring))
    ]


def _resolve_oblast_roof_shape(klass: str, levels: float, raw_roof_shape: str | None, seed: int, is_ortho: bool) -> str:
    """Choose roof geometry (``flat``, ``gable``, ``hip``) honoring explicit OSM tags."""
    from ivanovo2beam.buildings.mesh import normalize_roof_shape

    if is_ortho:
        return "hip"
    if raw_roof_shape:
        norm = normalize_roof_shape(raw_roof_shape, fallback="gable")
        if norm in ("flat", "gable", "hip"):
            return norm
    k = str(klass or "yes").lower()
    lv = max(1, int(round(float(levels or 1.0))))
    if k in ("house", "detached", "semidetached_house", "terrace", "bungalow", "cabin", "farm", "chapel"):
        return "hip" if (seed % 3 == 0) else "gable"
    if k in ("shed", "barn", "outbuilding") and lv <= 2:
        return "gable"
    if k in ("church", "cathedral"):
        return "hip"
    if lv >= 3 or k in ("apartments", "dormitory", "commercial", "retail", "supermarket", "office", "hotel", "school", "hospital", "civic", "public", "government", "industrial", "warehouse", "factory", "garage", "garages"):
        return "flat"
    return "gable" if (seed % 2 == 0) else "flat"


def _add_oriented_quad(
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    tris: list[tuple[int, int, int]],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
    *,
    uv0: tuple[float, float] = (0.0, 0.0),
    uv1: tuple[float, float] = (1.0, 0.0),
    uv2: tuple[float, float] = (1.0, 1.0),
    uv3: tuple[float, float] = (0.0, 1.0),
) -> None:
    ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    ln = math.sqrt(nx * nx + ny * ny + nz * nz)
    if ln < 1e-6:
        return
    nrm = (nx / ln, ny / ln, nz / ln)
    b = len(positions)
    positions.extend([p0, p1, p2, p3])
    normals.extend([nrm] * 4)
    uvs.extend([uv0, uv1, uv2, uv3])
    tris.append((b, b + 1, b + 2))
    tris.append((b, b + 2, b + 3))


def _add_oriented_tri(
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    tris: list[tuple[int, int, int]],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    *,
    uv0: tuple[float, float] = (0.0, 0.0),
    uv1: tuple[float, float] = (1.0, 0.0),
    uv2: tuple[float, float] = (0.5, 1.0),
) -> None:
    ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    ln = math.sqrt(nx * nx + ny * ny + nz * nz)
    if ln < 1e-6:
        return
    nrm = (nx / ln, ny / ln, nz / ln)
    b = len(positions)
    positions.extend([p0, p1, p2])
    normals.extend([nrm] * 3)
    uvs.extend([uv0, uv1, uv2])
    tris.append((b, b + 1, b + 2))


def _emit_pitched_roof_arrays(
    ring: Sequence[tuple[float, float]],
    z_eave: float,
    roof_shape: str,
    *,
    strip_region: str,
    roof_tile_size: tuple[float, float],
    overhang_m: float = 0.35,
    roof_h_cap: float = 4.2,
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    wall_tris: list[tuple[int, int, int]],
    roof_tris: list[tuple[int, int, int]],
) -> float:
    """Emit lean gable or hipped roof (with eaves overhang) and return peak Z."""
    from ivanovo2beam.buildings.mesh import map_atlas_uv_safe

    rtw, rth = max(0.5, float(roof_tile_size[0])), max(0.5, float(roof_tile_size[1]))
    # Pick longest edge as ridge direction for clean alignment on rotated parcels.
    best_len = 0.0
    ux, uy = 1.0, 0.0
    for i in range(len(ring)):
        ax, ay = ring[i]
        bx, by = ring[(i + 1) % len(ring)]
        ln = math.hypot(bx - ax, by - ay)
        if ln > best_len:
            best_len = ln
            ux, uy = (bx - ax) / ln, (by - ay) / ln
    vx, vy = -uy, ux

    cx = sum(p[0] for p in ring) / len(ring)
    cy = sum(p[1] for p in ring) / len(ring)
    ss = [(p[0] - cx) * ux + (p[1] - cy) * uy for p in ring]
    ds = [(p[0] - cx) * vx + (p[1] - cy) * vy for p in ring]
    s_min, s_max = min(ss), max(ss)
    d_min, d_max = min(ds), max(ds)
    span_s = max(1.0, s_max - s_min)
    span_d = max(1.0, d_max - d_min)
    if span_d > span_s:
        ux, uy, vx, vy = vx, vy, -ux, -uy
        ss = [(p[0] - cx) * ux + (p[1] - cy) * uy for p in ring]
        ds = [(p[0] - cx) * vx + (p[1] - cy) * vy for p in ring]
        s_min, s_max = min(ss), max(ss)
        d_min, d_max = min(ds), max(ds)
        span_s = max(1.0, s_max - s_min)
        span_d = max(1.0, d_max - d_min)

    roof_h = max(1.15, min(roof_h_cap, span_d * 0.34))
    z_peak = z_eave + roof_h
    d_mid = 0.5 * (d_min + d_max)

    def _pt(s: float, d: float, z: float) -> tuple[float, float, float]:
        return (cx + s * ux + d * vx, cy + s * uy + d * vy, z)

    # Check if footprint is close to a rectangle (fast, ultra-lean 4-8 tri gable/hip!).
    rect_area = span_s * span_d
    poly_area = abs(
        0.5
        * sum(
            ring[i][0] * ring[(i + 1) % len(ring)][1] - ring[(i + 1) % len(ring)][0] * ring[i][1]
            for i in range(len(ring))
        )
    )
    if len(ring) <= 6 and rect_area > 1.0 and (poly_area / rect_area) >= 0.78:
        oh = min(overhang_m, span_d * 0.18)
        s0, s1 = s_min - oh, s_max + oh
        d0, d1 = d_min - oh, d_max + oh
        eave_z = z_eave - 0.10
        if roof_shape == "hip" and span_s > span_d * 0.9:
            inset = min(0.45 * span_d, 0.36 * span_s)
            rs0 = s_min + inset
            rs1 = s_max - inset
            # 2 trapezoidal long slopes + 2 triangular hip ends
            _add_oriented_quad(
                positions, normals, uvs, roof_tris,
                _pt(s0, d0, eave_z), _pt(s1, d0, eave_z), _pt(rs1, d_mid, z_peak), _pt(rs0, d_mid, z_peak),
                uv0=(s0 / rtw, d0 / rth), uv1=(s1 / rtw, d0 / rth), uv2=(rs1 / rtw, d_mid / rth), uv3=(rs0 / rtw, d_mid / rth),
            )
            _add_oriented_quad(
                positions, normals, uvs, roof_tris,
                _pt(s1, d1, eave_z), _pt(s0, d1, eave_z), _pt(rs0, d_mid, z_peak), _pt(rs1, d_mid, z_peak),
                uv0=(s1 / rtw, d1 / rth), uv1=(s0 / rtw, d1 / rth), uv2=(rs0 / rtw, d_mid / rth), uv3=(rs1 / rtw, d_mid / rth),
            )
            _add_oriented_tri(
                positions, normals, uvs, roof_tris,
                _pt(s1, d0, eave_z), _pt(s1, d1, eave_z), _pt(rs1, d_mid, z_peak),
                uv0=(d0 / rtw, 0.0), uv1=(d1 / rtw, 0.0), uv2=(d_mid / rtw, roof_h / rth),
            )
            _add_oriented_tri(
                positions, normals, uvs, roof_tris,
                _pt(s0, d1, eave_z), _pt(s0, d0, eave_z), _pt(rs0, d_mid, z_peak),
                uv0=(d1 / rtw, 0.0), uv1=(d0 / rtw, 0.0), uv2=(d_mid / rtw, roof_h / rth),
            )
        else:
            # Gable: 2 crisp roof slopes + 2 solid-UV gable attic wall triangles.
            _add_oriented_quad(
                positions, normals, uvs, roof_tris,
                _pt(s0, d0, eave_z), _pt(s1, d0, eave_z), _pt(s1, d_mid, z_peak), _pt(s0, d_mid, z_peak),
                uv0=(s0 / rtw, d0 / rth), uv1=(s1 / rtw, d0 / rth), uv2=(s1 / rtw, d_mid / rth), uv3=(s0 / rtw, d_mid / rth),
            )
            _add_oriented_quad(
                positions, normals, uvs, roof_tris,
                _pt(s1, d1, eave_z), _pt(s0, d1, eave_z), _pt(s0, d_mid, z_peak), _pt(s1, d_mid, z_peak),
                uv0=(s1 / rtw, d1 / rth), uv1=(s0 / rtw, d1 / rth), uv2=(s0 / rtw, d_mid / rth), uv3=(s1 / rtw, d_mid / rth),
            )
            uv_att = map_atlas_uv_safe(strip_region, 0.02, 0.04) if strip_region else (0.02, 0.04)
            _add_oriented_tri(
                positions, normals, uvs, wall_tris,
                _pt(s_max, d_min, z_eave), _pt(s_max, d_max, z_eave), _pt(s_max, d_mid, z_peak),
                uv0=uv_att, uv1=uv_att, uv2=uv_att,
            )
            _add_oriented_tri(
                positions, normals, uvs, wall_tris,
                _pt(s_min, d_max, z_eave), _pt(s_min, d_min, z_eave), _pt(s_min, d_mid, z_peak),
                uv0=uv_att, uv1=uv_att, uv2=uv_att,
            )
        return z_peak

    # Arbitrary concave/L-shaped polygon fallback: Shapely distance-to-exterior hip lift.
    try:
        from shapely.geometry import Point as _ShpPt
        from shapely.geometry import Polygon as _ShpPoly

        poly = _ShpPoly(ring)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty:
            rep = poly.representative_point()
            max_dist = max(0.5, float(poly.exterior.distance(rep)))
            for p0, p1, p2 in _triangulate_flat_roof(ring):
                z0r = z_eave + roof_h * min(1.0, float(poly.exterior.distance(_ShpPt(p0))) / max_dist)
                z1r = z_eave + roof_h * min(1.0, float(poly.exterior.distance(_ShpPt(p1))) / max_dist)
                z2r = z_eave + roof_h * min(1.0, float(poly.exterior.distance(_ShpPt(p2))) / max_dist)
                _add_oriented_tri(
                    positions, normals, uvs, roof_tris,
                    (p0[0], p0[1], z0r), (p1[0], p1[1], z1r), (p2[0], p2[1], z2r),
                    uv0=(p0[0] / rtw, p0[1] / rth), uv1=(p1[0] / rtw, p1[1] / rth), uv2=(p2[0] / rtw, p2[1] / rth),
                )
            return z_peak
    except Exception:
        pass
    for p0, p1, p2 in _triangulate_flat_roof(ring):
        _add_oriented_tri(
            positions, normals, uvs, roof_tris,
            (p0[0], p0[1], z_eave), (p1[0], p1[1], z_eave), (p2[0], p2[1], z_eave),
            uv0=(p0[0] / rtw, p0[1] / rth), uv1=(p1[0] / rtw, p1[1] / rth), uv2=(p2[0] / rtw, p2[1] / rth),
        )
    return z_eave


def _emit_lean_balconies(
    ring: Sequence[tuple[float, float]],
    z_plinth: float,
    storey_h: float,
    n_floors: int,
    seed: int,
    *,
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    balcony_tris: list[tuple[int, int, int]],
    max_balconies: int = 20,
) -> None:
    """Emit lean projecting 3D balconies (slab + front/side parapets) on multi-storey apartments."""
    if n_floors < 3 or max_balconies <= 0:
        return
    depth = 0.85
    parapet_h = 0.98
    slab_t = 0.14
    placed = 0
    for edge_idx in range(len(ring)):
        if placed >= max_balconies:
            break
        ax, ay = ring[edge_idx]
        bx, by = ring[(edge_idx + 1) % len(ring)]
        elen = math.hypot(bx - ax, by - ay)
        if elen < 9.0:
            continue
        tx, ty = (bx - ax) / elen, (by - ay) / elen
        nx, ny = ty, -tx
        n_bays = max(1, int(elen // 6.0))
        bay_w = elen / float(n_bays)
        for bay in range(n_bays):
            if placed >= max_balconies:
                break
            # Deterministic sparse pattern so balconies look lived-in, not solid stripes.
            if ((seed + edge_idx * 7 + bay * 13) % 3) != 0:
                continue
            s0 = bay * bay_w + 0.55
            s1 = min((bay + 1) * bay_w - 0.55, s0 + 3.0)
            if s1 - s0 < 1.8:
                continue
            for fl in range(1, n_floors):
                if placed >= max_balconies:
                    break
                if ((seed + fl * 5 + bay) % 7) == 0:
                    continue
                zf = z_plinth + fl * storey_h
                zt = zf + parapet_h
                zb = zf - slab_t

                def _bpt(s: float, d: float, z: float) -> tuple[float, float, float]:
                    return (ax + tx * s + nx * d, ay + ty * s + ny * d, z)

                # Floor slab top & bottom lip + front parapet + 2 side parapets (10 tris!).
                _add_oriented_quad(
                    positions, normals, uvs, balcony_tris,
                    _bpt(s0, 0.0, zf), _bpt(s1, 0.0, zf), _bpt(s1, depth, zf), _bpt(s0, depth, zf),
                )
                _add_oriented_quad(
                    positions, normals, uvs, balcony_tris,
                    _bpt(s0, depth, zb), _bpt(s1, depth, zb), _bpt(s1, depth, zt), _bpt(s0, depth, zt),
                )
                _add_oriented_quad(
                    positions, normals, uvs, balcony_tris,
                    _bpt(s0, 0.0, zb), _bpt(s0, depth, zb), _bpt(s0, depth, zt), _bpt(s0, 0.0, zt),
                )
                _add_oriented_quad(
                    positions, normals, uvs, balcony_tris,
                    _bpt(s1, depth, zb), _bpt(s1, 0.0, zb), _bpt(s1, 0.0, zt), _bpt(s1, depth, zt),
                )
                placed += 1


def _emit_orthodox_church_top_arrays(
    ring: Sequence[tuple[float, float]],
    z_base: float,
    area_m2: float,
    height_m: float,
    seed: int,
    *,
    wall_mat: str,
    has_atlas: bool,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[tuple[float, float]], dict[str, list[tuple[int, int, int]]]]:
    """Reuse ``buildings/mesh.py`` drum, onion dome & 8-point Russian Orthodox cross (lean LOD1)."""
    from ivanovo2beam.buildings.mesh import MeshBuilder, _emit_drum_and_onion_dome

    cx = sum(p[0] for p in ring) / len(ring)
    cy = sum(p[1] for p in ring) / len(ring)
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    span = max(4.0, min(max(xs) - min(xs), max(ys) - min(ys)))
    dome_mats = ("bld_dome_gold", "bld_dome_gold", "bld_dome_green", "bld_dome_blue")
    dome_mat = dome_mats[seed % len(dome_mats)]
    drum_wall_mat = "bld_plinth_stone" if has_atlas else wall_mat

    mb = MeshBuilder()
    is_cathedral = area_m2 >= 220.0 and height_m >= 10.0
    main_r = max(1.0, min(2.8, span * 0.20))
    _emit_drum_and_onion_dome(
        mb,
        cx,
        cy,
        z_base,
        drum_r=main_r,
        drum_h=max(2.6, main_r * 1.9),
        dome_r=main_r * 1.16,
        dome_h=max(2.4, main_r * 1.85),
        wall_mat=drum_wall_mat,
        dome_mat=dome_mat,
        lod=1,
        with_cross=True,
    )
    if is_cathedral:
        off = max(2.2, min(4.8, span * 0.30))
        sr = main_r * 0.56
        for dx, dy in ((off, off), (-off, off), (-off, -off), (off, -off)):
            _emit_drum_and_onion_dome(
                mb,
                cx + dx,
                cy + dy,
                z_base,
                drum_r=sr,
                drum_h=max(1.8, sr * 1.8),
                dome_r=sr * 1.14,
                dome_h=max(1.6, sr * 1.7),
                wall_mat=drum_wall_mat,
                dome_mat=dome_mat,
                lod=1,
                with_cross=True,
            )

    pos_out: list[tuple[float, float, float]] = []
    nrm_out: list[tuple[float, float, float]] = []
    uv_out: list[tuple[float, float]] = []
    mat_tris: dict[str, list[tuple[int, int, int]]] = {}
    mesh = mb.mesh
    for tri_idx, tri in enumerate(mesh.triangles):
        mat_name = mesh.triangle_materials[tri_idx]
        if not has_atlas and mat_name == "bld_atlas_facade":
            mat_name = wall_mat
        uv_tri = mesh.triangle_uvs[tri_idx]
        base = len(pos_out)
        for corner in range(3):
            vi, ni = tri[corner]
            pos_out.append(mesh.positions[vi])
            nrm_out.append(mesh.normals[ni])
            uv_out.append(mesh.uvs[uv_tri[corner]])
        mat_tris.setdefault(mat_name, []).append((base, base + 1, base + 2))
    return (pos_out, nrm_out, uv_out, mat_tris)


def _extrude_footprint_to_arrays(
    coords: Sequence[tuple[float, float]],
    base_z_local: float,
    height_m: float,
    *,
    levels: float = 1.0,
    building_seed: int = 0,
    strip_region: str = "",
    ground_strip_region: str | None = None,
    use_plinth: bool = False,
    roof_tile_size: tuple[float, float] = (4.0, 4.0),
    add_parapet: bool = False,
    roof_shape: str = "flat",
    add_balconies: bool = False,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
    list[tuple[float, float]],
    list[tuple[int, int, int]],
    list[tuple[int, int, int]],
    list[tuple[int, int, int]],
]:
    """Extrude a closed 2D building polygon ring into plinth, per-storey walls, balconies, cornice/parapet, and roof."""
    from ivanovo2beam.buildings.mesh import _strip_floor_u_phases, map_atlas_uv_safe

    ring = [(float(p[0]), float(p[1])) for p in coords]
    if len(ring) >= 2 and ring[0] == ring[-1]:
        ring = ring[:-1]
    if len(ring) < 3:
        return ([], [], [], [], [], [])

    signed_area = 0.5 * sum(
        ring[i][0] * ring[(i + 1) % len(ring)][1] - ring[(i + 1) % len(ring)][0] * ring[i][1]
        for i in range(len(ring))
    )
    if signed_area < 0.0:
        ring.reverse()

    positions: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    wall_tris: list[tuple[int, int, int]] = []
    plinth_tris: list[tuple[int, int, int]] = []
    roof_tris: list[tuple[int, int, int]] = []

    z0 = float(base_z_local)
    eff_h = max(2.5, float(height_m))
    z1 = z0 + eff_h
    plinth_h = 0.65 if (use_plinth and eff_h >= 3.2) else 0.0
    z_plinth = z0 + plinth_h
    upper_h = max(1.8, z1 - z_plinth)
    n_floors = max(1, min(16, int(round(max(float(levels), upper_h / 3.0))))) if strip_region else 1
    storey_h = upper_h / float(n_floors)
    is_flat = roof_shape == "flat"
    parapet_h = 0.35 if (is_flat and add_parapet and n_floors >= 2) else 0.0
    z_roof = z1 - parapet_h if parapet_h > 0.0 else z1
    rtw, rth = max(0.5, float(roof_tile_size[0])), max(0.5, float(roof_tile_size[1]))

    perim = 0.0
    for edge_idx in range(len(ring)):
        ax, ay = ring[edge_idx]
        bx, by = ring[(edge_idx + 1) % len(ring)]
        edge_len = math.hypot(bx - ax, by - ay)
        if edge_len < 0.15:
            continue
        nx = (by - ay) / edge_len
        ny = -(bx - ax) / edge_len

        if plinth_h > 0.0:
            pu0 = perim / 3.2
            pu1 = (perim + edge_len) / 3.2
            pv1 = plinth_h / 2.0
            base = len(positions)
            positions.extend([(ax, ay, z0), (bx, by, z0), (bx, by, z_plinth), (ax, ay, z_plinth)])
            normals.extend([(nx, ny, 0.0)] * 4)
            uvs.extend([(pu0, 0.0), (pu1, 0.0), (pu1, pv1), (pu0, pv1)])
            plinth_tris.append((base, base + 1, base + 2))
            plinth_tris.append((base, base + 2, base + 3))

        u0 = perim / 12.0
        u1 = (perim + edge_len) / 12.0
        if strip_region:
            u_phases = _strip_floor_u_phases(building_seed, edge_idx, n_floors)
            for s_idx in range(n_floors):
                zb = z_plinth + s_idx * storey_h
                zt = z_plinth + (s_idx + 1) * storey_h
                s_reg = ground_strip_region if (s_idx == 0 and ground_strip_region) else strip_region
                u_shift = u_phases[s_idx]
                uv00 = map_atlas_uv_safe(s_reg, u0 + u_shift, 0.0)
                uv10 = map_atlas_uv_safe(s_reg, u1 + u_shift, 0.0)
                uv11 = map_atlas_uv_safe(s_reg, u1 + u_shift, 1.0)
                uv01 = map_atlas_uv_safe(s_reg, u0 + u_shift, 1.0)
                base = len(positions)
                positions.extend([(ax, ay, zb), (bx, by, zb), (bx, by, zt), (ax, ay, zt)])
                normals.extend([(nx, ny, 0.0)] * 4)
                uvs.extend([uv00, uv10, uv11, uv01])
                wall_tris.append((base, base + 1, base + 2))
                wall_tris.append((base, base + 2, base + 3))
        else:
            v_top = max(0.5, upper_h / 3.0)
            base = len(positions)
            positions.extend([(ax, ay, z_plinth), (bx, by, z_plinth), (bx, by, z1), (ax, ay, z1)])
            normals.extend([(nx, ny, 0.0)] * 4)
            uvs.extend([(u0, 0.0), (u1, 0.0), (u1, v_top), (u0, v_top)])
            wall_tris.append((base, base + 1, base + 2))
            wall_tris.append((base, base + 2, base + 3))

        if parapet_h > 0.0:
            # Projecting concrete cornice ledge + raised parapet rim around flat roofs.
            cx_a, cy_a = ax + nx * 0.20, ay + ny * 0.20
            cx_b, cy_b = bx + nx * 0.20, by + ny * 0.20
            target_parapet = plinth_tris if use_plinth else roof_tris
            _add_oriented_quad(
                positions, normals, uvs, target_parapet,
                (cx_a, cy_a, z_roof - 0.14), (cx_b, cy_b, z_roof - 0.14), (cx_b, cy_b, z_roof + 0.04), (cx_a, cy_a, z_roof + 0.04),
                uv0=(perim / 3.2, 0.0), uv1=((perim + edge_len) / 3.2, 0.0), uv2=((perim + edge_len) / 3.2, 0.12), uv3=(perim / 3.2, 0.12),
            )
            px_a, py_a = ax + nx * 0.06, ay + ny * 0.06
            px_b, py_b = bx + nx * 0.06, by + ny * 0.06
            _add_oriented_quad(
                positions, normals, uvs, target_parapet,
                (px_a, py_a, z_roof), (px_b, py_b, z_roof), (px_b, py_b, z1 + 0.08), (px_a, py_a, z1 + 0.08),
                uv0=(perim / 3.2, 0.0), uv1=((perim + edge_len) / 3.2, 0.0), uv2=((perim + edge_len) / 3.2, 0.25), uv3=(perim / 3.2, 0.25),
            )

        perim += edge_len

    if add_balconies and n_floors >= 3:
        _emit_lean_balconies(
            ring,
            z_plinth,
            storey_h,
            n_floors,
            building_seed,
            positions=positions,
            normals=normals,
            uvs=uvs,
            balcony_tris=plinth_tris if use_plinth else wall_tris,
        )

    if roof_shape in ("gable", "hip"):
        _emit_pitched_roof_arrays(
            ring,
            z1,
            roof_shape,
            strip_region=strip_region,
            roof_tile_size=(rtw, rth),
            positions=positions,
            normals=normals,
            uvs=uvs,
            wall_tris=wall_tris,
            roof_tris=roof_tris,
        )
    else:
        # Concave-safe flat roof cap mapped onto dedicated roof PBR material (never window atlas!).
        for p0, p1, p2 in _triangulate_flat_roof(ring):
            base = len(positions)
            positions.extend([(p0[0], p0[1], z_roof), (p1[0], p1[1], z_roof), (p2[0], p2[1], z_roof)])
            normals.extend([(0.0, 0.0, 1.0)] * 3)
            uvs.extend([(p0[0] / rtw, p0[1] / rth), (p1[0] / rtw, p1[1] / rth), (p2[0] / rtw, p2[1] / rth)])
            roof_tris.append((base, base + 1, base + 2))

    return (positions, normals, uvs, wall_tris, plinth_tris, roof_tris)


def _emit_sector_building_chunks(
    *,
    slot: str,
    sector_dir: Path,
    cache_root: Path,
    bounds: tuple[float, float, float, float],
    base_z: float,
    buildings: Sequence[Any],
    elevation_sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
    wall_material: str,
    roof_material: str,
    chunks_per_side: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Emit real OSM building chunk ``.dae`` files with proper strip UVs, plinths, and separate PBR roofs."""
    if not buildings:
        return ([], [])
    from ivanovo2beam.buildings.footprints import is_orthodox_church_footprint
    from ivanovo2beam.buildings.mesh import _det_mix32

    x0, y0, x1, y1 = bounds
    cw = (x1 - x0) / float(chunks_per_side)
    ch = (y1 - y0) / float(chunks_per_side)
    bldg_dir = sector_dir / "buildings"
    bldg_dir.mkdir(parents=True, exist_ok=True)
    has_atlas = wall_material == "bld_atlas_strips"
    plinth_mat = "bld_plinth_stone" if has_atlas else wall_material

    buckets: dict[tuple[int, int], list[Any]] = {}
    records: list[dict[str, Any]] = []
    for b in buildings:
        cx_val, cy_val = b.centroid
        col = min(chunks_per_side - 1, max(0, int((float(cx_val) - x0) / cw)))
        row = min(chunks_per_side - 1, max(0, int((float(cy_val) - y0) / ch)))
        buckets.setdefault((col, row), []).append(b)
        records.append(
            {
                "id": f"osm_b_{b.osm_id}",
                "osm_id": int(b.osm_id),
                "kind": str(b.klass),
                "height_m": round(float(b.height_m), 2),
                "levels": round(float(b.levels), 1),
                "center_xy": [round(float(cx_val), 2), round(float(cy_val), 2)],
                "chunk": [col, row],
            }
        )

    chunk_meta: list[dict[str, Any]] = []
    for (col, row), items in sorted(buckets.items()):
        ox = x0 + col * cw
        oy = y0 + row * ch
        all_pos: list[tuple[float, float, float]] = []
        all_nrm: list[tuple[float, float, float]] = []
        all_uv: list[tuple[float, float]] = []
        mat_tris: dict[str, list[tuple[int, int, int]]] = {}

        for b in items:
            ring_arr = np.asarray(b.ring, dtype=np.float64)
            if ring_arr.ndim != 2 or len(ring_arr) < 3:
                continue
            ground_zs = np.asarray(elevation_sampler(ring_arr[:, 0], ring_arr[:, 1]), dtype=np.float64)
            b_base_local = float(np.min(ground_zs)) - 0.5 - float(base_z) + float(b.min_height_m or 0.0)
            local_ring = [(float(px) - ox, float(py) - oy) for px, py in ring_arr]
            eff_h = max(2.5, float(b.height_m) - float(b.min_height_m or 0.0))
            seed = _det_mix32(int(b.osm_id), col, row)
            strip_reg, gf_reg, chosen_roof = _select_oblast_building_style(
                str(b.klass),
                float(b.levels),
                seed,
                has_atlas=has_atlas,
                default_roof=roof_material,
            )
            is_ortho = False
            try:
                is_ortho = is_orthodox_church_footprint(b)
            except Exception:
                is_ortho = False
            raw_rs = getattr(b, "roof_shape", None) or (getattr(b, "tags", None) or {}).get("roof:shape")
            r_shape = _resolve_oblast_roof_shape(str(b.klass), float(b.levels), raw_rs, seed, is_ortho)
            is_apt_block = str(b.klass or "").lower() in ("apartments", "dormitory", "residential") and float(b.levels or 1.0) >= 3.0
            pos, nrm, uv, wtris, ptris, rtris = _extrude_footprint_to_arrays(
                local_ring,
                b_base_local,
                eff_h,
                levels=float(b.levels),
                building_seed=seed,
                strip_region=strip_reg,
                ground_strip_region=gf_reg,
                use_plinth=has_atlas,
                roof_tile_size=_ROOF_TILE_SIZES_M.get(chosen_roof, (4.0, 4.0)),
                add_parapet=(r_shape == "flat"),
                roof_shape=r_shape,
                add_balconies=(is_apt_block and not is_ortho),
            )
            if not wtris:
                continue
            v_off = len(all_pos)
            all_pos.extend(pos)
            all_nrm.extend(nrm)
            all_uv.extend(uv)
            mat_tris.setdefault(wall_material, []).extend((a + v_off, b_i + v_off, c + v_off) for a, b_i, c in wtris)
            if ptris:
                mat_tris.setdefault(plinth_mat, []).extend((a + v_off, b_i + v_off, c + v_off) for a, b_i, c in ptris)
            if rtris:
                mat_tris.setdefault(chosen_roof, []).extend((a + v_off, b_i + v_off, c + v_off) for a, b_i, c in rtris)
            if is_ortho:
                d_pos, d_nrm, d_uv, d_mats = _emit_orthodox_church_top_arrays(
                    local_ring,
                    b_base_local + eff_h,
                    float(getattr(b, "area_m2", 0.0) or 0.0),
                    eff_h,
                    seed,
                    wall_mat=wall_material,
                    has_atlas=has_atlas,
                )
                if d_pos:
                    dv_off = len(all_pos)
                    all_pos.extend(d_pos)
                    all_nrm.extend(d_nrm)
                    all_uv.extend(d_uv)
                    for dm, dts in d_mats.items():
                        mat_tris.setdefault(dm, []).extend((a + dv_off, b_i + dv_off, c + dv_off) for a, b_i, c in dts)

        if not mat_tris.get(wall_material):
            continue

        chunk_id = f"{slot}_bldg_c{col}_r{row}"
        dae_path = bldg_dir / f"bldg_c{col}_r{row}.dae"
        _write_collada_mesh_with_detail_hierarchy(
            dae_path,
            shape_name=chunk_id,
            positions=np.asarray(all_pos, dtype=np.float64),
            normals=np.asarray(all_nrm, dtype=np.float64),
            uvs=np.asarray(all_uv, dtype=np.float64),
            material_triangles=mat_tris,
            detail_size_px=200,
            nulldetail_px=4,
        )
        chunk_meta.append(
            {
                "id": chunk_id,
                "slot": slot,
                "col": col,
                "row": row,
                "path": dae_path.relative_to(cache_root).as_posix(),
                "bounds": [round(ox, 4), round(oy, 4), round(ox + cw, 4), round(oy + ch, 4)],
                "origin": [round(ox, 4), round(oy, 4), round(float(base_z), 4)],
                "building_count": len(items),
                "vertex_count": len(all_pos),
                "triangle_count": sum(len(ts) for ts in mat_tris.values()),
                "materials": [m for m, ts in mat_tris.items() if ts],
            }
        )
    return (chunk_meta, records)


def _build_sector_forest_pivots(
    *,
    bounds: tuple[float, float, float, float],
    forests: Sequence[dict[str, Any]],
    trees: Sequence[dict[str, Any]],
    tree_rows: Sequence[dict[str, Any]],
    roads: Sequence[dict[str, Any]],
    buildings: Sequence[Any],
    elevation_sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
    max_trees: int = 450,
    spacing_m: float = 28.0,
) -> list[dict[str, Any]]:
    """Generate lean deterministic tree placements from OSM forests, tree rows, and tree nodes."""
    if max_trees <= 0 or (not forests and not trees and not tree_rows):
        return []

    x0, y0, x1, y1 = bounds
    raw_pts: list[tuple[float, float, str, int]] = []

    def _pick_species(leaf_type: str | None, seed: int) -> str:
        lt = (leaf_type or "").lower()
        if "needle" in lt:
            pool = _OBLAST_FOREST_SPECIES_CONIFER
        elif "broad" in lt:
            pool = _OBLAST_FOREST_SPECIES_BROADLEAF
        else:
            pool = _OBLAST_FOREST_SPECIES_MIXED
        return pool[seed % len(pool)]

    # 1. Explicit OSM natural=tree nodes.
    for idx, tr in enumerate(trees):
        if len(raw_pts) >= max_trees:
            break
        px, py = float(tr["pos_xy"][0]), float(tr["pos_xy"][1])
        if x0 <= px <= x1 and y0 <= py <= y1:
            oid = int(tr.get("osm_id", idx))
            raw_pts.append((px, py, _pick_species(tr.get("leaf_type"), oid + idx), oid))

    # 2. Sampled OSM natural=tree_row polylines.
    for r_idx, row in enumerate(tree_rows):
        if len(raw_pts) >= max_trees:
            break
        pts = row.get("points") or []
        if len(pts) < 2:
            continue
        sampled = _resample_polyline_xy([(float(p[0]), float(p[1])) for p in pts], 12.0, max_points=48)
        oid = int(row.get("osm_id", r_idx))
        for p_i in range(len(sampled)):
            if len(raw_pts) >= max_trees:
                break
            px, py = float(sampled[p_i, 0]), float(sampled[p_i, 1])
            if x0 <= px <= x1 and y0 <= py <= y1:
                raw_pts.append((px, py, _pick_species(row.get("leaf_type"), oid + p_i * 7), oid + p_i))

    # 3. Jittered grid placements inside clipped natural=wood / landuse=forest polygons.
    rem = max_trees - len(raw_pts)
    if rem > 0 and forests:
        try:
            from shapely import contains_xy as _contains_xy
            from shapely.geometry import LineString as _ShpLine
            from shapely.geometry import Polygon as _ShpPoly
            from shapely.ops import unary_union as _unary_union

            keepout_parts: list[Any] = []
            for rd in roads:
                rpts = rd.get("points") or []
                if len(rpts) >= 2:
                    hw_buf = max(7.0, float(rd.get("width_m", 6.0)) * 0.5 + 4.5)
                    keepout_parts.append(_ShpLine(rpts).buffer(hw_buf, cap_style=2, quad_segs=2))
            for b in buildings:
                ring = getattr(b, "ring", None)
                if ring is not None and len(ring) >= 3:
                    keepout_parts.append(_ShpPoly(ring).buffer(3.0))
            keepout_tree = None
            if keepout_parts:
                from shapely import STRtree as _STRtree

                keepout_tree = _STRtree(keepout_parts)

            per_poly_cap = max(8, rem // max(1, min(len(forests), 16)))
            for f_idx, f_rec in enumerate(forests):
                if len(raw_pts) >= max_trees:
                    break
                ring = f_rec.get("ring") or []
                if len(ring) < 4:
                    continue
                poly = _ShpPoly(ring)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if poly.is_empty or poly.area < 200.0:
                    continue
                minx, miny, maxx, maxy = poly.bounds
                area_m2 = float(poly.area)
                eff_step = max(spacing_m, math.sqrt(area_m2 / max(1.0, float(per_poly_cap))))
                gx = np.arange(minx + eff_step * 0.4, maxx, eff_step, dtype=np.float64)
                gy = np.arange(miny + eff_step * 0.4, maxy, eff_step, dtype=np.float64)
                if len(gx) == 0 or len(gy) == 0:
                    continue
                mgx, mgy = np.meshgrid(gx, gy)
                cxs = mgx.ravel()
                cys = mgy.ravel()
                rng = np.random.default_rng(int(f_rec.get("osm_id", f_idx)) & 0xFFFFFFFF)
                jx = rng.uniform(-0.32 * eff_step, 0.32 * eff_step, size=len(cxs))
                jy = rng.uniform(-0.32 * eff_step, 0.32 * eff_step, size=len(cys))
                cxs = np.clip(cxs + jx, x0 + 2.0, x1 - 2.0)
                cys = np.clip(cys + jy, y0 + 2.0, y1 - 2.0)
                inside = _contains_xy(poly, cxs, cys)
                cand_x = cxs[inside]
                cand_y = cys[inside]
                oid = int(f_rec.get("osm_id", f_idx))
                for ci in range(len(cand_x)):
                    if len(raw_pts) >= max_trees:
                        break
                    px, py = float(cand_x[ci]), float(cand_y[ci])
                    if keepout_tree is not None:
                        from shapely.geometry import Point as _ShpPt

                        hits = keepout_tree.query(_ShpPt(px, py), predicate="intersects")
                        if len(hits) > 0:
                            continue
                    raw_pts.append((px, py, _pick_species(f_rec.get("leaf_type"), oid + ci * 13), oid + ci))
        except Exception:
            pass

    if not raw_pts:
        return []
    xs_arr = np.array([p[0] for p in raw_pts], dtype=np.float64)
    ys_arr = np.array([p[1] for p in raw_pts], dtype=np.float64)
    zs_arr = np.asarray(elevation_sampler(xs_arr, ys_arr), dtype=np.float64)

    pivots: list[dict[str, Any]] = []
    for i, (px, py, sp, seed) in enumerate(raw_pts):
        yaw = ((seed * 2654435761) & 0xFFFF) / 65535.0 * (2.0 * math.pi)
        scale = 0.85 + (((seed * 40503) & 0xFF) / 255.0) * 0.38
        pivots.append(
            {
                "type": sp,
                "pos": [round(px, 3), round(py, 3), round(float(zs_arr[i]) - 0.12, 3)],
                "yaw_rad": round(yaw, 4),
                "scale": round(scale, 3),
            }
        )
    return pivots


def _emit_box_prism(
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    tris: list[tuple[int, int, int]],
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    hx: float,
    hy: float,
) -> None:
    """Append an axis-aligned 6-face rectangular prism (skipping bottom face)."""
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    # Top
    _add_oriented_quad(positions, normals, uvs, tris, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))
    # 4 sides
    _add_oriented_quad(positions, normals, uvs, tris, (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))
    _add_oriented_quad(positions, normals, uvs, tris, (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))
    _add_oriented_quad(positions, normals, uvs, tris, (x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1))
    _add_oriented_quad(positions, normals, uvs, tris, (x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1))


def derive_roadside_streetlamps(
    roads: Sequence[dict[str, Any]],
    buildings: Sequence[Any],
    bounds: tuple[float, float, float, float],
    existing_lamps: Sequence[dict[str, Any]] = (),
    *,
    spacing_m: float = 50.0,
    building_proximity_m: float = 85.0,
    min_lamp_sep_m: float = 18.0,
    max_lamps: int = 240,
    highway_classes: frozenset[str] = STREETLAMP_HIGHWAY_CLASSES,
) -> list[dict[str, Any]]:
    """Procedurally derive roadside streetlamps along urban/village roads near buildings.

    Preserves any explicit OSM ``highway=street_lamp`` nodes inside ``bounds``, then
    deterministically places staggered left/right lamp posts at ``~spacing_m``
    intervals along ``primary``/``secondary``/``tertiary``/``residential`` roads
    within ``building_proximity_m`` of a building footprint centroid.
    """
    x0, y0, x1, y1 = bounds
    eff_spacing = max(12.0, float(spacing_m))
    eff_prox = max(10.0, float(building_proximity_m))
    eff_sep = max(1.0, float(min_lamp_sep_m))
    eff_sep_sq = eff_sep * eff_sep
    eff_prox_sq = eff_prox * eff_prox
    margin = 3.0

    # Spatial hash of building centroids for O(1) proximity queries.
    b_cells: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for b in buildings:
        cent = getattr(b, "centroid", None)
        if cent is None:
            if isinstance(b, dict) and isinstance(b.get("center_xy"), (list, tuple)):
                cent = (float(b["center_xy"][0]), float(b["center_xy"][1]))
            else:
                continue
        bx, by = float(cent[0]), float(cent[1])
        cell = (int(math.floor(bx / eff_prox)), int(math.floor(by / eff_prox)))
        b_cells.setdefault(cell, []).append((bx, by))

    def _near_building(px: float, py: float) -> bool:
        if not b_cells:
            return False
        cx = int(math.floor(px / eff_prox))
        cy = int(math.floor(py / eff_prox))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                pts = b_cells.get((cx + dx, cy + dy))
                if not pts:
                    continue
                for bx, by in pts:
                    if (bx - px) ** 2 + (by - py) ** 2 <= eff_prox_sq:
                        return True
        return False

    # Spatial hash of already-placed lamps for deduplication at intersections.
    l_cells: dict[tuple[int, int], list[tuple[float, float]]] = {}

    def _too_close(px: float, py: float) -> bool:
        cx = int(math.floor(px / eff_sep))
        cy = int(math.floor(py / eff_sep))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                pts = l_cells.get((cx + dx, cy + dy))
                if not pts:
                    continue
                for lx, ly in pts:
                    if (lx - px) ** 2 + (ly - py) ** 2 < eff_sep_sq:
                        return True
        return False

    def _register(px: float, py: float) -> None:
        cell = (int(math.floor(px / eff_sep)), int(math.floor(py / eff_sep)))
        l_cells.setdefault(cell, []).append((px, py))

    out: list[dict[str, Any]] = []
    for lp in existing_lamps:
        if len(out) >= max_lamps:
            break
        pos = lp.get("pos_xy")
        if not pos or len(pos) < 2:
            continue
        px, py = float(pos[0]), float(pos[1])
        if not (x0 + 2.0 <= px <= x1 - 2.0 and y0 + 2.0 <= py <= y1 - 2.0):
            continue
        rec = dict(lp)
        rec.setdefault("source", "osm")
        out.append(rec)
        _register(px, py)

    if not b_cells or len(out) >= max_lamps:
        return out

    eligible = [r for r in roads if str(r.get("highway", "")) in highway_classes]
    eligible.sort(
        key=lambda r: (
            _STREETLAMP_CLASS_PRIORITY.get(str(r.get("highway", "")), 9),
            int(r.get("osm_id", 0)),
            str(r.get("id", "")),
        )
    )

    # Spatial grid of ALL road segments so lamps never clip intersecting/perpendicular asphalt.
    road_cell_size = 40.0
    road_clearance_pad = 1.8
    r_seg_cells: dict[tuple[int, int], list[tuple[float, float, float, float, float]]] = {}
    for r_all in roads:
        pts_all = r_all.get("points") or []
        if len(pts_all) < 2:
            continue
        r_hw = str(r_all.get("highway", "residential"))
        other_half_w = max(_MIN_ROAD_HALF_WIDTH_M.get(r_hw, 3.0), float(r_all.get("width_m", 6.0)) * 0.5)
        pad = other_half_w + road_clearance_pad
        for (ax_r, ay_r), (bx_r, by_r) in zip(pts_all[:-1], pts_all[1:], strict=True):
            sax, say = float(ax_r), float(ay_r)
            sbx, sby = float(bx_r), float(by_r)
            if abs(sbx - sax) < 1e-6 and abs(sby - say) < 1e-6:
                continue
            seg_rec = (sax, say, sbx, sby, pad)
            gx0 = int(math.floor((min(sax, sbx) - pad) / road_cell_size))
            gx1 = int(math.floor((max(sax, sbx) + pad) / road_cell_size))
            gy0 = int(math.floor((min(say, sby) - pad) / road_cell_size))
            gy1 = int(math.floor((max(say, sby) + pad) / road_cell_size))
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    r_seg_cells.setdefault((gx, gy), []).append(seg_rec)

    def _clips_any_road(px: float, py: float) -> bool:
        segs = r_seg_cells.get((int(math.floor(px / road_cell_size)), int(math.floor(py / road_cell_size))))
        if not segs:
            return False
        for sax, say, sbx, sby, pad in segs:
            dx = sbx - sax
            dy = sby - say
            denom = dx * dx + dy * dy
            if denom <= 1e-12:
                dist_sq = (px - sax) ** 2 + (py - say) ** 2
            else:
                t = ((px - sax) * dx + (py - say) * dy) / denom
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                proj_x = sax + t * dx
                proj_y = say + t * dy
                dist_sq = (px - proj_x) ** 2 + (py - proj_y) ** 2
            if dist_sq < pad * pad:
                return True
        return False

    bldg_clear_sq = 1.5 * 1.5

    def _hits_building(px: float, py: float) -> bool:
        if not b_cells:
            return False
        cx = int(math.floor(px / eff_prox))
        cy = int(math.floor(py / eff_prox))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                pts = b_cells.get((cx + dx, cy + dy))
                if not pts:
                    continue
                for bx, by in pts:
                    if (bx - px) ** 2 + (by - py) ** 2 < bldg_clear_sq:
                        return True
        return False

    proc_idx = 0
    for rd in eligible:
        if len(out) >= max_lamps:
            break
        rpts = rd.get("points") or []
        if len(rpts) < 2:
            continue
        hw_kind = str(rd.get("highway", "residential"))
        half_w = max(_MIN_ROAD_HALF_WIDTH_M.get(hw_kind, 3.0), float(rd.get("width_m", 6.0)) * 0.5)
        offset = half_w + 2.5

        dist_accum = eff_spacing * 0.5
        lamp_ordinal = 0
        for (ax_r, ay_r), (bx_r, by_r) in zip(rpts[:-1], rpts[1:], strict=True):
            ax, ay = float(ax_r), float(ay_r)
            bx, by = float(bx_r), float(by_r)
            seg_len = math.hypot(bx - ax, by - ay)
            if seg_len < 1e-3:
                continue
            tx, ty = (bx - ax) / seg_len, (by - ay) / seg_len
            nx, ny = -ty, tx
            cursor = 0.0
            while cursor + dist_accum <= seg_len:
                if len(out) >= max_lamps:
                    break
                cursor += dist_accum
                dist_accum = eff_spacing
                cx = ax + tx * cursor
                cy = ay + ty * cursor
                side = 1.0 if (lamp_ordinal % 2 == 0) else -1.0
                lamp_ordinal += 1
                lx = cx + nx * offset * side
                ly = cy + ny * offset * side
                if not (x0 + margin <= lx <= x1 - margin and y0 + margin <= ly <= y1 - margin):
                    continue
                if not _near_building(cx, cy):
                    continue
                if _clips_any_road(lx, ly):
                    continue
                if _hits_building(lx, ly):
                    continue
                if _too_close(lx, ly):
                    continue
                arm_x = -nx * side
                arm_y = -ny * side
                out.append(
                    {
                        "id": f"proc_lamp_{proc_idx}",
                        "pos_xy": [round(lx, 3), round(ly, 3)],
                        "arm_xy": [round(arm_x, 4), round(arm_y, 4)],
                        "highway": hw_kind,
                        "source": "procedural",
                    }
                )
                _register(lx, ly)
                proc_idx += 1
            if len(out) >= max_lamps:
                break
            dist_accum -= max(0.0, seg_len - cursor)

    return out


def _emit_sector_props_chunk(
    *,
    slot: str,
    sector_dir: Path,
    cache_root: Path,
    bounds: tuple[float, float, float, float],
    base_z: float,
    azs: Sequence[dict[str, Any]],
    streetlamps: Sequence[dict[str, Any]],
    roads: Sequence[dict[str, Any]],
    elevation_sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
    max_lamps: int = 240,
) -> list[dict[str, Any]]:
    """Emit a single lightweight COLLADA chunk for AZS fuel canopies and roadside streetlamps."""
    x0, y0, x1, y1 = bounds
    lamp_pts: list[tuple[float, float, float, float]] = []
    for lp in streetlamps:
        if len(lamp_pts) >= max_lamps:
            break
        px, py = float(lp["pos_xy"][0]), float(lp["pos_xy"][1])
        if x0 + 2.0 <= px <= x1 - 2.0 and y0 + 2.0 <= py <= y1 - 2.0:
            arm = lp.get("arm_xy")
            if isinstance(arm, (list, tuple)) and len(arm) >= 2:
                ax, ay = float(arm[0]), float(arm[1])
                al = math.hypot(ax, ay)
                ax, ay = (ax / al, ay / al) if al > 1e-6 else (1.0, 0.0)
            else:
                ax, ay = 1.0, 0.0
            lamp_pts.append((px, py, ax, ay))

    # Synthesize sparse roadside lamp posts along major roads only if caller passed almost no lamps.
    if len(lamp_pts) < 12:
        major = [r for r in roads if r.get("highway") in ("motorway", "trunk", "primary", "secondary")]
        for rd in major:
            if len(lamp_pts) >= max_lamps:
                break
            rpts = rd.get("points") or []
            if len(rpts) < 2:
                continue
            hw = max(4.2, float(rd.get("width_m", 7.0)) * 0.5)
            arr = _resample_polyline_xy([(float(p[0]), float(p[1])) for p in rpts], 50.0, max_points=24)
            for idx in range(len(arr) - 1):
                if len(lamp_pts) >= max_lamps:
                    break
                dx = float(arr[idx + 1, 0] - arr[idx, 0])
                dy = float(arr[idx + 1, 1] - arr[idx, 1])
                ln = math.hypot(dx, dy)
                if ln < 20.0:
                    continue
                nx, ny = -dy / ln, dx / ln
                side = 1.0 if (idx % 2 == 0) else -1.0
                off = hw + 2.2
                lx = float(arr[idx, 0]) + nx * off * side
                ly = float(arr[idx, 1]) + ny * off * side
                if x0 + 3.0 <= lx <= x1 - 3.0 and y0 + 3.0 <= ly <= y1 - 3.0:
                    lamp_pts.append((lx, ly, -nx * side, -ny * side))

    if not azs and not lamp_pts:
        return []

    ox, oy = x0, y0
    pos: list[tuple[float, float, float]] = []
    nrm: list[tuple[float, float, float]] = []
    uv: list[tuple[float, float]] = []
    mat_tris: dict[str, list[tuple[int, int, int]]] = {}

    # 1. AZS canopies (4 columns, roof deck, bright fascia accent band, 2 fuel islands).
    if azs:
        azs_xy = np.array([[float(a["pos_xy"][0]), float(a["pos_xy"][1])] for a in azs], dtype=np.float64)
        azs_z = np.asarray(elevation_sampler(azs_xy[:, 0], azs_xy[:, 1]), dtype=np.float64)
        canopy_tris = mat_tris.setdefault("bld_azs_canopy", [])
        accent_tris = mat_tris.setdefault("bld_azs_accent", [])
        glow_tris = mat_tris.setdefault("bld_lamp_glow", [])
        for i in range(len(azs)):
            cx = float(azs_xy[i, 0]) - ox
            cy = float(azs_xy[i, 1]) - oy
            gz = float(azs_z[i]) - float(base_z) - 0.15
            # 4 corner steel support columns
            for dx in (-4.8, 4.8):
                for dy in (-2.8, 2.8):
                    _emit_box_prism(pos, nrm, uv, canopy_tris, cx + dx, cy + dy, gz, gz + 5.1, 0.24, 0.24)
            # Roof canopy deck + accent fascia band + warm underside light strip
            _emit_box_prism(pos, nrm, uv, canopy_tris, cx, cy, gz + 5.1, gz + 5.75, 6.8, 4.2)
            _emit_box_prism(pos, nrm, uv, accent_tris, cx, cy, gz + 5.35, gz + 5.90, 6.95, 4.35)
            _emit_box_prism(pos, nrm, uv, glow_tris, cx, cy, gz + 5.02, gz + 5.12, 4.8, 0.45)
            # 2 pump islands
            for dy in (-1.3, 1.3):
                _emit_box_prism(pos, nrm, uv, canopy_tris, cx, cy + dy, gz, gz + 1.6, 1.8, 0.42)

    # 2. Roadside streetlamp posts (pole + overhanging arm + warm emissive luminaire).
    if lamp_pts:
        l_xy = np.array([[lp[0], lp[1]] for lp in lamp_pts], dtype=np.float64)
        l_z = np.asarray(elevation_sampler(l_xy[:, 0], l_xy[:, 1]), dtype=np.float64)
        pole_tris = mat_tris.setdefault("bld_lamp_pole", [])
        glow_tris = mat_tris.setdefault("bld_lamp_glow", [])
        for i, (px, py, ax, ay) in enumerate(lamp_pts):
            lx = px - ox
            ly = py - oy
            gz = float(l_z[i]) - float(base_z) - 0.15
            _emit_box_prism(pos, nrm, uv, pole_tris, lx, ly, gz, gz + 7.2, 0.11, 0.11)
            head_x = lx + ax * 1.15
            head_y = ly + ay * 1.15
            _emit_box_prism(pos, nrm, uv, pole_tris, lx + ax * 0.58, ly + ay * 0.58, gz + 7.05, gz + 7.22, max(0.10, abs(ax) * 0.62), max(0.10, abs(ay) * 0.62))
            _emit_box_prism(pos, nrm, uv, glow_tris, head_x, head_y, gz + 6.92, gz + 7.08, 0.24, 0.24)

    mat_tris = {m: ts for m, ts in mat_tris.items() if ts}
    if not mat_tris:
        return []

    props_dir = sector_dir / "props"
    props_dir.mkdir(parents=True, exist_ok=True)
    chunk_id = f"{slot}_props_c0"
    dae_path = props_dir / "props_c0.dae"
    _write_collada_mesh_with_detail_hierarchy(
        dae_path,
        shape_name=chunk_id,
        positions=np.asarray(pos, dtype=np.float64),
        normals=np.asarray(nrm, dtype=np.float64),
        uvs=np.asarray(uv, dtype=np.float64),
        material_triangles=mat_tris,
        detail_size_px=150,
        nulldetail_px=4,
    )
    return [
        {
            "id": chunk_id,
            "slot": slot,
            "path": dae_path.relative_to(cache_root).as_posix(),
            "bounds": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)],
            "origin": [round(ox, 4), round(oy, 4), round(float(base_z), 4)],
            "azs_count": len(azs),
            "lamp_count": len(lamp_pts),
            "vertex_count": len(pos),
            "triangle_count": sum(len(ts) for ts in mat_tris.values()),
            "materials": sorted(mat_tris),
        }
    ]


def _emit_level_forest(
    out_dir: Path,
    level_id: str,
    stream_cache: Path,
    slot_keys: Sequence[str],
    tree: SceneTree,
    center_xy: tuple[float, float],
    base_z: float,
) -> dict[str, Any]:
    """Emit BeamNG ``.forest4.json``, ``managedItemData.json`` and stock ``.link`` pointers for sector trees."""
    from ivanovo2beam.vegetation.forest import (
        build_forest_materials_json,
        build_managed_item_data_json,
        discover_beamng_dir,
        prepare_linked_species,
    )

    by_species: dict[str, list[dict[str, Any]]] = {}
    total_trees = 0
    for sk in slot_keys:
        fp = stream_cache / sk / "forest_pivots.json"
        if not fp.is_file():
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        for pv in data.get("pivots", []):
            sp = str(pv.get("type", "tree_aspen_forest_a"))
            pos = pv.get("pos") or [0.0, 0.0, 0.0]
            yaw = float(pv.get("yaw_rad", 0.0))
            sc = float(pv.get("scale", 1.0))
            c, s = math.cos(yaw), math.sin(yaw)
            by_species.setdefault(sp, []).append(
                {
                    "ctxid": 0,
                    "pos": [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)],
                    "rotationMatrix": [round(c, 5), round(-s, 5), 0.0, round(s, 5), round(c, 5), 0.0, 0.0, 0.0, 1.0],
                    "scale": round(sc, 3),
                    "type": sp,
                }
            )
            total_trees += 1

    if total_trees == 0:
        return {"total_trees": 0, "species_count": 0, "linked_species": 0}

    art_forest_dir = out_dir / "art" / "forest"
    forest_dir = out_dir / "forest"
    art_forest_dir.mkdir(parents=True, exist_ok=True)
    forest_dir.mkdir(parents=True, exist_ok=True)

    bng_dir = discover_beamng_dir()
    linked_extra, _, _ = prepare_linked_species(level_id, out_dir, bng_dir)
    mid_doc = build_managed_item_data_json(extra_species=linked_extra or None)
    mats_doc = build_forest_materials_json(season="summer")
    (art_forest_dir / "managedItemData.json").write_text(json.dumps(mid_doc, indent=2), encoding="utf-8")
    (art_forest_dir / "main.materials.json").write_text(json.dumps(mats_doc, indent=2), encoding="utf-8")

    for sp_key, items in sorted(by_species.items()):
        lines = [json.dumps(item, separators=(",", ":"), ensure_ascii=False) for item in items]
        (forest_dir / f"{sp_key}.forest4.json").write_text("\n".join(lines) + "\n", encoding="utf-8")

    veg_grp = ("level_objects", "vegetation")
    tree.add_group(veg_grp)
    tree.add_object(
        veg_grp,
        {
            "class": "Forest",
            "name": "theForest",
            "persistentId": stable_uuid(level_id, "forest", "theForest"),
            "__parent": "vegetation",
            "lodReflectScalar": 0.0,
        },
    )
    tree.add_object(
        veg_grp,
        {
            "class": "ForestWindEmitter",
            "name": "windEmitter",
            "persistentId": stable_uuid(level_id, "forest", "windEmitter"),
            "__parent": "vegetation",
            "position": [round(center_xy[0], 2), round(center_xy[1], 2), round(base_z + 60.0, 2)],
            "strength": 0.15,
            "gustYawFrequency": 0.1,
        },
    )
    return {"total_trees": total_trees, "species_count": len(by_species), "linked_species": len(linked_extra)}


def _emit_level_license_plates(out_dir: Path, level_id: str) -> list[str]:
    """Emit Ivanovo 37-region plate templates under both ``rusng_37/`` and ``<level_id>/``."""
    from ivanovo2beam.urban.living_world import LivingWorldConfig, build_license_plate_template

    tpl = json.dumps(build_license_plate_template(LivingWorldConfig(enabled=True)), indent=2) + "\n"
    written: list[str] = []
    for folder in dict.fromkeys(("rusng_37", level_id)):
        dst = out_dir / "vehicles" / "common" / "licenseplates" / folder / "licensePlate-default.sktemplate.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(tpl, encoding="utf-8")
        written.append(str(dst))
    return written


def compute_stratified_oblast_budget(
    sector_sizes: Sequence[dict[str, Any]],
    full_oblast_sector_count: int,
    *,
    tier_slots: dict[str, str] | None = None,
    urban_share: float = 0.03,
    suburban_share: float = 0.12,
    rural_share: float = 0.85,
    free_gib: float | None = None,
    min_free_gib: float = DEFAULT_MIN_FREE_DISK_GIB,
) -> dict[str, Any]:
    """Project full Ivanovo Oblast disk usage using stratified urban/suburban/rural weights."""
    by_slot = {str(s["slot"]): float(s["total_bytes"]) for s in sector_sizes if "slot" in s and "total_bytes" in s}
    mapping = tier_slots or {
        "urban": "sector_x0000_y0000",
        "suburban": "sector_x0001_y0000",
        "rural": "sector_x0003_y0000",
    }
    raw_avg_bytes = (sum(by_slot.values()) / len(by_slot)) if by_slot else 0.0
    raw_linear_gib = round((raw_avg_bytes * max(0, int(full_oblast_sector_count))) / (1024**3), 2)

    shares = {"urban": float(urban_share), "suburban": float(suburban_share), "rural": float(rural_share)}
    share_sum = sum(shares.values())
    if share_sum <= 0.0:
        raise ValueError("stratified share weights must sum to a positive value")
    norm_shares = {k: v / share_sum for k, v in shares.items()}

    measured_bytes: dict[str, float] = {}
    measured_mib: dict[str, float] = {}
    available_weight = 0.0
    weighted_sum = 0.0
    for tier, slot_name in mapping.items():
        if slot_name in by_slot:
            bval = by_slot[slot_name]
            measured_bytes[tier] = bval
            measured_mib[tier] = round(bval / (1024**2), 3)
            w = norm_shares.get(tier, 0.0)
            available_weight += w
            weighted_sum += w * bval

    weighted_avg_bytes = (weighted_sum / available_weight) if available_weight > 0.0 else raw_avg_bytes
    stratified_gib = round((weighted_avg_bytes * max(0, int(full_oblast_sector_count))) / (1024**3), 2)
    fits_strat = (stratified_gib + float(min_free_gib) <= float(free_gib)) if free_gib is not None else None
    fits_raw = (raw_linear_gib + float(min_free_gib) <= float(free_gib)) if free_gib is not None else None
    return {
        "tier_slots": dict(mapping),
        "tier_shares": {k: round(v, 4) for k, v in norm_shares.items()},
        "tier_measured_mib": measured_mib,
        "complete_tiers": all(t in measured_bytes for t in ("urban", "suburban", "rural")),
        "full_oblast_sector_count": int(full_oblast_sector_count),
        "raw_avg_sector_mib": round(raw_avg_bytes / (1024**2), 3),
        "raw_linear_projected_gib": raw_linear_gib,
        "stratified_avg_sector_mib": round(weighted_avg_bytes / (1024**2), 3),
        "stratified_projected_gib": stratified_gib,
        "free_gib": free_gib,
        "min_free_gib": float(min_free_gib),
        "fits_drive_stratified": fits_strat,
        "fits_drive_raw_linear": fits_raw,
    }


def _pick_real_seam_spawn_info(
    sector_a_dir: Path,
    sector_b_dir: Path,
    meta_a: dict[str, Any],
    base_z: float,
) -> dict[str, Any]:
    """Choose the widest straight OSM road segment centerline inside sector A for safe QA spawn."""
    x0, y0, x1, y1 = (float(v) for v in meta_a["bounds"])
    seam_x = x1
    mid_y = 0.5 * (y0 + y1)
    hw_rank = {
        "motorway": 0,
        "trunk": 1,
        "primary": 2,
        "secondary": 3,
        "tertiary": 4,
        "unclassified": 5,
        "residential": 6,
        "living_street": 7,
        "service": 8,
    }
    nav_a = json.loads((sector_a_dir / "navgraph.json").read_text(encoding="utf-8")).get("nodes", {})

    def _interp_z(px: float, py: float) -> float:
        if not nav_a:
            return float(base_z) + 45.0
        best_d2 = float("inf")
        best_z = float(base_z) + 45.0
        for nd in nav_a.values():
            np_pos = nd.get("pos") or [px, py, best_z]
            d2 = (float(np_pos[0]) - px) ** 2 + (float(np_pos[1]) - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_z = float(np_pos[2])
        return best_z

    roads_fp = sector_a_dir / "roads.json"
    if roads_fp.is_file():
        roads = json.loads(roads_fp.read_text(encoding="utf-8")).get("roads", [])
        candidates: list[tuple[tuple[float, ...], dict[str, Any]]] = []
        margin = 60.0
        for road in roads:
            pts = road.get("points") or []
            if len(pts) < 2:
                continue
            hw = str(road.get("highway", "road"))
            width = max(float(road.get("width_m", 6.0)), _MIN_ROAD_HALF_WIDTH_M.get(hw, 3.0) * 2.0)
            rank = hw_rank.get(hw, 9)
            for idx in range(len(pts) - 1):
                ax, ay = float(pts[idx][0]), float(pts[idx][1])
                bx, by = float(pts[idx + 1][0]), float(pts[idx + 1][1])
                seg_len = math.hypot(bx - ax, by - ay)
                if seg_len < 30.0:
                    continue
                mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
                if not (x0 + margin <= mx <= x1 - margin and y0 + margin <= my <= y1 - margin):
                    continue
                # Orient segment tangent forward toward +X (east seam) when mostly horizontal.
                dx, dy = bx - ax, by - ay
                if dx < 0.0:
                    dx, dy = -dx, -dy
                ux, uy = dx / seg_len, dy / seg_len
                # Prefer wide, major-class, long straight segments oriented roughly eastbound.
                score = (
                    -float(min(rank, 6)),
                    round(width, 1),
                    min(seg_len, 260.0),
                    ux * 40.0,
                )
                # Keep QA waypoint strictly on the straight road centerline away from intersections.
                wp_dist = min(seg_len * 0.40, 85.0)
                wz = _interp_z(mx, my) + max(0.18, float(meta_a.get("road_z_offset_m", 0.04)) + 0.14) + 0.30
                heading = math.atan2(uy, ux) + 0.5 * math.pi
                candidates.append(
                    (
                        score,
                        {
                            "spawn": [round(mx, 3), round(my, 3), round(wz, 3)],
                            "heading_rad": round(heading, 6),
                            "tangent_xy": [round(ux, 6), round(uy, 6)],
                            "road_id": str(road.get("id", "")),
                            "highway": hw,
                            "width_m": round(width, 2),
                            "segment_len_m": round(seg_len, 2),
                            "waypoint_xy": [round(mx + ux * wp_dist, 3), round(my + uy * wp_dist, 3)],
                            "drive_distance_m": round(wp_dist, 2),
                        },
                    )
                )
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            return candidates[0][1]

    nav_b = json.loads((sector_b_dir / "navgraph.json").read_text(encoding="utf-8")).get("nodes", {}) if (sector_b_dir / "navgraph.json").is_file() else {}
    shared = sorted(set(nav_a) & set(nav_b))
    if shared:
        best_seam = min(
            shared,
            key=lambda nid: (
                hw_rank.get(str(nav_a[nid].get("highway", "")), 9),
                abs(float(nav_a[nid]["pos"][1]) - mid_y),
            ),
        )
        sx, sy, sz = (float(v) for v in nav_a[best_seam]["pos"])
        return {
            "spawn": [round(sx - 40.0, 3), round(sy, 3), round(sz + 0.45, 3)],
            "heading_rad": round(0.5 * math.pi, 6),
            "tangent_xy": [1.0, 0.0],
            "road_id": best_seam,
            "highway": str(nav_a[best_seam].get("highway", "road")),
            "width_m": round(float(nav_a[best_seam].get("radius", 4.5)) * 2.0, 2),
            "segment_len_m": 40.0,
            "waypoint_xy": [round(sx, 3), round(sy, 3)],
            "drive_distance_m": 40.0,
        }
    return {
        "spawn": [round(seam_x - 250.0, 3), round(mid_y, 3), round(float(base_z) + 45.0, 3)],
        "heading_rad": round(0.5 * math.pi, 6),
        "tangent_xy": [1.0, 0.0],
        "road_id": "",
        "highway": "road",
        "width_m": 9.0,
        "segment_len_m": 100.0,
        "waypoint_xy": [round(seam_x - 160.0, 3), round(mid_y, 3)],
        "drive_distance_m": 90.0,
    }


def _pick_real_seam_spawn(
    sector_a_dir: Path,
    sector_b_dir: Path,
    meta_a: dict[str, Any],
    base_z: float,
) -> tuple[float, float, float, float]:
    """Return ``(x, y, z, heading_rad)`` centered on the widest straight road segment."""
    info = _pick_real_seam_spawn_info(sector_a_dir, sector_b_dir, meta_a, base_z)
    sx, sy, sz = (float(v) for v in info["spawn"])
    return (sx, sy, sz, float(info["heading_rad"]))


def _generate_multi_sector_lua_streamer(
    *,
    level_id: str,
    sector_size_m: float,
    grid_size: int,
    base_z: float,
    max_height: float,
    rebase_threshold_m: float,
    snap_grid_m: float,
    origin_sector: str,
    active_radius: int = 1,
    max_commits_per_frame: int = 1,
    night_extension_stem: str = "",
) -> str:
    """Generate a multi-sector ``rusngStreamProto.lua`` extension with a 3x3 sliding window."""
    cache_root = f"/levels/{level_id}/streamCache"
    radius = max(1, int(active_radius))
    max_commits = max(1, int(max_commits_per_frame))
    return f"""-- Generated by RusNG Oblast multi-sector streaming builder (BeamNG.drive 0.41).
-- Extension module: rusngStreamProto (activeRadius={radius}, 3x3 sliding window).
local M = {{}}

local state = {{
  levelId = "{level_id}",
  terrainName = "theTerrain",
  cacheRoot = "{cache_root}",
  streamMode = "multi_sector",
  sectorSizeM = {sector_size_m:.4f},
  gridSize = {grid_size},
  baseZ = {base_z:.4f},
  maxHeight = {max_height:.4f},
  rebaseThresholdM = {rebase_threshold_m:.4f},
  snapGridM = {snap_grid_m:.4f},
  activeRadius = {radius},
  maxCommitsPerFrame = {max_commits},
  anchorX = 0.0,
  anchorY = 0.0,
  anchorZ = 0.0,
  epoch = 0,
  activeSector = "{origin_sector}",
  autoStream = true,
  sectorIndex = {{}},
  loadedSectors = {{}},
  chunkHandles = {{}},
  commitQueue = {{}},
  queuedSet = {{}},
  chunksSpawned = 0,
  chunksEvicted = 0,
  loadingScreenTriggers = 0,
  loadingGuardInstalled = false,
  origLoadingFn = nil,
  swapCount = 0,
  rebaseCount = 0,
  rebaseCooldownS = 0.0,
  pendingRebaseCheck = nil,
  worstCommitMs = 0.0,
  steadyWorstCommitMs = 0.0,
  warmupCommitMaxMs = 0.0,
  lastCommitMs = 0.0,
  commitCount = 0,
  seenChunkIds = {{}},
  navLoadedKey = nil,
  activeNavSectors = {{}},
  nightExtensionStem = "{night_extension_stem}",
  lastReport = {{}},
  errors = {{}},
}}

local function makeTimer()
  if hptimer then
    local hp = hptimer()
    return {{ stopMs = function() return hp:stop() end }}
  end
  local start = os.clock()
  return {{ stopMs = function() return (os.clock() - start) * 1000.0 end }}
end

local function recordError(tag, msg)
  state.errors[#state.errors + 1] = tostring(tag) .. ": " .. tostring(msg)
  if log then
    log("E", "rusngStreamProto", tostring(tag) .. ": " .. tostring(msg))
  end
end

local function safeReadJson(path)
  if not jsonReadFile then return nil, "jsonReadFile unavailable" end
  local ok, res = pcall(jsonReadFile, path)
  if not ok or not res then return nil, "failed reading " .. tostring(path) end
  return res, nil
end

local function getTerrainBlock()
  if core_terrain and core_terrain.getTerrain then
    local tb = core_terrain.getTerrain()
    if tb then return tb end
  end
  if scenetree and scenetree.findObject then
    return scenetree.findObject(state.terrainName)
  end
  return nil
end

local function getPlayerVeh()
  if be and be.getPlayerVehicle then
    return be:getPlayerVehicle(0)
  end
  return nil
end

local function getAllVehicles()
  local out = {{}}
  if not be or not be.getObjectCount then return out end
  local count = be:getObjectCount()
  for i = 0, count - 1 do
    local veh = be:getObject(i)
    if veh then out[#out + 1] = veh end
  end
  return out
end

local function installLoadingScreenGuard()
  if state.loadingGuardInstalled then return true end
  if not core_gamestate or not core_gamestate.requestEnterLoadingScreen then
    return false
  end
  state.origLoadingFn = core_gamestate.requestEnterLoadingScreen
  core_gamestate.requestEnterLoadingScreen = function(tagName, func)
    state.loadingScreenTriggers = state.loadingScreenTriggers + 1
    recordError("loadingScreen", "unexpected requestEnterLoadingScreen: " .. tostring(tagName))
    return state.origLoadingFn(tagName, func)
  end
  state.loadingGuardInstalled = true
  return true
end

local function sectorCoordsKey(ix, iy)
  return tostring(ix) .. "," .. tostring(iy)
end

local function worldToSectorCoords(wx, wy)
  local ix = math.floor(wx / state.sectorSizeM)
  local iy = math.floor(wy / state.sectorSizeM)
  return ix, iy
end

local function loadManifest()
  local manifest, err = safeReadJson(state.cacheRoot .. "/sector_manifest.json")
  if err or not manifest or type(manifest.sectors) ~= "table" then
    recordError("manifest", err or "missing sectors table")
    return false
  end
  state.sectorIndex = {{}}
  for slot, info in pairs(manifest.sectors) do
    if type(info) == "table" and info.ix ~= nil and info.iy ~= nil then
      state.sectorIndex[sectorCoordsKey(tonumber(info.ix), tonumber(info.iy))] = slot
    end
  end
  if manifest.active_radius ~= nil then
    state.activeRadius = math.max(1, tonumber(manifest.active_radius) or state.activeRadius)
  end
  return true
end

local function countManagedChunks()
  local n = 0
  for _, _ in pairs(state.chunkHandles) do n = n + 1 end
  return n
end

local function findOrCreateGroup(name)
  if not scenetree then return nil end
  local grp = scenetree.findObject and scenetree.findObject(name)
  if grp then return grp end
  if createObject then
    local ok, obj = pcall(createObject, "SimGroup")
    if ok and obj then
      obj:registerObject(name)
      local root = scenetree.findObject("level_objects") or scenetree.findObject("MissionGroup")
      if root and root.addObject then root:addObject(obj) end
      return obj
    end
  end
  return nil
end

local function loadSectorCatalog(slot)
  local meta, err = safeReadJson(state.cacheRoot .. "/" .. slot .. "/sector_meta.json")
  if err or not meta then return nil end
  local entries = {{}}
  local function pushList(list, kind, colType, groupName)
    if type(list) ~= "table" then return end
    for _, item in ipairs(list) do
      if type(item) == "table" and item.id and item.path and item.origin then
        entries[#entries + 1] = {{
          id = item.id,
          slot = slot,
          kind = kind,
          path = item.path,
          origin = item.origin,
          col = item.col,
          row = item.row,
          colType = colType,
          groupName = groupName,
        }}
      end
    end
  end
  pushList(meta.road_ribbons, "road", "Collision Mesh", "stream_ground")
  pushList(meta.ground_tiles, "ground", "Collision Mesh", "stream_ground")
  pushList(meta.building_chunks, "building", "Collision Mesh", "stream_buildings")
  pushList(meta.prop_chunks, "prop", "None", "stream_props")
  return entries
end

local function spawnChunk(entry)
  if state.chunkHandles[entry.id] then return false end
  if not createObject then return false end
  local ok, obj = pcall(createObject, "TSStatic")
  if not ok or not obj then return false end
  obj:setField("shapeName", 0, state.cacheRoot .. "/" .. entry.path)
  obj:setField("collisionType", 0, entry.colType or "Collision Mesh")
  obj:setField("decalType", 0, "None")
  if entry.kind == "building" then
    obj:setField("useInstanceRenderData", 0, "1")
    obj:setField("instanceColor", 0, "0 0 0 1")
    obj:setField("rusngNightTint", 0, "1.0000 0.9000 0.7200")
    obj:setField("rusngNightRole", 0, "residential")
    obj:setField("rusngNightGroup", 0, tostring((tonumber(entry.col or 0) + tonumber(entry.row or 0)) % 6))
  end
  local lx = tonumber(entry.origin[1]) - state.anchorX
  local ly = tonumber(entry.origin[2]) - state.anchorY
  local lz = tonumber(entry.origin[3]) - state.anchorZ
  obj:setPosition(vec3(lx, ly, lz))
  obj:registerObject("rusngChunk_" .. entry.id)
  local grp = findOrCreateGroup(entry.groupName or "stream_ground")
  if grp and grp.addObject then grp:addObject(obj) end
  state.chunkHandles[entry.id] = {{ obj = obj, slot = entry.slot, kind = entry.kind }}
  state.chunksSpawned = state.chunksSpawned + 1
  if entry.kind == "building" and state.nightExtensionStem ~= "" and extensions then
    local nExt = extensions[state.nightExtensionStem]
    if nExt and nExt.load then
      pcall(nExt.load)
    end
  end
  return true
end

local function deleteChunk(cid)
  local rec = state.chunkHandles[cid]
  if not rec then return false end
  if rec.obj and rec.obj.delete then
    pcall(function() rec.obj:delete() end)
  end
  state.chunkHandles[cid] = nil
  state.chunksEvicted = state.chunksEvicted + 1
  return true
end

local function adoptInitialChunks()
  if not scenetree or not scenetree.findClassObjects then return 0 end
  local ok, names = pcall(scenetree.findClassObjects, "TSStatic")
  if not ok or type(names) ~= "table" then return 0 end
  local adopted = 0
  for _, name in ipairs(names) do
    local sName = tostring(name)
    if string.sub(sName, 1, 11) == "rusngGround" or string.sub(sName, 1, 9) == "rusngRoad" or string.sub(sName, 1, 9) == "rusngBldg" or string.sub(sName, 1, 10) == "rusngProps" then
      local obj = scenetree.findObject(sName)
      if obj then
        local slot = string.match(sName, "(sector_x[%-%d]+_y[%-%d]+)") or state.activeSector
        state.chunkHandles[sName] = {{ obj = obj, slot = slot, kind = "adopted" }}
        state.loadedSectors[slot] = true
        adopted = adopted + 1
      end
    end
  end
  return adopted
end

local function enqueueCommit(op, payload, prio)
  local key = op .. ":" .. tostring(type(payload) == "table" and payload.id or payload)
  if state.queuedSet[key] then return false end
  state.queuedSet[key] = true
  state.commitQueue[#state.commitQueue + 1] = {{ op = op, payload = payload, prio = prio or 50.0, key = key }}
  return true
end

local function processCommitQueue()
  local processed = 0
  if #state.commitQueue == 0 then return 0 end
  table.sort(state.commitQueue, function(a, b) return a.prio < b.prio end)
  while processed < state.maxCommitsPerFrame and #state.commitQueue > 0 do
    local task = table.remove(state.commitQueue, 1)
    state.queuedSet[task.key] = nil
    local t0 = makeTimer()
    local isWarmup = false
    if task.op == "spawn" then
      isWarmup = not state.seenChunkIds[task.payload.id]
      state.seenChunkIds[task.payload.id] = true
      spawnChunk(task.payload)
    elseif task.op == "delete" then
      deleteChunk(task.payload)
    end
    local ms = t0:stopMs()
    state.lastCommitMs = ms
    state.commitCount = state.commitCount + 1
    if ms > state.worstCommitMs then state.worstCommitMs = ms end
    if isWarmup then
      if ms > state.warmupCommitMaxMs then state.warmupCommitMaxMs = ms end
    else
      if ms > state.steadyWorstCommitMs then state.steadyWorstCommitMs = ms end
    end
    processed = processed + 1
  end
  return processed
end

local function prefetchSectorChunks(slot)
  local entries = loadSectorCatalog(slot)
  if not entries then return 0 end
  local spawned = 0
  for _, entry in ipairs(entries) do
    if spawnChunk(entry) then spawned = spawned + 1 end
  end
  if spawned > 0 and be and be.reloadStaticCollision then
    pcall(function() be:reloadStaticCollision() end)
  end
  state.loadedSectors[slot] = true
  return spawned
end

local function clearSectorChunks(slot)
  local removed = 0
  local toDel = {{}}
  for cid, rec in pairs(state.chunkHandles) do
    if rec.slot == slot then toDel[#toDel + 1] = cid end
  end
  for _, cid in ipairs(toDel) do
    if deleteChunk(cid) then removed = removed + 1 end
  end
  state.loadedSectors[slot] = nil
  return removed
end

local function enqueueSectorSwap(loadSlot, unloadSlot)
  local qd, qs = 0, 0
  if unloadSlot then
    for cid, rec in pairs(state.chunkHandles) do
      if rec.slot == unloadSlot then
        if enqueueCommit("delete", cid, 100.0 + qd) then qd = qd + 1 end
      end
    end
    state.loadedSectors[unloadSlot] = nil
  end
  if loadSlot then
    local entries = loadSectorCatalog(loadSlot)
    if entries then
      for idx, entry in ipairs(entries) do
        if not state.chunkHandles[entry.id] then
          local prio = entry.kind == "road" and idx or (50.0 + idx)
          if enqueueCommit("spawn", entry, prio) then qs = qs + 1 end
        end
      end
      state.loadedSectors[loadSlot] = true
    end
  end
  return {{ queuedSpawns = qs, queuedDeletes = qd, queueDepth = #state.commitQueue }}
end

local function drainCommitQueueOne()
  local prev = state.maxCommitsPerFrame
  state.maxCommitsPerFrame = 1
  local processed = processCommitQueue()
  state.maxCommitsPerFrame = prev
  return {{
    processed = processed,
    remaining = #state.commitQueue,
    commitMs = state.lastCommitMs,
    worstCommitMs = state.worstCommitMs,
    steadyWorstCommitMs = state.steadyWorstCommitMs,
    warmupCommitMaxMs = state.warmupCommitMaxMs,
  }}
end

local function isCommitQueueEmpty()
  return #state.commitQueue == 0
end

local function resetPerfMetrics()
  state.worstCommitMs = 0.0
  state.steadyWorstCommitMs = 0.0
  state.lastCommitMs = 0.0
  state.commitCount = 0
  return true
end

local function swapChunkSector(loadSlot, unloadSlot)
  local t0 = makeTimer()
  local removed = unloadSlot and clearSectorChunks(unloadSlot) or 0
  local spawned = loadSlot and prefetchSectorChunks(loadSlot) or 0
  state.swapCount = state.swapCount + 1
  return {{ chunkSwapMs = t0:stopMs(), removed = removed, spawned = spawned, managedChunks = countManagedChunks() }}
end

local function updateNavgraphWindow(sectorKeys)
  if not map or not map.reset then return {{ ok = false, error = "map.reset unavailable" }} end
  local keys = sectorKeys or {{}}
  local merged = {{}}
  local sectorsById = {{}}
  local nodeCount = 0
  for _, sk in ipairs(keys) do
    local nav, err = safeReadJson(state.cacheRoot .. "/" .. sk .. "/navgraph.json")
    if nav and type(nav.nodes) == "table" then
      for nid, nd in pairs(nav.nodes) do
        local p = nd.pos
        if type(p) == "table" and p[1] ~= nil and p[2] ~= nil and p[3] ~= nil then
          local cur = merged[nid]
          if not cur then
            cur = {{
              pos = vec3(p[1] - state.anchorX, p[2] - state.anchorY, p[3] - state.anchorZ),
              radius = nd.radius or 4.5,
              normal = vec3(0, 0, 1),
              links = {{}},
            }}
            merged[nid] = cur
            nodeCount = nodeCount + 1
          end
          sectorsById[nid] = sectorsById[nid] or {{}}
          sectorsById[nid][sk] = true
          if type(nd.links) == "table" then
            for lid, ld in pairs(nd.links) do
              cur.links[lid] = {{
                drivability = ld.drivability or 1.0,
                speedLimit = ld.speedLimit or 25.0,
                oneWay = ld.oneWay or false,
                inNode = ld.inNode or lid,
                outNode = ld.outNode or nid,
                inRadius = ld.inRadius,
                outRadius = ld.outRadius,
                lanes = ld.lanes or "+",
                type = ld.type or "public",
              }}
            end
          end
        end
      end
    elseif err then
      recordError("navgraphLoad", err or ("empty navgraph for " .. tostring(sk)))
    end
  end

  -- BeamNG 0.41 map.lua:2619 requires inPos/outPos/inRadius/outRadius on every link.
  -- BeamNG 0.41 map.lua:2136 convertToSingleSided() keeps ONLY links where data.inNode == lid!
  -- Normalize links before map.reset() so both canonical and legacy navgraph.json files survive intact.
  local normalizedLinks = {{}}
  local adjUndirected = {{}}
  for nid, _ in pairs(merged) do
    normalizedLinks[nid] = {{}}
    adjUndirected[nid] = {{}}
  end
  local navEdgeCount = 0
  for nid, nd in pairs(merged) do
    if nd.links then
      for lid, ld in pairs(nd.links) do
        local targetNd = merged[lid]
        if targetNd and nid ~= lid then
          local inId = ld.inNode or lid
          local outId = ld.outNode or nid
          -- If a legacy link stored inId == nid, flip ownership onto outId.links[inId] so inNode == key.
          if inId ~= lid and outId == lid then
            inId = nid
            outId = lid
          end
          local inNd = merged[inId]
          local outNd = merged[outId]
          if inNd and outNd and merged[lid] then
            ld.inNode = inId
            ld.outNode = outId
            ld.inPos = inNd.pos
            ld.outPos = outNd.pos
            ld.inRadius = ld.inRadius or inNd.radius or 4.5
            ld.outRadius = ld.outRadius or outNd.radius or 4.5
            ld.lanes = ld.lanes or "+"
            ld.type = ld.type or "public"
            ld.drivability = ld.drivability or 1.0
            ld.speedLimit = ld.speedLimit or 25.0
            ld.oneWay = ld.oneWay or false
            if not normalizedLinks[outId][inId] and (ld.oneWay or not normalizedLinks[inId][outId]) then
              normalizedLinks[outId][inId] = ld
              navEdgeCount = navEdgeCount + 1
            end
            adjUndirected[inId][outId] = true
            adjUndirected[outId][inId] = true
          end
        end
      end
    end
  end
  for nid, nd in pairs(merged) do
    nd.links = normalizedLinks[nid]
  end

  -- Collect cross-seam probes BEFORE map.reset(merged), because BeamNG convertToSingleSided()
  -- mutates merged[nid].links in-place and removes one direction from each node.
  local seamProbes = {{}}
  for nid, nd in pairs(merged) do
    local secSet = sectorsById[nid]
    local isShared = false
    if secSet then
      local cnt = 0
      for _, _ in pairs(secSet) do cnt = cnt + 1 end
      isShared = cnt >= 2
    end
    if isShared and adjUndirected[nid] then
      local westNbr, eastNbr = nil, nil
      local southNbr, northNbr = nil, nil
      local seamX = nd.pos.x + state.anchorX
      local seamY = nd.pos.y + state.anchorY
      for lid, _ in pairs(adjUndirected[nid]) do
        local lnd = merged[lid]
        if lnd then
          local lx = lnd.pos.x + state.anchorX
          local ly = lnd.pos.y + state.anchorY
          if lx < seamX - 1.0 and westNbr == nil then
            westNbr = lid
          elseif lx > seamX + 1.0 and eastNbr == nil then
            eastNbr = lid
          end
          if ly < seamY - 1.0 and southNbr == nil then
            southNbr = lid
          elseif ly > seamY + 1.0 and northNbr == nil then
            northNbr = lid
          end
        end
      end
      if westNbr and eastNbr then
        seamProbes[#seamProbes + 1] = {{ westNbr, eastNbr, nid }}
      elseif southNbr and northNbr then
        seamProbes[#seamProbes + 1] = {{ southNbr, northNbr, nid }}
      end
      if #seamProbes >= 8 then break end
    end
  end

  local tNav = makeTimer()
  local ok, err = pcall(function() map.reset(merged) end)
  local navMs = tNav:stopMs()
  if not ok then
    recordError("mapReset", err)
    return {{ ok = false, error = tostring(err), navgraphResetMs = navMs }}
  end

  -- Push new mapData buildSerial to all active vehicles so mapmgr never queries a stale edgeKdTree.
  if map.buildSerial then
    local serial = tonumber(map.buildSerial)
    if serial then
      for _, vObj in ipairs(getAllVehicles()) do
        if vObj and vObj.queueLuaCommand then
          pcall(function()
            vObj:queueLuaCommand(string.format("mapmgr.setMap(%d)", serial))
          end)
        end
      end
    end
  end
  if ui_apps_minimap_roads and ui_apps_minimap_roads.reset then
    pcall(ui_apps_minimap_roads.reset)
  end

  local seamConnected = nil
  local navSeamStart = nil
  local navSeamEnd = nil
  if map.getPath and nodeCount >= 2 then
    seamConnected = false
    for _, pr in ipairs(seamProbes) do
      local pok, path = pcall(function() return map.getPath(pr[1], pr[2]) end)
      if pok and type(path) == "table" and #path > 0 then
        seamConnected = true
        navSeamStart = pr[1]
        navSeamEnd = pr[2]
        break
      end
    end
    if not seamConnected and #seamProbes > 0 and map.getMap then
      local mok, mdata = pcall(map.getMap)
      local liveNodes = mok and mdata and mdata.nodes or nil
      if liveNodes then
        for _, pr in ipairs(seamProbes) do
          local wId, eId, midId = pr[1], pr[2], pr[3]
          local function linkedLive(aId, bId)
            local a = liveNodes[aId]
            local b = liveNodes[bId]
            return (a and a.links and a.links[bId] ~= nil) or (b and b.links and b.links[aId] ~= nil)
          end
          if linkedLive(wId, eId) or (midId and linkedLive(wId, midId) and linkedLive(midId, eId)) then
            navSeamStart = wId
            navSeamEnd = eId
            seamConnected = true
            break
          end
        end
      end
    end
  end

  state.activeNavSectors = keys
  state.navLoadedKey = table.concat(keys, "|")
  state.lastReport["navgraph_reset_ms"] = navMs
  state.lastReport.navNodeCount = nodeCount
  state.lastReport.navEdgeCount = navEdgeCount
  state.lastReport.navProbeCount = #seamProbes
  state.lastReport.navSeamConnected = seamConnected
  state.lastReport.navSeamStart = navSeamStart
  state.lastReport.navSeamEnd = navSeamEnd
  return {{
    ok = true,
    navgraphResetMs = navMs,
    navNodeCount = nodeCount,
    navEdgeCount = navEdgeCount,
    navProbeCount = #seamProbes,
    navSeamConnected = seamConnected,
    navSeamStart = navSeamStart,
    navSeamEnd = navSeamEnd,
  }}
end

local function syncActiveWindow(worldX, worldY)
  local cx, cy = worldToSectorCoords(worldX, worldY)
  local r = state.activeRadius
  local desired = {{}}
  local desiredList = {{}}
  for dx = -r, r do
    for dy = -r, r do
      local slot = state.sectorIndex[sectorCoordsKey(cx + dx, cy + dy)]
      if slot then
        desired[slot] = true
        desiredList[#desiredList + 1] = slot
      end
    end
  end
  table.sort(desiredList)
  local changed = false
  for slot, _ in pairs(desired) do
    if not state.loadedSectors[slot] then
      enqueueSectorSwap(slot, nil)
      changed = true
    end
  end
  local toEvict = {{}}
  for slot, _ in pairs(state.loadedSectors) do
    if not desired[slot] then toEvict[#toEvict + 1] = slot end
  end
  for _, slot in ipairs(toEvict) do
    enqueueSectorSwap(nil, slot)
    changed = true
  end
  local centerSlot = state.sectorIndex[sectorCoordsKey(cx, cy)]
  if centerSlot and centerSlot ~= state.activeSector then
    state.activeSector = centerSlot
    state.swapCount = state.swapCount + 1
  end
  if changed and #desiredList > 0 then
    local navKey = table.concat(desiredList, "|")
    if navKey ~= state.navLoadedKey then
      updateNavgraphWindow(desiredList)
    end
  end
  return desiredList
end

local function isRebaseSettled()
  return state.pendingRebaseCheck == nil
end

local function resolvePendingRebaseCheck()
  local chk = state.pendingRebaseCheck
  if not chk then return end
  local veh = getPlayerVeh()
  local vehDelta = nil
  if veh and chk.preWorldPos then
    local p2 = veh:getPosition()
    local wx2 = p2.x + state.anchorX
    local wy2 = p2.y + state.anchorY
    local wz2 = p2.z + state.anchorZ
    vehDelta = math.sqrt((wx2 - chk.preWorldPos[1]) ^ 2 + (wy2 - chk.preWorldPos[2]) ^ 2 + (wz2 - chk.preWorldPos[3]) ^ 2)
  end
  state.lastReport["veh_pre_post_delta"] = vehDelta
  state.lastReport.rebaseSettled = true
  state.pendingRebaseCheck = nil
end

local function applyOriginShift(dx, dy, dz)
  local shiftX = tonumber(dx) or 0.0
  local shiftY = tonumber(dy) or 0.0
  local shiftZ = tonumber(dz) or 0.0
  if state.snapGridM and state.snapGridM > 0.0 then
    shiftX = math.floor(shiftX / state.snapGridM + 0.5) * state.snapGridM
    shiftY = math.floor(shiftY / state.snapGridM + 0.5) * state.snapGridM
  end
  local veh = getPlayerVeh()
  local preWorldPos = nil
  if veh then
    local p = veh:getPosition()
    preWorldPos = {{ p.x + state.anchorX, p.y + state.anchorY, p.z + state.anchorZ }}
  end
  local tb = getTerrainBlock()
  if tb and tb.setPosition then
    pcall(function()
      local tp = tb:getPosition()
      tb:setPosition(vec3(tp.x - shiftX, tp.y - shiftY, tp.z - shiftZ))
    end)
  end
  for _, rec in pairs(state.chunkHandles) do
    local obj = rec.obj
    if obj and obj.getPosition and obj.setPosition then
      pcall(function()
        local op = obj:getPosition()
        obj:setPosition(vec3(op.x - shiftX, op.y - shiftY, op.z - shiftZ))
      end)
    end
  end
  for _, vObj in ipairs(getAllVehicles()) do
    local vp = vObj:getPosition()
    local nx, ny, nz = vp.x - shiftX, vp.y - shiftY, vp.z - shiftZ
    if vObj.setClusterPosRelRot then
      local ok = pcall(function() vObj:setClusterPosRelRot(-1, nx, ny, nz, 0, 0, 0, 1) end)
      if not ok and vObj.setPositionNoPhysicsReset then
        pcall(function() vObj:setPositionNoPhysicsReset(vec3(nx, ny, nz)) end)
      end
    elseif vObj.setPositionNoPhysicsReset then
      pcall(function() vObj:setPositionNoPhysicsReset(vec3(nx, ny, nz)) end)
    end
  end
  state.anchorX = state.anchorX + shiftX
  state.anchorY = state.anchorY + shiftY
  state.anchorZ = state.anchorZ + shiftZ
  state.epoch = state.epoch + 1
  state.rebaseCount = state.rebaseCount + 1
  state.rebaseCooldownS = 1.0
  if be and be.reloadStaticCollision then
    pcall(function() be:reloadStaticCollision() end)
  end
  if #state.activeNavSectors > 0 then
    updateNavgraphWindow(state.activeNavSectors)
  end
  state.pendingRebaseCheck = {{ preWorldPos = preWorldPos, waitFrames = 6 }}
  return {{ ok = true, pending = true, epoch = state.epoch, shift = {{ shiftX, shiftY, shiftZ }} }}
end

local function onUpdate(dtReal)
  local dtSec = tonumber(dtReal) or 0.0
  if state.rebaseCooldownS > 0.0 then
    state.rebaseCooldownS = math.max(0.0, state.rebaseCooldownS - dtSec)
  end
  if state.pendingRebaseCheck then
    state.pendingRebaseCheck.waitFrames = state.pendingRebaseCheck.waitFrames - 1
    if state.pendingRebaseCheck.waitFrames <= 0 then
      resolvePendingRebaseCheck()
    end
  end
  if not state.autoStream then return end
  local veh = getPlayerVeh()
  if not veh then return end
  local p = veh:getPosition()
  local worldX = p.x + state.anchorX
  local worldY = p.y + state.anchorY
  syncActiveWindow(worldX, worldY)
  processCommitQueue()
  local localDist = math.sqrt(p.x * p.x + p.y * p.y)
  if state.rebaseThresholdM > 0 and state.rebaseCooldownS <= 0.0 and localDist >= state.rebaseThresholdM then
    applyOriginShift(p.x, p.y, 0.0)
  end
end

local function setAutoStream(enabled)
  state.autoStream = enabled == true
  return state.autoStream
end

local function getMetrics()
  state.lastReport.activeSector = state.activeSector
  state.lastReport.activeRadius = state.activeRadius
  state.lastReport.anchor = {{ state.anchorX, state.anchorY, state.anchorZ }}
  state.lastReport.epoch = state.epoch
  state.lastReport.swapCount = state.swapCount
  state.lastReport.rebaseCount = state.rebaseCount
  state.lastReport.loadingScreenTriggers = state.loadingScreenTriggers
  state.lastReport.managedChunks = countManagedChunks()
  state.lastReport.commitQueueDepth = #state.commitQueue
  state.lastReport.worstCommitMs = state.worstCommitMs
  state.lastReport.steadyWorstCommitMs = state.steadyWorstCommitMs
  state.lastReport.warmupCommitMaxMs = state.warmupCommitMaxMs
  state.lastReport.errors = state.errors
  return state.lastReport
end

local function getMetricsJson()
  if jsonEncode then return jsonEncode(getMetrics()) end
  return "{{}}"
end

local function load()
  installLoadingScreenGuard()
  loadManifest()
  adoptInitialChunks()
  local initialKeys = {{}}
  for sk, _ in pairs(state.loadedSectors) do
    initialKeys[#initialKeys + 1] = sk
  end
  table.sort(initialKeys)
  local veh = getPlayerVeh()
  if veh and veh.getPosition then
    local p = veh:getPosition()
    local wx = p.x + state.anchorX
    local wy = p.y + state.anchorY
    local desired = syncActiveWindow(wx, wy)
    if #desired > 0 then
      initialKeys = desired
    end
  end
  if #initialKeys == 0 and state.activeSector then
    initialKeys = {{ state.activeSector }}
  end
  if #initialKeys > 0 then
    local navKey = table.concat(initialKeys, "|")
    if navKey ~= state.navLoadedKey then
      updateNavgraphWindow(initialKeys)
    end
  end
  state.lastReport.activeRadius = state.activeRadius
  state.lastReport.streamMode = state.streamMode
  if log then
    log("I", "rusngStreamProto", "Loaded multi-sector streamer (activeRadius=" .. tostring(state.activeRadius) .. ") for " .. state.levelId)
  end
end

local function unload()
  local all = {{}}
  for cid, _ in pairs(state.chunkHandles) do all[#all + 1] = cid end
  for _, cid in ipairs(all) do deleteChunk(cid) end
  if state.loadingGuardInstalled and core_gamestate and state.origLoadingFn then
    core_gamestate.requestEnterLoadingScreen = state.origLoadingFn
    state.loadingGuardInstalled = false
  end
end

M.load = load
M.unload = unload
M.onExtensionLoaded = M.load
M.onExtensionUnloaded = M.unload
M.onUpdate = onUpdate
M.setAutoStream = setAutoStream
M.applyOriginShift = applyOriginShift
M.isRebaseSettled = isRebaseSettled
M.updateNavgraphWindow = updateNavgraphWindow
M.syncActiveWindow = syncActiveWindow
M.enqueueSectorSwap = enqueueSectorSwap
M.drainCommitQueueOne = drainCommitQueueOne
M.isCommitQueueEmpty = isCommitQueueEmpty
M.resetPerfMetrics = resetPerfMetrics
M.swapChunkSector = swapChunkSector
M.prefetchSectorChunks = prefetchSectorChunks
M.clearSectorChunks = clearSectorChunks
M.getMetrics = getMetrics
M.getMetricsJson = getMetricsJson

return M
"""


def build_oblast_level_directory(
    sectors_dir: str | Path,
    level_dir: str | Path,
    cfg: OblastSectorConfig,
    *,
    sector_slots: Sequence[str] | None = None,
    level_id: str | None = None,
    building_atlas_dir: str | Path | None = None,
    active_radius: int = 1,
) -> dict[str, Any]:
    """Assemble a complete playable BeamNG 0.41 level directory from built Oblast sectors.

    For 1–2 sectors, preserves the legacy ``sector_0_0`` / ``sector_1_0`` aliasing
    for unmodified 2-sector ``rusngStreamProto.lua``. For multi-sector corridors
    (``> 2`` sectors, e.g. ``ivanovo_shuya`` or combined priority corridors),
    keeps canonical ``sector_xXXXX_yYYYY`` slot folders, mounts the initial 3x3
    window (``active_radius=1``) around the origin sector, and emits a sliding-
    window ``rusngStreamProto.lua`` + ``streamCache/sector_manifest.json``.
    """
    src_root = Path(sectors_dir)
    out_dir = Path(level_dir)
    lid = level_id or cfg.real_gis_level_id
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if sector_slots is None:
        slots = sorted(
            p.name for p in src_root.iterdir() if p.is_dir() and (p / "sector_meta.json").is_file()
        )
    else:
        slots = list(dict.fromkeys(sector_slots))
    if not slots:
        raise ValueError(f"no built sectors found in {src_root}")

    is_multi_sector = len(slots) > 2
    eff_radius = max(1, int(active_radius))

    stream_cache = out_dir / "streamCache"
    stream_cache.mkdir(parents=True, exist_ok=True)

    alias_map: dict[str, str] = {}
    alias_names = ("sector_0_0", "sector_1_0")
    manifest_sectors: dict[str, dict[str, Any]] = {}
    slot_coords: dict[str, tuple[int, int]] = {}
    for idx, src_slot in enumerate(slots):
        dst_slot = src_slot if is_multi_sector else (alias_names[idx] if idx < len(alias_names) else src_slot)
        alias_map[dst_slot] = src_slot
        src_sdir = src_root / src_slot
        dst_sdir = stream_cache / dst_slot
        shutil.copytree(src_sdir, dst_sdir, dirs_exist_ok=True)
        # Rewrite relative paths inside sector_meta.json to match destination slot folder.
        meta_fp = dst_sdir / "sector_meta.json"
        meta = json.loads(meta_fp.read_text(encoding="utf-8"))
        meta["canonical_sector_id"] = src_slot
        meta["slot"] = dst_slot
        for key in ("ground_tiles", "road_ribbons", "building_chunks", "prop_chunks"):
            for entry in meta.get(key, []):
                if isinstance(entry.get("path"), str) and entry["path"].startswith(f"{src_slot}/"):
                    entry["path"] = f"{dst_slot}/" + entry["path"][len(src_slot) + 1 :]
        meta_fp.write_text(json.dumps(meta, sort_keys=True, indent=2), encoding="utf-8")

        try:
            sid = SectorId.parse(src_slot)
            ix, iy = sid.ix, sid.iy
        except ValueError:
            ix, iy = idx, 0
        slot_coords[dst_slot] = (ix, iy)
        manifest_sectors[dst_slot] = {
            "slot": dst_slot,
            "canonical": src_slot,
            "ix": ix,
            "iy": iy,
            "bounds": list(meta.get("bounds", [])),
            "ground_count": len(meta.get("ground_tiles", [])),
            "road_count": len(meta.get("road_ribbons", [])),
            "building_count": len(meta.get("building_chunks", [])),
            "prop_count": len(meta.get("prop_chunks", [])),
        }

    (stream_cache / "sector_alias_map.json").write_text(
        json.dumps(alias_map, indent=2, sort_keys=True), encoding="utf-8"
    )

    if is_multi_sector:
        origin_slot = "sector_x0000_y0000" if "sector_x0000_y0000" in manifest_sectors else next(iter(alias_map))
    else:
        origin_slot = "sector_0_0"

    sector_manifest_doc = {
        "schema_version": OBLAST_SCHEMA_VERSION,
        "level_id": lid,
        "mode": "multi_sector" if is_multi_sector else "2sector",
        "sector_size_m": cfg.sector_size_m,
        "grid_size": cfg.grid_size,
        "base_z": cfg.base_z,
        "max_height": cfg.max_height,
        "active_radius": eff_radius,
        "rebase_threshold_m": cfg.rebase_threshold_m,
        "snap_grid_m": cfg.snap_grid_m,
        "origin_sector": origin_slot,
        "sector_count": len(manifest_sectors),
        "sectors": dict(sorted(manifest_sectors.items())),
    }
    (stream_cache / "sector_manifest.json").write_text(
        json.dumps(sector_manifest_doc, indent=2, sort_keys=True), encoding="utf-8"
    )

    # Buried 256x256 flat anchor TerrainBlock (never swapped at runtime).
    anchor_size = ANCHOR_TERRAIN_SIZE
    anchor_z = cfg.base_z + ANCHOR_Z_OFFSET_M
    anchor_span_m = cfg.sector_size_m * max(2, len(slots))
    anchor_sq = anchor_span_m / float(anchor_size - 1)
    anchor_ter = build_anchor_terrain_file(cfg.materials, size=anchor_size)
    write_ter(out_dir / "theTerrain.ter", anchor_ter)
    ter_desc = {
        "binaryFormat": "version(char), size(unsigned int), heightMap(heightMapSize * heightMapItemSize), layerMap(layerMapSize * layerMapItemSize), layerTextureMap(layerMapSize * layerMapItemSize), materialNames",
        "datafile": f"/levels/{lid}/theTerrain.ter",
        "heightMapItemSize": 2,
        "heightMapSize": anchor_size * anchor_size,
        "heightmapImage": f"/levels/{lid}/theTerrain.terrainheightmap.png",
        "layerMapItemSize": 1,
        "layerMapSize": anchor_size * anchor_size,
        "materials": list(cfg.materials),
        "name": "theTerrain",
        "size": anchor_size,
        "version": 9,
    }
    (out_dir / "theTerrain.terrain.json").write_text(json.dumps(ter_desc, indent=2), encoding="utf-8")

    # Materials: terrain, roads (de-duplicated), stream_ground, buildings (atlas or fallback).
    mats_dir = out_dir / "art" / "terrains"
    mats_dir.mkdir(parents=True, exist_ok=True)
    tex_set_name = f"{lid}TerrainMaterialTextureSet"
    mats_json = build_materials_json(lid, cfg.materials, base_tex_size=DEFAULT_BASE_TEX_SIZE)
    (mats_dir / "main.materials.json").write_text(json.dumps(mats_json, indent=2), encoding="utf-8")
    write_terrain_base_textures(out_dir, cfg.materials, size=DEFAULT_BASE_TEX_SIZE)
    write_road_materials(out_dir, lid)
    write_stream_ground_materials(out_dir, lid)
    _write_oblast_ground_and_road_materials(out_dir, lid)
    write_stream_building_dae(out_dir)

    road_mats_path = out_dir / "art" / "road" / "main.materials.json"
    if road_mats_path.is_file():
        road_mats_doc = json.loads(road_mats_path.read_text(encoding="utf-8"))
        if MAT_ROAD_ASPHALT in road_mats_doc:
            del road_mats_doc[MAT_ROAD_ASPHALT]
            road_mats_path.write_text(json.dumps(road_mats_doc, indent=2), encoding="utf-8")

    atlas_src = Path(building_atlas_dir) if building_atlas_dir is not None else cfg.building_atlas_dir
    wall_mat, roof_mat, has_atlas = _setup_building_materials(out_dir, lid, atlas_src)

    # Copy built art/shapes/buildings textures if already emitted inside src_root.
    if not has_atlas and (src_root / "art" / "shapes" / "buildings").is_dir():
        shutil.copytree(
            src_root / "art" / "shapes" / "buildings",
            out_dir / "art" / "shapes" / "buildings",
            dirs_exist_ok=True,
        )

    # SceneTree with buried anchor TerrainBlock, Sky, spawn, and initial active window meshes.
    tree = SceneTree(level_id=lid)
    level_obj_grp = ("level_objects",)
    terrain_grp = ("level_objects", "terrain")
    ground_grp = ("level_objects", "stream_ground")
    bldg_grp = ("level_objects", "stream_buildings")
    props_grp = ("level_objects", "stream_props")
    spawns_grp = ("level_objects", "spawns")
    for grp in (level_obj_grp, terrain_grp, ground_grp, bldg_grp, props_grp, spawns_grp):
        tree.add_group(grp)

    placement = TerrainPlacement(
        name="theTerrain",
        origin_x=cfg.origin_x,
        origin_y=cfg.origin_y,
        base_z=anchor_z,
        max_height=1.0,
        square_size=anchor_sq,
        grid_size=anchor_size,
        terrain_file=f"/levels/{lid}/theTerrain.ter",
        base_tex_size=DEFAULT_BASE_TEX_SIZE,
        material_texture_set=tex_set_name,
    )
    tree.add_object(terrain_grp, placement.to_object(lid))

    build_sun_and_sky(
        tree,
        level_obj_grp,
        latitude=DEFAULT_ORIGIN_LON_LAT[1],
        longitude=DEFAULT_ORIGIN_LON_LAT[0],
        elevation_m=cfg.base_z + 40.0,
        time_of_day=0.28,
    )

    sec0_meta = json.loads((stream_cache / origin_slot / "sector_meta.json").read_text(encoding="utf-8"))
    if is_multi_sector:
        ox_i, oy_i = slot_coords[origin_slot]
        active_slots = sorted(
            sk
            for sk, (sx_i, sy_i) in slot_coords.items()
            if abs(sx_i - ox_i) <= eff_radius and abs(sy_i - oy_i) <= eff_radius
            and (stream_cache / sk / "sector_meta.json").is_file()
        )
        ground_mount_slots = active_slots
        forest_slots = sorted(manifest_sectors.keys())
    else:
        active_slots = [k for k in ("sector_0_0", "sector_1_0") if (stream_cache / k / "sector_meta.json").is_file()]
        ground_mount_slots = [origin_slot]
        forest_slots = active_slots

    for g_slot in ground_mount_slots:
        gm = json.loads((stream_cache / g_slot / "sector_meta.json").read_text(encoding="utf-8"))
        for gt in gm.get("ground_tiles", []):
            obj_name = f"rusngGround_{g_slot}_c{gt['col']}_r{gt['row']}"
            tree.add_object(
                ground_grp,
                {
                    "class": "TSStatic",
                    "name": obj_name,
                    "persistentId": stable_uuid(lid, "TSStatic", obj_name),
                    "__parent": ground_grp[-1],
                    "position": list(gt["origin"]),
                    "shapeName": f"/levels/{lid}/streamCache/{gt['path']}",
                    "scale": [1.0, 1.0, 1.0],
                    "collisionType": "Collision Mesh",
                    "decalType": "None",
                },
            )
        for rr in gm.get("road_ribbons", []):
            obj_name = f"rusngRoad_{g_slot}_c{rr['col']}"
            tree.add_object(
                ground_grp,
                {
                    "class": "TSStatic",
                    "name": obj_name,
                    "persistentId": stable_uuid(lid, "TSStatic", obj_name),
                    "__parent": ground_grp[-1],
                    "position": list(rr["origin"]),
                    "shapeName": f"/levels/{lid}/streamCache/{rr['path']}",
                    "scale": [1.0, 1.0, 1.0],
                    "collisionType": "Collision Mesh",
                    "decalType": "None",
                },
            )

    for slot_key in active_slots:
        sm = json.loads((stream_cache / slot_key / "sector_meta.json").read_text(encoding="utf-8"))
        for bc in sm.get("building_chunks", []):
            obj_name = f"rusngBldg_{slot_key}_c{bc['col']}_r{bc['row']}"
            lit_fields = make_lit_tsstatic_fields(
                role="residential",
                group_index=(int(bc["col"]) + int(bc["row"])) % 6,
                tint_rgb=(1.0, 0.90, 0.72),
            )
            tree.add_object(
                bldg_grp,
                {
                    "class": "TSStatic",
                    "name": obj_name,
                    "persistentId": stable_uuid(lid, "TSStatic", obj_name),
                    "__parent": bldg_grp[-1],
                    "position": list(bc["origin"]),
                    "shapeName": f"/levels/{lid}/streamCache/{bc['path']}",
                    "scale": [1.0, 1.0, 1.0],
                    "collisionType": "Collision Mesh",
                    "decalType": "None",
                    **lit_fields,
                },
            )
        for pc in sm.get("prop_chunks", []):
            obj_name = f"rusngProps_{slot_key}"
            tree.add_object(
                props_grp,
                {
                    "class": "TSStatic",
                    "name": obj_name,
                    "persistentId": stable_uuid(lid, "TSStatic", obj_name),
                    "__parent": props_grp[-1],
                    "position": list(pc["origin"]),
                    "shapeName": f"/levels/{lid}/streamCache/{pc['path']}",
                    "scale": [1.0, 1.0, 1.0],
                    "collisionType": "None",
                    "decalType": "None",
                },
            )

    sec0_b = sec0_meta["bounds"]
    forest_info = _emit_level_forest(
        out_dir,
        lid,
        stream_cache,
        forest_slots,
        tree,
        center_xy=(0.5 * (float(sec0_b[0]) + float(sec0_b[2])), 0.5 * (float(sec0_b[1]) + float(sec0_b[3]))),
        base_z=cfg.base_z,
    )
    plate_templates = _emit_level_license_plates(out_dir, lid)

    neighbor_slot = next((s for s in active_slots if s != origin_slot), None)
    if neighbor_slot is not None and (stream_cache / neighbor_slot / "sector_meta.json").is_file():
        spawn_info = _pick_real_seam_spawn_info(
            stream_cache / origin_slot,
            stream_cache / neighbor_slot,
            sec0_meta,
            cfg.base_z,
        )
        spawn_x, spawn_y, spawn_z = (float(v) for v in spawn_info["spawn"])
        heading_rad = float(spawn_info["heading_rad"])
    else:
        b = sec0_meta["bounds"]
        spawn_x = 0.5 * (float(b[0]) + float(b[2]))
        spawn_y = 0.5 * (float(b[1]) + float(b[3]))
        spawn_z = cfg.base_z + 45.0
        heading_rad = 0.5 * math.pi
        spawn_info = {
            "spawn": [round(spawn_x, 3), round(spawn_y, 3), round(spawn_z, 3)],
            "heading_rad": round(heading_rad, 6),
            "tangent_xy": [1.0, 0.0],
            "road_id": "",
            "highway": "road",
            "width_m": 9.0,
            "segment_len_m": 100.0,
            "waypoint_xy": [round(spawn_x + 80.0, 3), round(spawn_y, 3)],
            "drive_distance_m": 80.0,
        }
    (stream_cache / "qa_spawn.json").write_text(
        json.dumps(spawn_info, indent=2, sort_keys=True), encoding="utf-8"
    )

    add_spawn_point(
        tree,
        spawns_grp,
        key="spawn_default",
        name="spawn_default",
        x=spawn_x,
        y=spawn_y,
        z=spawn_z,
        heading_rad=heading_rad,
    )
    write_level_files(out_dir, tree.render())

    title = (
        "RusNG Real-GIS Oblast Multi-Sector Stream"
        if is_multi_sector
        else "RusNG Real-GIS Oblast 2-Sector Stream"
    )
    info = build_info_json(
        lid,
        title,
        "Real Copernicus DEM + OpenStreetMap Option B/C chunked streaming across Ivanovo Oblast sector boundaries.",
        extent_m=anchor_span_m,
        features="Real DEM ground sub-tiles, OSM ASPHALT road ribbons, OSM building chunks, seamless navgraph",
    )
    (out_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    night_res = emit_night_lighting_runtime(out_dir, NightLightingSpec(level_id=lid), mod_root=out_dir)

    if is_multi_sector:
        lua_src = _generate_multi_sector_lua_streamer(
            level_id=lid,
            sector_size_m=cfg.sector_size_m,
            grid_size=cfg.grid_size,
            base_z=cfg.base_z,
            max_height=cfg.max_height,
            rebase_threshold_m=cfg.rebase_threshold_m,
            snap_grid_m=cfg.snap_grid_m,
            origin_sector=origin_slot,
            active_radius=eff_radius,
            night_extension_stem=night_res.extension_stem,
        )
    else:
        lua_src = generate_lua_streamer(
            LuaStreamerConfig(
                level_id=lid,
                sector_size_m=cfg.sector_size_m,
                grid_size=cfg.grid_size,
                base_z=cfg.base_z,
                max_height=cfg.max_height,
                rebase_threshold_m=cfg.rebase_threshold_m,
                snap_grid_m=cfg.snap_grid_m,
                stream_mode="chunked_mesh",
            )
        )
    ext_dir = out_dir / "lua" / "ge" / "extensions"
    ext_dir.mkdir(parents=True, exist_ok=True)
    ext_path = ext_dir / LUA_EXTENSION_FILENAME
    ext_path.write_text(lua_src, encoding="utf-8")

    night_ext = night_res.extension_stem
    main_level = out_dir / "mainLevel.lua"
    auto_line = "    if rusngStreamProto and rusngStreamProto.setAutoStream then rusngStreamProto.setAutoStream(true) end\n" if is_multi_sector else ""
    main_level.write_text(
        f"-- Generated bootstrap for {lid}.\n"
        "local function onWorldReadyState(state)\n"
        "  if state == 2 then\n"
        "    extensions.load('rusngStreamProto')\n"
        f"    extensions.load('{night_ext}')\n"
        f"{auto_line}"
        "    pcall(function()\n"
        "      if ui_apps_minimap_roads and ui_apps_minimap_roads.reset then\n"
        "        ui_apps_minimap_roads.reset()\n"
        "      end\n"
        "    end)\n"
        "  end\n"
        "end\n"
        "local function onClientEndMission()\n"
        f"  if extensions and extensions['{night_ext}'] and extensions['{night_ext}'].onExtensionUnloaded then\n"
        f"    pcall(extensions['{night_ext}'].onExtensionUnloaded)\n"
        "  end\n"
        "end\n"
        "return { onWorldReadyState = onWorldReadyState, onClientEndMission = onClientEndMission }\n",
        encoding="utf-8",
    )

    return {
        "level_id": lid,
        "level_dir": str(out_dir),
        "extension_path": str(ext_path),
        "night_extension_stem": night_ext,
        "night_config_path": str(night_res.config_path),
        "alias_map": alias_map,
        "sector_manifest_path": str(stream_cache / "sector_manifest.json"),
        "mode": "multi_sector" if is_multi_sector else "2sector",
        "active_radius": eff_radius,
        "origin_sector": origin_slot,
        "sector_count": len(manifest_sectors),
        "spawn": [round(spawn_x, 3), round(spawn_y, 3), round(spawn_z, 3)],
        "wall_material": wall_mat,
        "roof_material": roof_mat,
        "building_atlas_copied": has_atlas,
        "forest": forest_info,
        "plate_templates": plate_templates,
    }


def _verify_ground_only_seam_parity(
    cache_root: Path,
    meta_a: dict[str, Any],
    meta_b: dict[str, Any],
) -> dict[str, Any]:
    """Verify real-GIS ground sub-tile Z parity and BeamNG ``68a510b`` hierarchy across a seam."""
    invalid_hier: list[str] = []
    parsed_a: dict[tuple[int, int], tuple[NDArray[np.float64], dict[str, Any]]] = {}
    parsed_b: dict[tuple[int, int], tuple[NDArray[np.float64], dict[str, Any]]] = {}

    for target, meta in ((parsed_a, meta_a), (parsed_b, meta_b)):
        for gt in meta.get("ground_tiles", []):
            pts, _, nodes = parse_dae_mesh_world(cache_root / gt["path"], gt["origin"])
            if not has_valid_detail_hierarchy(nodes):
                invalid_hier.append(gt["path"])
            target[(int(gt["col"]), int(gt["row"]))] = (pts, gt)
        for key in ("road_ribbons", "building_chunks"):
            for entry in meta.get(key, []):
                _, _, nodes = parse_dae_mesh_world(cache_root / entry["path"], entry["origin"])
                if not has_valid_detail_hierarchy(nodes):
                    invalid_hier.append(entry["path"])

    max_seam_dz = 0.0
    seam_x = float(meta_a["bounds"][2])
    cols_a = sorted({c for c, _ in parsed_a})
    rows = sorted({r for _, r in parsed_a})
    east_col = cols_a[-1] if cols_a else 0
    for r in rows:
        if (east_col, r) in parsed_a and (0, r) in parsed_b:
            pa, _ = parsed_a[(east_col, r)]
            pb, _ = parsed_b[(0, r)]
            ea = pa[np.abs(pa[:, 0] - seam_x) <= 1e-2]
            eb = pb[np.abs(pb[:, 0] - seam_x) <= 1e-2]
            if len(ea) > 0 and len(ea) == len(eb):
                oa = np.argsort(ea[:, 1])
                ob = np.argsort(eb[:, 1])
                max_seam_dz = max(max_seam_dz, float(np.max(np.abs(ea[oa, 2] - eb[ob, 2]))))

    return {
        "pair": [meta_a.get("slot"), meta_b.get("slot")],
        "max_seam_dz_m": max_seam_dz,
        "invalid_detail_hierarchies": invalid_hier,
        "ok": max_seam_dz <= 1e-4 and not invalid_hier,
    }


def _emit_real_dem_ground_tiles(
    *,
    slot: str,
    sector_dir: Path,
    cache_root: Path,
    bounds: tuple[float, float, float, float],
    base_z: float,
    roads: Sequence[dict[str, Any]],
    elevation_sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
    subtiles_per_side: int = DEFAULT_SUBTILES_PER_SIDE,
    subtile_segments: int = DEFAULT_SUBTILE_SEGMENTS,
) -> list[dict[str, Any]]:
    """Emit ``N x N`` real-DEM ground sub-tiles painted natural muted ``Grass`` (verges live on road ribbons)."""
    x0, y0, x1, y1 = bounds
    tile_w = (x1 - x0) / float(subtiles_per_side)
    tile_h = (y1 - y0) / float(subtiles_per_side)
    ground_dir = sector_dir / "ground_tiles"
    ground_dir.mkdir(parents=True, exist_ok=True)
    n = subtile_segments + 1
    _ = roads  # gravel verges now live cleanly inside _emit_real_osm_road_ribbons

    ground_meta: list[dict[str, Any]] = []
    for col in range(subtiles_per_side):
        tx0 = x0 + col * tile_w
        tx1 = x0 + (col + 1) * tile_w
        for row in range(subtiles_per_side):
            ty0 = y0 + row * tile_h
            ty1 = y0 + (row + 1) * tile_h
            xs = np.linspace(tx0, tx1, n, dtype=np.float64)
            ys = np.linspace(ty0, ty1, n, dtype=np.float64)
            wx, wy = np.meshgrid(xs, ys)
            wz = np.asarray(elevation_sampler(wx, wy), dtype=np.float64)
            normals = _sample_world_normals(elevation_sampler, wx, wy, eps=0.5)

            local_pos = np.stack([wx - tx0, wy - ty0, wz - float(base_z)], axis=-1).reshape(-1, 3)
            flat_nrm = normals.reshape(-1, 3)
            # 1 repeat per 14 m avoids stretching across both near-field and aerial views.
            uvs = np.stack([wx / 14.0, wy / 14.0], axis=-1).reshape(-1, 2)

            mat_tris: dict[str, list[tuple[int, int, int]]] = {MAT_GRASS: []}
            for r in range(subtile_segments):
                for c in range(subtile_segments):
                    i00 = r * n + c
                    i10 = i00 + 1
                    i01 = (r + 1) * n + c
                    i11 = i01 + 1
                    mat_tris[MAT_GRASS].append((i00, i10, i11))
                    mat_tris[MAT_GRASS].append((i00, i11, i01))

            tile_id = f"{slot}_g_c{col}_r{row}"
            dae_path = ground_dir / f"ground_c{col}_r{row}.dae"
            _write_collada_mesh_with_detail_hierarchy(
                dae_path,
                shape_name=tile_id,
                positions=local_pos,
                normals=flat_nrm,
                uvs=uvs,
                material_triangles=mat_tris,
                detail_size_px=200,
                nulldetail_px=4,
            )
            ground_meta.append(
                {
                    "id": tile_id,
                    "slot": slot,
                    "col": col,
                    "row": row,
                    "path": dae_path.relative_to(cache_root).as_posix(),
                    "bounds": [round(tx0, 4), round(ty0, 4), round(tx1, 4), round(ty1, 4)],
                    "origin": [round(tx0, 4), round(ty0, 4), round(float(base_z), 4)],
                    "vertex_count": int(len(local_pos)),
                    "triangle_count": int(sum(len(ts) for ts in mat_tris.values())),
                    "materials": [m for m, ts in mat_tris.items() if ts],
                }
            )
    return ground_meta


def build_oblast_sectors(
    sectors: Sequence[SectorId],
    cfg: OblastSectorConfig | None = None,
    *,
    corridor: str | None = None,
    dry_run: bool = False,
    resume: bool = False,
    max_sectors: int | None = None,
    elevation_sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]] | None = None,
    osm_data: Any | None = None,
    real_gis: bool = False,
    dem_path: str | Path | None = None,
    osm_cache: str | Path | None = None,
    building_atlas_dir: str | Path | None = None,
    emit_level_dir: str | Path | None = None,
    level_id: str | None = None,
    fetch_dem: bool = False,
    free_bytes_override: int | None = None,
    abort_on_disk_budget: bool = True,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> OblastBuildReport:
    """Build or resume a batch of seamless Option B/C Ivanovo Oblast sectors.

    When ``real_gis=True`` (or ``osm_data`` is supplied), loads real Copernicus
    DEM elevations and OpenStreetMap roads, buildings, railways, AZS fuel
    stations, and streetlamps, emitting seam-exact ``4x4`` DEM ground sub-tiles,
    clipped ``ASPHALT`` road collider ribbons, extruded building chunks, and
    stitched global-node-ID navgraph fragments. When ``real_gis=False`` and
    ``elevation_sampler=None``, keeps the fast deterministic synthetic fallback.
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
            real_gis=bool(real_gis),
        )

    if not disk_budget.ok and abort_on_disk_budget:
        raise RuntimeError(f"Disk budget preflight failed: {disk_budget.warning}")

    root = config.output_dir
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "sector_state.json"
    state = _load_sector_state(state_path)
    state_sectors: dict[str, Any] = state.setdefault("sectors", {})

    anchor_path, fo_path, _ = _write_shared_runtime_artifacts(root, config)

    use_real_gis = bool(real_gis or osm_data is not None)
    resolved_dem_path: str | None = None
    dem_sources_used: list[str] = []
    owned_dem_sampler: DemElevationSampler | CompositeDemElevationSampler | None = None
    loaded_osm = osm_data
    osm_stats: dict[str, Any] | None = None
    wall_mat = "bld_fallback_wall"
    roof_mat = "bld_fallback_roof"
    atlas_copied = False

    if use_real_gis and selected:
        all_bounds = [grid.bounds_of(s) for s in selected]
        ux0 = min(b.x0 for b in all_bounds)
        uy0 = min(b.y0 for b in all_bounds)
        ux1 = max(b.x1 for b in all_bounds)
        uy1 = max(b.y1 for b in all_bounds)
        corners_geo = [
            proj.world_to_geo(ux0, uy0),
            proj.world_to_geo(ux1, uy0),
            proj.world_to_geo(ux1, uy1),
            proj.world_to_geo(ux0, uy1),
        ]
        union_bbox = BBox(
            west=min(c[0] for c in corners_geo) - 0.004,
            south=min(c[1] for c in corners_geo) - 0.004,
            east=max(c[0] for c in corners_geo) + 0.004,
            north=max(c[1] for c in corners_geo) + 0.004,
        )

        if elevation_sampler is None:
            dem_src = dem_path if dem_path is not None else config.dem_path
            if fetch_dem:
                dem_cache_dir = (
                    Path(dem_src)
                    if (dem_src is not None and Path(dem_src).is_dir())
                    else (Path(dem_src).parent if dem_src is not None else Path(".cache/dem"))
                )
                ensure_corridor_dem(union_bbox, dem_cache_dir)
                dem_src = dem_cache_dir
            if dem_src is not None:
                owned_dem_sampler = make_dem_elevation_sampler(
                    dem_src,
                    proj,
                    target_bbox=union_bbox,
                    fallback_z=config.base_z + 40.0,
                )
                elev_sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]] = owned_dem_sampler
                resolved_dem_path = str(owned_dem_sampler.source_path)
                if isinstance(owned_dem_sampler, CompositeDemElevationSampler):
                    dem_sources_used = [str(p) for p in owned_dem_sampler.source_paths]
                else:
                    dem_sources_used = [resolved_dem_path]
            elif real_gis:
                raise FileNotFoundError(
                    "real_gis=True requires dem_path (pass --dem or configure real_gis.dem_path)"
                )
            else:
                elev_sampler = lambda wx, wy: default_oblast_elevation_m(
                    wx, wy, base_z=config.base_z, size_m=config.sector_size_m
                )
        else:
            elev_sampler = elevation_sampler

        if loaded_osm is None:
            osm_src = osm_cache if osm_cache is not None else (config.osm_pbf_path or config.osm_cache_dir)
            if osm_src is None:
                raise FileNotFoundError(
                    "real_gis=True requires osm_cache or osm_pbf (pass --osm-cache or configure real_gis.osm_cache)"
                )
            loaded_osm = load_osm_for_bounds(osm_src, union_bbox)

        atlas_src = Path(building_atlas_dir) if building_atlas_dir is not None else config.building_atlas_dir
        wall_mat, roof_mat, atlas_copied = _setup_building_materials(root, config.real_gis_level_id, atlas_src)
        osm_stats = {
            "source_nodes": len(loaded_osm.nodes),
            "source_ways": len(loaded_osm.ways),
            "roads": 0,
            "buildings": 0,
            "railways": 0,
            "azs": 0,
            "streetlamps": 0,
            "building_atlas_copied": atlas_copied,
            "wall_material": wall_mat,
            "roof_material": roof_mat,
        }
    else:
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

            if use_real_gis and loaded_osm is not None:
                feats = extract_sector_osm_features(
                    loaded_osm,
                    proj,
                    (x0, y0, x1, y1),
                    max_buildings=config.max_buildings_per_sector,
                )
                ground_dicts = _emit_real_dem_ground_tiles(
                    slot=slot,
                    sector_dir=sdir,
                    cache_root=root,
                    bounds=(x0, y0, x1, y1),
                    base_z=config.base_z,
                    roads=feats["roads"],
                    elevation_sampler=elev_sampler,
                    subtiles_per_side=config.subtiles_per_side,
                    subtile_segments=config.subtile_segments,
                )
                road_dicts = _emit_real_osm_road_ribbons(
                    slot=slot,
                    sector_dir=sdir,
                    cache_root=root,
                    bounds=(x0, y0, x1, y1),
                    base_z=config.base_z,
                    roads=feats["roads"],
                    elevation_sampler=elev_sampler,
                    subtiles_per_side=config.subtiles_per_side,
                    road_step_m=config.road_step_m,
                    road_z_offset_m=config.road_z_offset_m,
                )
                bldg_chunks, bldg_records = _emit_sector_building_chunks(
                    slot=slot,
                    sector_dir=sdir,
                    cache_root=root,
                    bounds=(x0, y0, x1, y1),
                    base_z=config.base_z,
                    buildings=feats["buildings"],
                    elevation_sampler=elev_sampler,
                    wall_material=wall_mat,
                    roof_material=roof_mat,
                    chunks_per_side=2,
                )
                nav_nodes = _build_osm_sector_navgraph(
                    feats["roads"],
                    x0,
                    y0,
                    x1,
                    y1,
                    elev_sampler=elev_sampler,
                    base_z=config.base_z,
                    max_height=config.max_height,
                    sample_spacing_m=config.nav_step_m,
                )
                nav_path = sdir / "navgraph.json"
                nav_path.write_text(json.dumps({"slot": slot, "nodes": nav_nodes}, sort_keys=True), encoding="utf-8")

                roads_path = sdir / "roads.json"
                roads_path.write_text(
                    json.dumps(
                        {
                            "slot": slot,
                            "material": MAT_ROAD_ASPHALT,
                            "road_count": len(feats["roads"]),
                            "ribbon_count": len(road_dicts),
                            "roads": feats["roads"],
                            "road_ribbons": road_dicts,
                        },
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )

                bld_path = sdir / "buildings.json"
                bld_path.write_text(
                    json.dumps(
                        {
                            "slot": slot,
                            "shape": STREAM_BUILDING_DAE_REL,
                            "wall_material": wall_mat,
                            "roof_material": roof_mat,
                            "building_count": len(bldg_records),
                            "building_chunks": bldg_chunks,
                            "buildings": bldg_records,
                        },
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )

                rail_path = sdir / "railways.json"
                rail_path.write_text(
                    json.dumps({"slot": slot, "segments": feats["railways"]}, sort_keys=True),
                    encoding="utf-8",
                )

                azs_path = sdir / "azs.json"
                azs_path.write_text(
                    json.dumps({"slot": slot, "stations": feats["azs"]}, sort_keys=True),
                    encoding="utf-8",
                )

                sector_lamps = derive_roadside_streetlamps(
                    feats["roads"],
                    feats["buildings"],
                    (x0, y0, x1, y1),
                    feats["streetlamps"],
                )
                osm_lamp_count = sum(1 for lp in sector_lamps if lp.get("source") == "osm")
                proc_lamp_count = len(sector_lamps) - osm_lamp_count

                night_path = sdir / "night_meta.json"
                night_path.write_text(
                    json.dumps(
                        {
                            "slot": slot,
                            "emissive_materials": [wall_mat] if atlas_copied else [],
                            "azs_canopy_lights": len(feats["azs"]),
                            "osm_streetlights": osm_lamp_count,
                            "procedural_streetlights": proc_lamp_count,
                            "streetlights": len(sector_lamps),
                            "streetlamp_positions": sector_lamps,
                        },
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )

                forest_pivots = _build_sector_forest_pivots(
                    bounds=(x0, y0, x1, y1),
                    forests=feats.get("forests", ()),
                    trees=feats.get("trees", ()),
                    tree_rows=feats.get("tree_rows", ()),
                    roads=feats["roads"],
                    buildings=feats["buildings"],
                    elevation_sampler=elev_sampler,
                )
                forest_path = sdir / "forest_pivots.json"
                forest_path.write_text(
                    json.dumps({"slot": slot, "pivots": forest_pivots}, sort_keys=True),
                    encoding="utf-8",
                )

                prop_chunks = _emit_sector_props_chunk(
                    slot=slot,
                    sector_dir=sdir,
                    cache_root=root,
                    bounds=(x0, y0, x1, y1),
                    base_z=config.base_z,
                    azs=feats["azs"],
                    streetlamps=sector_lamps,
                    roads=feats["roads"],
                    elevation_sampler=elev_sampler,
                    max_lamps=max(240, len(sector_lamps)),
                )

                if osm_stats is not None:
                    osm_stats["roads"] += len(feats["roads"])
                    osm_stats["buildings"] += len(bldg_records)
                    osm_stats["railways"] += len(feats["railways"])
                    osm_stats["azs"] += len(feats["azs"])
                    osm_stats["streetlamps"] += len(sector_lamps)
                    osm_stats["osm_streetlamps"] = int(osm_stats.get("osm_streetlamps", 0)) + osm_lamp_count
                    osm_stats["procedural_streetlamps"] = (
                        int(osm_stats.get("procedural_streetlamps", 0)) + proc_lamp_count
                    )
                    osm_stats["forest_trees"] = int(osm_stats.get("forest_trees", 0)) + len(forest_pivots)

                has_roads_flag = len(feats["roads"]) > 0
                has_bldgs_flag = len(bldg_records) > 0
                has_rails_flag = len(feats["railways"]) > 0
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
                    "real_gis": True,
                    "subtiles_per_side": config.subtiles_per_side,
                    "road_z_offset_m": config.road_z_offset_m,
                    "ground_tiles": ground_dicts,
                    "road_ribbons": road_dicts,
                    "building_chunks": bldg_chunks,
                    "prop_chunks": prop_chunks,
                }
            else:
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

                has_roads_flag = True
                has_bldgs_flag = True
                has_rails_flag = True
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
                    "real_gis": False,
                    "subtiles_per_side": config.subtiles_per_side,
                    "road_z_offset_m": config.road_z_offset_m,
                    "ground_tiles": [gt.to_dict() for gt in ground_meta],
                    "road_ribbons": [rr.to_dict() for rr in road_meta],
                    "building_chunks": [],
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
                    has_roads=has_roads_flag,
                    has_buildings=has_bldgs_flag,
                    has_railways=has_rails_flag,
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
            if use_real_gis:
                ground_parity_dict = _verify_ground_only_seam_parity(root, meta_by_id[sid], meta_by_id[east_sid])
                max_seam_dz = max(max_seam_dz, float(ground_parity_dict["max_seam_dz_m"]))
            else:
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

    if owned_dem_sampler is not None:
        owned_dem_sampler.close()

    emitted_level_dir: Path | None = None
    target_level_dir = Path(emit_level_dir) if emit_level_dir is not None else (config.emit_level_dir if use_real_gis else None)
    if level_id is not None and str(level_id).strip():
        effective_level_id = sanitize_level_id(str(level_id))
    elif emit_level_dir is not None and Path(emit_level_dir).name:
        effective_level_id = sanitize_level_id(Path(emit_level_dir).name)
    else:
        effective_level_id = config.real_gis_level_id if use_real_gis else config.level_id
    if target_level_dir is not None and not failed_keys and (built_keys or skipped_keys):
        build_oblast_level_directory(
            root,
            target_level_dir,
            config,
            sector_slots=selected_keys,
            level_id=effective_level_id,
            building_atlas_dir=building_atlas_dir,
        )
        emitted_level_dir = target_level_dir

    sector_manifest_path = root / "sector_manifest.json"
    sec_manifest.write_json(sector_manifest_path)

    manifest_payload: dict[str, Any] = {
        "schema_version": OBLAST_SCHEMA_VERSION,
        "region_id": config.region_id,
        "level_id": effective_level_id,
        "corridor": corridor,
        "real_gis": use_real_gis,
        "dem_path": resolved_dem_path,
        "dem_sources": dem_sources_used,
        "osm_stats": osm_stats,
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
        real_gis=use_real_gis,
        dem_path=resolved_dem_path,
        osm_stats=osm_stats,
        level_dir=emitted_level_dir,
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
    "REAL_GIS_DRIVABLE_HIGHWAYS",
    "STRATIFIED_OBLAST_SHARES",
    "STREETLAMP_HIGHWAY_CLASSES",
    "WAYPOINTS_LONLAT",
    "CompositeDemElevationSampler",
    "CorridorPreset",
    "DemElevationSampler",
    "DiskBudgetReport",
    "OblastBuildReport",
    "OblastSectorConfig",
    "build_oblast_level_directory",
    "build_oblast_sectors",
    "check_disk_budget",
    "compute_stratified_oblast_budget",
    "default_oblast_elevation_m",
    "derive_roadside_streetlamps",
    "ensure_corridor_dem",
    "extract_sector_osm_features",
    "load_oblast_config",
    "load_osm_for_bounds",
    "make_dem_elevation_sampler",
    "make_oblast_grid",
    "parse_sector_list",
    "resolve_dem_path",
    "select_corridor_sectors",
    "select_corridors_sectors",
    "verify_oblast_manifest",
]
