"""Deterministic sector cache index, velocity prefetch planner, and LRU budgeter.

All sectors share the single Ivanovo Oblast Transverse Mercator coordinate frame
(``central_meridian = 41.10``, ``latitude_of_origin = 57.00``,
``origin = [40.97393, 56.99987]``) defined in ``configs/ivanovo_shuya_v2.yaml``
and ``configs/golden_sector.yaml``. Pre-generated sectors serve as the local
on-disk storage and build-cache format — replacing live internet fetches in
``TecnaGamer/BeamNG.Earth`` with deterministic, offline sector packs.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ivanovo2beam.gis.projection import BBox, RegionProjection, make_projection
from ivanovo2beam.sectors.grid import SectorBounds, SectorGrid, SectorId

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Iterable

#: Shared Ivanovo Oblast geographic bounding box (~220 x 145 km).
IVANOVO_OBLAST_BBOX = BBox(west=39.00, south=56.10, east=43.20, north=57.80)

#: Shared Transverse Mercator parameters matching production YAML profiles.
DEFAULT_CENTRAL_MERIDIAN: float = 41.10
DEFAULT_LATITUDE_OF_ORIGIN: float = 57.00
DEFAULT_ORIGIN_LON_LAT: tuple[float, float] = (40.97393, 56.99987)

#: Manifest format version for forward-compatible schema validation.
MANIFEST_SCHEMA_VERSION: int = 1


def make_ivanovo_projection() -> RegionProjection:
    """Construct the canonical Ivanovo Oblast Transverse Mercator projection."""
    return make_projection(
        IVANOVO_OBLAST_BBOX,
        origin_lon=DEFAULT_ORIGIN_LON_LAT[0],
        origin_lat=DEFAULT_ORIGIN_LON_LAT[1],
    )


class LodTier(IntEnum):
    """Streaming ring tiers modeled after BeamNG.Earth R0-R3 rings."""

    R0_PHYSICS = 0
    R1_NEAR_VISUAL = 1
    R2_MID_VISUAL = 2
    R3_HORIZON = 3


class SectorState(StrEnum):
    """Lifecycle state of a sector inside the local streaming cache."""

    UNLOADED = "unloaded"
    PREFETCHING = "prefetching"
    LOADED = "loaded"
    PINNED = "pinned"


@dataclass(frozen=True, slots=True)
class SectorAssetRecord:
    """Manifest entry describing one pre-generated on-disk sector pack."""

    sector_id: SectorId
    bounds: SectorBounds
    center_lon_lat: tuple[float, float]
    disk_path: str
    sha256: str
    terrain_bytes: int
    geometry_bytes: int
    vegetation_bytes: int
    navgraph_bytes: int
    estimated_ram_bytes: int
    has_roads: bool = True
    has_buildings: bool = True
    has_railways: bool = False
    has_water: bool = False
    schema_version: int = MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in (
            "terrain_bytes",
            "geometry_bytes",
            "vegetation_bytes",
            "navgraph_bytes",
            "estimated_ram_bytes",
        ):
            val = getattr(self, name)
            if val < 0:
                raise ValueError(f"{name} must be non-negative, got {val}")

    @property
    def key(self) -> str:
        """Canonical string identifier (e.g. ``'sector_x0000_y0000'``)."""
        return str(self.sector_id)

    @property
    def total_disk_bytes(self) -> int:
        """Total compressed/serialized bytes stored on disk for this sector."""
        return (
            self.terrain_bytes
            + self.geometry_bytes
            + self.vegetation_bytes
            + self.navgraph_bytes
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dict."""
        return {
            "bounds": [self.bounds.x0, self.bounds.y0, self.bounds.x1, self.bounds.y1],
            "center_lon_lat": [self.center_lon_lat[0], self.center_lon_lat[1]],
            "disk_path": self.disk_path,
            "estimated_ram_bytes": self.estimated_ram_bytes,
            "geometry_bytes": self.geometry_bytes,
            "has_buildings": self.has_buildings,
            "has_railways": self.has_railways,
            "has_roads": self.has_roads,
            "has_water": self.has_water,
            "navgraph_bytes": self.navgraph_bytes,
            "schema_version": self.schema_version,
            "sector_id": self.key,
            "sha256": self.sha256,
            "terrain_bytes": self.terrain_bytes,
            "vegetation_bytes": self.vegetation_bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SectorAssetRecord:
        """Deserialize a record written by :meth:`to_dict`."""
        x0, y0, x1, y1 = (float(v) for v in data["bounds"])
        lon, lat = (float(v) for v in data["center_lon_lat"])
        return cls(
            sector_id=SectorId.parse(data["sector_id"]),
            bounds=SectorBounds(x0=x0, y0=y0, x1=x1, y1=y1),
            center_lon_lat=(lon, lat),
            disk_path=str(data["disk_path"]),
            sha256=str(data["sha256"]),
            terrain_bytes=int(data["terrain_bytes"]),
            geometry_bytes=int(data["geometry_bytes"]),
            vegetation_bytes=int(data["vegetation_bytes"]),
            navgraph_bytes=int(data["navgraph_bytes"]),
            estimated_ram_bytes=int(data["estimated_ram_bytes"]),
            has_roads=bool(data.get("has_roads", True)),
            has_buildings=bool(data.get("has_buildings", True)),
            has_railways=bool(data.get("has_railways", False)),
            has_water=bool(data.get("has_water", False)),
            schema_version=int(data.get("schema_version", MANIFEST_SCHEMA_VERSION)),
        )


@dataclass(slots=True)
class SectorManifest:
    """Deterministic spatial index of pre-generated sector packs.

    All entries are stored in sorted :class:`SectorId` order so JSON
    serialization is byte-identical across runs and platforms.
    """

    region_id: str
    grid: SectorGrid
    proj_string: str
    origin_lon: float
    origin_lat: float
    schema_version: int = MANIFEST_SCHEMA_VERSION
    _records: dict[SectorId, SectorAssetRecord] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._records = {}

    def add(self, record: SectorAssetRecord) -> None:
        """Insert or replace a sector record, preserving deterministic order."""
        expected = self.grid.bounds_of(record.sector_id)
        if (
            not math.isclose(record.bounds.x0, expected.x0, abs_tol=1e-6)
            or not math.isclose(record.bounds.y0, expected.y0, abs_tol=1e-6)
            or not math.isclose(record.bounds.x1, expected.x1, abs_tol=1e-6)
            or not math.isclose(record.bounds.y1, expected.y1, abs_tol=1e-6)
        ):
            raise ValueError(
                f"record bounds {record.bounds} do not match grid bounds {expected} for {record.sector_id}"
            )
        self._records[record.sector_id] = record

    def get(self, sector_id: SectorId) -> SectorAssetRecord | None:
        """Return the manifest record for ``sector_id`` or ``None``."""
        return self._records.get(sector_id)

    def __getitem__(self, sector_id: SectorId) -> SectorAssetRecord:
        return self._records[sector_id]

    def __contains__(self, sector_id: object) -> bool:
        return sector_id in self._records

    def __len__(self) -> int:
        return len(self._records)

    def sector_ids(self) -> tuple[SectorId, ...]:
        """Return all registered sector IDs in canonical sorted order."""
        return tuple(sorted(self._records.keys()))

    def records(self) -> tuple[SectorAssetRecord, ...]:
        """Return all manifest records in canonical sorted order."""
        return tuple(self._records[sid] for sid in sorted(self._records.keys()))

    def total_disk_bytes(self) -> int:
        """Total on-disk size of every sector in the manifest."""
        return sum(r.total_disk_bytes for r in self._records.values())

    def neighbors_4(self, sector_id: SectorId) -> tuple[SectorId, ...]:
        """Return cardinal (E, N, W, S) adjacent sectors present in the manifest."""
        candidates = (
            SectorId(sector_id.ix + 1, sector_id.iy),
            SectorId(sector_id.ix, sector_id.iy + 1),
            SectorId(sector_id.ix - 1, sector_id.iy),
            SectorId(sector_id.ix, sector_id.iy - 1),
        )
        return tuple(sorted(c for c in candidates if c in self._records))

    def neighbors_8(self, sector_id: SectorId) -> tuple[SectorId, ...]:
        """Return Moore (8-way) adjacent sectors present in the manifest."""
        out: list[SectorId] = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                cand = SectorId(sector_id.ix + dx, sector_id.iy + dy)
                if cand in self._records:
                    out.append(cand)
        return tuple(sorted(out))

    def adjacency_graph(self, *, include_diagonals: bool = False) -> dict[str, tuple[str, ...]]:
        """Build a deterministic adjacency map keyed by sector ID string."""
        graph: dict[str, tuple[str, ...]] = {}
        for sid in self.sector_ids():
            nbrs = self.neighbors_8(sid) if include_diagonals else self.neighbors_4(sid)
            graph[str(sid)] = tuple(str(n) for n in nbrs)
        return graph

    def sectors_in_radius(self, center: SectorId, radius: int) -> tuple[SectorId, ...]:
        """Return registered sectors within Chebyshev ``radius`` of ``center``."""
        return tuple(
            sorted(sid for sid in self.grid.neighbours(center, radius) if sid in self._records)
        )

    def sectors_for_bbox(self, bbox: BBox, projection: RegionProjection) -> tuple[SectorId, ...]:
        """Return registered sectors overlapping geographic ``bbox``."""
        corners = [
            projection.geo_to_world(bbox.west, bbox.south),
            projection.geo_to_world(bbox.east, bbox.south),
            projection.geo_to_world(bbox.east, bbox.north),
            projection.geo_to_world(bbox.west, bbox.north),
        ]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        return tuple(
            sorted(
                sid
                for sid in self.grid.sectors_in_bounds(min(xs), min(ys), max(xs), max(ys))
                if sid in self._records
            )
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize manifest to a deterministic JSON-compatible dict."""
        origin_x, origin_y = self.grid.origin
        return {
            "grid": {
                "origin_x": origin_x,
                "origin_y": origin_y,
                "size_m": self.grid.size_m,
            },
            "origin_lat": self.origin_lat,
            "origin_lon": self.origin_lon,
            "proj_string": self.proj_string,
            "region_id": self.region_id,
            "schema_version": self.schema_version,
            "sector_count": len(self._records),
            "sectors": [r.to_dict() for r in self.records()],
        }

    def to_json(self) -> str:
        """Render compact, strictly deterministic JSON."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SectorManifest:
        """Deserialize a manifest written by :meth:`to_dict`."""
        grid_cfg = data["grid"]
        grid = SectorGrid(
            size_m=float(grid_cfg["size_m"]),
            origin_x=float(grid_cfg["origin_x"]),
            origin_y=float(grid_cfg["origin_y"]),
        )
        manifest = cls(
            region_id=str(data["region_id"]),
            grid=grid,
            proj_string=str(data["proj_string"]),
            origin_lon=float(data["origin_lon"]),
            origin_lat=float(data["origin_lat"]),
            schema_version=int(data.get("schema_version", MANIFEST_SCHEMA_VERSION)),
        )
        for entry in data["sectors"]:
            manifest.add(SectorAssetRecord.from_dict(entry))
        return manifest

    def write_json(self, path: str | Path) -> Path:
        """Write deterministic JSON manifest to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(), encoding="utf-8")
        return target

    @classmethod
    def read_json(cls, path: str | Path) -> SectorManifest:
        """Read manifest JSON from disk."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _synthetic_sha256(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def build_sector_manifest(
    sector_ids: Iterable[SectorId],
    *,
    grid: SectorGrid,
    projection: RegionProjection | None = None,
    region_id: str = "ivanovo_oblast",
    pack_root: str = "cache/sectors",
    default_terrain_bytes: int = 48 * 1024 * 1024,
    default_geometry_bytes: int = 12 * 1024 * 1024,
    default_vegetation_bytes: int = 6 * 1024 * 1024,
    default_navgraph_bytes: int = 1 * 1024 * 1024,
    default_ram_bytes: int = 128 * 1024 * 1024,
) -> SectorManifest:
    """Build a deterministic offline manifest for prototyping or testing."""
    proj = projection if projection is not None else make_ivanovo_projection()
    manifest = SectorManifest(
        region_id=region_id,
        grid=grid,
        proj_string=proj.proj_string,
        origin_lon=proj.origin_lon,
        origin_lat=proj.origin_lat,
    )
    for sid in sorted(set(sector_ids)):
        bounds = grid.bounds_of(sid)
        cx, cy = bounds.center
        lon, lat = proj.world_to_geo(cx, cy)
        disk_path = f"{pack_root.rstrip('/')}/{sid}.rusng_sector"
        manifest.add(
            SectorAssetRecord(
                sector_id=sid,
                bounds=bounds,
                center_lon_lat=(round(lon, 7), round(lat, 7)),
                disk_path=disk_path,
                sha256=_synthetic_sha256(f"{region_id}:{sid}:{grid.size_m}"),
                terrain_bytes=default_terrain_bytes,
                geometry_bytes=default_geometry_bytes,
                vegetation_bytes=default_vegetation_bytes,
                navgraph_bytes=default_navgraph_bytes,
                estimated_ram_bytes=default_ram_bytes,
            )
        )
    return manifest


@dataclass(frozen=True, slots=True)
class PrefetchConfig:
    """Parameters governing velocity-based sector prefetch and LOD rings."""

    active_radius_sectors: int = 1
    r1_radius_sectors: int = 2
    r2_radius_sectors: int = 4
    r3_radius_sectors: int = 6
    min_speed_for_bias_mps: float = 2.0
    prefetch_horizon_s: float = 20.0
    min_lookahead_m: float = 0.0
    max_lookahead_m: float = 8_000.0
    cone_half_angle_deg: float = 45.0
    keep_radius_sectors: int | None = None

    def __post_init__(self) -> None:
        if self.active_radius_sectors < 0:
            raise ValueError("active_radius_sectors must be >= 0")
        if self.r1_radius_sectors < self.active_radius_sectors:
            raise ValueError("r1_radius_sectors must be >= active_radius_sectors")
        if self.r2_radius_sectors < self.r1_radius_sectors:
            raise ValueError("r2_radius_sectors must be >= r1_radius_sectors")
        if self.r3_radius_sectors < self.r2_radius_sectors:
            raise ValueError("r3_radius_sectors must be >= r2_radius_sectors")
        if self.prefetch_horizon_s < 0.0:
            raise ValueError("prefetch_horizon_s must be >= 0")
        if self.max_lookahead_m < self.min_lookahead_m:
            raise ValueError("max_lookahead_m must be >= min_lookahead_m")
        if not (0.0 < self.cone_half_angle_deg <= 180.0):
            raise ValueError("cone_half_angle_deg must be in (0, 180]")


@dataclass(frozen=True, slots=True)
class PrefetchPlan:
    """Deterministic streaming decision produced for a player pose and velocity."""

    center_sector: SectorId
    velocity_xy: tuple[float, float]
    speed_mps: float
    lookahead_distance_m: float
    active_r0: tuple[SectorId, ...]
    prefetch_ordered: tuple[SectorId, ...]
    ring_assignments: dict[SectorId, LodTier]
    unload_candidates: tuple[SectorId, ...]


def _chebyshev_dist(a: SectorId, b: SectorId) -> int:
    return max(abs(a.ix - b.ix), abs(a.iy - b.iy))


def plan_prefetch(
    manifest: SectorManifest,
    world_xy: tuple[float, float],
    velocity_xy: tuple[float, float] = (0.0, 0.0),
    config: PrefetchConfig | None = None,
    *,
    loaded_sectors: Iterable[SectorId] = (),
) -> PrefetchPlan:
    """Compute velocity-biased sector prefetch order and LOD ring assignments.

    Args:
        manifest: Deterministic sector catalog anchored to the shared grid.
        world_xy: Player position ``(x, y)`` in the shared Transverse Mercator frame.
        velocity_xy: Player horizontal velocity ``(vx, vy)`` in m/s.
        config: Ring radii and velocity lookahead tuning.
        loaded_sectors: Sectors currently resident in RAM (used to report
            ``unload_candidates`` outside the keep radius and forward corridor).
    """
    cfg = config if config is not None else PrefetchConfig()
    px, py = float(world_xy[0]), float(world_xy[1])
    vx, vy = float(velocity_xy[0]), float(velocity_xy[1])
    speed = math.hypot(vx, vy)

    grid = manifest.grid
    center = grid.sector_of(px, py)

    if speed >= cfg.min_speed_for_bias_mps:
        lookahead = min(
            cfg.max_lookahead_m,
            max(cfg.min_lookahead_m, speed * cfg.prefetch_horizon_s),
        )
        hx, hy = vx / speed, vy / speed
    else:
        lookahead = 0.0
        hx, hy = 0.0, 0.0

    # Assign LOD tiers radially around player.
    ring_assignments: dict[SectorId, LodTier] = {}
    active_r0_list: list[SectorId] = []
    for sid in manifest.sectors_in_radius(center, cfg.r3_radius_sectors):
        d = _chebyshev_dist(center, sid)
        if d <= cfg.active_radius_sectors:
            ring_assignments[sid] = LodTier.R0_PHYSICS
            active_r0_list.append(sid)
        elif d <= cfg.r1_radius_sectors:
            ring_assignments[sid] = LodTier.R1_NEAR_VISUAL
        elif d <= cfg.r2_radius_sectors:
            ring_assignments[sid] = LodTier.R2_MID_VISUAL
        else:
            ring_assignments[sid] = LodTier.R3_HORIZON

    # Gather forward-cone sectors swept along the velocity ray.
    forward_scores: dict[SectorId, float] = {}
    if lookahead > 0.0:
        cos_limit = math.cos(math.radians(cfg.cone_half_angle_deg))
        step_m = max(grid.size_m * 0.25, 1.0)
        steps = max(1, math.ceil(lookahead / step_m))
        ray_sectors: set[SectorId] = set()
        for i in range(1, steps + 1):
            t = min(lookahead, i * step_m)
            ray_sid = grid.sector_of(px + hx * t, py + hy * t)
            for nbr in manifest.neighbors_8(ray_sid):
                ray_sectors.add(nbr)
            if ray_sid in manifest:
                ray_sectors.add(ray_sid)

        for sid in ray_sectors:
            if sid == center:
                continue
            cx, cy = grid.center_of(sid)
            dx, dy = cx - px, cy - py
            dist = math.hypot(dx, dy)
            if dist <= 1e-6 or dist > lookahead + grid.size_m * 1.5:
                continue
            cos_angle = (dx * hx + dy * hy) / dist
            # Include sectors directly overlapping the ray even at wide angles.
            if cos_angle < cos_limit:
                continue
            # Lower score = higher prefetch priority.
            # Strongly favor sectors closer to player along the heading axis.
            forward_scores[sid] = dist * (1.0 - 0.5 * cos_angle)
            if sid not in ring_assignments:
                ring_assignments[sid] = (
                    LodTier.R1_NEAR_VISUAL
                    if dist <= cfg.r1_radius_sectors * grid.size_m
                    else LodTier.R2_MID_VISUAL
                )

    # Order prefetch list deterministically:
    # 1) Player sector (if present)
    # 2) Forward-cone sectors sorted by directional score (closest ahead first)
    # 3) Remaining R0/R1/R2/R3 sectors sorted by (ring, Euclidean distance, SectorId)
    scored: list[tuple[int, float, int, SectorId]] = []
    for sid, tier in ring_assignments.items():
        if sid == center:
            scored.append((0, 0.0, 0, sid))
            continue
        cx, cy = grid.center_of(sid)
        euclid = math.hypot(cx - px, cy - py)
        if sid in forward_scores:
            scored.append((1, forward_scores[sid], int(tier), sid))
        elif tier == LodTier.R0_PHYSICS:
            scored.append((2, euclid, int(tier), sid))
        else:
            scored.append((3 + int(tier), euclid, int(tier), sid))

    scored.sort()
    prefetch_ordered = tuple(item[3] for item in scored)

    # Determine unload candidates outside keep radius and outside forward prefetch cone.
    keep_radius = (
        cfg.keep_radius_sectors
        if cfg.keep_radius_sectors is not None
        else max(cfg.r1_radius_sectors, cfg.active_radius_sectors + 1)
    )
    unload_list: list[SectorId] = []
    for sid in sorted(set(loaded_sectors)):
        if sid in active_r0_list or sid in forward_scores:
            continue
        if _chebyshev_dist(center, sid) > keep_radius:
            unload_list.append(sid)

    return PrefetchPlan(
        center_sector=center,
        velocity_xy=(vx, vy),
        speed_mps=speed,
        lookahead_distance_m=lookahead,
        active_r0=tuple(sorted(active_r0_list)),
        prefetch_ordered=prefetch_ordered,
        ring_assignments=dict(sorted(ring_assignments.items())),
        unload_candidates=tuple(unload_list),
    )


@dataclass(frozen=True, slots=True)
class CacheLoadResult:
    """Outcome of loading one sector into :class:`SectorLRUCache`."""

    sector_id: SectorId
    already_resident: bool
    evicted: tuple[SectorId, ...]
    used_bytes: int
    budget_bytes: int
    over_budget: bool


@dataclass(frozen=True, slots=True)
class HandoffReport:
    """Summary of transitioning the active cache window from one sector to another."""

    from_sector: SectorId
    to_sector: SectorId
    newly_loaded: tuple[SectorId, ...]
    evicted: tuple[SectorId, ...]
    pinned: tuple[SectorId, ...]
    resident: tuple[SectorId, ...]
    used_bytes: int
    budget_bytes: int
    over_budget: bool


class SectorLRUCache:
    """Memory-budgeted LRU cache with pinned active/physics sectors.

    Pinned sectors represent the player's current sector and immediately
    adjacent active collision sectors; they are never evicted automatically.
    """

    def __init__(self, budget_bytes: int) -> None:
        if budget_bytes <= 0:
            raise ValueError(f"budget_bytes must be positive, got {budget_bytes}")
        self._budget_bytes = int(budget_bytes)
        self._entries: OrderedDict[SectorId, SectorAssetRecord] = OrderedDict()
        self._pinned: set[SectorId] = set()
        self._used_bytes: int = 0
        self._peak_bytes: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0

    @property
    def budget_bytes(self) -> int:
        return self._budget_bytes

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    @property
    def peak_bytes(self) -> int:
        return self._peak_bytes

    @property
    def utilization(self) -> float:
        return self._used_bytes / self._budget_bytes

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @property
    def evictions(self) -> int:
        return self._evictions

    def __contains__(self, sector_id: object) -> bool:
        return sector_id in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def resident_ids(self) -> tuple[SectorId, ...]:
        """Return resident sector IDs ordered from LRU (oldest) to MRU (newest)."""
        return tuple(self._entries.keys())

    def pinned_ids(self) -> tuple[SectorId, ...]:
        """Return currently pinned sector IDs in sorted order."""
        return tuple(sorted(self._pinned))

    def state_of(self, sector_id: SectorId) -> SectorState:
        """Return lifecycle state of ``sector_id`` in this cache."""
        if sector_id not in self._entries:
            return SectorState.UNLOADED
        if sector_id in self._pinned:
            return SectorState.PINNED
        return SectorState.LOADED

    def touch(self, sector_id: SectorId) -> bool:
        """Promote ``sector_id`` to MRU if resident. Returns ``True`` on hit."""
        if sector_id not in self._entries:
            self._misses += 1
            return False
        self._entries.move_to_end(sector_id)
        self._hits += 1
        return True

    def pin(self, sector_id: SectorId) -> None:
        """Pin a resident sector so it cannot be evicted."""
        if sector_id not in self._entries:
            raise KeyError(f"cannot pin unloaded sector {sector_id}")
        self._pinned.add(sector_id)
        self._entries.move_to_end(sector_id)

    def unpin(self, sector_id: SectorId) -> None:
        """Unpin a sector so it becomes eligible for LRU eviction."""
        self._pinned.discard(sector_id)

    def set_pinned_set(self, sector_ids: Iterable[SectorId]) -> None:
        """Replace the pinned set with the resident subset of ``sector_ids``."""
        self._pinned = {sid for sid in sector_ids if sid in self._entries}
        for sid in sorted(self._pinned):
            self._entries.move_to_end(sid)

    def unload(self, sector_id: SectorId, *, force: bool = False) -> bool:
        """Explicitly unload ``sector_id`` if present and unpinned (or ``force=True``)."""
        record = self._entries.get(sector_id)
        if record is None:
            return False
        if sector_id in self._pinned and not force:
            return False
        del self._entries[sector_id]
        self._pinned.discard(sector_id)
        self._used_bytes -= record.estimated_ram_bytes
        self._evictions += 1
        return True

    def evict_for(self, needed_bytes: int) -> tuple[SectorId, ...]:
        """Evict LRU unpinned sectors until ``used_bytes + needed_bytes <= budget_bytes``."""
        evicted: list[SectorId] = []
        if self._used_bytes + needed_bytes <= self._budget_bytes:
            return ()
        for sid in list(self._entries.keys()):
            if self._used_bytes + needed_bytes <= self._budget_bytes:
                break
            if sid in self._pinned:
                continue
            record = self._entries.pop(sid)
            self._used_bytes -= record.estimated_ram_bytes
            self._evictions += 1
            evicted.append(sid)
        return tuple(evicted)

    def load(self, record: SectorAssetRecord, *, pinned: bool = False) -> CacheLoadResult:
        """Load or touch ``record``, evicting LRU unpinned sectors to stay within budget."""
        sid = record.sector_id
        if sid in self._entries:
            self._hits += 1
            prev = self._entries[sid]
            delta_bytes = record.estimated_ram_bytes - prev.estimated_ram_bytes
            evicted = self.evict_for(max(0, delta_bytes)) if delta_bytes > 0 else ()
            self._entries[sid] = record
            self._entries.move_to_end(sid)
            self._used_bytes += delta_bytes
            if pinned:
                self._pinned.add(sid)
            self._peak_bytes = max(self._peak_bytes, self._used_bytes)
            return CacheLoadResult(
                sector_id=sid,
                already_resident=True,
                evicted=evicted,
                used_bytes=self._used_bytes,
                budget_bytes=self._budget_bytes,
                over_budget=self._used_bytes > self._budget_bytes,
            )

        self._misses += 1
        evicted = self.evict_for(record.estimated_ram_bytes)
        self._entries[sid] = record
        self._used_bytes += record.estimated_ram_bytes
        if pinned:
            self._pinned.add(sid)
        self._peak_bytes = max(self._peak_bytes, self._used_bytes)
        return CacheLoadResult(
            sector_id=sid,
            already_resident=False,
            evicted=evicted,
            used_bytes=self._used_bytes,
            budget_bytes=self._budget_bytes,
            over_budget=self._used_bytes > self._budget_bytes,
        )

    def handoff(
        self,
        manifest: SectorManifest,
        from_sector: SectorId,
        to_sector: SectorId,
        plan: PrefetchPlan,
        *,
        pin_active_r0: bool = True,
        load_ordered_limit: int | None = None,
    ) -> HandoffReport:
        """Execute a deterministic sector-to-sector cache handoff.

        Pins the destination sector (and optionally its ``active_r0`` neighbors),
        unloads stale sectors outside the new keep window if needed, and loads
        sectors from ``plan.prefetch_ordered`` while respecting ``budget_bytes``.
        """
        new_pin_targets: set[SectorId] = {to_sector}
        if pin_active_r0:
            new_pin_targets.update(plan.active_r0)

        # Release old pins that are no longer in the destination active window.
        for sid in list(self._pinned):
            if sid not in new_pin_targets:
                self._pinned.discard(sid)

        newly_loaded: list[SectorId] = []
        evicted: list[SectorId] = []

        # Explicitly unload candidates that are far behind before inserting new ones.
        for stale in plan.unload_candidates:
            if stale not in new_pin_targets and self.unload(stale):
                evicted.append(stale)

        # Load pinned targets first so active physics never misses memory budget.
        ordered_candidates: list[SectorId] = []
        seen: set[SectorId] = set()
        if to_sector in manifest:
            ordered_candidates.append(to_sector)
            seen.add(to_sector)
        for sid in plan.active_r0:
            if sid not in seen and sid in manifest:
                ordered_candidates.append(sid)
                seen.add(sid)

        extras = list(plan.prefetch_ordered)
        if load_ordered_limit is not None:
            extras = extras[:load_ordered_limit]
        for sid in extras:
            if sid not in seen and sid in manifest:
                ordered_candidates.append(sid)
                seen.add(sid)

        for sid in ordered_candidates:
            rec = manifest[sid]
            must_pin = sid in new_pin_targets
            # Skip optional prefetch sectors that would exceed budget without evicting pins.
            if (
                not must_pin
                and sid not in self._entries
                and self._used_bytes + rec.estimated_ram_bytes > self._budget_bytes
            ):
                freeable = sum(
                    r.estimated_ram_bytes
                    for s, r in self._entries.items()
                    if s not in self._pinned and s not in new_pin_targets
                )
                if self._used_bytes - freeable + rec.estimated_ram_bytes > self._budget_bytes:
                    continue
            res = self.load(rec, pinned=must_pin)
            if not res.already_resident:
                newly_loaded.append(sid)
            evicted.extend(res.evicted)

        return HandoffReport(
            from_sector=from_sector,
            to_sector=to_sector,
            newly_loaded=tuple(newly_loaded),
            evicted=tuple(evicted),
            pinned=self.pinned_ids(),
            resident=self.resident_ids(),
            used_bytes=self._used_bytes,
            budget_bytes=self._budget_bytes,
            over_budget=self._used_bytes > self._budget_bytes,
        )

    def stats(self) -> dict[str, int | float]:
        """Return diagnostic cache metrics."""
        return {
            "resident_count": len(self._entries),
            "pinned_count": len(self._pinned),
            "used_bytes": self._used_bytes,
            "peak_bytes": self._peak_bytes,
            "budget_bytes": self._budget_bytes,
            "utilization": self.utilization,
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
        }
