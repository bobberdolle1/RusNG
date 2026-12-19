"""Shared World Integrity spatial keepout index for RusNG.

Provides a unified, deterministic geometric and elevation-aware keepout engine
shared across vegetation placement, urban props, signage, courtyards, AZS sites,
and World Integrity validators.

Covered keepout categories:
- ``water``: standing waterbodies (properly reading ``WaterBody.outer_ring`` and
  respecting ``WaterBody.inner_rings`` dry islands!) + linear river/canal/stream
  channels buffered by actual ``width_m / 2 + bank_margin_m``.
- ``flooded_bank``: deterministic elevation guard rejecting points near water
  whose terrain Z sits at or below ``local_water_z + flood_margin_m`` (default
  ``0.35 m``) so coarse 4 m DEM shoreline sag never places objects underwater.
- ``road`` / ``bridge``: carriageways + shoulders + sidewalks + safety margin.
- ``sidewalk`` / ``hardscape``: sidewalks, pedestrian plazas, driveways, aprons.
- ``railway``: 1520 mm railway embankments and clearance envelopes.
- ``building``: building footprints + wall/eaves clearance.
- ``azs``: fuel station canopies, pump islands, and paved forecourts.
- ``playground``: playgrounds and sports pitches.
- ``parking``: parking lots and parking entrances.
- ``sightline``: intersection sight triangles and crosswalk clearance zones.
- ``exclusion``: custom caller-supplied exclusion polygons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from shapely import STRtree
from shapely import points as shapely_points
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.validation import make_valid

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Iterable, Sequence

#: Default shoreline / riverbank clearance outside the water boundary (m).
DEFAULT_WATER_BANK_MARGIN_M = 2.5

#: Default minimum height above local water_z required near shorelines (m).
DEFAULT_FLOOD_MARGIN_M = 0.35

#: Horizontal search radius around waterbodies/rivers for flooded-bank Z checks (m).
DEFAULT_FLOOD_SEARCH_RADIUS_M = 12.0


class KeepoutCategory:
    """Canonical keepout category identifiers."""

    WATER = "water"
    FLOODED_BANK = "flooded_bank"
    ROAD = "road"
    BRIDGE = "bridge"
    SIDEWALK = "sidewalk"
    HARDSCAPE = "hardscape"
    RAILWAY = "railway"
    BUILDING = "building"
    AZS = "azs"
    PLAYGROUND = "playground"
    PARKING = "parking"
    SIGHTLINE = "sightline"
    EXCLUSION = "exclusion"

    ALL: tuple[str, ...] = (
        WATER,
        FLOODED_BANK,
        ROAD,
        BRIDGE,
        SIDEWALK,
        HARDSCAPE,
        RAILWAY,
        BUILDING,
        AZS,
        PLAYGROUND,
        PARKING,
        SIGHTLINE,
        EXCLUSION,
    )


@dataclass(frozen=True, slots=True)
class KeepoutViolation:
    """One detected keepout violation for diagnostics or World Integrity QA."""

    index: int
    x: float
    y: float
    category: str
    detail: str = ""


def geom_to_polygons(geom: Any) -> list[Polygon]:
    """Extract valid non-empty ``Polygon`` parts from any Shapely geometry."""
    if geom is None or getattr(geom, "is_empty", True):
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 0.0 else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty and g.area > 0.0]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(geom_to_polygons(g))
        return out
    return []


def _to_ring_array(raw: Any) -> np.ndarray | None:
    """Coerce a ring-like object to an ``(N, 2)`` float64 array when valid."""
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 2:
        return None
    return arr[:, :2]


def extract_water_polygons(water_obj: Any) -> list[Polygon]:
    """Extract polygonal water geometry preserving island holes.

    Supports:
    - :class:`ivanovo2beam.water.extract.WaterBody` (``outer_ring`` + ``inner_rings``);
    - legacy / mock objects using ``ring`` (and optional ``holes`` / ``inner_rings``);
    - Shapely ``Polygon`` / ``MultiPolygon``;
    - raw ``(N, 2)`` coordinate arrays.
    """
    if water_obj is None:
        return []

    if isinstance(water_obj, (Polygon, MultiPolygon)):
        geom: Any = water_obj if water_obj.is_valid else make_valid(water_obj)
        return geom_to_polygons(geom)

    if hasattr(water_obj, "polygon") and water_obj.polygon is not None:
        raw_poly = water_obj.polygon
        if isinstance(raw_poly, (Polygon, MultiPolygon)):
            geom = raw_poly if raw_poly.is_valid else make_valid(raw_poly)
            return geom_to_polygons(geom)

    outer_raw = getattr(water_obj, "outer_ring", None)
    if outer_raw is None:
        outer_raw = getattr(water_obj, "ring", None)
    if outer_raw is None and isinstance(water_obj, np.ndarray):
        outer_raw = water_obj

    outer_arr = _to_ring_array(outer_raw)
    if outer_arr is None:
        return []

    raw_holes = getattr(water_obj, "inner_rings", None)
    if not raw_holes:
        raw_holes = getattr(water_obj, "holes", None)
    holes: list[np.ndarray] = []
    if raw_holes:
        for h in raw_holes:
            h_arr = _to_ring_array(h)
            if h_arr is not None:
                holes.append(h_arr)

    poly: Any = Polygon(outer_arr, holes=holes)
    if not poly.is_valid:
        poly = make_valid(poly)
    return geom_to_polygons(poly)


def extract_polygon_list(item: Any, *, margin_m: float = 0.0) -> list[Polygon]:
    """Convert any polygon-like item (Shapely, ring, outer_ring, bbox tuple, ndarray) into Polygons."""
    if item is None:
        return []

    geom: Any = None
    if isinstance(item, (Polygon, MultiPolygon)) or hasattr(item, "geom_type"):
        geom = item
    elif hasattr(item, "polygon") and item.polygon is not None:
        geom = item.polygon
    elif getattr(item, "outer_ring", None) is not None:
        polys = extract_water_polygons(item)
        if not polys:
            return []
        if margin_m != 0.0:
            out: list[Polygon] = []
            for p in polys:
                out.extend(geom_to_polygons(p.buffer(margin_m)))
            return out
        return polys
    else:
        ring = getattr(item, "ring", None)
        if ring is None:
            ring = item
        arr = _to_ring_array(ring)
        if arr is not None:
            raw_holes = getattr(item, "holes", None) or getattr(item, "inner_rings", None) or ()
            holes = [h_arr for h in raw_holes if (h_arr := _to_ring_array(h)) is not None]
            geom = Polygon(arr, holes=holes)

    if geom is None or getattr(geom, "is_empty", True):
        return []
    if not getattr(geom, "is_valid", True):
        geom = make_valid(geom)
    if margin_m != 0.0:
        geom = geom.buffer(margin_m)
    return geom_to_polygons(geom)


def build_water_keepout_polygons(
    water: Sequence[Any] | None,
    *,
    bank_margin_m: float = DEFAULT_WATER_BANK_MARGIN_M,
) -> list[Polygon]:
    """Build buffered keepout polygons for standing waterbodies (preserving dry islands) & rivers.

    Buffering a holed ``Polygon(outer_ring, holes=inner_rings)`` by ``bank_margin_m``
    expands the outer shoreline outward by ``bank_margin_m`` AND shrinks island holes
    inward by ``bank_margin_m``: the entire water annulus plus shoreline margins are
    blocked while dry interiors of large islands remain open for trees.
    """
    if not water:
        return []
    margin = max(0.0, float(bank_margin_m))
    geoms: list[Polygon] = []
    seen_ids: set[int] = set()

    for w in water:
        if w is None:
            continue
        wid = id(w)
        if wid in seen_ids:
            continue
        seen_ids.add(wid)

        for poly in extract_water_polygons(w):
            buf = poly.buffer(margin) if margin > 0.0 else poly
            geoms.extend(geom_to_polygons(buf))

        pts = getattr(w, "points", None)
        if pts is not None and len(pts) >= 2:
            width_m = float(getattr(w, "width_m", 8.0) or 8.0)
            line = LineString([(float(p[0]), float(p[1])) for p in pts])
            if not line.is_empty and line.length > 0.0:
                geoms.extend(geom_to_polygons(line.buffer(width_m * 0.5 + margin)))

    return geoms


def _extract_scalar_water_z(obj: Any) -> float | None:
    """Return finite scalar water surface Z from a WaterBody-like object, or None."""
    raw = getattr(obj, "z_water", None)
    if raw is None:
        raw = getattr(obj, "water_z", None)
    if raw is None or isinstance(raw, (list, tuple, np.ndarray)):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _extract_river_z_profile(obj: Any, n_pts: int) -> np.ndarray | None:
    """Return finite ``(n_pts,)`` water surface Z array for a RiverChannel-like object."""
    raw = getattr(obj, "z_water", None)
    if raw is None:
        raw = getattr(obj, "water_z", None)
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return np.full(n_pts, val, dtype=np.float64) if math.isfinite(val) else None
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 0 and math.isfinite(float(arr)):
        return np.full(n_pts, float(arr), dtype=np.float64)
    if arr.shape == (n_pts,) and np.all(np.isfinite(arr)):
        return arr
    return None


@dataclass(slots=True)
class _WaterSurfaceEntry:
    """Internal water surface elevation record indexed by spatial envelope."""

    envelope: Polygon
    kind: str  # "body" or "river"
    z_const: float = 0.0
    line: LineString | None = None
    cum_s: np.ndarray | None = None
    z_profile: np.ndarray | None = None


class WaterElevationGuard:
    """Deterministic elevation guard rejecting flooded or sagging banks near water.

    For any candidate ``(x, y, z)`` within ``search_radius_m`` of a waterbody
    (including island shorelines) or river channel that carries a known ``z_water``,
    rejects the point whenever ``z <= local_water_z + flood_margin_m``.
    """

    def __init__(
        self,
        water: Sequence[Any] | None = None,
        *,
        flood_margin_m: float = DEFAULT_FLOOD_MARGIN_M,
        search_radius_m: float = DEFAULT_FLOOD_SEARCH_RADIUS_M,
    ) -> None:
        self.flood_margin_m = float(flood_margin_m)
        self.search_radius_m = max(0.0, float(search_radius_m))
        self._entries: list[_WaterSurfaceEntry] = []
        self._tree: STRtree | None = None
        if water:
            self.add_water(water)

    @property
    def has_surfaces(self) -> bool:
        """True when at least one water surface with known ``z_water`` is indexed."""
        return bool(self._entries)

    def add_water(self, water: Sequence[Any]) -> None:
        """Index waterbodies and rivers that expose numeric ``z_water`` / ``water_z``."""
        seen: set[int] = set()
        added = False
        sr = self.search_radius_m

        for w in water:
            if w is None or id(w) in seen:
                continue
            seen.add(id(w))

            # 1. Standing waterbody (envelope covers outer boundary + island interiors/banks)
            z_body = _extract_scalar_water_z(w)
            if z_body is not None:
                polys = extract_water_polygons(w)
                for p in polys:
                    # Use exterior hull buffered by search_radius_m so low islands AND outer
                    # sagging banks are both checked against the lake's water_z.
                    ext_poly: Any = Polygon(p.exterior.coords)
                    if not ext_poly.is_valid:
                        ext_poly = make_valid(ext_poly)
                    env_geom = ext_poly.buffer(sr) if sr > 0.0 else ext_poly
                    for env in geom_to_polygons(env_geom):
                        self._entries.append(
                            _WaterSurfaceEntry(envelope=env, kind="body", z_const=z_body)
                        )
                        added = True

            # 2. Linear river/canal/stream with longitudinal z_water profile
            pts = getattr(w, "points", None)
            if pts is not None and len(pts) >= 2:
                pts_arr = np.asarray(pts, dtype=np.float64)[:, :2]
                z_prof = _extract_river_z_profile(w, pts_arr.shape[0])
                if z_prof is not None:
                    line = LineString([(float(p[0]), float(p[1])) for p in pts_arr])
                    if not line.is_empty and line.length > 0.0:
                        width_m = float(getattr(w, "width_m", 8.0) or 8.0)
                        deltas = np.diff(pts_arr, axis=0)
                        seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
                        cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
                        env_geom = line.buffer(width_m * 0.5 + sr)
                        for env in geom_to_polygons(env_geom):
                            self._entries.append(
                                _WaterSurfaceEntry(
                                    envelope=env,
                                    kind="river",
                                    line=line,
                                    cum_s=cum_s,
                                    z_profile=z_prof,
                                )
                            )
                            added = True

        if added:
            self._tree = STRtree([e.envelope for e in self._entries])

    def _entry_water_z(self, entry: _WaterSurfaceEntry, pt: Point) -> float:
        if entry.kind == "body" or entry.line is None or entry.cum_s is None or entry.z_profile is None:
            return entry.z_const
        s = float(entry.line.project(pt))
        return float(np.interp(s, entry.cum_s, entry.z_profile))

    def water_elevation_at(self, x: float, y: float) -> float | None:
        """Return highest local water surface elevation near ``(x, y)``, or ``None``."""
        if self._tree is None:
            return None
        pt = Point(float(x), float(y))
        hits = self._tree.query(pt, predicate="intersects")
        if len(hits) == 0:
            return None
        max_wz: float | None = None
        for idx in hits:
            wz = self._entry_water_z(self._entries[int(idx)], pt)
            if max_wz is None or wz > max_wz:
                max_wz = wz
        return max_wz

    def is_flooded(
        self,
        x: float,
        y: float,
        z: float,
        *,
        flood_margin_m: float | None = None,
    ) -> bool:
        """Return True if ``(x, y, z)`` sits at or below ``local_water_z + flood_margin_m``."""
        if self._tree is None or not math.isfinite(z):
            return False
        wz = self.water_elevation_at(x, y)
        if wz is None:
            return False
        margin = self.flood_margin_m if flood_margin_m is None else float(flood_margin_m)
        return float(z) <= wz + margin

    def filter_dry_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        zs: np.ndarray,
        *,
        flood_margin_m: float | None = None,
    ) -> np.ndarray:
        """Return boolean mask (True = dry/safe, False = flooded bank) for candidate arrays."""
        n = int(xs.size)
        dry = np.ones(n, dtype=bool)
        if n == 0 or self._tree is None:
            return dry

        margin = self.flood_margin_m if flood_margin_m is None else float(flood_margin_m)
        pts = shapely_points(xs, ys)
        hits = self._tree.query(pts, predicate="intersects")
        if hits.shape[1] == 0:
            return dry

        pt_indices = hits[0]
        entry_indices = hits[1]
        for k in range(pt_indices.size):
            pi = int(pt_indices[k])
            if not dry[pi]:
                continue
            z_val = float(zs[pi])
            if not math.isfinite(z_val):
                continue
            entry = self._entries[int(entry_indices[k])]
            wz = self._entry_water_z(entry, pts[pi])
            if z_val <= wz + margin:
                dry[pi] = False

        return dry


class SpatialKeepoutIndex:
    """Unified multi-category spatial & elevation keepout index for World Integrity.

    Can be populated incrementally via category helpers or built in one shot with
    :meth:`from_scene`. Queries run in O(log N) via per-category Shapely ``STRtree``
    indices and optional flooded-bank Z checks.
    """

    def __init__(
        self,
        *,
        flood_margin_m: float = DEFAULT_FLOOD_MARGIN_M,
        flood_search_radius_m: float = DEFAULT_FLOOD_SEARCH_RADIUS_M,
    ) -> None:
        self._polys: dict[str, list[Polygon]] = {}
        self._trees: dict[str, STRtree] = {}
        self._dirty: set[str] = set()
        self.water_guard = WaterElevationGuard(
            flood_margin_m=flood_margin_m,
            search_radius_m=flood_search_radius_m,
        )

    def _append_category(self, category: str, polys: Iterable[Polygon]) -> int:
        bucket = self._polys.setdefault(category, [])
        before = len(bucket)
        for p in polys:
            if isinstance(p, Polygon) and not p.is_empty and p.area > 0.0:
                bucket.append(p)
        added = len(bucket) - before
        if added > 0:
            self._dirty.add(category)
        return added

    def _get_tree(self, category: str) -> STRtree | None:
        if category in self._dirty:
            polys = self._polys.get(category)
            if polys:
                self._trees[category] = STRtree(polys)
            else:
                self._trees.pop(category, None)
            self._dirty.discard(category)
        return self._trees.get(category)

    def add_polygons(
        self,
        category: str,
        items: Sequence[Any] | None,
        *,
        margin_m: float = 0.0,
    ) -> int:
        """Add generic polygonal items under ``category`` with optional outward buffer."""
        if not items:
            return 0
        collected: list[Polygon] = []
        for item in items:
            collected.extend(extract_polygon_list(item, margin_m=margin_m))
        return self._append_category(category, collected)

    def add_water(
        self,
        water: Sequence[Any] | None,
        *,
        bank_margin_m: float = DEFAULT_WATER_BANK_MARGIN_M,
    ) -> int:
        """Add standing waterbodies (outer_ring + inner_rings) & rivers + elevation guard."""
        if not water:
            return 0
        self.water_guard.add_water(water)
        polys = build_water_keepout_polygons(water, bank_margin_m=bank_margin_m)
        return self._append_category(KeepoutCategory.WATER, polys)

    def add_roads(
        self,
        roads: Sequence[Any] | None,
        *,
        margin_m: float = 2.6,
        bridge_margin_m: float = 6.5,
    ) -> int:
        """Add road & bridge corridors (carriageway + shoulders + sidewalks + safety margin)."""
        if not roads:
            return 0
        road_polys: list[Polygon] = []
        bridge_polys: list[Polygon] = []
        for road in roads:
            if road is None or getattr(road, "tunnel", False):
                continue
            pts = getattr(road, "points", None)
            if pts is None and isinstance(road, (list, tuple)):
                pts = road
            if pts is None or len(pts) < 2:
                continue
            line = LineString([(float(p[0]), float(p[1])) for p in pts])
            if line.is_empty or line.length <= 0.0:
                continue
            width_m = float(getattr(road, "width_m", 6.0) or 6.0)
            half_w = float(getattr(road, "half_width_m", None) or (width_m * 0.5))
            shoulder_m = float(getattr(road, "shoulder_width_m", 0.0) or 0.0)
            sidewalk_m = float(getattr(road, "sidewalk_width_m", 0.0) or 0.0)
            is_bridge = bool(getattr(road, "bridge", False))
            extra = bridge_margin_m if is_bridge else margin_m
            buf_polys = geom_to_polygons(line.buffer(half_w + shoulder_m + sidewalk_m + extra))
            if is_bridge:
                bridge_polys.extend(buf_polys)
            else:
                road_polys.extend(buf_polys)
        return self._append_category(KeepoutCategory.ROAD, road_polys) + self._append_category(
            KeepoutCategory.BRIDGE, bridge_polys
        )

    def add_railways(
        self,
        railways: Sequence[Any] | None,
        *,
        clearance_half_width_m: float = 4.5,
    ) -> int:
        """Add 1520 mm railway corridor keepouts."""
        if not railways:
            return 0
        rail_polys: list[Polygon] = []
        for rail in railways:
            if rail is None or getattr(rail, "tunnel", False):
                continue
            pts = getattr(rail, "points", None)
            if pts is None and isinstance(rail, (list, tuple)):
                pts = rail
            if pts is None or len(pts) < 2:
                continue
            line = LineString([(float(p[0]), float(p[1])) for p in pts])
            if line.is_empty or line.length <= 0.0:
                continue
            rail_w = float(getattr(rail, "width_m", 0.0) or 0.0)
            hw = max(float(clearance_half_width_m), rail_w * 0.5 + 2.5)
            rail_polys.extend(geom_to_polygons(line.buffer(hw)))
        return self._append_category(KeepoutCategory.RAILWAY, rail_polys)

    def add_buildings(
        self,
        buildings: Sequence[Any] | None,
        *,
        margin_m: float = 2.0,
    ) -> int:
        """Add building footprint keepouts with wall/eaves clearance."""
        return self.add_polygons(KeepoutCategory.BUILDING, buildings, margin_m=margin_m)

    def add_sidewalks(
        self,
        sidewalks: Sequence[Any] | None,
        *,
        margin_m: float = 0.9,
    ) -> int:
        """Add sidewalk / hardscape polygon keepouts."""
        return self.add_polygons(KeepoutCategory.SIDEWALK, sidewalks, margin_m=margin_m)

    def add_azs_sites(
        self,
        azs_sites: Sequence[Any] | None,
        *,
        margin_m: float = 1.2,
    ) -> int:
        """Add AZS / fuel station canopy and paved forecourt keepouts."""
        return self.add_polygons(KeepoutCategory.AZS, azs_sites, margin_m=margin_m)

    def add_playgrounds(
        self,
        playgrounds: Sequence[Any] | None,
        *,
        margin_m: float = 1.0,
    ) -> int:
        """Add playground and sports pitch keepouts."""
        return self.add_polygons(KeepoutCategory.PLAYGROUND, playgrounds, margin_m=margin_m)

    def add_parking(
        self,
        parking_sites: Sequence[Any] | None,
        *,
        margin_m: float = 1.0,
    ) -> int:
        """Add parking lot and parking entrance keepouts."""
        return self.add_polygons(KeepoutCategory.PARKING, parking_sites, margin_m=margin_m)

    def add_sightlines(
        self,
        sightline_geoms: Sequence[Any] | None,
    ) -> int:
        """Add intersection sight triangles and crosswalk visibility zones."""
        return self.add_polygons(KeepoutCategory.SIGHTLINE, sightline_geoms, margin_m=0.0)

    def add_exclusion_polygons(
        self,
        polygons: Sequence[Any] | None,
        *,
        margin_m: float = 1.0,
    ) -> int:
        """Add arbitrary custom exclusion polygons (courtyard pads, plazas, utilities)."""
        return self.add_polygons(KeepoutCategory.EXCLUSION, polygons, margin_m=margin_m)

    @classmethod
    def from_scene(
        cls,
        *,
        roads: Sequence[Any] | None = None,
        railways: Sequence[Any] | None = None,
        buildings: Sequence[Any] | None = None,
        water: Sequence[Any] | None = None,
        sidewalks: Sequence[Any] | None = None,
        azs_sites: Sequence[Any] | None = None,
        playgrounds: Sequence[Any] | None = None,
        parking_sites: Sequence[Any] | None = None,
        sightlines: Sequence[Any] | None = None,
        exclusion_polygons: Sequence[Any] | None = None,
        water_bank_margin_m: float = DEFAULT_WATER_BANK_MARGIN_M,
        flood_margin_m: float = DEFAULT_FLOOD_MARGIN_M,
        flood_search_radius_m: float = DEFAULT_FLOOD_SEARCH_RADIUS_M,
        road_margin_m: float = 2.6,
        bridge_margin_m: float = 6.5,
        building_margin_m: float = 2.0,
        sidewalk_margin_m: float = 0.9,
        exclusion_margin_m: float = 1.0,
    ) -> SpatialKeepoutIndex:
        """Build a populated :class:`SpatialKeepoutIndex` from scene components."""
        idx = cls(
            flood_margin_m=flood_margin_m,
            flood_search_radius_m=flood_search_radius_m,
        )
        idx.add_water(water, bank_margin_m=water_bank_margin_m)
        idx.add_roads(roads, margin_m=road_margin_m, bridge_margin_m=bridge_margin_m)
        idx.add_railways(railways)
        idx.add_buildings(buildings, margin_m=building_margin_m)
        idx.add_sidewalks(sidewalks, margin_m=sidewalk_margin_m)
        idx.add_azs_sites(azs_sites)
        idx.add_playgrounds(playgrounds)
        idx.add_parking(parking_sites)
        idx.add_sightlines(sightlines)
        idx.add_exclusion_polygons(exclusion_polygons, margin_m=exclusion_margin_m)
        return idx

    def _active_categories(self, categories: Sequence[str] | None) -> tuple[str, ...]:
        if categories is not None:
            return tuple(categories)
        ordered = [c for c in KeepoutCategory.ALL if c in self._polys or c == KeepoutCategory.FLOODED_BANK]
        for c in self._polys:
            if c not in ordered:
                ordered.append(c)
        return tuple(ordered)

    def check_point(
        self,
        x: float,
        y: float,
        *,
        z: float | None = None,
        categories: Sequence[str] | None = None,
    ) -> tuple[bool, str | None]:
        """Return ``(is_clear, blocking_category)`` for world point ``(x, y[, z])``."""
        pt = Point(float(x), float(y))
        active = self._active_categories(categories)

        for cat in active:
            if cat == KeepoutCategory.FLOODED_BANK:
                if z is not None and self.water_guard.is_flooded(x, y, z):
                    return False, KeepoutCategory.FLOODED_BANK
                continue
            tree = self._get_tree(cat)
            if tree is not None and len(tree.query(pt, predicate="intersects")) > 0:
                return False, cat
        return True, None

    def is_clear(
        self,
        x: float,
        y: float,
        *,
        z: float | None = None,
        categories: Sequence[str] | None = None,
    ) -> bool:
        """Return True if ``(x, y[, z])`` does not violate any active keepout category."""
        ok, _ = self.check_point(x, y, z=z, categories=categories)
        return ok

    def filter_points(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        *,
        zs: np.ndarray | None = None,
        categories: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Vectorized keepout filter returning a boolean mask (True = clear)."""
        xs_arr = np.asarray(xs, dtype=np.float64)
        ys_arr = np.asarray(ys, dtype=np.float64)
        n = int(xs_arr.size)
        keep = np.ones(n, dtype=bool)
        if n == 0:
            return keep

        zs_arr = np.asarray(zs, dtype=np.float64) if zs is not None else None
        active = self._active_categories(categories)

        for cat in active:
            idx_cur = np.flatnonzero(keep)
            if idx_cur.size == 0:
                break
            if cat == KeepoutCategory.FLOODED_BANK:
                if zs_arr is not None and self.water_guard.has_surfaces:
                    dry = self.water_guard.filter_dry_batch(
                        xs_arr[idx_cur], ys_arr[idx_cur], zs_arr[idx_cur]
                    )
                    keep[idx_cur[~dry]] = False
                continue
            tree = self._get_tree(cat)
            if tree is None:
                continue
            pts = shapely_points(xs_arr[idx_cur], ys_arr[idx_cur])
            hits = tree.query(pts, predicate="intersects")
            if hits.shape[1] > 0:
                bad = np.unique(hits[0])
                keep[idx_cur[bad]] = False

        return keep

    def find_violations(
        self,
        points_xy: Sequence[tuple[float, float]] | np.ndarray,
        *,
        zs: Sequence[float] | np.ndarray | None = None,
        categories: Sequence[str] | None = None,
    ) -> list[KeepoutViolation]:
        """Return all :class:`KeepoutViolation` records for a batch of candidate positions."""
        arr = np.asarray(points_xy, dtype=np.float64)
        if arr.size == 0:
            return []
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"points_xy must be (N, 2), got {arr.shape}")
        zs_arr = np.asarray(zs, dtype=np.float64) if zs is not None else None
        violations: list[KeepoutViolation] = []
        for i in range(arr.shape[0]):
            x, y = float(arr[i, 0]), float(arr[i, 1])
            z_i = float(zs_arr[i]) if zs_arr is not None else None
            ok, cat = self.check_point(x, y, z=z_i, categories=categories)
            if not ok and cat is not None:
                detail = ""
                if cat == KeepoutCategory.FLOODED_BANK and z_i is not None:
                    wz = self.water_guard.water_elevation_at(x, y)
                    if wz is not None:
                        detail = f"z={z_i:.2f}m <= water_z({wz:.2f}m)+{self.water_guard.flood_margin_m:.2f}m"
                violations.append(KeepoutViolation(index=i, x=x, y=y, category=cat, detail=detail))
        return violations

    def summary(self) -> dict[str, int]:
        """Return polygon counts per keepout category plus indexed water surfaces."""
        counts = {cat: len(polys) for cat, polys in sorted(self._polys.items()) if polys}
        if self.water_guard.has_surfaces:
            counts["water_elevation_surfaces"] = len(self.water_guard._entries)
        return counts
