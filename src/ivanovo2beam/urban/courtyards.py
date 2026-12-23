"""Block/quarter-level Russian courtyard planner & procedural emitter.

Design principles:
1. **Quarter / Block Level**: Clusters nearby multi-story residential buildings
   (khrushchyovka / panel apartment quarters) into shared courtyard blocks
   rather than scattering isolated random boxes around each building.
2. **OSM-FIRST**: Extracts and prioritizes real OSM ``leisure=playground``,
   ``leisure=pitch``, ``amenity=parking``, ``leisure=park``,
   ``amenity=school|kindergarten``, ``landuse=garages``, footpaths, service
   driveways, and building entrances.
3. **Zero-Overlap via ``SpatialKeepoutIndex``**: Procedurally fills ONLY
   genuine missing gaps, validating element corners + centers against roads,
   sidewalks, buildings, AZS, railways, water, entrances, and sight triangles.
4. **Terrain-Snapped & Facade-Aligned**: Samples ``ground_z(x, y)`` at every
   corner of placed elements, guards against steep slopes, aligns parallel to
   nearest facade/drive edge, and exports structured ``ParkingSpot`` records
   sized for stock BeamNG vehicles (``2.5 x 5.0 m``) for future parked vehicles.
5. **Night-Lighting Contract #13**: Emits courtyard lamps as
   ``rusng_lamp_courtyard_*`` ``SpotLight`` descriptors via
   :func:`ivanovo2beam.beamng.night_lighting.make_night_light_object`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from ivanovo2beam.beamng.night_lighting import make_night_light_object
from ivanovo2beam.world_constraints import KeepoutCategory, SpatialKeepoutIndex

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable, Sequence

    from ivanovo2beam.buildings.footprints import BuildingFootprint

#: Default parking bay dimensions sized for stock BeamNG vehicles (m).
PARKING_SPOT_WIDTH_M: float = 2.5
PARKING_SPOT_LENGTH_M: float = 5.0

#: Default maximum slope (vertical rise / horizontal run) allowed for flat courtyard pads.
DEFAULT_MAX_PAD_SLOPE: float = 0.14

#: Default search distance for linking procedural courtyard parking to a road/driveway.
DEFAULT_ACCESS_MAX_DIST_M: float = 48.0


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OsmPolygonFeature:
    """Real OSM polygon extracted for courtyard-level planning."""

    osm_id: int
    kind: str  # playground | pitch | parking | park | school | kindergarten | garages
    polygon: Polygon
    tags: dict[str, str] = field(default_factory=dict)

    @property
    def centroid_xy(self) -> tuple[float, float]:
        c = self.polygon.centroid
        return (float(c.x), float(c.y))


@dataclass(frozen=True, slots=True)
class OsmCourtyardFeatures:
    """All OSM-FIRST features relevant to Russian residential quarters."""

    playgrounds: tuple[OsmPolygonFeature, ...] = ()
    pitches: tuple[OsmPolygonFeature, ...] = ()
    parking_lots: tuple[OsmPolygonFeature, ...] = ()
    parks: tuple[OsmPolygonFeature, ...] = ()
    school_yards: tuple[OsmPolygonFeature, ...] = ()
    garages: tuple[OsmPolygonFeature, ...] = ()
    footpaths: tuple[LineString, ...] = ()
    driveways: tuple[LineString, ...] = ()
    entrances: tuple[tuple[float, float], ...] = ()

    def all_claimed_polygons(self) -> list[Polygon]:
        """Return polygons already mapped in OSM so procedural fill never duplicates them."""
        return [
            f.polygon
            for group in (
                self.playgrounds,
                self.pitches,
                self.parking_lots,
                self.parks,
                self.school_yards,
                self.garages,
            )
            for f in group
        ]


@dataclass(frozen=True, slots=True)
class ParkingSpot:
    """Exportable vehicle parking bay sized for stock BeamNG vehicles."""

    spot_id: str
    x: float
    y: float
    z: float
    tx: float
    ty: float
    width_m: float = PARKING_SPOT_WIDTH_M
    length_m: float = PARKING_SPOT_LENGTH_M
    source: str = "procedural"  # "osm" or "procedural"
    accessible: bool = True
    linked_road_pt: tuple[float, float] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "spot_id": self.spot_id,
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "z": round(self.z, 3),
            "tx": round(self.tx, 5),
            "ty": round(self.ty, 5),
            "width_m": self.width_m,
            "length_m": self.length_m,
            "source": self.source,
            "accessible": self.accessible,
            "linked_road_pt": (
                [round(self.linked_road_pt[0], 3), round(self.linked_road_pt[1], 3)]
                if self.linked_road_pt is not None
                else None
            ),
        }


@dataclass(frozen=True, slots=True)
class CourtyardZone:
    """One planned element inside a residential block courtyard or OSM lot."""

    zone_id: str
    block_id: str
    kind: str  # playground | pitch | parking | dumpster | flowerbed | speed_bump | bench | urn | barrier
    source: str  # "osm" or "procedural"
    polygon: Polygon
    center_xy: tuple[float, float]
    tangent_xy: tuple[float, float]
    ground_z: float
    accessible: bool = True
    linked_road_pt: tuple[float, float] | None = None
    parking_spots: tuple[ParkingSpot, ...] = ()
    lamp_positions: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class CourtyardBlockPlan:
    """Cohesive quarter/block plan grouping nearby residential buildings."""

    block_id: str
    building_osm_ids: tuple[int, ...]
    interior_polygon: Polygon
    dominant_tangent_xy: tuple[float, float]
    has_osm_playground: bool
    has_osm_pitch: bool
    has_osm_parking: bool
    zones: tuple[CourtyardZone, ...]
    parking_spots: tuple[ParkingSpot, ...]
    lamp_positions: tuple[tuple[float, float, float], ...]
    linked_road_pt: tuple[float, float] | None = None
    accessible: bool = True
    hardscape_polygons: tuple[Polygon, ...] = ()


@dataclass(slots=True)
class CourtyardPlanResult:
    """Full result returned by :func:`plan_courtyard_blocks`."""

    osm_features: OsmCourtyardFeatures
    blocks: list[CourtyardBlockPlan] = field(default_factory=list)
    osm_zones: list[CourtyardZone] = field(default_factory=list)
    parking_spots: list[ParkingSpot] = field(default_factory=list)
    light_objects: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_playgrounds(self) -> int:
        return sum(1 for z in self._all_zones() if z.kind == "playground")

    @property
    def total_pitches(self) -> int:
        return sum(1 for z in self._all_zones() if z.kind == "pitch")

    @property
    def total_parking_lots(self) -> int:
        return sum(1 for z in self._all_zones() if z.kind == "parking")

    def _all_zones(self) -> list[CourtyardZone]:
        out = list(self.osm_zones)
        for b in self.blocks:
            out.extend(b.zones)
        return out


# ---------------------------------------------------------------------------
# Geometry & Terrain Helpers
# ---------------------------------------------------------------------------


def _oriented_rect(cx: float, cy: float, tx: float, ty: float, hl: float, hw: float) -> Polygon:
    nx, ny = -ty, tx
    return Polygon(
        [
            (cx - tx * hl - nx * hw, cy - ty * hl - ny * hw),
            (cx + tx * hl - nx * hw, cy + ty * hl - ny * hw),
            (cx + tx * hl + nx * hw, cy + ty * hl + ny * hw),
            (cx - tx * hl + nx * hw, cy - ty * hl + ny * hw),
        ]
    )


def _poly_dominant_axis(poly: Polygon) -> tuple[float, float]:
    """Return unit tangent ``(tx, ty)`` aligned with the longest edge of ``poly``'s MRR."""
    try:
        mrr = poly.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        if len(coords) >= 5:
            best_len = -1.0
            best_t = (1.0, 0.0)
            for i in range(4):
                dx = float(coords[i + 1][0] - coords[i][0])
                dy = float(coords[i + 1][1] - coords[i][1])
                elen = math.hypot(dx, dy)
                if elen > best_len:
                    best_len = elen
                    best_t = (dx / max(1e-6, elen), dy / max(1e-6, elen))
            return best_t
    except Exception:
        pass
    return (1.0, 0.0)


def _sample_corners_and_slope(
    poly: Polygon,
    ground_z: Callable[[float, float], float],
) -> tuple[float, float, float]:
    """Return ``(mean_z, min_z, max_slope)`` sampled across polygon exterior corners."""
    coords = list(poly.exterior.coords)[:-1]
    if not coords:
        c = poly.centroid
        z0 = float(ground_z(float(c.x), float(c.y)))
        return z0, z0, 0.0
    zs = [float(ground_z(float(x), float(y))) for x, y in coords]
    mean_z = float(sum(zs) / len(zs))
    min_z = float(min(zs))
    max_slope = 0.0
    n = len(coords)
    for i in range(n):
        x0, y0 = float(coords[i][0]), float(coords[i][1])
        x1, y1 = float(coords[(i + 1) % n][0]), float(coords[(i + 1) % n][1])
        horiz = math.hypot(x1 - x0, y1 - y0)
        if horiz > 0.25:
            max_slope = max(max_slope, abs(zs[(i + 1) % n] - zs[i]) / horiz)
    return mean_z, min_z, max_slope


def _rect_clear_in_keepout(
    poly: Polygon,
    keepout: SpatialKeepoutIndex,
    ground_z: Callable[[float, float], float],
    *,
    categories: Sequence[str] | None = None,
    max_slope: float = DEFAULT_MAX_PAD_SLOPE,
) -> bool:
    """Validate polygon center, corners, and mid-edges against ``SpatialKeepoutIndex`` & slope."""
    c = poly.centroid
    cx, cy = float(c.x), float(c.y)
    if not keepout.is_clear(cx, cy, z=float(ground_z(cx, cy)), categories=categories):
        return False
    coords = list(poly.exterior.coords)[:-1]
    for i, (px, py) in enumerate(coords):
        fx, fy = float(px), float(py)
        if not keepout.is_clear(fx, fy, z=float(ground_z(fx, fy)), categories=categories):
            return False
        nx_p, ny_p = coords[(i + 1) % len(coords)]
        mx, my = 0.5 * (fx + float(nx_p)), 0.5 * (fy + float(ny_p))
        if not keepout.is_clear(mx, my, z=float(ground_z(mx, my)), categories=categories):
            return False
    _mean_z, _min_z, slope = _sample_corners_and_slope(poly, ground_z)
    return slope <= max_slope


def _to_way_polygon(osm_data: Any, projection: Any, way: Any) -> Polygon | None:
    coords = osm_data.way_coords(way)
    if len(coords) < 4 or not getattr(way, "is_closed", False):
        return None
    lons = np.asarray([c[0] for c in coords], dtype=np.float64)
    lats = np.asarray([c[1] for c in coords], dtype=np.float64)
    xs, ys = projection.geo_to_world_array(lons, lats)
    pts = np.column_stack((xs, ys))
    poly: Any = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if isinstance(poly, Polygon) and not poly.is_empty and poly.area >= 12.0:
        return poly
    if isinstance(poly, MultiPolygon) and poly.geoms:
        largest = max(poly.geoms, key=lambda g: g.area)
        if largest.area >= 12.0:
            return largest
    return None


def _to_way_line(osm_data: Any, projection: Any, way: Any) -> LineString | None:
    coords = osm_data.way_coords(way)
    if len(coords) < 2:
        return None
    lons = np.asarray([c[0] for c in coords], dtype=np.float64)
    lats = np.asarray([c[1] for c in coords], dtype=np.float64)
    xs, ys = projection.geo_to_world_array(lons, lats)
    line = LineString(np.column_stack((xs, ys)))
    return line if (not line.is_empty and line.length >= 1.5) else None


def _in_bounds(
    x: float,
    y: float,
    bounds: tuple[float, float, float, float] | None,
    *,
    margin: float = 0.0,
) -> bool:
    if bounds is None:
        return True
    xmin, ymin, xmax, ymax = bounds
    return (xmin + margin) <= x <= (xmax - margin) and (ymin + margin) <= y <= (ymax - margin)


# ---------------------------------------------------------------------------
# OSM-FIRST Extraction
# ---------------------------------------------------------------------------


def extract_osm_courtyard_features(
    osm_data: Any | None,
    projection: Any | None,
    *,
    terrain_bounds: tuple[float, float, float, float] | None = None,
    margin_m: float = 4.0,
) -> OsmCourtyardFeatures:
    """Extract real OSM playgrounds, pitches, parking, parks, schools, garages, paths & entrances."""
    if osm_data is None or projection is None:
        return OsmCourtyardFeatures()

    playgrounds: list[OsmPolygonFeature] = []
    pitches: list[OsmPolygonFeature] = []
    parking_lots: list[OsmPolygonFeature] = []
    parks: list[OsmPolygonFeature] = []
    school_yards: list[OsmPolygonFeature] = []
    garages: list[OsmPolygonFeature] = []
    footpaths: list[LineString] = []
    driveways: list[LineString] = []
    entrances: list[tuple[float, float]] = []

    for way in getattr(osm_data, "ways", ()) or ():
        tags_raw = getattr(way, "tags", {}) or {}
        tags = {str(k): str(v) for k, v in tags_raw.items()}
        oid = int(getattr(way, "id", 0))
        leisure = (tags.get("leisure") or "").strip().lower()
        amenity = (tags.get("amenity") or "").strip().lower()
        landuse = (tags.get("landuse") or "").strip().lower()
        highway = (tags.get("highway") or "").strip().lower()
        service = (tags.get("service") or "").strip().lower()

        if leisure == "playground":
            poly = _to_way_polygon(osm_data, projection, way)
            if poly is not None and _in_bounds(float(poly.centroid.x), float(poly.centroid.y), terrain_bounds, margin=margin_m):
                playgrounds.append(OsmPolygonFeature(oid, "playground", poly, tags))
        elif leisure == "pitch":
            poly = _to_way_polygon(osm_data, projection, way)
            if poly is not None and _in_bounds(float(poly.centroid.x), float(poly.centroid.y), terrain_bounds, margin=margin_m):
                pitches.append(OsmPolygonFeature(oid, "pitch", poly, tags))
        elif amenity == "parking":
            poly = _to_way_polygon(osm_data, projection, way)
            if poly is not None and _in_bounds(float(poly.centroid.x), float(poly.centroid.y), terrain_bounds, margin=margin_m):
                parking_lots.append(OsmPolygonFeature(oid, "parking", poly, tags))
        elif leisure == "park":
            poly = _to_way_polygon(osm_data, projection, way)
            if poly is not None and _in_bounds(float(poly.centroid.x), float(poly.centroid.y), terrain_bounds, margin=margin_m):
                parks.append(OsmPolygonFeature(oid, "park", poly, tags))
        elif amenity in {"school", "kindergarten"}:
            poly = _to_way_polygon(osm_data, projection, way)
            if poly is not None and _in_bounds(float(poly.centroid.x), float(poly.centroid.y), terrain_bounds, margin=margin_m):
                school_yards.append(OsmPolygonFeature(oid, amenity, poly, tags))
        elif landuse == "garages":
            poly = _to_way_polygon(osm_data, projection, way)
            if poly is not None and _in_bounds(float(poly.centroid.x), float(poly.centroid.y), terrain_bounds, margin=margin_m):
                garages.append(OsmPolygonFeature(oid, "garages", poly, tags))
        elif highway in {"footway", "path", "pedestrian"}:
            line = _to_way_line(osm_data, projection, way)
            if line is not None:
                footpaths.append(line)
        elif highway == "service" and service in {"driveway", "parking_aisle", ""}:
            line = _to_way_line(osm_data, projection, way)
            if line is not None:
                driveways.append(line)

    node_tags = getattr(osm_data, "node_tags", {}) or {}
    nodes_xy = getattr(osm_data, "nodes", {}) or {}
    for nid, tags_raw in node_tags.items():
        if not tags_raw or not tags_raw.get("entrance"):
            continue
        lon_lat = nodes_xy.get(nid)
        if lon_lat is None:
            continue
        wx, wy = projection.geo_to_world(float(lon_lat[0]), float(lon_lat[1]))
        fx, fy = float(wx), float(wy)
        if _in_bounds(fx, fy, terrain_bounds, margin=0.0):
            entrances.append((fx, fy))

    return OsmCourtyardFeatures(
        playgrounds=tuple(playgrounds),
        pitches=tuple(pitches),
        parking_lots=tuple(parking_lots),
        parks=tuple(parks),
        school_yards=tuple(school_yards),
        garages=tuple(garages),
        footpaths=tuple(footpaths),
        driveways=tuple(driveways),
        entrances=tuple(entrances),
    )


# ---------------------------------------------------------------------------
# Parking Spot Generation Inside Any Polygon
# ---------------------------------------------------------------------------


def generate_parking_spots_in_polygon(
    poly: Polygon,
    *,
    prefix: str,
    ground_z: Callable[[float, float], float],
    tangent_xy: tuple[float, float] | None = None,
    source: str = "osm",
    accessible: bool = True,
    linked_road_pt: tuple[float, float] | None = None,
    max_spots: int = 24,
) -> list[ParkingSpot]:
    """Pack aligned ``2.5 x 5.0 m`` parking spots inside ``poly``."""
    tx, ty = tangent_xy if tangent_xy is not None else _poly_dominant_axis(poly)
    nx, ny = -ty, tx
    c = poly.centroid
    cx, cy = float(c.x), float(c.y)

    # Compute local projected bounds in (t, n) frame
    coords = list(poly.exterior.coords)
    ts = [(float(x) - cx) * tx + (float(y) - cy) * ty for x, y in coords]
    ns = [(float(x) - cx) * nx + (float(y) - cy) * ny for x, y in coords]
    t_min, t_max = min(ts), max(ts)
    n_min, n_max = min(ns), max(ns)

    spots: list[ParkingSpot] = []
    # Try rows perpendicular to the dominant axis (2.5 m pitch along t, 5.0 m depth along n)
    t_step = PARKING_SPOT_WIDTH_M + 0.15
    n_step = PARKING_SPOT_LENGTH_M + 4.5  # leave aisle gap between double-loaded rows
    t_cur = t_min + PARKING_SPOT_WIDTH_M * 0.5 + 0.4
    while t_cur <= t_max - PARKING_SPOT_WIDTH_M * 0.5 - 0.3 and len(spots) < max_spots:
        n_cur = n_min + PARKING_SPOT_LENGTH_M * 0.5 + 0.4
        while n_cur <= n_max - PARKING_SPOT_LENGTH_M * 0.5 - 0.3 and len(spots) < max_spots:
            sx = cx + t_cur * tx + n_cur * nx
            sy = cy + t_cur * ty + n_cur * ny
            bay = _oriented_rect(sx, sy, tx, ty, hl=PARKING_SPOT_WIDTH_M * 0.48, hw=PARKING_SPOT_LENGTH_M * 0.48)
            if poly.contains(bay):
                sz = float(ground_z(sx, sy))
                spots.append(
                    ParkingSpot(
                        spot_id=f"{prefix}_spot_{len(spots) + 1}",
                        x=sx,
                        y=sy,
                        z=sz,
                        tx=nx,  # vehicle heading faces into/out of bay along normal
                        ty=ny,
                        width_m=PARKING_SPOT_WIDTH_M,
                        length_m=PARKING_SPOT_LENGTH_M,
                        source=source,
                        accessible=accessible,
                        linked_road_pt=linked_road_pt,
                    )
                )
            n_cur += n_step
        t_cur += t_step
    return spots


# ---------------------------------------------------------------------------
# Block / Quarter Clustering & Planner
# ---------------------------------------------------------------------------


#: Building classes treated as religious footprints (kept free of playgrounds/clutter).
_RELIGIOUS_BUILDING_CLASSES: frozenset[str] = frozenset(
    {
        "church",
        "cathedral",
        "chapel",
        "monastery",
        "religious",
        "temple",
        "mosque",
        "synagogue",
    }
)


def _is_religious_building(fp: Any) -> bool:
    klass = (getattr(fp, "klass", "") or "").strip().lower()
    if klass in _RELIGIOUS_BUILDING_CLASSES:
        return True
    tags = getattr(fp, "tags", None) or {}
    if isinstance(tags, dict):
        b_tag = (tags.get("building") or "").strip().lower()
        a_tag = (tags.get("amenity") or "").strip().lower()
        if b_tag in _RELIGIOUS_BUILDING_CLASSES or a_tag == "place_of_worship":
            return True
    return False


def _is_residential_block_building(fp: Any) -> bool:
    if getattr(fp, "part", False) or float(getattr(fp, "min_height_m", 0.0) or 0.0) > 0.5:
        return False
    if _is_religious_building(fp):
        return False
    klass = (getattr(fp, "klass", "") or "").strip().lower()
    levels = float(getattr(fp, "levels", 1.0) or 1.0)
    area = float(getattr(fp, "area_m2", 0.0) or 0.0)
    if area < 40.0:
        return False
    if klass == "apartments":
        return True
    if klass in {"commercial", "school", "hospital", "civic", "public", "industrial", "roof", "canopy", "shed", "garage", "garages"}:
        return False
    return levels >= 2.5


def cluster_residential_blocks(
    buildings: Sequence[BuildingFootprint],
    *,
    cluster_distance_m: float = 48.0,
) -> list[list[tuple[Any, Polygon]]]:
    """Group nearby multi-story residential buildings into quarter/block clusters (union-find)."""
    items: list[tuple[Any, Polygon]] = []
    for b in buildings:
        if not _is_residential_block_building(b):
            continue
        poly = Polygon(b.ring, b.holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if isinstance(poly, Polygon) and not poly.is_empty and poly.area >= 40.0:
            items.append((b, poly))

    n = len(items)
    if n == 0:
        return []
    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(i: int, j: int) -> None:
        ri, rj = _find(i), _find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        pi = items[i][1]
        for j in range(i + 1, n):
            if pi.distance(items[j][1]) <= cluster_distance_m:
                _union(i, j)

    groups: dict[int, list[tuple[Any, Polygon]]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(items[i])
    return list(groups.values())


def _nearest_road_or_driveway(
    pt: tuple[float, float],
    road_lines: Sequence[LineString],
    max_dist_m: float = DEFAULT_ACCESS_MAX_DIST_M,
) -> tuple[tuple[float, float] | None, float]:
    if not road_lines:
        return None, float("inf")
    p = Point(pt[0], pt[1])
    best_d = float("inf")
    best_xy: tuple[float, float] | None = None
    for line in road_lines:
        d = float(line.distance(p))
        if d < best_d:
            best_d = d
            proj = line.interpolate(line.project(p))
            best_xy = (float(proj.x), float(proj.y))
    if best_d <= max_dist_m:
        return best_xy, best_d
    return None, best_d


def _extract_road_linestrings(roads: Sequence[Any] | None, driveways: Sequence[LineString] = ()) -> list[LineString]:
    lines: list[LineString] = list(driveways)
    for r in roads or ():
        if r is None or getattr(r, "tunnel", False) or getattr(r, "bridge", False):
            continue
        if not getattr(r, "drivable", True):
            continue
        pts = getattr(r, "points", None)
        if pts is None:
            pts = getattr(r, "points_xy", None)
        if pts is None or len(pts) < 2:
            continue
        line = LineString([(float(p[0]), float(p[1])) for p in pts])
        if not line.is_empty and line.length >= 0.5:
            lines.append(line)
    return lines


def plan_courtyard_blocks(
    *,
    buildings: Sequence[BuildingFootprint] = (),
    roads: Sequence[Any] = (),
    osm_data: Any | None = None,
    projection: Any | None = None,
    osm_features: OsmCourtyardFeatures | None = None,
    keepout: SpatialKeepoutIndex | None = None,
    azs_sites: Sequence[Any] = (),
    water: Sequence[Any] = (),
    railways: Sequence[Any] = (),
    sidewalks: Sequence[Any] = (),
    sightlines: Sequence[Any] = (),
    ground_z: Callable[[float, float], float] | None = None,
    terrain_bounds: tuple[float, float, float, float] | None = None,
    level_id: str = "level",
    cluster_distance_m: float = 48.0,
    max_pad_slope: float = DEFAULT_MAX_PAD_SLOPE,
    access_max_dist_m: float = DEFAULT_ACCESS_MAX_DIST_M,
    light_parent: str = "urban_dressing",
) -> CourtyardPlanResult:
    """Plan block/quarter-level Russian courtyards with OSM-FIRST priority & keepout safety."""
    gz_fn = ground_z if ground_z is not None else (lambda _x, _y: 0.0)
    features = (
        osm_features
        if osm_features is not None
        else extract_osm_courtyard_features(osm_data, projection, terrain_bounds=terrain_bounds)
    )

    # Build or augment SpatialKeepoutIndex
    ko = keepout if keepout is not None else SpatialKeepoutIndex.from_scene(
        roads=roads,
        railways=railways,
        buildings=buildings,
        water=water,
        sidewalks=sidewalks,
        azs_sites=azs_sites,
        playgrounds=[f.polygon for f in features.playgrounds] + [f.polygon for f in features.pitches],
        parking_sites=[f.polygon for f in features.parking_lots],
        sightlines=sightlines,
    )
    # Also register OSM entrance safety circles (2.0 m clear around doors)
    if features.entrances:
        ko.add_exclusion_polygons([Point(x, y).buffer(2.0) for x, y in features.entrances], margin_m=0.0)
    # Keep church / religious footprints and their immediate courtyards free of playground clutter
    religious_polys: list[Polygon] = []
    for b in buildings:
        if _is_religious_building(b):
            rpoly = Polygon(b.ring, b.holes)
            if not rpoly.is_valid:
                rpoly = rpoly.buffer(0)
            if isinstance(rpoly, Polygon) and not rpoly.is_empty:
                religious_polys.append(rpoly.buffer(6.0))
    if religious_polys:
        ko.add_exclusion_polygons(religious_polys, margin_m=0.0)

    access_lines = _extract_road_linestrings(roads, features.driveways)
    result = CourtyardPlanResult(osm_features=features)

    # 1. Process real OSM-FIRST features (playgrounds, pitches, parking lots)
    for pf in features.playgrounds:
        gz, _min_z, _sl = _sample_corners_and_slope(pf.polygon, gz_fn)
        tx, ty = _poly_dominant_axis(pf.polygon)
        cx, cy = pf.centroid_xy
        lamp_pos = (cx + tx * 2.0, cy + ty * 2.0, float(gz_fn(cx + tx * 2.0, cy + ty * 2.0)) + 4.2)
        zone = CourtyardZone(
            zone_id=f"osm_pg_{pf.osm_id}",
            block_id="osm",
            kind="playground",
            source="osm",
            polygon=pf.polygon,
            center_xy=(cx, cy),
            tangent_xy=(tx, ty),
            ground_z=gz,
            lamp_positions=(lamp_pos,),
        )
        result.osm_zones.append(zone)
        result.light_objects.append(
            make_night_light_object(
                level_id,
                key=f"courtyard_pg_{pf.osm_id}",
                name=f"rusng_lamp_courtyard_pg_{pf.osm_id}",
                parent=light_parent,
                position=lamp_pos,
                category="courtyard",
                light_class="SpotLight",
                brightness=1.1,
                radius=16.0,
            )
        )

    for pf in features.pitches:
        gz, _min_z, _sl = _sample_corners_and_slope(pf.polygon, gz_fn)
        tx, ty = _poly_dominant_axis(pf.polygon)
        cx, cy = pf.centroid_xy
        lamp_pos = (cx, cy, gz + 5.8)
        zone = CourtyardZone(
            zone_id=f"osm_pitch_{pf.osm_id}",
            block_id="osm",
            kind="pitch",
            source="osm",
            polygon=pf.polygon,
            center_xy=(cx, cy),
            tangent_xy=(tx, ty),
            ground_z=gz,
            lamp_positions=(lamp_pos,),
        )
        result.osm_zones.append(zone)
        result.light_objects.append(
            make_night_light_object(
                level_id,
                key=f"courtyard_pitch_{pf.osm_id}",
                name=f"rusng_lamp_courtyard_pitch_{pf.osm_id}",
                parent=light_parent,
                position=lamp_pos,
                category="courtyard",
                light_class="SpotLight",
                brightness=1.3,
                radius=22.0,
            )
        )

    for pk in features.parking_lots:
        gz, _min_z, _sl = _sample_corners_and_slope(pk.polygon, gz_fn)
        tx, ty = _poly_dominant_axis(pk.polygon)
        cx, cy = pk.centroid_xy
        road_pt, _rd = _nearest_road_or_driveway((cx, cy), access_lines, max_dist_m=access_max_dist_m)
        accessible = road_pt is not None or not access_lines
        spots = generate_parking_spots_in_polygon(
            pk.polygon,
            prefix=f"osm_pk_{pk.osm_id}",
            ground_z=gz_fn,
            tangent_xy=(tx, ty),
            source="osm",
            accessible=accessible,
            linked_road_pt=road_pt,
        )
        lamp_pos = (cx, cy, gz + 4.8)
        zone = CourtyardZone(
            zone_id=f"osm_pk_{pk.osm_id}",
            block_id="osm",
            kind="parking",
            source="osm",
            polygon=pk.polygon,
            center_xy=(cx, cy),
            tangent_xy=(tx, ty),
            ground_z=gz,
            accessible=accessible,
            linked_road_pt=road_pt,
            parking_spots=tuple(spots),
            lamp_positions=(lamp_pos,),
        )
        result.osm_zones.append(zone)
        result.parking_spots.extend(spots)
        result.light_objects.append(
            make_night_light_object(
                level_id,
                key=f"courtyard_pk_{pk.osm_id}",
                name=f"rusng_lamp_courtyard_pk_{pk.osm_id}",
                parent=light_parent,
                position=lamp_pos,
                category="courtyard",
                light_class="SpotLight",
                brightness=1.15,
                radius=18.0,
            )
        )

    # 2. Cluster nearby residential buildings into quarter blocks & fill genuine gaps
    clusters = cluster_residential_blocks(buildings, cluster_distance_m=cluster_distance_m)
    claimed_pg_polys = [f.polygon for f in features.playgrounds] + [f.polygon for f in features.school_yards]
    claimed_pitch_polys = [f.polygon for f in features.pitches]
    claimed_pk_polys = [f.polygon for f in features.parking_lots] + [f.polygon for f in features.garages]

    # Strict categories checked for every procedural courtyard pad
    pad_check_cats = (
        KeepoutCategory.WATER,
        KeepoutCategory.FLOODED_BANK,
        KeepoutCategory.ROAD,
        KeepoutCategory.BRIDGE,
        KeepoutCategory.SIDEWALK,
        KeepoutCategory.RAILWAY,
        KeepoutCategory.BUILDING,
        KeepoutCategory.AZS,
        KeepoutCategory.PLAYGROUND,
        KeepoutCategory.PARKING,
        KeepoutCategory.SIGHTLINE,
        KeepoutCategory.EXCLUSION,
    )

    for blk_idx, group in enumerate(clusters):
        b_ids = tuple(int(getattr(b, "osm_id", 0)) for b, _ in group)
        b_polys = [p for _, p in group]
        hull: Any = unary_union(b_polys).convex_hull
        if len(group) == 1:
            hull = b_polys[0].buffer(22.0, join_style="mitre")
        else:
            hull = hull.buffer(10.0, join_style="mitre")
        if not isinstance(hull, Polygon):
            hull = hull.convex_hull
        interior: Any = hull.difference(unary_union([p.buffer(1.5) for p in b_polys]))
        if isinstance(interior, MultiPolygon) and interior.geoms:
            interior = max(interior.geoms, key=lambda g: g.area)
        if not isinstance(interior, Polygon) or interior.is_empty or interior.area < 40.0:
            continue

        block_id = f"blk_{blk_idx + 1}"
        # Dominant orientation from the largest residential building in the block
        largest_bpoly = max(b_polys, key=lambda p: p.area)
        tx, ty = _poly_dominant_axis(largest_bpoly)
        nx, ny = -ty, tx

        search_area = hull.buffer(22.0)
        has_osm_pg = any(search_area.intersects(p) for p in claimed_pg_polys)
        has_osm_pitch = any(search_area.intersects(p) for p in claimed_pitch_polys)
        has_osm_pk = any(search_area.intersects(p) for p in claimed_pk_polys)

        ic = interior.centroid
        road_pt, _rd = _nearest_road_or_driveway((float(ic.x), float(ic.y)), access_lines, max_dist_m=access_max_dist_m)
        block_accessible = road_pt is not None or not access_lines

        blk_zones: list[CourtyardZone] = []
        blk_spots: list[ParkingSpot] = []
        blk_lamps: list[tuple[float, float, float]] = []

        # Build dense candidate grid points inside the block interior, prioritizing
        # clear spots closer to the nearest road/driveway so street-visible front/side
        # lawns of panel blocks get populated instead of staying bare empty grass.
        c_pts: list[tuple[float, float]] = [(float(interior.representative_point().x), float(interior.representative_point().y))]
        minx, miny, maxx, maxy = interior.bounds
        step_x = max(5.5, min(9.5, (maxx - minx) / 8.0))
        step_y = max(5.5, min(9.5, (maxy - miny) / 8.0))
        gx = minx + step_x * 0.5
        while gx <= maxx - 2.5:
            gy = miny + step_y * 0.5
            while gy <= maxy - 2.5:
                if interior.contains(Point(gx, gy)):
                    c_pts.append((gx, gy))
                gy += step_y
            gx += step_x
        if road_pt is not None and len(c_pts) > 2:
            rx_ref, ry_ref = road_pt
            # Blend slight preference toward street-visible half while keeping interior centroid eligible
            c_pts.sort(key=lambda pt: (math.hypot(pt[0] - rx_ref, pt[1] - ry_ref) * 0.55 + math.hypot(pt[0] - float(ic.x), pt[1] - float(ic.y)) * 0.45))

        def _try_place_zone(
            kind: str,
            hl: float,
            hw: float,
            *,
            require_accessible: bool = False,
            _c_pts: list[tuple[float, float]] = c_pts,
            _tx: float = tx,
            _ty: float = ty,
            _nx: float = nx,
            _ny: float = ny,
            _block_id: str = block_id,
            _blk_zones: list[CourtyardZone] = blk_zones,
        ) -> CourtyardZone | None:
            for px, py in _c_pts:
                if not _in_bounds(px, py, terrain_bounds, margin=4.0):
                    continue
                cand = _oriented_rect(px, py, _tx, _ty, hl=hl, hw=hw)
                if not _rect_clear_in_keepout(cand, ko, gz_fn, categories=pad_check_cats, max_slope=max_pad_slope):
                    continue
                z_road_pt, _zd = _nearest_road_or_driveway((px, py), access_lines, max_dist_m=access_max_dist_m)
                z_accessible = z_road_pt is not None or not access_lines
                if require_accessible and not z_accessible:
                    continue
                gz, _mz, _sl = _sample_corners_and_slope(cand, gz_fn)
                z_spots: list[ParkingSpot] = []
                if kind == "parking":
                    z_spots = generate_parking_spots_in_polygon(
                        cand,
                        prefix=f"{_block_id}_pk",
                        ground_z=gz_fn,
                        tangent_xy=(_tx, _ty),
                        source="procedural",
                        accessible=z_accessible,
                        linked_road_pt=z_road_pt,
                        max_spots=6,
                    )
                lamp_x, lamp_y = px + _nx * (hw + 0.8), py + _ny * (hw + 0.8)
                lamp_pos = (lamp_x, lamp_y, float(gz_fn(lamp_x, lamp_y)) + 4.0)
                zone = CourtyardZone(
                    zone_id=f"{_block_id}_{kind}_{len(_blk_zones) + 1}",
                    block_id=_block_id,
                    kind=kind,
                    source="procedural",
                    polygon=cand,
                    center_xy=(px, py),
                    tangent_xy=(_tx, _ty),
                    ground_z=gz,
                    accessible=z_accessible,
                    linked_road_pt=z_road_pt,
                    parking_spots=tuple(z_spots),
                    lamp_positions=(lamp_pos,),
                )
                # Claim immediately so subsequent elements in the same block never overlap!
                ko.add_exclusion_polygons([cand], margin_m=1.0)
                return zone
            return None

        # Procedural gap-fill ONLY when OSM does not already provide the feature
        if not has_osm_pg:
            pg = _try_place_zone("playground", hl=5.5, hw=4.0)
            if pg is not None:
                blk_zones.append(pg)
                blk_lamps.extend(pg.lamp_positions)
                result.light_objects.append(
                    make_night_light_object(
                        level_id,
                        key=f"courtyard_{pg.zone_id}",
                        name=f"rusng_lamp_courtyard_{pg.zone_id}",
                        parent=light_parent,
                        position=pg.lamp_positions[0],
                        category="courtyard",
                        light_class="SpotLight",
                        brightness=1.1,
                        radius=15.0,
                    )
                )
            # Large multi-building quarters (3+ panel blocks) can hold a second smaller tot-lot
            if len(group) >= 3:
                pg2 = _try_place_zone("playground", hl=4.4, hw=3.2)
                if pg2 is not None:
                    blk_zones.append(pg2)
                    blk_lamps.extend(pg2.lamp_positions)

        if not has_osm_pitch and len(group) >= 2:
            pitch = _try_place_zone("pitch", hl=9.0, hw=5.5)
            if pitch is not None:
                blk_zones.append(pitch)
                blk_lamps.extend(pitch.lamp_positions)

        if not has_osm_pk:
            pk = _try_place_zone("parking", hl=5.0, hw=2.6, require_accessible=True)
            if pk is not None:
                blk_zones.append(pk)
                blk_spots.extend(pk.parking_spots)
                result.parking_spots.extend(pk.parking_spots)
                blk_lamps.extend(pk.lamp_positions)

        # Dumpster pad (every block when space allows)
        dump = _try_place_zone("dumpster", hl=1.8, hw=1.2)
        if dump is not None:
            blk_zones.append(dump)

        # Seating nook (paved pad with 2 benches, trash bin, & lamp post)
        max_seat = 2 if len(group) >= 2 else 1
        for _ in range(max_seat):
            seat = _try_place_zone("seating", hl=2.6, hw=1.4)
            if seat is not None:
                blk_zones.append(seat)
                blk_lamps.extend(seat.lamp_positions)
            else:
                break

        # Flowerbeds (colorful green/floral raised beds breaking up empty lawns)
        max_flowers = 3 if len(group) >= 2 else 2
        for _ in range(max_flowers):
            flower = _try_place_zone("flowerbed", hl=2.2, hw=1.0)
            if flower is not None:
                blk_zones.append(flower)
            else:
                break

        # Trimmed courtyard hedges framing walkways & residential lawns
        max_hedges = 3 if len(group) >= 2 else 2
        for _ in range(max_hedges):
            hedge = _try_place_zone("hedge", hl=3.0, hw=0.45)
            if hedge is not None:
                blk_zones.append(hedge)
            else:
                break

        # Build cohesive paved yard polygons: driveways, parking pockets, and
        # entrance walkway strips connecting facades to the courtyard drive so
        # lawns are framed green islands rather than isolated pads on raw grass.
        hs_parts: list[Any] = []
        for bp in b_polys:
            apron = bp.buffer(2.2)
            if not apron.is_empty:
                hs_parts.append(apron)
        for z in blk_zones:
            if z.kind in {"parking", "dumpster", "seating"}:
                hs_parts.append(z.polygon.buffer(0.8))
        anchor_pt = road_pt if road_pt is not None else (float(ic.x), float(ic.y))
        if road_pt is not None:
            for z in blk_zones:
                if z.kind in {"parking", "playground", "seating"}:
                    drive = LineString([road_pt, z.center_xy]).buffer(1.8, cap_style="flat")
                    if not drive.is_empty:
                        hs_parts.append(drive)
        else:
            for z in blk_zones:
                if z.kind in {"parking", "playground", "seating"}:
                    walk = LineString([anchor_pt, z.center_xy]).buffer(1.4, cap_style="flat")
                    if not walk.is_empty:
                        hs_parts.append(walk)
        hardscape_polys: list[Polygon] = []
        if hs_parts:
            merged_hs = unary_union(hs_parts)
            # Exclude inner lawns/buildings only outside aprons via building core cut
            merged_hs = merged_hs.difference(unary_union(b_polys))
            if isinstance(merged_hs, Polygon) and not merged_hs.is_empty:
                hardscape_polys = [merged_hs]
            elif isinstance(merged_hs, MultiPolygon):
                hardscape_polys = [g for g in merged_hs.geoms if isinstance(g, Polygon) and not g.is_empty]

        result.blocks.append(
            CourtyardBlockPlan(
                block_id=block_id,
                building_osm_ids=b_ids,
                interior_polygon=interior,
                dominant_tangent_xy=(tx, ty),
                has_osm_playground=has_osm_pg,
                has_osm_pitch=has_osm_pitch,
                has_osm_parking=has_osm_pk,
                zones=tuple(blk_zones),
                parking_spots=tuple(blk_spots),
                lamp_positions=tuple(blk_lamps),
                linked_road_pt=road_pt,
                accessible=block_accessible,
                hardscape_polygons=tuple(hardscape_polys),
            )
        )

    return result


_CURBSIDE_PARKING_HIGHWAYS: frozenset[str] = frozenset(
    {"primary", "secondary", "tertiary", "residential", "unclassified"}
)


def generate_curbside_parking_spots(
    roads: Sequence[Any],
    *,
    ground_z: Callable[[float, float], float] | None = None,
    terrain_bounds: tuple[float, float, float, float] | None = None,
    keepout: SpatialKeepoutIndex | None = None,
    spacing_m: float = 11.0,
    junction_clear_m: float = 12.0,
    max_spots: int = 160,
    prefix: str = "curb_pk",
) -> list[ParkingSpot]:
    """Generate parallel curbside parking bays along urban avenues and streets.

    Bays are positioned right alongside the road edge (clear of intersections,
    crosswalks, bridges, tunnels, and keepout exclusions) so BeamNG 0.41's
    native parked-vehicles system spawns authentic Russian curbside traffic.
    """
    gz_fn = ground_z if ground_z is not None else (lambda _x, _y: 0.0)
    spots: list[ParkingSpot] = []
    bay_w = 2.4
    bay_l = 5.2
    placed_xy: list[tuple[float, float]] = []
    min_sep2 = (bay_l + 1.0) ** 2

    for r_idx, road in enumerate(roads or ()):
        if len(spots) >= max_spots:
            break
        if road is None or getattr(road, "bridge", False) or getattr(road, "tunnel", False):
            continue
        if not getattr(road, "drivable", True):
            continue
        hw = (getattr(road, "highway", "") or "").strip().lower()
        if hw not in _CURBSIDE_PARKING_HIGHWAYS:
            continue
        pts = getattr(road, "points", None)
        if pts is None:
            pts = getattr(road, "points_xy", None)
        if pts is None or len(pts) < 2:
            continue
        width_m = float(getattr(road, "width_m", 7.0) or 7.0)
        if width_m < 6.5:
            continue
        line = LineString([(float(p[0]), float(p[1])) for p in pts])
        total_len = float(line.length)
        if total_len < junction_clear_m * 2.0 + bay_l:
            continue
        # Right-hand curb offset inside/flush with outer edge (or shoulder bay on narrow roads)
        curb_off = max(2.2, width_m * 0.5 - bay_w * 0.5 + 0.15)
        s = junction_clear_m + bay_l * 0.5
        s_end = total_len - junction_clear_m - bay_l * 0.5
        while s <= s_end and len(spots) < max_spots:
            p_cur = line.interpolate(s)
            p_nxt = line.interpolate(min(total_len, s + 1.0))
            dx = float(p_nxt.x - p_cur.x)
            dy = float(p_nxt.y - p_cur.y)
            dlen = math.hypot(dx, dy)
            if dlen < 1e-4:
                s += spacing_m
                continue
            tx, ty = dx / dlen, dy / dlen
            # Right-hand side of travel direction: (ty, -tx)
            rx, ry = ty, -tx
            sx = float(p_cur.x) + rx * curb_off
            sy = float(p_cur.y) + ry * curb_off
            if not _in_bounds(sx, sy, terrain_bounds, margin=4.0):
                s += spacing_m
                continue
            if any((sx - px) ** 2 + (sy - py) ** 2 < min_sep2 for px, py in placed_xy):
                s += spacing_m
                continue
            if keepout is not None and not keepout.is_clear(
                sx, sy, z=float(gz_fn(sx, sy)),
                categories=(
                    KeepoutCategory.BUILDING,
                    KeepoutCategory.WATER,
                    KeepoutCategory.RAILWAY,
                    KeepoutCategory.AZS,
                ),
            ):
                s += spacing_m
                continue
            sz = float(gz_fn(sx, sy))
            spots.append(
                ParkingSpot(
                    spot_id=f"{prefix}_{r_idx}_{len(spots) + 1}",
                    x=sx,
                    y=sy,
                    z=sz,
                    tx=tx,
                    ty=ty,
                    width_m=bay_w,
                    length_m=bay_l,
                    source="curbside",
                    accessible=True,
                    linked_road_pt=(float(p_cur.x), float(p_cur.y)),
                )
            )
            placed_xy.append((sx, sy))
            s += spacing_m
    return spots


def build_parking_sites_payload(
    spots: Sequence[ParkingSpot | dict[str, Any]],
    *,
    name: str = "rusng_parking",
) -> dict[str, Any]:
    """Build a BeamNG 0.41 ``.sites.json`` payload defining ``parkingSpots``."""
    out_spots: list[dict[str, Any]] = []
    for i, sp in enumerate(spots):
        if isinstance(sp, ParkingSpot):
            sid, x, y, z, tx, ty = sp.spot_id, sp.x, sp.y, sp.z, sp.tx, sp.ty
            w_m, l_m, src = sp.width_m, sp.length_m, sp.source
        else:
            sid = str(sp.get("spot_id") or f"parking_{i + 1}")
            x = float(sp["x"])
            y = float(sp["y"])
            z = float(sp.get("z", 0.0))
            tx = float(sp.get("tx", 1.0))
            ty = float(sp.get("ty", 0.0))
            w_m = float(sp.get("width_m", PARKING_SPOT_WIDTH_M))
            l_m = float(sp.get("length_m", PARKING_SPOT_LENGTH_M))
            src = str(sp.get("source", "procedural"))
        # BeamNG vehicle local +Y points forward; align +Y with (tx, ty)
        yaw = math.atan2(-tx, ty)
        half_yaw = 0.5 * yaw
        out_spots.append(
            {
                "name": sid,
                "pos": [round(x, 3), round(y, 3), round(z, 3)],
                "rot": [0.0, 0.0, round(math.sin(half_yaw), 6), round(math.cos(half_yaw), 6)],
                "scl": [round(w_m, 2), round(l_m, 2), 2.2],
                "isMultiSpot": False,
                "tags": ["parking", src],
            }
        )
    return {
        "name": name,
        "parkingSpots": out_spots,
        "locations": [],
        "zones": [],
    }


def export_parking_sites(
    spots: Sequence[ParkingSpot | dict[str, Any]],
    level_dir: str | Path,
    *,
    filename: str = "parking.sites.json",
    name: str = "rusng_parking",
) -> Path:
    """Write ``levels/<id>/facilities/parking.sites.json`` for native BeamNG parked cars."""
    out_dir = Path(level_dir) / "facilities"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    payload = build_parking_sites_payload(spots, name=name)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return out_path


__all__ = [
    "DEFAULT_ACCESS_MAX_DIST_M",
    "DEFAULT_MAX_PAD_SLOPE",
    "PARKING_SPOT_LENGTH_M",
    "PARKING_SPOT_WIDTH_M",
    "CourtyardBlockPlan",
    "CourtyardPlanResult",
    "CourtyardZone",
    "OsmCourtyardFeatures",
    "OsmPolygonFeature",
    "ParkingSpot",
    "build_parking_sites_payload",
    "cluster_residential_blocks",
    "export_parking_sites",
    "extract_osm_courtyard_features",
    "generate_curbside_parking_spots",
    "generate_parking_spots_in_polygon",
    "plan_courtyard_blocks",
]
