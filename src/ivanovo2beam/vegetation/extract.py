"""Vegetation and forest area extraction from OpenStreetMap.

Extracts woodland, scrub, and meadow polygons from OSM closed ways and
multipolygon relations (with inner clearing cutouts) for Central Russian
ecosystems.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, box
from shapely.ops import linemerge, polygonize, unary_union
from shapely.validation import make_valid

from ivanovo2beam.vegetation.worldcover import (
    load_worldcover_cache,
    worldcover_to_forest_polygons,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from numpy.typing import NDArray

    from ivanovo2beam.gis.projection import RegionProjection
    from ivanovo2beam.osm.types import OsmData, OsmRelation, OsmWay

#: Tag values for woodland / dense tree canopy
FOREST_TAGS = frozenset({"wood", "forest"})

#: Tag values for bushes / undergrowth (tree_row is extracted separately as real trees)
SCRUB_TAGS = frozenset({"scrub", "heath"})

#: Tag values for grassy meadows / clearings
MEADOW_TAGS = frozenset(
    {"meadow", "grass", "allotments", "orchard", "village_green", "greenfield", "recreation_ground"}
)

#: Tag values for arable farmland / pastures
FARMLAND_TAGS = frozenset({"farmland", "farmyard"})

#: Urban park / garden / playground leisure tags
PARK_LEISURE_TAGS = frozenset({"park", "garden", "playground"})

#: Urban green landuse tags (distinguished from rural meadows via ``is_urban_green``)
URBAN_GREEN_LANDUSE_TAGS = frozenset({"village_green", "grass", "recreation_ground"})


@dataclass(frozen=True, slots=True)
class TreePoint:
    """One individual OSM ``natural=tree`` node in world metres."""

    osm_id: int
    xy: tuple[float, float]
    leaf_type: str | None = None
    height_m: float | None = None


@dataclass(slots=True)
class VegetationArea:
    """One contiguous vegetation polygon in world metres.

    Attributes:
        osm_id: Source OSM way or relation id.
        ring: ``(n, 2)`` closed exterior ring of world coordinates (m).
        kind: ``"forest"``, ``"scrub"``, ``"meadow"``, ``"farmland"``, or ``"park"``.
        holes: Optional tuple of closed ``(m, 2)`` inner clearing rings.
        area_m2: Net area in square metres (excluding clearings).
        leaf_type: ``"broadleaved"``, ``"needleleaved"``, ``"mixed"``, or None.
        name: Area or forest name if tagged.
        is_urban_green: True for urban parks, gardens, playgrounds, and town lawns.
    """

    osm_id: int
    ring: NDArray[np.float64]
    kind: str
    holes: tuple[NDArray[np.float64], ...] = ()
    area_m2: float = 0.0
    leaf_type: str | None = None
    name: str = ""
    is_urban_green: bool = False

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return (min_x, min_y, max_x, max_y) bounding box."""
        xs = self.ring[:, 0]
        ys = self.ring[:, 1]
        return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))

    def to_polygon(self) -> Polygon:
        """Return a Shapely ``Polygon`` preserving exterior ring and inner holes."""
        return Polygon(self.ring, self.holes)


class VegetationExtraction(list[VegetationArea]):
    """Backward-compatible container of ``VegetationArea`` polygons plus OSM tree points & rows."""

    def __init__(
        self,
        areas: Iterable[VegetationArea] = (),
        *,
        tree_points: Iterable[TreePoint] = (),
        tree_rows: Iterable[tuple[int, NDArray[np.float64], str | None]] = (),
        crosswalks: Iterable[tuple[float, float]] = (),
    ) -> None:
        super().__init__(areas)
        self.tree_points: list[TreePoint] = list(tree_points)
        self.tree_rows: list[tuple[int, NDArray[np.float64], str | None]] = list(tree_rows)
        self.crosswalks: list[tuple[float, float]] = list(crosswalks)

    def __bool__(self) -> bool:
        return len(self) > 0 or bool(self.tree_points) or bool(self.tree_rows)


@dataclass(slots=True)
class VegetationStats:
    """Diagnostics from vegetation extraction."""

    areas: int = 0
    relations: int = 0
    ways: int = 0
    forest_areas: int = 0
    scrub_areas: int = 0
    meadow_areas: int = 0
    farmland_areas: int = 0
    park_areas: int = 0
    urban_green_areas: int = 0
    tree_points: int = 0
    tree_rows: int = 0
    worldcover_areas: int = 0
    skipped_area: int = 0
    skipped_invalid: int = 0
    total_area_m2: float = 0.0
    by_kind: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary."""
        return {
            "areas": self.areas,
            "forest_areas": self.forest_areas,
            "scrub_areas": self.scrub_areas,
            "meadow_areas": self.meadow_areas,
            "farmland_areas": self.farmland_areas,
            "park_areas": self.park_areas,
            "urban_green_areas": self.urban_green_areas,
            "tree_points": self.tree_points,
            "tree_rows": self.tree_rows,
            "worldcover_areas": self.worldcover_areas,
            "relations": self.relations,
            "ways": self.ways,
            "total_area_km2": round(self.total_area_m2 / 1e6, 4),
            "by_kind": dict(sorted(self.by_kind.items(), key=lambda kv: -kv[1])),
        }


def _parse_height_m(tags: Mapping[str, str]) -> float | None:
    """Parse OSM ``height`` or ``est_height`` tag into metres when valid."""
    raw = tags.get("height") or tags.get("est_height")
    if not raw:
        return None
    cleaned = raw.strip().lower().rstrip("mм").strip().replace(",", ".")
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if not np.isfinite(val) or val < 0.5 or val > 60.0:
        return None
    return val


def _infer_leaf_type(tags: Mapping[str, str]) -> str | None:
    """Infer 'broadleaved', 'needleleaved', or 'mixed' from OSM vegetation tags."""
    lt = tags.get("leaf_type", "").strip().lower()
    if lt in {"broadleaved", "needleleaved", "mixed"}:
        return lt
    wood = tags.get("wood", "").strip().lower()
    if wood in {"coniferous", "conifers"}:
        return "needleleaved"
    if wood in {"deciduous", "broadleaved"}:
        return "broadleaved"
    if wood == "mixed":
        return "mixed"
    cycle = tags.get("leaf_cycle", "").strip().lower()
    if cycle == "evergreen":
        return "needleleaved"
    if cycle == "deciduous":
        return "broadleaved"
    return None


def _classify_vegetation_with_urban(tags: Mapping[str, str]) -> tuple[str | None, bool]:
    """Classify OSM tags into ``(kind, is_urban_green)``."""
    nat = tags.get("natural", "").strip().lower()
    lu = tags.get("landuse", "").strip().lower()
    leisure = tags.get("leisure", "").strip().lower()

    if leisure in PARK_LEISURE_TAGS:
        return "park", True
    if nat in FOREST_TAGS or lu in FOREST_TAGS:
        return "forest", False
    if nat in SCRUB_TAGS or lu in SCRUB_TAGS:
        return "scrub", False
    if lu in URBAN_GREEN_LANDUSE_TAGS:
        return "meadow", True
    if nat in MEADOW_TAGS or lu in MEADOW_TAGS:
        return "meadow", False
    if lu in FARMLAND_TAGS:
        return "farmland", False
    return None, False


def _classify_vegetation(tags: Mapping[str, str]) -> str | None:
    """Classify OSM tags into 'forest', 'scrub', 'meadow', 'farmland', or 'park'."""
    kind, _ = _classify_vegetation_with_urban(tags)
    return kind


def _orient_ring(coords: NDArray[np.float64], *, ccw: bool) -> NDArray[np.float64]:
    """Return ring coordinates oriented counter-clockwise (ccw=True) or clockwise (ccw=False)."""
    if coords.shape[0] < 4:
        return coords
    signed_area = float(
        0.5 * np.sum(coords[:-1, 0] * coords[1:, 1] - coords[1:, 0] * coords[:-1, 1])
    )
    if (ccw and signed_area < 0) or (not ccw and signed_area > 0):
        return coords[::-1].copy()
    return coords


def _extract_polygons(geom: Any) -> list[Polygon]:
    """Extract all non-empty valid Polygon parts from any Shapely geometry."""
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 0 else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty and g.area > 0]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g))
        return out
    return []


def _polygon_to_rings(
    poly: Polygon,
) -> tuple[NDArray[np.float64], tuple[NDArray[np.float64], ...]] | None:
    """Convert a Shapely Polygon into CCW exterior ring and CW hole rings."""
    ext = _orient_ring(np.asarray(poly.exterior.coords, dtype=np.float64), ccw=True)
    if ext.shape[0] < 4:
        return None
    holes: list[NDArray[np.float64]] = []
    for interior in poly.interiors:
        h = _orient_ring(np.asarray(interior.coords, dtype=np.float64), ccw=False)
        if h.shape[0] >= 4:
            holes.append(h)
    return ext, tuple(holes)


def _clean_polygon(points: NDArray[np.float64], tolerance_m: float) -> list[Polygon]:
    """Validate, close, and simplify a ring into one or more valid Polygons."""
    if points.shape[0] < 3:
        return []
    closed = points
    if not np.array_equal(points[0], points[-1]):
        closed = np.vstack((points, points[0]))
    if closed.shape[0] < 4:
        return []

    geom: Any = Polygon(closed)
    if not geom.is_valid:
        geom = make_valid(geom)

    polys = _extract_polygons(geom)
    if not polys:
        return []

    if tolerance_m > 0:
        simplified: list[Polygon] = []
        for poly in polys:
            simp = poly.simplify(tolerance_m, preserve_topology=True)
            if not simp.is_valid:
                simp = make_valid(simp)
            simplified.extend(_extract_polygons(simp))
        polys = simplified

    return polys


def _clean_ring(
    points: NDArray[np.float64], tolerance_m: float
) -> NDArray[np.float64] | None:
    """Validate, close, and simplify a ring (returning largest polygon exterior)."""
    polys = _clean_polygon(points, tolerance_m)
    if not polys:
        return None
    poly = max(polys, key=lambda g: g.area)
    coords = _orient_ring(np.asarray(poly.exterior.coords, dtype=np.float64), ccw=True)
    return coords if coords.shape[0] >= 4 else None


def _assemble_vegetation_multipolygon(
    relation: OsmRelation,
    osm: OsmData,
    projection: RegionProjection,
    simplify_tolerance_m: float,
    ways_by_id: dict[int, OsmWay],
) -> list[Polygon]:
    """Assemble multipolygon relation into outer shells with inner clearing holes."""
    outers: list[LineString] = []
    inners: list[LineString] = []

    for mtype, ref, role in relation.members:
        if mtype != "way":
            continue
        way = ways_by_id.get(ref)
        if way is None:
            continue
        coords = osm.way_coords(way)
        if len(coords) < 2:
            continue
        lons = np.asarray([c[0] for c in coords], dtype=np.float64)
        lats = np.asarray([c[1] for c in coords], dtype=np.float64)
        xs, ys = projection.geo_to_world_array(lons, lats)
        line = LineString(np.column_stack((xs, ys)))
        if not line.is_empty and line.length > 0:
            if role in {"outer", ""}:
                outers.append(line)
            elif role == "inner":
                inners.append(line)

    if not outers:
        return []

    outer_polys: list[Polygon] = []
    try:
        merged_outer = linemerge(outers)
        outer_polys = [p for p in polygonize(merged_outer) if p.area > 0]
    except Exception:
        outer_polys = []

    if not outer_polys:
        for line in outers:
            if line.is_ring and len(line.coords) >= 4:
                geom: Any = Polygon(line)
                if not geom.is_valid:
                    geom = make_valid(geom)
                outer_polys.extend(_extract_polygons(geom))

    if not outer_polys:
        return []

    inner_polys: list[Polygon] = []
    if inners:
        try:
            merged_inner = linemerge(inners)
            inner_polys = [p for p in polygonize(merged_inner) if p.area > 0]
        except Exception:
            inner_polys = []
        if not inner_polys:
            for line in inners:
                if line.is_ring and len(line.coords) >= 4:
                    geom_i: Any = Polygon(line)
                    if not geom_i.is_valid:
                        geom_i = make_valid(geom_i)
                    inner_polys.extend(_extract_polygons(geom_i))

    # Validate outer shells without premature hole-punching from nested outer rings
    valid_outers: list[Polygon] = []
    for p in outer_polys:
        shell = Polygon(p.exterior)
        if not shell.is_valid:
            valid_outers.extend(_extract_polygons(make_valid(shell)))
        elif shell.area > 0:
            valid_outers.append(shell)

    # Assign each inner clearing to its smallest enclosing outer shell whose area > inner.area
    inners_by_outer: dict[int, list[Polygon]] = {i: [] for i in range(len(valid_outers))}
    for inner in inner_polys:
        fixed_inners = _extract_polygons(make_valid(inner)) if not inner.is_valid else [inner]
        for fi in fixed_inners:
            rep = fi.representative_point()
            candidates = [
                (idx, op.area)
                for idx, op in enumerate(valid_outers)
                if op.area > fi.area and op.covers(rep)
            ]
            if candidates:
                best_idx = min(candidates, key=lambda item: item[1])[0]
                inners_by_outer[best_idx].append(fi)

    assembled: list[Polygon] = []
    for idx, outer_poly in enumerate(valid_outers):
        assigned = inners_by_outer[idx]
        if not assigned:
            assembled.append(outer_poly)
            continue
        try:
            cut_geom: Any = outer_poly.difference(unary_union(assigned))
            if not cut_geom.is_valid:
                cut_geom = make_valid(cut_geom)
            assembled.extend(_extract_polygons(cut_geom))
        except Exception:
            # Fallback to direct hole construction before dropping
            holes = [fi.exterior.coords for fi in assigned]
            poly_fb: Any = Polygon(outer_poly.exterior.coords, holes)
            if not poly_fb.is_valid:
                poly_fb = make_valid(poly_fb)
            assembled.extend(_extract_polygons(poly_fb))

    if simplify_tolerance_m > 0:
        simplified: list[Polygon] = []
        for poly in assembled:
            simp = poly.simplify(simplify_tolerance_m, preserve_topology=True)
            if not simp.is_valid:
                simp = make_valid(simp)
            simplified.extend(_extract_polygons(simp))
        assembled = simplified

    return assembled


def _extract_linestrings(geom: Any) -> list[LineString]:
    """Extract all non-empty LineString parts from any Shapely geometry."""
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom] if geom.length > 0 else []
    if isinstance(geom, MultiLineString):
        return [g for g in geom.geoms if isinstance(g, LineString) and not g.is_empty and g.length > 0]
    if hasattr(geom, "geoms"):
        out: list[LineString] = []
        for g in geom.geoms:
            out.extend(_extract_linestrings(g))
        return out
    return []


def _append_clipped_polygons(
    polys: list[Polygon],
    *,
    clip_box: Polygon | None,
    min_area_m2: float,
    osm_id_base: int,
    kind: str,
    leaf_type: str | None,
    name: str,
    areas: list[VegetationArea],
    stats: VegetationStats,
    is_relation: bool,
    is_urban_green: bool = False,
) -> None:
    """Clip polygons to bounds, validate winding, and append VegetationArea records."""
    part_idx = 0
    for poly in polys:
        if poly.is_empty or poly.area <= 0:
            continue

        target_polys: list[Polygon]
        if clip_box is not None:
            if not poly.intersects(clip_box):
                continue
            clipped = poly.intersection(clip_box)
            target_polys = _extract_polygons(clipped)
        else:
            target_polys = [poly]

        for tp in target_polys:
            area_m2 = float(tp.area)
            if area_m2 < min_area_m2:
                stats.skipped_area += 1
                continue

            rings = _polygon_to_rings(tp)
            if rings is None:
                stats.skipped_invalid += 1
                continue
            ring, holes = rings

            if is_relation:
                oid = -(abs(osm_id_base) * 1_000_000 + part_idx + 1)
            else:
                oid = osm_id_base if part_idx == 0 else (osm_id_base * 1_000_000 + part_idx)
            part_idx += 1

            areas.append(
                VegetationArea(
                    osm_id=oid,
                    ring=ring,
                    kind=kind,
                    holes=holes,
                    area_m2=area_m2,
                    leaf_type=leaf_type,
                    name=name,
                    is_urban_green=is_urban_green,
                )
            )
            if is_relation:
                stats.relations += 1
            else:
                stats.ways += 1


def extract_vegetation(
    osm: OsmData,
    projection: RegionProjection,
    *,
    clip_bounds: tuple[float, float, float, float] | None = None,
    min_area_m2: float = 100.0,
    simplify_tolerance_m: float = 2.0,
    worldcover_dir: str | Path | bool | None = None,
) -> tuple[VegetationExtraction, VegetationStats]:
    """Extract vegetation polygons, ``natural=tree`` points, and ``natural=tree_row`` alleys.

    Supports closed ways, linear ``natural=tree_row`` ways (extracted as tree
    polylines rather than scrub), point ``natural=tree`` nodes, urban
    ``leisure=park|garden|playground`` and ``landuse=village_green|grass|recreation_ground``
    polygons, multipolygon relations with inner clearings, and optional cached
    ESA WorldCover 10m canopy patches (when ``clip_bounds`` is given and
    ``worldcover_dir`` is not ``False``).
    """
    stats = VegetationStats()
    areas: list[VegetationArea] = []
    tree_points: list[TreePoint] = []
    tree_rows: list[tuple[int, NDArray[np.float64], str | None]] = []
    crosswalks: list[tuple[float, float]] = []
    ways_by_id: dict[int, OsmWay] = {w.id: w for w in osm.ways}
    relation_outer_way_ids: set[int] = set()
    clip_box = box(*clip_bounds) if clip_bounds is not None else None

    # 0. Process tagged point nodes (natural=tree and highway=crossing sightlines)
    if osm.node_tags:
        raw_tree_nodes: list[tuple[int, float, float, dict[str, str]]] = []
        raw_crossings: list[tuple[float, float]] = []
        for nid, ntags in osm.node_tags.items():
            nat = ntags.get("natural", "").strip().lower()
            if nat == "tree":
                coord = osm.nodes.get(nid)
                if coord is not None:
                    raw_tree_nodes.append((nid, coord[0], coord[1], ntags))
            elif ntags.get("highway", "").strip().lower() == "crossing":
                coord = osm.nodes.get(nid)
                if coord is not None:
                    raw_crossings.append(coord)

        if raw_tree_nodes:
            lons = np.asarray([t[1] for t in raw_tree_nodes], dtype=np.float64)
            lats = np.asarray([t[2] for t in raw_tree_nodes], dtype=np.float64)
            xs, ys = projection.geo_to_world_array(lons, lats)
            for (nid, _, _, ntags), wx, wy in zip(raw_tree_nodes, xs.tolist(), ys.tolist(), strict=True):
                if clip_bounds is not None and not (
                    clip_bounds[0] <= wx <= clip_bounds[2] and clip_bounds[1] <= wy <= clip_bounds[3]
                ):
                    continue
                tree_points.append(
                    TreePoint(
                        osm_id=int(nid),
                        xy=(float(wx), float(wy)),
                        leaf_type=_infer_leaf_type(ntags),
                        height_m=_parse_height_m(ntags),
                    )
                )

        if raw_crossings:
            lons = np.asarray([c[0] for c in raw_crossings], dtype=np.float64)
            lats = np.asarray([c[1] for c in raw_crossings], dtype=np.float64)
            xs, ys = projection.geo_to_world_array(lons, lats)
            for wx, wy in zip(xs.tolist(), ys.tolist(), strict=True):
                if clip_bounds is not None and not (
                    clip_bounds[0] <= wx <= clip_bounds[2] and clip_bounds[1] <= wy <= clip_bounds[3]
                ):
                    continue
                crosswalks.append((float(wx), float(wy)))

    # 1. Process multipolygon relations
    for relation in osm.relations:
        if relation.tags.get("type") != "multipolygon":
            continue
        kind, is_urban_green = _classify_vegetation_with_urban(relation.tags)
        if kind is None:
            continue

        polys = _assemble_vegetation_multipolygon(
            relation, osm, projection, simplify_tolerance_m, ways_by_id
        )
        if not polys:
            continue

        for mtype, ref, role in relation.members:
            if mtype == "way" and role in {"outer", ""}:
                relation_outer_way_ids.add(ref)

        _append_clipped_polygons(
            polys,
            clip_box=clip_box,
            min_area_m2=min_area_m2,
            osm_id_base=relation.id,
            kind=kind,
            leaf_type=_infer_leaf_type(relation.tags),
            name=relation.tags.get("name", ""),
            areas=areas,
            stats=stats,
            is_relation=True,
            is_urban_green=is_urban_green,
        )

    # 2. Process natural=tree_row polylines and closed vegetation ways
    for way in osm.ways:
        if way.id in relation_outer_way_ids:
            continue
        if way.tags.get("natural", "").strip().lower() == "tree_row":
            coords = osm.way_coords(way)
            if len(coords) < 2:
                continue
            lons = np.asarray([c[0] for c in coords], dtype=np.float64)
            lats = np.asarray([c[1] for c in coords], dtype=np.float64)
            xs, ys = projection.geo_to_world_array(lons, lats)
            pts = np.column_stack((xs, ys))
            line = LineString(pts)
            if line.is_empty or line.length <= 0:
                stats.skipped_invalid += 1
                continue
            if clip_box is not None:
                if not line.intersects(clip_box):
                    continue
                segments = _extract_linestrings(line.intersection(clip_box))
            else:
                segments = [line]
            leaf_type = _infer_leaf_type(way.tags)
            for seg in segments:
                seg_pts = np.asarray(seg.coords, dtype=np.float64)
                if seg_pts.shape[0] >= 2 and seg.length > 0:
                    tree_rows.append((int(way.id), seg_pts, leaf_type))
            continue

        kind, is_urban_green = _classify_vegetation_with_urban(way.tags)
        if kind is None or not way.is_closed:
            continue

        coords = osm.way_coords(way)
        if len(coords) < 3:
            continue
        lons = np.asarray([c[0] for c in coords], dtype=np.float64)
        lats = np.asarray([c[1] for c in coords], dtype=np.float64)
        xs, ys = projection.geo_to_world_array(lons, lats)
        pts = np.column_stack((xs, ys))

        polys = _clean_polygon(pts, simplify_tolerance_m)
        if not polys:
            stats.skipped_invalid += 1
            continue

        _append_clipped_polygons(
            polys,
            clip_box=clip_box,
            min_area_m2=min_area_m2,
            osm_id_base=way.id,
            kind=kind,
            leaf_type=_infer_leaf_type(way.tags),
            name=way.tags.get("name", ""),
            areas=areas,
            stats=stats,
            is_relation=False,
            is_urban_green=is_urban_green,
        )

    # 3. Supplement unmapped tree canopy from cached ESA WorldCover 10m raster (when available)
    if clip_bounds is not None and worldcover_dir is not False:
        corners = [
            projection.world_to_geo(x, y)
            for x in (clip_bounds[0], clip_bounds[2])
            for y in (clip_bounds[1], clip_bounds[3])
        ]
        geo_bbox = (
            min(c[0] for c in corners),
            min(c[1] for c in corners),
            max(c[0] for c in corners),
            max(c[1] for c in corners),
        )
        wc_cache = Path(worldcover_dir) if isinstance(worldcover_dir, (str, Path)) else None
        wc_grid = load_worldcover_cache(geo_bbox, cache_dir=wc_cache)
        if wc_grid is not None:
            exclude_geoms = [
                a.to_polygon()
                for a in areas
                if a.kind in {"forest", "farmland", "meadow", "scrub", "park"}
            ]
            wc_polys = worldcover_to_forest_polygons(
                wc_grid,
                projection,
                clip_bounds=clip_bounds,
                exclude_geoms=exclude_geoms,
                min_area_m2=max(400.0, min_area_m2),
            )
            for idx, wp in enumerate(wc_polys, start=1):
                rings = _polygon_to_rings(wp)
                if rings is None:
                    continue
                ring, holes = rings
                areas.append(
                    VegetationArea(
                        osm_id=-9_000_000_000 - idx,
                        ring=ring,
                        kind="forest",
                        holes=holes,
                        area_m2=float(wp.area),
                        leaf_type="mixed",
                        name="WorldCover Canopy",
                    )
                )
                stats.worldcover_areas += 1

    for a in areas:
        stats.by_kind[a.kind] = stats.by_kind.get(a.kind, 0) + 1
        stats.total_area_m2 += a.area_m2
        if a.kind == "forest":
            stats.forest_areas += 1
        elif a.kind == "scrub":
            stats.scrub_areas += 1
        elif a.kind == "meadow":
            stats.meadow_areas += 1
        elif a.kind == "farmland":
            stats.farmland_areas += 1
        elif a.kind == "park":
            stats.park_areas += 1
        if a.is_urban_green:
            stats.urban_green_areas += 1

    stats.areas = len(areas)
    stats.tree_points = len(tree_points)
    stats.tree_rows = len(tree_rows)
    return (
        VegetationExtraction(
            areas,
            tree_points=tree_points,
            tree_rows=tree_rows,
            crosswalks=crosswalks,
        ),
        stats,
    )
