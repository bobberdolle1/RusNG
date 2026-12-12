"""Private-sector yards, Russian fences (wood/profnastil/PO-2), gates, and pads.

Generates:
1. Explicit OSM ``barrier=fence|wall|hedge|gate`` segments clipped cleanly
   away from road and path carriageways.
2. Deterministic private-sector plot fences around detached/izba/cottage homes
   when no explicit OSM fence is already mapped nearby, with:
   - wooden picket, painted solid wood, corrugated ``profnastil``, or Soviet
     ``PO-2`` concrete slab styles;
   - driveway gates (``ворота``) and pedestrian wickets (``калитка``) oriented
     toward the nearest road;
   - optional courtyard ground pads and backyard sheds/garages when clear of
     existing buildings and roads;
   - strict zero-encroachment clipping against all roads, footways, tracks,
     railways, and waterways.

Exposes clean 2D plot/gate anchors so future ``ivanovo2beam.urban`` can tie
sidewalks and driveways directly to yard gates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

from ivanovo2beam.buildings.footprints import BuildingFootprint, ensure_counter_clockwise
from ivanovo2beam.buildings.grammar import BuildingGrammar, deterministic_unit

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from ivanovo2beam.gis.projection import RegionProjection
    from ivanovo2beam.osm.types import OsmData

#: Default fence heights & atlas tiling dimensions matching ``bld_atlas_fence``.
FENCE_SPECS: dict[str, tuple[float, float]] = {
    # style: (height_m, tile_width_m)
    "fence_wood_picket": (1.45, 2.0),
    "fence_wood_picket_painted": (1.45, 2.0),
    "fence_wood_solid": (1.80, 2.5),
    "fence_profnastil_green": (2.00, 2.5),
    "fence_profnastil_red": (2.00, 2.5),
    "fence_profnastil_galv": (2.00, 2.5),
    "fence_concrete_po2": (2.40, 4.0),
    "fence_gate_wood_metal": (1.90, 4.0),
}


@dataclass(frozen=True, slots=True)
class FenceSegment:
    """One fence polyline in world metres with optional road-facing gate."""

    osm_id: int
    points: NDArray[np.float64]
    style: str
    height_m: float
    has_gate: bool = False
    gate_center: tuple[float, float] | None = None
    gate_width_m: float = 3.8
    source: str = "synthetic:yard"


@dataclass(frozen=True, slots=True)
class YardPad:
    """Courtyard hardpack / gravel ground pad under a private-sector yard."""

    owner_osm_id: int
    ring: NDArray[np.float64]
    material: str = "bld_courtyard_pad"


@dataclass(frozen=True, slots=True)
class YardOutbuilding:
    """Synthesized backyard shed or garage inside a clear private-sector plot."""

    osm_id: int
    ring: NDArray[np.float64]
    klass: str
    height_m: float
    roof_shape: str
    wall_material: str
    roof_material: str


@dataclass(slots=True)
class PrivateYard:
    """Complete private-sector plot layout, also queryable by ``urban/``."""

    owner_osm_id: int
    plot_ring: NDArray[np.float64]
    fences: list[FenceSegment] = field(default_factory=list)
    yard_pad: YardPad | None = None
    outbuildings: list[YardOutbuilding] = field(default_factory=list)
    gate_anchor: tuple[float, float] | None = None
    road_facing_yaw_rad: float = 0.0


def build_road_keepout_geoms(
    roads: Sequence[Any] | None,
    *,
    extra_margin_m: float = 1.2,
    paved_extra_margin_m: float | None = None,
) -> list[Polygon]:
    """Buffer road/path/track centrelines and junction mouths into 2D keepout polygons."""
    if not roads:
        return []
    out: list[Polygon] = []
    endpoint_hits: dict[tuple[int, int], list[float]] = {}
    _unpaved_hw = {"track", "path", "footway", "cycleway", "steps"}

    for road in roads:
        pts = getattr(road, "points", None)
        if pts is None or len(pts) < 2:
            continue
        width = float(getattr(road, "width_m", 4.0) or 4.0)
        hw_tag = str(getattr(road, "highway", "") or "").strip().lower()
        is_paved = hw_tag not in _unpaved_hw and bool(getattr(road, "drivable", True))
        margin = (
            paved_extra_margin_m
            if (is_paved and paved_extra_margin_m is not None)
            else extra_margin_m
        )
        hw = max(1.2, width * 0.5 + margin)
        try:
            line = LineString(pts)
            if line.length < 0.2:
                continue
            buf = line.buffer(hw, cap_style="round" if is_paved else "flat", join_style="mitre", mitre_limit=2.0)
            if isinstance(buf, Polygon) and not buf.is_empty and buf.area > 0:
                out.append(buf)
            elif isinstance(buf, MultiPolygon):
                out.extend(g for g in buf.geoms if not g.is_empty and g.area > 0)
            if is_paved:
                for p in (pts[0], pts[-1]):
                    jkey = (round(float(p[0]) * 2.0), round(float(p[1]) * 2.0))
                    endpoint_hits.setdefault(jkey, []).append(hw)
        except Exception:
            continue

    # Add modest intersection disks where >=3 paved road arms meet
    for (jx2, jy2), hws in endpoint_hits.items():
        if len(hws) >= 3:
            r = max(hws) + 1.5
            out.append(Point(jx2 * 0.5, jy2 * 0.5).buffer(r))
    return out


_RESIDENTIAL_OSM_TAGS = frozenset(
    {
        "house",
        "detached",
        "semidetached_house",
        "terrace",
        "dacha",
        "cottage",
        "cabin",
        "bungalow",
        "farm",
        "allotment_house",
        "residential",
    }
)

_NON_RESIDENTIAL_LANDUSE = frozenset({"industrial", "commercial", "retail", "garages", "railway"})


def _is_zigzag_or_fragment(coords: NDArray[np.float64], *, min_length_m: float = 3.0) -> bool:
    """Return True if a fence polyline is a tiny stub or stair-step zigzag artifact."""
    if coords.shape[0] < 2:
        return True
    diffs = np.diff(coords[:, :2], axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total_len = float(np.sum(seg_lens))
    if total_len < min_length_m:
        return True

    # Filter consecutive non-zero segments for turning-angle analysis
    dirs: list[tuple[float, float, float]] = []
    for i, slen in enumerate(seg_lens):
        if slen >= 0.25:
            dirs.append((float(diffs[i, 0] / slen), float(diffs[i, 1] / slen), float(slen)))
    if len(dirs) < 3:
        return False

    # Count sharp alternating reversals (+90, -90, +90...) typical of stair-step zigzags;
    # convex rectangular plots always turn in the same signed direction.
    sharp_signs: list[int] = []
    short_sharp_turns = 0
    for i in range(len(dirs) - 1):
        ux, uy, l0 = dirs[i]
        vx, vy, l1 = dirs[i + 1]
        dot = max(-1.0, min(1.0, ux * vx + uy * vy))
        cross = ux * vy - uy * vx
        ang = math.degrees(math.acos(dot))
        if ang >= 55.0 and abs(cross) > 0.25:
            sharp_signs.append(1 if cross > 0 else -1)
            if min(l0, l1) < 14.0:
                short_sharp_turns += 1

    alternating_flips = sum(
        1 for i in range(len(sharp_signs) - 1) if sharp_signs[i] != sharp_signs[i + 1]
    )
    if alternating_flips >= 2 and short_sharp_turns >= 2:
        return True
    # Extreme meandering / hairball in open field (chord << arc length while open)
    chord = float(math.hypot(coords[-1, 0] - coords[0, 0], coords[-1, 1] - coords[0, 1]))
    is_closed = chord < 2.0
    if not is_closed and len(dirs) >= 6 and chord > 1.0 and (total_len / chord) > 2.6 and alternating_flips >= 1:
        return True
    return False


def _collect_building_context_from_osm(
    osm: OsmData,
    projection: RegionProjection,
    clip_bounds: tuple[float, float, float, float] | None,
) -> tuple[bool, list[Polygon], list[Polygon]]:
    """Extract ``(has_buildings, residential_polys, all_building_polys)`` from ``OsmData``."""
    res_polys: list[Polygon] = []
    all_polys: list[Polygon] = []
    for way in getattr(osm, "ways", ()) or ():
        btag = (way.tags.get("building") or "").strip().lower()
        if not btag or btag == "no":
            continue
        coords = osm.way_coords(way)
        if len(coords) < 3:
            continue
        lons = np.asarray([c[0] for c in coords], dtype=np.float64)
        lats = np.asarray([c[1] for c in coords], dtype=np.float64)
        xs, ys = projection.geo_to_world_array(lons, lats)
        pts = np.column_stack((xs, ys))
        if clip_bounds is not None:
            x0, y0, x1, y1 = clip_bounds
            if (
                float(pts[:, 0].max()) < x0 - 40.0
                or float(pts[:, 0].min()) > x1 + 40.0
                or float(pts[:, 1].max()) < y0 - 40.0
                or float(pts[:, 1].min()) > y1 + 40.0
            ):
                continue
        try:
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not isinstance(poly, Polygon) or poly.is_empty or poly.area < 12.0:
                continue
        except Exception:
            continue
        all_polys.append(poly)
        lu = (way.tags.get("landuse") or "").strip().lower()
        if lu in _NON_RESIDENTIAL_LANDUSE:
            continue
        levels_str = (way.tags.get("building:levels") or "").strip()
        try:
            levels = float(levels_str.split()[0]) if levels_str else 1.0
        except Exception:
            levels = 1.0
        if btag in _RESIDENTIAL_OSM_TAGS and levels <= 3.0 and poly.area <= 420.0:
            res_polys.append(poly)
        elif btag == "yes" and 25.0 <= poly.area <= 360.0 and levels <= 2.5:
            res_polys.append(poly)
    return (len(all_polys) > 0, res_polys, all_polys)


def _resolve_osm_barrier_style(tags: Any, oid: int) -> tuple[str, float]:
    """Map OSM ``barrier=*`` / ``fence_type=*`` / ``material=*`` tags to a fence style."""
    barrier = (tags.get("barrier") or "fence").strip().lower()
    ftype = (tags.get("fence_type") or "").strip().lower()
    mat = (tags.get("material") or tags.get("building:material") or "").strip().lower()
    colour = (tags.get("colour") or "").strip().lower()

    if barrier == "gate":
        return ("fence_gate_wood_metal", 1.9)
    if barrier == "wall" or mat in {"concrete", "brick", "stone", "masonry"} or ftype in {"concrete", "po2", "panel", "brick"}:
        return ("fence_concrete_po2", 2.4)
    if ftype in {"chain_link", "wire", "mesh"}:
        return ("fence_profnastil_galv", 1.7)
    if mat in {"metal", "steel", "iron", "corrugated_metal"} or ftype in {"metal", "corrugated_metal", "profnastil", "sheet_metal"}:
        if "red" in colour or "brown" in colour:
            return ("fence_profnastil_red", 2.0)
        if "green" in colour:
            return ("fence_profnastil_green", 2.0)
        return ("fence_profnastil_galv" if oid % 2 == 0 else "fence_profnastil_green", 2.0)
    if ftype in {"picket", "split_rail"}:
        return ("fence_wood_picket_painted" if oid % 2 == 0 else "fence_wood_picket", 1.45)
    if mat in {"wood", "timber"} or ftype in {"wood", "plank", "board"}:
        return ("fence_wood_solid", 1.8)
    return ("fence_wood_picket" if oid % 3 == 0 else "fence_wood_solid", 1.6)


def _clip_polyline_outside_keepout(
    line: LineString,
    keepout_tree: STRtree | None,
    keepout_geoms: Sequence[Polygon],
    *,
    min_length_m: float = 2.5,
) -> list[NDArray[np.float64]]:
    """Subtract road/path keepouts from a fence line and return valid polylines."""
    if line.is_empty or line.length < min_length_m:
        return []
    geom: Any = line
    if keepout_tree is not None and keepout_geoms:
        hits = keepout_tree.query(line)
        if len(hits) > 0:
            union_hit = unary_union([keepout_geoms[int(i)] for i in hits])
            try:
                geom = line.difference(union_hit)
            except Exception:
                return []
    lines: list[NDArray[np.float64]] = []
    if geom.is_empty:
        return []
    parts = getattr(geom, "geoms", [geom])
    for part in parts:
        if part.geom_type == "LineString" and part.length >= min_length_m:
            simplified = part.simplify(0.15, preserve_topology=True)
            coords = np.asarray(simplified.coords, dtype=np.float64)
            if coords.shape[0] >= 2:
                lines.append(coords)
    return lines


def filter_valid_yard_fences(
    segments: Sequence[FenceSegment],
    *,
    buildings: Sequence[BuildingFootprint] | None = None,
    residential_polys: Sequence[Polygon] | None = None,
    roads: Sequence[Any] | None = None,
    junction_polys: Sequence[Any] | None = None,
    max_house_dist_m: float = 20.0,
    min_length_m: float = 3.0,
) -> list[FenceSegment]:
    """Keep only fences tightly bound to valid residential yards, free of zigzags & roads."""
    res_list: list[Polygon] = list(residential_polys or ())
    if buildings is not None:
        for b in buildings:
            if b.klass not in {"house", "yes"} or b.part or b.levels > 3.0:
                continue
            if not (25.0 <= b.area_m2 <= 420.0):
                continue
            if (b.landuse_zone or "").lower() in _NON_RESIDENTIAL_LANDUSE:
                continue
            p = Polygon(b.ring, b.holes)
            if not p.is_valid:
                p = p.buffer(0)
            if isinstance(p, Polygon) and not p.is_empty and p.area > 0:
                res_list.append(p)

    res_buffers = [p.buffer(max_house_dist_m) for p in res_list]
    res_buf_tree = STRtree(res_buffers) if res_buffers else None

    keepout_geoms = build_road_keepout_geoms(roads, extra_margin_m=1.2, paved_extra_margin_m=1.6)
    if junction_polys:
        for jpoly in junction_polys:
            try:
                jp = Polygon(jpoly) if not isinstance(jpoly, Polygon) else jpoly
                if not jp.is_valid:
                    jp = jp.buffer(0)
                if isinstance(jp, Polygon) and not jp.is_empty:
                    keepout_geoms.append(jp.buffer(0.6))
            except Exception:
                continue
    keepout_tree = STRtree(keepout_geoms) if keepout_geoms else None

    kept: list[FenceSegment] = []
    for seg in segments:
        if seg.points.shape[0] < 2:
            continue
        line = LineString(seg.points)
        if line.is_empty or (not seg.has_gate and line.length < min_length_m):
            continue

        # Clip away paved roads, junctions, and non-residential stretches
        clipped_coords = _clip_polyline_outside_keepout(
            line,
            keepout_tree,
            keepout_geoms,
            min_length_m=(2.0 if seg.has_gate else min_length_m),
        )
        for coords in clipped_coords:
            cand_line = LineString(coords)
            if not seg.has_gate and _is_zigzag_or_fragment(coords, min_length_m=min_length_m):
                continue

            if res_buffers and res_buf_tree is not None:
                hits = res_buf_tree.query(cand_line)
                if len(hits) == 0:
                    continue
                yard_zone = unary_union([res_buffers[int(i)] for i in hits])
                try:
                    in_yard = cand_line.intersection(yard_zone)
                except Exception:
                    continue
                if in_yard.is_empty:
                    continue
                parts = getattr(in_yard, "geoms", [in_yard])
                for part in parts:
                    if part.geom_type != "LineString":
                        continue
                    p_len = float(part.length)
                    if p_len < (2.0 if seg.has_gate else min_length_m):
                        continue
                    p_coords = np.asarray(part.coords, dtype=np.float64)
                    if not seg.has_gate and _is_zigzag_or_fragment(p_coords, min_length_m=min_length_m):
                        continue
                    kept.append(
                        FenceSegment(
                            osm_id=seg.osm_id,
                            points=p_coords,
                            style=seg.style,
                            height_m=seg.height_m,
                            has_gate=seg.has_gate,
                            gate_center=seg.gate_center,
                            gate_width_m=seg.gate_width_m,
                            source=seg.source,
                        )
                    )
            else:
                kept.append(
                    FenceSegment(
                        osm_id=seg.osm_id,
                        points=coords,
                        style=seg.style,
                        height_m=seg.height_m,
                        has_gate=seg.has_gate,
                        gate_center=seg.gate_center,
                        gate_width_m=seg.gate_width_m,
                        source=seg.source,
                    )
                )
    return kept


def extract_osm_barriers(
    osm: OsmData,
    projection: RegionProjection,
    *,
    clip_bounds: tuple[float, float, float, float] | None = None,
    roads: Sequence[Any] | None = None,
    buildings: Sequence[BuildingFootprint] | None = None,
    junction_polys: Sequence[Any] | None = None,
    max_house_dist_m: float = 20.0,
) -> list[FenceSegment]:
    """Extract explicit OSM ``barrier=fence|wall|hedge|gate`` ways tied to residential yards.

    Filters out open-field/park barriers, retaining walls, zigzag fragments,
    and segments intersecting paved carriageways or junctions.
    """
    keepout_geoms = build_road_keepout_geoms(roads, extra_margin_m=1.0, paved_extra_margin_m=1.5)
    if junction_polys:
        for jpoly in junction_polys:
            try:
                jp = Polygon(jpoly) if not isinstance(jpoly, Polygon) else jpoly
                if not jp.is_valid:
                    jp = jp.buffer(0)
                if isinstance(jp, Polygon) and not jp.is_empty:
                    keepout_geoms.append(jp.buffer(0.6))
            except Exception:
                continue

    has_buildings_ctx = False
    res_polys: list[Polygon] = []
    all_bld_polys: list[Polygon] = []
    if buildings is not None:
        has_buildings_ctx = True
        for b in buildings:
            p = Polygon(b.ring, b.holes)
            if not p.is_valid:
                p = p.buffer(0)
            if not isinstance(p, Polygon) or p.is_empty or p.area <= 0:
                continue
            all_bld_polys.append(p)
            if (
                b.klass in {"house", "yes"}
                and not b.part
                and b.levels <= 3.0
                and 25.0 <= b.area_m2 <= 420.0
                and (b.landuse_zone or "").lower() not in _NON_RESIDENTIAL_LANDUSE
            ):
                res_polys.append(p)
    else:
        has_buildings_ctx, res_polys, all_bld_polys = _collect_building_context_from_osm(
            osm, projection, clip_bounds
        )

    for bp in all_bld_polys:
        keepout_geoms.append(bp.buffer(0.25))

    keepout_tree = STRtree(keepout_geoms) if keepout_geoms else None
    raw_segments: list[FenceSegment] = []

    for way in osm.ways:
        barrier = (way.tags.get("barrier") or "").strip().lower()
        if barrier not in {"fence", "wall", "hedge", "gate"}:
            continue
        # When building context exists, skip barriers explicitly inside non-residential landuse
        if has_buildings_ctx and not res_polys:
            continue
        coords = osm.way_coords(way)
        if len(coords) < 2:
            continue
        lons = np.asarray([c[0] for c in coords], dtype=np.float64)
        lats = np.asarray([c[1] for c in coords], dtype=np.float64)
        xs, ys = projection.geo_to_world_array(lons, lats)
        pts = np.column_stack((xs, ys))
        if clip_bounds is not None:
            x0, y0, x1, y1 = clip_bounds
            if float(pts[:, 0].max()) < x0 or float(pts[:, 0].min()) > x1 or float(pts[:, 1].max()) < y0 or float(pts[:, 1].min()) > y1:
                continue
        style, default_h = _resolve_osm_barrier_style(way.tags, way.id)
        try:
            h_str = way.tags.get("height")
            height_m = float(h_str.split()[0]) if h_str else default_h
            height_m = float(np.clip(height_m, 0.8, 3.5))
        except Exception:
            height_m = default_h

        for clipped in _clip_polyline_outside_keepout(
            LineString(pts),
            keepout_tree,
            keepout_geoms,
            min_length_m=1.8 if barrier == "gate" else 3.0,
        ):
            if barrier != "gate" and _is_zigzag_or_fragment(clipped, min_length_m=3.0):
                continue
            raw_segments.append(
                FenceSegment(
                    osm_id=way.id,
                    points=clipped,
                    style=style,
                    height_m=height_m,
                    has_gate=(barrier == "gate"),
                    gate_center=(
                        (float(clipped[:, 0].mean()), float(clipped[:, 1].mean()))
                        if barrier == "gate"
                        else None
                    ),
                    source="osm:barrier",
                )
            )

    if not has_buildings_ctx:
        return raw_segments
    if not res_polys:
        return []
    return filter_valid_yard_fences(
        raw_segments,
        residential_polys=res_polys,
        roads=None,
        max_house_dist_m=max_house_dist_m,
        min_length_m=3.0,
    )


def _oriented_plot_polygon(
    house_poly: Polygon,
    *,
    front_dir: tuple[float, float],
    oid: int,
) -> Polygon:
    """Create a realistic rectangular/oriented plot envelope around a house footprint."""
    mrr = house_poly.minimum_rotated_rectangle
    coords = np.asarray(mrr.exterior.coords, dtype=np.float64)[:-1]
    if coords.shape[0] < 4:
        return house_poly.buffer(4.5, join_style="mitre")

    # Axis 0 = edge 0->1, Axis 1 = edge 1->2
    e0 = coords[1] - coords[0]
    l0 = float(np.hypot(e0[0], e0[1]))
    e1 = coords[2] - coords[1]
    l1 = float(np.hypot(e1[0], e1[1]))
    if l0 < 1e-3 or l1 < 1e-3:
        return house_poly.buffer(4.5, join_style="mitre")

    u = e0 / l0
    v = e1 / l1
    center = coords.mean(axis=0)

    # Setbacks: compact front setback facing road, deeper backyard opposite road
    side_pad = 3.2 + deterministic_unit(oid, 131) * 2.2
    front_pad = 2.8 + deterministic_unit(oid, 137) * 1.8
    back_pad = 5.5 + deterministic_unit(oid, 139) * 4.5

    fx, fy = front_dir
    dot_u = float(u[0] * fx + u[1] * fy)
    dot_v = float(v[0] * fx + v[1] * fy)

    if abs(dot_u) >= abs(dot_v):
        # u points toward/away from road
        du_pos = front_pad if dot_u > 0 else back_pad
        du_neg = back_pad if dot_u > 0 else front_pad
        dv_pos = side_pad
        dv_neg = side_pad
    else:
        du_pos = side_pad
        du_neg = side_pad
        dv_pos = front_pad if dot_v > 0 else back_pad
        dv_neg = back_pad if dot_v > 0 else front_pad

    hu_pos = l0 * 0.5 + du_pos
    hu_neg = l0 * 0.5 + du_neg
    hv_pos = l1 * 0.5 + dv_pos
    hv_neg = l1 * 0.5 + dv_neg

    corners = np.array(
        [
            center - hu_neg * u - hv_neg * v,
            center + hu_pos * u - hv_neg * v,
            center + hu_pos * u + hv_pos * v,
            center - hu_neg * u + hv_pos * v,
        ],
        dtype=np.float64,
    )
    poly = Polygon(corners)
    if not poly.is_valid or poly.area <= house_poly.area:
        return house_poly.buffer(4.5, join_style="mitre")
    return poly


def _choose_gate_on_ring(
    ring: NDArray[np.float64],
    road_pt: tuple[float, float] | None,
) -> tuple[int, tuple[float, float], float] | None:
    """Return ``(edge_idx, midpoint, edge_length)`` for the fence edge facing the road."""
    if ring.shape[0] < 4:
        return None
    best_idx = -1
    best_score = float("inf")
    best_mid = (0.0, 0.0)
    best_len = 0.0

    for i in range(ring.shape[0] - 1):
        p0 = ring[i]
        p1 = ring[i + 1]
        elen = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if elen < 4.2:
            continue
        mx = 0.5 * (float(p0[0]) + float(p1[0]))
        my = 0.5 * (float(p0[1]) + float(p1[1]))
        if road_pt is not None:
            d = math.hypot(mx - road_pt[0], my - road_pt[1])
        else:
            d = float(i)
        if d < best_score:
            best_score = d
            best_idx = i
            best_mid = (mx, my)
            best_len = elen

    if best_idx < 0:
        return None
    return (best_idx, best_mid, best_len)


def generate_private_sector_yards(
    buildings: Sequence[BuildingFootprint],
    grammars: dict[int, BuildingGrammar],
    *,
    roads: Sequence[Any] | None = None,
    explicit_barriers: Sequence[FenceSegment] | None = None,
    junction_polys: Sequence[Any] | None = None,
    synthesize_outbuildings: bool = True,
) -> list[PrivateYard]:
    """Synthesize private-sector fences, gates, yard pads, and optional sheds/garages.

    Guaranteed to tightly enclose valid residential houses, never cross paved
    carriageways or junctions, and never emit disconnected/zigzag stubs.
    """
    if not buildings:
        return []

    keepout_geoms = build_road_keepout_geoms(roads, extra_margin_m=1.2, paved_extra_margin_m=1.5)
    if junction_polys:
        for jpoly in junction_polys:
            try:
                jp = Polygon(jpoly) if not isinstance(jpoly, Polygon) else jpoly
                if not jp.is_valid:
                    jp = jp.buffer(0)
                if isinstance(jp, Polygon) and not jp.is_empty:
                    keepout_geoms.append(jp.buffer(0.6))
            except Exception:
                continue
    keepout_tree = STRtree(keepout_geoms) if keepout_geoms else None

    road_lines: list[LineString] = []
    if roads:
        for r in roads:
            pts = getattr(r, "points", None)
            if pts is not None and len(pts) >= 2:
                line = LineString(pts)
                if line.length > 0.5:
                    road_lines.append(line)
    road_line_tree = STRtree(road_lines) if road_lines else None

    bld_polys: list[Polygon] = []
    bld_centroids: list[tuple[float, float]] = []
    for b in buildings:
        p = Polygon(b.ring, b.holes)
        if not p.is_valid:
            p = p.buffer(0)
        bld_polys.append(p)
        bld_centroids.append(b.centroid)
    bld_tree = STRtree(bld_polys) if bld_polys else None

    barrier_geoms = [LineString(seg.points) for seg in (explicit_barriers or ()) if len(seg.points) >= 2]
    barrier_tree = STRtree(barrier_geoms) if barrier_geoms else None

    yards: list[PrivateYard] = []

    for b_idx, fp in enumerate(buildings):
        gram = grammars.get(fp.osm_id)
        if gram is None or not gram.has_private_yard or gram.fence_style is None:
            continue
        if fp.klass not in {"house", "yes"} or fp.part or not (25.0 <= fp.area_m2 <= 380.0):
            continue

        house_poly = bld_polys[b_idx]
        if house_poly.is_empty or house_poly.area <= 0:
            continue
        cx, cy = bld_centroids[b_idx]

        # Skip if explicit OSM barrier already exists around this plot
        if barrier_tree is not None:
            near_bars = barrier_tree.query(house_poly.buffer(5.0))
            if len(near_bars) > 0:
                continue

        # Find nearest road point to orient front gate and setback
        nearest_road_pt: tuple[float, float] | None = None
        nearest_road_dist = float("inf")
        front_dir = (0.0, -1.0)
        if road_line_tree is not None:
            search_box = box(cx - 80.0, cy - 80.0, cx + 80.0, cy + 80.0)
            cand_indices = road_line_tree.query(search_box)
            if len(cand_indices) > 0:
                pt_c = Point(cx, cy)
                for ridx in cand_indices:
                    rl = road_lines[int(ridx)]
                    d = float(rl.distance(pt_c))
                    if d < nearest_road_dist:
                        nearest_road_dist = d
                        proj_pt = rl.interpolate(rl.project(pt_c))
                        nearest_road_pt = (float(proj_pt.x), float(proj_pt.y))
                if nearest_road_pt is not None:
                    dx = nearest_road_pt[0] - cx
                    dy = nearest_road_pt[1] - cy
                    dist = math.hypot(dx, dy)
                    if dist > 1e-3:
                        front_dir = (dx / dist, dy / dist)
            # Isolated huts/barns > 65 m from any mapped road should not sprout synthetic fences
            if nearest_road_pt is None or nearest_road_dist > 65.0:
                continue

        plot_poly: Any = _oriented_plot_polygon(house_poly, front_dir=front_dir, oid=fp.osm_id)

        # Clip away neighboring buildings (+0.9m) and half-planes to close neighbors
        if bld_tree is not None:
            neighbor_hits = bld_tree.query(plot_poly.buffer(1.0))
            blockers: list[Polygon] = []
            for n_idx_raw in neighbor_hits:
                n_idx = int(n_idx_raw)
                if n_idx == b_idx:
                    continue
                nb = bld_polys[n_idx]
                blockers.append(nb.buffer(1.0, join_style="mitre"))
                # If a neighboring house is very close, trim plot at midpoint plane
                if house_poly.distance(nb) < 11.0:
                    nx, ny = bld_centroids[n_idx]
                    mx, my = 0.5 * (cx + nx), 0.5 * (cy + ny)
                    vx, vy = nx - cx, ny - cy
                    vlen = math.hypot(vx, vy)
                    if vlen > 1e-3:
                        ux, uy = vx / vlen, vy / vlen
                        # Half-plane on neighbor side beyond midpoint
                        px, py = -uy, ux
                        far = 60.0
                        half_space = Polygon(
                            [
                                (mx - px * far, my - py * far),
                                (mx + px * far, my + py * far),
                                (mx + px * far + ux * far, my + py * far + uy * far),
                                (mx - px * far + ux * far, my - py * far + uy * far),
                            ]
                        )
                        blockers.append(half_space)
            if blockers:
                try:
                    plot_poly = plot_poly.difference(unary_union(blockers))
                except Exception:
                    continue

        # Subtract road/path keepout zones strictly
        if keepout_tree is not None and keepout_geoms:
            road_hits = keepout_tree.query(plot_poly)
            if len(road_hits) > 0:
                try:
                    plot_poly = plot_poly.difference(
                        unary_union([keepout_geoms[int(i)] for i in road_hits])
                    )
                except Exception:
                    continue

        # Re-select polygon piece containing house centroid and simplify tiny road-clip notches
        if isinstance(plot_poly, MultiPolygon):
            pt_c = Point(cx, cy)
            containing = [g for g in plot_poly.geoms if g.contains(pt_c) or g.distance(pt_c) < 0.5]
            if not containing:
                continue
            plot_poly = max(containing, key=lambda g: g.area)
        if not isinstance(plot_poly, Polygon) or plot_poly.is_empty:
            continue
        if not plot_poly.contains(Point(cx, cy)) and plot_poly.distance(Point(cx, cy)) > 0.5:
            continue
        if plot_poly.area < house_poly.area + 18.0:
            continue
        plot_poly = plot_poly.simplify(0.20, preserve_topology=True)
        if not isinstance(plot_poly, Polygon) or plot_poly.is_empty or plot_poly.area < house_poly.area + 18.0:
            continue

        plot_ring = ensure_counter_clockwise(np.asarray(plot_poly.exterior.coords, dtype=np.float64))
        fence_style = gram.fence_style
        fence_h, _ = FENCE_SPECS.get(fence_style, (1.6, 2.5))

        gate_info = _choose_gate_on_ring(plot_ring, nearest_road_pt)
        fences: list[FenceSegment] = []
        gate_anchor: tuple[float, float] | None = None

        if gate_info is None:
            fences.append(
                FenceSegment(
                    osm_id=-abs(fp.osm_id * 10 + 1),
                    points=plot_ring,
                    style=fence_style,
                    height_m=fence_h,
                    has_gate=False,
                    source="synthetic:yard",
                )
            )
        else:
            edge_idx, gate_mid, edge_len = gate_info
            gate_anchor = gate_mid
            gate_w = min(3.8, max(2.8, edge_len * 0.45))

            p0 = plot_ring[edge_idx]
            p1 = plot_ring[edge_idx + 1]
            dx = float(p1[0] - p0[0]) / edge_len
            dy = float(p1[1] - p0[1]) / edge_len
            half_gw = 0.5 * gate_w
            g_start = np.array([gate_mid[0] - dx * half_gw, gate_mid[1] - dy * half_gw], dtype=np.float64)
            g_end = np.array([gate_mid[0] + dx * half_gw, gate_mid[1] + dy * half_gw], dtype=np.float64)

            # Continuous fence wrap from g_end -> remaining ring -> g_start
            after_pts = [g_end, *plot_ring[edge_idx + 1 : -1], *plot_ring[: edge_idx + 1], g_start]
            fence_pts = np.asarray(after_pts, dtype=np.float64)
            # Guard against concave/notched plots where another fence edge could cross the driveway
            fence_parts: list[NDArray[np.float64]] = [fence_pts]
            if nearest_road_pt is not None:
                drv_dx = nearest_road_pt[0] - gate_mid[0]
                drv_dy = nearest_road_pt[1] - gate_mid[1]
                drv_len = math.hypot(drv_dx, drv_dy)
                if drv_len > 0.5:
                    drv_line = LineString(
                        [
                            (
                                gate_mid[0] - (drv_dx / drv_len) * 1.5,
                                gate_mid[1] - (drv_dy / drv_len) * 1.5,
                            ),
                            nearest_road_pt,
                        ]
                    )
                    drv_clear = drv_line.buffer(max(1.0, half_gw - 0.15), cap_style="flat")
                    try:
                        diff_geom = LineString(fence_pts).difference(drv_clear)
                        if not diff_geom.is_empty:
                            parts = [
                                np.asarray(g.coords, dtype=np.float64)
                                for g in getattr(diff_geom, "geoms", [diff_geom])
                                if g.geom_type == "LineString" and g.length >= 1.5
                            ]
                            if parts:
                                fence_parts = parts
                    except Exception:
                        fence_parts = [fence_pts]

            for part_idx, f_pts in enumerate(fence_parts):
                fences.append(
                    FenceSegment(
                        osm_id=-abs(fp.osm_id * 100 + 10 + part_idx),
                        points=f_pts,
                        style=fence_style,
                        height_m=fence_h,
                        has_gate=False,
                        source="synthetic:yard",
                    )
                )
            # Gate panel across [g_start, g_end]
            fences.append(
                FenceSegment(
                    osm_id=-abs(fp.osm_id * 10 + 2),
                    points=np.asarray([g_start, g_end], dtype=np.float64),
                    style="fence_gate_wood_metal",
                    height_m=max(1.5, min(2.0, fence_h)),
                    has_gate=True,
                    gate_center=gate_mid,
                    gate_width_m=gate_w,
                    source="synthetic:gate",
                )
            )

        # Courtyard ground pad: inset plot slightly and subtract house
        yard_pad: YardPad | None = None
        try:
            pad_poly = plot_poly.buffer(-0.4, join_style="mitre")
            if isinstance(pad_poly, Polygon) and not pad_poly.is_empty and pad_poly.area > 20.0:
                pad_ring = ensure_counter_clockwise(np.asarray(pad_poly.exterior.coords, dtype=np.float64))
                yard_pad = YardPad(owner_osm_id=fp.osm_id, ring=pad_ring)
        except Exception:
            yard_pad = None

        # Optional synthetic backyard shed/garage if clear space exists & none nearby
        outbuildings: list[YardOutbuilding] = []
        if synthesize_outbuildings and bld_tree is not None and deterministic_unit(fp.osm_id, 149) < 0.25:
            # Check if an existing garage/shed is already within 18m
            near_blds = bld_tree.query(plot_poly)
            has_existing_outbld = any(
                buildings[int(i)].klass in {"garage", "shed"} and int(i) != b_idx
                for i in near_blds
            )
            if not has_existing_outbld:
                # Candidate placement behind or beside house along -front_dir
                bx_dir, by_dir = -front_dir[0], -front_dir[1]
                sx_dir, sy_dir = -by_dir, bx_dir
                is_garage = deterministic_unit(fp.osm_id, 151) < 0.45
                sw, sd = (3.6, 5.4) if is_garage else (3.0, 4.0)
                # Try rear-side offsets
                for sign in (1.0, -1.0):
                    cand_c = np.array(
                        [
                            cx + bx_dir * 6.5 + sx_dir * sign * 5.0,
                            cy + by_dir * 6.5 + sy_dir * sign * 5.0,
                        ],
                        dtype=np.float64,
                    )
                    u_v = np.array([bx_dir, by_dir], dtype=np.float64)
                    v_v = np.array([sx_dir, sy_dir], dtype=np.float64)
                    c_ring = np.array(
                        [
                            cand_c - 0.5 * sd * u_v - 0.5 * sw * v_v,
                            cand_c + 0.5 * sd * u_v - 0.5 * sw * v_v,
                            cand_c + 0.5 * sd * u_v + 0.5 * sw * v_v,
                            cand_c - 0.5 * sd * u_v + 0.5 * sw * v_v,
                            cand_c - 0.5 * sd * u_v - 0.5 * sw * v_v,
                        ],
                        dtype=np.float64,
                    )
                    c_poly = Polygon(c_ring)
                    if not plot_poly.buffer(-0.6).contains(c_poly):
                        continue
                    if c_poly.distance(house_poly) < 1.5:
                        continue
                    if keepout_tree is not None and len(keepout_tree.query(c_poly.buffer(1.0))) > 0:
                        continue
                    if any(bld_polys[int(i)].intersects(c_poly.buffer(0.8)) for i in bld_tree.query(c_poly.buffer(1.0))):
                        continue
                    outbuildings.append(
                        YardOutbuilding(
                            osm_id=-abs(fp.osm_id * 10 + 5),
                            ring=ensure_counter_clockwise(c_ring),
                            klass="garage" if is_garage else "shed",
                            height_m=2.55 if is_garage else 2.40,
                            roof_shape="skillion",
                            wall_material="bld_concrete_panel" if is_garage else "bld_wood_shed",
                            roof_material="bld_roof_metal" if is_garage else "bld_roof_slate",
                        )
                    )
                    break

        yards.append(
            PrivateYard(
                owner_osm_id=fp.osm_id,
                plot_ring=plot_ring,
                fences=fences,
                yard_pad=yard_pad,
                outbuildings=outbuildings,
                gate_anchor=gate_anchor,
                road_facing_yaw_rad=math.atan2(front_dir[1], front_dir[0]),
            )
        )

    return yards


def emit_fence_segment_geometry(
    builder: Any,
    col_builder: Any | None,
    segment: FenceSegment,
    *,
    chunk_offset: tuple[float, float],
    ground_z_fn: Callable[[float, float], float],
    atlas_uv_fn: Callable[[str, float, float], tuple[float, float]],
    lod: int = 0,
    material_name: str = "bld_atlas_fence",
    post_material: str = "bld_plinth_stone",
) -> None:
    """Emit double-sided fence ribbon, gate posts, and coarse Colmesh-1 into chunk builders."""
    if lod >= 1 or segment.points.shape[0] < 2:
        return

    _, tile_w = FENCE_SPECS.get(segment.style, (segment.height_m, 2.5))
    ox, oy = chunk_offset
    h = segment.height_m
    skirt = 0.28
    pts = segment.points

    # Subdivide long straight edges (> 16m) so fences hug terrain slopes cleanly
    sampled_pts: list[tuple[float, float]] = [(float(pts[0, 0]), float(pts[0, 1]))]
    for i in range(pts.shape[0] - 1):
        x0, y0 = float(pts[i, 0]), float(pts[i, 1])
        x1, y1 = float(pts[i + 1, 0]), float(pts[i + 1, 1])
        elen = math.hypot(x1 - x0, y1 - y0)
        if elen < 1e-4:
            continue
        steps = max(1, int(math.ceil(elen / 16.0)))
        for s_i in range(1, steps + 1):
            t = s_i / steps
            sampled_pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))

    if len(sampled_pts) < 2:
        return

    s_accum = 0.0
    if segment.has_gate and len(sampled_pts) >= 2:
        # Render open double-leaf driveway gates (swung inward into yard) so the
        # driveway opening remains visually & physically clear for vehicles.
        gx0, gy0 = sampled_pts[0]
        gx1, gy1 = sampled_pts[-1]
        gate_len = math.hypot(gx1 - gx0, gy1 - gy0)
        if gate_len >= 1.2:
            tx, ty = (gx1 - gx0) / gate_len, (gy1 - gy0) / gate_len
            # plot_ring is CCW, so inward direction is left normal (-ty, tx)
            inx, iny = -ty, tx
            leaf_len = min(1.75, gate_len * 0.44)
            cos_a, sin_a = math.cos(math.radians(72.0)), math.sin(math.radians(72.0))
            for (px, py), dir_sign in (((gx0, gy0), 1.0), ((gx1, gy1), -1.0)):
                lx_dir = dir_sign * tx * cos_a + inx * sin_a
                ly_dir = dir_sign * ty * cos_a + iny * sin_a
                ex, ey = px + lx_dir * leaf_len, py + ly_dir * leaf_len
                gz0 = ground_z_fn(px, py)
                gz1 = ground_z_fn(ex, ey)
                uv00 = atlas_uv_fn(segment.style, 0.0, 0.0)
                uv10 = atlas_uv_fn(segment.style, leaf_len / tile_w, 0.0)
                uv11 = atlas_uv_fn(segment.style, leaf_len / tile_w, 1.0)
                uv01 = atlas_uv_fn(segment.style, 0.0, 1.0)
                builder.add_quad(
                    (px - ox, py - oy, gz0 - 0.05),
                    (ex - ox, ey - oy, gz1 - 0.05),
                    (ex - ox, ey - oy, gz1 + h),
                    (px - ox, py - oy, gz0 + h),
                    uvs=(uv00, uv10, uv11, uv01),
                    material=material_name,
                )
    else:
        for i in range(len(sampled_pts) - 1):
            wx0, wy0 = sampled_pts[i]
            wx1, wy1 = sampled_pts[i + 1]
            elen = math.hypot(wx1 - wx0, wy1 - wy0)
            if elen < 0.20:
                continue

            gz0 = ground_z_fn(wx0, wy0)
            gz1 = ground_z_fn(wx1, wy1)

            lx0, ly0 = wx0 - ox, wy0 - oy
            lx1, ly1 = wx1 - ox, wy1 - oy

            u0 = s_accum / tile_w
            u1 = (s_accum + elen) / tile_w
            s_accum += elen

            uv00 = atlas_uv_fn(segment.style, u0, 0.0)
            uv10 = atlas_uv_fn(segment.style, u1, 0.0)
            uv11 = atlas_uv_fn(segment.style, u1, 1.0)
            uv01 = atlas_uv_fn(segment.style, u0, 1.0)

            p_bot0 = (lx0, ly0, gz0 - skirt)
            p_bot1 = (lx1, ly1, gz1 - skirt)
            p_top0 = (lx0, ly0, gz0 + h)
            p_top1 = (lx1, ly1, gz1 + h)

            # bld_atlas_fence is doubleSided=True, so 1 quad (2 tris) renders cleanly from both sides
            builder.add_quad(p_bot0, p_bot1, p_top1, p_top0, uvs=(uv00, uv10, uv11, uv01), material=material_name)

            # Coarse Colmesh-1 wall for non-gate fences >= 2.0m
            if col_builder is not None and not segment.has_gate and elen >= 2.0:
                col_builder.add_quad(p_bot0, p_bot1, p_top1, p_top0, material="colmesh")

    # Add gate posts only (fence texture already draws intermediate posts)
    if segment.has_gate:
        post_hw = 0.07
        post_mat = "bld_plinth_stone" if segment.style == "fence_concrete_po2" else post_material
        for wx, wy in (sampled_pts[0], sampled_pts[-1]):
            gz = ground_z_fn(wx, wy)
            lx, ly = wx - ox, wy - oy
            _add_box_prism(builder, lx, ly, gz - skirt, gz + h + 0.08, post_hw, post_hw, post_mat)


def _add_box_prism(
    builder: Any,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    hx: float,
    hy: float,
    material: str,
) -> None:
    """Add a simple axis-aligned vertical box prism centered at ``(cx, cy)``."""
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    p00 = (x0, y0, z0)
    p10 = (x1, y0, z0)
    p11 = (x1, y1, z0)
    p01 = (x0, y1, z0)
    q00 = (x0, y0, z1)
    q10 = (x1, y0, z1)
    q11 = (x1, y1, z1)
    q01 = (x0, y1, z1)
    builder.add_quad(p00, p10, q10, q00, material=material)
    builder.add_quad(p10, p11, q11, q10, material=material)
    builder.add_quad(p11, p01, q01, q11, material=material)
    builder.add_quad(p01, p00, q00, q01, material=material)
    builder.add_quad(q00, q10, q11, q01, material=material)


def emit_yard_pad_geometry(
    builder: Any,
    pad: YardPad,
    *,
    chunk_offset: tuple[float, float],
    ground_z_fn: Callable[[float, float], float],
    tile_size_m: float = 4.0,
) -> None:
    """Emit a ground-hugging courtyard pad with downward skirt to prevent z-fighting."""
    ox, oy = chunk_offset
    local_ring = pad.ring - np.array([ox, oy], dtype=np.float64)
    poly = Polygon(local_ring)
    if poly.is_empty or poly.area <= 1.0:
        return

    def lift_top(lx: float, ly: float) -> float:
        return ground_z_fn(lx + ox, ly + oy) + 0.04

    builder.add_roof_triangles(poly, lift_top, material=pad.material, up=True, tile_size_m=tile_size_m)
    # Perimeter skirt -0.35m into terrain
    n = local_ring.shape[0]
    base_zs = [ground_z_fn(float(local_ring[i, 0] + ox), float(local_ring[i, 1] + oy)) - 0.35 for i in range(n)]
    top_zs = [ground_z_fn(float(local_ring[i, 0] + ox), float(local_ring[i, 1] + oy)) + 0.04 for i in range(n)]
    builder.add_wall_strip(local_ring, base_zs, top_zs, material=pad.material, is_inner=False, tile_width_m=tile_size_m, tile_height_m=1.0)


__all__ = [
    "FENCE_SPECS",
    "FenceSegment",
    "PrivateYard",
    "YardOutbuilding",
    "YardPad",
    "build_road_keepout_geoms",
    "emit_fence_segment_geometry",
    "emit_yard_pad_geometry",
    "extract_osm_barriers",
    "filter_valid_yard_fences",
    "generate_private_sector_yards",
]
