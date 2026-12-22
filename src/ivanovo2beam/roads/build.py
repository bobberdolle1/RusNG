"""Converting a road network into terrain corridors and BeamNG DecalRoads.

Two different things are produced from the same :class:`~ivanovo2beam.roads.network.Road`
objects, and the distinction matters:

**Corridors** describe the ground the road needs. They are handed to the
terrain builder, which grades a smooth, grade-limited surface into the
heightmap. In BeamNG the terrain *is* the collision surface, so this step is
what makes the road physically exist.

**DecalRoads** are the visible ribbon drawn over that graded terrain. They
carry no collision; if the corridor were missing, the player would see asphalt
and drive on a bumpy field underneath it.

Bridges and tunnels get a corridor with ``grade_terrain=False``: their geometry
must not flatten the ground beneath them. Tunnels suppress DecalRoad export
entirely so no ghost ribbon floats above terrain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from ivanovo2beam.beamng.level import SceneTree
    from ivanovo2beam.config import RoadSettings
    from ivanovo2beam.roads.network import Road
    from ivanovo2beam.roads.semantics import (
        IslandIR,
        PedestrianCrossingIR,
        RoadNetworkIR,
        RoadSegmentIR,
        StopLineIR,
    )
    from ivanovo2beam.terrain.builder import RoadCorridor

#: Corridor half-width used per class, in metres, when the config does not
#: override it. A motorway needs far more graded ground either side than a
#: village track, and grading too wide wastes terrain detail and hides the
#: landscape.
CORRIDOR_HALF_WIDTH_M: dict[str, float] = {
    "motorway": 40.0,
    "motorway_link": 30.0,
    "trunk": 35.0,
    "trunk_link": 25.0,
    "primary": 25.0,
    "primary_link": 20.0,
    "secondary": 20.0,
    "secondary_link": 18.0,
    "tertiary": 16.0,
    "tertiary_link": 15.0,
    "unclassified": 12.0,
    "residential": 10.0,
    "living_street": 8.0,
    "service": 7.0,
    "track": 7.0,
}

#: Fallback corridor half-width for classes not listed above.
DEFAULT_CORRIDOR_HALF_WIDTH_M = 10.0

#: Bridge and tunnel carriageways sit at least this high above the terrain, in
#: metres, so the decal does not sink into the ground it crosses.
STRUCTURE_CLEARANCE_M = 4.0

#: BeamNG follows terrain between DecalRoad nodes. Nodes further apart than
#: this would let a road float above or sink below the ground between them.
MAX_DECAL_NODE_SPACING_M = 6.0

#: Maximum segment length in metres before splitting into chained segments.
MAX_SEGMENT_LENGTH_M = 1500.0

#: Bridge DecalRoads cap arc length at 120 m (BeamNG SceneStaticDecalRoadManager)
#: so 16-bit index batches on dense 2 m bridge splines stay compact and never overflow.
MAX_BRIDGE_SEGMENT_LENGTH_M = 120.0

#: Narrow 0.15 m bridge markings overflow BeamNG SceneStaticDecalRoadManager batches around 61 nodes;
#: capping marking spans at 45 m (<= 24 nodes at 2 m step) keeps batches compact while base decks stay 120 m.
MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M = 45.0

#: Drape height (m) added to overObjects=True bridge DecalRoads so downward
#: projection cleanly hits the bridge deck mesh instead of slipping under/below.
_BRIDGE_DECAL_Z_OFFSET_M = 0.50

#: Maximum axis-aligned bounding-box span (X, Y, Z) per DecalRoad, in metres.
#: BeamNG's SceneStaticDecalRoadManager packs positions in a 2048 m local range;
#: capping each DecalRoad's bbox span at 800 m keeps every leaf safely inside.
MAX_SEGMENT_BBOX_SPAN_M = 800.0

#: Minimum XY separation between consecutive DecalRoad nodes, in metres
#: (adapted from MapNG exportBeamNGLevel.js, MIT License, Copyright (c) 2026 Nikki Luzader).
MIN_ROAD_NODE_SPACING_M = 0.15
_MIN_NODE_DIST_M = MIN_ROAD_NODE_SPACING_M

#: Normalized dot-product threshold below which an interior vertex is treated as
#: a hairline spike reversal and dropped so improvedSpline cannot blow up.
SPIKE_REVERSAL_DOT = -0.99

#: Tighter hairpin threshold for offset edge/marking strips where tight curve radii
#: (R < lateral_offset) self-fold at dot < -0.65 (e.g. -0.967 on loops).
_OFFSET_STRIP_REVERSAL_DOT = -0.65

#: Ground DecalRoad thresholds preventing hairline (< 1.5 m) segments, sharp
#: (dot <= -0.65) miter spikes, and Catmull-Rom Hermite velocity reversals
#: (adjacent length ratio > 7.0x causes H'(1/3) < 0 fold bands / inf overflow).
_BRIDGE_ROAD_MIN_SPACING_M = 0.5
_GROUND_ROAD_MIN_SPACING_M = 1.5
_GROUND_ROAD_REVERSAL_DOT = _OFFSET_STRIP_REVERSAL_DOT
_MAX_SPLINE_SEG_RATIO = 3.5
_SAFE_IMPROVED_SPLINE_MAX_RATIO = 5.0
_SAFE_IMPROVED_SPLINE_MIN_SEG_M = 1.0
_BRIDGE_DECK_STEP_M = 2.0
_BRIDGE_DECK_SEAM_CLEARANCE_M = 0.25
_LINEAR_ONLY_MATERIAL_PREFIXES = (
    "m_line_",
    "m_marking_",
    "m_road_asphalt_edge_grass",
    "m_asphalt_trackwear",
)

#: Default BeamNG DecalRoad spline sampling detail (0.5 avoids 2 m-node dropout).
DECAL_ROAD_DETAIL = 0.5

#: Bridge DecalRoads require at least 3 nodes and >= 4.0 m arc length so tiny tail stubs
#: (e.g. 2-node overObjects=True fragments) never reach SceneStaticDecalRoadManager.
MIN_BRIDGE_SEGMENT_LENGTH_M = 4.0
MIN_BRIDGE_NODES = 3
MAX_ALLOWED_BBOX_SPAN_M = 1800.0

#: BeamNG 0.40 renderPriority convention: LOWER values render ON TOP.
EDGE_LINE_RENDER_PRIORITY = 1
CENTER_LINE_RENDER_PRIORITY = 2
WEAR_OVERLAY_RENDER_PRIORITY = 8
EDGE_GRASS_RENDER_PRIORITY = 25
AI_INVISIBLE_RENDER_PRIORITY = 26

#: Stratified DecalRoad ``decalBias`` tiers (m) eliminating 4 m terrain poke-through
#: while preserving strict ordering: edge (0.008) < minor (0.014..0.018) <
#: arterial (0.020..0.026) < wear (0.029) < longitudinal (0.034) < transverse (0.040).
EDGE_GRASS_DECAL_BIAS = 0.008
BRIDGE_SURFACE_DECAL_BIAS = 0.008
BRIDGE_MARKING_DECAL_BIAS = 0.014
WEAR_OVERLAY_DECAL_BIAS = 0.029
LONGITUDINAL_MARKING_DECAL_BIAS = 0.034

#: Verified base-game BeamNG wear/tire-track material (art_shapes.zip).
WEAR_OVERLAY_MATERIAL = "m_asphalt_trackwear"
_WEAR_OVERLAY_HIGHWAYS = frozenset({"motorway", "trunk", "primary", "secondary"})
_WEAR_OVERLAY_TEXTURE_LENGTH = 18.0
_WEAR_OVERLAY_DISTANCE_FADE: tuple[float, float] = (120.0, 35.0)
_WEAR_OVERLAY_START_END_FADE: tuple[float, float] = (12.0, 12.0)
_WEAR_OVERLAY_JUNCTION_CLIP_M = 10.0
_WEAR_OVERLAY_MIN_LENGTH_M = 16.0

SURFACE_RENDER_PRIORITY: dict[str, int] = {
    "motorway": 11,
    "trunk": 12,
    "primary": 13,
    "motorway_link": 14,
    "trunk_link": 14,
    "primary_link": 14,
    "secondary": 15,
    "secondary_link": 16,
    "tertiary": 17,
    "tertiary_link": 18,
    "unclassified": 19,
    "road": 19,
    "busway": 19,
    "raceway": 19,
    "residential": 20,
    "living_street": 21,
    "service": 22,
    "track": 23,
    "path": 24,
}
_DEFAULT_SURFACE_RENDER_PRIORITY = 19

_MAJOR_MARKING_HIGHWAYS = frozenset(
    {
        "motorway",
        "motorway_link",
        "trunk",
        "trunk_link",
        "primary",
        "primary_link",
        "secondary",
        "secondary_link",
    }
)
_MAJOR_EDGE_HIGHWAYS = _MAJOR_MARKING_HIGHWAYS
_MINOR_UNCUT_HIGHWAYS = frozenset({"service", "track", "path", "living_street", "footway", "cycleway", "steps"})

_SURFACE_TEXTURE_LENGTH: dict[str, float] = {
    "road_asphalt_2lane": 11.0,
    "AsphaltRoad_variation_two_way": 11.0,
    "road1_concrete": 40.0,
    "m_dirt_road": 88.0,
    "m_dirt_road_gravels": 88.0,
    "road_invisible": 10.0,
}

_MARKING_TEXTURE_LENGTH = 6.4
_EDGE_GRASS_TEXTURE_LENGTH = 8.0
_EDGE_LINE_INSET_M = 0.3

#: Tiered DecalRoad LOD settings ``(distance_fade, break_angle, detail)`` by highway class.
_DECAL_LOD_BY_CLASS: dict[str, tuple[tuple[float, float], float, float]] = {
    "motorway": ((750.0, 180.0), 1.5, DECAL_ROAD_DETAIL),
    "motorway_link": ((750.0, 180.0), 1.5, DECAL_ROAD_DETAIL),
    "trunk": ((750.0, 180.0), 1.5, DECAL_ROAD_DETAIL),
    "trunk_link": ((750.0, 180.0), 1.5, DECAL_ROAD_DETAIL),
    "primary": ((750.0, 180.0), 1.5, DECAL_ROAD_DETAIL),
    "primary_link": ((750.0, 180.0), 1.5, DECAL_ROAD_DETAIL),
    "secondary": ((550.0, 120.0), 1.5, DECAL_ROAD_DETAIL),
    "secondary_link": ((550.0, 120.0), 1.5, DECAL_ROAD_DETAIL),
    "tertiary": ((550.0, 120.0), 1.5, DECAL_ROAD_DETAIL),
    "tertiary_link": ((550.0, 120.0), 1.5, DECAL_ROAD_DETAIL),
    "residential": ((300.0, 80.0), 2.0, DECAL_ROAD_DETAIL),
    "unclassified": ((350.0, 90.0), 2.0, DECAL_ROAD_DETAIL),
    "service": ((180.0, 60.0), 2.5, DECAL_ROAD_DETAIL),
    "living_street": ((180.0, 60.0), 2.5, DECAL_ROAD_DETAIL),
    "track": ((200.0, 60.0), 2.5, DECAL_ROAD_DETAIL),
    "path": ((180.0, 60.0), 2.5, DECAL_ROAD_DETAIL),
}
_DEFAULT_DECAL_LOD: tuple[tuple[float, float], float, float] = ((200.0, 60.0), 2.5, DECAL_ROAD_DETAIL)


def surface_render_priority_for(road: Road) -> int:
    """Return the BeamNG ``renderPriority`` for a road base surface (lower draws on top)."""
    if road.decal_material == "road_invisible":
        return AI_INVISIBLE_RENDER_PRIORITY
    return SURFACE_RENDER_PRIORITY.get(road.highway, _DEFAULT_SURFACE_RENDER_PRIORITY)


def surface_decal_bias_for(road: Road) -> float:
    """Return stratified ``decalBias`` eliminating terrain poke-through across road tiers.

    Ground tiers sit strictly above 4 m terrain triangulation error and strictly
    below wear overlays (``0.029``) and GOST markings (``0.034`` / ``0.040``):

    - Bridges (``overObjects=True``): ``0.008``
    - Minor/residential/service/unpaved (``prio 20..24``): ``0.014..0.018``
    - Arterial/highway/unclassified (``prio 11..19``): ``0.020..0.026``
    """
    if road.bridge:
        return BRIDGE_SURFACE_DECAL_BIAS
    prio = surface_render_priority_for(road)
    if prio <= 19:
        return round(max(0.020, min(0.026, 0.026 - (prio - 11) * 0.00075)), 5)
    return round(max(0.012, min(0.018, 0.018 - (prio - 20) * 0.001)), 5)


def texture_length_for(road: Road) -> float:
    """Return the ground repeat length in metres for a road's base decal material."""
    return _SURFACE_TEXTURE_LENGTH.get(road.decal_material, 11.0)


def edge_blend_overlap(edge_width_m: float) -> float:
    """Overlap distance (m) reaching past the asphalt rim fade into the edge texture."""
    return 0.2 + edge_width_m / 16.0 + 0.05


def _decal_lod_for(highway: str) -> tuple[tuple[float, float], float, float]:
    """Return ``(distance_fade, break_angle, detail)`` for an OSM highway class."""
    return _DECAL_LOD_BY_CLASS.get(highway, _DEFAULT_DECAL_LOD)


def _simplify_3d_z_aware(
    pts: np.ndarray,
    *,
    tol_xy: float = 0.5,
    tol_z: float = 0.10,
    max_seg_m: float = 250.0,
    sloped_max_seg_m: float = 0.0,
    min_grade_for_dense: float = 0.006,
) -> np.ndarray:
    """Simplify a 3D polyline while bounding both XY deviation and vertical Z error.

    Also preserves intermediate points so no simplified segment exceeds ``max_seg_m``,
    keeping subsequent bounding-box splitting accurate on long straightaways. When
    ``sloped_max_seg_m > 0``, chords that are sloped (``|dz/ds| > min_grade_for_dense``)
    or curved retain nodes every ``<= sloped_max_seg_m`` so decals hug terrain triangles.
    """
    n = pts.shape[0]
    if n <= 2:
        return pts

    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]

    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        ax, ay, az = float(pts[i0, 0]), float(pts[i0, 1]), float(pts[i0, 2])
        bx, by, bz = float(pts[i1, 0]), float(pts[i1, 1]), float(pts[i1, 2])
        abx = bx - ax
        aby = by - ay
        abz = bz - az
        len2 = abx * abx + aby * aby
        chord_len = math.sqrt(len2)

        sub = pts[i0 + 1 : i1]
        if len2 <= 1e-12:
            d_xy = np.hypot(sub[:, 0] - ax, sub[:, 1] - ay)
            dz = np.abs(sub[:, 2] - az)
        else:
            t = np.clip(((sub[:, 0] - ax) * abx + (sub[:, 1] - ay) * aby) / len2, 0.0, 1.0)
            proj_x = ax + t * abx
            proj_y = ay + t * aby
            proj_z = az + t * abz
            d_xy = np.hypot(sub[:, 0] - proj_x, sub[:, 1] - proj_y)
            dz = np.abs(sub[:, 2] - proj_z)

        scores = np.maximum(d_xy / tol_xy, dz / tol_z)
        rel_idx = int(np.argmax(scores))
        max_score = float(scores[rel_idx])
        is_sloped_or_curved = (
            sloped_max_seg_m > 0.0
            and chord_len > sloped_max_seg_m
            and (
                (chord_len > 1e-6 and abs(abz) / chord_len > min_grade_for_dense)
                or float(dz.max()) > 0.008
                or float(d_xy.max()) > 0.04
            )
        )
        if max_score > 1.0:
            split = i0 + 1 + rel_idx
            keep[split] = True
            stack.append((i0, split))
            stack.append((split, i1))
        elif is_sloped_or_curved or (max_seg_m > 0.0 and chord_len > max_seg_m):
            # Keep the vertex closest to the chord midpoint so sloped/curved decals hug terrain
            mid_idx = i0 + 1 + (i1 - i0 - 1) // 2
            keep[mid_idx] = True
            stack.append((i0, mid_idx))
            stack.append((mid_idx, i1))

    return pts[keep]


def _predict_bridge_deck_seams_local(bridge_total_len_m: float) -> np.ndarray:
    """Predict ``bridges.py`` (``DECK_STEP_M = 2.0``) transverse deck seam arc-lengths."""
    if not math.isfinite(bridge_total_len_m) or bridge_total_len_m <= 1.0:
        return np.empty(0, dtype=np.float64)
    n_bays = max(1, round(bridge_total_len_m / _BRIDGE_DECK_STEP_M))
    bay_m = bridge_total_len_m / float(n_bays)
    return np.asarray([k * bay_m for k in range(n_bays + 1)], dtype=np.float64)


def _min_bridge_seam_dist(s_val: float, seams: np.ndarray) -> float:
    if seams.size == 0:
        return float("inf")
    return float(np.min(np.abs(seams - s_val)))


def _shift_bridge_slice_cuts_off_seams(
    pts: np.ndarray,
    slices: list[np.ndarray],
    max_segment_length_m: float,
    *,
    min_tail_m: float = MIN_BRIDGE_SEGMENT_LENGTH_M,
) -> tuple[list[np.ndarray], list[float]]:
    """Shift internal bridge DecalRoad slice cuts clear of 2.0 m deck cross-section seams.

    Torque3D ``overObjects=True`` ``ClippedPolyList`` can suffer float32 cancellation
    (producing ``inf`` / ``-nan`` or huge local-range overflows) when a slice end-cap
    plane lands ``< 1 mm`` from a transverse bridge deck triangle seam (as observed on
    ``way488516208_0`` and ``way488516208_0_mark_1_2`` at seam 60 / ``s = 120.0 m``).
    """
    total_len = _polyline_arc_length_xy(pts)
    seams = _predict_bridge_deck_seams_local(total_len)
    if len(slices) <= 1 or seams.size == 0:
        starts: list[float] = []
        acc = 0.0
        for sl in slices:
            starts.append(acc)
            acc += _polyline_arc_length_xy(sl)
        return slices, starts

    cuts: list[float] = [0.0]
    acc = 0.0
    for sl in slices[:-1]:
        acc += _polyline_arc_length_xy(sl)
        cuts.append(min(total_len, acc))
    cuts.append(total_len)

    min_slice = max(float(min_tail_m), 4.0)
    max_slice = max(min_slice + 1.0, float(max_segment_length_m) - 0.10)
    shifted = False
    for k in range(1, len(cuts) - 1):
        cur_d = _min_bridge_seam_dist(cuts[k], seams)
        if cur_d >= _BRIDGE_DECK_SEAM_CLEARANCE_M:
            continue
        best_cut = cuts[k]
        best_d = cur_d
        for delta in (-0.55, 0.55, -0.85, 0.85, -0.40, 0.40, -1.05, 1.05):
            cand = cuts[k] + delta
            if cand - cuts[k - 1] < min_slice or cuts[k + 1] - cand < min_slice:
                continue
            if cand - cuts[k - 1] > max_slice or cuts[k + 1] - cand > max_slice:
                continue
            cand_d = _min_bridge_seam_dist(cand, seams)
            if cand_d > best_d:
                best_d = cand_d
                best_cut = cand
        if best_cut != cuts[k]:
            cuts[k] = best_cut
            shifted = True

    if not shifted:
        return slices, cuts[:-1]

    rebuilt: list[np.ndarray] = []
    starts = []
    for k in range(len(cuts) - 1):
        sl = _slice_3d_arc_window(pts, cuts[k], cuts[k + 1])
        if sl.shape[0] >= 2:
            rebuilt.append(sl)
            starts.append(cuts[k])
    if not rebuilt:
        starts = []
        acc = 0.0
        for sl in slices:
            starts.append(acc)
            acc += _polyline_arc_length_xy(sl)
        return slices, starts
    return rebuilt, starts


def _simplify_bridge_decal_points(
    points: np.ndarray,
    *,
    xy_tol_m: float = 0.05,
    z_tol_m: float = 0.04,
    min_nodes: int = MIN_BRIDGE_NODES,
    slice_s0_m: float = 0.0,
    bridge_total_len_m: float = 0.0,
) -> np.ndarray:
    """Simplify bridge DecalRoad polylines to eliminate collinear 2 m node jitter.

    Preserves exact endpoints, bounds XY deviation to ``xy_tol_m`` and vertical Z
    error to ``z_tol_m``, caps chord length to ``30 m`` so adjacent ratios stay
    compact, nudges interior nodes clear of predicted 2.0 m bridge deck seams,
    and subdivides the longest chord when needed so at least ``min_nodes`` (3)
    vertices remain for BeamNG ``overObjects=True`` validation.
    """
    arr = np.asarray(points, dtype=np.float64)
    if arr.shape[0] <= min_nodes:
        simplified = arr.copy()
    else:
        simplified = _simplify_3d_z_aware(
            arr,
            tol_xy=xy_tol_m,
            tol_z=z_tol_m,
            max_seg_m=30.0,
        ).copy()
    while simplified.shape[0] < min_nodes and simplified.shape[0] >= 2:
        segs = np.hypot(np.diff(simplified[:, 0]), np.diff(simplified[:, 1]))
        idx = int(np.argmax(segs))
        mid = 0.5 * (simplified[idx] + simplified[idx + 1])
        simplified = np.insert(simplified, idx + 1, mid, axis=0)

    seams = _predict_bridge_deck_seams_local(bridge_total_len_m)
    if seams.size > 0 and simplified.shape[0] >= 3 and arr.shape[0] >= 2:
        orig_segs = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        orig_cum = np.concatenate(([0.0], np.cumsum(orig_segs)))
        orig_len = float(orig_cum[-1])
        simp_segs = np.hypot(np.diff(simplified[:, 0]), np.diff(simplified[:, 1]))
        simp_cum = np.concatenate(([0.0], np.cumsum(simp_segs)))
        for i in range(1, simplified.shape[0] - 1):
            s_local = float(simp_cum[i])
            cur_d = _min_bridge_seam_dist(slice_s0_m + s_local, seams)
            if cur_d >= _BRIDGE_DECK_SEAM_CLEARANCE_M or orig_len <= 1e-6:
                continue
            s_lo = float(simp_cum[i - 1]) + 0.75
            s_hi = float(simp_cum[i + 1]) - 0.75
            if s_lo >= s_hi:
                continue
            best_pt: np.ndarray | None = None
            best_d = cur_d
            prev_pt = simplified[i - 1]
            next_pt = simplified[i + 1]
            for delta in (-0.45, 0.45, -0.35, 0.35, -0.60, 0.60, -0.28, 0.28):
                cand_s = s_local + delta
                if cand_s < s_lo or cand_s > s_hi:
                    continue
                cand_d = _min_bridge_seam_dist(slice_s0_m + cand_s, seams)
                if cand_d <= best_d:
                    continue
                cx = float(np.interp(cand_s, orig_cum, arr[:, 0]))
                cy = float(np.interp(cand_s, orig_cum, arr[:, 1]))
                cz = float(np.interp(cand_s, orig_cum, arr[:, 2]))
                ix, iy = cx - float(prev_pt[0]), cy - float(prev_pt[1])
                ox, oy = float(next_pt[0]) - cx, float(next_pt[1]) - cy
                li, lo = math.hypot(ix, iy), math.hypot(ox, oy)
                if li < 0.75 or lo < 0.75 or (ix * ox + iy * oy) / (li * lo) <= _OFFSET_STRIP_REVERSAL_DOT:
                    continue
                best_d = cand_d
                best_pt = np.round(np.array([cx, cy, cz], dtype=np.float64), 5)
            if best_pt is not None:
                simplified[i] = best_pt
    return simplified


def _collapse_close_nodes(pts: np.ndarray, min_spacing_m: float) -> np.ndarray:
    """Drop vertices closer than ``min_spacing_m`` while preserving the real terminus."""
    if pts.shape[0] < 2:
        return pts
    kept: list[np.ndarray] = [pts[0]]
    n = pts.shape[0]
    for i in range(1, n):
        curr = pts[i]
        prev = kept[-1]
        if math.hypot(float(curr[0] - prev[0]), float(curr[1] - prev[1])) >= min_spacing_m:
            kept.append(curr)
        elif i == n - 1 and len(kept) >= 2:
            if len(kept) >= 3:
                prev2 = kept[-2]
                if math.hypot(float(curr[0] - prev2[0]), float(curr[1] - prev2[1])) >= min_spacing_m:
                    kept[-1] = curr
                else:
                    kept.pop()
                    if math.hypot(float(curr[0] - kept[-1][0]), float(curr[1] - kept[-1][1])) >= min_spacing_m:
                        kept.append(curr)
            else:
                kept[-1] = curr
    return np.asarray(kept, dtype=np.float64)


def _tame_tight_bend_nodes(pts: np.ndarray, half_width_m: float) -> np.ndarray:
    """Thin dense micro-vertices around cul-de-sacs whose radius < ribbon half-width."""
    if pts.shape[0] <= 3 or half_width_m <= 1.5:
        return pts
    min_bend_chord = max(3.0, min(6.0, 0.85 * half_width_m))
    kept: list[np.ndarray] = [pts[0]]
    for i in range(1, pts.shape[0] - 1):
        prev = kept[-1]
        curr = pts[i]
        nxt = pts[i + 1]
        dx1, dy1 = float(curr[0] - prev[0]), float(curr[1] - prev[1])
        dx2, dy2 = float(nxt[0] - curr[0]), float(nxt[1] - curr[1])
        l1 = math.hypot(dx1, dy1)
        l2 = math.hypot(dx2, dy2)
        if l1 < min_bend_chord or l2 < min_bend_chord:
            if l1 > 1e-6 and l2 > 1e-6:
                dot = (dx1 * dx2 + dy1 * dy2) / (l1 * l2)
                if dot < 0.96:
                    continue
        kept.append(curr)
    kept.append(pts[-1])
    return np.asarray(kept, dtype=np.float64)


def _remove_spike_nodes(pts: np.ndarray, reversal_dot: float = SPIKE_REVERSAL_DOT) -> np.ndarray:
    """Drop interior hairpin reversal spikes that break BeamNG's ``improvedSpline``."""
    if pts.shape[0] <= 2:
        return pts
    kept: list[np.ndarray] = [pts[0]]
    for i in range(1, pts.shape[0] - 1):
        prev = kept[-1]
        curr = pts[i]
        nxt = pts[i + 1]
        in_x = float(curr[0] - prev[0])
        in_y = float(curr[1] - prev[1])
        out_x = float(nxt[0] - curr[0])
        out_y = float(nxt[1] - curr[1])
        len_in = math.hypot(in_x, in_y)
        len_out = math.hypot(out_x, out_y)
        if len_in > 1e-9 and len_out > 1e-9:
            dot = (in_x * out_x + in_y * out_y) / (len_in * len_out)
            if dot <= reversal_dot:
                continue
        kept.append(curr)
    kept.append(pts[-1])
    return np.asarray(kept, dtype=np.float64)


def sanitize_road_nodes(
    points: np.ndarray,
    *,
    min_spacing_m: float = MIN_ROAD_NODE_SPACING_M,
    reversal_dot: float = SPIKE_REVERSAL_DOT,
) -> np.ndarray:
    """Filter non-finite coordinates, close duplicates, and hairpin spikes.

    Adapted from MapNG ``sanitizeRoadNodes`` (MIT License, Copyright (c) 2026
    Nikki Luzader). Alternating spacing collapse and spike removal prevents
    ``improvedSpline: true`` from emitting ``inf``/degenerate tangents.
    """
    pts = np.asarray(points, dtype=np.float64)
    cols = pts.shape[1] if pts.ndim == 2 else 0
    if pts.ndim != 2 or pts.shape[0] == 0 or cols < 2:
        return np.empty((0, max(2, cols)), dtype=np.float64)

    out = pts[np.all(np.isfinite(pts), axis=1)]
    if out.shape[0] < 2:
        return np.empty((0, cols), dtype=np.float64)

    for _ in range(16):
        if out.shape[0] < 2:
            break
        collapsed = _collapse_close_nodes(out, min_spacing_m)
        despiked = _remove_spike_nodes(collapsed, reversal_dot)
        stable = despiked.shape[0] == out.shape[0]
        out = despiked
        if stable:
            break

    if out.shape[0] < 2:
        return np.empty((0, cols), dtype=np.float64)
    out = _collapse_close_nodes(out, min_spacing_m)
    if out.shape[0] == 2 and math.hypot(float(out[1, 0] - out[0, 0]), float(out[1, 1] - out[0, 1])) < min_spacing_m:
        return np.empty((0, cols), dtype=np.float64)
    return out if out.shape[0] >= 2 else np.empty((0, cols), dtype=np.float64)


def finalize_decal_nodes_3d(
    points_3d: np.ndarray,
    *,
    min_spacing_m: float = MIN_ROAD_NODE_SPACING_M,
    reversal_dot: float = _OFFSET_STRIP_REVERSAL_DOT,
    min_nodes: int = 2,
    min_arc_len_m: float = 0.4,
    max_bbox_span_m: float = MAX_ALLOWED_BBOX_SPAN_M,
) -> np.ndarray:
    """Round coordinates to BeamNG precision and enforce safe node spacing & bbox bounds."""
    pts = np.asarray(points_3d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < min_nodes or pts.shape[1] < 3:
        return np.empty((0, 3), dtype=np.float64)
    clean = sanitize_road_nodes(pts[:, :3], min_spacing_m=min_spacing_m, reversal_dot=reversal_dot)
    if clean.shape[0] < min_nodes:
        return np.empty((0, 3), dtype=np.float64)
    rounded = np.round(clean, 5)
    clean = sanitize_road_nodes(rounded, min_spacing_m=min_spacing_m, reversal_dot=reversal_dot)
    if clean.shape[0] < min_nodes:
        return np.empty((0, 3), dtype=np.float64)
    if _polyline_arc_length_xy(clean) < min_arc_len_m:
        return np.empty((0, 3), dtype=np.float64)
    if _bbox_span(clean) > max_bbox_span_m:
        return np.empty((0, 3), dtype=np.float64)
    return clean


def _ground_min_spacing_for(pts: np.ndarray, *, bridge: bool) -> float:
    """Return safe minimum node spacing (1.5 m on multi-segment ground roads, 0.5 m on bridges/short stubs)."""
    if bridge:
        return _BRIDGE_ROAD_MIN_SPACING_M
    if pts.ndim == 2 and pts.shape[0] >= 3 and _polyline_arc_length_xy(pts) >= 3.0:
        return _GROUND_ROAD_MIN_SPACING_M
    return _BRIDGE_ROAD_MIN_SPACING_M


def _grade_segment_length_ratios(
    pts: np.ndarray,
    *,
    max_ratio: float = _MAX_SPLINE_SEG_RATIO,
    terrain_build: object | None = None,
) -> np.ndarray:
    """Insert minimal geometric transition vertices so adjacent segments stay within ``max_ratio``.

    Catmull-Rom cubic Hermite splines (BeamNG ``improvedSpline=True``) reverse
    velocity and fold the decal ribbon backward when adjacent segment length
    ratio exceeds 7.0x (``H'(1/3) / L = (7 - r) / 6 < 0``), causing horizontal
    brightness fold bands and ``SceneStaticDecalRoadManager`` ``inf`` overflows.
    """
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3 or max_ratio <= 1.5:
        return arr

    step_factor = max(1.8, min(2.6, max_ratio * 0.72))
    out = arr
    inserted_any = False
    for _ in range(8):
        deltas = np.diff(out[:, :2], axis=0)
        lens = np.hypot(deltas[:, 0], deltas[:, 1])
        n_seg = lens.shape[0]
        new_pts: list[np.ndarray] = [out[0]]
        changed = False
        for i in range(n_seg):
            a = out[i]
            b = out[i + 1]
            seg_len = float(lens[i])
            if seg_len <= 1e-6:
                new_pts.append(b)
                continue
            left_short = (
                i > 0
                and float(lens[i - 1]) > 1e-6
                and seg_len > max_ratio * float(lens[i - 1])
            )
            right_short = (
                i + 1 < n_seg
                and float(lens[i + 1]) > 1e-6
                and seg_len > max_ratio * float(lens[i + 1])
            )
            if left_short and right_short:
                d_left = min(seg_len * 0.45, float(lens[i - 1]) * step_factor)
                d_right = min(seg_len * 0.45, float(lens[i + 1]) * step_factor)
                if d_left + d_right < seg_len * 0.9:
                    new_pts.append(a + (b - a) * (d_left / seg_len))
                    new_pts.append(a + (b - a) * ((seg_len - d_right) / seg_len))
                else:
                    new_pts.append(0.5 * (a + b))
                changed = True
            elif left_short:
                d_left = min(seg_len * 0.5, float(lens[i - 1]) * step_factor)
                new_pts.append(a + (b - a) * (d_left / seg_len))
                changed = True
            elif right_short:
                d_right = min(seg_len * 0.5, float(lens[i + 1]) * step_factor)
                new_pts.append(a + (b - a) * ((seg_len - d_right) / seg_len))
                changed = True
            new_pts.append(b)
        if not changed:
            break
        inserted_any = True
        out = np.asarray(new_pts, dtype=np.float64)

    if inserted_any and terrain_build is not None and out.shape[1] >= 3:
        z_new = sample_points_z(out[:, :2], terrain_build)
        out = out.copy()
        out[:, 2] = z_new
    return out


def _needs_linear_spline(
    pts: np.ndarray,
    *,
    max_adj_ratio: float = _SAFE_IMPROVED_SPLINE_MAX_RATIO,
    min_seg_m: float = _SAFE_IMPROVED_SPLINE_MIN_SEG_M,
) -> bool:
    """Return True when Catmull-Rom ``improvedSpline`` risks velocity reversal or ``inf``."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3:
        return False
    if not np.all(np.isfinite(arr[:, : min(3, arr.shape[1])])):
        return True
    deltas = np.diff(arr[:, :2], axis=0)
    lens = np.hypot(deltas[:, 0], deltas[:, 1])
    if lens.size == 0 or not np.all(np.isfinite(lens)):
        return True
    if float(lens.min()) < min_seg_m:
        return True
    for i in range(lens.size - 1):
        la = float(lens[i])
        lb = float(lens[i + 1])
        lo = min(la, lb)
        hi = max(la, lb)
        if lo <= 1e-6 or (hi / lo) > max_adj_ratio:
            return True
        dot = float(deltas[i, 0] * deltas[i + 1, 0] + deltas[i, 1] * deltas[i + 1, 1]) / (la * lb)
        if dot < 0.0:
            return True
    return False


def _is_linear_only_material(material: str) -> bool:
    """Return True for markings, wear overlays, or edge strips that should never use Catmull-Rom splines."""
    mat = (material or "").strip()
    return any(mat.startswith(pfx) for pfx in _LINEAR_ONLY_MATERIAL_PREFIXES)


def sanitize_decal_road_object(
    obj: dict[str, Any],
    *,
    max_bbox_span_m: float = MAX_SEGMENT_BBOX_SPAN_M,
) -> dict[str, Any] | None:
    """Final safety pass on an emitted ``DecalRoad`` dict before writing ``items.level.json``.

    Guarantees:
    - All node coordinates are finite ``[x, y, z, width]`` values;
    - Near-duplicate consecutive XY nodes are collapsed (preserving real endpoints);
    - Bounding-box span never exceeds ``max_bbox_span_m`` (drops degenerate overflows);
    - ``overObjects=True`` bridge decals retain at least ``MIN_BRIDGE_NODES`` (3) nodes;
    - ``improvedSpline`` is always explicitly set, and forced to ``False`` for bridges,
      markings/edge/wear materials, and any polyline failing ``_needs_linear_spline``
      (``max_ratio > 5.0``, ``min_seg < 1.0``, or sharp turns ``dot < 0.0``).
    """
    raw_nodes = obj.get("nodes")
    if not isinstance(raw_nodes, list) or len(raw_nodes) < 2:
        return None

    finite_nodes: list[list[float]] = []
    for n in raw_nodes:
        if not isinstance(n, (list, tuple)) or len(n) < 4:
            continue
        vals = (float(n[0]), float(n[1]), float(n[2]), float(n[3]))
        if not all(math.isfinite(v) for v in vals) or vals[3] <= 0.0:
            continue
        finite_nodes.append([vals[0], vals[1], vals[2], vals[3]])

    is_bridge = bool(obj.get("overObjects", False))
    min_nodes = MIN_BRIDGE_NODES if is_bridge else 2
    if len(finite_nodes) < min_nodes:
        return None

    arr = np.asarray(finite_nodes, dtype=np.float64)
    raw_arc = _polyline_arc_length_xy(arr[:, :3])
    dup_tol = 0.01 if raw_arc < 1.0 else 0.05
    keep_idx: list[int] = [0]
    for i in range(1, len(finite_nodes)):
        prev = finite_nodes[keep_idx[-1]]
        curr = finite_nodes[i]
        if math.hypot(curr[0] - prev[0], curr[1] - prev[1]) >= dup_tol:
            keep_idx.append(i)
        elif i == len(finite_nodes) - 1:
            if len(keep_idx) >= 2:
                keep_idx[-1] = i
            else:
                return None

    if len(keep_idx) < min_nodes:
        return None

    clean_nodes = [finite_nodes[i] for i in keep_idx]
    clean_arr = np.asarray(clean_nodes, dtype=np.float64)
    if _bbox_span(clean_arr[:, :3]) > float(max_bbox_span_m):
        return None

    obj["nodes"] = clean_nodes
    obj["position"] = clean_nodes[0][:3]

    mat_name = str(obj.get("material") or obj.get("Material") or "")
    if (
        is_bridge
        or _is_linear_only_material(mat_name)
        or _needs_linear_spline(
            clean_arr[:, :3],
            max_adj_ratio=_SAFE_IMPROVED_SPLINE_MAX_RATIO,
            min_seg_m=_SAFE_IMPROVED_SPLINE_MIN_SEG_M,
        )
    ):
        obj["improvedSpline"] = False
    else:
        obj["improvedSpline"] = bool(obj.get("improvedSpline", True))
    return obj


def _sanitize_road_decal_points(
    points: np.ndarray,
    *,
    bridge: bool,
    width_m: float,
    half_width_m: float,
) -> np.ndarray:
    """Clean decal centerline nodes, dropping hairline stubs, sharp spikes, and self-folding micro-loops."""
    rev_dot = SPIKE_REVERSAL_DOT if bridge else _GROUND_ROAD_REVERSAL_DOT
    min_sp = _ground_min_spacing_for(points, bridge=bridge)
    pts = sanitize_road_nodes(points, min_spacing_m=min_sp, reversal_dot=rev_dot)
    if pts.shape[0] < 2:
        return pts
    if not bridge:
        pts = _tame_tight_bend_nodes(pts, half_width_m)
        min_sp = _ground_min_spacing_for(pts, bridge=False)
        pts = sanitize_road_nodes(pts, min_spacing_m=min_sp, reversal_dot=rev_dot)
        if pts.shape[0] < 2:
            return pts
        closed_d = math.hypot(float(pts[-1, 0] - pts[0, 0]), float(pts[-1, 1] - pts[0, 1]))
        if closed_d < 1.0 and _bbox_span(pts) < max(10.0, float(width_m) * 1.4):
            return np.empty((0, pts.shape[1]), dtype=np.float64)
    return pts


def _sanitize_xy_points(
    points: np.ndarray,
    extra: np.ndarray | None = None,
    *,
    min_dist_m: float = _MIN_NODE_DIST_M,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Drop non-finite vertices and consecutive duplicate XY coordinates."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64), (np.empty(0, dtype=np.float64) if extra is not None else None)

    valid = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    ext: np.ndarray | None = None
    if extra is not None and len(extra) == pts.shape[0]:
        ext = np.asarray(extra, dtype=np.float64)
        valid &= np.isfinite(ext)

    pts = pts[valid, :2]
    if ext is not None:
        ext = ext[valid]

    if pts.shape[0] < 2:
        return pts, ext

    keep = np.ones(pts.shape[0], dtype=bool)
    last_x, last_y = float(pts[0, 0]), float(pts[0, 1])
    for i in range(1, pts.shape[0]):
        dx = float(pts[i, 0]) - last_x
        dy = float(pts[i, 1]) - last_y
        if math.hypot(dx, dy) < min_dist_m:
            keep[i] = False
        else:
            last_x, last_y = float(pts[i, 0]), float(pts[i, 1])
    if pts.shape[0] >= 2 and not keep[-1]:
        kept_indices = np.flatnonzero(keep)
        if kept_indices.size >= 2:
            keep[kept_indices[-1]] = False
            keep[-1] = True

    pts = pts[keep]
    if ext is not None:
        ext = ext[keep]
    return pts, ext


def _sanitize_xyz_points(
    points: np.ndarray,
    *,
    min_dist_m: float = _MIN_NODE_DIST_M,
) -> np.ndarray:
    """Drop non-finite 3D vertices, close duplicates, and hairpin spikes."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)
    return sanitize_road_nodes(pts[:, :3], min_spacing_m=min_dist_m)


def _bbox_span(pts: np.ndarray) -> float:
    """Return the maximum X/Y/Z bounding-box span of a point array."""
    if pts.shape[0] == 0:
        return 0.0
    mins = np.min(pts, axis=0)
    maxs = np.max(pts, axis=0)
    return float(np.max(maxs - mins))


def _polyline_arc_length_xy(pts: np.ndarray) -> float:
    """Return total 2D XY arc length of a ``(n, >=2)`` point array."""
    if pts.shape[0] < 2:
        return 0.0
    deltas = np.diff(pts[:, :2], axis=0)
    return float(np.hypot(deltas[:, 0], deltas[:, 1]).sum())


def _clamp_fade_for_length(fade: tuple[float, float], arc_len_m: float) -> tuple[float, float]:
    """Ensure ``start_fade + end_fade`` never exceeds 40% of ``arc_len_m``."""
    sf = max(0.0, float(fade[0]))
    ef = max(0.0, float(fade[1]))
    total = sf + ef
    if total <= 1e-6:
        return (0.0, 0.0)
    cap = max(0.0, arc_len_m * 0.4)
    if total > cap:
        scale = cap / total
        return (round(sf * scale, 3), round(ef * scale, 3))
    return (sf, ef)


def _subdivide_long_segments(pts: np.ndarray, max_step_m: float) -> np.ndarray:
    """Linearly subdivide any consecutive segment longer than ``max_step_m``."""
    if pts.shape[0] < 2 or max_step_m <= 0.0:
        return pts
    out: list[np.ndarray] = [pts[0]]
    for i in range(pts.shape[0] - 1):
        a = pts[i]
        b = pts[i + 1]
        seg_len = math.hypot(float(b[0] - a[0]), float(b[1] - a[1]))
        if seg_len > max_step_m:
            steps = max(2, math.ceil(seg_len / max_step_m))
            for k in range(1, steps):
                out.append(a + (b - a) * (k / steps))
        out.append(b)
    return np.asarray(out, dtype=np.float64)


def _slice_3d_arc_window(pts: np.ndarray, s0_m: float, s1_m: float) -> np.ndarray:
    """Extract a 3D sub-polyline over XY arc-length ``[s0_m, s1_m]``."""
    if pts.shape[0] < 2:
        return np.empty((0, pts.shape[1]), dtype=np.float64)
    deltas = np.diff(pts[:, :2], axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total = float(cum[-1])
    if total <= 1e-6:
        return np.empty((0, pts.shape[1]), dtype=np.float64)
    a = max(0.0, min(float(s0_m), total))
    b = max(0.0, min(float(s1_m), total))
    if b - a <= 1e-3:
        return np.empty((0, pts.shape[1]), dtype=np.float64)

    def _interp(target_s: float) -> np.ndarray:
        idx = int(np.searchsorted(cum, target_s, side="right") - 1)
        idx = max(0, min(idx, pts.shape[0] - 2))
        s_lo = float(cum[idx])
        s_hi = float(cum[idx + 1])
        seg = s_hi - s_lo
        t = 0.0 if seg <= 1e-9 else (target_s - s_lo) / seg
        return pts[idx] + (pts[idx + 1] - pts[idx]) * t

    out: list[np.ndarray] = [_interp(a)]
    for i in range(pts.shape[0]):
        s_val = float(cum[i])
        if a + 1e-4 < s_val < b - 1e-4:
            out.append(pts[i])
    out.append(_interp(b))
    return np.asarray(out, dtype=np.float64)


def _split_points_by_span(
    pts: np.ndarray,
    max_segment_length_m: float,
    max_bbox_span_m: float,
    *,
    min_tail_m: float = 0.0,
    min_tail_nodes: int = 2,
) -> list[np.ndarray]:
    """Split a 3D polyline into contiguous slices bounded by arc length, bbox span, and origin distance."""
    eff_bbox_span = min(float(max_bbox_span_m), MAX_ALLOWED_BBOX_SPAN_M)
    max_step = max(1.0, min(eff_bbox_span * 0.5, float(max_segment_length_m) * 0.5))
    pts = _subdivide_long_segments(pts, max_step)
    n = pts.shape[0]
    if n < 2:
        return []

    deltas = np.diff(pts[:, :2], axis=0)
    seg_lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    total_len = float(seg_lengths.sum())
    min_len_req = max(0.4, float(min_tail_m))
    if total_len < min_len_req:
        return []

    max_dist_from_start = float(
        np.hypot(pts[:, 0] - pts[0, 0], pts[:, 1] - pts[0, 1]).max()
    )
    if total_len <= max_segment_length_m and _bbox_span(pts) <= eff_bbox_span and max_dist_from_start <= eff_bbox_span:
        return [pts] if n >= min_tail_nodes else []

    slices: list[np.ndarray] = []
    start_idx = 0
    while start_idx < n - 1:
        current_len = 0.0
        min_xyz = pts[start_idx].copy()
        max_xyz = pts[start_idx].copy()
        sx, sy = float(pts[start_idx, 0]), float(pts[start_idx, 1])
        end_idx = start_idx
        while end_idx < n - 1:
            step = float(seg_lengths[end_idx])
            nxt = pts[end_idx + 1]
            cand_min = np.minimum(min_xyz, nxt)
            cand_max = np.maximum(max_xyz, nxt)
            cand_span = float(np.max(cand_max - cand_min))
            cand_dist = math.hypot(float(nxt[0]) - sx, float(nxt[1]) - sy)
            if (
                current_len + step > max_segment_length_m
                or cand_span > eff_bbox_span
                or cand_dist > eff_bbox_span
            ) and end_idx > start_idx:
                break
            current_len += step
            min_xyz = cand_min
            max_xyz = cand_max
            end_idx += 1
        sub = pts[start_idx : end_idx + 1]
        if _polyline_arc_length_xy(sub) >= 0.4:
            slices.append(sub)
        start_idx = end_idx

    if not slices:
        return []

    if len(slices) >= 2 and (min_tail_m > 0.0 or min_tail_nodes > 2):
        tail = slices[-1]
        tail_len = _polyline_arc_length_xy(tail)
        if tail_len < min_tail_m or tail.shape[0] < min_tail_nodes:
            combined = np.vstack((slices[-2], tail[1:]))
            comb_len = _polyline_arc_length_xy(combined)
            comb_dist = float(np.hypot(combined[:, 0] - combined[0, 0], combined[:, 1] - combined[0, 1]).max())
            if comb_len <= max_segment_length_m and _bbox_span(combined) <= eff_bbox_span and comb_dist <= eff_bbox_span:
                slices[-2:] = [combined]
            else:
                half = comb_len * 0.5
                left_h = _slice_3d_arc_window(combined, 0.0, half)
                right_h = _slice_3d_arc_window(combined, half, comb_len)
                if (
                    left_h.shape[0] >= min_tail_nodes
                    and right_h.shape[0] >= min_tail_nodes
                    and _polyline_arc_length_xy(left_h) >= min_tail_m
                    and _polyline_arc_length_xy(right_h) >= min_tail_m
                ):
                    slices[-2:] = [left_h, right_h]
                elif comb_len <= max_segment_length_m + max(4.5, min_tail_m) and _bbox_span(combined) <= eff_bbox_span:
                    slices[-2:] = [combined]
                else:
                    slices.pop()

    if min_tail_m > 0.0 or min_tail_nodes > 2:
        slices = [
            s for s in slices
            if s.shape[0] >= min_tail_nodes and _polyline_arc_length_xy(s) >= min_tail_m
        ]
    return slices


def _straighten_shallow_bridge_xy(pts: np.ndarray, *, max_lat_dev_m: float = 0.05, min_turn_deg: float = 0.3) -> np.ndarray:
    """Snap near-collinear bridge vertices in XY onto their chord to avoid degenerate miter joints."""
    if pts.shape[0] < 3:
        return pts
    out = pts.copy()
    cos_thresh = math.cos(math.radians(min_turn_deg))
    for i in range(1, out.shape[0] - 1):
        ax, ay = float(out[i - 1, 0]), float(out[i - 1, 1])
        px, py = float(out[i, 0]), float(out[i, 1])
        bx, by = float(out[i + 1, 0]), float(out[i + 1, 1])
        v1x, v1y = px - ax, py - ay
        v2x, v2y = bx - px, by - py
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        abx, aby = bx - ax, by - ay
        lab2 = abx * abx + aby * aby
        if l1 < 1e-6 or l2 < 1e-6 or lab2 < 1e-12:
            continue
        cos_turn = (v1x * v2x + v1y * v2y) / (l1 * l2)
        t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / lab2))
        proj_x = ax + t * abx
        proj_y = ay + t * aby
        lat_dev = math.hypot(px - proj_x, py - proj_y)
        if lat_dev < max_lat_dev_m and cos_turn >= cos_thresh:
            out[i, 0] = proj_x
            out[i, 1] = proj_y
    return out


def _resample_xyz_uniform(points: np.ndarray, step_m: float) -> np.ndarray:
    """Resample a 3D polyline at uniform XY arc-length intervals ``<= step_m``."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 3 or step_m <= 0.0:
        return pts[:, :3].copy() if pts.ndim == 2 and pts.shape[1] >= 3 else np.empty((0, 3), dtype=np.float64)
    deltas = np.diff(pts[:, :2], axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    total_len = float(seg_lens.sum())
    if total_len <= 1e-6:
        return pts[:2, :3].copy()
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    n_samples = max(2, math.ceil(total_len / step_m) + 1)
    targets = np.linspace(0.0, total_len, n_samples)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    zs = np.interp(targets, cum, pts[:, 2])
    return np.column_stack((xs, ys, zs))


def _prepare_road_points_3d(
    road: Road,
    *,
    ground_z: np.ndarray | None = None,
    terrain_build: object | None = None,
    max_node_spacing_m: float = MAX_DECAL_NODE_SPACING_M,
    max_bbox_span_m: float = MAX_SEGMENT_BBOX_SPAN_M,
) -> np.ndarray:
    """Sanitize, densify, attach Z coordinates, and Z-aware simplify a road polyline."""
    pts_2d, gz = _sanitize_xy_points(road.points, ground_z)
    if pts_2d.shape[0] < 2:
        return np.empty((0, 3), dtype=np.float64)

    eff_spacing = min(max_node_spacing_m, 2.0) if road.bridge else max_node_spacing_m
    sample_spacing = (
        eff_spacing
        if road.bridge
        else (min(eff_spacing, MAX_DECAL_NODE_SPACING_M) if eff_spacing > 0.0 else MAX_DECAL_NODE_SPACING_M)
    )

    if terrain_build is not None:
        if road.bridge:
            from ivanovo2beam.roads.bridges import compute_bridge_deck_profile

            raw_gz = sample_points_z(pts_2d, terrain_build)
            if gz is not None and len(gz) == pts_2d.shape[0]:
                raw_gz = gz
            bridge_road = replace(road, points=pts_2d)
            deck_z = compute_bridge_deck_profile(bridge_road, ground_z=raw_gz)
            pts_3d = np.column_stack((pts_2d, deck_z))
        else:
            from ivanovo2beam.roads.network import densify

            # Always sample terrain at <= 6 m before Z-aware simplification so sloped/curved
            # urban roads keep <= 6 m spacing even when callers pass max_node_spacing_m=40 m;
            # flat straightaways still collapse cleanly back down in _simplify_3d_z_aware.
            d2 = densify(pts_2d, sample_spacing)
            z_vals = sample_points_z(d2, terrain_build)
            pts_3d = np.column_stack((d2, z_vals))
    elif gz is not None and len(gz) == pts_2d.shape[0]:
        pts_3d = np.column_stack((pts_2d, gz)) if road.bridge else _densify_with_z(pts_2d, gz, eff_spacing)
    else:
        from ivanovo2beam.roads.network import densify

        d2 = densify(pts_2d, eff_spacing)
        # No elevation known: place the decal at zero and let the terrain own it.
        pts_3d = np.column_stack((d2, np.zeros(d2.shape[0])))

    if road.bridge:
        clean = _sanitize_xyz_points(pts_3d)
        if clean.shape[0] >= 3:
            clean = _straighten_shallow_bridge_xy(clean)
        uniform = _resample_xyz_uniform(clean, eff_spacing)
        return _sanitize_xyz_points(uniform, min_dist_m=_BRIDGE_ROAD_MIN_SPACING_M)

    clean = _sanitize_xyz_points(pts_3d)
    max_seg = min(250.0, max(1.0, max_bbox_span_m * 0.5))
    sloped_step = sample_spacing
    simplified = _simplify_3d_z_aware(
        clean,
        tol_xy=0.10,
        tol_z=0.015,
        max_seg_m=max_seg,
        sloped_max_seg_m=sloped_step,
    )
    sanitized = _sanitize_road_decal_points(
        simplified,
        bridge=False,
        width_m=road.width_m,
        half_width_m=road.half_width_m,
    )
    return _grade_segment_length_ratios(sanitized, terrain_build=terrain_build)


def corridor_half_width_for(road: Road, settings: RoadSettings) -> float:
    """Return the graded corridor half-width for a road, in metres.

    Args:
        road: The road.
        settings: Region road settings, whose ``corridor_half_width_m`` acts as
            a floor so a level can force a wider corridor than the class needs.

    Returns:
        Half-width in metres, always at least the carriageway half-width.
    """
    base = CORRIDOR_HALF_WIDTH_M.get(road.highway, DEFAULT_CORRIDOR_HALF_WIDTH_M)
    return max(base, settings.corridor_half_width_m, road.half_width_m + 1.0)


def roads_to_corridors(
    roads: Sequence[Road],
    settings: RoadSettings,
    *,
    drivable_only: bool = True,
) -> list[RoadCorridor]:
    """Build terrain corridors from a road network.

    Args:
        roads: Extracted roads, ideally sorted by ascending priority.
        settings: Region road settings.
        drivable_only: Skip footways, steps and other undrivable classes.

    Returns:
        Corridors ready for the terrain builder. Bridge and tunnel corridors
        carry ``grade_terrain=False``.
    """
    from ivanovo2beam.roads.network import shoulder_material_for
    from ivanovo2beam.terrain.builder import RoadCorridor

    corridors: list[RoadCorridor] = []
    for road in roads:
        if drivable_only and not road.drivable:
            continue
        half_width = road.half_width_m
        corridor_half = corridor_half_width_for(road, settings)
        shoulder_material = shoulder_material_for(road.material_key)
        corridors.append(
            RoadCorridor(
                points=road.points,
                half_width_m=half_width,
                corridor_half_width_m=corridor_half,
                priority=road.priority,
                # Bridges and tunnels must not flatten the ground beneath them.
                grade_terrain=not (road.bridge or road.tunnel),
                material_key=road.material_key,
                shoulder_material_key=shoulder_material,
                key=f"way{road.osm_id}",
                highway=road.highway,
                name=road.name or "",
            )
        )
    return corridors


def sync_decal_road_from_segment_ir(
    obj: dict[str, Any],
    segment_ir: RoadSegmentIR,
) -> dict[str, Any]:
    """Sync BeamNG DecalRoad traffic properties from :class:`RoadSegmentIR`."""
    one_way = bool(segment_ir.oneway)
    if one_way:
        if segment_ir.oneway_reversed:
            lanes_left = max(1, int(segment_ir.lanes_backward) if segment_ir.lanes_backward > 0 else int(segment_ir.total_lanes))
            lanes_right = 0
        else:
            lanes_left = 0
            lanes_right = max(1, int(segment_ir.lanes_forward) if segment_ir.lanes_forward > 0 else int(segment_ir.total_lanes))
    else:
        lanes_left = max(1, int(segment_ir.lanes_backward))
        lanes_right = max(1, int(segment_ir.lanes_forward))

    gated = bool(
        segment_ir.access in {"private", "no"}
        or segment_ir.service in {"driveway", "parking_aisle"}
    )
    if not segment_ir.drivable or segment_ir.access == "no":
        drivability = 0.0
    elif segment_ir.access in {"private", "restricted"} or segment_ir.service in {"driveway", "parking_aisle"}:
        drivability = 0.25 if segment_ir.paved else 0.15
    elif not segment_ir.paved:
        drivability = 0.5
    else:
        drivability = 1.0

    obj["oneWay"] = one_way
    obj["autoLanes"] = False
    obj["lanesLeft"] = lanes_left
    obj["lanesRight"] = lanes_right
    obj["speedLimit"] = round(max(5.0, float(segment_ir.speed_limit_kph)) / 3.6, 2)
    obj["drivability"] = drivability
    obj["gatedRoad"] = gated
    return obj


def road_to_decal_object(
    road: Road,
    level_id: str,
    *,
    ground_z: np.ndarray | None = None,
    terrain_build: object | None = None,
    max_node_spacing_m: float = MAX_DECAL_NODE_SPACING_M,
    key: str | None = None,
    points_3d: np.ndarray | None = None,
    parent: str = "road_network",
    start_end_fade: tuple[float, float] = (0.0, 0.0),
    segment_ir: RoadSegmentIR | None = None,
) -> dict[str, object] | None:
    """Build a DecalRoad scene object for one road.

    Args:
        road: The road to export.
        level_id: Level identifier for the deterministic UUID.
        ground_z: Optional elevation for each input vertex, in metres. When
            given, nodes follow the graded terrain surface, which is what makes
            the decal sit exactly on the road instead of floating.
        terrain_build: Optional built terrain used to sample Z at every
            densified node instead of linearly interpolating sparse vertices.
        max_node_spacing_m: Maximum spacing between exported nodes.
        key: Stable object key override. Defaults to ``f"way{road.osm_id}"``.
        points_3d: Pre-computed ``(n, 3)`` node coordinates.
        parent: Owning scene group name.
        start_end_fade: Endpoint fade distances ``(start_m, end_m)``.

    Returns:
        The scene object, or ``None`` when the road is too short to draw or is
        a tunnel (suppressed to prevent ghost asphalt ribbons over terrain).
    """
    if road.tunnel:
        return None
    if not math.isfinite(road.width_m) or road.width_m <= 0.0:
        return None

    from ivanovo2beam.beamng.level import build_road_object

    if points_3d is not None:
        points = _sanitize_xyz_points(points_3d)
    else:
        points = _prepare_road_points_3d(
            road,
            ground_z=ground_z,
            terrain_build=terrain_build,
            max_node_spacing_m=max_node_spacing_m,
        )

    points = _sanitize_road_decal_points(
        points,
        bridge=bool(road.bridge),
        width_m=road.width_m,
        half_width_m=road.half_width_m,
    )
    if road.bridge and points.shape[0] == 2 and _polyline_arc_length_xy(points) >= MIN_BRIDGE_SEGMENT_LENGTH_M:
        points = _sanitize_xyz_points(_resample_xyz_uniform(points, 2.0), min_dist_m=0.5)

    min_nodes_req = MIN_BRIDGE_NODES if road.bridge else 2
    min_len_req = MIN_BRIDGE_SEGMENT_LENGTH_M if road.bridge else 0.4
    min_sp_req = _ground_min_spacing_for(points, bridge=bool(road.bridge))
    points = finalize_decal_nodes_3d(
        points,
        min_spacing_m=min_sp_req,
        reversal_dot=SPIKE_REVERSAL_DOT if road.bridge else _GROUND_ROAD_REVERSAL_DOT,
        min_nodes=min_nodes_req,
        min_arc_len_m=min_len_req,
        max_bbox_span_m=MAX_ALLOWED_BBOX_SPAN_M,
    )
    if not road.bridge and points.shape[0] >= 3:
        points = _grade_segment_length_ratios(points, terrain_build=terrain_build)
        points = finalize_decal_nodes_3d(
            points,
            min_spacing_m=_ground_min_spacing_for(points, bridge=False),
            reversal_dot=_GROUND_ROAD_REVERSAL_DOT,
            min_nodes=min_nodes_req,
            min_arc_len_m=min_len_req,
            max_bbox_span_m=MAX_ALLOWED_BBOX_SPAN_M,
        )
    if points.shape[0] < min_nodes_req:
        return None
    arc_len = _polyline_arc_length_xy(points)
    if arc_len < min_len_req:
        return None

    # Public roads are not gated; only private/no access or driveways/parking aisles are gated.
    gated = (road.access in {"private", "no"}) or (road.service in {"driveway", "parking_aisle"})

    # Drivability: 1.0 for paved, 0.5 for unpaved/track, 0.0 if undrivable.
    if not road.drivable:
        drivability = 0.0
    elif _is_unpaved_road(road):
        drivability = 0.5
    else:
        drivability = 1.0

    # On bridges, lift nodes by drape height (+0.5m) so overObjects projects cleanly DOWN onto the 3D deck,
    # and inset width slightly so outer decal rays never graze curbs or spill off the deck slab.
    z_offset = _BRIDGE_DECAL_Z_OFFSET_M if road.bridge else 0.0
    decal_width = max(2.0, float(road.width_m) - 0.16) if road.bridge else float(road.width_m)
    # BeamNG node format is [x, y, z, width], where width is the full width.
    nodes = [[float(p[0]), float(p[1]), float(p[2]) + z_offset, decal_width] for p in points]

    object_key = key if key is not None else f"way{road.osm_id}"
    distance_fade, break_angle, detail = _decal_lod_for(road.highway)
    if road.bridge:
        break_angle = min(break_angle, 0.5)
    clamped_fade = _clamp_fade_for_length(start_end_fade, arc_len)
    obj: dict[str, Any] = build_road_object(
        level_id,
        key=object_key,
        nodes=nodes,
        material=road.decal_material,
        drivability=drivability,
        parent=parent,
        over_objects=bool(road.bridge),
        gated_road=gated,
        texture_length=texture_length_for(road),
        render_priority=surface_render_priority_for(road),
        break_angle=break_angle,
        distance_fade=distance_fade,
        start_end_fade=clamped_fade,
    )

    # Populate BeamNG AI navgraph and LOD properties
    obj["name"] = object_key
    obj["detail"] = detail
    obj["startTangent"] = 0
    obj["endTangent"] = 0
    obj["oneWay"] = bool(road.oneway)
    obj["autoLanes"] = False
    obj["lanesLeft"] = 0 if road.oneway else max(1, road.lanes // 2)
    obj["lanesRight"] = road.lanes if road.oneway else max(1, road.lanes - road.lanes // 2)
    obj["autoJunction"] = not road.bridge
    obj["speedLimit"] = round(road.maxspeed_kph / 3.6, 2)
    if road.bridge:
        # Bridge nodes are already uniformly resampled at <=2 m onto the 2 m deck mesh;
        # disabling Catmull-Rom improvedSpline avoids collinear float32 miter blowups.
        obj["improvedSpline"] = False
        obj["overObjects"] = True
        obj["decalBias"] = surface_decal_bias_for(road)
    else:
        if _needs_linear_spline(points):
            obj["improvedSpline"] = False
        obj["decalBias"] = surface_decal_bias_for(road)

    if segment_ir is not None:
        sync_decal_road_from_segment_ir(obj, segment_ir)

    return sanitize_decal_road_object(obj, max_bbox_span_m=MAX_ALLOWED_BBOX_SPAN_M)


def road_to_decal_objects(
    road: Road,
    level_id: str,
    *,
    ground_z: np.ndarray | None = None,
    terrain_build: object | None = None,
    max_node_spacing_m: float = MAX_DECAL_NODE_SPACING_M,
    max_segment_length_m: float = MAX_SEGMENT_LENGTH_M,
    max_bbox_span_m: float = MAX_SEGMENT_BBOX_SPAN_M,
    parent: str = "road_network",
    start_end_fade: tuple[float, float] = (0.0, 0.0),
    segment_ir: RoadSegmentIR | None = None,
) -> list[dict[str, object]]:
    """Build DecalRoad scene object(s) for a road, splitting by length and bbox span.

    Highways exceeding ``max_segment_length_m`` or ``max_bbox_span_m`` are split
    into chained segments (``way<id>_0``, ``way<id>_1``) to prevent
    packed-vertex-range overflow in BeamNG's ``SceneStaticDecalRoadManager``.

    Args:
        road: The road to export.
        level_id: Level identifier for deterministic UUIDs.
        ground_z: Elevation along vertices.
        terrain_build: Optional built terrain used to sample Z at every
            densified node.
        max_node_spacing_m: Spacing between nodes.
        max_segment_length_m: Maximum segment arc length before splitting.
        max_bbox_span_m: Maximum axis-aligned bounding-box span before splitting.
        parent: Owning group name.
        start_end_fade: Endpoint fade distances ``(start_m, end_m)`` applied
            only to the outer termini (internal splits always get ``0.0``).

    Returns:
        List of DecalRoad scene objects (empty if suppressed/tunnel or too short).
    """
    if road.tunnel:
        return []

    eff_seg_len = min(max_segment_length_m, MAX_BRIDGE_SEGMENT_LENGTH_M) if road.bridge else max_segment_length_m
    eff_bbox_span = min(max_bbox_span_m, MAX_BRIDGE_SEGMENT_LENGTH_M) if road.bridge else max_bbox_span_m

    pts = _prepare_road_points_3d(
        road,
        ground_z=ground_z,
        terrain_build=terrain_build,
        max_node_spacing_m=max_node_spacing_m,
        max_bbox_span_m=eff_bbox_span,
    )
    if pts.shape[0] < 2:
        return []

    bridge_total_len = _polyline_arc_length_xy(pts) if road.bridge else 0.0
    # Leave >= 1.5 m headroom below MAX_BRIDGE_SEGMENT_LENGTH_M (120 m) only when
    # multi-slicing so shifting internal cuts clear of 2.0 m deck seams never exceeds the cap.
    needs_multi_slice = road.bridge and (bridge_total_len > eff_seg_len + 1e-6 or _bbox_span(pts) > eff_bbox_span + 1e-6)
    split_seg_len = max(MIN_BRIDGE_SEGMENT_LENGTH_M + 2.0, eff_seg_len - 1.5) if (needs_multi_slice and eff_seg_len >= 12.0) else eff_seg_len
    slices = _split_points_by_span(
        pts,
        split_seg_len,
        eff_bbox_span,
        min_tail_m=MIN_BRIDGE_SEGMENT_LENGTH_M if road.bridge else 0.0,
        min_tail_nodes=MIN_BRIDGE_NODES if road.bridge else 2,
    )
    if not slices:
        return []
    if road.bridge and len(slices) > 1:
        slices, slice_starts = _shift_bridge_slice_cuts_off_seams(
            pts,
            slices,
            eff_seg_len,
            min_tail_m=MIN_BRIDGE_SEGMENT_LENGTH_M,
        )
    else:
        slice_starts = []
        acc_s = 0.0
        for sl in slices:
            slice_starts.append(acc_s)
            acc_s += _polyline_arc_length_xy(sl)

    if len(slices) == 1:
        sub_0 = (
            _simplify_bridge_decal_points(
                slices[0],
                slice_s0_m=slice_starts[0],
                bridge_total_len_m=bridge_total_len,
            )
            if road.bridge
            else slices[0]
        )
        obj = road_to_decal_object(
            road,
            level_id,
            terrain_build=terrain_build,
            points_3d=sub_0,
            key=f"way{road.osm_id}",
            parent=parent,
            start_end_fade=start_end_fade,
            segment_ir=segment_ir,
        )
        return [obj] if obj is not None else []

    objects: list[dict[str, object]] = []
    start_fade, end_fade = start_end_fade
    last_idx = len(slices) - 1
    for seg_idx, sub_pts in enumerate(slices):
        seg_fade = (
            start_fade if seg_idx == 0 else 0.0,
            end_fade if seg_idx == last_idx else 0.0,
        )
        use_pts = (
            _simplify_bridge_decal_points(
                sub_pts,
                slice_s0_m=slice_starts[seg_idx],
                bridge_total_len_m=bridge_total_len,
            )
            if road.bridge
            else sub_pts
        )
        obj = road_to_decal_object(
            road,
            level_id,
            terrain_build=terrain_build,
            points_3d=use_pts,
            key=f"way{road.osm_id}_{seg_idx}",
            parent=parent,
            start_end_fade=seg_fade,
            segment_ir=segment_ir,
        )
        if obj is not None:
            objects.append(obj)
    return objects


_UNPAVED_SURFACES = frozenset(
    {
        "dirt",
        "ground",
        "earth",
        "mud",
        "unpaved",
        "gravel",
        "fine_gravel",
        "pebblestone",
        "compacted",
        "sand",
        "grass",
    }
)


def _is_unpaved_road(road: Road) -> bool:
    """Return whether a road is unpaved track/dirt/gravel."""
    return (
        road.highway in {"track", "path"}
        or road.surface in _UNPAVED_SURFACES
        or road.material_key in {"Dirt", "Gravel", "Sand"}
        or road.decal_material in {"m_dirt_road", "m_dirt_road_gravels"}
    )


def _should_generate_markings(road: Road) -> bool:
    """Return whether a road receives GOST lane/centerline/edge decal markings."""
    if not road.drivable or road.tunnel or _is_unpaved_road(road):
        return False
    if road.decal_material == "road_invisible":
        return False
    if road.lanes >= 4:
        return True
    if road.highway in _MAJOR_MARKING_HIGHWAYS:
        if road.oneway:
            return road.width_m >= 4.5
        return road.lanes >= 2 and road.width_m >= 6.0
    if road.highway in {"tertiary", "tertiary_link"}:
        return (not road.oneway) and road.lanes >= 2 and road.width_m >= 7.0
    return False


def _should_generate_edge_decals(road: Road) -> bool:
    """Return whether a ground asphalt road receives grass-edge blend decals."""
    if not road.drivable or road.bridge or road.tunnel or _is_unpaved_road(road):
        return False
    if road.highway in {"service", "living_street", "pedestrian", "footway", "cycleway", "steps"}:
        return False
    if not math.isfinite(road.width_m) or road.width_m <= 5.5:
        return False
    min_len = 20.0 if road.highway == "residential" else 12.0
    if road.length_m < min_len:
        return False
    return road.material_key in {"Asphalt", "Asphalt_worn"} and road.decal_material in {
        "road_asphalt_2lane",
        "AsphaltRoad_variation_two_way",
    }


@dataclass(frozen=True, slots=True)
class _IndexedSegment:
    ax: float
    ay: float
    az: float
    bx: float
    by: float
    bz: float
    half_width: float
    owner_id: int
    layer: int
    ux: float
    uy: float
    seg_len: float
    highway: str = ""
    render_priority: int = _DEFAULT_SURFACE_RENDER_PRIORITY


class CarriagewayIndex:
    """Spatial grid index of drivable road carriageways for crossing cuts.

    Adapted from MapNG ``roadMarkingCuts.js`` (MIT License, Copyright (c) 2026
    Nikki Luzader).
    """

    def __init__(self, cell_size_m: float = 16.0) -> None:
        self.cell_size_m = cell_size_m
        self.segments: list[_IndexedSegment] = []
        self.grid: dict[tuple[int, int], list[int]] = {}

    def add_polyline(
        self,
        points: np.ndarray,
        *,
        half_width_m: float,
        owner_id: int,
        layer: int = 0,
        highway: str = "",
        render_priority: int = _DEFAULT_SURFACE_RENDER_PRIORITY,
    ) -> None:
        """Register every segment of a 2D or 3D polyline in the spatial grid."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2:
            return
        has_z = pts.shape[1] >= 3
        cell = self.cell_size_m
        pad = half_width_m + 4.0
        for i in range(pts.shape[0] - 1):
            ax, ay = float(pts[i, 0]), float(pts[i, 1])
            bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            az = float(pts[i, 2]) if has_z else 0.0
            bz = float(pts[i + 1, 2]) if has_z else 0.0
            if not (
                math.isfinite(ax)
                and math.isfinite(ay)
                and math.isfinite(bx)
                and math.isfinite(by)
            ):
                continue
            dx, dy = bx - ax, by - ay
            length = math.hypot(dx, dy)
            if length < 1e-6:
                continue
            seg_idx = len(self.segments)
            self.segments.append(
                _IndexedSegment(
                    ax=ax,
                    ay=ay,
                    az=az,
                    bx=bx,
                    by=by,
                    bz=bz,
                    half_width=half_width_m,
                    owner_id=owner_id,
                    layer=layer,
                    ux=dx / length,
                    uy=dy / length,
                    seg_len=length,
                    highway=highway,
                    render_priority=render_priority,
                )
            )
            gx0 = math.floor((min(ax, bx) - pad) / cell)
            gx1 = math.floor((max(ax, bx) + pad) / cell)
            gy0 = math.floor((min(ay, by) - pad) / cell)
            gy1 = math.floor((max(ay, by) + pad) / cell)
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    self.grid.setdefault((gx, gy), []).append(seg_idx)

    def is_blocked(
        self,
        x: float,
        y: float,
        *,
        margin_m: float,
        tangent: tuple[float, float],
        owner_id: int,
        layer: int = 0,
        z: float | None = None,
        cut_parallel_inside: bool = False,
        cut_all_angles: bool = False,
        ignored_ids: frozenset[int] | set[int] | None = None,
        parallel_cos: float = 0.85,
        caller_highway: str = "",
        skip_minor_crossings: bool = False,
        end_cap_m: float | None = None,
    ) -> bool:
        """Return whether ``(x, y)`` lies on a crossing (or overlapping) carriageway."""
        cell_key = (math.floor(x / self.cell_size_m), math.floor(y / self.cell_size_m))
        candidates = self.grid.get(cell_key)
        if not candidates:
            return False
        tx, ty = tangent
        cap_m = margin_m if end_cap_m is None else end_cap_m
        caller_is_minor = caller_highway in _MINOR_UNCUT_HIGHWAYS
        for idx in candidates:
            seg = self.segments[idx]
            if seg.owner_id == owner_id or seg.layer != layer:
                continue
            if ignored_ids is not None and seg.owner_id in ignored_ids:
                continue
            if skip_minor_crossings and not caller_is_minor and seg.highway in _MINOR_UNCUT_HIGHWAYS:
                continue
            dx = seg.bx - seg.ax
            dy = seg.by - seg.ay
            len2 = dx * dx + dy * dy
            raw_t = ((x - seg.ax) * dx + (y - seg.ay) * dy) / len2 if len2 > 0.0 else 0.0
            if (raw_t < 0.0 and -raw_t * seg.seg_len > cap_m) or (
                raw_t > 1.0 and (raw_t - 1.0) * seg.seg_len > cap_m
            ):
                continue
            t = max(0.0, min(1.0, raw_t))
            ex = seg.ax + t * dx - x
            ey = seg.ay + t * dy - y
            dist2 = ex * ex + ey * ey
            reach = seg.half_width + margin_m
            if dist2 >= reach * reach:
                continue
            if z is not None and math.isfinite(z):
                seg_z = seg.az + (seg.bz - seg.az) * t
                if abs(seg_z - z) > 2.5:
                    continue
            if cut_all_angles:
                return True
            is_parallel = abs(seg.ux * tx + seg.uy * ty) > parallel_cos
            if not is_parallel:
                return True
            if cut_parallel_inside and dist2 < max(0.0, seg.half_width - 0.1) ** 2:
                return True
        return False


def build_carriageway_index(
    roads: Sequence[Road],
    points_by_osm_id: dict[int, list[np.ndarray]] | None = None,
) -> CarriagewayIndex:
    """Build a spatial index of all drivable non-tunnel road carriageways."""
    index = CarriagewayIndex()
    for road in roads:
        if not road.drivable or road.tunnel or not math.isfinite(road.width_m) or road.width_m <= 0.0:
            continue
        prio = surface_render_priority_for(road)
        polylines = points_by_osm_id.get(road.osm_id) if points_by_osm_id is not None else None
        if polylines:
            for pts in polylines:
                index.add_polyline(
                    pts,
                    half_width_m=road.half_width_m,
                    owner_id=road.osm_id,
                    layer=road.layer,
                    highway=road.highway,
                    render_priority=prio,
                )
        else:
            index.add_polyline(
                road.points,
                half_width_m=road.half_width_m,
                owner_id=road.osm_id,
                layer=road.layer,
                highway=road.highway,
                render_priority=prio,
            )
    return index


def cut_polyline_at_crossings(
    points_3d: np.ndarray,
    blocked_fn: Callable[[float, float, float, float, float], bool],
    *,
    sample_step_m: float = 0.5,
    min_piece_m: float = 1.5,
) -> list[np.ndarray]:
    """Split a 3D polyline into contiguous unblocked runs (dropped under ``min_piece_m``).

    Adapted from MapNG ``cutNodes`` (MIT License, Copyright (c) 2026 Nikki Luzader).
    ``blocked_fn(x, y, z, tx, ty)`` returns ``True`` where a paint/edge sample
    falls onto a crossing carriageway.
    """
    pts = np.asarray(points_3d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return []

    samples: list[tuple[np.ndarray, bool, bool]] = []
    for i in range(pts.shape[0] - 1):
        a = pts[i]
        b = pts[i + 1]
        dx = float(b[0] - a[0])
        dy = float(b[1] - a[1])
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-9:
            continue
        tx, ty = dx / seg_len, dy / seg_len
        steps = max(1, math.ceil(seg_len / sample_step_m))
        start_k = 0 if len(samples) == 0 else 1
        for k in range(start_k, steps + 1):
            t = k / steps
            p = a + (b - a) * t
            is_vertex = k == 0 or k == steps
            free = not blocked_fn(float(p[0]), float(p[1]), float(p[2]), tx, ty)
            samples.append((p, is_vertex, free))

    runs: list[np.ndarray] = []
    i = 0
    n_samples = len(samples)
    while i < n_samples:
        if not samples[i][2]:
            i += 1
            continue
        j = i
        while j + 1 < n_samples and samples[j + 1][2]:
            j += 1
        run_pts: list[np.ndarray] = [samples[i][0]]
        for k in range(i + 1, j):
            if samples[k][1]:
                run_pts.append(samples[k][0])
        if j > i:
            run_pts.append(samples[j][0])
        if len(run_pts) >= 2:
            arr = sanitize_road_nodes(np.asarray(run_pts, dtype=np.float64))
            if arr.shape[0] >= 2:
                deltas = np.diff(arr[:, :2], axis=0)
                length = float(np.hypot(deltas[:, 0], deltas[:, 1]).sum())
                if length >= min_piece_m:
                    runs.append(arr)
        i = j + 1
    return runs


def _compute_polyline_normals(pts: np.ndarray) -> np.ndarray:
    """Compute smoothed 2D unit left-hand normals along a polyline."""
    p_diff = np.diff(pts[:, :2], axis=0)
    p_lens = np.hypot(p_diff[:, 0], p_diff[:, 1])
    safe_p_lens = np.where(p_lens < 1e-6, 1.0, p_lens)
    tangents_seg = p_diff / safe_p_lens[:, None]

    normals = np.zeros((pts.shape[0], 2), dtype=np.float64)
    normals[0] = [-tangents_seg[0, 1], tangents_seg[0, 0]]
    normals[-1] = [-tangents_seg[-1, 1], tangents_seg[-1, 0]]
    if pts.shape[0] > 2:
        mid_tangents = (tangents_seg[:-1] + tangents_seg[1:]) * 0.5
        mid_lens = np.hypot(mid_tangents[:, 0], mid_tangents[:, 1])
        degenerate = mid_lens < 1e-6
        if np.any(degenerate):
            mid_tangents[degenerate] = tangents_seg[:-1][degenerate]
            mid_lens = np.hypot(mid_tangents[:, 0], mid_tangents[:, 1])
            mid_lens = np.where(mid_lens < 1e-6, 1.0, mid_lens)
        mid_tangents /= mid_lens[:, None]
        normals[1:-1] = np.column_stack((-mid_tangents[:, 1], mid_tangents[:, 0]))
    return normals


def _clip_polyline_endpoints(
    clean_pts: np.ndarray,
    *,
    start_clip_m: float,
    end_clip_from_start_m: float,
) -> np.ndarray:
    """Trim a 3D polyline to ``[start_clip_m, end_clip_from_start_m]`` along arc length."""
    deltas = np.diff(clean_pts[:, :2], axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum_dist = np.concatenate(([0.0], np.cumsum(seg_lens)))

    def point_at_dist(target_d: float) -> tuple[float, float, float]:
        idx = int(np.searchsorted(cum_dist, target_d, side="right") - 1)
        idx = max(0, min(idx, len(seg_lens) - 1))
        d0 = float(cum_dist[idx])
        seg_len = float(seg_lens[idx])
        t = 0.0 if seg_len <= 1e-6 else (target_d - d0) / seg_len
        p0 = clean_pts[idx]
        p1 = clean_pts[idx + 1]
        return (
            float(p0[0] + t * (p1[0] - p0[0])),
            float(p0[1] + t * (p1[1] - p0[1])),
            float(p0[2] + t * (p1[2] - p0[2])),
        )

    resampled_pts: list[tuple[float, float, float]] = [point_at_dist(start_clip_m)]
    for i, d_val in enumerate(cum_dist):
        d = float(d_val)
        if start_clip_m < d < end_clip_from_start_m:
            resampled_pts.append((float(clean_pts[i, 0]), float(clean_pts[i, 1]), float(clean_pts[i, 2])))
    resampled_pts.append(point_at_dist(end_clip_from_start_m))
    return _sanitize_xyz_points(np.asarray(resampled_pts, dtype=np.float64))


def _enforce_marking_slice_limits(
    markings: Sequence[dict[str, Any]],
    *,
    level_id: str,
    max_length_m: float = MAX_SEGMENT_LENGTH_M,
    max_bbox_span_m: float = MAX_SEGMENT_BBOX_SPAN_M,
    max_nodes: int = 400,
) -> list[dict[str, Any]]:
    """Split any marking DecalRoad exceeding safe arc length, bbox span, or vertex packing limits."""
    from ivanovo2beam.beamng.level import build_road_object

    result: list[dict[str, Any]] = []
    for obj in markings:
        nodes = obj.get("nodes")
        if not isinstance(nodes, list) or len(nodes) < 2:
            result.append(obj)
            continue

        is_bridge_mark = bool(obj.get("overObjects"))
        eff_len = min(max_length_m, MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M) if is_bridge_mark else min(max_length_m, MAX_SEGMENT_LENGTH_M)
        eff_bbox = min(max_bbox_span_m, MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M) if is_bridge_mark else min(max_bbox_span_m, MAX_SEGMENT_BBOX_SPAN_M)
        eff_nodes = min(max_nodes, 48) if is_bridge_mark else max(2, max_nodes)

        arr = np.asarray(nodes, dtype=np.float64)
        pts_xyz = arr[:, :3]
        widths = arr[:, 3] if arr.shape[1] >= 4 else np.full(arr.shape[0], 0.15, dtype=np.float64)
        arc_len = _polyline_arc_length_xy(pts_xyz)
        bbox_span = float(
            max(
                pts_xyz[:, 0].max() - pts_xyz[:, 0].min(),
                pts_xyz[:, 1].max() - pts_xyz[:, 1].min(),
                pts_xyz[:, 2].max() - pts_xyz[:, 2].min(),
            )
        )
        if arc_len <= eff_len and bbox_span <= eff_bbox and len(nodes) <= eff_nodes:
            result.append(obj)
            continue

        # Split by arc length and bbox span first, then enforce max vertex count per batch.
        span_slices = _split_points_by_span(
            pts_xyz,
            eff_len,
            eff_bbox,
            min_tail_m=MIN_BRIDGE_SEGMENT_LENGTH_M if is_bridge_mark else 0.0,
            min_tail_nodes=MIN_BRIDGE_NODES if is_bridge_mark else 2,
        )
        chunked_slices: list[list[list[float]]] = []
        w_default = float(widths[0])
        for sp in span_slices:
            if sp.shape[0] < 2:
                continue
            if sp.shape[0] <= eff_nodes:
                chunked_slices.append([[float(p[0]), float(p[1]), float(p[2]), w_default] for p in sp])
            else:
                step = max(2, eff_nodes - 1)
                for start_i in range(0, sp.shape[0] - 1, step):
                    end_i = min(sp.shape[0], start_i + eff_nodes)
                    sub = sp[start_i:end_i]
                    if sub.shape[0] >= 2:
                        chunked_slices.append([[float(p[0]), float(p[1]), float(p[2]), w_default] for p in sub])
                    if end_i >= sp.shape[0]:
                        break

        if len(chunked_slices) <= 1:
            result.append(obj)
            continue

        base_name = str(obj.get("name") or "marking")
        parent = str(obj.get("parentName") or "road_network")
        material = str(obj.get("Material") or obj.get("material") or "m_line_white_discontinue")
        drivability = float(obj.get("drivability", 0.0))
        tex_len = float(obj.get("textureLength", _MARKING_TEXTURE_LENGTH))
        prio = int(obj.get("renderPriority", CENTER_LINE_RENDER_PRIORITY))
        break_ang = float(obj.get("breakAngle", 0.5 if is_bridge_mark else 1.0))
        dist_fade = tuple(obj.get("distanceFade") or (115.0, 35.0))
        for idx, sub_nodes in enumerate(chunked_slices):
            sub_key = f"{base_name}_{idx}"
            sub_obj: dict[str, Any] = build_road_object(
                level_id,
                key=sub_key,
                nodes=sub_nodes,
                material=material,
                drivability=drivability,
                parent=parent,
                over_objects=is_bridge_mark,
                gated_road=bool(obj.get("gatedRoad", False)),
                texture_length=tex_len,
                render_priority=prio,
                break_angle=break_ang,
                distance_fade=(float(dist_fade[0]), float(dist_fade[1])),
                start_end_fade=(0.0, 0.0),
            )
            for extra_k in ("detail", "startTangent", "endTangent", "decalBias", "autoJunction", "autoLanes", "oneWay", "improvedSpline"):
                if extra_k in obj:
                    sub_obj[extra_k] = obj[extra_k]
            sub_obj["name"] = sub_key
            sanitized_sub = sanitize_decal_road_object(sub_obj, max_bbox_span_m=eff_bbox)
            if sanitized_sub is not None:
                result.append(sanitized_sub)
    return result


def generate_lane_markings(
    road: Road,
    level_id: str,
    points_3d: np.ndarray,
    *,
    is_start_junction: bool = True,
    is_end_junction: bool = True,
    clip_distance_m: float = 8.0,
    parent_key: str | None = None,
    parent: str = "road_network",
    max_segment_length_m: float = MAX_SEGMENT_LENGTH_M,
    max_bbox_span_m: float = MAX_SEGMENT_BBOX_SPAN_M,
    carriageway_index: CarriagewayIndex | None = None,
    crossing_margin_m: float = 1.5,
    include_edge_lines: bool | None = None,
    ignored_ids: frozenset[int] | set[int] | None = None,
    segment_ir: RoadSegmentIR | None = None,
    s_window_m: tuple[float, float] | None = None,
    include_arrows: bool = False,
    include_bus_symbols: bool = True,
    include_wear_overlays: bool = False,
    has_start_junction_approach: bool = False,
    has_end_junction_approach: bool = False,
    start_clip_override_m: float | None = None,
    end_clip_override_m: float | None = None,
    junction_blockers: Sequence[tuple[float, float, float]] | None = None,
    stop_lines: Sequence[StopLineIR] = (),
    crosswalks: Sequence[PedestrianCrossingIR] = (),
    islands: Sequence[IslandIR] = (),
) -> list[dict[str, object]]:
    """Generate GOST markings for multi-lane roads (lanes >= 4) and wide 2-lane highways.

    When ``segment_ir`` (:class:`~ivanovo2beam.roads.semantics.RoadSegmentIR`)
    is supplied, markings follow ``segment_ir.marking_zones`` (GOST ``1.1``,
    ``1.2``, ``1.3``, ``1.5``, ``1.6``, ``1.11``, ``1.23.1``), respect
    ``markings_suppressed``, and optionally emit ``1.18`` lane-turn arrows.
    White edge lines (``renderPriority=1``) and center/lane dividers
    (``renderPriority=2``) sit above base asphalt (``13..15``) per BeamNG 0.40's
    lower-on-top convention, and are trimmed back from junctions and crossing
    carriageways.

    Args:
        road: Road specification.
        level_id: Level ID for UUID generation.
        points_3d: (n, 3) 3D points along the road centerline.
        is_start_junction: Whether road start connects to another road/junction.
        is_end_junction: Whether road end connects to another road/junction.
        clip_distance_m: Fallback junction clip when ``carriageway_index`` is omitted.
        parent_key: Base key for naming overlay lines.
        parent: Scene parent group.
        max_segment_length_m: Maximum marking segment arc length.
        max_bbox_span_m: Maximum marking axis-aligned bounding-box span.
        carriageway_index: Optional spatial carriageway index for geometric
            ``roadMarkingCuts`` trimming (~2 m clear of crossing carriageways).
        crossing_margin_m: Clearance margin outside crossing carriageways.
        include_edge_lines: Emit ``line_left`` / ``line_right`` edge lines. Defaults
            to ``True`` on ``motorway``, ``trunk``, and ``primary`` roads.
        segment_ir: Optional semantic segment IR driving GOST marking codes.
        s_window_m: Optional ``(s0, s1)`` arc-length window on ``segment_ir``.
        include_arrows: Emit GOST ``1.18`` lane-turn arrows from ``LaneSpec``.
        include_bus_symbols: Emit GOST ``1.23.1`` bus symbols when ``is_bus_lane``.
        has_start_junction_approach: Whether segment start hits a junction.
        has_end_junction_approach: Whether segment end hits a junction.

    Returns:
        List of overlay DecalRoad scene objects.
    """
    if segment_ir is not None:
        from ivanovo2beam.roads.markings import generate_segment_gost_markings

        is_bridge_mark = bool(road.bridge or segment_ir.bridge)
        eff_seg_len = min(max_segment_length_m, MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M) if is_bridge_mark else max_segment_length_m
        eff_bbox_span = min(max_bbox_span_m, MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M) if is_bridge_mark else max_bbox_span_m
        gost_markings = generate_segment_gost_markings(
            segment_ir,
            level_id,
            points_3d,
            parent_key=parent_key or f"way{road.osm_id}",
            parent=parent,
            max_segment_length_m=eff_seg_len,
            max_bbox_span_m=eff_bbox_span,
            carriageway_index=carriageway_index,
            crossing_margin_m=crossing_margin_m,
            ignored_ids=ignored_ids,
            is_start_junction=is_start_junction,
            is_end_junction=is_end_junction,
            clip_distance_m=clip_distance_m,
            s_window_m=s_window_m,
            include_edge_lines=include_edge_lines,
            include_arrows=include_arrows,
            include_bus_symbols=include_bus_symbols,
            include_wear_overlays=include_wear_overlays,
            has_start_junction_approach=has_start_junction_approach,
            has_end_junction_approach=has_end_junction_approach,
            start_clip_override_m=start_clip_override_m,
            end_clip_override_m=end_clip_override_m,
            junction_blockers=junction_blockers,
            stop_lines=stop_lines,
            crosswalks=crosswalks,
            islands=islands,
        )
        return _enforce_marking_slice_limits(
            gost_markings,
            level_id=level_id,
            max_length_m=eff_seg_len,
            max_bbox_span_m=eff_bbox_span,
            max_nodes=48 if is_bridge_mark else 400,
        )

    if not _should_generate_markings(road):
        return []
    if not math.isfinite(road.width_m) or road.width_m <= 0.0:
        return []

    clean_pts = _sanitize_xyz_points(points_3d)
    if clean_pts.shape[0] < 2:
        return []

    from ivanovo2beam.beamng.level import build_road_object

    deltas = np.diff(clean_pts[:, :2], axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    total_len = float(seg_lens.sum())

    is_closed_loop = (
        math.hypot(float(clean_pts[0, 0] - clean_pts[-1, 0]), float(clean_pts[0, 1] - clean_pts[-1, 1])) < 0.5
    )
    effective_clip = crossing_margin_m if carriageway_index is not None else clip_distance_m
    start_clip = 0.0 if is_closed_loop else (
        float(start_clip_override_m) if start_clip_override_m is not None else (effective_clip if is_start_junction else 0.0)
    )
    end_clip = total_len if is_closed_loop else (
        total_len - (float(end_clip_override_m) if end_clip_override_m is not None else (effective_clip if is_end_junction else 0.0))
    )
    min_len = 6.0 if carriageway_index is not None else 12.0

    if end_clip - start_clip < min_len:
        return []

    clipped_pts = _clip_polyline_endpoints(clean_pts, start_clip_m=start_clip, end_clip_from_start_m=end_clip)
    if clipped_pts.shape[0] < 2:
        return []
    if road.bridge:
        clipped_pts = _sanitize_xyz_points(_resample_xyz_uniform(clipped_pts, 2.0), min_dist_m=0.5)
        if clipped_pts.shape[0] < 2:
            return []

    normals = _compute_polyline_normals(clipped_pts)
    num_lanes = road.lanes
    lane_width = road.width_m / float(num_lanes)
    base_key = parent_key or f"way{road.osm_id}"

    line_specs: list[tuple[str, float, str, int]] = []
    for k in range(1, num_lanes):
        offset = -road.width_m * 0.5 + k * lane_width
        is_center = (num_lanes >= 4) and (not road.oneway) and (k == num_lanes // 2)
        material = "m_line_white_double" if is_center else "m_line_white_discontinue"
        line_specs.append((f"{base_key}_mark_{k}", offset, material, CENTER_LINE_RENDER_PRIORITY))

    emit_edges = (
        False
        if road.bridge
        else ((road.highway in _MAJOR_MARKING_HIGHWAYS) if include_edge_lines is None else include_edge_lines)
    )
    if emit_edges and road.width_m >= (4.5 if road.oneway else 6.0):
        edge_inset = max(_EDGE_LINE_INSET_M, 0.45) if road.bridge else _EDGE_LINE_INSET_M
        edge_offset = max(0.5, road.half_width_m - edge_inset)
        line_specs.append((f"{base_key}_line_left", -edge_offset, "m_line_white", EDGE_LINE_RENDER_PRIORITY))
        line_specs.append((f"{base_key}_line_right", edge_offset, "m_line_white", EDGE_LINE_RENDER_PRIORITY))

    # Avoid double-adding bridge drape Z if points_3d was copied directly from a bridge DecalRoad node array
    z_delta = 0.0 if road.bridge else 0.01
    is_link_road = road.highway.endswith("_link")
    skip_minor = road.highway not in _MINOR_UNCUT_HIGHWAYS
    eff_seg_len = min(max_segment_length_m, MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M) if road.bridge else max_segment_length_m
    eff_bbox_span = min(max_bbox_span_m, MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M) if road.bridge else max_bbox_span_m
    markings: list[dict[str, object]] = []
    for key_prefix, offset, material, priority in line_specs:
        raw_line = np.column_stack(
            (
                clipped_pts[:, 0] + offset * normals[:, 0],
                clipped_pts[:, 1] + offset * normals[:, 1],
                clipped_pts[:, 2] + z_delta,
            )
        )
        clean_line = sanitize_road_nodes(
            raw_line,
            min_spacing_m=0.75,
            reversal_dot=_OFFSET_STRIP_REVERSAL_DOT,
        )
        if clean_line.shape[0] < 2 or _polyline_arc_length_xy(clean_line) < 0.5:
            continue

        is_edge_line = key_prefix.endswith(("_line_left", "_line_right"))
        if carriageway_index is not None or junction_blockers:
            def _is_line_blocked(
                x: float,
                y: float,
                z: float,
                tx: float,
                ty: float,
                _edge: bool = is_edge_line,
            ) -> bool:
                if junction_blockers:
                    for jx, jy, jr in junction_blockers:
                        if (x - jx) * (x - jx) + (y - jy) * (y - jy) < jr * jr:
                            return True
                if carriageway_index is not None:
                    return carriageway_index.is_blocked(
                        x,
                        y,
                        margin_m=crossing_margin_m,
                        tangent=(tx, ty),
                        owner_id=road.osm_id,
                        layer=road.layer,
                        z=z,
                        cut_parallel_inside=(_edge or is_link_road),
                        ignored_ids=ignored_ids,
                        caller_highway=road.highway,
                        skip_minor_crossings=skip_minor,
                        end_cap_m=crossing_margin_m,
                    )
                return False

            piece_runs = cut_polyline_at_crossings(
                clean_line,
                _is_line_blocked,
                min_piece_m=4.5,
            )
        else:
            piece_runs = [clean_line]

        for piece_idx, piece in enumerate(piece_runs):
            line_slices = _split_points_by_span(
                piece,
                eff_seg_len,
                eff_bbox_span,
                min_tail_m=MIN_BRIDGE_SEGMENT_LENGTH_M if road.bridge else 0.0,
                min_tail_nodes=MIN_BRIDGE_NODES if road.bridge else 2,
            )
            for seg_idx, sub_line in enumerate(line_slices):
                clean_sub = finalize_decal_nodes_3d(
                    sub_line,
                    min_spacing_m=0.75,
                    reversal_dot=_OFFSET_STRIP_REVERSAL_DOT,
                    min_nodes=MIN_BRIDGE_NODES if road.bridge else 2,
                    min_arc_len_m=MIN_BRIDGE_SEGMENT_LENGTH_M if road.bridge else 0.75,
                    max_bbox_span_m=MAX_ALLOWED_BBOX_SPAN_M,
                )
                if clean_sub.shape[0] < (MIN_BRIDGE_NODES if road.bridge else 2):
                    continue
                if road.bridge:
                    clean_sub = _simplify_bridge_decal_points(clean_sub)
                line_nodes = [[float(p[0]), float(p[1]), float(p[2]), 0.15] for p in clean_sub]
                if len(piece_runs) == 1 and len(line_slices) == 1:
                    line_key = key_prefix
                elif len(piece_runs) == 1:
                    line_key = f"{key_prefix}_{seg_idx}"
                elif len(line_slices) == 1:
                    line_key = f"{key_prefix}_p{piece_idx}"
                else:
                    line_key = f"{key_prefix}_p{piece_idx}_{seg_idx}"
                line_obj: dict[str, Any] = build_road_object(
                    level_id,
                    key=line_key,
                    nodes=line_nodes,
                    material=material,
                    drivability=0.0,
                    parent=parent,
                    over_objects=bool(road.bridge),
                    gated_road=False,
                    texture_length=_MARKING_TEXTURE_LENGTH,
                    render_priority=priority,
                    break_angle=0.5 if road.bridge else 1.0,
                    distance_fade=(115.0, 35.0),
                    start_end_fade=(0.0, 0.0),
                )
                line_obj["name"] = line_key
                line_obj["detail"] = DECAL_ROAD_DETAIL
                line_obj["startTangent"] = 0
                line_obj["endTangent"] = 0
                line_obj["decalBias"] = BRIDGE_MARKING_DECAL_BIAS if road.bridge else LONGITUDINAL_MARKING_DECAL_BIAS
                line_obj["autoJunction"] = False
                line_obj["autoLanes"] = False
                line_obj["oneWay"] = bool(road.oneway)
                line_obj["improvedSpline"] = False
                markings.append(line_obj)

    return markings


def generate_edge_decals(
    road: Road,
    level_id: str,
    points_3d: np.ndarray,
    *,
    parent_key: str | None = None,
    parent: str = "road_network",
    max_segment_length_m: float = MAX_SEGMENT_LENGTH_M,
    max_bbox_span_m: float = MAX_SEGMENT_BBOX_SPAN_M,
    carriageway_index: CarriagewayIndex | None = None,
    ignored_ids: frozenset[int] | set[int] | None = None,
    margin_m: float = 1.5,
) -> list[dict[str, object]]:
    """Generate feathered asphalt-to-grass shoulder edge decals along ground asphalt roads.

    Omitted on bridges, tunnels, and unpaved roads. ``edge_left`` nodes are
    reversed so the asymmetric grass edge faces outward on both sides, matching
    MapNG's ``EDGE_BLEND`` pattern.
    """
    if not _should_generate_edge_decals(road):
        return []
    if not math.isfinite(road.width_m) or road.width_m <= 0.0:
        return []

    clean_pts = _sanitize_xyz_points(points_3d)
    if clean_pts.shape[0] < 2:
        return []

    from ivanovo2beam.beamng.level import build_road_object

    edge_width = 2.5 if road.highway in _MAJOR_EDGE_HIGHWAYS else 2.0
    overlap = edge_blend_overlap(edge_width)
    lateral = road.half_width_m + edge_width * 0.5 - overlap
    normals = _compute_polyline_normals(clean_pts)
    base_key = parent_key or f"way{road.osm_id}"
    skip_minor = road.highway not in _MINOR_UNCUT_HIGHWAYS

    edges: list[dict[str, object]] = []
    for side_name, sign, reverse_nodes in (("edge_left", -1.0, True), ("edge_right", 1.0, False)):
        raw_strip = np.column_stack(
            (
                clean_pts[:, 0] + sign * lateral * normals[:, 0],
                clean_pts[:, 1] + sign * lateral * normals[:, 1],
                clean_pts[:, 2],
            )
        )
        clean_strip = sanitize_road_nodes(
            raw_strip,
            min_spacing_m=0.25,
            reversal_dot=_OFFSET_STRIP_REVERSAL_DOT,
        )
        if clean_strip.shape[0] < 2 or _polyline_arc_length_xy(clean_strip) < 2.0:
            continue

        if carriageway_index is not None:
            piece_runs = cut_polyline_at_crossings(
                clean_strip,
                lambda x, y, z, tx, ty: carriageway_index.is_blocked(
                    x,
                    y,
                    margin_m=margin_m,
                    tangent=(tx, ty),
                    owner_id=road.osm_id,
                    layer=road.layer,
                    z=z,
                    cut_all_angles=True,
                    ignored_ids=ignored_ids,
                    caller_highway=road.highway,
                    skip_minor_crossings=skip_minor,
                    end_cap_m=margin_m,
                ),
                min_piece_m=6.0,
            )
        else:
            piece_runs = [clean_strip]

        for piece_idx, piece in enumerate(piece_runs):
            oriented = piece[::-1] if reverse_nodes else piece
            strip_slices = _split_points_by_span(oriented, max_segment_length_m, max_bbox_span_m)
            for seg_idx, sub_strip in enumerate(strip_slices):
                edge_min_sp = 1.0 if (sub_strip.shape[0] >= 3 and _polyline_arc_length_xy(sub_strip) >= 4.0) else 0.25
                clean_sub = finalize_decal_nodes_3d(
                    sub_strip,
                    min_spacing_m=edge_min_sp,
                    reversal_dot=_OFFSET_STRIP_REVERSAL_DOT,
                    min_nodes=2,
                    min_arc_len_m=2.0,
                    max_bbox_span_m=MAX_ALLOWED_BBOX_SPAN_M,
                )
                if clean_sub.shape[0] >= 3:
                    clean_sub = _grade_segment_length_ratios(clean_sub)
                    clean_sub = finalize_decal_nodes_3d(
                        clean_sub,
                        min_spacing_m=edge_min_sp,
                        reversal_dot=_OFFSET_STRIP_REVERSAL_DOT,
                        min_nodes=2,
                        min_arc_len_m=2.0,
                        max_bbox_span_m=MAX_ALLOWED_BBOX_SPAN_M,
                    )
                if clean_sub.shape[0] < 2:
                    continue
                slice_len = _polyline_arc_length_xy(clean_sub)
                strip_nodes = [[float(p[0]), float(p[1]), float(p[2]), edge_width] for p in clean_sub]
                if len(piece_runs) == 1 and len(strip_slices) == 1:
                    edge_key = f"{base_key}_{side_name}"
                elif len(piece_runs) == 1:
                    edge_key = f"{base_key}_{side_name}_{seg_idx}"
                elif len(strip_slices) == 1:
                    edge_key = f"{base_key}_{side_name}_p{piece_idx}"
                else:
                    edge_key = f"{base_key}_{side_name}_p{piece_idx}_{seg_idx}"
                edge_obj: dict[str, Any] = build_road_object(
                    level_id,
                    key=edge_key,
                    nodes=strip_nodes,
                    material="m_road_asphalt_edge_grass",
                    drivability=0.0,
                    parent=parent,
                    over_objects=False,
                    gated_road=False,
                    texture_length=_EDGE_GRASS_TEXTURE_LENGTH,
                    render_priority=EDGE_GRASS_RENDER_PRIORITY,
                    break_angle=2.0,
                    distance_fade=(150.0, 45.0),
                    start_end_fade=_clamp_fade_for_length((0.5, 0.5), slice_len),
                )
                edge_obj["name"] = edge_key
                edge_obj["detail"] = DECAL_ROAD_DETAIL
                edge_obj["startTangent"] = 0
                edge_obj["endTangent"] = 0
                edge_obj["decalBias"] = EDGE_GRASS_DECAL_BIAS
                edge_obj["autoJunction"] = False
                edge_obj["autoLanes"] = False
                edge_obj["improvedSpline"] = False
                edges.append(edge_obj)

    return edges


def _should_generate_wear_decals(road: Road) -> bool:
    """Return whether a major ground asphalt carriageway receives subtle tire-wear overlay."""
    if not road.drivable or road.bridge or road.tunnel or _is_unpaved_road(road):
        return False
    if road.highway not in _WEAR_OVERLAY_HIGHWAYS:
        return False
    if not math.isfinite(road.width_m) or road.width_m < 6.0:
        return False
    if road.length_m < 30.0:
        return False
    return road.material_key in {"Asphalt", "Asphalt_worn"} and road.decal_material in {
        "road_asphalt_2lane",
        "AsphaltRoad_variation_two_way",
    }


def generate_wear_decals(
    road: Road,
    level_id: str,
    points_3d: np.ndarray,
    *,
    is_start_junction: bool = False,
    is_end_junction: bool = False,
    clip_distance_m: float = _WEAR_OVERLAY_JUNCTION_CLIP_M,
    start_clip_override_m: float | None = None,
    end_clip_override_m: float | None = None,
    parent_key: str | None = None,
    parent: str = "road_network",
    max_segment_length_m: float = MAX_SEGMENT_LENGTH_M,
    max_bbox_span_m: float = MAX_SEGMENT_BBOX_SPAN_M,
    carriageway_index: CarriagewayIndex | None = None,
    ignored_ids: frozenset[int] | set[int] | None = None,
    junction_blockers: Sequence[tuple[float, float, float]] | None = None,
    margin_m: float = 6.0,
) -> list[dict[str, object]]:
    """Generate a subtle BeamNG-native tire-track wear overlay on major asphalt roads.

    Uses the verified stock BeamNG ``m_asphalt_trackwear`` material (globally
    shipped in ``art_shapes.zip``) at ``renderPriority=8``, ``decalBias=0.029``,
    ``distanceFade=(120, 35)``, and ``startEndFade=(12, 12)`` (clamped to <= 40%
    of arc length), clipped >= 10 m clear of junctions so arterial carriageways
    gain natural surface variation without sharp brightness seams or Z-fighting.
    """
    if not _should_generate_wear_decals(road):
        return []

    clean_pts = _sanitize_xyz_points(points_3d)
    total_len = _polyline_arc_length_xy(clean_pts)
    if clean_pts.shape[0] < 2 or total_len < _WEAR_OVERLAY_MIN_LENGTH_M:
        return []

    eff_clip = max(float(clip_distance_m), _WEAR_OVERLAY_JUNCTION_CLIP_M)
    start_clip = (
        max(eff_clip, float(start_clip_override_m) if start_clip_override_m is not None else 0.0)
        if is_start_junction
        else 0.0
    )
    end_clip = (
        max(eff_clip, float(end_clip_override_m) if end_clip_override_m is not None else 0.0)
        if is_end_junction
        else 0.0
    )
    if start_clip > 0.0 or end_clip > 0.0:
        if total_len - start_clip - end_clip < _WEAR_OVERLAY_MIN_LENGTH_M:
            return []
        clean_pts = _clip_polyline_endpoints(
            clean_pts,
            start_clip_m=start_clip,
            end_clip_from_start_m=total_len - end_clip,
        )
        if clean_pts.shape[0] < 2 or _polyline_arc_length_xy(clean_pts) < _WEAR_OVERLAY_MIN_LENGTH_M:
            return []

    from ivanovo2beam.beamng.level import build_road_object

    wear_width = max(2.5, min(float(road.width_m) * 0.78, float(road.width_m) - 0.8))
    base_key = parent_key or f"way{road.osm_id}"
    skip_minor = road.highway not in _MINOR_UNCUT_HIGHWAYS

    if carriageway_index is not None or junction_blockers:
        def _is_wear_blocked(x: float, y: float, z: float, tx: float, ty: float) -> bool:
            if junction_blockers:
                for jx, jy, jr in junction_blockers:
                    eff_r = max(float(jr), eff_clip)
                    if (x - jx) * (x - jx) + (y - jy) * (y - jy) < eff_r * eff_r:
                        return True
            if carriageway_index is not None:
                return carriageway_index.is_blocked(
                    x,
                    y,
                    margin_m=margin_m,
                    tangent=(tx, ty),
                    owner_id=road.osm_id,
                    layer=road.layer,
                    z=z,
                    cut_parallel_inside=False,
                    ignored_ids=ignored_ids,
                    caller_highway=road.highway,
                    skip_minor_crossings=skip_minor,
                    end_cap_m=margin_m,
                )
            return False

        piece_runs = cut_polyline_at_crossings(
            clean_pts,
            _is_wear_blocked,
            sample_step_m=1.0,
            min_piece_m=_WEAR_OVERLAY_MIN_LENGTH_M,
        )
    else:
        piece_runs = [clean_pts]

    overlays: list[dict[str, object]] = []
    for piece_idx, piece in enumerate(piece_runs):
        wear_slices = _split_points_by_span(piece, max_segment_length_m, max_bbox_span_m)
        for seg_idx, sub_wear in enumerate(wear_slices):
            clean_sub = finalize_decal_nodes_3d(
                sub_wear,
                min_spacing_m=_GROUND_ROAD_MIN_SPACING_M,
                reversal_dot=_GROUND_ROAD_REVERSAL_DOT,
                min_nodes=2,
                min_arc_len_m=_WEAR_OVERLAY_MIN_LENGTH_M,
                max_bbox_span_m=MAX_ALLOWED_BBOX_SPAN_M,
            )
            if clean_sub.shape[0] < 2:
                continue
            slice_len = _polyline_arc_length_xy(clean_sub)
            wear_nodes = [[float(p[0]), float(p[1]), float(p[2]), wear_width] for p in clean_sub]
            if len(piece_runs) == 1 and len(wear_slices) == 1:
                wear_key = f"{base_key}_wear"
            elif len(piece_runs) == 1:
                wear_key = f"{base_key}_wear_{seg_idx}"
            elif len(wear_slices) == 1:
                wear_key = f"{base_key}_wear_p{piece_idx}"
            else:
                wear_key = f"{base_key}_wear_p{piece_idx}_{seg_idx}"
            wear_obj: dict[str, Any] = build_road_object(
                level_id,
                key=wear_key,
                nodes=wear_nodes,
                material=WEAR_OVERLAY_MATERIAL,
                drivability=0.0,
                parent=parent,
                over_objects=False,
                gated_road=False,
                texture_length=_WEAR_OVERLAY_TEXTURE_LENGTH,
                render_priority=WEAR_OVERLAY_RENDER_PRIORITY,
                break_angle=1.5,
                distance_fade=_WEAR_OVERLAY_DISTANCE_FADE,
                start_end_fade=_clamp_fade_for_length(_WEAR_OVERLAY_START_END_FADE, slice_len),
            )
            wear_obj["name"] = wear_key
            wear_obj["detail"] = DECAL_ROAD_DETAIL
            wear_obj["startTangent"] = 0
            wear_obj["endTangent"] = 0
            wear_obj["decalBias"] = WEAR_OVERLAY_DECAL_BIAS
            wear_obj["autoJunction"] = False
            wear_obj["autoLanes"] = False
            wear_obj["improvedSpline"] = False
            overlays.append(wear_obj)

    return overlays


# ---------------------------------------------------------------------------
# Pure road-profile & junction Z synchronization helpers (for terrain/builder)
# ---------------------------------------------------------------------------


def _resample_xy_uniform(points: np.ndarray, step_m: float) -> np.ndarray:
    """Resample a 2D polyline at uniform arc-length intervals ``<= step_m``."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 2 or step_m <= 0.0:
        return pts[:, :2].copy()
    deltas = np.diff(pts[:, :2], axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    total_len = float(seg_lens.sum())
    if total_len <= 1e-6:
        return pts[:2, :2].copy()
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    n_samples = max(2, math.ceil(total_len / step_m) + 1)
    targets = np.linspace(0.0, total_len, n_samples)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    return np.column_stack((xs, ys))


def sample_road_profile_points(
    points: np.ndarray,
    elevation_sampler: Callable[[np.ndarray], np.ndarray],
    *,
    sample_step_m: float = 5.0,
    smooth_window_m: float = 20.0,
    smooth_passes: int = 2,
    max_grade: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample, smooth, and grade-limit a longitudinal road profile.

    Pure helper usable from terrain corridor grading without coupling to DEM I/O.

    Args:
        points: ``(n, 2)`` world-space road centreline in metres.
        elevation_sampler: Callable mapping ``(m, 2)`` XY coordinates to ``(m,)``
            elevations in metres.
        sample_step_m: Resampling interval along the polyline.
        smooth_window_m: Moving-average smoothing window in metres.
        smooth_passes: Number of boxcar smoothing passes.
        max_grade: Maximum longitudinal grade clamp (rise / run).

    Returns:
        ``(resampled_xy, smooth_profile_z)`` arrays.
    """
    resampled = _resample_xy_uniform(points, sample_step_m)
    raw = np.asarray(elevation_sampler(resampled), dtype=np.float64)
    if raw.shape[0] != resampled.shape[0]:
        raise ValueError(f"elevation_sampler returned {raw.shape[0]} heights for {resampled.shape[0]} points")

    if not np.all(np.isfinite(raw)):
        finite = np.isfinite(raw)
        if not finite.any():
            raise ValueError("elevation_sampler returned no finite elevations along road centreline")
        idx = np.arange(raw.size)
        raw = np.interp(idx, idx[finite], raw[finite])

    z = raw.copy()
    deltas = np.diff(resampled, axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1]) if resampled.shape[0] >= 2 else np.empty(0, dtype=np.float64)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens))) if seg_lens.size else np.zeros(z.size, dtype=np.float64)

    half_win = max(0.0, smooth_window_m * 0.5)
    for _ in range(max(0, smooth_passes)):
        if z.size < 3 or half_win <= 0.0:
            break
        nxt = np.empty_like(z)
        for i in range(z.size):
            d_i = float(cum[i])
            mask = np.abs(cum - d_i) <= half_win
            nxt[i] = float(np.mean(z[mask])) if mask.any() else float(z[i])
        z = nxt

    if max_grade > 0.0 and z.size >= 2:
        for i in range(1, z.size):
            limit = max_grade * float(seg_lens[i - 1])
            z[i] = min(max(z[i], z[i - 1] - limit), z[i - 1] + limit)
        for i in range(z.size - 2, -1, -1):
            limit = max_grade * float(seg_lens[i])
            z[i] = min(max(z[i], z[i + 1] - limit), z[i + 1] + limit)

    return resampled, z


def _junction_key_xy(pt: np.ndarray, snap_tol_m: float) -> tuple[int, int]:
    return (round(float(pt[0]) / snap_tol_m), round(float(pt[1]) / snap_tol_m))


def pin_junction_elevations(
    corridors: Sequence[Any],
    *,
    ramp_m: float = 40.0,
    snap_tol_m: float = 0.5,
    through_cos: float = -0.7,
    arm_dir_m: float = 8.0,
) -> dict[str, int]:
    """Synchronize shared intersection elevations and seat side roads into through roads.

    Adapted from MapNG ``roadSmoother.js`` (MIT License, Copyright (c) 2026
    Nikki Luzader). Operates in place on ``corridor.surface_z`` for every
    graded corridor with finite elevations.

    Args:
        corridors: Sequence of road corridors exposing ``.points``,
            ``.surface_z``, ``.priority``, ``.half_width_m``, and ``.grade_terrain``.
        ramp_m: Distance along each arm over which junction offsets taper out.
        snap_tol_m: Spatial tolerance in metres for matching shared junction nodes.
        through_cos: Cosine threshold (default ``-0.7``) identifying two opposite
            arms as one continuous through road at a junction.
        arm_dir_m: Lookahead length in metres for estimating arm direction.

    Returns:
        Summary counts ``{"junctions_pinned", "arms_adjusted", "side_arms_seated"}``.
    """
    active: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    for idx, c in enumerate(corridors):
        if not getattr(c, "grade_terrain", True):
            continue
        sz = getattr(c, "surface_z", None)
        pts = getattr(c, "points", None)
        if sz is None or pts is None:
            continue
        pts_arr = np.asarray(pts, dtype=np.float64)
        sz_arr = np.asarray(sz, dtype=np.float64).copy()
        if pts_arr.ndim != 2 or pts_arr.shape[0] < 2 or sz_arr.shape[0] != pts_arr.shape[0]:
            continue
        if not np.all(np.isfinite(sz_arr)):
            continue
        deltas = np.diff(pts_arr[:, :2], axis=0)
        cum = np.concatenate(([0.0], np.cumsum(np.hypot(deltas[:, 0], deltas[:, 1]))))
        priority = float(getattr(c, "priority", 1.0) or 1.0)
        half_w = float(getattr(c, "half_width_m", 4.0) or 4.0)
        active.append((idx, pts_arr, sz_arr, cum, priority, half_w))

    if not active:
        return {"junctions_pinned": 0, "arms_adjusted": 0, "side_arms_seated": 0}

    # Index endpoint arrivals and interior T-junction anchors
    end_agg: dict[tuple[int, int], list[tuple[int, bool, float, float]]] = {}
    interior_anchors: dict[tuple[int, int], tuple[float, float]] = {}
    for a_i, (_, pts_arr, sz_arr, _, prio, _) in enumerate(active):
        k0 = _junction_key_xy(pts_arr[0], snap_tol_m)
        k1 = _junction_key_xy(pts_arr[-1], snap_tol_m)
        end_agg.setdefault(k0, []).append((a_i, False, float(sz_arr[0]), prio))
        end_agg.setdefault(k1, []).append((a_i, True, float(sz_arr[-1]), prio))
        for vi in range(1, pts_arr.shape[0] - 1):
            kv = _junction_key_xy(pts_arr[vi], snap_tol_m)
            prev = interior_anchors.get(kv)
            if prev is None or prio > prev[1]:
                interior_anchors[kv] = (float(sz_arr[vi]), prio)

    consensus: dict[tuple[int, int], float] = {}
    for key, entries in end_agg.items():
        anchor = interior_anchors.get(key)
        if len(entries) < 2 and anchor is None:
            continue
        if anchor is not None:
            # Through road interior vertex anchors T-junction arms cleanly
            w_sum = anchor[1]
            wz_sum = anchor[0] * anchor[1]
            for _, _, z_val, prio in entries:
                w = max(0.25, prio * 0.25)
                w_sum += w
                wz_sum += z_val * w
            consensus[key] = wz_sum / w_sum
        else:
            w_sum = sum(max(1.0, e[3]) for e in entries)
            wz_sum = sum(e[2] * max(1.0, e[3]) for e in entries)
            consensus[key] = wz_sum / w_sum

    arms_adjusted = 0
    for _, pts_arr, sz_arr, cum, _, _ in active:
        total = float(cum[-1])
        eff_ramp = min(ramp_m, total * 0.5)
        if eff_ramp <= 0.0:
            continue
        for at_end in (False, True):
            key = _junction_key_xy(pts_arr[-1] if at_end else pts_arr[0], snap_tol_m)
            target_z = consensus.get(key)
            if target_z is None:
                continue
            z_end = float(sz_arr[-1] if at_end else sz_arr[0])
            delta = target_z - z_end
            if abs(delta) < 1e-9:
                continue
            arms_adjusted += 1
            if not at_end:
                for i in range(sz_arr.size):
                    f = 1.0 - float(cum[i]) / eff_ramp
                    if f <= 0.0:
                        break
                    s = f * f * (3.0 - 2.0 * f)
                    sz_arr[i] += delta * s
            else:
                for i in range(sz_arr.size - 1, -1, -1):
                    f = 1.0 - float(total - cum[i]) / eff_ramp
                    if f <= 0.0:
                        break
                    s = f * f * (3.0 - 2.0 * f)
                    sz_arr[i] += delta * s

    # Step 2: seat side arms onto through-road decks at 3+ way junctions
    arms_by_key: dict[tuple[int, int], list[tuple[int, bool, float, float]]] = {}
    for a_i, (_, pts_arr, _, cum, _, _) in enumerate(active):
        k0 = _junction_key_xy(pts_arr[0], snap_tol_m)
        k1 = _junction_key_xy(pts_arr[-1], snap_tol_m)
        if k0 == k1:
            continue
        for at_end, key in ((False, k0), (True, k1)):
            n_pts = pts_arr.shape[0]
            i0 = n_pts - 1 if at_end else 0
            step = -1 if at_end else 1
            i = i0
            while 0 <= i + step < n_pts and abs(float(cum[i] - cum[i0])) < arm_dir_m:
                i += step
            dx = float(pts_arr[i, 0] - pts_arr[i0, 0])
            dy = float(pts_arr[i, 1] - pts_arr[i0, 1])
            length = math.hypot(dx, dy)
            if length <= 1e-9:
                continue
            arms_by_key.setdefault(key, []).append((a_i, at_end, dx / length, dy / length))

    side_arms_seated = 0
    for arm_list in arms_by_key.values():
        if len(arm_list) < 3:
            continue
        through_indices: set[int] = set()
        for a in range(len(arm_list)):
            for b in range(a + 1, len(arm_list)):
                if arm_list[a][2] * arm_list[b][2] + arm_list[a][3] * arm_list[b][3] <= through_cos:
                    through_indices.add(a)
                    through_indices.add(b)
        if not through_indices or len(through_indices) == len(arm_list):
            continue
        mains = [arm_list[i] for i in through_indices]

        def through_surface_at(x: float, y: float, mains_list: list[tuple[int, bool, float, float]] = mains) -> tuple[float, float, float] | None:
            best: tuple[float, float, float] | None = None
            for m_idx, m_end, _, _ in mains_list:
                _, m_pts, m_sz, m_cum, _, m_hw = active[m_idx]
                m_n = m_pts.shape[0]
                mi0 = m_n - 1 if m_end else 0
                m_step = -1 if m_end else 1
                mi = mi0
                while 0 <= mi + m_step < m_n and abs(float(m_cum[mi] - m_cum[mi0])) < 80.0:
                    ax, ay = float(m_pts[mi, 0]), float(m_pts[mi, 1])
                    bx, by = float(m_pts[mi + m_step, 0]), float(m_pts[mi + m_step, 1])
                    za, zb = float(m_sz[mi]), float(m_sz[mi + m_step])
                    dx, dy = bx - ax, by - ay
                    len2 = dx * dx + dy * dy
                    t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / len2)) if len2 > 0.0 else 0.0
                    dist = math.hypot(ax + t * dx - x, ay + t * dy - y)
                    if best is None or dist < best[0]:
                        best = (dist, za + t * (zb - za), m_hw)
                    mi += m_step
            return best

        for arm_pos, (a_i, at_end, adx, ady) in enumerate(arm_list):
            if arm_pos in through_indices:
                continue
            if any(adx * m[2] + ady * m[3] >= 0.85 for m in mains):
                continue
            _, pts_arr, sz_arr, cum, _, _ = active[a_i]
            n_pts = pts_arr.shape[0]
            i0 = n_pts - 1 if at_end else 0
            step = -1 if at_end else 1
            total = float(cum[-1])
            edge_idx = -1
            z_edge = 0.0
            i = i0 + step
            while 0 <= i < n_pts and abs(float(cum[i] - cum[i0])) <= total * 0.5:
                surf = through_surface_at(float(pts_arr[i, 0]), float(pts_arr[i, 1]))
                if surf is None:
                    break
                if surf[0] >= surf[2]:
                    edge_idx = i
                    z_edge = surf[1]
                    break
                i += step
            if edge_idx < 0:
                continue
            reach = abs(float(cum[edge_idx] - cum[i0]))
            delta = z_edge - float(sz_arr[edge_idx])
            eff_ramp = min(ramp_m, total * 0.5 - reach)
            k = edge_idx
            while 0 <= k < n_pts:
                from_edge = abs(float(cum[k] - cum[i0])) - reach
                f = (1.0 - from_edge / eff_ramp) if eff_ramp > 0.0 else (1.0 if k == edge_idx else 0.0)
                if f <= 0.0:
                    break
                s = f * f * (3.0 - 2.0 * f)
                sz_arr[k] += delta * s
                k += step
            k = i0 + step
            while k != edge_idx:
                surf = through_surface_at(float(pts_arr[k, 0]), float(pts_arr[k, 1]))
                if surf is not None:
                    sz_arr[k] = surf[1]
                k += step
            side_arms_seated += 1

    # Write synchronized elevation arrays back to corridors
    for orig_idx, _, sz_arr, _, _, _ in active:
        corridors[orig_idx].surface_z = sz_arr

    return {
        "junctions_pinned": len(consensus),
        "arms_adjusted": arms_adjusted,
        "side_arms_seated": side_arms_seated,
    }


def _densify_with_z(
    points: np.ndarray,
    z: np.ndarray,
    max_spacing_m: float,
) -> np.ndarray:
    """Densify a polyline and linearly interpolate elevations alongside it.

    Args:
        points: ``(n, 2)`` polyline in world metres.
        z: ``(n,)`` elevations matching ``points``.
        max_spacing_m: Maximum segment length in metres.

    Returns:
        ``(m, 3)`` array of ``[x, y, z]``.
    """
    if points.shape[0] < 2:
        return np.column_stack((points, z))
    deltas = np.diff(points, axis=0)
    lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    out: list[tuple[float, float, float]] = [(float(points[0, 0]), float(points[0, 1]), float(z[0]))]
    for i, length in enumerate(lengths):
        ax, ay = float(points[i, 0]), float(points[i, 1])
        bx, by = float(points[i + 1, 0]), float(points[i + 1, 1])
        az, bz = float(z[i]), float(z[i + 1])
        if length <= max_spacing_m or length <= 0:
            out.append((bx, by, bz))
            continue
        steps = max(2, math.ceil(length / max_spacing_m))
        for step in range(1, steps + 1):
            t = step / steps
            out.append((ax + (bx - ax) * t, ay + (by - ay) * t, az + (bz - az) * t))
    return np.asarray(out, dtype=np.float64)


def sample_points_z(points: np.ndarray, build: object) -> np.ndarray:
    """Sample built terrain elevations at arbitrary ``(n, 2)`` world XY points."""
    elevations = build.elevations  # type: ignore[attr-defined]
    origin_x = build.origin_x  # type: ignore[attr-defined]
    origin_y = build.origin_y  # type: ignore[attr-defined]
    cell = build.cell_size_m  # type: ignore[attr-defined]
    rows, cols = elevations.shape[:2]

    if points.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if rows < 2 or cols < 2:
        fill = float(elevations[0, 0]) if elevations.size else 0.0
        return np.full(points.shape[0], fill, dtype=np.float64)

    gx = (points[:, 0] - origin_x) / cell
    gy = (points[:, 1] - origin_y) / cell

    c0 = np.clip(np.floor(gx).astype(np.int64), 0, cols - 2)
    r0 = np.clip(np.floor(gy).astype(np.int64), 0, rows - 2)
    c1 = c0 + 1
    r1 = r0 + 1

    tx = np.clip(gx - c0, 0.0, 1.0)
    ty = np.clip(gy - r0, 0.0, 1.0)

    z00 = elevations[r0, c0]
    z01 = elevations[r0, c1]
    z10 = elevations[r1, c0]
    z11 = elevations[r1, c1]

    z0 = z00 * (1.0 - tx) + z01 * tx
    z1 = z10 * (1.0 - tx) + z11 * tx
    return z0 * (1.0 - ty) + z1 * ty


def sample_surface_z(road: Road, build: object) -> np.ndarray:
    """Sample the built terrain along a road's centreline.

    DecalRoad nodes must lie on the graded surface, otherwise the ribbon
    visibly floats over dips or disappears into crests.

    Args:
        road: The road whose centreline to sample.
        build: A :class:`~ivanovo2beam.terrain.builder.TerrainBuild`.

    Returns:
        ``(n,)`` elevations in metres, one per centreline vertex.
    """
    return sample_points_z(road.points, build)


def _decal_owner_osm_id(name: str) -> int | None:
    if not name.startswith("way"):
        return None
    head = name[3:].split("_", 1)[0]
    try:
        return int(head)
    except ValueError:
        return None


def _is_mergeable_ground_decal(obj: dict[str, Any]) -> str | None:
    if obj.get("class") != "DecalRoad" or bool(obj.get("overObjects")):
        return None
    name = str(obj.get("name") or "")
    if "_arrow_" in name or "_bus_a_" in name or name.startswith("gost_"):
        return None
    nodes = obj.get("nodes")
    if not isinstance(nodes, list) or len(nodes) < 2:
        return None
    if "_edge_" in name:
        return "edge"
    if "_wear" in name:
        return "wear"
    if "_mark_" in name or "_line_" in name:
        return "mark"
    return None


def _merge_contiguous_decals(
    decals: list[dict[str, Any]],
    *,
    three_way_pts: Sequence[tuple[float, float]] = (),
    same_owner_only: bool = False,
    max_gap_m: float = 0.65,
    min_tangent_dot: float = 0.65,
    max_length_m: float = MAX_SEGMENT_LENGTH_M,
    max_bbox_span_m: float = MAX_SEGMENT_BBOX_SPAN_M,
) -> list[dict[str, Any]]:
    """Merge contiguous ground marking or edge DecalRoads sharing attributes and heading."""
    if len(decals) < 2:
        return decals

    passthrough: list[dict[str, Any]] = []
    chains: list[dict[str, Any]] = []
    sigs: list[tuple[Any, ...]] = []
    owners: list[int | None] = []

    for obj in decals:
        kind = _is_mergeable_ground_decal(obj)
        if kind is None:
            passthrough.append(obj)
            continue
        nodes = obj["nodes"]
        w0 = round(float(nodes[0][3]), 3)
        if any(abs(float(n[3]) - w0) > 0.02 for n in nodes):
            passthrough.append(obj)
            continue
        sig = (
            kind,
            str(obj.get("material") or ""),
            w0,
            round(float(obj.get("textureLength", 0.0)), 3),
            int(obj.get("renderPriority", 0)),
            bool(obj.get("oneWay", False)),
            bool(obj.get("improvedSpline", True)),
            round(float(obj.get("decalBias", 0.0)), 5),
        )
        chains.append(dict(obj))
        sigs.append(sig)
        owners.append(_decal_owner_osm_id(str(obj.get("name") or "")))

    if len(chains) < 2:
        return decals

    cell_m = 2.0
    start_grid: dict[tuple[tuple[Any, ...], int, int], list[int]] = {}
    for idx, ch in enumerate(chains):
        s_pt = ch["nodes"][0]
        key = (sigs[idx], math.floor(float(s_pt[0]) / cell_m), math.floor(float(s_pt[1]) / cell_m))
        start_grid.setdefault(key, []).append(idx)

    alive = [True] * len(chains)

    def _near_three_way(x: float, y: float) -> bool:
        for jx, jy in three_way_pts:
            if (x - jx) * (x - jx) + (y - jy) * (y - jy) <= 100.0:
                return True
        return False

    for i in range(len(chains)):
        if not alive[i]:
            continue
        while True:
            nodes_a = chains[i]["nodes"]
            ax1, ay1, az1, w_val = (
                float(nodes_a[-1][0]),
                float(nodes_a[-1][1]),
                float(nodes_a[-1][2]),
                float(nodes_a[0][3]),
            )
            ax0, ay0 = float(nodes_a[-2][0]), float(nodes_a[-2][1])
            da_x, da_y = ax1 - ax0, ay1 - ay0
            da_len = math.hypot(da_x, da_y)
            if da_len < 1e-6:
                break
            ta_x, ta_y = da_x / da_len, da_y / da_len
            sig = sigs[i]
            cx = math.floor(ax1 / cell_m)
            cy = math.floor(ay1 / cell_m)

            best_j = -1
            best_gap = max_gap_m + 1.0
            for gx in (cx - 1, cx, cx + 1):
                for gy in (cy - 1, cy, cy + 1):
                    for j in start_grid.get((sig, gx, gy), ()):
                        if j == i or not alive[j]:
                            continue
                        if owners[i] != owners[j]:
                            if same_owner_only:
                                continue
                            if _near_three_way(ax1, ay1):
                                continue
                        nodes_b = chains[j]["nodes"]
                        bx0, by0, bz0 = float(nodes_b[0][0]), float(nodes_b[0][1]), float(nodes_b[0][2])
                        gap = math.hypot(bx0 - ax1, by0 - ay1)
                        if gap > max_gap_m or abs(bz0 - az1) > 0.25 or gap >= best_gap:
                            continue
                        bx1, by1 = float(nodes_b[1][0]), float(nodes_b[1][1])
                        db_x, db_y = bx1 - bx0, by1 - by0
                        db_len = math.hypot(db_x, db_y)
                        if db_len < 1e-6:
                            continue
                        tb_x, tb_y = db_x / db_len, db_y / db_len
                        if ta_x * tb_x + ta_y * tb_y < min_tangent_dot:
                            continue
                        best_j = j
                        best_gap = gap

            if best_j < 0:
                break

            nodes_b = chains[best_j]["nodes"]
            arr_a = np.asarray(nodes_a, dtype=np.float64)[:, :3]
            arr_b = np.asarray(nodes_b, dtype=np.float64)[:, :3]
            if best_gap <= 0.25:
                comb = np.vstack((arr_a, arr_b[1:]))
            else:
                comb = np.vstack((arr_a, arr_b))
            comb = sanitize_road_nodes(comb, min_spacing_m=0.15, reversal_dot=_OFFSET_STRIP_REVERSAL_DOT)
            if comb.shape[0] < 2:
                break
            if comb.shape[0] >= 4:
                comb = _simplify_3d_z_aware(comb, tol_xy=0.05, tol_z=0.015, max_seg_m=250.0)
            comb = finalize_decal_nodes_3d(
                comb,
                min_spacing_m=0.15,
                reversal_dot=_OFFSET_STRIP_REVERSAL_DOT,
                min_nodes=2,
                min_arc_len_m=0.5,
                max_bbox_span_m=max_bbox_span_m,
            )
            if comb.shape[0] < 2:
                break
            if _polyline_arc_length_xy(comb) > max_length_m:
                break
            max_dist = float(np.hypot(comb[:, 0] - comb[0, 0], comb[:, 1] - comb[0, 1]).max())
            if max_dist > max_bbox_span_m:
                break

            merged_nodes = [[float(p[0]), float(p[1]), float(p[2]), w_val] for p in comb]
            chains[i]["nodes"] = merged_nodes
            chains[i]["position"] = merged_nodes[0][:3]
            if sig[0] == "edge":
                arc_len = _polyline_arc_length_xy(comb)
                chains[i]["startEndFade"] = list(_clamp_fade_for_length((0.5, 0.5), arc_len))
                chains[i]["improvedSpline"] = False
            elif sig[0] == "wear":
                arc_len = _polyline_arc_length_xy(comb)
                chains[i]["startEndFade"] = list(_clamp_fade_for_length(_WEAR_OVERLAY_START_END_FADE, arc_len))
                chains[i]["improvedSpline"] = False
            elif _needs_linear_spline(comb):
                chains[i]["improvedSpline"] = False
            alive[best_j] = False

    merged_out = [ch for idx, ch in enumerate(chains) if alive[idx]]
    return [*merged_out, *passthrough]


def add_network_to_scene(
    tree: SceneTree,
    roads: Sequence[Road],
    build: object,
    *,
    group_path: Sequence[str] = ("level_objects", "road_network"),
    max_node_spacing_m: float = MAX_DECAL_NODE_SPACING_M,
    level_dir: Path | None = None,
    osm_data: object | None = None,
    projection: object | None = None,
    include_props: bool = True,
    network_ir: RoadNetworkIR | None = None,
    include_wear: bool = True,
) -> dict[str, int]:
    """Add every road in a network to a level scene as layered DecalRoads.

    Exports base surfaces (with ``0 m`` fade at junctions/internal splits and
    ``2 m`` fade at true dead-ends), roadside grass-edge transition decals on
    ground asphalt roads, and crossing-cut lane/edge markings. When
    ``network_ir`` (or ``osm_data`` + ``projection``) is provided, consumes
    ``RoadNetworkIR`` for full GOST R 51256 / 52289 longitudinal, stop/yield,
    crosswalk, island, arrow, and bus-lane markings.

    Args:
        tree: Scene to populate.
        roads: Roads to export.
        build: The built terrain, used to place decals on the graded surface.
        group_path: Group that should own the road objects.
        max_node_spacing_m: Maximum spacing between decal nodes.
        level_dir: Optional level directory for props/materials.
        osm_data: Optional OSM extract used for props and IR inference.
        projection: Optional metric projection paired with ``osm_data``.
        include_props: Whether to emit roadside props in the same call.
        network_ir: Optional pre-built :class:`RoadNetworkIR`.

    Returns:
        Counts of exported, skipped and total nodes.
    """
    exported = 0
    skipped = 0
    nodes = 0

    # Build vertex connection map (including interior vertices for T-junctions,
    # deduplicating per road so closed loops do not self-flag as junctions) plus
    # endpoint tangents to identify collinear continuations & bridge portals.
    vertex_counts: dict[tuple[int, int], int] = {}
    endpoint_arms: dict[tuple[int, int], list[tuple[int, bool, float, float, bool]]] = {}
    for r in roads:
        if r.drivable and not r.tunnel and r.points.shape[0] >= 2:
            seen_verts: set[tuple[int, int]] = set()
            for pt in r.points:
                if math.isfinite(float(pt[0])) and math.isfinite(float(pt[1])):
                    seen_verts.add((round(float(pt[0] * 2)), round(float(pt[1] * 2))))
            for v in seen_verts:
                vertex_counts[v] = vertex_counts.get(v, 0) + 1
            for at_end in (False, True):
                p_end = r.points[-1] if at_end else r.points[0]
                p_in = r.points[-2] if at_end else r.points[1]
                if not (
                    math.isfinite(float(p_end[0]))
                    and math.isfinite(float(p_end[1]))
                    and math.isfinite(float(p_in[0]))
                    and math.isfinite(float(p_in[1]))
                ):
                    continue
                dx = float(p_in[0] - p_end[0])
                dy = float(p_in[1] - p_end[1])
                length = math.hypot(dx, dy)
                if length <= 1e-6:
                    continue
                key = (round(float(p_end[0] * 2)), round(float(p_end[1] * 2)))
                endpoint_arms.setdefault(key, []).append(
                    (r.osm_id, at_end, dx / length, dy / length, bool(r.bridge))
                )

    through_partners: dict[int, set[int]] = {}
    edge_partners: dict[int, set[int]] = {}
    continuous_ends: set[tuple[int, bool]] = set()
    road_prio_by_id = {r.osm_id: surface_render_priority_for(r) for r in roads}
    for key, arms in endpoint_arms.items():
        if len(arms) < 2:
            continue
        if len(arms) == 2 and vertex_counts.get(key, 0) == 2:
            (id_a, end_a, dxa, dya, br_a), (id_b, end_b, dxb, dyb, br_b) = arms
            if id_a != id_b and dxa * dxb + dya * dyb <= -0.7:
                through_partners.setdefault(id_a, set()).add(id_b)
                through_partners.setdefault(id_b, set()).add(id_a)
                edge_partners.setdefault(id_a, set()).add(id_b)
                edge_partners.setdefault(id_b, set()).add(id_a)
                continuous_ends.add((id_a, end_a))
                continuous_ends.add((id_b, end_b))
            continue

        # At 3+ way forks/intersections, only link the single best collinear through-pair
        # (preferring matching road tier) so diverging ramps/branches still cut edge decals
        # and side edge lines cleanly.
        best_pair: tuple[float, int, int, bool, bool, bool, bool, float] | None = None
        for i in range(len(arms)):
            id_a, end_a, dxa, dya, br_a = arms[i]
            pa = road_prio_by_id.get(id_a, _DEFAULT_SURFACE_RENDER_PRIORITY)
            for j in range(i + 1, len(arms)):
                id_b, end_b, dxb, dyb, br_b = arms[j]
                if id_a == id_b:
                    continue
                dot = dxa * dxb + dya * dyb
                if dot > -0.7:
                    continue
                pb = road_prio_by_id.get(id_b, _DEFAULT_SURFACE_RENDER_PRIORITY)
                score = abs(pa - pb) * 2.0 + (dot + 1.0)
                if best_pair is None or score < best_pair[0]:
                    best_pair = (score, id_a, id_b, end_a, end_b, br_a, br_b, dot)
        if best_pair is not None:
            _, id_a, id_b, end_a, end_b, br_a, br_b, dot = best_pair
            through_partners.setdefault(id_a, set()).add(id_b)
            through_partners.setdefault(id_b, set()).add(id_a)
            if dot <= -0.92 and abs(road_prio_by_id.get(id_a, 99) - road_prio_by_id.get(id_b, 99)) <= 1:
                edge_partners.setdefault(id_a, set()).add(id_b)
                edge_partners.setdefault(id_b, set()).add(id_a)
            if br_a != br_b:
                continuous_ends.add((id_a, end_a))
                continuous_ends.add((id_b, end_b))

    parent_name = group_path[-1] if group_path else "road_network"
    terrain_arg: object | None = build if hasattr(build, "elevations") else None

    exported_bases: list[tuple[Road, list[dict[str, object]], bool, bool]] = []
    points_by_osm_id: dict[int, list[np.ndarray]] = {}
    raw_index = build_carriageway_index(roads)
    minor_stub_highways = frozenset({"service", "track", "path", "living_street"})

    def _is_junction_endpoint(pt: np.ndarray, road: Road) -> bool:
        if not (math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))):
            return False
        key = (round(float(pt[0] * 2)), round(float(pt[1] * 2)))
        if vertex_counts.get(key, 0) > 1:
            return True
        return raw_index.is_blocked(
            float(pt[0]),
            float(pt[1]),
            margin_m=1.0,
            tangent=(0.0, 0.0),
            owner_id=road.osm_id,
            layer=road.layer,
            cut_parallel_inside=True,
        )

    active_ir: RoadNetworkIR | None = network_ir
    if (
        active_ir is None
        and osm_data is not None
        and projection is not None
        and hasattr(osm_data, "ways")
        and hasattr(projection, "geo_to_world_array")
    ):
        from ivanovo2beam.roads.semantics import build_road_network_ir

        elev_fn = (lambda xy: sample_points_z(xy, terrain_arg)) if terrain_arg is not None else None
        active_ir = build_road_network_ir(
            osm_data,  # type: ignore[arg-type]
            projection,  # type: ignore[arg-type]
            roads=roads,
            elevation_sampler=elev_fn,
        )

    pending_bases: list[tuple[Road, list[dict[str, object]], bool, bool]] = []
    for road in roads:
        if road.points.shape[0] >= 2:
            is_start_junc = _is_junction_endpoint(road.points[0], road)
            is_end_junc = _is_junction_endpoint(road.points[-1], road)
        else:
            is_start_junc = False
            is_end_junc = False
        dead_fade = (
            min(4.0, max(1.0, road.length_m * 0.25))
            if road.highway in minor_stub_highways
            else 2.0
        )
        start_fade = 0.0 if (is_start_junc or road.bridge) else dead_fade
        end_fade = 0.0 if (is_end_junc or road.bridge) else dead_fade

        ir_segs_for_road = active_ir.segments_by_osm_way.get(road.osm_id, ()) if active_ir is not None else ()
        objs = road_to_decal_objects(
            road,
            tree.level_id,
            terrain_build=terrain_arg,
            max_node_spacing_m=max_node_spacing_m,
            parent=parent_name,
            start_end_fade=(start_fade, end_fade),
            segment_ir=ir_segs_for_road[0] if len(ir_segs_for_road) == 1 else None,
        )
        if not objs:
            skipped += 1
            continue
        if len(ir_segs_for_road) > 1:
            from ivanovo2beam.roads.markings import match_segment_irs_for_piece

            for obj in objs:
                obj_pts = np.asarray(obj["nodes"], dtype=np.float64)[:, :3]
                matched = match_segment_irs_for_piece(obj_pts, ir_segs_for_road)
                if matched:
                    sync_decal_road_from_segment_ir(obj, matched[0][0])
        pending_bases.append((road, objs, is_start_junc, is_end_junc))

    # Snap ground approach DecalRoad portal nodes tightly (<= 0.05 m) to bridge DecalRoad portal nodes
    bridge_portal_pts: list[tuple[float, float]] = []
    for road, objs, _, _ in pending_bases:
        if not road.bridge or not objs:
            continue
        n0 = objs[0].get("nodes")
        n1 = objs[-1].get("nodes")
        if isinstance(n0, list) and n0:
            bridge_portal_pts.append((float(n0[0][0]), float(n0[0][1])))
        if isinstance(n1, list) and n1:
            bridge_portal_pts.append((float(n1[-1][0]), float(n1[-1][1])))

    if bridge_portal_pts:
        for road, objs, _, _ in pending_bases:
            if road.bridge or not objs:
                continue
            for obj_idx, node_idx in ((0, 0), (-1, -1)):
                nodes_list = objs[obj_idx].get("nodes")
                if not isinstance(nodes_list, list) or len(nodes_list) < 2:
                    continue
                nx = float(nodes_list[node_idx][0])
                ny = float(nodes_list[node_idx][1])
                best_pt: tuple[float, float] | None = None
                best_d = 2.0
                for bx, by in bridge_portal_pts:
                    d = math.hypot(nx - bx, ny - by)
                    if d <= best_d:
                        best_d = d
                        best_pt = (bx, by)
                if best_pt is not None and best_d > 1e-4:
                    nodes_list[node_idx][0] = best_pt[0]
                    nodes_list[node_idx][1] = best_pt[1]
                    objs[obj_idx]["autoJunction"] = True
                    sanitize_decal_road_object(objs[obj_idx], max_bbox_span_m=MAX_ALLOWED_BBOX_SPAN_M)

    for road, objs, is_start_junc, is_end_junc in pending_bases:
        safe_objs: list[dict[str, object]] = []
        for obj in objs:
            clean_obj = sanitize_decal_road_object(obj, max_bbox_span_m=MAX_ALLOWED_BBOX_SPAN_M)
            if clean_obj is None:
                skipped += 1
                continue
            tree.add_object(group_path, clean_obj)
            exported += 1
            nodes += len(clean_obj["nodes"])  # type: ignore[arg-type]
            points_by_osm_id.setdefault(road.osm_id, []).append(
                np.asarray(clean_obj["nodes"], dtype=np.float64)[:, :3]
            )
            safe_objs.append(clean_obj)
        if safe_objs:
            exported_bases.append((road, safe_objs, is_start_junc, is_end_junc))

    if not exported_bases:
        return {"exported": exported, "skipped": skipped, "nodes": nodes}

    carriageway_index = build_carriageway_index(roads, points_by_osm_id=points_by_osm_id)

    bridge_portal_keys: set[tuple[int, int]] = set()
    junction_blockers_all: list[tuple[float, float, float]] = []
    crosswalks_by_seg: dict[str, list[PedestrianCrossingIR]] = {}
    stop_lines_by_seg: dict[str, list[StopLineIR]] = {}
    all_islands: list[IslandIR] = []
    if active_ir is not None:
        for cw in active_ir.crosswalks:
            crosswalks_by_seg.setdefault(cw.segment_id, []).append(cw)
        for seg_ir in active_ir.segments:
            if seg_ir.bridge and seg_ir.points_xy.shape[0] >= 2:
                bridge_portal_keys.add((round(float(seg_ir.points_xy[0, 0] * 2)), round(float(seg_ir.points_xy[0, 1] * 2))))
                bridge_portal_keys.add((round(float(seg_ir.points_xy[-1, 0] * 2)), round(float(seg_ir.points_xy[-1, 1] * 2))))
        for junc in active_ir.junctions:
            for sl in junc.stop_lines:
                stop_lines_by_seg.setdefault(sl.segment_id, []).append(sl)
            all_islands.extend(junc.islands)
            if junc.kind in {"four_way", "multilane", "roundabout"} or len(junc.approaches) >= 4:
                max_hw = max((float(a.width_m) * 0.5 for a in junc.approaches), default=4.0)
                conflict_r = min(11.0, max(4.5, max_hw + 1.5))
                junction_blockers_all.append((float(junc.xy[0]), float(junc.xy[1]), conflict_r))

    three_way_pts: list[tuple[float, float]] = []
    for key, arms in endpoint_arms.items():
        if len(arms) >= 3 or vertex_counts.get(key, 0) >= 3:
            three_way_pts.append((float(key[0]) * 0.5, float(key[1]) * 0.5))

    pending_overlay_decals: list[dict[str, object]] = []

    for road, objs, is_start_junc, is_end_junc in exported_bases:
        emit_edges = _should_generate_edge_decals(road)
        emit_wear = include_wear and _should_generate_wear_decals(road)
        ir_segs = active_ir.segments_by_osm_way.get(road.osm_id, ()) if active_ir is not None else ()
        emit_marks = bool(ir_segs) or _should_generate_markings(road)
        if not emit_edges and not emit_marks and not emit_wear:
            continue

        e_partners = frozenset(edge_partners.get(road.osm_id, ()))
        m_partners = frozenset(through_partners.get(road.osm_id, ()))
        road_start_bridge_portal = (
            road.points.shape[0] >= 2
            and (round(float(road.points[0, 0] * 2)), round(float(road.points[0, 1] * 2))) in bridge_portal_keys
        )
        road_end_bridge_portal = (
            road.points.shape[0] >= 2
            and (round(float(road.points[-1, 0] * 2)), round(float(road.points[-1, 1] * 2))) in bridge_portal_keys
        )
        if road_start_bridge_portal and objs:
            fade = objs[0].get("startEndFade")
            if isinstance(fade, list) and len(fade) == 2:
                fade[0] = 0.0
        if road_end_bridge_portal and objs:
            fade = objs[-1].get("startEndFade")
            if isinstance(fade, list) and len(fade) == 2:
                fade[1] = 0.0

        for seg_idx, obj in enumerate(objs):
            obj_nodes = np.asarray(obj["nodes"], dtype=np.float64)[:, :3]
            base_k = f"way{road.osm_id}_{seg_idx}" if len(objs) > 1 else f"way{road.osm_id}"
            if emit_edges:
                edge_objs = generate_edge_decals(
                    road,
                    tree.level_id,
                    obj_nodes,
                    parent_key=base_k,
                    parent=parent_name,
                    carriageway_index=carriageway_index,
                    ignored_ids=e_partners,
                )
                pending_overlay_decals.extend(edge_objs)

            seg_is_start = (
                is_start_junc and (road.osm_id, False) not in continuous_ends and not road_start_bridge_portal
                if seg_idx == 0
                else False
            )
            seg_is_end = (
                is_end_junc and (road.osm_id, True) not in continuous_ends and not road_end_bridge_portal
                if seg_idx == len(objs) - 1
                else False
            )

            if emit_wear:
                wear_objs = generate_wear_decals(
                    road,
                    tree.level_id,
                    obj_nodes,
                    is_start_junction=seg_is_start,
                    is_end_junction=seg_is_end,
                    parent_key=base_k,
                    parent=parent_name,
                    carriageway_index=carriageway_index,
                    ignored_ids=m_partners,
                    junction_blockers=junction_blockers_all,
                )
                pending_overlay_decals.extend(wear_objs)

            if emit_marks:
                if ir_segs and active_ir is not None:
                    from ivanovo2beam.roads.markings import match_segment_irs_for_piece

                    matches = match_segment_irs_for_piece(obj_nodes, ir_segs)
                    multi_ir = len(matches) > 1
                    markings: list[dict[str, object]] = []
                    for m_idx, (seg_ir, piece_pts, s_win) in enumerate(matches):
                        j_start = active_ir.get_junction(seg_ir.start_node_id)
                        j_end = active_ir.get_junction(seg_ir.end_node_id)
                        start_is_bp = (
                            seg_ir.points_xy.shape[0] >= 2
                            and (round(float(seg_ir.points_xy[0, 0] * 2)), round(float(seg_ir.points_xy[0, 1] * 2))) in bridge_portal_keys
                        )
                        end_is_bp = (
                            seg_ir.points_xy.shape[0] >= 2
                            and (round(float(seg_ir.points_xy[-1, 0] * 2)), round(float(seg_ir.points_xy[-1, 1] * 2))) in bridge_portal_keys
                        )

                        def _junc_clip(junc: Any, is_bp: bool) -> float | None:
                            if is_bp or junc is None or junc.kind == "simple":
                                return None
                            if len(junc.approaches) < 3 and not junc.signalized and not junc.crosswalks and not junc.stop_lines:
                                return None
                            # Keep shallow Y-forks tight unless signalized or multi-crossing
                            dirs = [(float(a.dir_xy[0]), float(a.dir_xy[1])) for a in junc.approaches]
                            has_crossing = any(
                                abs(dirs[i][0] * dirs[k][0] + dirs[i][1] * dirs[k][1]) < 0.75
                                for i in range(len(dirs))
                                for k in range(i + 1, len(dirs))
                            )
                            if not has_crossing and not junc.signalized and not junc.crosswalks and not junc.stop_lines:
                                return None
                            other_hws = [float(a.width_m) * 0.5 for a in junc.approaches if a.osm_way_id != road.osm_id]
                            max_hw = max(other_hws) if other_hws else max((float(a.width_m) * 0.5 for a in junc.approaches), default=4.0)
                            return min(10.5, max(2.5, max_hw + 1.5))

                        start_clip_ov = _junc_clip(j_start, start_is_bp)
                        end_clip_ov = _junc_clip(j_end, end_is_bp)
                        sub_key = f"{base_k}_s{m_idx}" if multi_ir else base_k
                        markings.extend(
                            generate_lane_markings(
                                road,
                                tree.level_id,
                                piece_pts,
                                is_start_junction=(seg_is_start if m_idx == 0 else (j_start is not None and j_start.kind != "simple" and not start_is_bp)),
                                is_end_junction=(seg_is_end if m_idx == len(matches) - 1 else (j_end is not None and j_end.kind != "simple" and not end_is_bp)),
                                parent_key=sub_key,
                                parent=parent_name,
                                carriageway_index=carriageway_index,
                                ignored_ids=m_partners,
                                segment_ir=seg_ir,
                                s_window_m=s_win,
                                include_arrows=True,
                                include_bus_symbols=True,
                                has_start_junction_approach=(j_start is not None and j_start.kind != "simple"),
                                has_end_junction_approach=(j_end is not None and j_end.kind != "simple"),
                                start_clip_override_m=start_clip_ov,
                                end_clip_override_m=end_clip_ov,
                                junction_blockers=junction_blockers_all,
                                stop_lines=stop_lines_by_seg.get(seg_ir.segment_id, ()),
                                crosswalks=crosswalks_by_seg.get(seg_ir.segment_id, ()),
                                islands=all_islands,
                            )
                        )
                    if multi_ir and len(markings) >= 2:
                        markings = _merge_contiguous_decals(markings, same_owner_only=True)
                else:
                    markings = generate_lane_markings(
                        road,
                        tree.level_id,
                        obj_nodes,
                        is_start_junction=seg_is_start,
                        is_end_junction=seg_is_end,
                        parent_key=base_k,
                        parent=parent_name,
                        carriageway_index=carriageway_index,
                        ignored_ids=m_partners,
                        junction_blockers=junction_blockers_all,
                    )
                pending_overlay_decals.extend(markings)

    if pending_overlay_decals:
        merged_overlays = _merge_contiguous_decals(
            pending_overlay_decals,
            three_way_pts=three_way_pts,
            same_owner_only=False,
        )
        merged_overlays = _enforce_marking_slice_limits(
            merged_overlays,
            level_id=tree.level_id,
            max_length_m=MAX_SEGMENT_LENGTH_M,
            max_bbox_span_m=MAX_SEGMENT_BBOX_SPAN_M,
            max_nodes=500,
        )
        for ov_obj in merged_overlays:
            clean_ov = sanitize_decal_road_object(ov_obj, max_bbox_span_m=MAX_SEGMENT_BBOX_SPAN_M)
            if clean_ov is None:
                skipped += 1
                continue
            tree.add_object(group_path, clean_ov)
            exported += 1
            nodes += len(clean_ov["nodes"])  # type: ignore[arg-type]

    if active_ir is not None:
        from ivanovo2beam.roads.markings import generate_junction_gost_markings

        bridge_polylines: list[tuple[np.ndarray, float]] = [
            (np.asarray(obj["nodes"], dtype=np.float64)[:, :3], road.half_width_m + 1.0)
            for road, objs, _, _ in exported_bases
            if road.bridge
            for obj in objs
        ]

        def _ir_z_sampler(xy: np.ndarray) -> np.ndarray:
            arr = np.asarray(xy, dtype=np.float64)
            zs = (
                sample_points_z(arr, terrain_arg)
                if terrain_arg is not None
                else np.zeros(arr.shape[0], dtype=np.float64)
            )
            if bridge_polylines:
                for p_idx in range(arr.shape[0]):
                    px, py = float(arr[p_idx, 0]), float(arr[p_idx, 1])
                    for b_pts, tol_m in bridge_polylines:
                        dists = np.hypot(b_pts[:, 0] - px, b_pts[:, 1] - py)
                        best_i = int(np.argmin(dists))
                        if float(dists[best_i]) <= tol_m:
                            zs[p_idx] = float(b_pts[best_i, 2]) - _BRIDGE_DECAL_Z_OFFSET_M
                            break
            return zs

        exported_osm_ids = {r.osm_id for r, _, _, _ in exported_bases}
        junc_markings = generate_junction_gost_markings(
            active_ir,
            tree.level_id,
            exported_osm_ids=exported_osm_ids,
            z_sampler=_ir_z_sampler,
            parent=parent_name,
        )
        for jm in junc_markings:
            clean_jm = sanitize_decal_road_object(jm, max_bbox_span_m=MAX_SEGMENT_BBOX_SPAN_M)
            if clean_jm is None:
                skipped += 1
                continue
            tree.add_object(group_path, clean_jm)
            exported += 1
            nodes += len(clean_jm["nodes"])  # type: ignore[arg-type]

    if include_props:
        from ivanovo2beam.roads.props import add_roadside_props_to_scene

        prop_counts = add_roadside_props_to_scene(
            tree,
            roads,
            build if hasattr(build, "elevations") else None,
            level_dir=level_dir,
            osm_data=osm_data,  # type: ignore[arg-type]
            projection=projection,  # type: ignore[arg-type]
            carriageway_index=carriageway_index,
        )
        return {"exported": exported, "skipped": skipped, "nodes": nodes, **prop_counts}

    return {"exported": exported, "skipped": skipped, "nodes": nodes}
