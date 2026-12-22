"""Procedural Russian GOST R 51256 / 52289 road marking generator.

Converts :class:`~ivanovo2beam.roads.semantics.RoadNetworkIR` longitudinal
``MarkingZone`` spans, ``StopLineIR`` stop/yield bars, ``PedestrianCrossingIR``
zebra crosswalks, ``IslandIR`` channelizing islands, ``LaneSpec`` turn arrows
(``1.18``), and dedicated bus-lane ``А`` symbols (``1.23.1``) into layered
BeamNG ``DecalRoad`` scene objects.

All markings obey:
- BeamNG 0.40 ``renderPriority`` lower-on-top convention (edges ``1``,
  centerlines/dividers ``2``, transverse/stencils ``3``, surfaces ``11..24``).
- Strict suppression on unpaved tracks, dirt/gravel roads, courtyard service
  driveways, living streets, and narrow ``< 5 m`` two-way roads.
- Bridge safety: ``overObjects=True``, ``improvedSpline=False``,
  ``breakAngle=0.5``, arc length & bbox span ``<= 120 m``, ``<= 2 m`` node
  resampling, and ``decalBias=0.005`` to avoid Z-fighting and float32 overflow.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ivanovo2beam.beamng.level import build_road_object
from ivanovo2beam.roads.semantics import (
    ConfidenceLevel,
    ControlType,
    IslandIR,
    LaneDirection,
    LaneSpec,
    MarkingZone,
    PedestrianCrossingIR,
    RoadNetworkIR,
    RoadSegmentIR,
    StopLineIR,
    compute_incoming_stop_line_geometry,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ivanovo2beam.roads.build import CarriagewayIndex

__all__ = [
    "BRIDGE_DECAL_Z_OFFSET_M",
    "CENTER_LINE_RENDER_PRIORITY",
    "DECAL_ROAD_DETAIL",
    "EDGE_LINE_RENDER_PRIORITY",
    "LONGITUDINAL_MARKING_DECAL_BIAS",
    "MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M",
    "MAX_BRIDGE_SEGMENT_LENGTH_M",
    "MAX_SEGMENT_BBOX_SPAN_M",
    "MAX_SEGMENT_LENGTH_M",
    "MIN_ARROW_SEGMENT_LENGTH_M",
    "TRANSVERSE_MARKING_DECAL_BIAS",
    "TRANSVERSE_MARKING_RENDER_PRIORITY",
    "WEAR_OVERLAY_DECAL_BIAS",
    "WEAR_OVERLAY_RENDER_PRIORITY",
    "LongitudinalMarkingSpec",
    "compute_incoming_stop_line_geometry",
    "generate_asphalt_wear_overlays",
    "generate_bus_lane_decals",
    "generate_crosswalk_decal",
    "generate_island_decals",
    "generate_junction_gost_markings",
    "generate_lane_arrow_decals",
    "generate_segment_gost_markings",
    "generate_stop_line_decal",
    "match_segment_irs_for_piece",
    "resolve_arrow_material",
    "resolve_longitudinal_spec",
    "slice_polyline_by_arc_length",
]

EDGE_LINE_RENDER_PRIORITY = 1
CENTER_LINE_RENDER_PRIORITY = 2
TRANSVERSE_MARKING_RENDER_PRIORITY = 3
WEAR_OVERLAY_RENDER_PRIORITY = 8

#: Stratified decalBias above road surfaces (0.014..0.026) and wear overlays (0.029) so markings never Z-fight.
WEAR_OVERLAY_DECAL_BIAS = 0.029
LONGITUDINAL_MARKING_DECAL_BIAS = 0.034
TRANSVERSE_MARKING_DECAL_BIAS = 0.040
#: Minimum road segment length (m) eligible for 1.18 lane-turn arrows (suppresses noisy short-stub arrows).
MIN_ARROW_SEGMENT_LENGTH_M = 25.0

MAX_SEGMENT_LENGTH_M = 1500.0
MAX_BRIDGE_SEGMENT_LENGTH_M = 120.0
# Narrow 0.15 m bridge markings overflow BeamNG SceneStaticDecalRoadManager batches around 61 nodes;
# capping marking spans at 45 m (<= 24 nodes at 2 m step) keeps batches compact while base decks stay 120 m.
MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M = 45.0
MAX_SEGMENT_BBOX_SPAN_M = 800.0
DECAL_ROAD_DETAIL = 0.5
BRIDGE_DECAL_Z_OFFSET_M = 0.50

_MIN_NODE_DIST_M = 0.15
_OFFSET_STRIP_REVERSAL_DOT = -0.65
_EDGE_LINE_INSET_M = 0.30
_CROSSWALK_EDGE_CLEARANCE_M = _EDGE_LINE_INSET_M + 0.05
_STOP_LINE_CROSSWALK_GAP_M = 1.0
_CROSSING_ROAD_MARGIN_M = 0.35
# Bridge marking resampling step chosen non-commensurate with bridges.py DECK_STEP_M (2.0 m)
# so resampled nodes and 45 m slice boundaries never phase-lock onto bridge deck cross-section seams.
_BRIDGE_MARKING_RESAMPLE_STEP_M = 2.37
_BRIDGE_DECK_STEP_M = 2.0
# Minimum clearance (m) kept between any bridge marking node and predicted 2.0 m bridge deck seams
# to prevent Torque3D ClippedPolyList float32 coplanar plane-edge cancellation (2^16x vertex spikes).
_BRIDGE_DECK_SEAM_CLEARANCE_M = 0.25
_BRIDGE_MIDPOINT_OFFSET_M = 0.53
# Sharp hairpin split/filter threshold (~25.8 deg interior angle; miter factor > 4.47x) so
# Torque3D DecalRoad miter width w / (2 * sin(theta/2)) can never blow up local packed range.
_MARKING_HAIRPIN_SPLIT_DOT = -0.90

_ARROW_MATERIAL_BY_KIND: dict[str, str] = {
    "straight": "m_marking_arrow_straight",
    "left": "m_marking_arrow_left",
    "right": "m_marking_arrow_right",
    "straight_left": "m_marking_arrow_straight_left",
    "straight_right": "m_marking_arrow_straight_right",
    "left_right": "m_marking_arrow_left_right",
}


@dataclass(frozen=True, slots=True)
class LongitudinalMarkingSpec:
    """Resolved BeamNG material & geometry parameters for a GOST line code."""

    gost_code: str
    material: str
    width_m: float
    texture_length_m: float
    render_priority: int


def resolve_longitudinal_spec(
    gost_code: str,
    *,
    solid_side: str = "none",
    speed_limit_kph: float = 60.0,
) -> LongitudinalMarkingSpec | None:
    """Map a GOST longitudinal marking code to its BeamNG material & dimensions."""
    if gost_code == "1.1":
        return LongitudinalMarkingSpec("1.1", "m_line_white", 0.15, 6.4, CENTER_LINE_RENDER_PRIORITY)
    if gost_code == "1.2":
        return LongitudinalMarkingSpec("1.2", "m_line_white", 0.15, 6.4, EDGE_LINE_RENDER_PRIORITY)
    if gost_code == "1.3":
        return LongitudinalMarkingSpec("1.3", "m_line_white_double", 0.40, 6.4, CENTER_LINE_RENDER_PRIORITY)
    if gost_code == "1.5":
        tex_len = 12.0 if speed_limit_kph > 60.0 else 6.4
        return LongitudinalMarkingSpec("1.5", "m_line_white_discontinue", 0.15, tex_len, CENTER_LINE_RENDER_PRIORITY)
    if gost_code == "1.6":
        tex_len = 8.0 if speed_limit_kph > 60.0 else 4.0
        return LongitudinalMarkingSpec("1.6", "m_line_white_approach", 0.15, tex_len, CENTER_LINE_RENDER_PRIORITY)
    if gost_code == "1.11":
        mat = "m_line_white_1_11_backward" if solid_side == "backward" else "m_line_white_1_11_forward"
        return LongitudinalMarkingSpec("1.11", mat, 0.35, 6.4, CENTER_LINE_RENDER_PRIORITY)
    return None


def resolve_arrow_material(turn_allowances: Sequence[str]) -> tuple[str, str] | None:
    """Map ``LaneSpec.turn_allowances`` tokens to ``(arrow_kind, material_name)``.

    Returns ``None`` if the lane carries no single/dual arrow stencil (e.g.
    generic 3-way ``left|through|right`` or ``none``).
    """
    dirs: set[str] = set()
    for tok in turn_allowances:
        t = tok.strip().lower()
        if t == "through":
            dirs.add("straight")
        elif t in {"left", "slight_left", "sharp_left"}:
            dirs.add("left")
        elif t in {"right", "slight_right", "sharp_right"}:
            dirs.add("right")

    if dirs == {"straight"}:
        kind = "straight"
    elif dirs == {"left"}:
        kind = "left"
    elif dirs == {"right"}:
        kind = "right"
    elif dirs == {"straight", "left"}:
        kind = "straight_left"
    elif dirs == {"straight", "right"}:
        kind = "straight_right"
    elif dirs == {"left", "right"}:
        kind = "left_right"
    else:
        return None
    return kind, _ARROW_MATERIAL_BY_KIND[kind]


def _polyline_cum_len_xy(pts: np.ndarray) -> tuple[np.ndarray, float]:
    if pts.shape[0] < 2:
        return np.zeros(pts.shape[0], dtype=np.float64), 0.0
    deltas = np.diff(pts[:, :2], axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    return cum, float(cum[-1])


def slice_polyline_by_arc_length(
    pts_3d: np.ndarray,
    s0_m: float,
    s1_m: float,
    *,
    reverse: bool = False,
) -> np.ndarray:
    """Extract the 3D sub-polyline over arc-length ``[s0_m, s1_m]``."""
    arr = np.asarray(pts_3d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return np.empty((0, 3), dtype=np.float64)
    if arr.shape[1] == 2:
        arr = np.column_stack((arr, np.zeros(arr.shape[0], dtype=np.float64)))

    cum, total = _polyline_cum_len_xy(arr)
    if total <= 1e-6:
        return np.empty((0, 3), dtype=np.float64)

    a = max(0.0, min(float(s0_m), total))
    b = max(0.0, min(float(s1_m), total))
    if b - a <= 1e-3:
        return np.empty((0, 3), dtype=np.float64)

    def _interp(target_s: float) -> np.ndarray:
        idx = int(np.searchsorted(cum, target_s, side="right") - 1)
        idx = max(0, min(idx, arr.shape[0] - 2))
        s_lo = float(cum[idx])
        s_hi = float(cum[idx + 1])
        seg = s_hi - s_lo
        t = 0.0 if seg <= 1e-9 else (target_s - s_lo) / seg
        return arr[idx] + (arr[idx + 1] - arr[idx]) * t

    out: list[np.ndarray] = [_interp(a)]
    for i in range(arr.shape[0]):
        s_val = float(cum[i])
        if a + 0.05 < s_val < b - 0.05:
            out.append(arr[i])
    out.append(_interp(b))
    sliced = np.asarray(out, dtype=np.float64)
    return sliced[::-1].copy() if reverse else sliced


def _project_xy_arc_length(pts_xy: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Return ``(best_s_m, min_dist_m)`` of ``(x, y)`` projected onto ``pts_xy``."""
    cum, _ = _polyline_cum_len_xy(pts_xy)
    best_d2 = float("inf")
    best_s = 0.0
    for i in range(pts_xy.shape[0] - 1):
        ax, ay = float(pts_xy[i, 0]), float(pts_xy[i, 1])
        bx, by = float(pts_xy[i + 1, 0]), float(pts_xy[i + 1, 1])
        dx, dy = bx - ax, by - ay
        len2 = dx * dx + dy * dy
        if len2 <= 1e-12:
            t = 0.0
            seg_len = 0.0
        else:
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / len2))
            seg_len = math.sqrt(len2)
        px = ax + t * dx
        py = ay + t * dy
        d2 = (x - px) ** 2 + (y - py) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_s = float(cum[i]) + t * seg_len
    return best_s, math.sqrt(best_d2)


def _is_suppressed_segment(seg: RoadSegmentIR) -> bool:
    """True when GOST road markings must be completely omitted on ``seg``."""
    if seg.markings_suppressed or not seg.drivable or not seg.paved or seg.tunnel:
        return True
    if not seg.oneway and seg.width_m < 5.0:
        return True
    return False


def _segment_lane_geometry(seg: RoadSegmentIR) -> tuple[int, int, float, float]:
    """Return ``(lanes_fwd, lanes_bwd, lane_w_m, center_offset_m)``."""
    n_fwd = max(0, int(seg.lanes_forward))
    n_bwd = max(0, int(seg.lanes_backward))
    total = max(1, n_fwd + n_bwd)
    lane_w = seg.width_m / float(total)
    center_offset = seg.half_width_m - n_bwd * lane_w
    return n_fwd, n_bwd, lane_w, center_offset


def _marking_zone_offset_and_key(seg: RoadSegmentIR, zone: MarkingZone) -> tuple[float, str] | None:
    """Compute lateral normal offset (m along left-normal) and base key suffix."""
    n_fwd, n_bwd, lane_w, center_offset = _segment_lane_geometry(seg)
    if zone.placement == "center":
        if n_fwd <= 0 or n_bwd <= 0:
            return None
        return center_offset, f"mark_{n_fwd}"

    if zone.placement == "lane_divider":
        b_idx = int(zone.lane_boundary_index or 0)
        if b_idx < max(0, n_fwd - 1):
            offset = center_offset - (b_idx + 1) * lane_w
        else:
            bi = max(0, b_idx - n_fwd)
            if bi >= max(0, n_bwd - 1):
                return None
            offset = center_offset + (bi + 1) * lane_w
        return offset, f"mark_{b_idx + 1}"

    if zone.placement in {"left_edge", "right_edge"}:
        if seg.bridge:
            return None
        min_w = 4.0 if seg.oneway else 5.5
        if seg.width_m < min_w:
            return None
        inset = max(0.20, min(0.28, seg.width_m * 0.06)) if seg.width_m < 5.0 else _EDGE_LINE_INSET_M
        edge_offset = max(0.5, seg.half_width_m - inset)
        if zone.placement == "left_edge":
            return -edge_offset, "line_left"
        return edge_offset, "line_right"

    return None


def _lane_center_offset(seg: RoadSegmentIR, lane: LaneSpec) -> float:
    """Return lateral offset along left-normal ``(-ty, tx)`` for ``lane`` center."""
    _, _, lane_w, center_offset = _segment_lane_geometry(seg)
    if lane.direction == LaneDirection.BACKWARD.value:
        return center_offset + (lane.direction_index + 0.5) * lane_w
    if lane.direction == LaneDirection.BIDIRECTIONAL.value:
        return 0.0
    return center_offset - (lane.direction_index + 0.5) * lane_w


def _sanitize_marking_nodes(
    nodes_xyz: np.ndarray,
    width_m: float | Sequence[float],
    *,
    max_turn_dot: float = _MARKING_HAIRPIN_SPLIT_DOT,
) -> tuple[np.ndarray, float | list[float]]:
    """Last-line DecalRoad node guard: drop non-finite, zero-length, and ``< 25 deg`` hairpin spikes."""
    arr = np.asarray(nodes_xyz, dtype=np.float64)
    is_scalar = isinstance(width_m, (int, float))
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 3:
        return arr, float(width_m) if is_scalar else [float(w) for w in width_m]

    widths = None if is_scalar else [float(w) for w in width_m]
    # 1. Keep finite points and collapse near-duplicate consecutive vertices (< 1 mm)
    kept_idx: list[int] = []
    for i in range(arr.shape[0]):
        if not np.all(np.isfinite(arr[i, :3])):
            continue
        if kept_idx:
            prev = arr[kept_idx[-1]]
            if math.hypot(float(arr[i, 0] - prev[0]), float(arr[i, 1] - prev[1])) < 1e-3:
                continue
        kept_idx.append(i)
    if len(kept_idx) < 2:
        return arr, float(width_m) if is_scalar else list(widths or [])

    # 2. Drop residual sharp hairpin reversal vertices (dot <= max_turn_dot) when >= 3 nodes exist
    for _ in range(8):
        if len(kept_idx) < 3:
            break
        nxt_idx: list[int] = [kept_idx[0]]
        dropped = False
        for k in range(1, len(kept_idx) - 1):
            p_prev = arr[nxt_idx[-1]]
            p_curr = arr[kept_idx[k]]
            p_next = arr[kept_idx[k + 1]]
            ix, iy = float(p_curr[0] - p_prev[0]), float(p_curr[1] - p_prev[1])
            ox, oy = float(p_next[0] - p_curr[0]), float(p_next[1] - p_curr[1])
            li = math.hypot(ix, iy)
            lo = math.hypot(ox, oy)
            if (
                li > 1e-6
                and lo > 1e-6
                and (ix * ox + iy * oy) / (li * lo) <= max_turn_dot
                and (
                    len(kept_idx) > 3
                    or math.hypot(
                        float(p_next[0] - p_prev[0]),
                        float(p_next[1] - p_prev[1]),
                    )
                    >= 1e-3
                )
            ):
                dropped = True
                continue
            nxt_idx.append(kept_idx[k])
        nxt_idx.append(kept_idx[-1])
        kept_idx = nxt_idx
        if not dropped:
            break

    clean_arr = arr[kept_idx]
    if is_scalar:
        return clean_arr, float(width_m)
    assert widths is not None
    return clean_arr, [widths[i] for i in kept_idx]


def _split_hairpin_runs(
    pts_3d: np.ndarray,
    *,
    max_turn_dot: float = _MARKING_HAIRPIN_SPLIT_DOT,
    min_nodes: int = 2,
    min_arc_len_m: float = 0.5,
) -> list[np.ndarray]:
    """Split a polyline into sub-runs at any sharp ``< 25 deg`` hairpin bend."""
    arr = np.asarray(pts_3d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < min_nodes:
        return []
    if arr.shape[0] < 3:
        _, total = _polyline_cum_len_xy(arr)
        return [arr] if total >= min_arc_len_m else []

    split_at: list[int] = []
    for i in range(1, arr.shape[0] - 1):
        ix = float(arr[i, 0] - arr[i - 1, 0])
        iy = float(arr[i, 1] - arr[i - 1, 1])
        ox = float(arr[i + 1, 0] - arr[i, 0])
        oy = float(arr[i + 1, 1] - arr[i, 1])
        li = math.hypot(ix, iy)
        lo = math.hypot(ox, oy)
        if li > 1e-6 and lo > 1e-6 and (ix * ox + iy * oy) / (li * lo) <= max_turn_dot:
            split_at.append(i)

    if not split_at:
        _, total = _polyline_cum_len_xy(arr)
        return [arr] if total >= min_arc_len_m else []

    runs: list[np.ndarray] = []
    start = 0
    for idx in [*split_at, arr.shape[0] - 1]:
        sub = arr[start : idx + 1]
        if sub.shape[0] >= min_nodes:
            _, sub_len = _polyline_cum_len_xy(sub)
            if sub_len >= min_arc_len_m:
                runs.append(sub.copy())
        start = idx
    return runs


def _predict_bridge_deck_seams(
    segment_length_m: float,
    local_total_len_m: float,
    *,
    win_offset_m: float = 0.0,
) -> np.ndarray:
    """Predict ``bridges.py`` (``DECK_STEP_M = 2.0``) transverse deck seam arc-lengths."""
    seams: list[float] = []
    if math.isfinite(segment_length_m) and segment_length_m > 1.0:
        n_bays = max(1, round(segment_length_m / _BRIDGE_DECK_STEP_M))
        bay_m = segment_length_m / float(n_bays)
        for k in range(n_bays + 1):
            seams.append(k * bay_m)
    if (
        win_offset_m <= 1e-3
        and math.isfinite(local_total_len_m)
        and local_total_len_m > 1.0
        and abs(local_total_len_m - segment_length_m) > 0.25
    ):
        n_bays_loc = max(1, round(local_total_len_m / _BRIDGE_DECK_STEP_M))
        bay_loc = local_total_len_m / float(n_bays_loc)
        for k in range(n_bays_loc + 1):
            seams.append(k * bay_loc)
    if not seams:
        return np.empty(0, dtype=np.float64)
    return np.unique(np.round(np.asarray(seams, dtype=np.float64), 6))


def _min_seam_distance(s_val: float, seam_positions_m: np.ndarray) -> float:
    """Return distance (m) from ``s_val`` to the nearest predicted bridge deck seam."""
    if seam_positions_m.size == 0:
        return float("inf")
    return float(np.min(np.abs(seam_positions_m - s_val)))


def _pick_seam_safe_split_fraction(
    s0_m: float,
    seg_len_m: float,
    seam_positions_m: np.ndarray,
    *,
    min_end_margin_m: float = 0.75,
) -> float:
    """Pick an asymmetric subdivision fraction in ``[0.25, 0.75]`` clear of bridge deck seams."""
    t_base = max(0.25, min(0.49, 0.5 - _BRIDGE_MIDPOINT_OFFSET_M / max(seg_len_m, 1.0)))
    if seg_len_m < 1.5:
        return t_base
    lo_t = max(0.25, min_end_margin_m / seg_len_m)
    hi_t = min(0.75, 1.0 - min_end_margin_m / seg_len_m)
    if lo_t >= hi_t:
        return t_base
    t_base = max(lo_t, min(hi_t, t_base))
    if seam_positions_m.size == 0:
        return t_base
    cands = [float(t) for t in np.linspace(lo_t, hi_t, 31) if abs(float(t) - 0.5) >= 0.015]
    if abs(t_base - 0.5) >= 0.015:
        cands.append(t_base)
    if not cands:
        return t_base
    return max(
        cands,
        key=lambda t: (_min_seam_distance(s0_m + t * seg_len_m, seam_positions_m), -abs(t - t_base)),
    )


def _simplify_bridge_marking_points(
    points: np.ndarray,
    *,
    xy_tol_m: float = 0.05,
    z_tol_m: float = 0.04,
    min_nodes: int = 3,
    slice_s0_m: float = 0.0,
    seam_positions_m: np.ndarray | None = None,
) -> np.ndarray:
    """Simplify bridge markings while keeping interior nodes clear of 2.0 m deck cross-section seams.

    Prevents Torque3D ``overObjects=True`` ``ClippedPolyList`` float32 cancellation when a narrow
    0.15 m marking's interior cap plane lands coplanar (``< 1 mm``) on top of a bridge deck
    transverse triangle edge (which caused 65,536x / 9,665 m packed-position overflow on
    ``way172509790_mark_1``).
    """
    from ivanovo2beam.roads.build import _simplify_3d_z_aware

    arr = np.asarray(points, dtype=np.float64)
    seams = np.empty(0, dtype=np.float64) if seam_positions_m is None else seam_positions_m
    if arr.ndim != 2 or arr.shape[0] < 2:
        return arr

    if arr.shape[0] <= min_nodes:
        simplified = arr.copy()
    else:
        simplified = _simplify_3d_z_aware(
            arr,
            tol_xy=xy_tol_m,
            tol_z=z_tol_m,
            max_seg_m=0.0,
        ).copy()

    # Subdivide straight 2-node spans asymmetrically, maximizing distance from deck seams (never 0.50!)
    while simplified.shape[0] < min_nodes and simplified.shape[0] >= 2:
        cum_s, _ = _polyline_cum_len_xy(simplified)
        segs = np.diff(cum_s)
        idx = int(np.argmax(segs))
        seg_len = float(segs[idx])
        t = _pick_seam_safe_split_fraction(slice_s0_m + float(cum_s[idx]), seg_len, seams)
        mid = np.round(simplified[idx] + t * (simplified[idx + 1] - simplified[idx]), 5)
        simplified = np.insert(simplified, idx + 1, mid, axis=0)

    # Also nudge any interior node on curved/arched bridges that still lands within clearance of a seam
    if seams.size > 0 and simplified.shape[0] >= 3:
        orig_cum, orig_len = _polyline_cum_len_xy(arr)
        simp_cum, _ = _polyline_cum_len_xy(simplified)
        for i in range(1, simplified.shape[0] - 1):
            s_local = float(simp_cum[i])
            s_global = slice_s0_m + s_local
            cur_d = _min_seam_distance(s_global, seams)
            if cur_d >= _BRIDGE_DECK_SEAM_CLEARANCE_M:
                continue
            s_lo = float(simp_cum[i - 1]) + 0.75
            s_hi = float(simp_cum[i + 1]) - 0.75
            if s_lo >= s_hi or orig_len <= 1e-6:
                continue
            best_pt: np.ndarray | None = None
            best_d = cur_d
            prev_pt = simplified[i - 1]
            next_pt = simplified[i + 1]
            for delta in (-0.45, 0.45, -0.35, 0.35, -0.60, 0.60, -0.28, 0.28):
                cand_s = s_local + delta
                if cand_s < s_lo or cand_s > s_hi:
                    continue
                cand_d = _min_seam_distance(slice_s0_m + cand_s, seams)
                if cand_d <= best_d:
                    continue
                # Interpolate candidate 3D point along the original unsimplified curve
                cx = float(np.interp(cand_s, orig_cum, arr[:, 0]))
                cy = float(np.interp(cand_s, orig_cum, arr[:, 1]))
                cz = float(np.interp(cand_s, orig_cum, arr[:, 2]))
                # Verify moving vertex i does not exceed XY/Z deviation on the straight chord or create a kink
                seg_dx = float(next_pt[0] - prev_pt[0])
                seg_dy = float(next_pt[1] - prev_pt[1])
                seg_l2 = seg_dx * seg_dx + seg_dy * seg_dy
                if seg_l2 > 1e-9:
                    in_x, in_y = cx - float(prev_pt[0]), cy - float(prev_pt[1])
                    out_x, out_y = float(next_pt[0]) - cx, float(next_pt[1]) - cy
                    li, lo = math.hypot(in_x, in_y), math.hypot(out_x, out_y)
                    if li < 0.75 or lo < 0.75 or (in_x * out_x + in_y * out_y) / (li * lo) <= _OFFSET_STRIP_REVERSAL_DOT:
                        continue
                best_d = cand_d
                best_pt = np.round(np.array([cx, cy, cz], dtype=np.float64), 5)
            if best_pt is not None:
                simplified[i] = best_pt

        # Also pull start/end vertices slightly inward when an interior parent-slice cut
        # (e.g. way488516208_0_mark_1_2 ending at s = 120.0 m / seam 60) lands within
        # clearance of a predicted 2.0 m bridge deck seam.
        max_seam = float(seams[-1])
        simp_cum, simp_total = _polyline_cum_len_xy(simplified)
        if simp_total >= 4.8 and orig_len > 1e-6:
            # Check start endpoint
            s_start_global = slice_s0_m + float(simp_cum[0])
            if 0.5 < s_start_global < max_seam - 0.5 and _min_seam_distance(s_start_global, seams) < _BRIDGE_DECK_SEAM_CLEARANCE_M:
                for delta in (0.45, 0.35, 0.60, 0.28):
                    if delta >= float(simp_cum[1]) - 0.75:
                        continue
                    if _min_seam_distance(s_start_global + delta, seams) >= _BRIDGE_DECK_SEAM_CLEARANCE_M:
                        simplified[0] = np.round(
                            np.array(
                                [
                                    float(np.interp(delta, orig_cum, arr[:, 0])),
                                    float(np.interp(delta, orig_cum, arr[:, 1])),
                                    float(np.interp(delta, orig_cum, arr[:, 2])),
                                ],
                                dtype=np.float64,
                            ),
                            5,
                        )
                        break
            # Check end endpoint
            s_end_local = float(simp_cum[-1])
            s_end_global = slice_s0_m + s_end_local
            if 0.5 < s_end_global < max_seam - 0.5 and _min_seam_distance(s_end_global, seams) < _BRIDGE_DECK_SEAM_CLEARANCE_M:
                for delta in (0.45, 0.35, 0.60, 0.28):
                    cand_s = s_end_local - delta
                    if cand_s <= float(simp_cum[-2]) + 0.75:
                        continue
                    if _min_seam_distance(slice_s0_m + cand_s, seams) >= _BRIDGE_DECK_SEAM_CLEARANCE_M:
                        simplified[-1] = np.round(
                            np.array(
                                [
                                    float(np.interp(cand_s, orig_cum, arr[:, 0])),
                                    float(np.interp(cand_s, orig_cum, arr[:, 1])),
                                    float(np.interp(cand_s, orig_cum, arr[:, 2])),
                                ],
                                dtype=np.float64,
                            ),
                            5,
                        )
                        break

    return np.round(simplified, 5)


def _split_bridge_piece_seam_safe(
    piece: np.ndarray,
    eff_seg_len: float,
    eff_bbox_span: float,
    *,
    base_s_m: float,
    seams: np.ndarray,
    min_tail_m: float,
    min_tail_nodes: int,
) -> list[np.ndarray]:
    """Split a long bridge marking piece while shifting internal cut points clear of deck seams."""
    from ivanovo2beam.roads.build import _split_points_by_span

    # Leave >= 1.2 m headroom below eff_seg_len when multi-slicing so any cut near a 2.0 m seam can shift safely
    split_target = max(min_tail_m + 2.0, eff_seg_len - 1.2) if eff_seg_len >= 10.0 else eff_seg_len
    slices = _split_points_by_span(
        piece,
        split_target,
        eff_bbox_span,
        min_tail_m=min_tail_m,
        min_tail_nodes=min_tail_nodes,
    )
    if len(slices) <= 1 or seams.size == 0:
        return slices

    _, piece_len = _polyline_cum_len_xy(piece)
    cuts: list[float] = [0.0]
    acc = 0.0
    for sl in slices[:-1]:
        _, sl_len = _polyline_cum_len_xy(sl)
        acc += sl_len
        cuts.append(min(piece_len, acc))
    cuts.append(piece_len)

    min_slice = max(float(min_tail_m), 4.0)
    max_slice = max(min_slice + 1.0, float(eff_seg_len) - 0.10)
    shifted = False
    for k in range(1, len(cuts) - 1):
        cur_d = _min_seam_distance(base_s_m + cuts[k], seams)
        if cur_d >= _BRIDGE_DECK_SEAM_CLEARANCE_M:
            continue
        best_cut = cuts[k]
        best_d = cur_d
        for delta in (-0.50, 0.50, -0.75, 0.75, -0.35, 0.35, -0.95, 0.95):
            cand = cuts[k] + delta
            left_len = cand - cuts[k - 1]
            right_len = cuts[k + 1] - cand
            if left_len < min_slice or right_len < min_slice:
                continue
            if left_len > max_slice or right_len > max_slice:
                continue
            cand_d = _min_seam_distance(base_s_m + cand, seams)
            if cand_d > best_d:
                best_d = cand_d
                best_cut = cand
        if best_cut != cuts[k]:
            cuts[k] = best_cut
            shifted = True

    if not shifted:
        return slices

    rebuilt: list[np.ndarray] = []
    for k in range(len(cuts) - 1):
        sl = slice_polyline_by_arc_length(piece, cuts[k], cuts[k + 1])
        if sl.shape[0] >= 2:
            rebuilt.append(sl)
    return rebuilt if rebuilt else slices


def _make_marking_decal(
    level_id: str,
    *,
    key: str,
    nodes_xyz: np.ndarray,
    width_m: float | Sequence[float],
    material: str,
    texture_length: float,
    render_priority: int,
    parent: str,
    bridge: bool,
    oneway: bool = False,
    improved_spline: bool | None = None,
    distance_fade: tuple[float, float] = (115.0, 35.0),
    decal_bias: float | None = None,
) -> dict[str, Any]:
    """Build a standard BeamNG ``DecalRoad`` dictionary for any GOST marking."""
    clean_xyz, clean_w = _sanitize_marking_nodes(nodes_xyz, width_m)
    if isinstance(clean_w, (int, float)):
        w_val = float(clean_w)
        nodes = [[float(p[0]), float(p[1]), float(p[2]), w_val] for p in clean_xyz]
    else:
        nodes = [
            [float(p[0]), float(p[1]), float(p[2]), float(w)]
            for p, w in zip(clean_xyz, clean_w, strict=True)
        ]

    obj: dict[str, Any] = build_road_object(
        level_id,
        key=key,
        nodes=nodes,
        material=material,
        drivability=0.0,
        parent=parent,
        over_objects=bool(bridge),
        gated_road=False,
        texture_length=float(texture_length),
        render_priority=int(render_priority),
        break_angle=0.5 if bridge else 1.0,
        distance_fade=distance_fade,
        start_end_fade=(0.0, 0.0),
    )
    eff_bias = (
        float(decal_bias)
        if decal_bias is not None
        else (
            TRANSVERSE_MARKING_DECAL_BIAS
            if int(render_priority) >= TRANSVERSE_MARKING_RENDER_PRIORITY
            else LONGITUDINAL_MARKING_DECAL_BIAS
        )
    )
    obj["name"] = key
    obj["detail"] = DECAL_ROAD_DETAIL
    obj["startTangent"] = 0
    obj["endTangent"] = 0
    obj["decalBias"] = eff_bias
    obj["autoJunction"] = False
    obj["autoLanes"] = False
    obj["oneWay"] = bool(oneway)
    obj["improvedSpline"] = False if improved_spline is None else bool(improved_spline)
    return obj


def _segment_z_points(
    seg: RoadSegmentIR,
    points_3d: np.ndarray | None = None,
    z_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Resolve 3D centerline points for ``seg`` with ground/bridge Z."""
    if points_3d is not None:
        pts = np.asarray(points_3d, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[0] >= 2:
            if pts.shape[1] == 2:
                pts = np.column_stack((pts, np.zeros(pts.shape[0], dtype=np.float64)))
            return pts

    xy = np.asarray(seg.points_xy, dtype=np.float64)
    if seg.points_z is not None and seg.points_z.shape[0] == xy.shape[0]:
        zs = np.asarray(seg.points_z, dtype=np.float64)
    elif z_sampler is not None:
        zs = np.asarray(z_sampler(xy), dtype=np.float64)
    else:
        zs = np.zeros(xy.shape[0], dtype=np.float64)
    if seg.bridge:
        zs = zs + BRIDGE_DECAL_Z_OFFSET_M
    return np.column_stack((xy, zs))


def _coalesce_marking_zones(zones: Sequence[MarkingZone]) -> list[MarkingZone]:
    """Merge contiguous identical marking zones on the same boundary."""
    grouped: dict[tuple[str, int | None], list[MarkingZone]] = {}
    for z in zones:
        grouped.setdefault((z.placement, z.lane_boundary_index), []).append(z)

    out: list[MarkingZone] = []
    for _, lst in grouped.items():
        lst_sorted = sorted(lst, key=lambda item: (item.s0_m, item.s1_m))
        for z in lst_sorted:
            if (
                out
                and out[-1].placement == z.placement
                and out[-1].lane_boundary_index == z.lane_boundary_index
                and out[-1].gost_code == z.gost_code
                and out[-1].solid_side == z.solid_side
                and abs(out[-1].s1_m - z.s0_m) <= 0.50
            ):
                prev = out[-1]
                out[-1] = MarkingZone(
                    s0_m=prev.s0_m,
                    s1_m=max(prev.s1_m, z.s1_m),
                    gost_code=prev.gost_code,
                    placement=prev.placement,
                    lane_boundary_index=prev.lane_boundary_index,
                    solid_side=prev.solid_side,
                    provenance=prev.provenance,
                )
            else:
                out.append(z)
    return out


def generate_segment_gost_markings(
    segment_ir: RoadSegmentIR,
    level_id: str,
    points_3d: np.ndarray,
    *,
    parent_key: str | None = None,
    parent: str = "road_network",
    max_segment_length_m: float = MAX_SEGMENT_LENGTH_M,
    max_bbox_span_m: float = MAX_SEGMENT_BBOX_SPAN_M,
    carriageway_index: CarriagewayIndex | None = None,
    crossing_margin_m: float = 1.5,
    ignored_ids: frozenset[int] | set[int] | None = None,
    is_start_junction: bool = False,
    is_end_junction: bool = False,
    clip_distance_m: float = 8.0,
    s_window_m: tuple[float, float] | None = None,
    include_edge_lines: bool | None = None,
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
) -> list[dict[str, Any]]:
    """Generate longitudinal GOST markings (and optional lane symbols) for ``segment_ir``.

    Consumes ``segment_ir.marking_zones`` (``1.1``, ``1.2``, ``1.3``, ``1.5``,
    ``1.6``, ``1.11``, ``1.23.1``) and obeys ``segment_ir.markings_suppressed``.
    """
    if _is_suppressed_segment(segment_ir):
        return []
    if not math.isfinite(segment_ir.width_m) or segment_ir.width_m <= 0.0:
        return []

    from ivanovo2beam.roads.build import (
        MAX_ALLOWED_BBOX_SPAN_M,
        MIN_BRIDGE_NODES,
        MIN_BRIDGE_SEGMENT_LENGTH_M,
        _MINOR_UNCUT_HIGHWAYS,
        _clip_polyline_endpoints,
        _compute_polyline_normals,
        _polyline_arc_length_xy,
        _resample_xyz_uniform,
        _sanitize_xyz_points,
        _split_points_by_span,
        cut_polyline_at_crossings,
        finalize_decal_nodes_3d,
        sanitize_road_nodes,
    )

    clean_pts = _sanitize_xyz_points(points_3d)
    if clean_pts.shape[0] < 2:
        return []

    total_len = _polyline_arc_length_xy(clean_pts)
    is_closed = (
        math.hypot(float(clean_pts[0, 0] - clean_pts[-1, 0]), float(clean_pts[0, 1] - clean_pts[-1, 1])) < 0.5
    )
    eff_clip = crossing_margin_m if carriageway_index is not None else clip_distance_m
    start_clip = 0.0 if is_closed else (
        float(start_clip_override_m) if start_clip_override_m is not None else (eff_clip if is_start_junction else 0.0)
    )
    end_clip = total_len if is_closed else (
        total_len - (float(end_clip_override_m) if end_clip_override_m is not None else (eff_clip if is_end_junction else 0.0))
    )
    min_len = 6.0 if carriageway_index is not None else 12.0
    if end_clip - start_clip < min_len:
        return []

    clipped_pts = _clip_polyline_endpoints(clean_pts, start_clip_m=start_clip, end_clip_from_start_m=end_clip)
    if clipped_pts.shape[0] < 2:
        return []
    if segment_ir.bridge:
        clipped_pts = _sanitize_xyz_points(
            _resample_xyz_uniform(clipped_pts, _BRIDGE_MARKING_RESAMPLE_STEP_M),
            min_dist_m=0.5,
        )
        if clipped_pts.shape[0] < 2:
            return []

    clipped_len = _polyline_arc_length_xy(clipped_pts)
    if s_window_m is None:
        win_s0 = start_clip
        win_s1 = win_s0 + clipped_len
    else:
        win_s0 = float(s_window_m[0]) + start_clip
        win_s1 = min(float(s_window_m[1]), win_s0 + clipped_len)
        if win_s1 - win_s0 < 1.5:
            return []

    bridge_deck_seams = (
        _predict_bridge_deck_seams(
            segment_ir.length_m,
            total_len,
            win_offset_m=float(s_window_m[0]) if s_window_m is not None else 0.0,
        )
        if segment_ir.bridge
        else np.empty(0, dtype=np.float64)
    )

    z_delta = 0.0 if segment_ir.bridge else 0.01
    is_link_road = segment_ir.highway.endswith("_link")
    skip_minor = segment_ir.highway not in _MINOR_UNCUT_HIGHWAYS
    eff_seg_len = (
        min(max_segment_length_m, MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M)
        if segment_ir.bridge
        else max_segment_length_m
    )
    eff_bbox_span = (
        min(max_bbox_span_m, MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M)
        if segment_ir.bridge
        else max_bbox_span_m
    )
    base_key = parent_key or segment_ir.segment_id

    long_zones = [
        z for z in _coalesce_marking_zones(segment_ir.marking_zones)
        if z.placement != "lane_symbol" and z.gost_code != "none"
    ]
    if include_edge_lines is False:
        long_zones = [z for z in long_zones if z.placement not in {"left_edge", "right_edge"}]
    elif include_edge_lines is True and not any(z.placement == "left_edge" for z in long_zones):
        edge_zones = [
            MarkingZone(0.0, segment_ir.length_m, "1.2", "left_edge"),
            MarkingZone(0.0, segment_ir.length_m, "1.2", "right_edge"),
        ]
        long_zones = [*long_zones, *edge_zones]

    # Count zones per key_tag so single-zone boundaries keep clean `{base_key}_mark_1` names
    zones_by_tag: dict[str, list[tuple[MarkingZone, float]]] = {}
    for z in long_zones:
        resolved_pos = _marking_zone_offset_and_key(segment_ir, z)
        if resolved_pos is None:
            continue
        offset, tag = resolved_pos
        zones_by_tag.setdefault(tag, []).append((z, offset))

    markings: list[dict[str, Any]] = []

    for tag, zone_items in zones_by_tag.items():
        multi_zone = len(zone_items) > 1
        for z_idx, (zone, offset) in enumerate(zone_items):
            spec = resolve_longitudinal_spec(
                zone.gost_code,
                solid_side=zone.solid_side,
                speed_limit_kph=segment_ir.speed_limit_kph,
            )
            if spec is None:
                continue

            overlap_a = max(win_s0, float(zone.s0_m))
            overlap_b = min(win_s1, float(zone.s1_m))
            if overlap_b - overlap_a < 1.5:
                continue

            local_a = overlap_a - win_s0
            local_b = overlap_b - win_s0
            zone_center = slice_polyline_by_arc_length(clipped_pts, local_a, local_b)
            if zone_center.shape[0] < 2:
                continue

            z_normals = _compute_polyline_normals(zone_center)
            raw_line = np.column_stack(
                (
                    zone_center[:, 0] + offset * z_normals[:, 0],
                    zone_center[:, 1] + offset * z_normals[:, 1],
                    zone_center[:, 2] + z_delta,
                )
            )
            clean_line = sanitize_road_nodes(
                raw_line,
                min_spacing_m=0.75,
                reversal_dot=_OFFSET_STRIP_REVERSAL_DOT,
            )
            if clean_line.shape[0] < 2 or _polyline_arc_length_xy(clean_line) < 0.5:
                continue

            is_edge_line = tag in {"line_left", "line_right"}
            cw_blockers: list[tuple[float, float, float, float, float, float]] = []
            if crosswalks:
                seg_hw = _effective_carriageway_half_width(segment_ir, None)
                for cw in crosswalks:
                    if not getattr(cw, "has_zebra", True):
                        continue
                    if cw.segment_id == segment_ir.segment_id:
                        cwx, cwy, chx, chy = _local_tangent_on_segment(
                            segment_ir,
                            (float(cw.xy[0]), float(cw.xy[1])),
                            cw.heading_xy,
                        )
                        cw_half_l = max(2.0, float(cw.width_m) * 0.5) + 0.45
                        cw_blockers.append((cwx, cwy, chx, chy, cw_half_l, seg_hw + 0.5))
            if carriageway_index is not None or junction_blockers or cw_blockers:
                def _is_zone_blocked(
                    x: float,
                    y: float,
                    z: float,
                    tx: float,
                    ty: float,
                    _edge: bool = is_edge_line,
                ) -> bool:
                    for cwx, cwy, chx, chy, half_l, half_w in cw_blockers:
                        dx, dy = x - cwx, y - cwy
                        if abs(dx * chx + dy * chy) <= half_l and abs(-dx * chy + dy * chx) <= half_w:
                            return True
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
                            owner_id=segment_ir.osm_way_id,
                            layer=segment_ir.layer,
                            z=z,
                            cut_parallel_inside=(_edge or is_link_road),
                            ignored_ids=ignored_ids,
                            caller_highway=segment_ir.highway,
                            skip_minor_crossings=skip_minor,
                            end_cap_m=crossing_margin_m,
                        )
                    return False

                piece_runs = cut_polyline_at_crossings(
                    clean_line,
                    _is_zone_blocked,
                    min_piece_m=4.5,
                )
            else:
                piece_runs = [clean_line]

            key_prefix = f"{base_key}_{tag}_z{z_idx}" if multi_zone else f"{base_key}_{tag}"
            win_base_s0 = float(s_window_m[0]) if s_window_m is not None else 0.0
            for piece_idx, piece in enumerate(piece_runs):
                piece_s0_local, _ = _project_xy_arc_length(clean_pts[:, :2], float(piece[0, 0]), float(piece[0, 1]))
                piece_base_s = win_base_s0 + piece_s0_local
                if segment_ir.bridge:
                    line_slices = _split_bridge_piece_seam_safe(
                        piece,
                        eff_seg_len,
                        eff_bbox_span,
                        base_s_m=piece_base_s,
                        seams=bridge_deck_seams,
                        min_tail_m=MIN_BRIDGE_SEGMENT_LENGTH_M,
                        min_tail_nodes=MIN_BRIDGE_NODES,
                    )
                else:
                    line_slices = _split_points_by_span(
                        piece,
                        eff_seg_len,
                        eff_bbox_span,
                        min_tail_m=0.0,
                        min_tail_nodes=2,
                    )
                for seg_idx, sub_line in enumerate(line_slices):
                    min_req_nodes = MIN_BRIDGE_NODES if segment_ir.bridge else 2
                    min_req_arc = MIN_BRIDGE_SEGMENT_LENGTH_M if segment_ir.bridge else 0.75
                    clean_sub = finalize_decal_nodes_3d(
                        sub_line,
                        min_spacing_m=0.75,
                        reversal_dot=_OFFSET_STRIP_REVERSAL_DOT,
                        min_nodes=2,
                        min_arc_len_m=min_req_arc,
                        max_bbox_span_m=MAX_ALLOWED_BBOX_SPAN_M,
                    )
                    if clean_sub.shape[0] < 2:
                        continue
                    safe_runs = _split_hairpin_runs(
                        clean_sub,
                        max_turn_dot=_MARKING_HAIRPIN_SPLIT_DOT,
                        min_nodes=2,
                        min_arc_len_m=min_req_arc,
                    )
                    for h_idx, safe_sub in enumerate(safe_runs):
                        if segment_ir.bridge:
                            sub_s0_local, _ = _project_xy_arc_length(
                                clean_pts[:, :2],
                                float(safe_sub[0, 0]),
                                float(safe_sub[0, 1]),
                            )
                            safe_sub = _simplify_bridge_marking_points(
                                safe_sub,
                                min_nodes=MIN_BRIDGE_NODES,
                                slice_s0_m=win_base_s0 + sub_s0_local,
                                seam_positions_m=bridge_deck_seams,
                            )
                            if safe_sub.shape[0] < min_req_nodes:
                                continue
                        if len(piece_runs) == 1 and len(line_slices) == 1:
                            line_key = key_prefix
                        elif len(piece_runs) == 1:
                            line_key = f"{key_prefix}_{seg_idx}"
                        elif len(line_slices) == 1:
                            line_key = f"{key_prefix}_p{piece_idx}"
                        else:
                            line_key = f"{key_prefix}_p{piece_idx}_{seg_idx}"
                        if len(safe_runs) > 1:
                            line_key = f"{line_key}_h{h_idx}"

                        markings.append(
                            _make_marking_decal(
                                level_id,
                                key=line_key,
                                nodes_xyz=safe_sub,
                                width_m=spec.width_m,
                                material=spec.material,
                                texture_length=spec.texture_length_m,
                                render_priority=spec.render_priority,
                                parent=parent,
                                bridge=segment_ir.bridge,
                                oneway=segment_ir.oneway,
                                distance_fade=(115.0, 35.0),
                            )
                        )

    if include_arrows:
        markings.extend(
            generate_lane_arrow_decals(
                segment_ir,
                level_id,
                points_3d=clipped_pts,
                parent_key=base_key,
                parent=parent,
                s_window_m=(win_s0, win_s1),
                has_start_junction=has_start_junction_approach,
                has_end_junction=has_end_junction_approach,
                stop_lines=stop_lines,
                crosswalks=crosswalks,
                islands=islands,
                carriageway_index=carriageway_index,
                junction_blockers=junction_blockers,
                ignored_ids=ignored_ids,
            )
        )

    if include_bus_symbols:
        markings.extend(
            generate_bus_lane_decals(
                segment_ir,
                level_id,
                points_3d=clipped_pts,
                parent_key=base_key,
                parent=parent,
                s_window_m=(win_s0, win_s1),
                stop_lines=stop_lines,
                crosswalks=crosswalks,
                islands=islands,
                carriageway_index=carriageway_index,
                junction_blockers=junction_blockers,
                ignored_ids=ignored_ids,
            )
        )

    if include_wear_overlays and not segment_ir.bridge:
        markings.extend(
            generate_asphalt_wear_overlays(
                segment_ir,
                level_id,
                points_3d=clipped_pts,
                parent_key=base_key,
                parent=parent,
            )
        )

    return markings


def generate_asphalt_wear_overlays(
    segment_ir: RoadSegmentIR,
    level_id: str,
    *,
    points_3d: np.ndarray | None = None,
    z_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
    parent_key: str | None = None,
    parent: str = "road_network",
) -> list[dict[str, Any]]:
    """Emit deterministic Russian asphalt wear, wheel-rut, crack, and patch overlays.

    Overlays sit at ``renderPriority=8`` and ``decalBias=0.029``, strictly above
    base asphalt decals (``0.014..0.026``) and strictly below GOST markings
    (``0.034..0.040``). All referenced materials use verified BeamNG 0.41 DDS paths
    defined in :mod:`ivanovo2beam.roads.materials`.
    """
    if (
        not segment_ir.drivable
        or not segment_ir.paved
        or segment_ir.bridge
        or segment_ir.tunnel
        or segment_ir.surface not in {"asphalt", "paved"}
    ):
        return []

    from ivanovo2beam.roads.build import finalize_decal_nodes_3d

    pts = _segment_z_points(segment_ir, points_3d=points_3d, z_sampler=z_sampler)
    if pts.shape[0] < 2:
        return []
    _, total_len = _polyline_cum_len_xy(pts)
    if total_len < 20.0:
        return []

    base_key = parent_key or segment_ir.segment_id
    out: list[dict[str, Any]] = []
    seed = abs(int(segment_ir.osm_way_id) * 2654435761) & 0xFFFFFFFF

    # 1. Wheel-rut / tonal asphalt variation along major carriageways (trimmed 6 m clear of junctions)
    trim = min(6.0, total_len * 0.20)
    run_pts = slice_polyline_by_arc_length(pts, trim, total_len - trim)
    if run_pts.shape[0] >= 2:
        clean_run = finalize_decal_nodes_3d(run_pts, min_spacing_m=1.0, min_nodes=2, min_arc_len_m=8.0)
        if clean_run.shape[0] >= 2:
            if segment_ir.highway in {"motorway", "trunk", "primary", "secondary"}:
                mat = "m_asphalt_wear_ruts" if (seed % 3) != 0 else "m_asphalt_variation_overlay"
                tex_len = 22.0 if mat == "m_asphalt_wear_ruts" else 28.0
            elif segment_ir.highway in {"tertiary", "unclassified"}:
                mat = "m_asphalt_cracks_overlay" if (seed % 2) == 0 else "m_asphalt_damaged_overlay"
                tex_len = 16.0
            else:
                mat = "m_asphalt_variation_overlay"
                tex_len = 24.0
            wear_w = max(2.8, min(segment_ir.width_m * 0.86, segment_ir.width_m - 0.5))
            obj = _make_marking_decal(
                level_id,
                key=f"{base_key}_wear_base",
                nodes_xyz=clean_run,
                width_m=wear_w,
                material=mat,
                texture_length=tex_len,
                render_priority=WEAR_OVERLAY_RENDER_PRIORITY,
                parent=parent,
                bridge=False,
                oneway=segment_ir.oneway,
                improved_spline=False,
                distance_fade=(135.0, 40.0),
                decal_bias=WEAR_OVERLAY_DECAL_BIAS,
            )
            obj["startEndFade"] = [6.0, 6.0]
            out.append(obj)

    # 2. Periodic localized tar-sealed repair patches / crack strips on longer segments (>= 65 m)
    if total_len >= 65.0 and segment_ir.highway in {
        "trunk",
        "primary",
        "secondary",
        "tertiary",
        "unclassified",
        "residential",
    }:
        patch_spacing = 55.0 + float(seed % 25)
        s_cursor = 18.0 + float((seed >> 4) % 18)
        p_idx = 0
        while s_cursor + 12.0 <= total_len - 18.0 and p_idx < 6:
            p_len = 9.0 + float(((seed >> (p_idx + 2)) % 6))
            sub = slice_polyline_by_arc_length(pts, s_cursor, s_cursor + p_len)
            clean_sub = finalize_decal_nodes_3d(sub, min_spacing_m=0.5, min_nodes=2, min_arc_len_m=4.0)
            if clean_sub.shape[0] >= 2:
                use_joint = ((seed + p_idx) % 2) == 0
                p_mat = "m_asphalt_patch_strip" if use_joint else "m_asphalt_cracks_overlay"
                p_w = max(1.8, min(segment_ir.width_m * 0.62, 4.2))
                p_obj = _make_marking_decal(
                    level_id,
                    key=f"{base_key}_patch_{p_idx}",
                    nodes_xyz=clean_sub,
                    width_m=p_w,
                    material=p_mat,
                    texture_length=8.0 if use_joint else 12.0,
                    render_priority=WEAR_OVERLAY_RENDER_PRIORITY,
                    parent=parent,
                    bridge=False,
                    oneway=segment_ir.oneway,
                    improved_spline=False,
                    distance_fade=(110.0, 35.0),
                    decal_bias=WEAR_OVERLAY_DECAL_BIAS,
                )
                p_obj["startEndFade"] = [2.0, 2.0]
                out.append(p_obj)
                p_idx += 1
            s_cursor += patch_spacing

    return out


def _point_in_poly_or_near(x: float, y: float, poly_xy: Sequence[tuple[float, float]], margin_m: float = 0.35) -> bool:
    """Return True when ``(x, y)`` is inside or within ``margin_m`` of polygon ``poly_xy``."""
    n = len(poly_xy)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly_xy[i][0]), float(poly_xy[i][1])
        xj, yj = float(poly_xy[j][0]), float(poly_xy[j][1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        dx, dy = xj - xi, yj - yi
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 <= 1e-12 else max(0.0, min(1.0, ((x - xi) * dx + (y - yi) * dy) / l2))
        if math.hypot(x - (xi + t * dx), y - (yi + t * dy)) <= margin_m:
            return True
        j = i
    return inside


def _stencil_hits_obstacle(
    pts_3d: np.ndarray,
    segment_ir: RoadSegmentIR,
    *,
    islands: Sequence[IslandIR] = (),
    junction_blockers: Sequence[tuple[float, float, float]] | None = None,
    carriageway_index: CarriagewayIndex | None = None,
    ignored_ids: frozenset[int] | set[int] | None = None,
    half_width_m: float = 0.6,
) -> bool:
    """Return True if any sample along ``pts_3d`` hits an island, junction box, or crossing carriageway."""
    if pts_3d.shape[0] < 2:
        return True
    mid = 0.5 * (pts_3d[0] + pts_3d[-1])
    samples = [pts_3d[0], mid, pts_3d[-1]]
    dx = float(pts_3d[-1, 0] - pts_3d[0, 0])
    dy = float(pts_3d[-1, 1] - pts_3d[0, 1])
    dl = math.hypot(dx, dy) or 1.0
    tx, ty = dx / dl, dy / dl

    for pt in samples:
        px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
        for isl in islands:
            if _point_in_poly_or_near(px, py, isl.polygon_xy, margin_m=half_width_m):
                return True
        if junction_blockers:
            for jx, jy, jr in junction_blockers:
                if (px - jx) ** 2 + (py - jy) ** 2 < (jr + half_width_m) ** 2:
                    return True
        if carriageway_index is not None and carriageway_index.is_blocked(
            px,
            py,
            margin_m=1.2,
            tangent=(tx, ty),
            owner_id=segment_ir.osm_way_id,
            layer=segment_ir.layer,
            z=pz,
            cut_parallel_inside=False,
            ignored_ids=ignored_ids,
            caller_highway=segment_ir.highway,
            skip_minor_crossings=True,
            end_cap_m=1.2,
        ):
            return True
    return False


def _ensure_min_nodes_for_bridge(pts_3d: np.ndarray, min_nodes: int = 3) -> np.ndarray:
    """Subdivide longest XY chords asymmetrically until at least ``min_nodes`` vertices exist."""
    arr = np.asarray(pts_3d, dtype=np.float64)
    while arr.shape[0] < min_nodes and arr.shape[0] >= 2:
        segs = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        idx = int(np.argmax(segs))
        seg_len = float(segs[idx])
        # Asymmetric split avoids landing dead-on symmetric 2.0 m bridge deck mid-span seams
        t = max(0.35, min(0.47, 0.5 - _BRIDGE_MIDPOINT_OFFSET_M / max(seg_len, 1.0)))
        mid = np.round(arr[idx] + t * (arr[idx + 1] - arr[idx]), 5)
        arr = np.insert(arr, idx + 1, mid, axis=0)
    return arr


def generate_lane_arrow_decals(
    segment_ir: RoadSegmentIR,
    level_id: str,
    *,
    points_3d: np.ndarray | None = None,
    z_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
    parent_key: str | None = None,
    parent: str = "road_network",
    s_window_m: tuple[float, float] | None = None,
    has_start_junction: bool = True,
    has_end_junction: bool = True,
    setback_m: float = 18.0,
    stop_lines: Sequence[StopLineIR] = (),
    crosswalks: Sequence[PedestrianCrossingIR] = (),
    islands: Sequence[IslandIR] = (),
    carriageway_index: CarriagewayIndex | None = None,
    junction_blockers: Sequence[tuple[float, float, float]] | None = None,
    ignored_ids: frozenset[int] | set[int] | None = None,
) -> list[dict[str, Any]]:
    """Emit GOST ``1.18`` lane-turn arrow ``DecalRoad`` stencils aligned to lane travel."""
    if _is_suppressed_segment(segment_ir) or segment_ir.length_m < MIN_ARROW_SEGMENT_LENGTH_M:
        return []

    from ivanovo2beam.roads.build import MIN_BRIDGE_NODES, _compute_polyline_normals, finalize_decal_nodes_3d

    pts = _segment_z_points(segment_ir, points_3d=points_3d, z_sampler=z_sampler)
    if pts.shape[0] < 2:
        return []
    _, local_len = _polyline_cum_len_xy(pts)
    if local_len < 15.0:
        return []

    win_s0 = float(s_window_m[0]) if s_window_m is not None else 0.0
    win_s1 = float(s_window_m[1]) if s_window_m is not None else win_s0 + local_len

    # Forward tangent at start/end of segment for matching stop-line directions
    fwd_start = pts[1, :2] - pts[0, :2]
    fwd_end = pts[-1, :2] - pts[-2, :2]

    def _barrier_setback(is_fwd: bool, base_setback: float) -> float:
        sb = base_setback
        ref_t = fwd_end if is_fwd else (-fwd_start)
        for sl in stop_lines:
            if sl.segment_id != segment_ir.segment_id:
                continue
            if sl.offset_from_junction_m <= 45.0:
                dot = float(sl.heading_xy[0] * ref_t[0] + sl.heading_xy[1] * ref_t[1])
                if dot >= 0.0:
                    sb = max(sb, float(sl.offset_from_junction_m) + 1.5)
        for cw in crosswalks:
            if cw.segment_id != segment_ir.segment_id:
                continue
            dist_from_junc = (segment_ir.length_m - cw.s_m) if is_fwd else cw.s_m
            if dist_from_junc <= 45.0:
                sb = max(sb, dist_from_junc + cw.width_m * 0.5 + 2.0)
        return sb

    arrow_len = 7.5 if segment_ir.speed_limit_kph > 60.0 else 5.0
    z_delta = 0.0 if segment_ir.bridge else 0.012
    base_key = parent_key or segment_ir.segment_id
    arrows: list[dict[str, Any]] = []

    for lane in segment_ir.lanes:
        if lane.direction not in {LaneDirection.FORWARD.value, LaneDirection.BACKWARD.value}:
            continue
        is_fwd = lane.direction == LaneDirection.FORWARD.value
        if segment_ir.oneway and not is_fwd:
            continue
        if is_fwd and not has_end_junction:
            continue
        if not is_fwd and not has_start_junction:
            continue

        is_explicit = (
            lane.turn_provenance is not None
            and lane.turn_provenance.confidence in {ConfidenceLevel.EXPLICIT, ConfidenceLevel.MANUAL_OVERRIDE}
        )
        if segment_ir.roundabout and not is_explicit:
            continue
        n_dir_lanes = segment_ir.lanes_forward if is_fwd else segment_ir.lanes_backward
        if not is_explicit and n_dir_lanes < 2:
            continue

        resolved = resolve_arrow_material(lane.turn_allowances)
        if resolved is None:
            continue
        arrow_kind, mat_name = resolved
        # Suppress inferred cross-curb/wrong-edge arrows (e.g. left-only in rightmost lane or right-only in leftmost lane)
        if not is_explicit and n_dir_lanes >= 2:
            if arrow_kind == "left" and lane.direction_index == n_dir_lanes - 1:
                continue
            if arrow_kind == "right" and lane.direction_index == 0:
                continue

        base_setback = min(max(10.0, setback_m), segment_ir.length_m * 0.35)
        eff_setback = _barrier_setback(is_fwd, base_setback)
        if is_fwd:
            s_tip = segment_ir.length_m - eff_setback
            s_tail = s_tip - arrow_len
        else:
            s_tip = eff_setback
            s_tail = s_tip + arrow_len

        s_lo = min(s_tail, s_tip)
        s_hi = max(s_tail, s_tip)
        if s_lo < max(3.0, win_s0 + 1.0) or s_hi > min(segment_ir.length_m - 3.0, win_s1 - 1.0):
            continue

        sub = slice_polyline_by_arc_length(
            pts,
            s_lo - win_s0,
            s_hi - win_s0,
            reverse=(not is_fwd),
        )
        if sub.shape[0] < 2:
            continue

        lane_off = _lane_center_offset(segment_ir, lane)
        arrow_w = max(0.9, min(1.8, lane.width_m * 0.55))
        # Never place an arrow whose lateral extent spills outside the carriageway onto a curb
        if abs(lane_off) + arrow_w * 0.45 > segment_ir.half_width_m + 0.05:
            continue
        sub_normals = _compute_polyline_normals(sub)
        # Note: if reversed (backward lane), sub's left-normal is opposite to forward left-normal,
        # so project onto forward left-normal via sign = 1 if is_fwd else -1!
        norm_sign = 1.0 if is_fwd else -1.0
        arrow_pts = np.column_stack(
            (
                sub[:, 0] + (lane_off * norm_sign) * sub_normals[:, 0],
                sub[:, 1] + (lane_off * norm_sign) * sub_normals[:, 1],
                sub[:, 2] + z_delta,
            )
        )

        clean_arrow = finalize_decal_nodes_3d(
            arrow_pts,
            min_spacing_m=0.5 if segment_ir.bridge else _MIN_NODE_DIST_M,
            reversal_dot=_OFFSET_STRIP_REVERSAL_DOT,
            min_nodes=2,
            min_arc_len_m=1.0,
        )
        if clean_arrow.shape[0] < 2:
            continue
        # Verify offset arrow stays aligned forward along travel chord (never folded backwards or skewed into curbs)
        c_dx = float(sub[-1, 0] - sub[0, 0])
        c_dy = float(sub[-1, 1] - sub[0, 1])
        c_len = math.hypot(c_dx, c_dy)
        a_dx = float(clean_arrow[-1, 0] - clean_arrow[0, 0])
        a_dy = float(clean_arrow[-1, 1] - clean_arrow[0, 1])
        a_len = math.hypot(a_dx, a_dy)
        if c_len <= 1e-3 or a_len < 0.65 * arrow_len or a_len > 1.35 * arrow_len:
            continue
        if (a_dx * c_dx + a_dy * c_dy) / (a_len * c_len) < 0.85:
            continue
        # Verify all arrow vertices stay laterally inside the carriageway half-width
        max_lat_allow = segment_ir.half_width_m - arrow_w * 0.40 + 0.08
        if any(
            _project_xy_arc_length(sub[:, :2], float(pt[0]), float(pt[1]))[1] > max_lat_allow
            for pt in (clean_arrow[0], clean_arrow[-1])
        ):
            continue
        if _stencil_hits_obstacle(
            clean_arrow,
            segment_ir,
            islands=islands,
            junction_blockers=junction_blockers,
            carriageway_index=carriageway_index,
            ignored_ids=ignored_ids,
            half_width_m=arrow_w * 0.5,
        ):
            continue
        if segment_ir.bridge and clean_arrow.shape[0] < MIN_BRIDGE_NODES:
            clean_arrow = _ensure_min_nodes_for_bridge(clean_arrow, MIN_BRIDGE_NODES)
        arrows.append(
            _make_marking_decal(
                level_id,
                key=f"{base_key}_arrow_l{lane.index}",
                nodes_xyz=clean_arrow,
                width_m=arrow_w,
                material=mat_name,
                texture_length=arrow_len,
                render_priority=TRANSVERSE_MARKING_RENDER_PRIORITY,
                parent=parent,
                bridge=segment_ir.bridge,
                oneway=True,
                improved_spline=False,
                distance_fade=(120.0, 40.0),
            )
        )

    return arrows


def generate_bus_lane_decals(
    segment_ir: RoadSegmentIR,
    level_id: str,
    *,
    points_3d: np.ndarray | None = None,
    z_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
    parent_key: str | None = None,
    parent: str = "road_network",
    s_window_m: tuple[float, float] | None = None,
    spacing_m: float = 55.0,
    stop_lines: Sequence[StopLineIR] = (),
    crosswalks: Sequence[PedestrianCrossingIR] = (),
    islands: Sequence[IslandIR] = (),
    carriageway_index: CarriagewayIndex | None = None,
    junction_blockers: Sequence[tuple[float, float, float]] | None = None,
    ignored_ids: frozenset[int] | set[int] | None = None,
) -> list[dict[str, Any]]:
    """Emit GOST ``1.23.1`` Cyrillic ``А`` stencils on dedicated bus lanes."""
    if _is_suppressed_segment(segment_ir):
        return []
    bus_lanes = [lane for lane in segment_ir.lanes if lane.is_bus_lane]
    bus_zones = [z for z in segment_ir.marking_zones if z.gost_code == "1.23.1"]
    if not bus_lanes and not bus_zones:
        return []

    from ivanovo2beam.roads.build import MIN_BRIDGE_NODES, _compute_polyline_normals, finalize_decal_nodes_3d

    pts = _segment_z_points(segment_ir, points_3d=points_3d, z_sampler=z_sampler)
    if pts.shape[0] < 2:
        return []
    _, local_len = _polyline_cum_len_xy(pts)
    win_s0 = float(s_window_m[0]) if s_window_m is not None else 0.0
    win_s1 = float(s_window_m[1]) if s_window_m is not None else win_s0 + local_len

    stencil_len = 3.0
    z_delta = 0.0 if segment_ir.bridge else 0.012
    base_key = parent_key or segment_ir.segment_id
    out: list[dict[str, Any]] = []

    def _s_overlaps_transverse(s_a: float, s_b: float) -> bool:
        for cw in crosswalks:
            if cw.segment_id == segment_ir.segment_id:
                hw = cw.width_m * 0.5 + 1.5
                if s_b >= cw.s_m - hw and s_a <= cw.s_m + hw:
                    return True
        for sl in stop_lines:
            if sl.segment_id == segment_ir.segment_id:
                # Stop line near start or end
                for s_sl in (sl.offset_from_junction_m, segment_ir.length_m - sl.offset_from_junction_m):
                    if s_b >= s_sl - 1.5 and s_a <= s_sl + 1.5:
                        return True
        return False

    for lane in bus_lanes:
        is_fwd = lane.direction != LaneDirection.BACKWARD.value
        lane_off = _lane_center_offset(segment_ir, lane)
        norm_sign = 1.0 if is_fwd else -1.0
        stencil_w = max(0.9, min(1.4, lane.width_m * 0.45))

        s_cursor = max(win_s0 + 10.0, 10.0)
        seq = 0
        while s_cursor + stencil_len <= win_s1 - 10.0:
            if _s_overlaps_transverse(s_cursor, s_cursor + stencil_len):
                s_cursor += spacing_m
                continue
            sub = slice_polyline_by_arc_length(
                pts,
                s_cursor - win_s0,
                (s_cursor + stencil_len) - win_s0,
                reverse=(not is_fwd),
            )
            if sub.shape[0] >= 2:
                sub_normals = _compute_polyline_normals(sub)
                bus_pts = np.column_stack(
                    (
                        sub[:, 0] + (lane_off * norm_sign) * sub_normals[:, 0],
                        sub[:, 1] + (lane_off * norm_sign) * sub_normals[:, 1],
                        sub[:, 2] + z_delta,
                    )
                )
                clean_bus = finalize_decal_nodes_3d(
                    bus_pts,
                    min_spacing_m=0.5 if segment_ir.bridge else _MIN_NODE_DIST_M,
                    reversal_dot=_OFFSET_STRIP_REVERSAL_DOT,
                    min_nodes=2,
                    min_arc_len_m=1.0,
                )
                if clean_bus.shape[0] < 2 or _stencil_hits_obstacle(
                    clean_bus,
                    segment_ir,
                    islands=islands,
                    junction_blockers=junction_blockers,
                    carriageway_index=carriageway_index,
                    ignored_ids=ignored_ids,
                    half_width_m=stencil_w * 0.5,
                ):
                    s_cursor += spacing_m
                    continue
                if segment_ir.bridge and clean_bus.shape[0] < MIN_BRIDGE_NODES:
                    clean_bus = _ensure_min_nodes_for_bridge(clean_bus, MIN_BRIDGE_NODES)
                out.append(
                    _make_marking_decal(
                        level_id,
                        key=f"{base_key}_bus_a_l{lane.index}_{seq}",
                        nodes_xyz=clean_bus,
                        width_m=stencil_w,
                        material="m_marking_bus_A",
                        texture_length=stencil_len,
                        render_priority=TRANSVERSE_MARKING_RENDER_PRIORITY,
                        parent=parent,
                        bridge=segment_ir.bridge,
                        oneway=True,
                        improved_spline=False,
                        distance_fade=(120.0, 40.0),
                    )
                )
                seq += 1
            s_cursor += spacing_m

    return out


def _sample_transverse_ribbon(
    cx: float,
    cy: float,
    heading_xy: tuple[float, float],
    half_span_m: float,
    *,
    bridge: bool,
    z_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
    default_z: float = 0.0,
) -> np.ndarray:
    """Build a transverse 3D polyline from right-of-heading to left-of-heading."""
    hx, hy = float(heading_xy[0]), float(heading_xy[1])
    hl = math.hypot(hx, hy) or 1.0
    hx, hy = hx / hl, hy / hl
    left_nx, left_ny = -hy, hx

    n_pts = max(2, math.ceil((2.0 * half_span_m) / 2.0) + 1)
    offsets = np.linspace(-half_span_m, half_span_m, n_pts)
    xy = np.column_stack((cx + offsets * left_nx, cy + offsets * left_ny))
    if z_sampler is not None:
        zs = np.asarray(z_sampler(xy), dtype=np.float64)
    else:
        zs = np.full(n_pts, default_z, dtype=np.float64)
    if bridge:
        zs = zs + BRIDGE_DECAL_Z_OFFSET_M
    else:
        zs = zs + 0.012
    return np.column_stack((xy, zs))


def _effective_carriageway_half_width(
    segment_ir: RoadSegmentIR | None,
    carriageway_width_m: float | None = None,
) -> float:
    """Return rendered carriageway half-width, clamping inferred 3.75 m/lane widths to 3.50 m/lane."""
    if carriageway_width_m is not None and math.isfinite(carriageway_width_m) and carriageway_width_m > 0.0:
        return 0.5 * float(carriageway_width_m)
    if segment_ir is None:
        return 3.5
    width_m = float(segment_ir.width_m)
    n_lanes = max(1, int(segment_ir.total_lanes))
    prov = segment_ir.provenance or {}
    w_prov = prov.get("width_m") if isinstance(prov, dict) else None
    is_explicit_w = w_prov is not None and w_prov.confidence in {
        ConfidenceLevel.EXPLICIT,
        ConfidenceLevel.MANUAL_OVERRIDE,
    }
    if not is_explicit_w and n_lanes >= 2:
        # semantics.py uses _HIGHWAY_LANE_WIDTH_M = 3.75 while network.py renders 3.50 m/lane;
        # clamp inferred highway lane widths so crosswalks never spill over the asphalt edge.
        net_w = max(4.5, n_lanes * 3.50)
        if net_w < width_m <= n_lanes * 3.85:
            width_m = net_w
    return max(1.0, 0.5 * width_m)


def _local_tangent_on_segment(
    segment_ir: RoadSegmentIR | None,
    xy: tuple[float, float],
    fallback_heading_xy: tuple[float, float],
    *,
    window_m: float = 1.5,
) -> tuple[float, float, float, float]:
    """Project ``xy`` onto ``segment_ir`` and return ``(cx, cy, tx, ty)`` with local tangent.

    Preserves the sign of ``fallback_heading_xy`` so directional markings (e.g. ``1.13``
    yield-triangle tips pointing at approaching drivers) keep their approach orientation.
    """
    fx, fy = float(fallback_heading_xy[0]), float(fallback_heading_xy[1])
    fl = math.hypot(fx, fy)
    if fl > 1e-9:
        fx, fy = fx / fl, fy / fl
    else:
        fx, fy = 1.0, 0.0
    px0, py0 = float(xy[0]), float(xy[1])

    if segment_ir is None:
        return px0, py0, fx, fy
    pts = np.asarray(segment_ir.points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return px0, py0, fx, fy

    cum, total_len = _polyline_cum_len_xy(pts)
    if total_len < 1e-6:
        return px0, py0, fx, fy

    s_hit, d_hit = _project_xy_arc_length(pts, px0, py0)
    snap_lim = max(float(segment_ir.width_m) + 3.0, 12.0)
    if d_hit > snap_lim:
        return px0, py0, fx, fy

    def _pt_at_s(s_val: float) -> tuple[float, float]:
        sc = max(0.0, min(total_len, float(s_val)))
        idx = int(np.searchsorted(cum, sc, side="right")) - 1
        idx = max(0, min(pts.shape[0] - 2, idx))
        s0, s1 = float(cum[idx]), float(cum[idx + 1])
        denom = s1 - s0
        t = 0.0 if denom <= 1e-9 else (sc - s0) / denom
        return (
            float(pts[idx, 0] + t * (pts[idx + 1, 0] - pts[idx, 0])),
            float(pts[idx, 1] + t * (pts[idx + 1, 1] - pts[idx, 1])),
        )

    cx, cy = _pt_at_s(s_hit)
    w = min(float(window_m), max(0.5, total_len * 0.5))
    ax, ay = _pt_at_s(s_hit - w)
    bx, by = _pt_at_s(s_hit + w)
    tx, ty = bx - ax, by - ay
    tl = math.hypot(tx, ty)
    if tl <= 1e-6:
        return cx, cy, fx, fy
    tx, ty = tx / tl, ty / tl
    if tx * fx + ty * fy < 0.0:
        tx, ty = -tx, -ty
    return cx, cy, tx, ty


def _point_inside_crossing_road(
    px: float,
    py: float,
    heading_xy: tuple[float, float],
    owner_osm_way_id: int,
    other_segments: Sequence[RoadSegmentIR],
    *,
    margin_m: float = _CROSSING_ROAD_MARGIN_M,
) -> bool:
    """Return ``True`` if ``(px, py)`` sits inside a non-collinear crossing road carriageway."""
    hx, hy = float(heading_xy[0]), float(heading_xy[1])
    hl = math.hypot(hx, hy) or 1.0
    hx, hy = hx / hl, hy / hl
    for other in other_segments:
        if other.osm_way_id == owner_osm_way_id or _is_suppressed_segment(other):
            continue
        pts = np.asarray(other.points_xy, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2:
            continue
        o_hw = _effective_carriageway_half_width(other)
        for i in range(pts.shape[0] - 1):
            ax, ay = float(pts[i, 0]), float(pts[i, 1])
            bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            dx, dy = bx - ax, by - ay
            len2 = dx * dx + dy * dy
            if len2 <= 1e-6:
                continue
            raw_t = ((px - ax) * dx + (py - ay) * dy) / len2
            if raw_t < -0.05 or raw_t > 1.05:
                continue
            t = max(0.0, min(1.0, raw_t))
            qx, qy = ax + t * dx, ay + t * dy
            dist = math.hypot(px - qx, py - qy)
            if dist < o_hw + margin_m:
                sl = math.sqrt(len2)
                otx, oty = dx / sl, dy / sl
                if abs(hx * otx + hy * oty) < 0.85:
                    return True
    return False


def generate_stop_line_decal(
    stop_line: StopLineIR,
    segment_ir: RoadSegmentIR | None,
    level_id: str,
    *,
    z_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
    default_z: float = 0.0,
    parent: str = "road_network",
    bridge_override: bool | None = None,
    carriageway_width_m: float | None = None,
) -> dict[str, Any] | None:
    """Emit a GOST ``1.12`` stop line or ``1.13`` yield-triangle line DecalRoad."""
    if segment_ir is not None and _is_suppressed_segment(segment_ir):
        return None
    from ivanovo2beam.roads.build import finalize_decal_nodes_3d

    is_bridge = bool(bridge_override) if bridge_override is not None else (bool(segment_ir.bridge) if segment_ir is not None else False)
    if segment_ir is not None:
        _, _, local_hx, local_hy = _local_tangent_on_segment(
            segment_ir,
            stop_line.xy,
            stop_line.heading_xy,
        )
        eff_heading = (local_hx, local_hy)
        # Always project onto incoming approach lanes ONLY (never bleeding across the centerline
        # into oncoming traffic, even when StopLineIR.xy lies on the road centerline).
        (bar_cx, bar_cy), bar_span_w = compute_incoming_stop_line_geometry(
            segment_ir,
            stop_line.xy,
            eff_heading,
        )
        eff_hw = _effective_carriageway_half_width(segment_ir, carriageway_width_m)
        max_half_span = max(0.55, eff_hw - 0.15)
        half_span = min(max_half_span, max(0.55, bar_span_w * 0.5))
    else:
        eff_heading = stop_line.heading_xy
        bar_cx, bar_cy = float(stop_line.xy[0]), float(stop_line.xy[1])
        half_span = max(1.1, float(stop_line.width_m) * 0.5 - 0.12)
    pts = _sample_transverse_ribbon(
        bar_cx,
        bar_cy,
        eff_heading,
        half_span,
        bridge=is_bridge,
        z_sampler=z_sampler,
        default_z=default_z,
    )
    clean_pts = finalize_decal_nodes_3d(pts, min_spacing_m=_MIN_NODE_DIST_M, min_nodes=2, min_arc_len_m=1.0)
    if clean_pts.shape[0] < 2:
        return None
    if is_bridge and clean_pts.shape[0] < 3:
        clean_pts = _ensure_min_nodes_for_bridge(clean_pts, 3)
    is_yield = stop_line.gost_code == "1.13"
    material = "m_marking_yield_triangles" if is_yield else "m_marking_stopline"
    bar_width = 0.50 if is_yield else 0.40
    tex_len = 0.65 if is_yield else 1.0
    return _make_marking_decal(
        level_id,
        key=f"gost_{stop_line.stop_line_id}",
        nodes_xyz=clean_pts,
        width_m=bar_width,
        material=material,
        texture_length=tex_len,
        render_priority=TRANSVERSE_MARKING_RENDER_PRIORITY,
        parent=parent,
        bridge=is_bridge,
        improved_spline=False,
        distance_fade=(120.0, 40.0),
    )


def generate_crosswalk_decal(
    crossing: PedestrianCrossingIR,
    segment_ir: RoadSegmentIR | None,
    level_id: str,
    *,
    z_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
    default_z: float = 0.0,
    parent: str = "road_network",
    bridge_override: bool | None = None,
    carriageway_width_m: float | None = None,
) -> dict[str, Any] | None:
    """Emit a GOST ``1.14.1`` / ``1.14.2`` zebra crosswalk DecalRoad."""
    if not crossing.has_zebra:
        return None
    if segment_ir is not None and _is_suppressed_segment(segment_ir):
        return None
    from ivanovo2beam.roads.build import finalize_decal_nodes_3d

    is_bridge = bool(bridge_override) if bridge_override is not None else (bool(segment_ir.bridge) if segment_ir is not None else False)
    cw_cx, cw_cy, cw_hx, cw_hy = _local_tangent_on_segment(
        segment_ir,
        crossing.xy,
        crossing.heading_xy,
    )
    eff_hw = _effective_carriageway_half_width(segment_ir, carriageway_width_m)
    half_span = max(1.0, eff_hw - _CROSSWALK_EDGE_CLEARANCE_M)
    pts = _sample_transverse_ribbon(
        cw_cx,
        cw_cy,
        (cw_hx, cw_hy),
        half_span,
        bridge=is_bridge,
        z_sampler=z_sampler,
        default_z=default_z,
    )
    clean_pts = finalize_decal_nodes_3d(pts, min_spacing_m=_MIN_NODE_DIST_M, min_nodes=2, min_arc_len_m=1.0)
    if clean_pts.shape[0] < 2:
        return None
    if is_bridge and clean_pts.shape[0] < 3:
        clean_pts = _ensure_min_nodes_for_bridge(clean_pts, 3)

    raw_tags = crossing.provenance.raw_tags if crossing.provenance else {}
    mark_tag = str(raw_tags.get("crossing:markings", "")).strip().lower()
    is_high_vis_role = (
        segment_ir is not None
        and (segment_ir.role in {"highway", "arterial", "collector"} or segment_ir.total_lanes >= 4)
    )
    is_bicolour = (
        ("bicolour" in mark_tag)
        or ("bicolor" in mark_tag)
        or ("yellow" in mark_tag)
        or (crossing.has_signals and is_high_vis_role)
    )
    material = "m_marking_zebra_bicolour" if is_bicolour else "m_marking_zebra_white"
    tex_len = 2.0 if is_bicolour else 1.0
    stripe_len = 6.0 if crossing.gost_code == "1.14.2" else max(4.0, float(crossing.width_m))

    return _make_marking_decal(
        level_id,
        key=f"gost_{crossing.crossing_id}",
        nodes_xyz=clean_pts,
        width_m=stripe_len,
        material=material,
        texture_length=tex_len,
        render_priority=TRANSVERSE_MARKING_RENDER_PRIORITY,
        parent=parent,
        bridge=is_bridge,
        improved_spline=False,
        distance_fade=(135.0, 45.0),
    )


def generate_island_decals(
    island: IslandIR,
    level_id: str,
    *,
    z_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
    default_z: float = 0.0,
    bridge: bool = False,
    parent: str = "road_network",
) -> list[dict[str, Any]]:
    """Emit GOST ``1.16.x`` channelizing island (diagonal hatch fill + ``1.1`` border)."""
    if len(island.polygon_xy) < 3:
        return []

    from ivanovo2beam.roads.build import finalize_decal_nodes_3d, sanitize_road_nodes

    poly = sanitize_road_nodes(np.asarray(island.polygon_xy, dtype=np.float64), min_spacing_m=_MIN_NODE_DIST_M)
    if poly.shape[0] < 3:
        return []
    # Build tapered centerline along major span from vertex 0 (apex) to opposite base midpoint
    apex = poly[0]
    rest = poly[1:]
    base_mid = rest.mean(axis=0)
    axis = base_mid - apex
    axis_len = float(math.hypot(float(axis[0]), float(axis[1])))
    if axis_len < 1.0:
        return []
    ux, uy = float(axis[0]) / axis_len, float(axis[1]) / axis_len
    nx, ny = -uy, ux

    # Compute perpendicular half-widths of the polygon at uniform stations along [0, axis_len]
    ts = np.linspace(0.05, 0.95, 4)
    spine_xy = np.column_stack((apex[0] + ts * axis[0], apex[1] + ts * axis[1]))
    # Project polygon edges to find transverse span at each station
    widths: list[float] = []
    n_verts = poly.shape[0]
    for t_val in ts:
        s_target = t_val * axis_len
        cross_vals: list[float] = []
        for i in range(n_verts):
            p_a = poly[i]
            p_b = poly[(i + 1) % n_verts]
            sa = float((p_a[0] - apex[0]) * ux + (p_a[1] - apex[1]) * uy)
            sb = float((p_b[0] - apex[0]) * ux + (p_b[1] - apex[1]) * uy)
            if (sa <= s_target <= sb) or (sb <= s_target <= sa):
                denom = sb - sa
                frac = 0.0 if abs(denom) < 1e-6 else (s_target - sa) / denom
                px = float(p_a[0] + frac * (p_b[0] - p_a[0]))
                py = float(p_a[1] + frac * (p_b[1] - p_a[1]))
                cross_vals.append(float((px - apex[0]) * nx + (py - apex[1]) * ny))
        w = (max(cross_vals) - min(cross_vals)) if len(cross_vals) >= 2 else 0.4
        widths.append(max(0.25, w))

    z_off = BRIDGE_DECAL_Z_OFFSET_M if bridge else 0.012
    spine_z = (
        np.asarray(z_sampler(spine_xy), dtype=np.float64)
        if z_sampler is not None
        else np.full(spine_xy.shape[0], default_z, dtype=np.float64)
    ) + z_off
    spine_xyz = np.round(np.column_stack((spine_xy, spine_z)), 5)
    # Keep widths aligned if spine vertices are closer than _MIN_NODE_DIST_M
    spine_deltas = np.diff(spine_xyz[:, :2], axis=0)
    if spine_deltas.shape[0] == 0 or float(np.min(np.hypot(spine_deltas[:, 0], spine_deltas[:, 1]))) < _MIN_NODE_DIST_M:
        spine_xyz = np.vstack((spine_xyz[0], spine_xyz[-1]))
        widths = [widths[0], widths[-1]]

    close_poly = poly
    if math.hypot(float(close_poly[-1, 0] - close_poly[0, 0]), float(close_poly[-1, 1] - close_poly[0, 1])) < _MIN_NODE_DIST_M:
        close_poly = close_poly[:-1]
    if close_poly.shape[0] < 3:
        return []
    border_xy = np.vstack((close_poly, close_poly[:1]))
    border_z = (
        np.asarray(z_sampler(border_xy), dtype=np.float64)
        if z_sampler is not None
        else np.full(border_xy.shape[0], default_z, dtype=np.float64)
    ) + z_off + 0.002
    border_xyz = finalize_decal_nodes_3d(
        np.column_stack((border_xy, border_z)),
        min_spacing_m=_MIN_NODE_DIST_M,
        reversal_dot=_OFFSET_STRIP_REVERSAL_DOT,
        min_nodes=3 if bridge else 2,
        min_arc_len_m=1.0,
    )
    if border_xyz.shape[0] < 2:
        return []

    return [
        _make_marking_decal(
            level_id,
            key=f"gost_{island.island_id}_fill",
            nodes_xyz=spine_xyz,
            width_m=widths,
            material="m_marking_island_hatch",
            texture_length=1.6,
            render_priority=TRANSVERSE_MARKING_RENDER_PRIORITY,
            parent=parent,
            bridge=bridge,
            improved_spline=False,
            distance_fade=(130.0, 40.0),
        ),
        _make_marking_decal(
            level_id,
            key=f"gost_{island.island_id}_border",
            nodes_xyz=border_xyz,
            width_m=0.15,
            material="m_line_white",
            texture_length=6.4,
            render_priority=CENTER_LINE_RENDER_PRIORITY,
            parent=parent,
            bridge=bridge,
            improved_spline=False,
            distance_fade=(130.0, 40.0),
            decal_bias=TRANSVERSE_MARKING_DECAL_BIAS,
        ),
    ]


def match_segment_irs_for_piece(
    obj_nodes: np.ndarray,
    candidates: Sequence[RoadSegmentIR],
) -> list[tuple[RoadSegmentIR, np.ndarray, tuple[float, float]]]:
    """Match a sliced ``DecalRoad`` polyline to overlapping ``RoadSegmentIR`` chunks.

    Returns ``[(segment_ir, piece_points_3d, (s0_m, s1_m)), ...]`` where
    ``(s0_m, s1_m)`` is the arc-length window on ``segment_ir``.
    """
    pts = np.asarray(obj_nodes, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2 or not candidates:
        return []
    _, obj_len = _polyline_cum_len_xy(pts)
    if obj_len < 1.0:
        return []

    if len(candidates) == 1:
        seg = candidates[0]
        s0, d0 = _project_xy_arc_length(seg.points_xy, float(pts[0, 0]), float(pts[0, 1]))
        s1, d1 = _project_xy_arc_length(seg.points_xy, float(pts[-1, 0]), float(pts[-1, 1]))
        tol = max(8.0, seg.width_m)
        if d0 <= tol and d1 <= tol:
            if s1 > s0 + 0.5:
                return [(seg, pts, (s0, s1))]
            if s0 > s1 + 0.5:
                # Reversed piece relative to canonical seg.points_xy (e.g. unreversed oneway=-1)
                return [(seg, pts[::-1].copy(), (s1, s0))]
        return [(seg, pts, (0.0, min(seg.length_m, obj_len)))]

    matched: list[tuple[RoadSegmentIR, np.ndarray, tuple[float, float]]] = []
    for seg in candidates:
        if seg.points_xy.shape[0] < 2:
            continue
        obj_s0, d0 = _project_xy_arc_length(pts[:, :2], float(seg.points_xy[0, 0]), float(seg.points_xy[0, 1]))
        obj_s1, d1 = _project_xy_arc_length(pts[:, :2], float(seg.points_xy[-1, 0]), float(seg.points_xy[-1, 1]))
        if abs(obj_s1 - obj_s0) <= 1.0:
            continue
        reversed_piece = obj_s1 < obj_s0
        lo_s = min(obj_s0, obj_s1)
        hi_s = max(obj_s0, obj_s1)
        mid_s = 0.5 * (lo_s + hi_s)
        mid_pt = slice_polyline_by_arc_length(pts, max(0.0, mid_s - 0.1), min(obj_len, mid_s + 0.1))
        if mid_pt.shape[0] == 0:
            continue
        _, d_mid = _project_xy_arc_length(seg.points_xy, float(mid_pt[0, 0]), float(mid_pt[0, 1]))
        tol = max(6.0, seg.width_m)
        if d_mid > tol and min(d0, d1) > tol:
            continue
        sub_pts = slice_polyline_by_arc_length(pts, lo_s, hi_s, reverse=reversed_piece)
        if sub_pts.shape[0] < 2:
            continue
        seg_s0, _ = _project_xy_arc_length(seg.points_xy, float(sub_pts[0, 0]), float(sub_pts[0, 1]))
        seg_s1, _ = _project_xy_arc_length(seg.points_xy, float(sub_pts[-1, 0]), float(sub_pts[-1, 1]))
        if seg_s1 > seg_s0 + 0.5:
            matched.append((seg, sub_pts, (seg_s0, seg_s1)))
    return matched


def _points_on_bridge_deck(
    points_xy: np.ndarray,
    bridge_decks: Sequence[tuple[np.ndarray, float]],
) -> bool:
    """Return ``True`` only when every XY point lies strictly inside a bridge deck footprint."""
    if not bridge_decks or points_xy.ndim != 2 or points_xy.shape[0] == 0:
        return False
    for k in range(points_xy.shape[0]):
        px, py = float(points_xy[k, 0]), float(points_xy[k, 1])
        inside_any = False
        for seg_xy, half_w in bridge_decks:
            for i in range(seg_xy.shape[0] - 1):
                ax, ay = float(seg_xy[i, 0]), float(seg_xy[i, 1])
                bx, by = float(seg_xy[i + 1, 0]), float(seg_xy[i + 1, 1])
                dx, dy = bx - ax, by - ay
                len2 = dx * dx + dy * dy
                if len2 <= 1e-9:
                    continue
                raw_t = ((px - ax) * dx + (py - ay) * dy) / len2
                if raw_t < 0.0 or raw_t > 1.0:
                    continue
                cx = ax + raw_t * dx
                cy = ay + raw_t * dy
                if math.hypot(px - cx, py - cy) <= half_w:
                    inside_any = True
                    break
            if inside_any:
                break
        if not inside_any:
            return False
    return True


def generate_junction_gost_markings(
    network_ir: RoadNetworkIR,
    level_id: str,
    *,
    exported_osm_ids: set[int] | frozenset[int] | None = None,
    z_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
    parent: str = "road_network",
    carriageway_widths_by_osm_id: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    """Emit stop/yield lines, zebra crosswalks, and gore islands for ``network_ir``."""
    out: list[dict[str, Any]] = []
    emitted_keys: set[str] = set()

    bridge_decks: list[tuple[np.ndarray, float]] = [
        (np.asarray(seg.points_xy, dtype=np.float64), float(seg.half_width_m) + 0.55)
        for seg in network_ir.segments
        if seg.bridge and seg.points_xy.shape[0] >= 2
    ]

    def _seg_exported(seg: RoadSegmentIR | None) -> bool:
        if seg is None:
            return False
        if exported_osm_ids is not None and seg.osm_way_id not in exported_osm_ids:
            return False
        return not _is_suppressed_segment(seg)

    def _cw_width_for(seg: RoadSegmentIR | None) -> float | None:
        if seg is None or carriageway_widths_by_osm_id is None:
            return None
        return carriageway_widths_by_osm_id.get(seg.osm_way_id)

    # Emit crosswalks first (deduplicated) so stop/yield lines enforce >= 1.0 m clearance.
    emitted_crosswalks: list[tuple[float, float, float, float]] = []
    emitted_cw_meta: list[tuple[float, float, float, float, float, float, int]] = []
    cw_objects: list[dict[str, Any]] = []
    for cw in network_ir.crosswalks:
        seg = network_ir.get_segment(cw.segment_id)
        if not _seg_exported(seg):
            continue
        cw_cx, cw_cy, hx, hy = _local_tangent_on_segment(seg, cw.xy, cw.heading_xy)
        # Deduplicate overlapping crosswalk decals mapped to adjacent OSM ways / dual nodes
        is_dup = False
        for ex, ey, ehx, ehy in emitted_crosswalks:
            if math.hypot(cw_cx - ex, cw_cy - ey) < 6.0 and abs(hx * ehx + hy * ehy) >= 0.70:
                is_dup = True
                break
        if is_dup:
            continue
        cw_on_bridge = False
        if seg is not None and seg.bridge:
            cw_on_bridge = _points_on_bridge_deck(
                np.array([[cw_cx, cw_cy]], dtype=np.float64),
                bridge_decks,
            )
        obj = generate_crosswalk_decal(
            cw,
            seg,
            level_id,
            z_sampler=z_sampler,
            parent=parent,
            bridge_override=cw_on_bridge,
            carriageway_width_m=_cw_width_for(seg),
        )
        if obj is not None and obj["name"] not in emitted_keys:
            emitted_keys.add(str(obj["name"]))
            emitted_crosswalks.append((cw_cx, cw_cy, hx, hy))
            nds = obj["nodes"]
            cw_len = float(nds[0][3]) if nds else max(4.0, float(cw.width_m))
            eff_hw = _effective_carriageway_half_width(seg, _cw_width_for(seg))
            emitted_cw_meta.append(
                (cw_cx, cw_cy, hx, hy, cw_len * 0.5, max(1.0, eff_hw - _CROSSWALK_EDGE_CLEARANCE_M), seg.osm_way_id if seg is not None else -1)
            )
            cw_objects.append(obj)

    def _sl_blocked(
        bar_cx: float,
        bar_cy: float,
        hx: float,
        hy: float,
        half_span: float,
        seg: RoadSegmentIR,
        other_segs: Sequence[RoadSegmentIR],
    ) -> bool:
        lnx, lny = -hy, hx
        check_pts = (
            (bar_cx, bar_cy),
            (bar_cx - half_span * lnx, bar_cy - half_span * lny),
            (bar_cx + half_span * lnx, bar_cy + half_span * lny),
        )
        for px, py in check_pts:
            if _point_inside_crossing_road(px, py, (hx, hy), seg.osm_way_id, other_segs):
                return True
        for cw_cx, cw_cy, cw_hx, cw_hy, cw_half_len, cw_half_w, cw_way_id in emitted_cw_meta:
            if cw_way_id != seg.osm_way_id and abs(hx * cw_hx + hy * cw_hy) < 0.70:
                continue
            if math.hypot(bar_cx - cw_cx, bar_cy - cw_cy) > cw_half_len + cw_half_w + 4.0:
                continue
            along = abs((bar_cx - cw_cx) * cw_hx + (bar_cy - cw_cy) * cw_hy)
            across = abs((bar_cx - cw_cx) * (-cw_hy) + (bar_cy - cw_cy) * cw_hx)
            if along < cw_half_len + _STOP_LINE_CROSSWALK_GAP_M and across < cw_half_w + half_span * 0.5:
                return True
        return False

    # Spatial bucket for fast crossing-road lookup around junctions
    seg_by_bbox: list[tuple[float, float, float, float, RoadSegmentIR]] = []
    for s in network_ir.segments:
        if _is_suppressed_segment(s) or s.points_xy.shape[0] < 2:
            continue
        pts = np.asarray(s.points_xy, dtype=np.float64)
        seg_by_bbox.append((float(pts[:, 0].min()), float(pts[:, 0].max()), float(pts[:, 1].min()), float(pts[:, 1].max()), s))

    for junc in network_ir.junctions:
        j_any_exported = any(
            _seg_exported(network_ir.get_segment(a.segment_id))
            for a in junc.approaches
        )
        if not j_any_exported:
            continue

        app_by_seg_id = {a.segment_id: a for a in junc.approaches}
        jx, jy = float(junc.xy[0]), float(junc.xy[1])
        pad = 25.0
        nearby_segs: list[RoadSegmentIR] = [
            s for x0, x1, y0, y1, s in seg_by_bbox
            if x0 <= jx + pad and x1 >= jx - pad and y0 <= jy + pad and y1 >= jy - pad
        ]

        for sl in junc.stop_lines:
            seg = network_ir.get_segment(sl.segment_id)
            if not _seg_exported(seg):
                continue
            app = app_by_seg_id.get(sl.segment_id)
            # GOST 1.13 yield triangles belong strictly on yield-controlled minor approaches.
            if sl.gost_code == "1.13" and app is not None and app.control == ControlType.MAIN.value:
                continue

            eff_sl = sl
            if seg is not None and seg.points_xy.shape[0] >= 2:
                pts_xy = np.asarray(seg.points_xy, dtype=np.float64)
                cum, seg_len = _polyline_cum_len_xy(pts_xy)
                _, _, local_hx, local_hy = _local_tangent_on_segment(seg, sl.xy, sl.heading_xy)
                (bar_cx, bar_cy), bar_span_w = compute_incoming_stop_line_geometry(seg, sl.xy, (local_hx, local_hy))
                eff_hw = _effective_carriageway_half_width(seg, _cw_width_for(seg))
                sl_half_span = min(max(0.55, eff_hw - _EDGE_LINE_INSET_M), max(0.55, bar_span_w * 0.5))

                if _sl_blocked(bar_cx, bar_cy, local_hx, local_hy, sl_half_span, seg, nearby_segs):
                    # Try pushing the stop/yield line upstream along the approach away from the junction.
                    if app is None:
                        continue
                    s_cur, _ = _project_xy_arc_length(pts_xy, float(sl.xy[0]), float(sl.xy[1]))
                    step_sign = -1.0 if app.at_end else 1.0
                    found_sl: StopLineIR | None = None
                    for shift_m in (1.5, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 15.0):
                        s_try = s_cur + step_sign * shift_m
                        if s_try < 1.5 or s_try > seg_len - 1.5:
                            break
                        idx = max(0, min(pts_xy.shape[0] - 2, int(np.searchsorted(cum, s_try, side="right")) - 1))
                        ds = float(cum[idx + 1] - cum[idx])
                        frac = 0.0 if ds <= 1e-9 else (s_try - float(cum[idx])) / ds
                        tx_pt = float(pts_xy[idx, 0] + frac * (pts_xy[idx + 1, 0] - pts_xy[idx, 0]))
                        ty_pt = float(pts_xy[idx, 1] + frac * (pts_xy[idx + 1, 1] - pts_xy[idx, 1]))
                        _, _, t_hx, t_hy = _local_tangent_on_segment(seg, (tx_pt, ty_pt), (local_hx, local_hy))
                        (try_cx, try_cy), try_span_w = compute_incoming_stop_line_geometry(seg, (tx_pt, ty_pt), (t_hx, t_hy))
                        try_half = min(max(0.55, eff_hw - _EDGE_LINE_INSET_M), max(0.55, try_span_w * 0.5))
                        if not _sl_blocked(try_cx, try_cy, t_hx, t_hy, try_half, seg, nearby_segs):
                            found_sl = StopLineIR(
                                stop_line_id=sl.stop_line_id,
                                segment_id=sl.segment_id,
                                xy=(try_cx, try_cy),
                                heading_xy=(t_hx, t_hy),
                                width_m=try_span_w,
                                gost_code=sl.gost_code,
                                offset_from_junction_m=float(sl.offset_from_junction_m) + shift_m,
                                provenance=sl.provenance,
                            )
                            break
                    if found_sl is None:
                        # Short stub inside crossing carriageway / overlapping crosswalk: suppress instead of bleeding.
                        continue
                    eff_sl = found_sl

            sl_on_bridge = False
            if seg is not None and seg.bridge:
                sl_on_bridge = _points_on_bridge_deck(
                    np.array([[float(eff_sl.xy[0]), float(eff_sl.xy[1])]], dtype=np.float64),
                    bridge_decks,
                )
            obj = generate_stop_line_decal(
                eff_sl,
                seg,
                level_id,
                z_sampler=z_sampler,
                default_z=junc.z,
                parent=parent,
                bridge_override=sl_on_bridge,
                carriageway_width_m=_cw_width_for(seg),
            )
            if obj is not None and obj["name"] not in emitted_keys:
                emitted_keys.add(str(obj["name"]))
                out.append(obj)

        for island in junc.islands:
            poly_arr = np.asarray(island.polygon_xy, dtype=np.float64)
            island_on_bridge = _points_on_bridge_deck(poly_arr, bridge_decks)
            for obj in generate_island_decals(
                island,
                level_id,
                z_sampler=z_sampler,
                default_z=junc.z,
                bridge=island_on_bridge,
                parent=parent,
            ):
                if obj["name"] not in emitted_keys:
                    emitted_keys.add(str(obj["name"]))
                    out.append(obj)

        # Topology-inferred GOST 1.18 turn arrows for multi-lane avenue/arterial approaches lacking OSM turn:lanes
        if len(junc.approaches) >= 3:
            from ivanovo2beam.roads.junctions import infer_approach_turn_arrows
            from ivanovo2beam.roads.semantics import classify_street_archetype

            for app in junc.approaches:
                if app.lanes_in < 2:
                    continue
                seg = network_ir.get_segment(app.segment_id)
                if not _seg_exported(seg) or seg is None or seg.length_m < MIN_ARROW_SEGMENT_LENGTH_M:
                    continue
                if classify_street_archetype(seg) not in {"avenue", "arterial"}:
                    continue
                dir_val = LaneDirection.FORWARD.value if app.at_end else LaneDirection.BACKWARD.value
                dir_lanes = [ln for ln in seg.lanes if ln.direction == dir_val]
                has_explicit = any(
                    ln.turn_provenance is not None
                    and ln.turn_provenance.confidence in {ConfidenceLevel.EXPLICIT, ConfidenceLevel.MANUAL_OVERRIDE}
                    for ln in dir_lanes
                )
                if has_explicit:
                    continue
                inferred = infer_approach_turn_arrows(junc, app, lanes_in=app.lanes_in)
                pts_xy = np.asarray(seg.points_xy, dtype=np.float64)
                if pts_xy.shape[0] < 2:
                    continue
                # Place arrow stencil 16 m upstream of junction/stop line along approach
                setback_m = min(18.0, seg.length_m * 0.35)
                for sl in junc.stop_lines:
                    if sl.segment_id == seg.segment_id:
                        setback_m = max(setback_m, float(sl.offset_from_junction_m) + 12.0)
                setback_m = min(setback_m, seg.length_m - 6.0)
                if setback_m < 6.0:
                    continue
                s_tip = (seg.length_m - setback_m) if app.at_end else setback_m
                s_tail = (s_tip - 5.0) if app.at_end else (s_tip + 5.0)
                s_lo, s_hi = max(0.5, min(s_tip, s_tail)), min(seg.length_m - 0.5, max(s_tip, s_tail))
                if s_hi - s_lo < 2.0:
                    continue
                base_pts3d = _segment_z_points(seg, z_sampler=z_sampler)
                sub = slice_polyline_by_arc_length(base_pts3d, s_lo, s_hi, reverse=(not app.at_end))
                if sub.shape[0] < 2:
                    continue
                # Compute lane offset perpendicular to travel direction (right of travel = (ty, -tx))
                tv = sub[-1, :2] - sub[0, :2]
                tlen = float(math.hypot(float(tv[0]), float(tv[1]))) or 1.0
                tx, ty = float(tv[0]) / tlen, float(tv[1]) / tlen
                rx, ry = ty, -tx
                lane_w = max(2.8, seg.width_m / max(1, seg.total_lanes))
                for l_idx, turns in enumerate(inferred):
                    resolved = resolve_arrow_material(turns)
                    if resolved is None:
                        continue
                    arrow_kind, mat_name = resolved
                    # In standard right-hand traffic, incoming lanes sit on right half [0 .. +half_w]
                    # l_idx=0 is leftmost incoming lane (nearest centerline), l_idx=n-1 is rightmost (nearest curb)
                    lat_base = 0.0 if seg.oneway else (seg.half_width_m - app.lanes_in * lane_w)
                    lat_off = lat_base + (l_idx + 0.5) * lane_w
                    arrow_pts = sub.copy()
                    arrow_pts[:, 0] += rx * lat_off
                    arrow_pts[:, 1] += ry * lat_off
                    if not seg.bridge:
                        arrow_pts[:, 2] += 0.012
                    key = f"gost_inf_arrow_{junc.node_id}_{seg.segment_id}_{l_idx}_{arrow_kind}"
                    if key not in emitted_keys:
                        emitted_keys.add(key)
                        out.append(
                            _make_marking_decal(
                                level_id,
                                key=key,
                                nodes_xyz=np.round(arrow_pts, 5),
                                width_m=1.65,
                                material=mat_name,
                                texture_length=5.0,
                                render_priority=TRANSVERSE_MARKING_RENDER_PRIORITY,
                                parent=parent,
                                bridge=seg.bridge,
                                improved_spline=False,
                                distance_fade=(120.0, 40.0),
                            )
                        )

    out.extend(cw_objects)
    return out
