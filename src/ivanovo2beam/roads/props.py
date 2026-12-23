"""Procedural & stock Russian roadside infrastructure props for BeamNG.drive.

Generates and places:
1. Vienna-convention / Russian GOST road signs (speed limits, priority/give-way,
   crosswalks, bridge & sharp-bend warnings) using native BeamNG assets.
2. Galvanized cantilever streetlights and wooden utility poles along major roads.
3. Bus stop shelters and pole signs from OSM ``highway=bus_stop`` nodes (or
   suburban highway pullouts).
4. Procedural continuous W-beam steel guardrails (``отбойники``) along bridge
   approaches and steep curves/embankments, exported as localized Collada 1.4.1
   meshes referencing native ``guardrail_painted`` PBR DDS textures.
"""

from __future__ import annotations

import io
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

import numpy as np

from ivanovo2beam.beamng.level import stable_uuid
from ivanovo2beam.roads._raster import Image, ImageDraw
from ivanovo2beam.roads.build import CarriagewayIndex, build_carriageway_index, sample_points_z
from ivanovo2beam.roads.semantics import (
    JunctionKind,
    ReservationKind,
    RoadNetworkIR,
    SpatialReservationIndex,
    classify_street_archetype,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ivanovo2beam.gis.projection import RegionProjection
    from ivanovo2beam.osm.types import OsmData
    from ivanovo2beam.roads.network import Road

_FIXED_TIMESTAMP = "2026-01-01T00:00:00Z"

ROAD_PROPS_GROUP: tuple[str, ...] = ("level_objects", "road_props")

GUARDRAIL_MATERIAL = "ivanovo_guardrail_wbeam"
GUARDRAIL_TEXTURES: dict[str, str] = {
    "ao": "/assets/materials/baked_props/guardrail_painted/t_guardrail_ao.data.dds",
    "b": "/assets/materials/baked_props/guardrail_painted/t_guardrail_b.color.dds",
    "m": "/assets/materials/baked_props/guardrail_painted/t_guardrail_m.data.dds",
    "nm": "/assets/materials/baked_props/guardrail_painted/t_guardrail_nm.normal.dds",
    "r": "/assets/materials/baked_props/guardrail_painted/t_guardrail_r.data.dds",
}

_CLUTTER = "/art/shapes/garage_and_dealership/Clutter"
SIGN_SHAPES: dict[str, str] = {
    "speed_30": f"{_CLUTTER}/italy_traf_sign_speed_30.dae",
    "speed_50": f"{_CLUTTER}/italy_traf_sign_speed_50.dae",
    "speed_60": f"{_CLUTTER}/italy_traf_sign_speed_60.dae",
    "speed_80": f"{_CLUTTER}/italy_traf_sign_speed_80.dae",
    "speed_90": f"{_CLUTTER}/italy_traf_sign_speed_90.dae",
    "speed_100": f"{_CLUTTER}/italy_traf_sign_speed_100.dae",
    "priority_road": f"{_CLUTTER}/italy_traf_sign_priorityroad.dae",
    "give_way": f"{_CLUTTER}/italy_traf_sign_give_way.dae",
    "stop": f"{_CLUTTER}/italy_traf_sign_stop.dae",
    "zebra": f"{_CLUTTER}/italy_traf_sign_zebra.dae",
    "warn_zebra": f"{_CLUTTER}/italy_traf_sign_warn_zebra_warning.dae",
    "bridge": f"{_CLUTTER}/italy_traf_sign_bridge_not_motorway.dae",
    "crossroad": f"{_CLUTTER}/italy_traf_sign_crossroad.dae",
    "warn_bend_l": f"{_CLUTTER}/italy_traf_sign_warn_bend_l.dae",
    "warn_bend_r": f"{_CLUTTER}/italy_traf_sign_warn_bend_r.dae",
    "one_way": f"{_CLUTTER}/italy_traf_sign_one_way.dae",
    "roundabout": f"{_CLUTTER}/italy_traf_sign_roundabout.dae",
}

_SPEED_BUCKETS: tuple[int, ...] = (30, 50, 60, 80, 90, 100)

POLE_LIGHT_SINGLE = "/art/shapes/objects/pole_light_single.dae"
POLE_WOOD_OLD = "/art/shapes/common/power_lines_procedural/electric_pole_wood_old_01.dae"
BUS_STOP_SHELTER = "/art/shapes/objects/s_busstop_it.dae"
BUS_STOP_SIGN = "/art/shapes/objects/s_sign_busstop.dae"

DEFAULT_PROP_CHUNK_SIZE_M = 750.0
RUSNG_POLE_MATERIAL = "rusng_pole_atlas"
RUSNG_POLE_LAMP_MATERIAL = "rusng_pole_lamp"
RUSNG_CURB_WHITE_MATERIAL = "rusng_curb_white"
RUSNG_CURB_BLACK_MATERIAL = "rusng_curb_black"
RUSNG_RAILING_MATERIAL = "rusng_cast_iron_railing"
POLE_ATLAS_SIZE = 512
STREETLIGHT_SPOT_SPACING_M = 36.0
DEFAULT_MAX_STREETLIGHT_SPOTS = 1600
DEFAULT_POOL_SPOTLIGHT_COUNT = 64
POOL_SPOTLIGHT_PREFIX = "rusng_lamp_pool_"
POOLED_LIGHT_ROLE_CODES: dict[str, int] = {
    "sodium": 0,
    "led": 1,
    "courtyard": 2,
    "generic": 3,
}

_LAMP_COLOR_SODIUM: list[float] = [1.0, 0.72, 0.36, 1.0]
_LAMP_COLOR_LED: list[float] = [1.0, 0.88, 0.70, 1.0]
_LAMP_COLOR_COURTYARD: list[float] = [1.0, 0.80, 0.50, 1.0]

_LIT_HIGHWAYS = frozenset({"motorway", "trunk", "primary", "primary_link", "secondary"})
_UTILITY_POLE_HIGHWAYS = frozenset({"tertiary", "residential"})
_GUARDRAIL_HIGHWAYS = frozenset({"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary"})
_SIGNED_HIGHWAYS = frozenset(
    {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link", "tertiary"}
)
_POLE_HIGHWAY_PRIORITY: dict[str, int] = {
    "motorway": 100,
    "trunk": 95,
    "primary": 90,
    "motorway_link": 82,
    "trunk_link": 80,
    "primary_link": 78,
    "secondary": 75,
    "secondary_link": 68,
    "tertiary": 60,
    "tertiary_link": 55,
    "unclassified": 45,
    "residential": 40,
    "living_street": 25,
    "service": 20,
}
_POLE_SMOOTH_WINDOW_M = 8.0
_MAX_WIRE_TURN_DEG = 28.0
_MAX_WIRE_TURN_COS = math.cos(math.radians(_MAX_WIRE_TURN_DEG))


def yaw_to_rot_matrix(yaw_rad: float) -> list[float]:
    """Convert a CCW world-XY yaw angle (radians) to a BeamNG 3x3 ``rotationMatrix``.

    Torque3D/BeamNG applies ``rotationMatrix`` via row-vector multiplication
    (``v_world = v_local * M``), so a right-handed CCW rotation by ``+yaw_rad``
    around ``+Z`` maps ``(lx, ly) -> (c*lx - s*ly, s*lx + c*ly)`` using
    ``[c, s, 0, -s, c, 0, 0, 0, 1]``.
    """
    c = round(math.cos(yaw_rad), 6)
    s = round(math.sin(yaw_rad), 6)
    return [c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0]


def _sign_yaw_for_travel(tx: float, ty: float) -> float:
    """Return yaw so a sign mesh facing local ``-Y`` points back at oncoming traffic ``(tx, ty)``."""
    return math.atan2(-tx, ty)


def _inward_x_pos_yaw(ix: float, iy: float) -> float:
    """Return yaw so local ``+X`` points along ``(ix, iy)`` (e.g. ``pole_light_single`` arm)."""
    return math.atan2(iy, ix)


def _inward_x_neg_yaw(ix: float, iy: float) -> float:
    """Return yaw so local ``-X`` points along ``(ix, iy)`` (e.g. ``s_busstop_it`` opening)."""
    return math.atan2(-iy, -ix)


def _speed_sign_key(maxspeed_kph: float) -> str:
    best = min(_SPEED_BUCKETS, key=lambda v: abs(v - maxspeed_kph))
    return f"speed_{best}"


class _SpatialDedupe:
    """Category-aware 2D spatial grid preventing crowded or overlapping props."""

    def __init__(self, cell_m: float = 20.0) -> None:
        self.cell_m = cell_m
        self.items: dict[str, dict[tuple[int, int], list[tuple[float, float]]]] = {}

    def allow(self, category: str, x: float, y: float, min_dist_m: float) -> bool:
        bucket = self.items.setdefault(category, {})
        gx = math.floor(x / self.cell_m)
        gy = math.floor(y / self.cell_m)
        span = max(1, math.ceil(min_dist_m / self.cell_m))
        r2 = min_dist_m * min_dist_m
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for ox, oy in bucket.get((gx + dx, gy + dy), ()):
                    if (ox - x) * (ox - x) + (oy - y) * (oy - y) < r2:
                        return False
        bucket.setdefault((gx, gy), []).append((x, y))
        return True


def _in_terrain_bounds(x: float, y: float, build: object | None) -> bool:
    if build is None or not hasattr(build, "elevations"):
        return True
    elev = build.elevations  # type: ignore[attr-defined]
    ox = float(build.origin_x)  # type: ignore[attr-defined]
    oy = float(build.origin_y)  # type: ignore[attr-defined]
    cs = float(build.cell_size_m)  # type: ignore[attr-defined]
    rows, cols = elev.shape
    max_x = ox + (cols - 1) * cs
    max_y = oy + (rows - 1) * cs
    return (ox + 1.0) <= x <= (max_x - 1.0) and (oy + 1.0) <= y <= (max_y - 1.0)


def _sample_z(x: float, y: float, build: object | None, fallback: float = 0.0) -> float:
    if build is None or not hasattr(build, "elevations"):
        return fallback
    arr = sample_points_z(np.array([[x, y]], dtype=np.float64), build)
    val = float(arr[0])
    return val if math.isfinite(val) else fallback


def _is_prop_clear_of_all_roads(
    x: float,
    y: float,
    carriageway_index: CarriagewayIndex,
    *,
    margin_m: float = 0.8,
) -> bool:
    """Return True when ``(x, y)`` clears EVERY drivable road carriageway (all layers/ids).

    Unlike ``CarriagewayIndex.is_blocked(..., owner_id=..., layer=...)``, this never
    skips self-segments (catching hairpins/loops) and never skips ``layer=0`` roads
    when checking bridge approaches (which have ``layer=1``).
    """
    cell_size = carriageway_index.cell_size_m
    gx0 = math.floor(x / cell_size)
    gy0 = math.floor(y / cell_size)
    span = 1 if margin_m > 3.5 else 0
    for dx_cell in range(-span, span + 1):
        for dy_cell in range(-span, span + 1):
            for seg in (carriageway_index.segments[i] for i in carriageway_index.grid.get((gx0 + dx_cell, gy0 + dy_cell), ())):
                dx = seg.bx - seg.ax
                dy = seg.by - seg.ay
                len2 = dx * dx + dy * dy
                t = max(0.0, min(1.0, ((x - seg.ax) * dx + (y - seg.ay) * dy) / len2)) if len2 > 0.0 else 0.0
                dist2 = (seg.ax + t * dx - x) ** 2 + (seg.ay + t * dy - y) ** 2
                reach = seg.half_width + margin_m
                if dist2 < reach * reach:
                    return False
    return True


def _segment_clear_of_all_roads(
    p0: tuple[float, float],
    p1: tuple[float, float],
    carriageway_index: CarriagewayIndex,
    *,
    margin_m: float = 0.25,
) -> bool:
    """Return True when endpoints and interior samples of segment ``p0 -> p1`` clear all roads."""
    ax, ay = p0
    bx, by = p1
    seg_len = math.hypot(bx - ax, by - ay)
    steps = max(2, math.ceil(seg_len / 2.0))
    for k in range(steps + 1):
        t = k / steps
        if not _is_prop_clear_of_all_roads(
            ax + t * (bx - ax),
            ay + t * (by - ay),
            carriageway_index,
            margin_m=margin_m,
        ):
            return False
    return True


def _is_shoulder_clear(
    x: float,
    y: float,
    owner_id: int,
    layer: int,
    carriageway_index: CarriagewayIndex,
    *,
    margin_m: float = 1.0,
) -> bool:
    _ = owner_id, layer
    return _is_prop_clear_of_all_roads(x, y, carriageway_index, margin_m=margin_m)


def _polyline_cum_len(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    deltas = np.diff(pts[:, :2], axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    return seg_lens, cum


def _sample_polyline_at(pts: np.ndarray, cum: np.ndarray, dist_m: float) -> tuple[float, float, float, float]:
    """Return ``(x, y, tx, ty)`` at arc-length ``dist_m`` along ``pts``."""
    d = max(0.0, min(float(cum[-1]), dist_m))
    idx = int(np.searchsorted(cum, d, side="right") - 1)
    idx = max(0, min(idx, pts.shape[0] - 2))
    d0 = float(cum[idx])
    d1 = float(cum[idx + 1])
    span = d1 - d0
    t = 0.0 if span <= 1e-6 else (d - d0) / span
    ax, ay = float(pts[idx, 0]), float(pts[idx, 1])
    bx, by = float(pts[idx + 1, 0]), float(pts[idx + 1, 1])
    dx, dy = bx - ax, by - ay
    seg_len = math.hypot(dx, dy)
    if seg_len <= 1e-6:
        return (ax, ay, 1.0, 0.0)
    return (ax + t * dx, ay + t * dy, dx / seg_len, dy / seg_len)


def _sample_polyline_smoothed_at(
    pts: np.ndarray,
    cum: np.ndarray,
    dist_m: float,
    window_m: float = _POLE_SMOOTH_WINDOW_M,
) -> tuple[float, float, float, float]:
    """Return ``(x, y, tx, ty)`` with tangent smoothed over ``[d - window_m, d + window_m]``."""
    px, py, raw_tx, raw_ty = _sample_polyline_at(pts, cum, dist_m)
    total_len = float(cum[-1])
    d_lo = max(0.0, dist_m - window_m)
    d_hi = min(total_len, dist_m + window_m)
    x0, y0, _, _ = _sample_polyline_at(pts, cum, d_lo)
    x1, y1, _, _ = _sample_polyline_at(pts, cum, d_hi)
    dx, dy = x1 - x0, y1 - y0
    slen = math.hypot(dx, dy)
    if slen > 1e-4:
        return (px, py, dx / slen, dy / slen)
    return (px, py, raw_tx, raw_ty)


def _canonical_pole_side_sign(pts: np.ndarray, *, oneway: bool) -> float:
    """Return ``+1.0`` or ``-1.0`` so two-way roads keep poles on a consistent side despite OSM way flips."""
    if oneway or pts.shape[0] < 2:
        return 1.0
    cdx = float(pts[-1, 0] - pts[0, 0])
    cdy = float(pts[-1, 1] - pts[0, 1])
    if abs(cdx) >= abs(cdy):
        return 1.0 if cdx >= 0.0 else -1.0
    return 1.0 if cdy >= 0.0 else -1.0


def _resolve_pole_orientation(
    sx: float,
    sy: float,
    default_in_x: float,
    default_in_y: float,
    road: Road,
    carriageway_index: CarriagewayIndex,
    *,
    is_lit: bool,
) -> tuple[float, float] | None:
    """Resolve inward arm direction toward nearest highest-priority road and reject narrow medians/slivers.

    Returns ``(in_x, in_y)`` unit vector or ``None`` if the pole sits in a narrow median/sliver
    between parallel carriageways or its luminaire arm would overhang another carriageway.
    """
    cell_size = carriageway_index.cell_size_m
    gx0 = math.floor(sx / cell_size)
    gy0 = math.floor(sy / cell_size)
    span = max(1, math.ceil(16.0 / cell_size))

    # Best closest hit per distinct owner_id within half_w + 6.0 m
    by_owner: dict[int, tuple[Any, float, float, float, float, int]] = {}
    seen_si: set[int] = set()
    for dx_cell in range(-span, span + 1):
        for dy_cell in range(-span, span + 1):
            for si in carriageway_index.grid.get((gx0 + dx_cell, gy0 + dy_cell), ()):
                if si in seen_si:
                    continue
                seen_si.add(si)
                seg = carriageway_index.segments[si]
                dx = seg.bx - seg.ax
                dy = seg.by - seg.ay
                len2 = dx * dx + dy * dy
                t = max(0.0, min(1.0, ((sx - seg.ax) * dx + (sy - seg.ay) * dy) / len2)) if len2 > 0.0 else 0.0
                cx = seg.ax + t * dx
                cy = seg.ay + t * dy
                vx, vy = cx - sx, cy - sy
                dist = math.hypot(vx, vy)
                if dist <= 1e-4 or dist > seg.half_width + 6.0:
                    continue
                edge_dist = dist - seg.half_width
                prio = _POLE_HIGHWAY_PRIORITY.get(seg.highway, max(10, 100 - int(seg.render_priority) * 3))
                prev = by_owner.get(seg.owner_id)
                if prev is None or edge_dist < prev[2]:
                    by_owner[seg.owner_id] = (seg, dist, edge_dist, vx / dist, vy / dist, prio)

    if not by_owner:
        return (default_in_x, default_in_y)

    adjacent = list(by_owner.values())
    # Reject poles squeezed into narrow medians/slivers between two roughly parallel carriageways
    for i in range(len(adjacent)):
        seg_a, _, edge_a, ixa, iya, _ = adjacent[i]
        for j in range(i + 1, len(adjacent)):
            seg_b, _, edge_b, ixb, iyb, _ = adjacent[j]
            parallel = abs(seg_a.ux * seg_b.ux + seg_a.uy * seg_b.uy) >= 0.75
            opposite_sides = (ixa * ixb + iya * iyb) < -0.50
            if parallel and opposite_sides and edge_a < 4.5 and edge_b < 4.5:
                return None

    # Pick highest-priority road within half_w + 6 m (breaking ties by closest curb edge)
    adjacent.sort(key=lambda item: (-item[5], item[2]))
    best_seg, _, best_edge_dist, best_ix, best_iy, _ = adjacent[0]

    if best_seg.owner_id == road.osm_id:
        if (default_in_x * best_ix + default_in_y * best_iy) >= 0.45:
            in_x, in_y = default_in_x, default_in_y
        else:
            in_x, in_y = best_ix, best_iy
    else:
        # Snap inward arm toward the higher-priority (or closer equal-priority) carriageway
        if is_lit and best_edge_dist > 4.2:
            return None
        in_x, in_y = best_ix, best_iy

    if is_lit:
        # Verify the 2.06 m luminaire cantilever arm never overhangs a different carriageway
        for reach in (1.15, 2.06):
            ax_pt = sx + in_x * reach
            ay_pt = sy + in_y * reach
            for seg, _, _, _, _, _ in adjacent:
                if seg.owner_id == best_seg.owner_id:
                    continue
                dx = seg.bx - seg.ax
                dy = seg.by - seg.ay
                len2 = dx * dx + dy * dy
                t = max(0.0, min(1.0, ((ax_pt - seg.ax) * dx + (ay_pt - seg.ay) * dy) / len2)) if len2 > 0.0 else 0.0
                d_arm = math.hypot(seg.ax + t * dx - ax_pt, seg.ay + t * dy - ay_pt)
                if d_arm < seg.half_width + 0.15:
                    return None

    return (in_x, in_y)


def _collision_type_for_shape(shape_name: str) -> str:
    """Use ``Collision Mesh`` across stock props (BeamNG 0.40 rejects ``Bounds`` on TSStatic)."""
    _ = shape_name
    return "Collision Mesh"


def _make_tsstatic(
    level_id: str,
    *,
    key: str,
    shape_name: str,
    x: float,
    y: float,
    z: float,
    yaw_rad: float,
    parent: str,
    collision_type: str | None = None,
    decal_type: str = "None",
    mesh_culling: bool = True,
    use_instance_render_data: bool = True,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    eff_col = collision_type if collision_type is not None else _collision_type_for_shape(shape_name)
    obj: dict[str, Any] = {
        "name": key,
        "class": "TSStatic",
        "persistentId": stable_uuid(level_id, "TSStatic", key),
        "__parent": parent,
        "position": [round(x, 4), round(y, 4), round(z, 4)],
        "rotationMatrix": yaw_to_rot_matrix(yaw_rad),
        "shapeName": shape_name,
        "scale": [1.0, 1.0, 1.0],
        "collisionType": eff_col,
        "decalType": decal_type,
        "meshCulling": mesh_culling,
    }
    if use_instance_render_data:
        obj["useInstanceRenderData"] = True
    if extra_fields:
        obj.update(extra_fields)
    return obj


def _make_streetlight_spotlight(
    level_id: str,
    *,
    key: str,
    x: float,
    y: float,
    z: float,
    parent: str,
    lamp_kind: str = "sodium",
    range_m: float = 32.0,
    brightness: float = 2.6,
    intensity: int = 2800,
) -> dict[str, Any]:
    """Build a native BeamNG ``SpotLight`` aimed downward (-Z) aligned with RusNG Night Controller V1.

    Supports ``lamp_kind`` in ``{"sodium", "led", "courtyard"}`` and keeps
    ``nightLight="1"`` + ``castShadows=False`` for high RTX 3080 FPS and smooth
    twilight/distance-culling control by ``rusng_<level>_night.lua``.
    """
    if lamp_kind == "led":
        color = list(_LAMP_COLOR_LED)
    elif lamp_kind == "courtyard":
        color = list(_LAMP_COLOR_COURTYARD)
    else:
        color = list(_LAMP_COLOR_SODIUM)
    return {
        "name": key,
        "class": "SpotLight",
        "persistentId": stable_uuid(level_id, "SpotLight", key),
        "__parent": parent,
        "position": [round(x, 4), round(y, 4), round(z, 4)],
        # In BeamNG, local +Y is the SpotLight cone axis; Rx(+90) maps +Y -> world -Z.
        "rotationMatrix": [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0],
        "nightLight": "1",
        "isEnabled": False,
        "castShadows": False,
        "color": color,
        "innerAngle": 64,
        "outerAngle": 132,
        "range": int(round(range_m)),
        "brightness": float(brightness),
        "intensity": int(intensity),
        "priority": 3,
    }


def _make_pool_spotlight(
    level_id: str,
    *,
    slot_idx: int,
    parent: str,
) -> dict[str, Any]:
    """Build a reusable disabled ``SpotLight`` slot for dynamic player-centered pooling.

    Deliberately omits ``nightLight="1"`` so BeamNG's ``core_environment`` does
    not fight the RusNG Lua runtime that repositions and enables slots around
    the camera.
    """
    name = f"{POOL_SPOTLIGHT_PREFIX}{slot_idx:02d}"
    return {
        "name": name,
        "class": "SpotLight",
        "persistentId": stable_uuid(level_id, "SpotLight", name),
        "__parent": parent,
        "position": [0.0, 0.0, -500.0],
        # In BeamNG, local +Y is the SpotLight cone axis; Rx(+90) maps +Y -> world -Z.
        "rotationMatrix": [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0],
        "isEnabled": False,
        "castShadows": False,
        "color": list(_LAMP_COLOR_SODIUM),
        "innerAngle": 64,
        "outerAngle": 132,
        "range": 32,
        "brightness": 2.6,
        "intensity": 2800,
        "priority": 3,
    }


# ---------------------------------------------------------------------------
# Procedural continuous W-beam guardrail (.dae + material)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GuardrailMesh:
    """Procedural W-beam steel guardrail mesh container."""

    positions: list[tuple[float, float, float]] = field(default_factory=list)
    normals: list[tuple[float, float, float]] = field(default_factory=list)
    uvs: list[tuple[float, float]] = field(default_factory=list)
    triangles: list[tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = field(
        default_factory=list
    )
    col_positions: list[tuple[float, float, float]] = field(default_factory=list)
    col_normals: list[tuple[float, float, float]] = field(default_factory=list)
    col_triangles: list[tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = field(
        default_factory=list
    )
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def add_quad(
        self,
        v0: tuple[float, float, float],
        v1: tuple[float, float, float],
        v2: tuple[float, float, float],
        v3: tuple[float, float, float],
        uv0: tuple[float, float],
        uv1: tuple[float, float],
        uv2: tuple[float, float],
        uv3: tuple[float, float],
    ) -> None:
        ax, ay, az = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        bx, by, bz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        nx = ay * bz - az * by
        ny = az * bx - ax * bz
        nz = ax * by - ay * bx
        nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
        n = (nx / nlen, ny / nlen, nz / nlen) if nlen > 1e-9 else (0.0, 0.0, 1.0)
        base = len(self.positions)
        self.positions.extend([v0, v1, v2, v3])
        self.normals.extend([n, n, n, n])
        self.uvs.extend([uv0, uv1, uv2, uv3])
        self.triangles.append(((base, base, base), (base + 1, base + 1, base + 1), (base + 2, base + 2, base + 2)))
        self.triangles.append(((base, base, base), (base + 2, base + 2, base + 2), (base + 3, base + 3, base + 3)))

    def add_col_quad(
        self,
        v0: tuple[float, float, float],
        v1: tuple[float, float, float],
        v2: tuple[float, float, float],
        v3: tuple[float, float, float],
    ) -> None:
        """Append a collision-only quad (smooth continuous barrier box)."""
        ax, ay, az = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        bx, by, bz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        nx = ay * bz - az * by
        ny = az * bx - ax * bz
        nz = ax * by - ay * bx
        nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
        n = (nx / nlen, ny / nlen, nz / nlen) if nlen > 1e-9 else (0.0, 0.0, 1.0)
        base = len(self.col_positions)
        self.col_positions.extend([v0, v1, v2, v3])
        self.col_normals.extend([n, n, n, n])
        self.col_triangles.append(((base, base, 0), (base + 1, base + 1, 0), (base + 2, base + 2, 0)))
        self.col_triangles.append(((base, base, 0), (base + 2, base + 2, 0), (base + 3, base + 3, 0)))


def _add_wbeam_post(
    mesh: GuardrailMesh,
    px: float,
    py: float,
    pz: float,
    tx: float,
    ty: float,
    inward_x: float,
    inward_y: float,
) -> None:
    """Add one galvanized C-post (``0.12 x 0.08 m``) sunk ``0.25 m`` into ground up to ``0.77 m``."""
    out_x, out_y = -inward_x, -inward_y
    cx = px + out_x * 0.06
    cy = py + out_y * 0.06
    hl = 0.055
    hw = 0.045
    zb = pz - 0.25
    zt = pz + 0.77
    c000 = (cx - hl * tx - hw * out_x, cy - hl * ty - hw * out_y, zb)
    c100 = (cx + hl * tx - hw * out_x, cy + hl * ty - hw * out_y, zb)
    c110 = (cx + hl * tx + hw * out_x, cy + hl * ty + hw * out_y, zb)
    c010 = (cx - hl * tx + hw * out_x, cy - hl * ty + hw * out_y, zb)
    c001 = (c000[0], c000[1], zt)
    c101 = (c100[0], c100[1], zt)
    c111 = (c110[0], c110[1], zt)
    c011 = (c010[0], c010[1], zt)
    for v0, v1, v2, v3 in (
        (c001, c101, c111, c011),
        (c000, c100, c101, c001),
        (c110, c010, c011, c111),
        (c010, c000, c001, c011),
        (c100, c110, c111, c101),
    ):
        mesh.add_quad(v0, v1, v2, v3, (0.0, 0.0), (0.2, 0.0), (0.2, 0.8), (0.0, 0.8))


def build_wbeam_guardrail_mesh(
    points_3d: np.ndarray,
    *,
    inward_side: float = 1.0,
    post_spacing_m: float = 2.0,
    localize: bool = True,
) -> GuardrailMesh:
    """Build a continuous corrugated W-beam steel guardrail along ``points_3d``.

    ``inward_side`` (`+1.0` or `-1.0`) indicates which polyline left-normal faces
    the carriageway; end terminals taper slightly away from traffic and drop down
    cleanly.
    """
    pts = np.asarray(points_3d, dtype=np.float64)
    mesh = GuardrailMesh()
    n = pts.shape[0]
    if n < 2:
        return mesh

    diffs = np.diff(pts[:, :2], axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    safe_lens = np.where(lens < 1e-6, 1.0, lens)
    tans = diffs / safe_lens[:, None]
    cum = np.concatenate(([0.0], np.cumsum(lens)))
    total_len = float(cum[-1])
    if total_len < 1.0:
        return mesh

    normals = np.zeros((n, 2), dtype=np.float64)
    normals[0] = [-tans[0, 1], tans[0, 0]]
    normals[-1] = [-tans[-1, 1], tans[-1, 0]]
    if n > 2:
        mids = (tans[:-1] + tans[1:]) * 0.5
        mlens = np.hypot(mids[:, 0], mids[:, 1])
        bad = mlens < 1e-6
        if np.any(bad):
            mids[bad] = tans[:-1][bad]
            mlens = np.where(np.hypot(mids[:, 0], mids[:, 1]) < 1e-6, 1.0, np.hypot(mids[:, 0], mids[:, 1]))
        mids /= mlens[:, None]
        normals[1:-1] = np.column_stack((-mids[:, 1], mids[:, 0]))
    inward_n = normals * inward_side

    # W-beam cross-section profile offsets: (inward_offset_m, height_above_ground_m, v_tex)
    profile: tuple[tuple[float, float, float], ...] = (
        (-0.02, 0.44, 0.00),
        (0.06, 0.49, 0.16),
        (0.06, 0.56, 0.34),
        (-0.01, 0.60, 0.50),
        (0.06, 0.64, 0.66),
        (0.06, 0.71, 0.84),
        (-0.02, 0.76, 1.00),
    )

    def _station_ring(i: int) -> list[tuple[float, float, float]]:
        d = float(cum[i])
        flare = 0.0
        z_drop = 0.0
        if d < 2.0 and total_len >= 8.0:
            f = 1.0 - d / 2.0
            flare = 0.28 * f
            z_drop = 0.14 * f
        elif total_len - d < 2.0 and total_len >= 8.0:
            f = 1.0 - (total_len - d) / 2.0
            flare = 0.28 * f
            z_drop = 0.14 * f
        px, py, pz = float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2]) - z_drop
        ix, iy = float(inward_n[i, 0]), float(inward_n[i, 1])
        return [(px + (off - flare) * ix, py + (off - flare) * iy, pz + hz) for off, hz, _ in profile]

    rings = [_station_ring(i) for i in range(n)]
    for i in range(n - 1):
        u0 = float(cum[i]) * 0.5
        u1 = float(cum[i + 1]) * 0.5
        r0 = rings[i]
        r1 = rings[i + 1]
        for k in range(len(profile) - 1):
            v0_t = profile[k][2]
            v1_t = profile[k + 1][2]
            mesh.add_quad(r0[k], r1[k], r1[k + 1], r0[k + 1], (u0, v0_t), (u1, v0_t), (u1, v1_t), (u0, v1_t))
        # Back face so W-beam looks solid from outside the road too
        mesh.add_quad(r0[-1], r1[-1], r1[0], r0[0], (u0, 1.0), (u1, 1.0), (u1, 0.0), (u0, 0.0))

    # Support posts every post_spacing_m
    n_posts = max(2, math.ceil(total_len / post_spacing_m) + 1)
    for pd in np.linspace(0.2, max(0.2, total_len - 0.2), n_posts):
        pidx = max(0, min(n - 2, int(np.searchsorted(cum, float(pd), side="right") - 1)))
        slen = float(lens[pidx])
        t = 0.0 if slen <= 1e-6 else (float(pd) - float(cum[pidx])) / slen
        px = float(pts[pidx, 0] + t * (pts[pidx + 1, 0] - pts[pidx, 0]))
        py = float(pts[pidx, 1] + t * (pts[pidx + 1, 1] - pts[pidx, 1]))
        pz = float(pts[pidx, 2] + t * (pts[pidx + 1, 2] - pts[pidx, 2]))
        ix, iy = float(inward_n[pidx, 0]), float(inward_n[pidx, 1])
        tx, ty = float(tans[pidx, 0]), float(tans[pidx, 1])
        _add_wbeam_post(mesh, px, py, pz, tx, ty, ix, iy)

    # Smooth continuous collision proxy (Colmesh-1) along rail span so vehicles slide cleanly
    for i in range(n - 1):
        d0 = float(cum[i])
        d1 = float(cum[i + 1])
        f0 = (1.0 - d0 / 2.0) * 0.28 if (d0 < 2.0 and total_len >= 8.0) else ((1.0 - (total_len - d0) / 2.0) * 0.28 if (total_len - d0 < 2.0 and total_len >= 8.0) else 0.0)
        f1 = (1.0 - d1 / 2.0) * 0.28 if (d1 < 2.0 and total_len >= 8.0) else ((1.0 - (total_len - d1) / 2.0) * 0.28 if (total_len - d1 < 2.0 and total_len >= 8.0) else 0.0)
        zdrop0 = 0.14 * (f0 / 0.28) if f0 > 0 else 0.0
        zdrop1 = 0.14 * (f1 / 0.28) if f1 > 0 else 0.0
        ix0, iy0 = float(inward_n[i, 0]), float(inward_n[i, 1])
        ix1, iy1 = float(inward_n[i + 1, 0]), float(inward_n[i + 1, 1])
        p0x, p0y, p0z = float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2]) - zdrop0
        p1x, p1y, p1z = float(pts[i + 1, 0]), float(pts[i + 1, 1]), float(pts[i + 1, 2]) - zdrop1
        a_in_b = (p0x + (0.06 - f0) * ix0, p0y + (0.06 - f0) * iy0, p0z + 0.34)
        a_in_t = (p0x + (0.06 - f0) * ix0, p0y + (0.06 - f0) * iy0, p0z + 0.78)
        b_in_b = (p1x + (0.06 - f1) * ix1, p1y + (0.06 - f1) * iy1, p1z + 0.34)
        b_in_t = (p1x + (0.06 - f1) * ix1, p1y + (0.06 - f1) * iy1, p1z + 0.78)
        a_out_b = (p0x + (-0.08 - f0) * ix0, p0y + (-0.08 - f0) * iy0, p0z + 0.34)
        a_out_t = (p0x + (-0.08 - f0) * ix0, p0y + (-0.08 - f0) * iy0, p0z + 0.78)
        b_out_b = (p1x + (-0.08 - f1) * ix1, p1y + (-0.08 - f1) * iy1, p1z + 0.34)
        b_out_t = (p1x + (-0.08 - f1) * ix1, p1y + (-0.08 - f1) * iy1, p1z + 0.78)
        mesh.add_col_quad(a_in_b, b_in_b, b_in_t, a_in_t)
        mesh.add_col_quad(b_out_b, a_out_b, a_out_t, b_out_t)
        mesh.add_col_quad(a_in_t, b_in_t, b_out_t, a_out_t)

    if localize and mesh.positions:
        xs = [p[0] for p in mesh.positions]
        ys = [p[1] for p in mesh.positions]
        zs = [p[2] for p in mesh.positions]
        ox = round(0.5 * (min(xs) + max(xs)), 4)
        oy = round(0.5 * (min(ys) + max(ys)), 4)
        oz = round(min(zs), 4)
        mesh.positions = [(px - ox, py - oy, pz - oz) for px, py, pz in mesh.positions]
        mesh.col_positions = [(px - ox, py - oy, pz - oz) for px, py, pz in mesh.col_positions]
        mesh.origin = (ox, oy, oz)

    return mesh


def export_guardrail_dae(path: Path, mesh: GuardrailMesh, name: str) -> int:
    """Write a localized W-beam guardrail COLLADA 1.4.1 mesh to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pos_str = " ".join(f"{v:.4f}".rstrip("0").rstrip(".") or "0" for p in mesh.positions for v in p)
    norm_str = " ".join(f"{v:.4f}".rstrip("0").rstrip(".") or "0" for n in mesh.normals for v in n)
    uv_str = " ".join(f"{v:.4f}".rstrip("0").rstrip(".") or "0" for uv in mesh.uvs for v in uv)
    p_str = " ".join(f"{vi} {ni} {uvi}" for tri in mesh.triangles for vi, ni, uvi in tri)
    safe_name = escape(name)
    mat_name = GUARDRAIL_MATERIAL

    col_geom_xml = ""
    col_node_xml = ""
    if mesh.col_triangles and mesh.col_positions:
        c_pos = " ".join(f"{v:.4f}".rstrip("0").rstrip(".") or "0" for p in mesh.col_positions for v in p)
        c_norm = " ".join(f"{v:.4f}".rstrip("0").rstrip(".") or "0" for n in mesh.col_normals for v in n)
        c_p = " ".join(f"{vi} {ni}" for tri in mesh.col_triangles for vi, ni, _ in tri)
        col_geom_xml = f"""
    <geometry id="{safe_name}-colmesh" name="{safe_name}-colmesh">
      <mesh>
        <source id="{safe_name}-colmesh-positions">
          <float_array id="{safe_name}-colmesh-positions-array" count="{len(mesh.col_positions) * 3}">{c_pos}</float_array>
          <technique_common>
            <accessor source="#{safe_name}-colmesh-positions-array" count="{len(mesh.col_positions)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{safe_name}-colmesh-normals">
          <float_array id="{safe_name}-colmesh-normals-array" count="{len(mesh.col_normals) * 3}">{c_norm}</float_array>
          <technique_common>
            <accessor source="#{safe_name}-colmesh-normals-array" count="{len(mesh.col_normals)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="{safe_name}-colmesh-vertices">
          <input semantic="POSITION" source="#{safe_name}-colmesh-positions"/>
        </vertices>
        <triangles count="{len(mesh.col_triangles)}">
          <input semantic="VERTEX" source="#{safe_name}-colmesh-vertices" offset="0"/>
          <input semantic="NORMAL" source="#{safe_name}-colmesh-normals" offset="1"/>
          <p>{c_p}</p>
        </triangles>
      </mesh>
    </geometry>"""
        col_node_xml = f"""
          <node id="Colmesh-1" name="Colmesh-1" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{safe_name}-colmesh" name="Colmesh-1"/>
          </node>"""

    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor><author>ivanovo2beam</author></contributor>
    <created>{_FIXED_TIMESTAMP}</created>
    <modified>{_FIXED_TIMESTAMP}</modified>
    <unit name="meter" meter="1"/>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_effects>
    <effect id="{safe_name}-effect">
      <profile_COMMON>
        <technique sid="common">
          <lambert><diffuse><color>0.65 0.67 0.69 1</color></diffuse></lambert>
        </technique>
      </profile_COMMON>
    </effect>
  </library_effects>
  <library_materials>
    <material id="{mat_name}" name="{mat_name}">
      <instance_effect url="#{safe_name}-effect"/>
    </material>
  </library_materials>
  <library_geometries>
    <geometry id="{safe_name}-mesh" name="{safe_name}">
      <mesh>
        <source id="{safe_name}-mesh-positions">
          <float_array id="{safe_name}-mesh-positions-array" count="{len(mesh.positions) * 3}">{pos_str}</float_array>
          <technique_common>
            <accessor source="#{safe_name}-mesh-positions-array" count="{len(mesh.positions)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{safe_name}-mesh-normals">
          <float_array id="{safe_name}-mesh-normals-array" count="{len(mesh.normals) * 3}">{norm_str}</float_array>
          <technique_common>
            <accessor source="#{safe_name}-mesh-normals-array" count="{len(mesh.normals)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{safe_name}-mesh-map-0">
          <float_array id="{safe_name}-mesh-map-0-array" count="{len(mesh.uvs) * 2}">{uv_str}</float_array>
          <technique_common>
            <accessor source="#{safe_name}-mesh-map-0-array" count="{len(mesh.uvs)}" stride="2">
              <param name="S" type="float"/><param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="{safe_name}-mesh-vertices">
          <input semantic="POSITION" source="#{safe_name}-mesh-positions"/>
        </vertices>
        <triangles material="{mat_name}" count="{len(mesh.triangles)}">
          <input semantic="VERTEX" source="#{safe_name}-mesh-vertices" offset="0"/>
          <input semantic="NORMAL" source="#{safe_name}-mesh-normals" offset="1"/>
          <input semantic="TEXCOORD" source="#{safe_name}-mesh-map-0" offset="2" set="0"/>
          <p>{p_str}</p>
        </triangles>
      </mesh>
    </geometry>{col_geom_xml}
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="base00" name="base00" type="NODE">
        <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        <node id="start01" name="start01" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
          <node id="{safe_name}_a20" name="{safe_name}_a20" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{safe_name}-mesh" name="{safe_name}_a20">
              <bind_material><technique_common>
                <instance_material symbol="{mat_name}" target="#{mat_name}"/>
              </technique_common></bind_material>
            </instance_geometry>
          </node>{col_node_xml}
        </node>
        <node id="nulldetail6" name="nulldetail6" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
"""
    data = xml.encode("utf-8")
    path.write_bytes(data)
    return len(data)


def emit_road_props_materials(level_dir: Path, level_id: str) -> Path:
    """Emit ``levels/<id>/art/shapes/road_props/main.materials.json`` for guardrails."""
    mat_path = level_dir / "art" / "shapes" / "road_props" / "main.materials.json"
    mat_path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        GUARDRAIL_MATERIAL: {
            "name": GUARDRAIL_MATERIAL,
            "mapTo": GUARDRAIL_MATERIAL,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", GUARDRAIL_MATERIAL),
            "Stages": [
                {
                    "ambientOcclusionMap": GUARDRAIL_TEXTURES["ao"],
                    "baseColorFactor": [0.78, 0.80, 0.82, 1.0],
                    "baseColorMap": GUARDRAIL_TEXTURES["b"],
                    "metallicFactor": 0.72,
                    "metallicMap": GUARDRAIL_TEXTURES["m"],
                    "normalMap": GUARDRAIL_TEXTURES["nm"],
                    "roughnessFactor": 0.45,
                    "roughnessMap": GUARDRAIL_TEXTURES["r"],
                },
                {},
                {},
                {},
            ],
            "version": 1.5,
        }
    }
    mat_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return mat_path


# --------------------------------------------------------------------------- #
# Procedural Russian Streetlight & Utility Pole Chunks (rusng_pole_*)
# --------------------------------------------------------------------------- #


def _pole_atlas_uv(x0: int, y0: int, x1: int, y1: int) -> tuple[float, float, float, float]:
    s = float(POLE_ATLAS_SIZE)
    return (x0 / s, 1.0 - y1 / s, x1 / s, 1.0 - y0 / s)


_POLE_UV_GALV = _pole_atlas_uv(8, 8, 248, 188)
_POLE_UV_HAZARD = _pole_atlas_uv(8, 198, 248, 248)
_POLE_UV_HOUSING = _pole_atlas_uv(264, 8, 504, 248)
_POLE_UV_WOOD = _pole_atlas_uv(8, 264, 248, 504)
_POLE_UV_LAMP = _pole_atlas_uv(264, 264, 376, 504)
_POLE_UV_INSULATOR = _pole_atlas_uv(392, 264, 504, 504)


@lru_cache(maxsize=1)
def _cached_rusng_pole_atlas_png_bytes() -> tuple[bytes, bytes, bytes]:
    """Synthesize and cache deterministic ``512x512`` PBR maps for ``rusng_pole_atlas``."""
    from ivanovo2beam.roads._raster import CompatImage, _encode_png

    sz = POLE_ATLAS_SIZE
    base = Image.new("RGBA", (sz, sz), (160, 166, 172, 255))
    rough = Image.new("L", (sz, sz), 125)
    metal = Image.new("L", (sz, sz), 200)

    bd = ImageDraw.Draw(base)
    rd = ImageDraw.Draw(rough)
    md = ImageDraw.Draw(metal)

    # Quadrant (0,0) upper: Galvanized steel mast
    bd.rectangle((0, 0, 255, 194), fill=(164, 170, 176, 255))
    for px in range(0, 256, 4):
        shade = 156 + ((px * 11) % 14)
        bd.line([(px, 0), (px, 194)], fill=(shade, shade + 5, shade + 9, 255), width=2)
    rd.rectangle((0, 0, 255, 194), fill=118)
    md.rectangle((0, 0, 255, 194), fill=212)

    # Quadrant (0,0) lower strip: Russian GOST 2.1.1 diagonal black-and-white hazard stripes
    bd.rectangle((0, 195, 255, 255), fill=(238, 238, 234, 255))
    stripe_w = 24
    for sx in range(-64, 320, stripe_w * 2):
        bd.polygon(
            [(sx, 255), (sx + stripe_w, 255), (sx + stripe_w + 48, 195), (sx + 48, 195)],
            fill=(24, 26, 28, 255),
        )
    rd.rectangle((0, 195, 255, 255), fill=92)
    md.rectangle((0, 195, 255, 255), fill=24)

    # Quadrant (1,0): Dark slate luminaire housing
    bd.rectangle((256, 0, 511, 255), fill=(68, 74, 82, 255))
    rd.rectangle((256, 0, 511, 255), fill=108)
    md.rectangle((256, 0, 511, 255), fill=178)

    # Quadrant (0,1): Weathered creosote utility timber
    bd.rectangle((0, 256, 255, 511), fill=(96, 74, 54, 255))
    for px in range(0, 256, 5):
        delta = ((px * 17) % 18) - 9
        bd.line([(px, 256), (px, 511)], fill=(96 + delta, 74 + delta, 54 + delta, 255), width=2)
    rd.rectangle((0, 256, 255, 511), fill=218)
    md.rectangle((0, 256, 255, 511), fill=0)

    # Quadrant (1,1) left: Warm luminaire diffuser; right: ceramic insulator
    bd.rectangle((256, 256, 383, 511), fill=(244, 236, 206, 255))
    rd.rectangle((256, 256, 383, 511), fill=46)
    md.rectangle((256, 256, 383, 511), fill=10)

    bd.rectangle((384, 256, 511, 511), fill=(208, 218, 222, 255))
    rd.rectangle((384, 256, 511, 511), fill=52)
    md.rectangle((384, 256, 511, 511), fill=0)

    out: list[bytes] = []
    for img in (base, rough, metal):
        if isinstance(img, CompatImage):
            out.append(_encode_png(img._data, img.mode))
        else:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            out.append(buf.getvalue())
    return (out[0], out[1], out[2])


def emit_rusng_pole_assets(level_dir: Path, level_id: str) -> Path:
    """Emit ``levels/<id>/art/shapes/props/main.materials.json`` and pole PBR atlas PNGs."""
    props_dir = level_dir / "art" / "shapes" / "props"
    props_dir.mkdir(parents=True, exist_ok=True)
    b_bytes, r_bytes, m_bytes = _cached_rusng_pole_atlas_png_bytes()
    b_name = "rusng_pole_atlas_b.color.png"
    r_name = "rusng_pole_atlas_r.data.png"
    m_name = "rusng_pole_atlas_m.data.png"
    (props_dir / b_name).write_bytes(b_bytes)
    (props_dir / r_name).write_bytes(r_bytes)
    (props_dir / m_name).write_bytes(m_bytes)

    mat_path = props_dir / "main.materials.json"
    doc: dict[str, Any] = {}
    if mat_path.is_file():
        try:
            existing = json.loads(mat_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                doc.update(existing)
        except (OSError, ValueError):
            pass
    doc[RUSNG_POLE_MATERIAL] = {
        "name": RUSNG_POLE_MATERIAL,
        "mapTo": RUSNG_POLE_MATERIAL,
        "class": "Material",
        "persistentId": stable_uuid(level_id, "Material", RUSNG_POLE_MATERIAL),
        "Stages": [
            {
                "baseColorMap": f"/levels/{level_id}/art/shapes/props/{b_name}",
                "roughnessMap": f"/levels/{level_id}/art/shapes/props/{r_name}",
                "metallicMap": f"/levels/{level_id}/art/shapes/props/{m_name}",
                "roughnessFactor": 1.0,
                "metallicFactor": 1.0,
            },
            {},
            {},
            {},
        ],
        "version": 1.5,
    }
    doc[RUSNG_POLE_LAMP_MATERIAL] = {
        "name": RUSNG_POLE_LAMP_MATERIAL,
        "mapTo": RUSNG_POLE_LAMP_MATERIAL,
        "class": "Material",
        "persistentId": stable_uuid(level_id, "Material", RUSNG_POLE_LAMP_MATERIAL),
        "Stages": [
            {
                "baseColorMap": f"/levels/{level_id}/art/shapes/props/{b_name}",
                "emissive": True,
                "emissiveFactor": [1.0, 0.78, 0.46],
                "emissiveMap": f"/levels/{level_id}/art/shapes/props/{b_name}",
                "emissiveIntensityNits": 3500,
                "instanceEmissive": True,
                "roughnessMap": f"/levels/{level_id}/art/shapes/props/{r_name}",
                "metallicMap": f"/levels/{level_id}/art/shapes/props/{m_name}",
                "roughnessFactor": 1.0,
                "metallicFactor": 1.0,
            },
            {},
            {},
            {},
        ],
        "version": 1.5,
    }
    doc[RUSNG_CURB_WHITE_MATERIAL] = {
        "name": RUSNG_CURB_WHITE_MATERIAL,
        "mapTo": RUSNG_CURB_WHITE_MATERIAL,
        "class": "Material",
        "persistentId": stable_uuid(level_id, "Material", RUSNG_CURB_WHITE_MATERIAL),
        "Stages": [
            {
                # Uniform weathered grey concrete curb (matches real Ivanovo Sheremetevsky #1 — no checker stripes).
                "baseColorFactor": [0.55, 0.55, 0.53, 1.0],
                "roughnessFactor": 0.88,
                "metallicFactor": 0.0,
            },
            {},
            {},
            {},
        ],
        "version": 1.5,
    }
    doc[RUSNG_CURB_BLACK_MATERIAL] = {
        "name": RUSNG_CURB_BLACK_MATERIAL,
        "mapTo": RUSNG_CURB_BLACK_MATERIAL,
        "class": "Material",
        "persistentId": stable_uuid(level_id, "Material", RUSNG_CURB_BLACK_MATERIAL),
        "Stages": [
            {
                # Subtle block-to-block concrete tone variation (~#828485) instead of harsh piano-key black.
                "baseColorFactor": [0.50, 0.50, 0.48, 1.0],
                "roughnessFactor": 0.89,
                "metallicFactor": 0.0,
            },
            {},
            {},
            {},
        ],
        "version": 1.5,
    }
    doc[RUSNG_RAILING_MATERIAL] = {
        "name": RUSNG_RAILING_MATERIAL,
        "mapTo": RUSNG_RAILING_MATERIAL,
        "class": "Material",
        "persistentId": stable_uuid(level_id, "Material", RUSNG_RAILING_MATERIAL),
        "Stages": [
            {
                # Weathered graphite-grey painted steel (~sRGB 78/82/88), matches urban railings
                "baseColorFactor": [0.306, 0.322, 0.345, 1.0],
                "roughnessFactor": 0.62,
                "metallicFactor": 0.45,
            },
            {},
            {},
            {},
        ],
        "version": 1.5,
    }
    mat_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return mat_path


def _append_pole_quad(
    pos: list[tuple[float, float, float]],
    nrm: list[tuple[float, float, float]],
    uv: list[tuple[float, float]],
    tri: list[tuple[int, int, int]],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
    uv_rect: tuple[float, float, float, float],
) -> None:
    ax, ay, az = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    bx, by, bz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    nx = ay * bz - az * by
    ny = az * bx - ax * bz
    nz = ax * by - ay * bx
    nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
    n = (nx / nlen, ny / nlen, nz / nlen) if nlen > 1e-9 else (0.0, 0.0, 1.0)
    u0, v0, u1, v1 = uv_rect
    base = len(pos)
    pos.extend([p0, p1, p2, p3])
    nrm.extend([n, n, n, n])
    uv.extend([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
    tri.append((base, base + 1, base + 2))
    tri.append((base, base + 2, base + 3))


def _append_tapered_prism(
    pos: list[tuple[float, float, float]],
    nrm: list[tuple[float, float, float]],
    uv: list[tuple[float, float]],
    tri: list[tuple[int, int, int]],
    *,
    z0: float,
    z1: float,
    r_bot: float,
    r_top: float,
    sides: int,
    uv_rect: tuple[float, float, float, float],
) -> None:
    for i in range(sides):
        a0 = 2.0 * math.pi * i / sides
        a1 = 2.0 * math.pi * (i + 1) / sides
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        _append_pole_quad(
            pos,
            nrm,
            uv,
            tri,
            (r_bot * c0, r_bot * s0, z0),
            (r_bot * c1, r_bot * s1, z0),
            (r_top * c1, r_top * s1, z1),
            (r_top * c0, r_top * s0, z1),
            uv_rect,
        )


def _append_pole_box(
    pos: list[tuple[float, float, float]],
    nrm: list[tuple[float, float, float]],
    uv: list[tuple[float, float]],
    tri: list[tuple[int, int, int]],
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    uv_rect: tuple[float, float, float, float],
    bottom_uv_rect: tuple[float, float, float, float] | None = None,
    bottom_tri: list[tuple[int, int, int]] | None = None,
) -> None:
    _append_pole_quad(pos, nrm, uv, tri, (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), uv_rect)
    _append_pole_quad(pos, nrm, uv, tri, (x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1), uv_rect)
    _append_pole_quad(pos, nrm, uv, tri, (x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), uv_rect)
    _append_pole_quad(pos, nrm, uv, tri, (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1), uv_rect)
    _append_pole_quad(pos, nrm, uv, tri, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), uv_rect)
    _append_pole_quad(
        pos,
        nrm,
        uv,
        bottom_tri if bottom_tri is not None else tri,
        (x0, y1, z0),
        (x1, y1, z0),
        (x1, y0, z0),
        (x0, y0, z0),
        bottom_uv_rect or uv_rect,
    )


def _append_pole_instance(
    *,
    kind: str,
    offset_xyz: tuple[float, float, float],
    yaw_rad: float,
    lod0_pos: list[tuple[float, float, float]],
    lod0_nrm: list[tuple[float, float, float]],
    lod0_uv: list[tuple[float, float]],
    lod0_tri: list[tuple[int, int, int]],
    lod1_pos: list[tuple[float, float, float]],
    lod1_nrm: list[tuple[float, float, float]],
    lod1_uv: list[tuple[float, float]],
    lod1_tri: list[tuple[int, int, int]],
    col_pos: list[tuple[float, float, float]],
    col_nrm: list[tuple[float, float, float]],
    col_uv: list[tuple[float, float]],
    col_tri: list[tuple[int, int, int]],
    lod0_lamp_tri: list[tuple[int, int, int]] | None = None,
    lod1_lamp_tri: list[tuple[int, int, int]] | None = None,
) -> None:
    l0_p: list[tuple[float, float, float]] = []
    l0_n: list[tuple[float, float, float]] = []
    l0_u: list[tuple[float, float]] = []
    l0_t: list[tuple[int, int, int]] = []
    l0_lt: list[tuple[int, int, int]] = []
    l1_p: list[tuple[float, float, float]] = []
    l1_n: list[tuple[float, float, float]] = []
    l1_u: list[tuple[float, float]] = []
    l1_t: list[tuple[int, int, int]] = []
    l1_lt: list[tuple[int, int, int]] = []
    c_p: list[tuple[float, float, float]] = []
    c_n: list[tuple[float, float, float]] = []
    c_u: list[tuple[float, float]] = []
    c_t: list[tuple[int, int, int]] = []

    if kind == "pole_lit":
        # Lower galvanized mast sleeve with Russian 2.1.1 diagonal black-and-white hazard stripes
        _append_tapered_prism(l0_p, l0_n, l0_u, l0_t, z0=-0.25, z1=1.35, r_bot=0.098, r_top=0.090, sides=6, uv_rect=_POLE_UV_HAZARD)
        _append_tapered_prism(l0_p, l0_n, l0_u, l0_t, z0=1.35, z1=7.80, r_bot=0.088, r_top=0.060, sides=6, uv_rect=_POLE_UV_GALV)
        # Angled cantilever arm along local +X toward roadway
        hw_a, hh_a = 0.036, 0.036
        z_a0, z_a1, rx = 7.25, 7.95, 1.55
        _append_pole_quad(l0_p, l0_n, l0_u, l0_t, (0.0, hw_a, z_a0 - hh_a), (0.0, hw_a, z_a0 + hh_a), (rx, hw_a, z_a1 + hh_a), (rx, hw_a, z_a1 - hh_a), _POLE_UV_GALV)
        _append_pole_quad(l0_p, l0_n, l0_u, l0_t, (0.0, -hw_a, z_a0 - hh_a), (rx, -hw_a, z_a1 - hh_a), (rx, -hw_a, z_a1 + hh_a), (0.0, -hw_a, z_a0 + hh_a), _POLE_UV_GALV)
        _append_pole_quad(l0_p, l0_n, l0_u, l0_t, (0.0, -hw_a, z_a0 + hh_a), (rx, -hw_a, z_a1 + hh_a), (rx, hw_a, z_a1 + hh_a), (0.0, hw_a, z_a0 + hh_a), _POLE_UV_GALV)
        _append_pole_quad(l0_p, l0_n, l0_u, l0_t, (0.0, hw_a, z_a0 - hh_a), (rx, hw_a, z_a1 - hh_a), (rx, -hw_a, z_a1 - hh_a), (0.0, -hw_a, z_a0 - hh_a), _POLE_UV_GALV)
        _append_pole_box(
            l0_p, l0_n, l0_u, l0_t, 1.50, 2.06, -0.13, 0.13, 7.91, 8.04, _POLE_UV_HOUSING,
            bottom_uv_rect=_POLE_UV_LAMP, bottom_tri=(l0_lt if lod0_lamp_tri is not None else l0_t),
        )

        _append_tapered_prism(l1_p, l1_n, l1_u, l1_t, z0=-0.25, z1=7.80, r_bot=0.085, r_top=0.065, sides=4, uv_rect=_POLE_UV_GALV)
        _append_pole_box(l1_p, l1_n, l1_u, l1_t, 0.0, 1.95, -0.04, 0.04, 7.55, 7.64, _POLE_UV_GALV)
        _append_pole_box(
            l1_p, l1_n, l1_u, l1_t, 1.50, 2.05, -0.13, 0.13, 7.60, 7.75, _POLE_UV_HOUSING,
            bottom_uv_rect=_POLE_UV_LAMP, bottom_tri=(l1_lt if lod1_lamp_tri is not None else l1_t),
        )

        _append_pole_box(c_p, c_n, c_u, c_t, -0.11, 0.11, -0.11, 0.11, 0.0, 7.60, _POLE_UV_GALV)
    else:
        # Russian creosote wooden utility pole with steel crossarm and 3 ceramic insulators
        _append_tapered_prism(l0_p, l0_n, l0_u, l0_t, z0=-0.25, z1=7.40, r_bot=0.125, r_top=0.095, sides=6, uv_rect=_POLE_UV_WOOD)
        _append_pole_box(l0_p, l0_n, l0_u, l0_t, -0.04, 0.04, -0.65, 0.65, 7.01, 7.09, _POLE_UV_GALV)
        for iy in (-0.50, 0.0, 0.50):
            _append_pole_box(l0_p, l0_n, l0_u, l0_t, -0.03, 0.03, iy - 0.03, iy + 0.03, 7.09, 7.19, _POLE_UV_INSULATOR)

        if kind == "pole_wood_lit":
            # Authentic Russian urban residential pole with side-mounted cobra luminaire arm facing roadway (+X)
            _append_pole_box(l0_p, l0_n, l0_u, l0_t, 0.04, 1.15, -0.03, 0.03, 6.45, 6.53, _POLE_UV_GALV)
            _append_pole_box(
                l0_p, l0_n, l0_u, l0_t, 1.05, 1.48, -0.11, 0.11, 6.44, 6.56, _POLE_UV_HOUSING,
                bottom_uv_rect=_POLE_UV_LAMP, bottom_tri=(l0_lt if lod0_lamp_tri is not None else l0_t),
            )

        _append_tapered_prism(l1_p, l1_n, l1_u, l1_t, z0=-0.25, z1=7.40, r_bot=0.12, r_top=0.10, sides=4, uv_rect=_POLE_UV_WOOD)
        _append_pole_box(l1_p, l1_n, l1_u, l1_t, -0.04, 0.04, -0.65, 0.65, 7.01, 7.09, _POLE_UV_GALV)
        if kind == "pole_wood_lit":
            _append_pole_box(
                l1_p, l1_n, l1_u, l1_t, 1.05, 1.48, -0.11, 0.11, 6.44, 6.56, _POLE_UV_HOUSING,
                bottom_uv_rect=_POLE_UV_LAMP, bottom_tri=(l1_lt if lod1_lamp_tri is not None else l1_t),
            )

        _append_pole_box(c_p, c_n, c_u, c_t, -0.13, 0.13, -0.13, 0.13, 0.0, 7.20, _POLE_UV_WOOD)

    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)
    ox_t, oy_t, oz_t = offset_xyz

    def _merge(
        src_p: list[tuple[float, float, float]],
        src_n: list[tuple[float, float, float]],
        src_u: list[tuple[float, float]],
        src_t: list[tuple[int, int, int]],
        dst_p: list[tuple[float, float, float]],
        dst_n: list[tuple[float, float, float]],
        dst_u: list[tuple[float, float]],
        dst_t: list[tuple[int, int, int]],
        src_lamp_t: list[tuple[int, int, int]] | None = None,
        dst_lamp_t: list[tuple[int, int, int]] | None = None,
    ) -> None:
        base = len(dst_p)
        for lx, ly, lz in src_p:
            dst_p.append((ox_t + cos_y * lx - sin_y * ly, oy_t + sin_y * lx + cos_y * ly, oz_t + lz))
        for nx, ny, nz in src_n:
            dst_n.append((cos_y * nx - sin_y * ny, sin_y * nx + cos_y * ny, nz))
        dst_u.extend(src_u)
        for a, b, c in src_t:
            dst_t.append((base + a, base + b, base + c))
        if src_lamp_t and dst_lamp_t is not None:
            for a, b, c in src_lamp_t:
                dst_lamp_t.append((base + a, base + b, base + c))

    _merge(l0_p, l0_n, l0_u, l0_t, lod0_pos, lod0_nrm, lod0_uv, lod0_tri, l0_lt, lod0_lamp_tri)
    _merge(l1_p, l1_n, l1_u, l1_t, lod1_pos, lod1_nrm, lod1_uv, lod1_tri, l1_lt, lod1_lamp_tri)
    _merge(c_p, c_n, c_u, c_t, col_pos, col_nrm, col_uv, col_tri)


def _append_wire_span(
    *,
    p_start: tuple[float, float, float],
    p_end: tuple[float, float, float],
    sag_m: float,
    chunk_origin: tuple[float, float, float],
    lod0_pos: list[tuple[float, float, float]],
    lod0_nrm: list[tuple[float, float, float]],
    lod0_uv: list[tuple[float, float]],
    lod0_tri: list[tuple[int, int, int]],
    lod1_pos: list[tuple[float, float, float]],
    lod1_nrm: list[tuple[float, float, float]],
    lod1_uv: list[tuple[float, float]],
    lod1_tri: list[tuple[int, int, int]],
    segments: int = 3,
    half_width_m: float = 0.025,
) -> None:
    """Append a lightweight parabolic sagging overhead wire ribbon (lod0 only, no Colmesh)."""
    ox, oy, oz = chunk_origin
    sx, sy, sz = p_start[0] - ox, p_start[1] - oy, p_start[2] - oz
    ex, ey, ez = p_end[0] - ox, p_end[1] - oy, p_end[2] - oz
    dx = ex - sx
    dy = ey - sy
    horiz = math.hypot(dx, dy)
    if horiz < 1e-3:
        return
    # Lateral unit vector perpendicular to span in XY
    lx = -dy / horiz * half_width_m
    ly = dx / horiz * half_width_m

    def _emit_ribbon(
        dst_p: list[tuple[float, float, float]],
        dst_n: list[tuple[float, float, float]],
        dst_u: list[tuple[float, float]],
        dst_t: list[tuple[int, int, int]],
        n_seg: int,
    ) -> None:
        pts: list[tuple[float, float, float]] = []
        for i in range(n_seg + 1):
            t = i / n_seg
            px = sx + dx * t
            py = sy + dy * t
            pz = sz + (ez - sz) * t - 4.0 * sag_m * t * (1.0 - t)
            pts.append((px, py, pz))
        for i in range(n_seg):
            a0 = pts[i]
            a1 = pts[i + 1]
            # Horizontal ribbon (top & bottom faces for visibility without doubling into lod1)
            p0 = (a0[0] - lx, a0[1] - ly, a0[2])
            p1 = (a0[0] + lx, a0[1] + ly, a0[2])
            p2 = (a1[0] + lx, a1[1] + ly, a1[2])
            p3 = (a1[0] - lx, a1[1] - ly, a1[2])
            _append_pole_quad(dst_p, dst_n, dst_u, dst_t, p0, p1, p2, p3, _POLE_UV_HOUSING)
            _append_pole_quad(dst_p, dst_n, dst_u, dst_t, p3, p2, p1, p0, _POLE_UV_HOUSING)

    _emit_ribbon(lod0_pos, lod0_nrm, lod0_uv, lod0_tri, max(2, segments))


def build_pole_chunk_xml(
    chunk_id: str,
    poles: Sequence[tuple[str, float, float, float, float]],
    *,
    chunk_origin: tuple[float, float, float],
    nulldetail_px: int = 4,
    wire_spans: Sequence[tuple[tuple[float, float, float], tuple[float, float, float], float]] = (),
) -> str:
    """Build a COLLADA 1.4.1 ``.dae`` chunk mesh for ``poles`` ``(kind, x, y, z, yaw)``."""
    lod0_pos: list[tuple[float, float, float]] = []
    lod0_nrm: list[tuple[float, float, float]] = []
    lod0_uv: list[tuple[float, float]] = []
    lod0_tri: list[tuple[int, int, int]] = []
    lod0_lamp_tri: list[tuple[int, int, int]] = []
    lod1_pos: list[tuple[float, float, float]] = []
    lod1_nrm: list[tuple[float, float, float]] = []
    lod1_uv: list[tuple[float, float]] = []
    lod1_tri: list[tuple[int, int, int]] = []
    lod1_lamp_tri: list[tuple[int, int, int]] = []
    col_pos: list[tuple[float, float, float]] = []
    col_nrm: list[tuple[float, float, float]] = []
    col_uv: list[tuple[float, float]] = []
    col_tri: list[tuple[int, int, int]] = []

    ox, oy, oz = chunk_origin
    for kind, x, y, z, yaw in poles:
        _append_pole_instance(
            kind=kind,
            offset_xyz=(x - ox, y - oy, z - oz),
            yaw_rad=yaw,
            lod0_pos=lod0_pos,
            lod0_nrm=lod0_nrm,
            lod0_uv=lod0_uv,
            lod0_tri=lod0_tri,
            lod1_pos=lod1_pos,
            lod1_nrm=lod1_nrm,
            lod1_uv=lod1_uv,
            lod1_tri=lod1_tri,
            col_pos=col_pos,
            col_nrm=col_nrm,
            col_uv=col_uv,
            col_tri=col_tri,
            lod0_lamp_tri=lod0_lamp_tri,
            lod1_lamp_tri=lod1_lamp_tri,
        )

    for p_start, p_end, sag_m in wire_spans:
        _append_wire_span(
            p_start=p_start,
            p_end=p_end,
            sag_m=sag_m,
            chunk_origin=chunk_origin,
            lod0_pos=lod0_pos,
            lod0_nrm=lod0_nrm,
            lod0_uv=lod0_uv,
            lod0_tri=lod0_tri,
            lod1_pos=lod1_pos,
            lod1_nrm=lod1_nrm,
            lod1_uv=lod1_uv,
            lod1_tri=lod1_tri,
        )

    def _fmt(vals: Sequence[float], prec: int = 4) -> str:
        return " ".join(f"{v:.{prec}f}".rstrip("0").rstrip(".") or "0" for v in vals)

    mat_name = RUSNG_POLE_MATERIAL
    lamp_mat_name = RUSNG_POLE_LAMP_MATERIAL
    has_lamp = bool(lod0_lamp_tri or lod1_lamp_tri)

    def _geom(
        gid: str,
        pos: list[tuple[float, float, float]],
        nrm: list[tuple[float, float, float]],
        uv: list[tuple[float, float]],
        tri: list[tuple[int, int, int]],
        with_uv: bool,
        lamp_tri: list[tuple[int, int, int]] = (),
    ) -> str:
        p_txt = _fmt([c for p in pos for c in p])
        n_txt = _fmt([c for n in nrm for c in n])
        uv_src = ""
        uv_inp = ""
        if with_uv:
            uv_txt = _fmt([c for t in uv for c in t], prec=6)
            uv_src = f"""
        <source id="{gid}-map1">
          <float_array id="{gid}-map1-array" count="{len(uv) * 2}">{uv_txt}</float_array>
          <technique_common><accessor source="#{gid}-map1-array" count="{len(uv)}" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common>
        </source>"""
            uv_inp = f'\n          <input semantic="TEXCOORD" source="#{gid}-map1" offset="2" set="0"/>'
            p_str = " ".join(f"{a} {a} {a} {b} {b} {b} {c} {c} {c}" for a, b, c in tri)
            tri_blocks = f"""        <triangles material="{mat_name}" count="{len(tri)}">
          <input semantic="VERTEX" source="#{gid}-vtx" offset="0"/>
          <input semantic="NORMAL" source="#{gid}-nrm" offset="1"/>{uv_inp}
          <p>{p_str}</p>
        </triangles>"""
            if lamp_tri:
                lp_str = " ".join(f"{a} {a} {a} {b} {b} {b} {c} {c} {c}" for a, b, c in lamp_tri)
                tri_blocks += f"""
        <triangles material="{lamp_mat_name}" count="{len(lamp_tri)}">
          <input semantic="VERTEX" source="#{gid}-vtx" offset="0"/>
          <input semantic="NORMAL" source="#{gid}-nrm" offset="1"/>{uv_inp}
          <p>{lp_str}</p>
        </triangles>"""
        else:
            p_str = " ".join(f"{a} {a} {b} {b} {c} {c}" for a, b, c in tri)
            tri_blocks = f"""        <triangles count="{len(tri)}">
          <input semantic="VERTEX" source="#{gid}-vtx" offset="0"/>
          <input semantic="NORMAL" source="#{gid}-nrm" offset="1"/>
          <p>{p_str}</p>
        </triangles>"""
        return f"""    <geometry id="{gid}" name="{gid}">
      <mesh>
        <source id="{gid}-pos">
          <float_array id="{gid}-pos-array" count="{len(pos) * 3}">{p_txt}</float_array>
          <technique_common><accessor source="#{gid}-pos-array" count="{len(pos)}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
        </source>
        <source id="{gid}-nrm">
          <float_array id="{gid}-nrm-array" count="{len(nrm) * 3}">{n_txt}</float_array>
          <technique_common><accessor source="#{gid}-nrm-array" count="{len(nrm)}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
        </source>{uv_src}
        <vertices id="{gid}-vtx"><input semantic="POSITION" source="#{gid}-pos"/></vertices>
{tri_blocks}
      </mesh>
    </geometry>"""

    smid = escape(chunk_id)
    g0_id = f"{smid}_a40-mesh"
    g1_id = f"{smid}_a12-mesh"
    gc_id = f"{smid}-colmesh"
    lamp_effect_xml = (
        f"""
    <effect id="{lamp_mat_name}-effect">
      <profile_COMMON>
        <technique sid="common"><lambert><diffuse><color>1 0.8 0.5 1</color></diffuse></lambert></technique>
      </profile_COMMON>
    </effect>"""
        if has_lamp
        else ""
    )
    lamp_mat_xml = (
        f'\n    <material id="{lamp_mat_name}" name="{lamp_mat_name}"><instance_effect url="#{lamp_mat_name}-effect"/></material>'
        if has_lamp
        else ""
    )
    lamp_bind_xml = (
        f'<instance_material symbol="{lamp_mat_name}" target="#{lamp_mat_name}"><bind_vertex_input semantic="CHANNEL1" input_semantic="TEXCOORD" input_set="0"/></instance_material>'
        if has_lamp
        else ""
    )
    return f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor><author>ivanovo2beam</author></contributor>
    <created>{_FIXED_TIMESTAMP}</created>
    <modified>{_FIXED_TIMESTAMP}</modified>
    <unit name="meter" meter="1"/>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_effects>
    <effect id="{mat_name}-effect">
      <profile_COMMON>
        <technique sid="common"><lambert><diffuse><color>0.8 0.8 0.8 1</color></diffuse></lambert></technique>
      </profile_COMMON>
    </effect>{lamp_effect_xml}
  </library_effects>
  <library_materials>
    <material id="{mat_name}" name="{mat_name}"><instance_effect url="#{mat_name}-effect"/></material>{lamp_mat_xml}
  </library_materials>
  <library_geometries>
{_geom(g0_id, lod0_pos, lod0_nrm, lod0_uv, lod0_tri, True, lod0_lamp_tri)}
{_geom(g1_id, lod1_pos, lod1_nrm, lod1_uv, lod1_tri, True, lod1_lamp_tri)}
{_geom(gc_id, col_pos, col_nrm, col_uv, col_tri, False)}
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="base00" name="base00" type="NODE">
        <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        <node id="start01" name="start01" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
          <node id="{smid}_a40" name="{smid}_a40" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{g0_id}" name="{smid}_a40">
              <bind_material><technique_common><instance_material symbol="{mat_name}" target="#{mat_name}"><bind_vertex_input semantic="CHANNEL1" input_semantic="TEXCOORD" input_set="0"/></instance_material>{lamp_bind_xml}</technique_common></bind_material>
            </instance_geometry>
          </node>
          <node id="{smid}_a12" name="{smid}_a12" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{g1_id}" name="{smid}_a12">
              <bind_material><technique_common><instance_material symbol="{mat_name}" target="#{mat_name}"><bind_vertex_input semantic="CHANNEL1" input_semantic="TEXCOORD" input_set="0"/></instance_material>{lamp_bind_xml}</technique_common></bind_material>
            </instance_geometry>
          </node>
          <node id="Colmesh-1" name="Colmesh-1" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{gc_id}" name="Colmesh-1"/>
          </node>
        </node>
        <node id="collision-1" name="collision-1" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>
        <node id="nulldetail{int(nulldetail_px)}" name="nulldetail{int(nulldetail_px)}" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
"""


# ---------------------------------------------------------------------------
# Placement orchestrator
# ---------------------------------------------------------------------------


def add_roadside_props_to_scene(
    tree: Any,
    roads: Sequence[Road],
    build: object | None = None,
    *,
    level_dir: Path | None = None,
    osm_data: OsmData | None = None,
    projection: RegionProjection | None = None,
    group_path: Sequence[str] = ROAD_PROPS_GROUP,
    carriageway_index: CarriagewayIndex | None = None,
    network_ir: RoadNetworkIR | None = None,
    reservation_index: SpatialReservationIndex | None = None,
    chunk_size_m: float = DEFAULT_PROP_CHUNK_SIZE_M,
    batch_chunks: bool | None = None,
    emit_bus_shelters: bool = True,
    config: Any = None,
    streetlight_density: float | None = None,
    max_spot_lights: int | None = None,
    trolleybus_wires: bool | None = None,
    placed_pole_xy_out: list[tuple[float, float]] | None = None,
    pooled_lights_out: list[list[float | int]] | None = None,
    emit_light_pool: bool | None = None,
    pool_size: int = DEFAULT_POOL_SPOTLIGHT_COUNT,
) -> dict[str, int]:
    """Place Russian road signs, poles, bus stops, and W-beam guardrails.

    When ``network_ir`` is provided, uses the Phase P4/P5 GOST R 52290 &
    dynamic Cyrillic signage system (:mod:`ivanovo2beam.roads.signage`) and
    registers all props against ``SpatialReservationIndex``. When
    ``level_dir`` is also provided (and ``batch_chunks`` is not disabled),
    signs and static poles are spatially batched into ``500 m`` ``.dae`` chunks.
    Legacy calls without ``network_ir`` preserve stock ``SIGN_SHAPES`` and
    stock pole placement.
    """
    parent_name = group_path[-1] if group_path else "road_props"
    idx = carriageway_index if carriageway_index is not None else build_carriageway_index(roads)
    res_idx: SpatialReservationIndex | None = (
        reservation_index
        if reservation_index is not None
        else (network_ir.urban.reservation_index if network_ir is not None else None)
    )
    dedupe = _SpatialDedupe()
    counts = {"signs": 0, "poles": 0, "bus_stops": 0, "guardrails": 0, "sign_chunks": 0, "pole_chunks": 0, "spot_lights": 0}
    pooled_active = pooled_lights_out is not None
    should_emit_pool = pooled_active if emit_light_pool is None else bool(emit_light_pool)
    if pooled_active:
        counts["pooled_lights"] = 0
        counts["pool_spot_lights"] = 0
    prop_seq = 0
    spot_seq = 0
    use_chunking = bool(
        level_dir is not None
        and chunk_size_m > 0.0
        and ((network_ir is not None) if batch_chunks is None else bool(batch_chunks))
    )

    _blocked_prop_kinds = (
        ReservationKind.CARRIAGEWAY.value,
        ReservationKind.BRIDGE.value,
        ReservationKind.GUARDRAIL.value,
        ReservationKind.BUILDING.value,
        ReservationKind.FENCE.value,
        ReservationKind.CROSSWALK.value,
        ReservationKind.ISLAND.value,
        ReservationKind.RAIL_CROSSING.value,
        ReservationKind.SIGN.value,
        ReservationKind.SIGNAL.value,
        ReservationKind.GANTRY.value,
        ReservationKind.POLE.value,
    )

    def _reserve_prop(
        category: str,
        key_tag: str,
        x: float,
        y: float,
        min_sep: float,
        any_sep: float = 2.2,
        *,
        res_kind: str = ReservationKind.POLE.value,
        res_radius: float = 0.40,
        res_clearance: float = 0.35,
        blocked_kinds: tuple[str, ...] = _blocked_prop_kinds,
    ) -> bool:
        nonlocal prop_seq
        if not _in_terrain_bounds(x, y, build):
            return False
        if not dedupe.allow(category, x, y, min_sep):
            return False
        if not dedupe.allow("_any", x, y, any_sep):
            return False
        if res_idx is not None:
            if not res_idx.try_reserve_prop(
                f"prop_{key_tag}_{prop_seq + 1}",
                res_kind,
                x,
                y,
                res_radius,
                min_clearance_m=res_clearance,
                blocked_kinds=blocked_kinds,
            ):
                return False
        prop_seq += 1
        return True

    def _emit_stock(
        category: str,
        key_tag: str,
        shape: str,
        x: float,
        y: float,
        z: float,
        yaw: float,
        min_sep: float,
        any_sep: float = 2.2,
        *,
        res_kind: str = ReservationKind.POLE.value,
        res_radius: float = 0.40,
        res_clearance: float = 0.35,
        blocked_kinds: tuple[str, ...] = _blocked_prop_kinds,
    ) -> bool:
        if not _reserve_prop(
            category,
            key_tag,
            x,
            y,
            min_sep,
            any_sep,
            res_kind=res_kind,
            res_radius=res_radius,
            res_clearance=res_clearance,
            blocked_kinds=blocked_kinds,
        ):
            return False
        obj = _make_tsstatic(
            tree.level_id,
            key=f"prop_{key_tag}_{prop_seq}",
            shape_name=shape,
            x=x,
            y=y,
            z=z,
            yaw_rad=yaw,
            parent=parent_name,
        )
        tree.add_object(group_path, obj)
        return True

    drivable_roads = [r for r in roads if r.drivable and not r.tunnel and r.points.shape[0] >= 2]

    # Build endpoint junction graph for priority / give-way / bridge signs
    junc_arms: dict[tuple[int, int], list[tuple[Road, bool, float, float]]] = {}
    for road in drivable_roads:
        pts = road.points
        for at_end in (False, True):
            p_end = pts[-1] if at_end else pts[0]
            p_in = pts[-2] if at_end else pts[1]
            dx = float(p_in[0] - p_end[0])
            dy = float(p_in[1] - p_end[1])
            dlen = math.hypot(dx, dy)
            if dlen > 1e-6:
                jkey = (round(float(p_end[0]) * 2.0), round(float(p_end[1]) * 2.0))
                junc_arms.setdefault(jkey, []).append((road, at_end, dx / dlen, dy / dlen))

    # 1. Signs (P4/P5 GOST when network_ir is provided, else legacy stock SIGN_SHAPES)
    if network_ir is None:
        for road in drivable_roads:
            if road.bridge or road.highway not in _SIGNED_HIGHWAYS:
                continue
            pts = road.points
            _, cum = _polyline_cum_len(pts)
            total_len = float(cum[-1])
            if total_len < 30.0:
                continue
            shoulder_off = road.half_width_m + 1.25

            # Speed limit sign (3.24) near start (facing forward travel)
            sx, sy, tx, ty = _sample_polyline_at(pts, cum, min(18.0, total_len * 0.25))
            rx, ry = sx + ty * shoulder_off, sy - tx * shoulder_off
            if _is_shoulder_clear(rx, ry, road.osm_id, road.layer, idx, margin_m=0.8):
                gz = _sample_z(rx, ry, build) - 0.05
                if _emit_stock("speed", f"spd_{road.osm_id}", SIGN_SHAPES[_speed_sign_key(road.maxspeed_kph)], rx, ry, gz, _sign_yaw_for_travel(tx, ty), 55.0, res_kind=ReservationKind.SIGN.value):
                    counts["signs"] += 1

            # Reverse-direction speed sign on long two-way highways
            if not road.oneway and total_len >= 160.0 and road.highway in _LIT_HIGHWAYS:
                sx2, sy2, tx2, ty2 = _sample_polyline_at(pts, cum, total_len - 18.0)
                lx2, ly2 = sx2 - ty2 * shoulder_off, sy2 + tx2 * shoulder_off
                if _is_shoulder_clear(lx2, ly2, road.osm_id, road.layer, idx, margin_m=0.8):
                    gz = _sample_z(lx2, ly2, build) - 0.05
                    if _emit_stock("speed", f"spdr_{road.osm_id}", SIGN_SHAPES[_speed_sign_key(road.maxspeed_kph)], lx2, ly2, gz, _sign_yaw_for_travel(-tx2, -ty2), 55.0, res_kind=ReservationKind.SIGN.value):
                        counts["signs"] += 1

            # Sharp bend warning signs on curves >= 35 deg
            if pts.shape[0] >= 3 and road.highway in _LIT_HIGHWAYS:
                for vi in range(1, pts.shape[0] - 1):
                    v0 = pts[vi - 1]
                    v1 = pts[vi]
                    v2 = pts[vi + 1]
                    ax, ay = float(v1[0] - v0[0]), float(v1[1] - v0[1])
                    bx, by = float(v2[0] - v1[0]), float(v2[1] - v1[1])
                    la, lb = math.hypot(ax, ay), math.hypot(bx, by)
                    if la < 8.0 or lb < 8.0:
                        continue
                    cross = (ax * by - ay * bx) / (la * lb)
                    dot = (ax * bx + ay * by) / (la * lb)
                    if dot > math.cos(math.radians(38.0)):
                        continue
                    warn_d = max(5.0, float(cum[vi]) - 32.0)
                    wx, wy, wtx, wty = _sample_polyline_at(pts, cum, warn_d)
                    prx, pry = wx + wty * shoulder_off, wy - wtx * shoulder_off
                    if _is_shoulder_clear(prx, pry, road.osm_id, road.layer, idx, margin_m=0.8):
                        sign_k = "warn_bend_l" if cross > 0 else "warn_bend_r"
                        gz = _sample_z(prx, pry, build) - 0.05
                        if _emit_stock("warn_bend", f"bend_{road.osm_id}", SIGN_SHAPES[sign_k], prx, pry, gz, _sign_yaw_for_travel(wtx, wty), 90.0, res_kind=ReservationKind.SIGN.value):
                            counts["signs"] += 1

    # Priority / Give-Way signs at junctions & Bridge warning signs (legacy path)
    if network_ir is None:
        prio_by_id = {r.osm_id: r.priority for r in drivable_roads}

        def _max_intersecting_priority(x: float, y: float, owner_id: int, layer: int) -> int:
            best_p = 0
            cell = (math.floor(x / idx.cell_size_m), math.floor(y / idx.cell_size_m))
            for si in idx.grid.get(cell, ()):
                seg = idx.segments[si]
                if seg.owner_id == owner_id or seg.layer != layer:
                    continue
                dx, dy = seg.bx - seg.ax, seg.by - seg.ay
                len2 = dx * dx + dy * dy
                t = max(0.0, min(1.0, ((x - seg.ax) * dx + (y - seg.ay) * dy) / len2)) if len2 > 0.0 else 0.0
                dist = math.hypot(seg.ax + t * dx - x, seg.ay + t * dy - y)
                if dist <= seg.half_width + 1.5:
                    best_p = max(best_p, prio_by_id.get(seg.owner_id, 0))
            return best_p

        for arms in junc_arms.values():
            max_prio = max(r.priority for r, _, _, _ in arms)
            for road, at_end, dx_in, dy_in in arms:
                if road.bridge:
                    continue
                pts = road.points
                _, cum = _polyline_cum_len(pts)
                total_len = float(cum[-1])
                if total_len < 20.0:
                    continue
                p_end = pts[-1] if at_end else pts[0]
                eff_max_prio = max(max_prio, _max_intersecting_priority(float(p_end[0]), float(p_end[1]), road.osm_id, road.layer))
                tx, ty = -dx_in, -dy_in
                dist_from_end = min(11.0, total_len * 0.4)
                s_pos = (total_len - dist_from_end) if at_end else dist_from_end
                sx, sy, _, _ = _sample_polyline_at(pts, cum, s_pos)
                shoulder_off = road.half_width_m + 1.15
                rx, ry = sx + ty * shoulder_off, sy - tx * shoulder_off
                if not _is_shoulder_clear(rx, ry, road.osm_id, road.layer, idx, margin_m=0.8):
                    continue

                partner_bridge = any(r.bridge for r, _, _, _ in arms if r.osm_id != road.osm_id)
                if partner_bridge and total_len >= 32.0:
                    b_pos = (total_len - min(32.0, total_len * 0.7)) if at_end else min(32.0, total_len * 0.7)
                    bx, by, _, _ = _sample_polyline_at(pts, cum, b_pos)
                    brx, bry = bx + ty * shoulder_off, by - tx * shoulder_off
                    if _is_shoulder_clear(brx, bry, road.osm_id, road.layer, idx, margin_m=0.8):
                        gz = _sample_z(brx, bry, build) - 0.05
                        if _emit_stock("bridge_sign", f"brs_{road.osm_id}", SIGN_SHAPES["bridge"], brx, bry, gz, _sign_yaw_for_travel(tx, ty), 35.0, res_kind=ReservationKind.SIGN.value):
                            counts["signs"] += 1

                is_t_or_multi = len(arms) >= 3 or eff_max_prio > road.priority
                if not is_t_or_multi:
                    continue
                gz = _sample_z(rx, ry, build) - 0.05
                if road.priority <= eff_max_prio - 15 and road.highway in _SIGNED_HIGHWAYS | {"residential", "unclassified"}:
                    sk = "stop" if road.width_m < 6.0 else "give_way"
                    if _emit_stock("priority", f"gw_{road.osm_id}", SIGN_SHAPES[sk], rx, ry, gz, _sign_yaw_for_travel(tx, ty), 18.0, res_kind=ReservationKind.SIGN.value):
                        counts["signs"] += 1
                elif len(arms) >= 3 and road.priority == eff_max_prio and road.highway in _LIT_HIGHWAYS:
                    if _emit_stock("priority_main", f"pr_{road.osm_id}", SIGN_SHAPES["priority_road"], rx, ry, gz, _sign_yaw_for_travel(tx, ty), 75.0, res_kind=ReservationKind.SIGN.value):
                        counts["signs"] += 1

    # 2. OSM Crosswalk Signs & Bus Stops
    if network_ir is not None:
        # Bus stop shelters from RoadNetworkIR (5.16 signs are emitted by signage.py)
        shelter_blocked = (
            ReservationKind.CARRIAGEWAY.value,
            ReservationKind.BRIDGE.value,
            ReservationKind.GUARDRAIL.value,
            ReservationKind.BUILDING.value,
            ReservationKind.FENCE.value,
            ReservationKind.CROSSWALK.value,
            ReservationKind.ISLAND.value,
            ReservationKind.RAIL_CROSSING.value,
            ReservationKind.POLE.value,
        )
        for bs in network_ir.bus_stops:
            if not emit_bus_shelters or not bs.has_shelter:
                continue
            seg = network_ir.get_segment(bs.segment_id)
            if seg is None or seg.bridge:
                continue
            tx, ty = bs.tangent_xy
            out_dir = (-ty, tx) if bs.side == "left" else (ty, -tx)
            in_dir = (-out_dir[0], -out_dir[1])
            bx = bs.xy[0] + out_dir[0] * 0.6
            by = bs.xy[1] + out_dir[1] * 0.6
            if _is_prop_clear_of_all_roads(bx, by, idx, margin_m=1.2):
                gz = _sample_z(bx, by, build) - 0.02
                if _emit_stock(
                    "bus_stop",
                    f"bus_{bs.stop_id}",
                    BUS_STOP_SHELTER,
                    bx,
                    by,
                    gz,
                    _inward_x_neg_yaw(in_dir[0], in_dir[1]),
                    60.0,
                    res_kind=ReservationKind.BUS_STOP.value,
                    res_radius=0.8,
                    res_clearance=0.4,
                    blocked_kinds=shelter_blocked,
                ):
                    counts["bus_stops"] += 1
    elif osm_data is not None and projection is not None:
        paved_candidates = [r for r in drivable_roads if not r.bridge and r.highway in _SIGNED_HIGHWAYS]
        cand_cell = 32.0
        cand_grid: dict[tuple[int, int], list[tuple[Road, float, float, float, float]]] = {}
        for r in paved_candidates:
            pts = r.points
            for i in range(pts.shape[0] - 1):
                ax, ay = float(pts[i, 0]), float(pts[i, 1])
                bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
                seg = (r, ax, ay, bx, by)
                gx0 = math.floor(min(ax, bx) / cand_cell)
                gx1 = math.floor(max(ax, bx) / cand_cell)
                gy0 = math.floor(min(ay, by) / cand_cell)
                gy1 = math.floor(max(ay, by) / cand_cell)
                for gx in range(gx0, gx1 + 1):
                    for gy in range(gy0, gy1 + 1):
                        cand_grid.setdefault((gx, gy), []).append(seg)

        for nid, tags in osm_data.node_tags.items():
            hw_tag = tags.get("highway", "")
            pt_tag = tags.get("public_transport", "")
            is_bus = hw_tag == "bus_stop" or (pt_tag == "platform" and tags.get("bus") == "yes")
            is_cross = hw_tag == "crossing"
            if not is_bus and not is_cross:
                continue
            lon_lat = osm_data.nodes.get(nid)
            if lon_lat is None:
                continue
            wx, wy = projection.geo_to_world(lon_lat[0], lon_lat[1])
            cx_cell = math.floor(wx / cand_cell)
            cy_cell = math.floor(wy / cand_cell)
            best: tuple[float, Road, float, float, float, float] | None = None
            for gx in range(cx_cell - 1, cx_cell + 2):
                for gy in range(cy_cell - 1, cy_cell + 2):
                    for r, ax, ay, bx, by in cand_grid.get((gx, gy), ()):
                        dx, dy = bx - ax, by - ay
                        len2 = dx * dx + dy * dy
                        t = max(0.0, min(1.0, ((wx - ax) * dx + (wy - ay) * dy) / len2)) if len2 > 0.0 else 0.0
                        cx, cy = ax + t * dx, ay + t * dy
                        d = math.hypot(cx - wx, cy - wy)
                        if d < 28.0 and (best is None or d < best[0]):
                            slen = math.sqrt(len2) if len2 > 1e-9 else 1.0
                            best = (d, r, cx, cy, dx / slen, dy / slen)
            if best is None:
                continue
            _, road, cx, cy, tx, ty = best
            # Pick whichever side of road the OSM stop node sits on
            cross_side = (wx - cx) * (-ty) + (wy - cy) * tx
            left_normal = (-ty, tx)
            out_dir = left_normal if cross_side >= 0 else (ty, -tx)
            in_dir = (-out_dir[0], -out_dir[1])
            travel_tx, travel_ty = (-tx, -ty) if cross_side >= 0 else (tx, ty)

            if is_bus:
                if emit_bus_shelters:
                    bx = cx + out_dir[0] * (road.half_width_m + 2.4)
                    by = cy + out_dir[1] * (road.half_width_m + 2.4)
                    if _is_shoulder_clear(bx, by, road.osm_id, road.layer, idx, margin_m=1.2):
                        gz = _sample_z(bx, by, build) - 0.02
                        if _emit_stock("bus_stop", f"bus_{nid}", BUS_STOP_SHELTER, bx, by, gz, _inward_x_neg_yaw(in_dir[0], in_dir[1]), 60.0):
                            counts["bus_stops"] += 1
                            sx = bx - travel_tx * 3.0 + in_dir[0] * 0.9
                            sy = by - travel_ty * 3.0 + in_dir[1] * 0.9
                            if _is_shoulder_clear(sx, sy, road.osm_id, road.layer, idx, margin_m=0.8):
                                _emit_stock("bus_sign", f"bussign_{nid}", BUS_STOP_SIGN, sx, sy, _sample_z(sx, sy, build) - 0.05, _sign_yaw_for_travel(travel_tx, travel_ty), 15.0)
            elif is_cross:
                zx = cx + out_dir[0] * (road.half_width_m + 1.2)
                zy = cy + out_dir[1] * (road.half_width_m + 1.2)
                if _is_shoulder_clear(zx, zy, road.osm_id, road.layer, idx, margin_m=0.8):
                    gz = _sample_z(zx, zy, build) - 0.05
                    if _emit_stock("zebra", f"zeb_{nid}", SIGN_SHAPES["zebra"], zx, zy, gz, _sign_yaw_for_travel(travel_tx, travel_ty), 35.0):
                        counts["signs"] += 1

    # 3. Streetlights & Utility Poles (step clear of signs & bus stops via any_sep=5.0)
    for road in drivable_roads:
        if road.bridge:
            continue
        is_lit = road.highway in _LIT_HIGHWAYS
        is_util = road.highway in _UTILITY_POLE_HIGHWAYS
        if not is_lit and not is_util:
            continue
        pts = road.points
        _, cum = _polyline_cum_len(pts)
        total_len = float(cum[-1])

    # Helper to validate guardrail point & mesh clearance against all carriageways + IR forks
    _fork_nodes_xy: list[tuple[float, float]] = []
    if network_ir is not None:
        for j in network_ir.junctions:
            if j.kind in {
                JunctionKind.ONEWAY_SPLIT_MERGE.value,
                JunctionKind.T_JUNCTION.value,
                JunctionKind.FOUR_WAY.value,
                JunctionKind.MULTILANE.value,
                JunctionKind.ROUNDABOUT.value,
            }:
                _fork_nodes_xy.append(j.xy)
        # Ensure CarriagewayIndex also covers any RoadSegmentIR not already in `roads`
        if carriageway_index is None:
            known_ids = {r.osm_id for r in drivable_roads}
            for seg_ir in network_ir.segments:
                if seg_ir.drivable and not seg_ir.tunnel and seg_ir.osm_way_id not in known_ids and seg_ir.points_xy.shape[0] >= 2:
                    idx.add_polyline(
                        seg_ir.points_xy,
                        half_width_m=seg_ir.half_width_m,
                        owner_id=seg_ir.osm_way_id,
                        layer=seg_ir.layer,
                        highway=seg_ir.highway,
                    )

    def _guardrail_point_ok(gx: float, gy: float) -> bool:
        if not _is_prop_clear_of_all_roads(gx, gy, idx, margin_m=0.45):
            return False
        if _fork_nodes_xy and any((gx - fx) ** 2 + (gy - fy) ** 2 < 36.0 for fx, fy in _fork_nodes_xy):
            return False
        if res_idx is not None and not res_idx.is_clear(
            gx,
            gy,
            0.45,
            kinds=(
                ReservationKind.CARRIAGEWAY.value,
                ReservationKind.BRIDGE.value,
                ReservationKind.CROSSWALK.value,
                ReservationKind.ISLAND.value,
            ),
        ):
            return False
        return True

    def _emit_all_guardrails() -> None:
        if level_dir is None:
            return
        props_dir = level_dir / "art" / "shapes" / "road_props"
        mat_written = False
        gr_seq = 0

        def _emit_guardrail_run(run_xy: np.ndarray, road: Road, inward_side: float, tag: str) -> None:
            nonlocal mat_written, gr_seq
            if run_xy.shape[0] < 2:
                return
            valid_runs: list[list[tuple[float, float]]] = []
            curr: list[tuple[float, float]] = []
            for k_pt in range(run_xy.shape[0]):
                pt = (float(run_xy[k_pt, 0]), float(run_xy[k_pt, 1]))
                if not _guardrail_point_ok(pt[0], pt[1]):
                    if len(curr) >= 3:
                        valid_runs.append(curr)
                    curr = []
                    continue
                if curr and not _segment_clear_of_all_roads(curr[-1], pt, idx, margin_m=0.40):
                    if len(curr) >= 3:
                        valid_runs.append(curr)
                    curr = [pt]
                else:
                    curr.append(pt)
            if len(curr) >= 3:
                valid_runs.append(curr)

            for vrun in valid_runs:
                v_arr = np.asarray(vrun, dtype=np.float64)
                pts_3d = np.column_stack(
                    (
                        v_arr[:, 0],
                        v_arr[:, 1],
                        np.array([_sample_z(float(p[0]), float(p[1]), build) for p in v_arr], dtype=np.float64),
                    )
                )
                mesh = build_wbeam_guardrail_mesh(pts_3d, inward_side=inward_side, localize=True)
                if not mesh.triangles:
                    continue
                # Post-mesh vertex safety check: no guardrail vertex may intrude inside any carriageway
                ox_m, oy_m, _ = mesh.origin
                if any(
                    not _is_prop_clear_of_all_roads(ox_m + vx, oy_m + vy, idx, margin_m=0.05)
                    for vx, vy, _ in mesh.positions
                ):
                    continue
                if not mat_written:
                    emit_road_props_materials(level_dir, tree.level_id)
                    mat_written = True
                gr_seq += 1
                mesh_name = f"guardrail_{tag}_{gr_seq}"
                dae_path = props_dir / f"{mesh_name}.dae"
                export_guardrail_dae(dae_path, mesh, mesh_name)
                if res_idx is not None:
                    res_idx.reserve_polyline(
                        mesh_name,
                        ReservationKind.GUARDRAIL.value,
                        v_arr,
                        0.40,
                        owner_id=str(road.osm_id),
                    )
                obj = _make_tsstatic(
                    tree.level_id,
                    key=mesh_name,
                    shape_name=f"/levels/{tree.level_id}/art/shapes/road_props/{mesh_name}.dae",
                    x=mesh.origin[0],
                    y=mesh.origin[1],
                    z=mesh.origin[2],
                    yaw_rad=0.0,
                    parent=parent_name,
                    collision_type="Collision Mesh",
                    use_instance_render_data=False,
                )
                tree.add_object(group_path, obj)
                counts["guardrails"] += 1

        # 4a) Bridgehead guardrails (~28m approach leading into both portals of every bridge)
        for road in drivable_roads:
            if not road.bridge:
                continue
            pts = road.points
            for at_end in (False, True):
                p0 = pts[-1] if at_end else pts[0]
                p_in = pts[-2] if at_end else pts[1]
                jkey = (round(float(p0[0]) * 2.0), round(float(p0[1]) * 2.0))
                app_arms = [(r, r_at_end) for r, r_at_end, _, _ in junc_arms.get(jkey, ()) if not r.bridge]

                if len(app_arms) == 1:
                    app_road, app_at_end = app_arms[0]
                    app_pts = app_road.points
                    _, app_cum = _polyline_cum_len(app_pts)
                    app_len = float(app_cum[-1])
                    if app_len < 8.0:
                        continue
                    max_back = min(28.0, app_len - 1.5)
                    off = app_road.half_width_m + 0.55
                    ds_vals = np.linspace(max_back, 1.5, max(3, int(round((max_back - 1.5) / 3.0)) + 1))
                    for side_sign in (-1.0, 1.0):
                        samples: list[tuple[float, float]] = []
                        for ds in ds_vals:
                            s_d = (app_len - float(ds)) if app_at_end else float(ds)
                            cx, cy, tx, ty = _sample_polyline_at(app_pts, app_cum, s_d)
                            ttx, tty = (tx, ty) if app_at_end else (-tx, -ty)
                            lnx, lny = -tty, ttx
                            gx = cx + side_sign * off * lnx
                            gy = cy + side_sign * off * lny
                            if _in_terrain_bounds(gx, gy, build) and _guardrail_point_ok(gx, gy):
                                samples.append((gx, gy))
                            elif len(samples) >= 3:
                                break
                            else:
                                samples.clear()
                        if len(samples) >= 3:
                            _emit_guardrail_run(np.asarray(samples, dtype=np.float64), road, inward_side=-side_sign, tag=f"br{road.osm_id}")
                elif len(app_arms) == 0:
                    off = road.half_width_m + 0.55
                    vx, vy = float(p0[0] - p_in[0]), float(p0[1] - p_in[1])
                    vlen = math.hypot(vx, vy)
                    if vlen <= 1e-6:
                        continue
                    ux, uy = vx / vlen, vy / vlen
                    nx, ny = -uy, ux
                    for side_sign in (-1.0, 1.0):
                        samples = []
                        for ds in np.linspace(28.0, 1.5, 10):
                            cx = float(p0[0]) + ux * float(ds) + side_sign * off * nx
                            cy = float(p0[1]) + uy * float(ds) + side_sign * off * ny
                            if not _in_terrain_bounds(cx, cy, build):
                                continue
                            if _guardrail_point_ok(cx, cy):
                                samples.append((cx, cy))
                            elif len(samples) >= 3:
                                break
                            else:
                                samples.clear()
                        if len(samples) >= 3:
                            _emit_guardrail_run(np.asarray(samples, dtype=np.float64), road, inward_side=side_sign, tag=f"br{road.osm_id}")

        # 4b) Outer curve & steep embankment guardrails along major highways
        for road in drivable_roads:
            if road.bridge or road.highway not in _GUARDRAIL_HIGHWAYS:
                continue
            pts = road.points
            _, cum = _polyline_cum_len(pts)
            total_len = float(cum[-1])
            if total_len < 40.0 or build is None or not hasattr(build, "elevations"):
                continue
            step = 4.0
            n_s = max(2, int(total_len / step) + 1)
            ds_arr = np.linspace(0.0, total_len, n_s)
            off = road.half_width_m + 0.60
            for side_sign in (-1.0, 1.0):
                run: list[tuple[float, float]] = []
                for k, d in enumerate(ds_arr):
                    cx, cy, tx, ty = _sample_polyline_at(pts, cum, float(d))
                    nx, ny = -ty, tx
                    gx = cx + side_sign * off * nx
                    gy = cy + side_sign * off * ny
                    out_x = cx + side_sign * (off + 4.0) * nx
                    out_y = cy + side_sign * (off + 4.0) * ny
                    if not (_in_terrain_bounds(gx, gy, build) and _in_terrain_bounds(out_x, out_y, build)):
                        if len(run) >= 5:
                            _emit_guardrail_run(np.asarray(run, dtype=np.float64), road, inward_side=-side_sign, tag=f"emb{road.osm_id}")
                        run = []
                        continue
                    z_road = _sample_z(cx, cy, build)
                    z_out = _sample_z(out_x, out_y, build)
                    steep_drop = (z_road - z_out) > 2.2
                    sharp_outer = False
                    if 0 < k < len(ds_arr) - 1:
                        _, _, txp, typ = _sample_polyline_at(pts, cum, float(ds_arr[k - 1]))
                        _, _, txn, tyn = _sample_polyline_at(pts, cum, float(ds_arr[k + 1]))
                        turn_cross = txp * tyn - typ * txn
                        if (turn_cross > 0.08 and side_sign < 0.0) or (turn_cross < -0.08 and side_sign > 0.0):
                            sharp_outer = True
                    if (steep_drop or sharp_outer) and _guardrail_point_ok(gx, gy):
                        run.append((gx, gy))
                    else:
                        if len(run) >= 5:
                            _emit_guardrail_run(np.asarray(run, dtype=np.float64), road, inward_side=-side_sign, tag=f"emb{road.osm_id}")
                        run = []
                if len(run) >= 5:
                    _emit_guardrail_run(np.asarray(run, dtype=np.float64), road, inward_side=-side_sign, tag=f"emb{road.osm_id}")

    if network_ir is not None:
        # Place guardrails first so signs & poles reserve clear of them, then P4/P5 GOST signage + overhead gantries
        _emit_all_guardrails()
        from ivanovo2beam.roads.signage import place_gost_signage_for_network

        _, sig_stats = place_gost_signage_for_network(
            tree,
            network_ir,
            build,
            level_dir=level_dir,
            osm_data=osm_data,
            projection=projection,
            group_path=group_path,
            carriageway_index=idx,
            reservation_index=res_idx,
            chunk_size_m=chunk_size_m,
            batch_chunks=use_chunking,
            config=config,
        )
        counts["signs"] += int(sig_stats.get("signs", 0))
        counts["sign_chunks"] += int(sig_stats.get("sign_chunks", 0))
        if sig_stats.get("overhead_gantries"):
            counts["overhead_gantries"] = int(sig_stats["overhead_gantries"])

    # 3. Streetlights & Utility Poles (step clear of signs, guardrails & bus stops via any_sep=5.0)
    roads_cfg = getattr(config, "roads", config) if config is not None else None
    eff_density = max(
        0.25,
        min(
            2.0,
            float(
                streetlight_density
                if streetlight_density is not None
                else getattr(roads_cfg, "streetlight_density", 1.0)
            ),
        ),
    )
    eff_max_spots = int(
        max_spot_lights
        if max_spot_lights is not None
        else getattr(roads_cfg, "max_streetlight_spots", DEFAULT_MAX_STREETLIGHT_SPOTS)
    )
    expand_res_spots = bool(getattr(roads_cfg, "urban_residential_spotlights", False))

    # Index IR metadata per OSM way (in_settlement & explicit OSM lit=yes/no)
    ir_lit_by_way: dict[int, bool | None] = {}
    ir_urban_by_way: dict[int, bool] = {}
    if network_ir is not None:
        for seg_ir in network_ir.segments:
            if seg_ir.lit is not None:
                ir_lit_by_way[seg_ir.osm_way_id] = seg_ir.lit
            if seg_ir.in_settlement:
                ir_urban_by_way[seg_ir.osm_way_id] = True

    pole_chunks: dict[tuple[int, int], list[tuple[str, float, float, float, float]]] = {}
    wire_chunks: dict[tuple[int, int], list[tuple[tuple[float, float, float], tuple[float, float, float], float]]] = {}
    placed_pole_coords: list[tuple[float, float]] = []

    def _emit_lamp_spotlight(
        *,
        lamp_kind: str,
        tag_id: str,
        lx: float,
        ly: float,
        lz: float,
        min_sep: float = STREETLIGHT_SPOT_SPACING_M,
        range_m: float = 32.0,
        brightness: float = 2.6,
        intensity: int = 2800,
    ) -> bool:
        nonlocal spot_seq
        if pooled_active and pooled_lights_out is not None:
            if not dedupe.allow("pooled_light", lx, ly, min_sep):
                return False
            role_code = POOLED_LIGHT_ROLE_CODES.get(lamp_kind, POOLED_LIGHT_ROLE_CODES["generic"])
            pooled_lights_out.append(
                [round(lx, 2), round(ly, 2), round(lz, 2), role_code, round(range_m, 1), round(brightness, 2)]
            )
            counts["pooled_lights"] += 1
            return True
        if counts["spot_lights"] >= eff_max_spots:
            return False
        if not dedupe.allow("spot_light", lx, ly, min_sep):
            return False
        spot_seq += 1
        prefix = {
            "sodium": "rusng_lamp_sodium",
            "led": "rusng_lamp_led",
            "courtyard": "rusng_lamp_courtyard",
        }.get(lamp_kind, "rusng_lamp")
        tree.add_object(
            group_path,
            _make_streetlight_spotlight(
                tree.level_id,
                key=f"{prefix}_{tag_id}_{spot_seq}",
                x=lx,
                y=ly,
                z=lz,
                parent=parent_name,
                lamp_kind=lamp_kind,
                range_m=range_m,
                brightness=brightness,
                intensity=intensity,
            ),
        )
        counts["spot_lights"] += 1
        return True

    for road in drivable_roads:
        if road.bridge:
            continue
        explicit_lit = ir_lit_by_way.get(road.osm_id)
        is_urban = ir_urban_by_way.get(road.osm_id, False)
        road_speed_kph = float(getattr(road, "maxspeed_kph", 0.0) or 0.0)
        archetype = classify_street_archetype(road)
        # On compact urban slices where the outer city boundary polygon lies outside the bbox
        # (`settlements = 0`), detect urban avenues/streets universally from adjacent buildings
        # or urban speed limits (<= 60 km/h on non-rural arterial/collector/secondary classes).
        if not is_urban and (
            _road_has_adjacent_buildings(road, res_idx)
            or (
                road.highway in {"primary", "secondary", "tertiary", "primary_link", "secondary_link", "tertiary_link"}
                and 0.0 < road_speed_kph <= 60.0
            )
        ):
            is_urban = True
        if is_urban and road.highway in {"primary", "secondary", "trunk"} and (
            getattr(road, "total_lanes", 2) >= 4 or road.width_m >= 12.0
        ):
            archetype = "avenue"
        is_lit = (
            (road.highway in _LIT_HIGHWAYS)
            or (explicit_lit is True)
            or (road.highway == "tertiary")
            or (archetype in {"avenue", "arterial", "collector"})
        )
        is_util = (road.highway in _UTILITY_POLE_HIGHWAYS) and not is_lit
        if not is_lit and not is_util:
            continue
        pts = road.points
        _, cum = _polyline_cum_len(pts)
        total_len = float(cum[-1])

        emit_spot_for_road = True
        lamp_kind = "sodium"
        spot_min_sep = STREETLIGHT_SPOT_SPACING_M
        spot_range_m = 32.0
        if road.highway == "residential":
            if explicit_lit is True:
                if total_len < 65.0:
                    continue
                spacing = 45.0 / eff_density
                dedupe_dist = 34.0 / eff_density
                pole_cat = "pole_lit"
                lamp_kind = "courtyard"
                emit_spot_for_road = True
                spot_min_sep = 45.0
                spot_range_m = 28.0
            else:
                if not road.name or road.width_m < 6.0 or total_len < 130.0:
                    continue
                spacing = 60.0 / eff_density
                dedupe_dist = 45.0 / eff_density
                # Named urban residential streets get emissive cobra luminaires on utility poles
                pole_cat = "pole_wood_lit" if is_urban else "pole_wood"
                lamp_kind = "courtyard"
                emit_spot_for_road = expand_res_spots and is_urban
                spot_min_sep = 48.0
                spot_range_m = 26.0
        elif road.highway == "tertiary" or archetype == "collector":
            min_len = 16.0 if is_urban else 65.0
            if total_len < min_len:
                continue
            spacing = (36.0 if is_urban else 45.0) / eff_density
            dedupe_dist = (26.0 if is_urban else 34.0) / eff_density
            pole_cat = "pole_lit"
            lamp_kind = "sodium" if is_urban else "led"
            emit_spot_for_road = True
            spot_min_sep = 28.0 if is_urban else 45.0
            spot_range_m = 32.0 if is_urban else 30.0
        elif archetype in {"avenue", "arterial"} or road.highway == "secondary":
            min_len = 10.0 if is_urban else 75.0
            if total_len < min_len:
                continue
            spacing = (26.0 if is_urban else 36.0) / eff_density
            dedupe_dist = (20.0 if is_urban else 28.0) / eff_density
            pole_cat = "pole_lit"
            lamp_kind = "sodium"
            emit_spot_for_road = True
            spot_min_sep = 22.0 if is_urban else 36.0
            spot_range_m = 36.0 if is_urban else 32.0
        elif road.highway in _LIT_HIGHWAYS:
            if "_link" in road.highway and total_len < 65.0:
                continue
            if is_urban and total_len < 10.0:
                continue
            spacing = (26.0 if is_urban else 36.0) / eff_density
            dedupe_dist = (20.0 if is_urban else 28.0) / eff_density
            pole_cat = "pole_lit"
            lamp_kind = "led" if (road.highway in {"motorway", "trunk"} and not is_urban) else "sodium"
            spot_min_sep = 22.0 if is_urban else 36.0
            spot_range_m = 36.0 if is_urban else 32.0
        else:
            # Explicit lit=yes on unclassified / living_street / service
            min_len = 24.0 if is_urban else 65.0
            if total_len < min_len:
                continue
            spacing = 42.0 / eff_density
            dedupe_dist = 32.0 / eff_density
            pole_cat = "pole_lit"
            lamp_kind = "courtyard"
            emit_spot_for_road = True
            spot_min_sep = 40.0
            spot_range_m = 30.0

        # Short urban segments (split between crosswalks/junctions) still get a single midpoint lamp pole
        # instead of being skipped entirely (fixes dark avenues on dense urban OSM networks).
        short_urban_lit = is_urban and is_lit and total_len < spacing and total_len >= 10.0
        if total_len < spacing and not short_urban_lit:
            continue
        pole_shape = POLE_LIGHT_SINGLE if is_lit else POLE_WOOD_OLD
        pole_off = road.half_width_m + (1.65 if is_lit else 2.1)
        z_embed = 0.15 if is_lit else 0.05
        side_sign = _canonical_pole_side_sign(pts, oneway=road.oneway)
        if short_urban_lit:
            sample_ds = [total_len * 0.5]
        else:
            edge_pad = min(8.0, total_len * 0.20) if (is_urban and is_lit) else 22.0
            sample_ds = []
            _d = edge_pad
            while _d <= total_len - edge_pad:
                sample_ds.append(_d)
                _d += spacing
            if is_urban and is_lit and not sample_ds:
                sample_ds = [total_len * 0.5]
        prev_pole: tuple[str, float, float, float, float, tuple[int, int], float, float] | None = None
        for d in sample_ds:
            px, py, tx, ty = _sample_polyline_smoothed_at(pts, cum, d, window_m=_POLE_SMOOTH_WINDOW_M)
            out_x = side_sign * ty
            out_y = -side_sign * tx
            sx = px + out_x * pole_off
            sy = py + out_y * pole_off
            if _is_prop_clear_of_all_roads(sx, sy, idx, margin_m=1.2):
                resolved_in = _resolve_pole_orientation(
                    sx,
                    sy,
                    -out_x,
                    -out_y,
                    road,
                    idx,
                    is_lit=is_lit,
                )
                if resolved_in is None:
                    continue
                in_x, in_y = resolved_in
                gz = _sample_z(sx, sy, build) - z_embed
                yaw = _inward_x_pos_yaw(in_x, in_y)
                if use_chunking:
                    if _reserve_prop(pole_cat, f"pole_{road.osm_id}", sx, sy, dedupe_dist, any_sep=5.0, res_kind=ReservationKind.POLE.value):
                        ck = (math.floor(sx / chunk_size_m), math.floor(sy / chunk_size_m))
                        pole_chunks.setdefault(ck, []).append((pole_cat, sx, sy, gz, yaw))
                        placed_pole_coords.append((sx, sy))
                        counts["poles"] += 1
                        if (emit_spot_for_road or pooled_active) and pole_cat in {"pole_lit", "pole_wood_lit"}:
                            arm_reach = 1.78 if pole_cat == "pole_lit" else 1.26
                            lamp_z_off = 7.85 if pole_cat == "pole_lit" else 6.42
                            lx = sx + math.cos(yaw) * arm_reach
                            ly = sy + math.sin(yaw) * arm_reach
                            lz = gz + lamp_z_off
                            _emit_lamp_spotlight(
                                lamp_kind=lamp_kind,
                                tag_id=str(road.osm_id),
                                lx=lx,
                                ly=ly,
                                lz=lz,
                                min_sep=spot_min_sep * 0.90,
                                range_m=spot_range_m,
                                brightness=(2.1 if lamp_kind == "courtyard" else 2.6),
                                intensity=(2000 if lamp_kind == "courtyard" else 2800),
                            )
                        if prev_pole is not None:
                            p_cat, p_sx, p_sy, p_gz, p_yaw, p_ck, p_tx, p_ty = prev_pole
                            span_dist = math.hypot(sx - p_sx, sy - p_sy)
                            if (
                                p_cat == pole_cat
                                and 4.0 <= span_dist <= 65.0
                                and abs(gz - p_gz) <= 12.0
                            ):
                                span_ux = (sx - p_sx) / span_dist
                                span_uy = (sy - p_sy) / span_dist
                                angle_ok = (
                                    (span_ux * tx + span_uy * ty) >= _MAX_WIRE_TURN_COS
                                    and (span_ux * p_tx + span_uy * p_ty) >= _MAX_WIRE_TURN_COS
                                )
                                clear_ok = angle_ok and _segment_clear_of_all_roads(
                                    (p_sx, p_sy),
                                    (sx, sy),
                                    idx,
                                    margin_m=0.25,
                                )
                                if clear_ok:
                                    wire_offsets = (
                                        ((-0.50, 7.19), (0.0, 7.19), (0.50, 7.19))
                                        if pole_cat in {"pole_wood", "pole_wood_lit"}
                                        else ((0.0, 7.45),)
                                    )
                                    sag_nom = min(1.15, 0.014 * span_dist)
                                    safe_sag = sag_nom
                                    span_safe = True
                                    attach_z = wire_offsets[0][1]
                                    for t in (0.25, 0.5, 0.75):
                                        mx = p_sx + (sx - p_sx) * t
                                        my = p_sy + (sy - p_sy) * t
                                        zg = _sample_z(mx, my, build, fallback=min(p_gz, gz))
                                        z_lin = (p_gz + attach_z) + ((gz + attach_z) - (p_gz + attach_z)) * t
                                        clearance = z_lin - (zg + 4.8)
                                        if clearance < 0.0:
                                            span_safe = False
                                            break
                                        max_sag_t = clearance / max(4.0 * t * (1.0 - t), 1e-6)
                                        safe_sag = min(safe_sag, max_sag_t)
                                    if span_safe:
                                        c_p, s_p = math.cos(p_yaw), math.sin(p_yaw)
                                        c_c, s_c = math.cos(yaw), math.sin(yaw)
                                        for ly, lz in wire_offsets:
                                            p0 = (p_sx - s_p * ly, p_sy + c_p * ly, p_gz + lz)
                                            p1 = (sx - s_c * ly, sy + c_c * ly, gz + lz)
                                            wire_chunks.setdefault(p_ck, []).append((p0, p1, safe_sag))
                        prev_pole = (pole_cat, sx, sy, gz, yaw, ck, tx, ty)
                elif _emit_stock(pole_cat, f"pole_{road.osm_id}", pole_shape, sx, sy, gz, yaw, dedupe_dist, any_sep=5.0, res_kind=ReservationKind.POLE.value):
                    placed_pole_coords.append((sx, sy))
                    counts["poles"] += 1
                    if (emit_spot_for_road or pooled_active) and pole_cat in {"pole_lit", "pole_wood_lit"}:
                        arm_reach = 1.78 if pole_cat == "pole_lit" else 1.26
                        lamp_z_off = 7.85 if pole_cat == "pole_lit" else 6.42
                        lx = sx + math.cos(yaw) * arm_reach
                        ly = sy + math.sin(yaw) * arm_reach
                        lz = gz + lamp_z_off
                        _emit_lamp_spotlight(
                            lamp_kind=lamp_kind,
                            tag_id=str(road.osm_id),
                            lx=lx,
                            ly=ly,
                            lz=lz,
                            min_sep=spot_min_sep,
                            range_m=spot_range_m,
                            brightness=(2.1 if lamp_kind == "courtyard" else 2.6),
                            intensity=(2000 if lamp_kind == "courtyard" else 2800),
                        )

    # 3b. Dedicated neutral-LED safety lighting at urban crosswalks & major urban intersections
    if network_ir is not None and (pooled_active or counts["spot_lights"] < eff_max_spots):
        for cw in network_ir.crosswalks:
            if not (cw.has_zebra or cw.has_signals):
                continue
            seg_cw = network_ir.get_segment(cw.segment_id)
            if seg_cw is None or seg_cw.bridge or seg_cw.tunnel or not seg_cw.in_settlement:
                continue
            cwx, cwy = float(cw.xy[0]), float(cw.xy[1])
            if not _in_terrain_bounds(cwx, cwy, build):
                continue
            cwz = _sample_z(cwx, cwy, build) + 7.4
            _emit_lamp_spotlight(
                lamp_kind="led",
                tag_id=f"cw_{cw.crossing_id}",
                lx=cwx,
                ly=cwy,
                lz=cwz,
                min_sep=32.0,
                range_m=24.0,
                brightness=2.6,
                intensity=2600,
            )
        for junc in network_ir.junctions:
            if len(junc.approaches) < 3:
                continue
            any_urban_major = False
            for app in junc.approaches:
                s_app = network_ir.get_segment(app.segment_id)
                if s_app is not None and s_app.in_settlement and not s_app.bridge and s_app.highway in {
                    "trunk",
                    "primary",
                    "secondary",
                    "tertiary",
                }:
                    any_urban_major = True
                    break
            if not any_urban_major:
                continue
            jx, jy = float(junc.xy[0]), float(junc.xy[1])
            if not _in_terrain_bounds(jx, jy, build):
                continue
            jz = _sample_z(jx, jy, build) + 8.0
            _emit_lamp_spotlight(
                lamp_kind="led",
                tag_id=f"junc_{junc.node_id}",
                lx=jx,
                ly=jy,
                lz=jz,
                min_sep=42.0,
                range_m=32.0,
                brightness=2.5,
                intensity=2600,
            )

    if should_emit_pool and pooled_lights_out:
        n_slots = min(max(0, int(pool_size)), len(pooled_lights_out))
        for slot_idx in range(n_slots):
            tree.add_object(
                group_path,
                _make_pool_spotlight(
                    tree.level_id,
                    slot_idx=slot_idx,
                    parent=parent_name,
                ),
            )
            counts["spot_lights"] += 1
            counts["pool_spot_lights"] += 1

    if placed_pole_xy_out is not None:
        placed_pole_xy_out.extend(placed_pole_coords)

    if use_chunking and level_dir is not None and pole_chunks:
        emit_rusng_pole_assets(level_dir, tree.level_id)
        props_out_dir = level_dir / "art" / "shapes" / "props"
        for (ix, iy), p_list in sorted(pole_chunks.items()):
            chunk_name = f"rusng_pole_chunk_{ix}_{iy}"
            chunk_cx = (ix + 0.5) * chunk_size_m
            chunk_cy = (iy + 0.5) * chunk_size_m
            chunk_cz = round(min(p[3] for p in p_list), 3)
            xml = build_pole_chunk_xml(
                chunk_name,
                p_list,
                chunk_origin=(chunk_cx, chunk_cy, chunk_cz),
                wire_spans=wire_chunks.get((ix, iy), ()),
            )
            (props_out_dir / f"{chunk_name}.dae").write_text(xml, encoding="utf-8")
            has_lit_poles = any(p[0] in {"pole_lit", "pole_wood_lit"} for p in p_list)
            extra_fields = (
                {
                    "instanceColor": [0.0, 0.0, 0.0, 1.0],
                    "nightEmissive": "1",
                    "nightEmissiveColor": "255 199 117",
                }
                if has_lit_poles
                else None
            )
            obj = _make_tsstatic(
                tree.level_id,
                key=chunk_name,
                shape_name=f"/levels/{tree.level_id}/art/shapes/props/{chunk_name}.dae",
                x=chunk_cx,
                y=chunk_cy,
                z=chunk_cz,
                yaw_rad=0.0,
                parent=parent_name,
                collision_type="Collision Mesh",
                use_instance_render_data=has_lit_poles,
                extra_fields=extra_fields,
            )
            tree.add_object(group_path, obj)
            counts["pole_chunks"] += 1

    # 3b2. Russian Avenue B/W Painted Curbs & Open-Frame Cast-Iron Pedestrian Railings
    if use_chunking and level_dir is not None:
        curb_segs, rail_segs = build_avenue_curbs_and_railings(
            drivable_roads,
            network_ir,
            carriageway_index=idx,
            reservation_index=res_idx,
        )
        if curb_segs or rail_segs:
            emit_rusng_pole_assets(level_dir, tree.level_id)
            cr_counts = _export_curb_railing_chunks(
                tree,
                group_path,
                parent_name,
                level_dir,
                build,
                curb_segs,
                rail_segs,
                chunk_size_m=chunk_size_m,
            )
            counts["curb_railing_chunks"] = cr_counts["chunks"]
            counts["avenue_curbs"] = cr_counts["curbs"]
            counts["pedestrian_railings"] = cr_counts["railings"]

    # 3c. Procedural OSM Trolleybus Overhead Catenary (co-located with streetlights, config-toggleable)
    if network_ir is not None and any(s.trolley_wire for s in network_ir.segments):
        from ivanovo2beam.roads.trolleybus import export_trolleybus_catenary

        tb_objs, tb_stats = export_trolleybus_catenary(
            tree.level_id,
            level_dir,
            network_ir=network_ir,
            osm_data=osm_data,
            projection=projection,
            build=build,
            carriageway_index=idx,
            reservation_index=res_idx,
            existing_pole_positions=placed_pole_coords,
            chunk_size_m=chunk_size_m,
            parent=parent_name,
            enabled=trolleybus_wires,
            config=config,
        )
        for tb_obj in tb_objs:
            tree.add_object(group_path, tb_obj)
        if tb_objs:
            counts["trolleybus_chunks"] = int(tb_stats.get("chunks", 0))
            counts["trolleybus_poles"] = int(tb_stats.get("poles", 0))
            counts["trolleybus_wire_spans"] = int(tb_stats.get("wire_spans", 0))

    if network_ir is None:
        _emit_all_guardrails()

    return counts


def carriageway_index_clear(x: float, y: float, owner_road: Road, idx: CarriagewayIndex) -> bool:
    """Return True when ``(x, y)`` clears all drivable road carriageways."""
    _ = owner_road
    return _is_prop_clear_of_all_roads(x, y, idx, margin_m=0.8)


@dataclass(frozen=True, slots=True)
class AvenueCurbSegment:
    """One 0.5 m weathered concrete curb block along an urban avenue/arterial."""

    segment_id: str
    xy: tuple[float, float]
    yaw_rad: float
    length_m: float = 0.50
    width_m: float = 0.18
    height_m: float = 0.15
    is_white: bool = True
    color_hex: str = "#B6B6B1"
    road_prop_role: str = "russian_curb_bw"


@dataclass(frozen=True, slots=True)
class CastIronRailingSegment:
    """One 2.0 m open-frame weathered graphite-grey Russian pedestrian railing section."""

    segment_id: str
    xy: tuple[float, float]
    yaw_rad: float
    length_m: float = 2.00
    height_m: float = 0.85
    bar_count: int = 9
    rail_style: str = "open_frame_graphite"
    color_hex: str = "#4E5258"
    road_prop_role: str = "pedestrian_railing"


def _point_in_poly_xy(x: float, y: float, poly: Sequence[tuple[float, float]]) -> bool:
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _find_matching_ir_segment(road: Road, segs_by_way: dict[int, list[Any]]) -> Any | None:
    cands = segs_by_way.get(int(road.osm_id))
    if not cands:
        return None
    if len(cands) == 1 or road.points.shape[0] < 1:
        return cands[0]
    mid = road.points[road.points.shape[0] // 2]
    mx, my = float(mid[0]), float(mid[1])
    best = cands[0]
    best_d2 = float("inf")
    for s in cands:
        spts = s.points_xy
        if spts.shape[0] == 0:
            continue
        sm = spts[spts.shape[0] // 2]
        d2 = (float(sm[0]) - mx) ** 2 + (float(sm[1]) - my) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best = s
    return best


def _road_has_adjacent_buildings(
    road: Road,
    res_idx: SpatialReservationIndex | None,
    *,
    radius_m: float = 38.0,
) -> bool:
    if res_idx is None or road.points.shape[0] < 2:
        return False
    pts = road.points
    n = pts.shape[0]
    sample_indices = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
    bldg_kinds = (ReservationKind.BUILDING.value,)
    for si in sample_indices:
        px, py = float(pts[si, 0]), float(pts[si, 1])
        if not res_idx.is_clear(px, py, radius_m, kinds=bldg_kinds):
            return True
    return False


def _is_eligible_urban_curb_road(
    road: Road,
    seg_ir: Any | None,
    network_ir: RoadNetworkIR | None,
    res_idx: SpatialReservationIndex | None,
) -> bool:
    """Return True only for urban/suburban avenues & arterials — never rural highways."""
    if road.bridge or road.tunnel:
        return False
    hw = str(road.highway or "").lower()
    if hw in {"motorway", "motorway_link"}:
        return False

    speed_kph = float(getattr(seg_ir, "speed_limit_kph", 0.0) or road.maxspeed_kph or 0.0)
    if speed_kph > 60.0:
        return False

    if seg_ir is not None:
        archetype = classify_street_archetype(seg_ir)
        if archetype not in {"avenue", "arterial"}:
            return False
        role = str(getattr(seg_ir, "role", "") or "").lower()
        in_settlement = bool(getattr(seg_ir, "in_settlement", False))
        # Rural corridors (outside built-up area, or classified as highway outside settlement) never get urban curbs/railings
        if not in_settlement:
            if not _road_has_adjacent_buildings(road, res_idx):
                return False
            if role == "highway" or hw in {"trunk", "trunk_link"}:
                return False
        return True

    # Fallback when RoadSegmentIR is absent (e.g. standalone calls / lightweight fixtures)
    if getattr(road, "in_settlement", None) is False:
        return False
    archetype = classify_street_archetype(road)
    if archetype not in {"avenue", "arterial"}:
        return False
    if network_ir is not None and network_ir.settlements:
        mid = road.points[road.points.shape[0] // 2]
        mx, my = float(mid[0]), float(mid[1])
        inside_any = any(_point_in_poly_xy(mx, my, s.polygon_xy) for s in network_ir.settlements if s.polygon_xy)
        if not inside_any and not _road_has_adjacent_buildings(road, res_idx):
            return False
    return True


def build_avenue_curbs_and_railings(
    roads: Sequence[Road],
    network_ir: RoadNetworkIR | None,
    *,
    carriageway_index: CarriagewayIndex | None = None,
    reservation_index: SpatialReservationIndex | None = None,
    approach_start_m: float = 6.0,
    approach_end_m: float = 55.0,
    curb_offset_m: float = 0.25,
    railing_setback_m: float = 0.35,
    crosswalk_gap_m: float = 4.5,
) -> tuple[list[AvenueCurbSegment], list[CastIronRailingSegment]]:
    """Build weathered urban curbs and 0.85 m open-frame railings along urban avenues/arterials.

    Never places urban curbs or pedestrian railings on rural roads, highways
    outside built-up areas, or segments with ``maxspeed > 60``. Keeps crosswalk
    mouths cleanly open and verifies every piece clears ALL road carriageways.
    """
    idx = carriageway_index if carriageway_index is not None else build_carriageway_index(roads)
    res_idx = reservation_index
    if res_idx is None and network_ir is not None and getattr(network_ir, "urban", None) is not None:
        res_idx = network_ir.urban.reservation_index
    segs_by_way: dict[int, list[Any]] = {}
    if network_ir is not None:
        for s_ir in network_ir.segments:
            segs_by_way.setdefault(int(s_ir.osm_way_id), []).append(s_ir)

    curbs: list[AvenueCurbSegment] = []
    railings: list[CastIronRailingSegment] = []

    cw_points: list[tuple[float, float]] = []
    if network_ir is not None:
        for cw in network_ir.crosswalks:
            cw_points.append((float(cw.xy[0]), float(cw.xy[1])))

    def _near_crosswalk(px: float, py: float) -> bool:
        for cwx, cwy in cw_points:
            if math.hypot(px - cwx, py - cwy) < crosswalk_gap_m:
                return True
        return False

    def _in_crosswalk_railing_wing(px: float, py: float, wing_m: float = 18.0) -> bool:
        """Keep pedestrian railings strictly as short safety wings at real crosswalks (never medians/shopfronts)."""
        if not cw_points:
            return False
        for cwx, cwy in cw_points:
            dist = math.hypot(px - cwx, py - cwy)
            if crosswalk_gap_m <= dist <= wing_m:
                return True
        return False

    for road in roads:
        pts = road.points
        if pts.shape[0] < 2:
            continue
        seg_ir = _find_matching_ir_segment(road, segs_by_way)
        if not _is_eligible_urban_curb_road(road, seg_ir, network_ir, res_idx):
            continue
        _, cum = _polyline_cum_len(pts)
        total_len = float(cum[-1])
        if total_len < approach_start_m + 6.0:
            continue

        # Collect 10..40 m approach windows at both ends of the road segment
        windows: list[tuple[float, float]] = []
        s0_a, s1_a = approach_start_m, min(approach_end_m, total_len - approach_start_m)
        if s1_a - s0_a >= 2.0:
            windows.append((s0_a, s1_a))
        s0_b = max(approach_start_m, total_len - approach_end_m)
        s1_b = total_len - approach_start_m
        if s1_b - s0_b >= 2.0:
            if not windows or s0_b > windows[0][1] + 2.0:
                windows.append((s0_b, s1_b))
            else:
                windows[0] = (windows[0][0], max(windows[0][1], s1_b))

        curb_lat = road.half_width_m + max(0.20, curb_offset_m)
        rail_lat = curb_lat + max(0.25, railing_setback_m)

        for w_idx, (ws, we) in enumerate(windows):
            for side_sign in (-1.0, 1.0):
                # 1. Softened weathered alternating concrete curb blocks
                step_c = 0.50
                s = ws
                c_seq = 0
                while s <= we - step_c * 0.5:
                    px, py, tx, ty = _sample_polyline_smoothed_at(pts, cum, s, window_m=4.0)
                    out_x, out_y = side_sign * ty, -side_sign * tx
                    cx = px + out_x * curb_lat
                    cy = py + out_y * curb_lat
                    if not _near_crosswalk(cx, cy) and _is_prop_clear_of_all_roads(cx, cy, idx, margin_m=0.15):
                        is_white = (c_seq % 2) == 0
                        curbs.append(
                            AvenueCurbSegment(
                                segment_id=f"curb_{road.osm_id}_{w_idx}_{int(side_sign > 0)}_{c_seq}",
                                xy=(round(cx, 3), round(cy, 3)),
                                yaw_rad=round(math.atan2(ty, tx), 5),
                                is_white=is_white,
                                color_hex="#8C8E90" if is_white else "#828485",
                            )
                        )
                    c_seq += 1
                    s += step_c

                # 2. Low 0.85 m open-frame cast-iron pedestrian railings ONLY as ~18 m crosswalk safety wings
                #    (never wrapping entire medians or blocking ground-floor shop entrances; outer curb only on oneway).
                if road.oneway and side_sign < 0.0:
                    continue
                step_r = 2.00
                sr = ws + 1.0
                r_seq = 0
                while sr <= we - 0.5:
                    px, py, tx, ty = _sample_polyline_smoothed_at(pts, cum, sr, window_m=4.0)
                    out_x, out_y = side_sign * ty, -side_sign * tx
                    rx = px + out_x * rail_lat
                    ry = py + out_y * rail_lat
                    if (
                        not _near_crosswalk(rx, ry)
                        and _in_crosswalk_railing_wing(rx, ry, wing_m=18.0)
                        and _is_prop_clear_of_all_roads(rx, ry, idx, margin_m=0.35)
                    ):
                        railings.append(
                            CastIronRailingSegment(
                                segment_id=f"rail_{road.osm_id}_{w_idx}_{int(side_sign > 0)}_{r_seq}",
                                xy=(round(rx, 3), round(ry, 3)),
                                yaw_rad=round(math.atan2(ty, tx), 5),
                            )
                        )
                    r_seq += 1
                    sr += step_r

    return curbs, railings


def _build_curb_railing_chunk_xml(
    mesh_id: str,
    mat_tris: dict[str, list[tuple[int, int, int]]],
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
) -> str:
    """Build a lightweight multi-material COLLADA 1.4.1 ``.dae`` for curbs & railings."""
    mat_names = sorted(k for k, v in mat_tris.items() if v)
    pos_str = " ".join(f"{x:.4f} {y:.4f} {z:.4f}" for x, y, z in positions)
    nrm_str = " ".join(f"{x:.4f} {y:.4f} {z:.4f}" for x, y, z in normals)
    uv_str = " ".join(f"{u:.4f} {v:.4f}" for u, v in uvs)

    effects = "\n".join(
        f'    <effect id="{m}-effect"><profile_COMMON><technique sid="common"><phong>'
        f'<diffuse><color>0.5 0.5 0.5 1</color></diffuse></phong></technique></profile_COMMON></effect>'
        for m in mat_names
    )
    materials = "\n".join(
        f'    <material id="{m}" name="{m}"><instance_effect url="#{m}-effect"/></material>'
        for m in mat_names
    )
    tri_blocks = "\n".join(
        f'        <triangles material="{m}" count="{len(mat_tris[m])}">\n'
        f'          <input semantic="VERTEX" source="#{mesh_id}-verts" offset="0"/>\n'
        f'          <input semantic="NORMAL" source="#{mesh_id}-nrm" offset="1"/>\n'
        f'          <input semantic="TEXCOORD" source="#{mesh_id}-uv" offset="2" set="0"/>\n'
        f'          <p>{" ".join(f"{a} {a} {a} {b} {b} {b} {c} {c} {c}" for a, b, c in mat_tris[m])}</p>\n'
        f'        </triangles>'
        for m in mat_names
    )
    inst_mats = "\n".join(
        f'                <instance_material symbol="{m}" target="#{m}">'
        f'<bind_vertex_input semantic="CHANNEL1" input_semantic="TEXCOORD" input_set="0"/>'
        f'</instance_material>'
        for m in mat_names
    )
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">\n'
        '  <asset>\n'
        f'    <created>{_FIXED_TIMESTAMP}</created>\n'
        f'    <modified>{_FIXED_TIMESTAMP}</modified>\n'
        '    <unit name="meter" meter="1"/>\n'
        '    <up_axis>Z_UP</up_axis>\n'
        '  </asset>\n'
        f'  <library_effects>\n{effects}\n  </library_effects>\n'
        f'  <library_materials>\n{materials}\n  </library_materials>\n'
        '  <library_geometries>\n'
        f'    <geometry id="{mesh_id}-geom" name="{mesh_id}">\n'
        '      <mesh>\n'
        f'        <source id="{mesh_id}-pos">\n'
        f'          <float_array id="{mesh_id}-pos-arr" count="{len(positions) * 3}">{pos_str}</float_array>\n'
        f'          <technique_common><accessor source="#{mesh_id}-pos-arr" count="{len(positions)}" stride="3">'
        '<param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>'
        '</accessor></technique_common>\n'
        '        </source>\n'
        f'        <source id="{mesh_id}-nrm">\n'
        f'          <float_array id="{mesh_id}-nrm-arr" count="{len(normals) * 3}">{nrm_str}</float_array>\n'
        f'          <technique_common><accessor source="#{mesh_id}-nrm-arr" count="{len(normals)}" stride="3">'
        '<param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>'
        '</accessor></technique_common>\n'
        '        </source>\n'
        f'        <source id="{mesh_id}-uv">\n'
        f'          <float_array id="{mesh_id}-uv-arr" count="{len(uvs) * 2}">{uv_str}</float_array>\n'
        f'          <technique_common><accessor source="#{mesh_id}-uv-arr" count="{len(uvs)}" stride="2">'
        '<param name="S" type="float"/><param name="T" type="float"/>'
        '</accessor></technique_common>\n'
        '        </source>\n'
        f'        <vertices id="{mesh_id}-verts"><input semantic="POSITION" source="#{mesh_id}-pos"/></vertices>\n'
        f'{tri_blocks}\n'
        '      </mesh>\n'
        '    </geometry>\n'
        '  </library_geometries>\n'
        '  <library_visual_scenes>\n'
        '    <visual_scene id="Scene" name="Scene">\n'
        '      <node id="base00" name="base00" type="NODE">\n'
        '        <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>\n'
        '        <node id="start01" name="start01" type="NODE">\n'
        '          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>\n'
        f'          <node id="{mesh_id}_a40" name="{mesh_id}_a40" type="NODE">\n'
        '            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>\n'
        f'            <instance_geometry url="#{mesh_id}-geom" name="{mesh_id}_a40">\n'
        f'              <bind_material><technique_common>\n{inst_mats}\n              </technique_common></bind_material>\n'
        '            </instance_geometry>\n'
        '          </node>\n'
        '        </node>\n'
        '        <node id="nulldetail4" name="nulldetail4" type="NODE">\n'
        '          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>\n'
        '        </node>\n'
        '      </node>\n'
        '    </visual_scene>\n'
        '  </library_visual_scenes>\n'
        '  <scene><instance_visual_scene url="#Scene"/></scene>\n'
        '</COLLADA>\n'
    )


def _export_curb_railing_chunks(
    tree: Any,
    group_path: tuple[str, ...],
    parent_name: str,
    level_dir: Path,
    build: Any,
    curb_segs: Sequence[AvenueCurbSegment],
    rail_segs: Sequence[CastIronRailingSegment],
    *,
    chunk_size_m: float = DEFAULT_PROP_CHUNK_SIZE_M,
) -> dict[str, int]:
    """Emit chunked Collada `.dae` meshes for avenue B/W curbs and open-frame railings."""
    props_dir = level_dir / "art" / "shapes" / "props"
    props_dir.mkdir(parents=True, exist_ok=True)
    buckets: dict[tuple[int, int], tuple[list[AvenueCurbSegment], list[CastIronRailingSegment]]] = {}
    for c in curb_segs:
        ck = (math.floor(c.xy[0] / chunk_size_m), math.floor(c.xy[1] / chunk_size_m))
        buckets.setdefault(ck, ([], []))[0].append(c)
    for r in rail_segs:
        ck = (math.floor(r.xy[0] / chunk_size_m), math.floor(r.xy[1] / chunk_size_m))
        buckets.setdefault(ck, ([], []))[1].append(r)

    def _add_local_box(
        pos: list[tuple[float, float, float]],
        nrm: list[tuple[float, float, float]],
        uv: list[tuple[float, float]],
        tri_list: list[tuple[int, int, int]],
        ox: float,
        oy: float,
        oz: float,
        yaw: float,
        lx0: float,
        lx1: float,
        ly0: float,
        ly1: float,
        lz0: float,
        lz1: float,
    ) -> None:
        tmp_p: list[tuple[float, float, float]] = []
        tmp_n: list[tuple[float, float, float]] = []
        tmp_u: list[tuple[float, float]] = []
        tmp_t: list[tuple[int, int, int]] = []
        _append_pole_box(tmp_p, tmp_n, tmp_u, tmp_t, lx0, lx1, ly0, ly1, lz0, lz1, (0.0, 0.0, 1.0, 1.0))
        cy, sy = math.cos(yaw), math.sin(yaw)
        base = len(pos)
        for px, py, pz in tmp_p:
            pos.append((ox + cy * px - sy * py, oy + sy * px + cy * py, oz + pz))
        for nx, ny, nz in tmp_n:
            nrm.append((cy * nx - sy * ny, sy * nx + cy * ny, nz))
        uv.extend(tmp_u)
        for a, b, c_i in tmp_t:
            tri_list.append((base + a, base + b, base + c_i))

    chunk_count = 0
    for (ix, iy), (c_list, r_list) in sorted(buckets.items()):
        xs = [c.xy[0] for c in c_list] + [r.xy[0] for r in r_list]
        ys = [c.xy[1] for c in c_list] + [r.xy[1] for r in r_list]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        cz = _sample_z(cx, cy, build)
        positions: list[tuple[float, float, float]] = []
        normals: list[tuple[float, float, float]] = []
        uvs: list[tuple[float, float]] = []
        mat_tris: dict[str, list[tuple[int, int, int]]] = {}

        for c in c_list:
            gz = _sample_z(c.xy[0], c.xy[1], build)
            mat = RUSNG_CURB_WHITE_MATERIAL if c.is_white else RUSNG_CURB_BLACK_MATERIAL
            t_list = mat_tris.setdefault(mat, [])
            hl, hw = c.length_m * 0.5, c.width_m * 0.5
            _add_local_box(
                positions, normals, uvs, t_list,
                c.xy[0] - cx, c.xy[1] - cy, gz - cz, c.yaw_rad,
                -hl, hl, -hw, hw, -0.04, 0.14,
            )

        for r in r_list:
            gz = _sample_z(r.xy[0], r.xy[1], build)
            t_list = mat_tris.setdefault(RUSNG_RAILING_MATERIAL, [])
            ox, oy, oz = r.xy[0] - cx, r.xy[1] - cy, gz - cz
            hl = r.length_m * 0.5
            # Top rail (0.82..0.85) & lower rail (0.14..0.17)
            _add_local_box(positions, normals, uvs, t_list, ox, oy, oz, r.yaw_rad, -hl, hl, -0.02, 0.02, 0.82, 0.85)
            _add_local_box(positions, normals, uvs, t_list, ox, oy, oz, r.yaw_rad, -hl, hl, -0.018, 0.018, 0.14, 0.17)
            # 2 end posts (0.04x0.04, -0.05..0.86)
            for ex in (-hl + 0.02, hl - 0.02):
                _add_local_box(positions, normals, uvs, t_list, ox, oy, oz, r.yaw_rad, ex - 0.02, ex + 0.02, -0.02, 0.02, -0.05, 0.86)
            # 7 vertical open-frame pickets (0.025x0.025, 0.14..0.84)
            n_pickets = 7
            for pi in range(n_pickets):
                px_l = -hl + 0.25 + (r.length_m - 0.50) * (pi / (n_pickets - 1))
                _add_local_box(positions, normals, uvs, t_list, ox, oy, oz, r.yaw_rad, px_l - 0.0125, px_l + 0.0125, -0.0125, 0.0125, 0.14, 0.84)

        mesh_id = f"rusng_curb_rail_chunk_{ix}_{iy}"
        dae_path = props_dir / f"{mesh_id}.dae"
        dae_path.write_text(_build_curb_railing_chunk_xml(mesh_id, mat_tris, positions, normals, uvs), encoding="utf-8")
        obj = _make_tsstatic(
            tree.level_id,
            key=mesh_id,
            shape_name=f"/levels/{tree.level_id}/art/shapes/props/{dae_path.name}",
            x=cx,
            y=cy,
            z=cz,
            yaw_rad=0.0,
            parent=parent_name,
            collision_type="None",
        )
        tree.add_object(group_path, obj)
        chunk_count += 1

    return {"chunks": chunk_count, "curbs": len(curb_segs), "railings": len(rail_segs)}
