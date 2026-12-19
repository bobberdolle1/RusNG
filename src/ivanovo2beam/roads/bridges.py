"""3D procedural bridges subsystem for BeamNG.drive.

For OSM ways tagged with ``bridge=yes`` (or viaducts / boardwalks), this module
generates:
1. Procedural Collada 1.4.1 meshes (``.dae``) containing:
   - Closed manifold deck slab (width = road width + 1.2m, thickness = 0.65m)
     with UV mapping for ``ivanovo_bridge_deck``;
   - Continuous guardrails / parapets (0.85m high x 0.35m wide safety barriers
     along both deck edges);
   - Substructure abutments and concrete piers spaced every 25m down to bed.
2. BeamNG ``TSStatic`` scene object with:
   - ``collisionType: "Visible Mesh Final"``
   - ``decalType: "Visible Mesh"``
3. Materials definition in ``levels/<id>/art/shapes/bridges/main.materials.json``
   referencing native BeamNG concrete textures.
4. Bridgehead approach ramp corridors pinned to deck endpoints with 0cm step lip.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

import numpy as np

from ivanovo2beam.beamng.level import stable_uuid

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

    from ivanovo2beam.config import RoadSettings
    from ivanovo2beam.roads.network import Road
    from ivanovo2beam.terrain.builder import RoadCorridor

#: Fixed timestamp for byte-identical deterministic COLLADA outputs.
_FIXED_TIMESTAMP = "2026-01-01T00:00:00Z"

#: Material names bound in Collada and defined in main.materials.json
BRIDGE_DECAL_MATERIAL = "ivanovo_bridge_deck"
BRIDGE_PARAPET_MATERIAL = "ivanovo_bridge_parapet"
BRIDGE_STEEL_MATERIAL = "ivanovo_bridge_steel"

#: Base-game precast concrete and steel textures referenced by path
CONCRETE_PRECAST_TEXTURES: dict[str, str] = {
    "ao": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_ao.data.dds",
    "b": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_b.color.dds",
    "nm": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_nm.normal.dds",
    "r": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_r.data.dds",
}
GUARDRAIL_STEEL_TEXTURES: dict[str, str] = {
    "ao": "/assets/materials/baked_props/guardrail_painted/t_guardrail_ao.data.dds",
    "b": "/assets/materials/baked_props/guardrail_painted/t_guardrail_b.color.dds",
    "m": "/assets/materials/baked_props/guardrail_painted/t_guardrail_m.data.dds",
    "nm": "/assets/materials/baked_props/guardrail_painted/t_guardrail_nm.normal.dds",
    "r": "/assets/materials/baked_props/guardrail_painted/t_guardrail_r.data.dds",
}

#: Bridge slab parameters (in metres)
#: Coupled vertical curve, skirt, and end-lip constants adapted from MapNG
#: (https://github.com/nikkiluzader/mapng), MIT License.
SLAB_EXTRA_WIDTH_M = 2.4
SLAB_THICKNESS_M = 0.65
TOP_SKIRT_M = 0.15
GIRDER_DEPTH_M = 1.0
GIRDER_WIDTH_M = 0.5
GUARDRAIL_HEIGHT_M = 0.85
GUARDRAIL_WIDTH_M = 0.35
CURB_HEIGHT_M = 0.42
PORTAL_CURB_TAPER_M = 1.5
PORTAL_CURB_END_HEIGHT_M = 0.06
POST_SPACING_M = 2.5
PIER_SPACING_M = 25.0
PIER_THICKNESS_M = 1.6
PIER_FOOTING_M = 1.5
ABUTMENT_LENGTH_M = 3.5
END_LIP_M = 2.5
END_LIP_UNDER_M = 0.05
DECK_STEP_M = 2.0
DECK_MAX_GRADE = 0.06
VERTICAL_CURVE_M = 40.0
RAMP_GRADE = 0.05


def _quad_face_normal(
    v0: tuple[float, float, float],
    v1: tuple[float, float, float],
    v2: tuple[float, float, float],
    fallback: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> tuple[float, float, float]:
    """Compute the unit outward normal of a CCW quad ``(v0, v1, v2, v3)``."""
    ax, ay, az = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
    bx, by, bz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
    nx = ay * bz - az * by
    ny = az * bx - ax * bz
    nz = ax * by - ay * bx
    length = float(np.sqrt(nx * nx + ny * ny + nz * nz))
    if length < 1e-9:
        return fallback
    return (nx / length, ny / length, nz / length)


@dataclass(slots=True)
class BridgeGeometry:
    """Procedural 3D mesh representation for a bridge."""

    positions: list[tuple[float, float, float]] = field(default_factory=list)
    normals: list[tuple[float, float, float]] = field(default_factory=list)
    uvs: list[tuple[float, float]] = field(default_factory=list)
    # Each triangle is a tuple of 3 indices: ((v0, n0, uv0), (v1, n1, uv1), (v2, n2, uv2))
    triangles: list[tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = field(
        default_factory=list
    )
    triangle_materials: list[str] = field(default_factory=list)
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def center(self) -> tuple[float, float, float]:
        """Return world-space bounding center ``(cx, cy, min_z)`` for localization."""
        if not self.positions:
            return self.origin
        xs = [p[0] for p in self.positions]
        ys = [p[1] for p in self.positions]
        zs = [p[2] for p in self.positions]
        return (
            round(self.origin[0] + 0.5 * (min(xs) + max(xs)), 4),
            round(self.origin[1] + 0.5 * (min(ys) + max(ys)), 4),
            round(self.origin[2] + min(zs), 4),
        )

    def add_triangle(
        self,
        v0: tuple[float, float, float],
        v1: tuple[float, float, float],
        v2: tuple[float, float, float],
        n: tuple[float, float, float],
        uv0: tuple[float, float],
        uv1: tuple[float, float],
        uv2: tuple[float, float],
        material: str = BRIDGE_DECAL_MATERIAL,
    ) -> None:
        """Add a single triangle with specified normal, UVs, and material slot."""
        idx_base = len(self.positions)
        self.positions.extend([v0, v1, v2])
        self.normals.extend([n, n, n])
        self.uvs.extend([uv0, uv1, uv2])
        self.triangles.append(
            ((idx_base, idx_base, idx_base), (idx_base + 1, idx_base + 1, idx_base + 1), (idx_base + 2, idx_base + 2, idx_base + 2))
        )
        self.triangle_materials.append(material)

    def add_quad(
        self,
        v0: tuple[float, float, float],
        v1: tuple[float, float, float],
        v2: tuple[float, float, float],
        v3: tuple[float, float, float],
        n: tuple[float, float, float],
        uv0: tuple[float, float] = (0.0, 0.0),
        uv1: tuple[float, float] = (1.0, 0.0),
        uv2: tuple[float, float] = (1.0, 1.0),
        uv3: tuple[float, float] = (0.0, 1.0),
        material: str = BRIDGE_DECAL_MATERIAL,
    ) -> None:
        """Add a quad (split into 2 triangles) with CCW winding: (v0, v1, v2) and (v0, v2, v3)."""
        self.add_triangle(v0, v1, v2, n, uv0, uv1, uv2, material=material)
        self.add_triangle(v0, v2, v3, n, uv0, uv2, uv3, material=material)

    def add_box(
        self,
        c000: tuple[float, float, float],
        c100: tuple[float, float, float],
        c110: tuple[float, float, float],
        c010: tuple[float, float, float],
        c001: tuple[float, float, float],
        c101: tuple[float, float, float],
        c111: tuple[float, float, float],
        c011: tuple[float, float, float],
        material: str = BRIDGE_DECAL_MATERIAL,
        uv_scale: float = 0.25,
    ) -> None:
        """Add a closed 6-sided box defined by 8 corner vertices with metric UVs."""
        faces = (
            (c001, c101, c111, c011, (0.0, 0.0, 1.0)),   # Top (+Z)
            (c000, c010, c110, c100, (0.0, 0.0, -1.0)),  # Bottom (-Z)
            (c000, c100, c101, c001, (0.0, -1.0, 0.0)),  # Front (-N)
            (c110, c010, c011, c111, (0.0, 1.0, 0.0)),   # Back (+N)
            (c010, c000, c001, c011, (-1.0, 0.0, 0.0)),  # Left (-T)
            (c100, c110, c111, c101, (1.0, 0.0, 0.0)),   # Right (+T)
        )
        for v0, v1, v2, v3, fallback in faces:
            u_len = math.hypot(v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]) * uv_scale
            v_len = math.hypot(v3[0] - v0[0], v3[1] - v0[1], v3[2] - v0[2]) * uv_scale
            self.add_quad(
                v0,
                v1,
                v2,
                v3,
                _quad_face_normal(v0, v1, v2, fallback),
                (0.0, 0.0),
                (u_len, 0.0),
                (u_len, v_len),
                (0.0, v_len),
                material=material,
            )


def water_clear_m(run_m: float) -> float:
    """Required deck clearance above water for a wet crossing run length.

    Adapted from MapNG (https://github.com/nikkiluzader/mapng), MIT License.
    """
    if run_m > 1500.0:
        return 5.0
    return float(min(20.0, max(2.5, 0.15 * run_m)))


def _eased_grade(d: float, slope: float = DECK_MAX_GRADE, curve_m: float = VERTICAL_CURVE_M) -> float:
    """Parabolic vertical curve easing into linear ``slope`` over ``curve_m``.

    Adapted from MapNG (https://github.com/nikkiluzader/mapng), MIT License.
    """
    if d <= 0.0:
        return 0.0
    if d < curve_m:
        return (slope * d * d) / (2.0 * curve_m)
    return slope * (d - 0.5 * curve_m)


def _no_sag(s: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Upper concave hull preventing mid-bridge sag between higher points.

    Adapted from MapNG (https://github.com/nikkiluzader/mapng), MIT License.
    """
    hull: list[tuple[float, float]] = []
    for si, zi in zip(s, z, strict=True):
        p = (float(si), float(zi))
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0.0:
                hull.pop()
            else:
                break
        hull.append(p)

    out = np.empty_like(z)
    h = 0
    for i, si in enumerate(s):
        sv = float(si)
        while h < len(hull) - 2 and hull[h + 1][0] < sv:
            h += 1
        x1, y1 = hull[h]
        x2, y2 = hull[min(h + 1, len(hull) - 1)]
        out[i] = y1 + ((y2 - y1) * (sv - x1)) / (x2 - x1) if x2 > x1 else y1
    return out


def _smooth_pinned(z: np.ndarray, step: float, sigma_m: float) -> np.ndarray:
    """Gaussian smoothing with odd-reflected ends so endpoints stay pinned.

    Adapted from MapNG (https://github.com/nikkiluzader/mapng), MIT License.
    """
    n = z.size
    if n < 3 or step <= 0.0 or sigma_m <= 0.0:
        return z.copy()
    line = np.linspace(float(z[0]), float(z[-1]), n)
    d = z - line
    r = max(1, round((3.0 * sigma_m) / step))
    sig = sigma_m / step

    def at(idx: int) -> float:
        sign = 1.0
        while True:
            if idx < 0:
                idx = -idx
                sign = -sign
            elif idx > n - 1:
                idx = 2 * (n - 1) - idx
                sign = -sign
            else:
                return sign * float(d[idx])

    out = np.empty_like(z)
    weights = [math.exp(-(k * k) / (2.0 * sig * sig)) for k in range(-r, r + 1)]
    den = sum(weights)
    for i in range(n):
        num = sum(w * at(i + k) for w, k in zip(weights, range(-r, r + 1), strict=True))
        out[i] = num / den + float(line[i])
    out[0] = z[0]
    out[-1] = z[-1]
    return out


def fit_theil_sen_approach(
    pt: tuple[float, float],
    tangent_away: tuple[float, float],
    ground_sampler: Callable[[float, float], float],
    *,
    min_dist_m: float = 4.0,
    max_dist_m: float = 40.0,
    step_m: float = 4.0,
) -> float:
    """Fit a robust Theil-Sen median slope over ``4..40 m`` behind an abutment.

    Prevents riverbank drop-offs right at the bridge portal from dragging the
    abutment elevation downward.
    """
    tx, ty = tangent_away
    tlen = math.hypot(tx, ty)
    if tlen < 1e-6:
        return float(ground_sampler(pt[0], pt[1]))
    ux, uy = tx / tlen, ty / tlen

    samples: list[tuple[float, float]] = []
    d = min_dist_m
    while d <= max_dist_m + 1e-6:
        z = float(ground_sampler(pt[0] + ux * d, pt[1] + uy * d))
        if math.isfinite(z):
            samples.append((d, z))
        d += step_m

    if len(samples) < 3:
        return float(ground_sampler(pt[0], pt[1]))

    slopes: list[float] = []
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            dd = samples[j][0] - samples[i][0]
            if dd > 1e-6:
                slopes.append((samples[j][1] - samples[i][1]) / dd)
    if not slopes:
        return float(np.median([s[1] for s in samples]))

    slopes.sort()
    slope = max(-0.12, min(0.12, slopes[len(slopes) >> 1]))
    intercepts = sorted(z - slope * dist for dist, z in samples)
    return float(intercepts[len(intercepts) >> 1])


def _water_requirements_along(
    pts: np.ndarray,
    water_network: Any | None,
) -> np.ndarray:
    """Return required minimum deck elevation at each point over ``water_network``."""
    n = pts.shape[0]
    req = np.full(n, -np.inf, dtype=np.float64)
    if water_network is None or n == 0:
        return req

    rivers = getattr(water_network, "rivers", ()) or ()
    bodies = getattr(water_network, "water_bodies", ()) or ()
    if not rivers and not bodies:
        return req

    wet_z = np.full(n, -np.inf, dtype=np.float64)
    for k in range(n):
        px, py = float(pts[k, 0]), float(pts[k, 1])
        for river in rivers:
            rpts = river.points
            if rpts.shape[0] < 2:
                continue
            pad = float(river.width_m) * 0.5 + 2.0
            rx0, ry0 = float(rpts[:, 0].min()) - pad, float(rpts[:, 1].min()) - pad
            rx1, ry1 = float(rpts[:, 0].max()) + pad, float(rpts[:, 1].max()) + pad
            if px < rx0 or px > rx1 or py < ry0 or py > ry1:
                continue
            for j in range(rpts.shape[0] - 1):
                ax, ay = float(rpts[j, 0]), float(rpts[j, 1])
                bx, by = float(rpts[j + 1, 0]), float(rpts[j + 1, 1])
                dx, dy = bx - ax, by - ay
                l2 = dx * dx + dy * dy
                t = 0.0 if l2 <= 1e-9 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
                if math.hypot(ax + dx * t - px, ay + dy * t - py) <= pad:
                    zw = float(river.z_water[j] + t * (river.z_water[j + 1] - river.z_water[j]))
                    if zw > wet_z[k]:
                        wet_z[k] = zw
        for body in bodies:
            bx0, by0, bx1, by1 = body.bounds
            if px < bx0 or px > bx1 or py < by0 or py > by1:
                continue
            from shapely.geometry import Point, Polygon

            poly = Polygon(body.outer_ring, holes=body.inner_rings)
            if poly.contains(Point(px, py)):
                zw = float(body.z_water)
                if zw > wet_z[k]:
                    wet_z[k] = zw

    wet = np.isfinite(wet_z)
    if not wet.any():
        return req

    deltas = np.diff(pts, axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum_lens = np.concatenate(([0.0], np.cumsum(seg_lens)))

    i = 0
    while i < n:
        if not wet[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and wet[j + 1]:
            j += 1
        avg_step = float(seg_lens[0]) if seg_lens.size else 4.0
        run_m = float(cum_lens[j] - cum_lens[i]) + avg_step
        clear = water_clear_m(run_m)
        for k in range(i, j + 1):
            req[k] = wet_z[k] + clear
        i = j + 1
    return req


def compute_bridge_deck_profile(
    road: Road,
    ground_z: np.ndarray | None = None,
    ground_sampler: Callable[[float, float], float] | None = None,
    clearance_m: float = 4.0,
    *,
    water_network: Any | None = None,
) -> np.ndarray:
    """Compute the longitudinal 3D deck elevation profile for a bridge.

    Pins endpoints to terrain/ground elevation, ensures carriageway spans
    at least ``clearance_m`` above the valley below without step kinks near
    bridgeheads, and enforces ``water_network`` clearance when supplied.
    """
    n = road.points.shape[0]
    if ground_z is not None and len(ground_z) == n:
        raw_z = np.asarray(ground_z, dtype=np.float64).copy()
    elif ground_sampler is not None:
        raw_z = np.array([ground_sampler(float(p[0]), float(p[1])) for p in road.points], dtype=np.float64)
    else:
        raw_z = np.zeros(n, dtype=np.float64)

    if n < 2:
        return raw_z

    deltas = np.diff(road.points, axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum_lens = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum_lens[-1])
    if total_len <= 1e-3:
        return raw_z

    z0 = float(raw_z[0])
    z1 = float(raw_z[-1])

    # Check crossed water along a 4m-resampled span so 2-node bridges also clear rivers
    if water_network is not None:
        n_steps = max(2, math.ceil(total_len / DECK_STEP_M) + 1)
        s_probe = np.linspace(0.0, total_len, n_steps)
        px_probe = np.interp(s_probe, cum_lens, road.points[:, 0])
        py_probe = np.interp(s_probe, cum_lens, road.points[:, 1])
        pts_probe = np.column_stack((px_probe, py_probe))
        w_req = _water_requirements_along(pts_probe, water_network)
        for k in range(n_steps):
            if np.isfinite(w_req[k]):
                s_k = float(s_probe[k])
                z0 = max(z0, float(w_req[k]) - _eased_grade(s_k))
                z1 = max(z1, float(w_req[k]) - _eased_grade(total_len - s_k))

    # A smooth linear chord between bridgehead endpoints, with tapered clearance
    # over interior spans so bank vertices near the ends do not cause a step kink.
    taper_len = max(total_len * 0.25, 1.0)
    deck_z = np.zeros(n, dtype=np.float64)
    for i in range(n):
        t = float(cum_lens[i] / total_len)
        chord_z = z0 + t * (z1 - z0)
        if i == 0:
            deck_z[i] = z0
        elif i == n - 1:
            deck_z[i] = z1
        else:
            d_nearest = float(min(cum_lens[i], total_len - cum_lens[i]))
            s = min(1.0, d_nearest / taper_len)
            smooth_s = s * s * (3.0 - 2.0 * s)
            target_z = max(chord_z, float(raw_z[i]) + clearance_m * smooth_s)
            deck_z[i] = min(target_z, chord_z + 0.08 * d_nearest)

    return deck_z


def solve_coupled_bridge_profile(
    road: Road,
    ground_sampler: Callable[[float, float], float] | None = None,
    *,
    water_network: Any | None = None,
    approach_end_z: tuple[float | None, float | None] | None = None,
    step_m: float = DECK_STEP_M,
    deck_clear_m: float = 0.05,
    max_grade: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve a coupled, vertical-curved 3D profile for a bridge span.

    Resamples the bridge polyline every ``step_m`` (4 m) so 2-node spans get
    smooth parabolic vertical curves (``VERTICAL_CURVE_M=40``), fits abutment
    elevations via Theil-Sen slope ``4..40 m`` behind portals (or uses coupled
    approach road elevations), lifts spans to clear ``water_network`` by at
    least ``water_clear_m(run)``, prevents mid-span sag via ``noSag``, and
    smooths with pinned endpoints.

    Adapted from MapNG (https://github.com/nikkiluzader/mapng), MIT License.
    """
    eff_deck_grade = float(max_grade) if (max_grade is not None and max_grade > 0.0) else DECK_MAX_GRADE
    pts = np.asarray(road.points, dtype=np.float64)
    if pts.shape[0] < 2:
        z = np.zeros(pts.shape[0], dtype=np.float64)
        return pts, z

    deltas = np.diff(pts, axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])
    if total_len <= 1e-3:
        z0 = float(ground_sampler(float(pts[0, 0]), float(pts[0, 1]))) if ground_sampler is not None else 0.0
        return pts.copy(), np.full(pts.shape[0], z0, dtype=np.float64)

    n_steps = max(2, round(total_len / step_m) + 1)
    s = np.linspace(0.0, total_len, n_steps)
    pts_r = np.column_stack((np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])))

    if ground_sampler is not None:
        ground = np.array([float(ground_sampler(float(p[0]), float(p[1]))) for p in pts_r], dtype=np.float64)
    else:
        ground = np.zeros(n_steps, dtype=np.float64)

    # Abutment heights: coupled approach Z if given, else Theil-Sen 4..40m behind portals
    if approach_end_z is not None and approach_end_z[0] is not None:
        z0 = float(approach_end_z[0])
    elif ground_sampler is not None:
        t0 = (float(pts_r[0, 0] - pts_r[1, 0]), float(pts_r[0, 1] - pts_r[1, 1]))
        z0 = fit_theil_sen_approach((float(pts_r[0, 0]), float(pts_r[0, 1])), t0, ground_sampler)
    else:
        z0 = float(ground[0])

    if approach_end_z is not None and approach_end_z[1] is not None:
        z1 = float(approach_end_z[1])
    elif ground_sampler is not None:
        t1 = (float(pts_r[-1, 0] - pts_r[-2, 0]), float(pts_r[-1, 1] - pts_r[-2, 1]))
        z1 = fit_theil_sen_approach((float(pts_r[-1, 0]), float(pts_r[-1, 1])), t1, ground_sampler)
    else:
        z1 = float(ground[-1])

    water_req = _water_requirements_along(pts_r, water_network)
    ground_req = ground + deck_clear_m
    if approach_end_z is not None and approach_end_z[0] is not None:
        ground_req[0] = z0
    if approach_end_z is not None and approach_end_z[1] is not None:
        ground_req[-1] = z1
    portal_guard_m = min(24.0, total_len * 0.4)
    has_coupled_z0 = approach_end_z is not None and approach_end_z[0] is not None
    has_coupled_z1 = approach_end_z is not None and approach_end_z[1] is not None
    # Lift abutments if raw portal heights sit too low to clear water or (for uncoupled portals) bank terrain
    for k in range(n_steps):
        sk = float(s[k])
        if np.isfinite(water_req[k]):
            z0 = max(z0, float(water_req[k]) - _eased_grade(sk, slope=eff_deck_grade))
            z1 = max(z1, float(water_req[k]) - _eased_grade(total_len - sk, slope=eff_deck_grade))
        if ground_sampler is not None:
            if not has_coupled_z0 and sk <= portal_guard_m:
                z0 = max(z0, float(ground_req[k]) - _eased_grade(sk, slope=eff_deck_grade))
            if not has_coupled_z1 and total_len - sk <= portal_guard_m:
                z1 = max(z1, float(ground_req[k]) - _eased_grade(total_len - sk, slope=eff_deck_grade))

    base = z0 + (s / total_len) * (z1 - z0)
    cap = np.array(
        [
            max(
                float(base[k]),
                min(
                    z0 + _eased_grade(float(s[k]), slope=eff_deck_grade),
                    z1 + _eased_grade(total_len - float(s[k]), slope=eff_deck_grade),
                ),
            )
            for k in range(n_steps)
        ],
        dtype=np.float64,
    )

    if n_steps >= 3:
        actual_step = total_len / (n_steps - 1)
        sigma = min(40.0, max(12.0, total_len / 25.0))
        rounded_cap = _smooth_pinned(cap, actual_step, sigma)
        cap = np.minimum(cap, rounded_cap)

    req_vals = np.maximum(base, water_req)
    z = np.maximum(np.minimum(req_vals, cap), ground_req)
    z[0] = z0
    z[-1] = z1

    if n_steps > 3:
        filled = _no_sag(s, z)
        z = np.maximum(np.minimum(filled, np.maximum(cap, z)), z)
        actual_step = total_len / (n_steps - 1)
        sigma = min(40.0, max(12.0, total_len / 25.0))
        floor = np.minimum(np.maximum(water_req, ground_req), cap)
        sm = _smooth_pinned(z, actual_step, sigma)
        for _ in range(12):
            short = np.maximum(0.0, floor - sm)
            over = np.maximum(0.0, sm - cap)
            if float(max(short.max(), over.max())) < 0.01:
                break
            lift = _smooth_pinned(short, actual_step, sigma * 0.5)
            drop = _smooth_pinned(over, actual_step, sigma * 0.5)
            gl = float(short.max() / lift.max()) if float(lift.max()) > 1e-9 else 0.0
            gd = float(over.max() / drop.max()) if float(drop.max()) > 1e-9 else 0.0
            sm = sm + lift * gl - drop * gd
        z = np.maximum(np.minimum(sm, cap), np.maximum(floor, ground_req))
        z = np.maximum(_smooth_pinned(z, actual_step, max(6.0, actual_step * 2.5)), floor)
        z[0] = z0
        z[-1] = z1
        # Enforce smooth portal continuity so interior ground bumps never create a vertical cliff at portals
        z[0] = z0
        z[-1] = z1
        eff_max_grade = max(eff_deck_grade + 0.02, abs(z1 - z0) / total_len + 0.02)
        for k in range(1, n_steps - 1):
            ds = float(s[k] - s[k - 1])
            lim = eff_max_grade * ds
            if z[k] > z[k - 1] + lim:
                z[k] = z[k - 1] + lim
            elif z[k] < z[k - 1] - lim and not np.isfinite(water_req[k]):
                z[k] = z[k - 1] - lim
        for k in range(n_steps - 2, 0, -1):
            ds = float(s[k + 1] - s[k])
            lim = eff_max_grade * ds
            if z[k] > z[k + 1] + lim:
                z[k] = z[k + 1] + lim
        z[0] = z0
        z[-1] = z1

    return pts_r, z


def _populate_bridge_geometry(
    road: Road,
    deck_z: np.ndarray,
    ground_sampler: Callable[[float, float], float] | None,
    *,
    deck_geom: BridgeGeometry | None,
    struct_geom: BridgeGeometry,
    suppress_left_parapet: bool = False,
    suppress_right_parapet: bool = False,
) -> None:
    """Populate combined or split deck/structure bridge geometry."""
    pts = np.asarray(road.points, dtype=np.float64)
    z_arr = np.asarray(deck_z, dtype=np.float64)
    if pts.shape[0] < 2:
        return

    # Deduplicate consecutive zero-length points while preserving endpoints
    keep = np.ones(pts.shape[0], dtype=bool)
    last_x, last_y = float(pts[0, 0]), float(pts[0, 1])
    for i in range(1, pts.shape[0]):
        if math.hypot(float(pts[i, 0]) - last_x, float(pts[i, 1]) - last_y) < 1e-6:
            keep[i] = False
        else:
            last_x, last_y = float(pts[i, 0]), float(pts[i, 1])
    pts = pts[keep]
    z_arr = z_arr[keep]
    n = pts.shape[0]
    if n < 2:
        return
    deck_z = z_arr

    diffs = np.diff(pts, axis=0)
    raw_seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    safe_seg_lens = np.where(raw_seg_lens < 1e-6, 1.0, raw_seg_lens)
    seg_tangents = diffs / safe_seg_lens[:, None]

    normals = np.zeros((n, 2), dtype=np.float64)
    normals[0] = [-seg_tangents[0, 1], seg_tangents[0, 0]]
    normals[-1] = [-seg_tangents[-1, 1], seg_tangents[-1, 0]]
    if n > 2:
        mid_tangents = (seg_tangents[:-1] + seg_tangents[1:]) * 0.5
        mid_lens = np.hypot(mid_tangents[:, 0], mid_tangents[:, 1])
        degenerate = mid_lens < 1e-6
        if np.any(degenerate):
            mid_tangents[degenerate] = seg_tangents[:-1][degenerate]
            mid_lens = np.hypot(mid_tangents[:, 0], mid_tangents[:, 1])
            mid_lens = np.where(mid_lens < 1e-6, 1.0, mid_lens)
        mid_tangents /= mid_lens[:, None]
        normals[1:-1] = np.column_stack((-mid_tangents[:, 1], mid_tangents[:, 0]))

    deck_width = float(road.width_m + SLAB_EXTRA_WIDTH_M)
    deck_half = deck_width * 0.5
    thickness = SLAB_THICKNESS_M
    top_target = deck_geom if deck_geom is not None else struct_geom

    # 1. Deck slab cross-sections
    tl: list[tuple[float, float, float]] = []
    tr: list[tuple[float, float, float]] = []
    br: list[tuple[float, float, float]] = []
    bl: list[tuple[float, float, float]] = []
    sl: list[tuple[float, float, float]] = []
    sr: list[tuple[float, float, float]] = []

    for i in range(n):
        px, py = float(pts[i, 0]), float(pts[i, 1])
        nx, ny = float(normals[i, 0]), float(normals[i, 1])
        top_z = float(deck_z[i])
        bot_z = top_z - thickness
        skirt_z = top_z - TOP_SKIRT_M
        tl.append((px - deck_half * nx, py - deck_half * ny, top_z))
        tr.append((px + deck_half * nx, py + deck_half * ny, top_z))
        br.append((px + deck_half * nx, py + deck_half * ny, bot_z))
        bl.append((px - deck_half * nx, py - deck_half * ny, bot_z))
        sl.append((px - deck_half * nx, py - deck_half * ny, skirt_z))
        sr.append((px + deck_half * nx, py + deck_half * ny, skirt_z))

    cum_s = 0.0
    for i in range(n - 1):
        ds = float(raw_seg_lens[i])
        s0, s1 = cum_s * 0.25, (cum_s + ds) * 0.25
        cum_s += ds

        # Top face (+Z) on decal-receiving deck mesh
        top_target.add_quad(
            tl[i], tl[i + 1], tr[i + 1], tr[i],
            _quad_face_normal(tl[i], tl[i + 1], tr[i + 1], (0.0, 0.0, 1.0)),
            (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
        )
        # Vertical 0.15m top-edge skirt stays on structural mesh (decalType="None")
        # so overObjects DecalRoads only project onto +Z deck surfaces without inf tangents.
        struct_geom.add_quad(
            sl[i], sl[i + 1], tl[i + 1], tl[i],
            _quad_face_normal(sl[i], sl[i + 1], tl[i + 1], (-float(normals[i, 0]), -float(normals[i, 1]), 0.0)),
            (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
        )
        struct_geom.add_quad(
            tr[i], tr[i + 1], sr[i + 1], sr[i],
            _quad_face_normal(tr[i], tr[i + 1], sr[i + 1], (float(normals[i, 0]), float(normals[i, 1]), 0.0)),
            (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
        )

        # Bottom face (-Z) & slab sides on structural mesh
        struct_geom.add_quad(
            bl[i], br[i], br[i + 1], bl[i + 1],
            _quad_face_normal(bl[i], br[i], br[i + 1], (0.0, 0.0, -1.0)),
            (0.0, s0), (1.0, s0), (1.0, s1), (0.0, s1),
        )
        struct_geom.add_quad(
            bl[i], bl[i + 1], tl[i + 1], tl[i],
            _quad_face_normal(bl[i], bl[i + 1], tl[i + 1], (-float(normals[i, 0]), -float(normals[i, 1]), 0.0)),
            (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
        )
        struct_geom.add_quad(
            tr[i], tr[i + 1], br[i + 1], br[i],
            _quad_face_normal(tr[i], tr[i + 1], br[i + 1], (float(normals[i, 0]), float(normals[i, 1]), 0.0)),
            (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
        )

    # Structural slab end caps (omitted on _deck so end-plane quads never confuse DecalRoad projection)
    t0 = seg_tangents[0]
    t_end = seg_tangents[-1]
    struct_geom.add_quad(tl[0], tr[0], br[0], bl[0], (-float(t0[0]), -float(t0[1]), 0.0))
    struct_geom.add_quad(tl[-1], bl[-1], br[-1], tr[-1], (float(t_end[0]), float(t_end[1]), 0.0))

    # Longitudinal box girders beneath slab for multi-span / long bridges (> 12m)
    cum_lens = np.concatenate(([0.0], np.cumsum(raw_seg_lens)))
    total_len = float(cum_lens[-1])
    if total_len > 12.0:
        g_half = GIRDER_WIDTH_M * 0.5
        for g_off in (-max(1.0, deck_half - 1.2), max(1.0, deck_half - 1.2)):
            g_s = 0.0
            for i in range(n - 1):
                ds = float(raw_seg_lens[i])
                gs0, gs1 = g_s * 0.25, (g_s + ds) * 0.25
                g_s += ds
                nx0, ny0 = float(normals[i, 0]), float(normals[i, 1])
                nx1, ny1 = float(normals[i + 1, 0]), float(normals[i + 1, 1])
                px0, py0, zb0 = float(pts[i, 0]), float(pts[i, 1]), float(deck_z[i]) - thickness
                px1, py1, zb1 = float(pts[i + 1, 0]), float(pts[i + 1, 1]), float(deck_z[i + 1]) - thickness
                zd0, zd1 = zb0 - GIRDER_DEPTH_M, zb1 - GIRDER_DEPTH_M
                gd = GIRDER_DEPTH_M * 0.25
                gw_uv = GIRDER_WIDTH_M * 0.25

                gl0 = (px0 + (g_off - g_half) * nx0, py0 + (g_off - g_half) * ny0, zd0)
                gr0 = (px0 + (g_off + g_half) * nx0, py0 + (g_off + g_half) * ny0, zd0)
                glt0 = (px0 + (g_off - g_half) * nx0, py0 + (g_off - g_half) * ny0, zb0)
                grt0 = (px0 + (g_off + g_half) * nx0, py0 + (g_off + g_half) * ny0, zb0)

                gl1 = (px1 + (g_off - g_half) * nx1, py1 + (g_off - g_half) * ny1, zd1)
                gr1 = (px1 + (g_off + g_half) * nx1, py1 + (g_off + g_half) * ny1, zd1)
                glt1 = (px1 + (g_off - g_half) * nx1, py1 + (g_off - g_half) * ny1, zb1)
                grt1 = (px1 + (g_off + g_half) * nx1, py1 + (g_off + g_half) * ny1, zb1)

                struct_geom.add_quad(
                    gl0, gl1, glt1, glt0,
                    _quad_face_normal(gl0, gl1, glt1, (-nx0, -ny0, 0.0)),
                    (gs0, 0.0), (gs1, 0.0), (gs1, gd), (gs0, gd),
                )
                struct_geom.add_quad(
                    grt0, grt1, gr1, gr0,
                    _quad_face_normal(grt0, grt1, gr1, (nx0, ny0, 0.0)),
                    (gs0, gd), (gs1, gd), (gs1, 0.0), (gs0, 0.0),
                )
                struct_geom.add_quad(
                    gl0, gr0, gr1, gl1,
                    _quad_face_normal(gl0, gr0, gr1, (0.0, 0.0, -1.0)),
                    (0.0, gs0), (gw_uv, gs0), (gw_uv, gs1), (0.0, gs1),
                )

    # 2. Guardrails / Parapets: weathered concrete curb (tapered 0.06..0.42m at portals)
    #    + galvanized steel railing (0.42..0.85m, set back cleanly from portal lips).
    gh = GUARDRAIL_HEIGHT_M
    ch = CURB_HEIGHT_M
    gw = GUARDRAIL_WIDTH_M
    cum_lens = np.concatenate(([0.0], np.cumsum(raw_seg_lens)))
    total_len = float(cum_lens[-1])
    taper_len = min(PORTAL_CURB_TAPER_M, total_len * 0.25)

    def _curb_height_at(arc_s: float) -> float:
        if taper_len <= 1e-4:
            return ch
        d_end = min(arc_s, max(0.0, total_len - arc_s))
        if d_end >= taper_len:
            return ch
        frac = max(0.0, min(1.0, d_end / taper_len))
        return PORTAL_CURB_END_HEIGHT_M + (ch - PORTAL_CURB_END_HEIGHT_M) * frac

    cum_s = 0.0
    for i in range(n - 1):
        ds = float(raw_seg_lens[i])
        s_a = float(cum_lens[i])
        s_b = float(cum_lens[i + 1])
        s0, s1 = cum_s * 0.25, (cum_s + ds) * 0.25
        cum_s += ds
        nx0, ny0 = float(normals[i, 0]), float(normals[i, 1])
        nx1, ny1 = float(normals[i + 1, 0]), float(normals[i + 1, 1])
        px0, py0, z0 = float(pts[i, 0]), float(pts[i, 1]), float(deck_z[i])
        px1, py1, z1 = float(pts[i + 1, 0]), float(pts[i + 1, 1]), float(deck_z[i + 1])

        # Concrete barrier curbs with smooth portal taper so entering vehicles never hit a blunt wall
        ch0 = _curb_height_at(s_a)
        ch1 = _curb_height_at(s_b)
        cz0 = ch0 * 0.25
        cz1 = ch1 * 0.25
        cw = gw * 0.25
        if not suppress_left_parapet:
            l_out_bot0 = (px0 - deck_half * nx0, py0 - deck_half * ny0, z0)
            l_out_top0 = (px0 - deck_half * nx0, py0 - deck_half * ny0, z0 + ch0)
            l_in_top0 = (px0 - (deck_half - gw) * nx0, py0 - (deck_half - gw) * ny0, z0 + ch0)
            l_in_bot0 = (px0 - (deck_half - gw) * nx0, py0 - (deck_half - gw) * ny0, z0)

            l_out_bot1 = (px1 - deck_half * nx1, py1 - deck_half * ny1, z1)
            l_out_top1 = (px1 - deck_half * nx1, py1 - deck_half * ny1, z1 + ch1)
            l_in_top1 = (px1 - (deck_half - gw) * nx1, py1 - (deck_half - gw) * ny1, z1 + ch1)
            l_in_bot1 = (px1 - (deck_half - gw) * nx1, py1 - (deck_half - gw) * ny1, z1)

            struct_geom.add_quad(
                l_out_top0, l_out_top1, l_in_top1, l_in_top0,
                _quad_face_normal(l_out_top0, l_out_top1, l_in_top1, (0.0, 0.0, 1.0)),
                (0.0, s0), (0.0, s1), (cw, s1), (cw, s0),
                material=BRIDGE_PARAPET_MATERIAL,
            )
            struct_geom.add_quad(
                l_in_top0, l_in_top1, l_in_bot1, l_in_bot0,
                _quad_face_normal(l_in_top0, l_in_top1, l_in_bot1, (nx0, ny0, 0.0)),
                (s0, cz0), (s1, cz1), (s1, 0.0), (s0, 0.0),
                material=BRIDGE_PARAPET_MATERIAL,
            )
            struct_geom.add_quad(
                l_out_bot0, l_out_bot1, l_out_top1, l_out_top0,
                _quad_face_normal(l_out_bot0, l_out_bot1, l_out_top1, (-nx0, -ny0, 0.0)),
                (s0, 0.0), (s1, 0.0), (s1, cz1), (s0, cz0),
                material=BRIDGE_PARAPET_MATERIAL,
            )

        if not suppress_right_parapet:
            r_in_bot0 = (px0 + (deck_half - gw) * nx0, py0 + (deck_half - gw) * ny0, z0)
            r_in_top0 = (px0 + (deck_half - gw) * nx0, py0 + (deck_half - gw) * ny0, z0 + ch0)
            r_out_top0 = (px0 + deck_half * nx0, py0 + deck_half * ny0, z0 + ch0)
            r_out_bot0 = (px0 + deck_half * nx0, py0 + deck_half * ny0, z0)

            r_in_bot1 = (px1 + (deck_half - gw) * nx1, py1 + (deck_half - gw) * ny1, z1)
            r_in_top1 = (px1 + (deck_half - gw) * nx1, py1 + (deck_half - gw) * ny1, z1 + ch1)
            r_out_top1 = (px1 + deck_half * nx1, py1 + deck_half * ny1, z1 + ch1)
            r_out_bot1 = (px1 + deck_half * nx1, py1 + deck_half * ny1, z1)

            struct_geom.add_quad(
                r_in_top0, r_in_top1, r_out_top1, r_out_top0,
                _quad_face_normal(r_in_top0, r_in_top1, r_out_top1, (0.0, 0.0, 1.0)),
                (0.0, s0), (0.0, s1), (cw, s1), (cw, s0),
                material=BRIDGE_PARAPET_MATERIAL,
            )
            struct_geom.add_quad(
                r_in_bot0, r_in_bot1, r_in_top1, r_in_top0,
                _quad_face_normal(r_in_bot0, r_in_bot1, r_in_top1, (-nx0, -ny0, 0.0)),
                (s0, 0.0), (s1, 0.0), (s1, cz1), (s0, cz0),
                material=BRIDGE_PARAPET_MATERIAL,
            )
            struct_geom.add_quad(
                r_out_top0, r_out_top1, r_out_bot1, r_out_bot0,
                _quad_face_normal(r_out_top0, r_out_top1, r_out_bot1, (nx0, ny0, 0.0)),
                (s0, cz0), (s1, cz1), (s1, 0.0), (s0, 0.0),
                material=BRIDGE_PARAPET_MATERIAL,
            )

        # Steel top & mid horizontal rails (0.54..0.62m and 0.75..0.85m), inset cleanly past portal taper
        rail_inset = min(0.5, total_len * 0.15)
        seg_a = max(s_a, rail_inset)
        seg_b = min(s_b, total_len - rail_inset)
        if seg_b - seg_a > 0.05 and ds > 1e-6:
            ta = (seg_a - s_a) / ds
            tb = (seg_b - s_a) / ds
            rpx0 = px0 + ta * (px1 - px0)
            rpy0 = py0 + ta * (py1 - py0)
            rz0 = z0 + ta * (z1 - z0)
            rnx0 = nx0 + ta * (nx1 - nx0)
            rny0 = ny0 + ta * (ny1 - ny0)
            rn0_l = math.hypot(rnx0, rny0) or 1.0
            rnx0 /= rn0_l
            rny0 /= rn0_l

            rpx1 = px0 + tb * (px1 - px0)
            rpy1 = py0 + tb * (py1 - py0)
            rz1 = z0 + tb * (z1 - z0)
            rnx1 = nx0 + tb * (nx1 - nx0)
            rny1 = ny0 + tb * (ny1 - ny0)
            rn1_l = math.hypot(rnx1, rny1) or 1.0
            rnx1 /= rn1_l
            rny1 /= rn1_l

            r_in_d = deck_half - gw * 0.65
            r_out_d = deck_half - gw * 0.25
            for side_sign in (-1.0, 1.0):
                if (side_sign < 0.0 and suppress_left_parapet) or (side_sign > 0.0 and suppress_right_parapet):
                    continue
                for rail_z0, rail_z1 in ((0.54, 0.62), (0.75, gh)):
                    p0_o_b = (rpx0 + side_sign * r_out_d * rnx0, rpy0 + side_sign * r_out_d * rny0, rz0 + rail_z0)
                    p0_i_b = (rpx0 + side_sign * r_in_d * rnx0, rpy0 + side_sign * r_in_d * rny0, rz0 + rail_z0)
                    p0_i_t = (rpx0 + side_sign * r_in_d * rnx0, rpy0 + side_sign * r_in_d * rny0, rz0 + rail_z1)
                    p0_o_t = (rpx0 + side_sign * r_out_d * rnx0, rpy0 + side_sign * r_out_d * rny0, rz0 + rail_z1)
                    p1_o_b = (rpx1 + side_sign * r_out_d * rnx1, rpy1 + side_sign * r_out_d * rny1, rz1 + rail_z0)
                    p1_i_b = (rpx1 + side_sign * r_in_d * rnx1, rpy1 + side_sign * r_in_d * rny1, rz1 + rail_z0)
                    p1_i_t = (rpx1 + side_sign * r_in_d * rnx1, rpy1 + side_sign * r_in_d * rny1, rz1 + rail_z1)
                    p1_o_t = (rpx1 + side_sign * r_out_d * rnx1, rpy1 + side_sign * r_out_d * rny1, rz1 + rail_z1)
                    if side_sign < 0.0:
                        struct_geom.add_box(p0_o_b, p1_o_b, p1_i_b, p0_i_b, p0_o_t, p1_o_t, p1_i_t, p0_i_t, material=BRIDGE_STEEL_MATERIAL, uv_scale=0.5)
                    else:
                        struct_geom.add_box(p0_i_b, p1_i_b, p1_o_b, p0_o_b, p0_i_t, p1_i_t, p1_o_t, p0_o_t, material=BRIDGE_STEEL_MATERIAL, uv_scale=0.5)

    # Vertical steel guardrail posts spaced every POST_SPACING_M (inset past portal ends)
    if total_len > 0.5 and (not suppress_left_parapet or not suppress_right_parapet):
        post_inset = min(0.65, total_len * 0.25)
        usable_len = max(0.0, total_len - 2.0 * post_inset)
        n_posts = max(2, round(usable_len / POST_SPACING_M) + 1)
        post_dists = np.linspace(post_inset, max(post_inset, total_len - post_inset), n_posts)
        post_c_off = deck_half - gw * 0.45
        post_hw = 0.06
        post_hl = 0.07
        for pd in post_dists:
            pidx = int(np.searchsorted(cum_lens, pd, side="right") - 1)
            pidx = max(0, min(pidx, len(raw_seg_lens) - 1))
            slen = float(raw_seg_lens[pidx])
            pt_t = 0.0 if slen <= 1e-6 else (float(pd) - float(cum_lens[pidx])) / slen
            px = float(pts[pidx, 0] + pt_t * (pts[pidx + 1, 0] - pts[pidx, 0]))
            py = float(pts[pidx, 1] + pt_t * (pts[pidx + 1, 1] - pts[pidx, 1]))
            pz = float(deck_z[pidx] + pt_t * (deck_z[pidx + 1] - deck_z[pidx]))
            tx, ty = float(seg_tangents[pidx, 0]), float(seg_tangents[pidx, 1])
            nx, ny = float(normals[pidx, 0]), float(normals[pidx, 1])
            post_base_h = max(0.04, _curb_height_at(float(pd)) - 0.02)
            for side_sign in (-1.0, 1.0):
                if (side_sign < 0.0 and suppress_left_parapet) or (side_sign > 0.0 and suppress_right_parapet):
                    continue
                cx_p = px + side_sign * post_c_off * nx
                cy_p = py + side_sign * post_c_off * ny
                zb = pz + post_base_h
                zt = pz + gh
                c000 = (cx_p - post_hl * tx - post_hw * nx, cy_p - post_hl * ty - post_hw * ny, zb)
                c100 = (cx_p + post_hl * tx - post_hw * nx, cy_p + post_hl * ty - post_hw * ny, zb)
                c110 = (cx_p + post_hl * tx + post_hw * nx, cy_p + post_hl * ty + post_hw * ny, zb)
                c010 = (cx_p - post_hl * tx + post_hw * nx, cy_p - post_hl * ty + post_hw * ny, zb)
                c001 = (c000[0], c000[1], zt)
                c101 = (c100[0], c100[1], zt)
                c111 = (c110[0], c110[1], zt)
                c011 = (c010[0], c010[1], zt)
                struct_geom.add_box(c000, c100, c110, c010, c001, c101, c111, c011, material=BRIDGE_STEEL_MATERIAL, uv_scale=0.5)

    # Curb end caps (matching tapered portal end height)
    ch_start = _curb_height_at(0.0)
    ch_end = _curb_height_at(total_len)
    nx0, ny0 = float(normals[0, 0]), float(normals[0, 1])
    px0, py0, z0 = float(pts[0, 0]), float(pts[0, 1]), float(deck_z[0])
    if not suppress_left_parapet:
        struct_geom.add_quad(
            (px0 - deck_half * nx0, py0 - deck_half * ny0, z0 + ch_start),
            (px0 - (deck_half - gw) * nx0, py0 - (deck_half - gw) * ny0, z0 + ch_start),
            (px0 - (deck_half - gw) * nx0, py0 - (deck_half - gw) * ny0, z0),
            (px0 - deck_half * nx0, py0 - deck_half * ny0, z0),
            (-float(t0[0]), -float(t0[1]), 0.0),
            material=BRIDGE_PARAPET_MATERIAL,
        )
    if not suppress_right_parapet:
        struct_geom.add_quad(
            (px0 + (deck_half - gw) * nx0, py0 + (deck_half - gw) * ny0, z0 + ch_start),
            (px0 + deck_half * nx0, py0 + deck_half * ny0, z0 + ch_start),
            (px0 + deck_half * nx0, py0 + deck_half * ny0, z0),
            (px0 + (deck_half - gw) * nx0, py0 + (deck_half - gw) * ny0, z0),
            (-float(t0[0]), -float(t0[1]), 0.0),
            material=BRIDGE_PARAPET_MATERIAL,
        )

    nx1, ny1 = float(normals[-1, 0]), float(normals[-1, 1])
    px1, py1, z1 = float(pts[-1, 0]), float(pts[-1, 1]), float(deck_z[-1])
    if not suppress_left_parapet:
        struct_geom.add_quad(
            (px1 - deck_half * nx1, py1 - deck_half * ny1, z1 + ch_end),
            (px1 - deck_half * nx1, py1 - deck_half * ny1, z1),
            (px1 - (deck_half - gw) * nx1, py1 - (deck_half - gw) * ny1, z1),
            (px1 - (deck_half - gw) * nx1, py1 - (deck_half - gw) * ny1, z1 + ch_end),
            (float(t_end[0]), float(t_end[1]), 0.0),
            material=BRIDGE_PARAPET_MATERIAL,
        )
    if not suppress_right_parapet:
        struct_geom.add_quad(
            (px1 + (deck_half - gw) * nx1, py1 + (deck_half - gw) * ny1, z1 + ch_end),
            (px1 + (deck_half - gw) * nx1, py1 + (deck_half - gw) * ny1, z1),
            (px1 + deck_half * nx1, py1 + deck_half * ny1, z1),
            (px1 + deck_half * nx1, py1 + deck_half * ny1, z1 + ch_end),
            (float(t_end[0]), float(t_end[1]), 0.0),
            material=BRIDGE_PARAPET_MATERIAL,
        )

    # 3. Abutments + smooth 1.6m portal transition wedges (4mm under deck at portal, sloping down to -6cm at 1.6m)
    def add_abutment(
        pt: tuple[float, float],
        z_deck: float,
        adj_pt: tuple[float, float],
        z_adj: float,
        tangent: np.ndarray,
        normal: np.ndarray,
    ) -> None:
        px, py = pt
        tx, ty = float(tangent[0]), float(tangent[1])
        nx, ny = float(normal[0]), float(normal[1])
        top_z = z_deck - thickness
        ground = ground_sampler(px, py) if ground_sampler is not None else (top_z - 4.0)
        bot_z = min(top_z - 1.0, ground - PIER_FOOTING_M)

        w_half = deck_half
        l_len = ABUTMENT_LENGTH_M
        c000 = (px - l_len * tx - w_half * nx, py - l_len * ty - w_half * ny, bot_z)
        c100 = (px - w_half * nx, py - w_half * ny, bot_z)
        c110 = (px + w_half * nx, py + w_half * ny, bot_z)
        c010 = (px - l_len * tx + w_half * nx, py - l_len * ty + w_half * ny, bot_z)
        c001 = (px - l_len * tx - w_half * nx, py - l_len * ty - w_half * ny, top_z)
        c101 = (px - w_half * nx, py - w_half * ny, top_z)
        c111 = (px + w_half * nx, py + w_half * ny, top_z)
        c011 = (px - l_len * tx + w_half * nx, py - l_len * ty + w_half * ny, top_z)
        struct_geom.add_box(c000, c100, c110, c010, c001, c101, c111, c011)

        # End lip extending END_LIP_M past portal along deck tangent, flush at portal (-4mm)
        # and sloping down smoothly under terrain while grounded down to bot_z to seal shoulder holes.
        seg_d = max(1e-3, math.hypot(px - adj_pt[0], py - adj_pt[1]))
        lip_rise = ((z_deck - z_adj) / seg_d) * END_LIP_M
        lip_top0 = z_deck - 0.004
        lip_top1 = min(z_deck - 0.08, lip_top0 + lip_rise - 0.08)
        lip_bot0 = min(lip_top0 - thickness, bot_z)
        lip_bot1 = min(lip_top1 - thickness, bot_z)
        lx_out = px - END_LIP_M * tx
        ly_out = py - END_LIP_M * ty

        lip_w_half = max(float(road.half_width_m) + 0.4, w_half - GUARDRAIL_WIDTH_M)
        l000 = (lx_out - lip_w_half * nx, ly_out - lip_w_half * ny, lip_bot1)
        l100 = (px - lip_w_half * nx, py - lip_w_half * ny, lip_bot0)
        l110 = (px + lip_w_half * nx, py + lip_w_half * ny, lip_bot0)
        l010 = (lx_out + lip_w_half * nx, ly_out + lip_w_half * ny, lip_bot1)
        l001 = (lx_out - lip_w_half * nx, ly_out - lip_w_half * ny, lip_top1)
        l101 = (px - lip_w_half * nx, py - lip_w_half * ny, lip_top0)
        l111 = (px + lip_w_half * nx, py + lip_w_half * ny, lip_top0)
        l011 = (lx_out + lip_w_half * nx, ly_out + lip_w_half * ny, lip_top1)
        struct_geom.add_box(l000, l100, l110, l010, l001, l101, l111, l011)

    add_abutment(
        (float(pts[0, 0]), float(pts[0, 1])),
        float(deck_z[0]),
        (float(pts[1, 0]), float(pts[1, 1])),
        float(deck_z[1]),
        seg_tangents[0],
        normals[0],
    )
    add_abutment(
        (float(pts[-1, 0]), float(pts[-1, 1])),
        float(deck_z[-1]),
        (float(pts[-2, 0]), float(pts[-2, 1])),
        float(deck_z[-2]),
        -seg_tangents[-1],
        -normals[-1],
    )

    # 4. Concrete piers every 25m grounded 1.5m below carved riverbed
    pier_dist = PIER_SPACING_M
    while pier_dist < total_len - 12.0:
        idx = int(np.searchsorted(cum_lens, pier_dist, side="right") - 1)
        idx = max(0, min(idx, len(raw_seg_lens) - 1))
        d0 = float(cum_lens[idx])
        slen = float(raw_seg_lens[idx])
        t = 0.0 if slen <= 1e-6 else (pier_dist - d0) / slen

        px = float(pts[idx, 0] + t * (pts[idx + 1, 0] - pts[idx, 0]))
        py = float(pts[idx, 1] + t * (pts[idx + 1, 1] - pts[idx, 1]))
        pz = float(deck_z[idx] + t * (deck_z[idx + 1] - deck_z[idx]))

        tx, ty = float(seg_tangents[idx, 0]), float(seg_tangents[idx, 1])
        nx, ny = float(normals[idx, 0]), float(normals[idx, 1])

        top_z = pz - thickness
        bed_z = ground_sampler(px, py) if ground_sampler is not None else (top_z - 6.0)
        bot_z = min(top_z - 1.0, bed_z - PIER_FOOTING_M)

        p_width = max(2.0, deck_width - 1.6)
        pw_half = p_width * 0.5
        pl_half = PIER_THICKNESS_M * 0.5

        c000 = (px - pl_half * tx - pw_half * nx, py - pl_half * ty - pw_half * ny, bot_z)
        c100 = (px + pl_half * tx - pw_half * nx, py + pl_half * ty - pw_half * ny, bot_z)
        c110 = (px + pl_half * tx + pw_half * nx, py + pl_half * ty + pw_half * ny, bot_z)
        c010 = (px - pl_half * tx + pw_half * nx, py - pl_half * ty + pw_half * ny, bot_z)
        c001 = (px - pl_half * tx - pw_half * nx, py - pl_half * ty - pw_half * ny, top_z)
        c101 = (px + pl_half * tx - pw_half * nx, py + pl_half * ty - pw_half * ny, top_z)
        c111 = (px + pl_half * tx + pw_half * nx, py + pl_half * ty + pw_half * ny, top_z)
        c011 = (px - pl_half * tx + pw_half * nx, py - pl_half * ty + pw_half * ny, top_z)
        struct_geom.add_box(c000, c100, c110, c010, c001, c101, c111, c011)

        pier_dist += PIER_SPACING_M


def build_bridge_geometry(
    road: Road,
    deck_z: np.ndarray,
    ground_sampler: Callable[[float, float], float] | None = None,
    *,
    localize: bool = False,
    suppress_left_parapet: bool = False,
    suppress_right_parapet: bool = False,
) -> BridgeGeometry:
    """Generate complete 3D procedural bridge geometry.

    Includes deck slab manifold, guardrails, abutments, end lips, and piers.
    """
    geom = BridgeGeometry()
    _populate_bridge_geometry(
        road,
        deck_z,
        ground_sampler,
        deck_geom=None,
        struct_geom=geom,
        suppress_left_parapet=suppress_left_parapet,
        suppress_right_parapet=suppress_right_parapet,
    )
    if localize and geom.positions:
        ox, oy, oz = geom.center
        geom.positions = [(px - ox, py - oy, pz - oz) for px, py, pz in geom.positions]
        geom.origin = (ox, oy, oz)
    return geom


def build_bridge_split_geometry(
    road: Road,
    deck_z: np.ndarray,
    ground_sampler: Callable[[float, float], float] | None = None,
    *,
    localize: bool = True,
    suppress_left_parapet: bool = False,
    suppress_right_parapet: bool = False,
) -> tuple[BridgeGeometry, BridgeGeometry]:
    """Build split ``(deck_geom, structure_geom)`` sharing the same centroid origin.

    ``deck_geom`` carries only the upward-facing road deck top surface for
    ``decalType="Visible Mesh"``, while ``structure_geom`` carries parapets,
    edge skirts, girders, end lips, abutments, and grounded piers for ``decalType="None"``.
    """
    deck_geom = BridgeGeometry()
    struct_geom = BridgeGeometry()
    _populate_bridge_geometry(
        road,
        deck_z,
        ground_sampler,
        deck_geom=deck_geom,
        struct_geom=struct_geom,
        suppress_left_parapet=suppress_left_parapet,
        suppress_right_parapet=suppress_right_parapet,
    )
    if localize and struct_geom.positions:
        ox, oy, oz = struct_geom.center
        deck_geom.positions = [(px - ox, py - oy, pz - oz) for px, py, pz in deck_geom.positions]
        deck_geom.origin = (ox, oy, oz)
        struct_geom.positions = [(px - ox, py - oy, pz - oz) for px, py, pz in struct_geom.positions]
        struct_geom.origin = (ox, oy, oz)
    return deck_geom, struct_geom


def localize_bridge_geometry(
    geom: BridgeGeometry,
    origin: tuple[float, float, float] | None = None,
) -> BridgeGeometry:
    """Return a copy of ``geom`` with positions localized around ``origin``.

    If ``origin`` is omitted, ``geom.center`` is used. Safe to call on an
    already-localized ``BridgeGeometry`` (computes delta relative to ``geom.origin``).
    """
    target = geom.center if origin is None else (float(origin[0]), float(origin[1]), float(origin[2]))
    dx = target[0] - geom.origin[0]
    dy = target[1] - geom.origin[1]
    dz = target[2] - geom.origin[2]
    return BridgeGeometry(
        positions=[(px - dx, py - dy, pz - dz) for px, py, pz in geom.positions],
        normals=list(geom.normals),
        uvs=list(geom.uvs),
        triangles=list(geom.triangles),
        triangle_materials=list(geom.triangle_materials),
        origin=target,
    )


def _format_floats(values: Sequence[float]) -> str:
    """Format a sequence of floats compactly."""
    return " ".join(f"{v:.4f}".rstrip("0").rstrip(".") or "0" for v in values)


def export_bridge_dae(
    path: Path,
    geom: BridgeGeometry,
    bridge_name: str,
    *,
    origin: tuple[float, float, float] | None = None,
) -> int:
    """Write bridge geometry to a BeamNG-compatible COLLADA 1.4.1 file.

    Args:
        path: Output file path.
        geom: Geometry container.
        bridge_name: Shape name (e.g. ``bridge_way12345``).
        origin: Optional world-space origin ``(ox, oy, oz)`` to subtract from
            ``geom.positions`` so the exported mesh stays near local ``(0, 0, 0)``.
            Accounts for ``geom.origin`` so localized meshes are never shifted twice.

    Returns:
        Number of bytes written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    if origin is None:
        dx = dy = dz = 0.0
    else:
        dx = float(origin[0]) - geom.origin[0]
        dy = float(origin[1]) - geom.origin[1]
        dz = float(origin[2]) - geom.origin[2]

    if dx == 0.0 and dy == 0.0 and dz == 0.0:
        shifted_pos = geom.positions
    else:
        shifted_pos = [(p[0] - dx, p[1] - dy, p[2] - dz) for p in geom.positions]

    # Weld shared rounded vertices/normals/UVs so adjacent triangles share identical
    # edge indices with zero 0.1 mm Collada seam cracks under overObjects DecalRoad projection.
    pos_map: dict[tuple[float, float, float], int] = {}
    unique_pos: list[tuple[float, float, float]] = []
    pos_remap: list[int] = []
    for p in shifted_pos:
        key = (round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))
        idx = pos_map.get(key)
        if idx is None:
            idx = len(unique_pos)
            pos_map[key] = idx
            unique_pos.append(key)
        pos_remap.append(idx)

    norm_map: dict[tuple[float, float, float], int] = {}
    unique_norm: list[tuple[float, float, float]] = []
    norm_remap: list[int] = []
    for n in geom.normals:
        key = (round(float(n[0]), 4), round(float(n[1]), 4), round(float(n[2]), 4))
        idx = norm_map.get(key)
        if idx is None:
            idx = len(unique_norm)
            norm_map[key] = idx
            unique_norm.append(key)
        norm_remap.append(idx)

    uv_map: dict[tuple[float, float], int] = {}
    unique_uv: list[tuple[float, float]] = []
    uv_remap: list[int] = []
    for uv in geom.uvs:
        key = (round(float(uv[0]), 4), round(float(uv[1]), 4))
        idx = uv_map.get(key)
        if idx is None:
            idx = len(unique_uv)
            uv_map[key] = idx
            unique_uv.append(key)
        uv_remap.append(idx)

    pos_flat = [coord for p in unique_pos for coord in p]
    norm_flat = [coord for n in unique_norm for coord in n]
    uv_flat = [coord for uv in unique_uv for coord in uv]

    pos_str = _format_floats(pos_flat)
    norm_str = _format_floats(norm_flat)
    uv_str = _format_floats(uv_flat)

    tri_mats = geom.triangle_materials
    if len(tri_mats) != len(geom.triangles):
        tri_mats = [BRIDGE_DECAL_MATERIAL] * len(geom.triangles)

    grouped: dict[str, list[str]] = {}
    for tri, mat in zip(geom.triangles, tri_mats, strict=True):
        grouped.setdefault(mat, []).extend(
            f"{pos_remap[vi]} {norm_remap[ni]} {uv_remap[uvi]}" for vi, ni, uvi in tri
        )

    ordered_mats = [BRIDGE_DECAL_MATERIAL] if BRIDGE_DECAL_MATERIAL in grouped else []
    for mat in grouped:
        if mat not in ordered_mats:
            ordered_mats.append(mat)
    if not ordered_mats:
        ordered_mats = [BRIDGE_DECAL_MATERIAL]
        grouped[BRIDGE_DECAL_MATERIAL] = []

    mat_colors = {
        BRIDGE_DECAL_MATERIAL: "0.55 0.55 0.52 1",
        BRIDGE_PARAPET_MATERIAL: "0.48 0.47 0.45 1",
        BRIDGE_STEEL_MATERIAL: "0.62 0.65 0.68 1",
    }
    safe_name = escape(bridge_name)

    effects_xml = "\n".join(
        f"""    <effect id="{safe_name}-{escape(mat)}-effect">
      <profile_COMMON>
        <technique sid="common">
          <lambert>
            <diffuse>
              <color>{mat_colors.get(mat, '0.6 0.6 0.6 1')}</color>
            </diffuse>
          </lambert>
        </technique>
      </profile_COMMON>
    </effect>"""
        for mat in ordered_mats
    )
    materials_xml = "\n".join(
        f"""    <material id="{escape(mat)}" name="{escape(mat)}">
      <instance_effect url="#{safe_name}-{escape(mat)}-effect"/>
    </material>"""
        for mat in ordered_mats
    )
    triangles_xml = "\n".join(
        f"""        <triangles material="{escape(mat)}" count="{len(grouped[mat]) // 3}">
          <input semantic="VERTEX" source="#{safe_name}-mesh-vertices" offset="0"/>
          <input semantic="NORMAL" source="#{safe_name}-mesh-normals" offset="1"/>
          <input semantic="TEXCOORD" source="#{safe_name}-mesh-map-0" offset="2" set="0"/>
          <p>{" ".join(grouped[mat])}</p>
        </triangles>"""
        for mat in ordered_mats
    )
    bind_xml = "\n".join(
        f'              <instance_material symbol="{escape(mat)}" target="#{escape(mat)}"/>'
        for mat in ordered_mats
    )

    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor>
      <author>ivanovo2beam</author>
      <authoring_tool>ivanovo2beam 3D bridge generator</authoring_tool>
    </contributor>
    <created>{_FIXED_TIMESTAMP}</created>
    <modified>{_FIXED_TIMESTAMP}</modified>
    <unit name="meter" meter="1"/>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_effects>
{effects_xml}
  </library_effects>
  <library_materials>
{materials_xml}
  </library_materials>
  <library_geometries>
    <geometry id="{safe_name}-mesh" name="{safe_name}">
      <mesh>
        <source id="{safe_name}-mesh-positions">
          <float_array id="{safe_name}-mesh-positions-array" count="{len(pos_flat)}">{pos_str}</float_array>
          <technique_common>
            <accessor source="#{safe_name}-mesh-positions-array" count="{len(unique_pos)}" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{safe_name}-mesh-normals">
          <float_array id="{safe_name}-mesh-normals-array" count="{len(norm_flat)}">{norm_str}</float_array>
          <technique_common>
            <accessor source="#{safe_name}-mesh-normals-array" count="{len(unique_norm)}" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{safe_name}-mesh-map-0">
          <float_array id="{safe_name}-mesh-map-0-array" count="{len(uv_flat)}">{uv_str}</float_array>
          <technique_common>
            <accessor source="#{safe_name}-mesh-map-0-array" count="{len(unique_uv)}" stride="2">
              <param name="S" type="float"/>
              <param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="{safe_name}-mesh-vertices">
          <input semantic="POSITION" source="#{safe_name}-mesh-positions"/>
        </vertices>
{triangles_xml}
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="base00" name="base00" type="NODE">
        <node id="start01" name="start01" type="NODE">
          <node id="{'bridge_deck' if safe_name.endswith('_deck') else 'bridge_struct'}" name="{'bridge_deck' if safe_name.endswith('_deck') else 'bridge_struct'}" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{safe_name}-mesh" name="{safe_name}">
              <bind_material>
                <technique_common>
{bind_xml}
                </technique_common>
              </bind_material>
            </instance_geometry>
          </node>
        </node>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene>
    <instance_visual_scene url="#Scene"/>
  </scene>
</COLLADA>
"""
    data = xml.encode("utf-8")
    path.write_bytes(data)
    return len(data)


def emit_bridges_materials(level_dir: Path, level_id: str) -> Path:
    """Emit ``levels/<id>/art/shapes/bridges/main.materials.json``.

    Maps ``ivanovo_bridge_deck``, ``ivanovo_bridge_parapet``, and
    ``ivanovo_bridge_steel`` to BeamNG native concrete and galvanized steel PBR
    textures.
    """
    materials_path = level_dir / "art" / "shapes" / "bridges" / "main.materials.json"
    materials_path.parent.mkdir(parents=True, exist_ok=True)

    materials_doc = {
        BRIDGE_DECAL_MATERIAL: {
            "name": BRIDGE_DECAL_MATERIAL,
            "mapTo": BRIDGE_DECAL_MATERIAL,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", BRIDGE_DECAL_MATERIAL),
            "Stages": [
                {
                    "ambientOcclusionMap": CONCRETE_PRECAST_TEXTURES["ao"],
                    "baseColorFactor": [0.64, 0.63, 0.60, 1.0],
                    "baseColorMap": CONCRETE_PRECAST_TEXTURES["b"],
                    "normalMap": CONCRETE_PRECAST_TEXTURES["nm"],
                    "roughnessFactor": 0.90,
                    "roughnessMap": CONCRETE_PRECAST_TEXTURES["r"],
                },
                {},
                {},
                {},
            ],
            "version": 1.5,
        },
        BRIDGE_PARAPET_MATERIAL: {
            "name": BRIDGE_PARAPET_MATERIAL,
            "mapTo": BRIDGE_PARAPET_MATERIAL,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", BRIDGE_PARAPET_MATERIAL),
            "Stages": [
                {
                    "ambientOcclusionMap": CONCRETE_PRECAST_TEXTURES["ao"],
                    "baseColorFactor": [0.55, 0.54, 0.52, 1.0],
                    "baseColorMap": CONCRETE_PRECAST_TEXTURES["b"],
                    "normalMap": CONCRETE_PRECAST_TEXTURES["nm"],
                    "roughnessFactor": 0.92,
                    "roughnessMap": CONCRETE_PRECAST_TEXTURES["r"],
                },
                {},
                {},
                {},
            ],
            "version": 1.5,
        },
        BRIDGE_STEEL_MATERIAL: {
            "name": BRIDGE_STEEL_MATERIAL,
            "mapTo": BRIDGE_STEEL_MATERIAL,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", BRIDGE_STEEL_MATERIAL),
            "Stages": [
                {
                    "ambientOcclusionMap": GUARDRAIL_STEEL_TEXTURES["ao"],
                    "baseColorFactor": [0.68, 0.70, 0.72, 1.0],
                    "baseColorMap": GUARDRAIL_STEEL_TEXTURES["b"],
                    "metallicFactor": 0.65,
                    "metallicMap": GUARDRAIL_STEEL_TEXTURES["m"],
                    "normalMap": GUARDRAIL_STEEL_TEXTURES["nm"],
                    "roughnessFactor": 0.48,
                    "roughnessMap": GUARDRAIL_STEEL_TEXTURES["r"],
                },
                {},
                {},
                {},
            ],
            "version": 1.5,
        },
    }

    materials_path.write_text(json.dumps(materials_doc, indent=2), encoding="utf-8")
    return materials_path


def build_bridge_scene_object(
    road: Road,
    level_id: str,
    *,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    shape_path: str | None = None,
    parent: str = "bridges",
    part: str | None = None,
) -> dict[str, Any]:
    """Place a bridge mesh as a BeamNG ``TSStatic`` scene object.

    Args:
        road: Bridge road descriptor.
        level_id: BeamNG level identifier.
        position: World-space origin matching localized DAE vertices.
        shape_path: Optional override for ``shapeName``.
        parent: Scene group parent name.
        part: ``"deck"`` (``decalType="Visible Mesh"``), ``"structure"``
            (``decalType="None"``), or ``None`` for legacy combined mesh.
    """
    base_key = f"bridge_way{road.osm_id}"
    key = f"{base_key}_deck" if part == "deck" else base_key
    if shape_path is None:
        shape_path = f"/levels/{level_id}/art/shapes/bridges/{key}.dae"
    decal_type = "None" if part == "structure" else "Visible Mesh"

    return {
        "class": "TSStatic",
        "persistentId": stable_uuid(level_id, "TSStatic", key),
        "__parent": parent,
        "position": [float(position[0]), float(position[1]), float(position[2])],
        "shapeName": shape_path,
        "scale": [1.0, 1.0, 1.0],
        "collisionType": "Visible Mesh Final",
        "decalType": decal_type,
    }


def export_bridge_bundle(
    road: Road,
    deck_z: np.ndarray,
    level_id: str,
    bridges_dir: Path,
    *,
    ground_sampler: Callable[[float, float], float] | None = None,
    parent: str = "bridges",
    suppress_left_parapet: bool = False,
    suppress_right_parapet: bool = False,
) -> list[dict[str, Any]]:
    """Export split ``_deck`` and structural bridge DAEs + TSStatic scene objects."""
    deck_geom, struct_geom = build_bridge_split_geometry(
        road,
        deck_z,
        ground_sampler=ground_sampler,
        localize=True,
        suppress_left_parapet=suppress_left_parapet,
        suppress_right_parapet=suppress_right_parapet,
    )
    base_name = f"bridge_way{road.osm_id}"
    export_bridge_dae(bridges_dir / f"{base_name}_deck.dae", deck_geom, f"{base_name}_deck")
    export_bridge_dae(bridges_dir / f"{base_name}.dae", struct_geom, base_name)
    return [
        build_bridge_scene_object(road, level_id, position=deck_geom.origin, parent=parent, part="deck"),
        build_bridge_scene_object(road, level_id, position=struct_geom.origin, parent=parent, part="structure"),
    ]


@dataclass(frozen=True, slots=True)
class BridgePortalTrimResult:
    """Result of trimming bridge portals clear of crossing ground carriageways."""

    road: Road
    start_trimmed_m: float = 0.0
    end_trimmed_m: float = 0.0
    start_crossing_z: float | None = None
    end_crossing_z: float | None = None
    start_crossing_priority: int | None = None
    end_crossing_priority: int | None = None


def _slice_polyline_xy_arc(pts: np.ndarray, s0: float, s1: float) -> np.ndarray:
    """Extract a 2D sub-polyline over arc-length ``[s0, s1]``."""
    diffs = np.diff(pts[:, :2], axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(lens)))
    total = float(cum[-1])
    if total <= 1e-6:
        return pts.copy()
    a = max(0.0, min(float(s0), total))
    b = max(0.0, min(float(s1), total))
    if b - a <= 1e-3:
        return pts.copy()

    def _interp(target_s: float) -> tuple[float, float]:
        idx = max(0, min(int(np.searchsorted(cum, target_s, side="right") - 1), len(lens) - 1))
        slen = float(lens[idx])
        t = 0.0 if slen <= 1e-9 else (target_s - float(cum[idx])) / slen
        return (
            float(pts[idx, 0] + t * (pts[idx + 1, 0] - pts[idx, 0])),
            float(pts[idx, 1] + t * (pts[idx + 1, 1] - pts[idx, 1])),
        )

    out: list[tuple[float, float]] = [_interp(a)]
    for i in range(pts.shape[0]):
        sv = float(cum[i])
        if a + 1e-4 < sv < b - 1e-4:
            out.append((float(pts[i, 0]), float(pts[i, 1])))
    out.append(_interp(b))
    return np.asarray(out, dtype=np.float64)


def trim_bridge_portal_clearance(
    road: Road,
    ground_corridors: Sequence[RoadCorridor],
    *,
    ground_sampler: Callable[[float, float], float] | None = None,
    extra_clearance_m: float = 1.2,
    min_remaining_len_m: float = 6.0,
    max_collinear_dot: float = 0.78,
    max_z_diff_m: float = 3.0,
) -> BridgePortalTrimResult:
    """Trim bridge portals back clear of crossing/T-junction ground carriageways.

    In OSM, elevated parking ramps and side bridges (such as ``way464659359`` on
    ``ul. 8 Marta``) share their terminal nodes directly on a perpendicular
    arterial centerline. Without trimming, the bridge deck, concrete curbs, and
    steel guardrails extend inside the crossing road's drivable lanes.

    Walks inward from each portal along the bridge polyline until BOTH outer
    deck/parapet corners clear every non-collinear crossing ground corridor by
    ``corridor.half_width_m + extra_clearance_m``, leaving grade-separated
    overpasses (``|dz| > max_z_diff_m``) and collinear river-bridge approaches
    (``|dot| >= max_collinear_dot``) untouched.
    """
    from dataclasses import replace

    pts = np.asarray(road.points, dtype=np.float64)
    if not getattr(road, "bridge", False) or pts.shape[0] < 2 or not ground_corridors:
        return BridgePortalTrimResult(road=road)

    diffs = np.diff(pts[:, :2], axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(lens)))
    total_len = float(cum[-1])
    if total_len <= min_remaining_len_m + 0.5:
        return BridgePortalTrimResult(road=road)

    deck_half = 0.5 * (float(road.width_m) + SLAB_EXTRA_WIDTH_M)
    own_key = f"way{road.osm_id}"

    def _point_and_frame_at(s_val: float) -> tuple[float, float, float, float, float, float]:
        s_clamped = max(0.0, min(total_len, s_val))
        idx = max(0, min(int(np.searchsorted(cum, s_clamped, side="right") - 1), len(lens) - 1))
        slen = float(lens[idx])
        t = 0.0 if slen <= 1e-9 else (s_clamped - float(cum[idx])) / slen
        px = float(pts[idx, 0] + t * (pts[idx + 1, 0] - pts[idx, 0]))
        py = float(pts[idx, 1] + t * (pts[idx + 1, 1] - pts[idx, 1]))
        tx = float(diffs[idx, 0]) / max(1e-9, slen)
        ty = float(diffs[idx, 1]) / max(1e-9, slen)
        return px, py, tx, ty, -ty, tx

    def _dist_to_corridor(
        wx: float,
        wy: float,
        c: RoadCorridor,
    ) -> tuple[float, float, float, float | None]:
        opts = c.points
        p0 = opts[:-1, :2]
        p1 = opts[1:, :2]
        seg = p1 - p0
        l2 = seg[:, 0] ** 2 + seg[:, 1] ** 2
        safe_l2 = np.where(l2 > 1e-9, l2, 1.0)
        proj_t = np.clip(((wx - p0[:, 0]) * seg[:, 0] + (wy - p0[:, 1]) * seg[:, 1]) / safe_l2, 0.0, 1.0)
        proj_t = np.where(l2 > 1e-9, proj_t, 0.0)
        dx = p0[:, 0] + proj_t * seg[:, 0] - wx
        dy = p0[:, 1] + proj_t * seg[:, 1] - wy
        d2 = dx * dx + dy * dy
        j = int(np.argmin(d2))
        dist = math.sqrt(float(d2[j]))
        seg_len = math.sqrt(float(l2[j])) if float(l2[j]) > 1e-9 else 1.0
        cux = float(seg[j, 0]) / seg_len
        cuy = float(seg[j, 1]) / seg_len
        cz = (
            float(c.surface_z[j] + proj_t[j] * (c.surface_z[j + 1] - c.surface_z[j]))
            if c.surface_z is not None and c.surface_z.size == opts.shape[0]
            else None
        )
        return dist, cux, cuy, cz

    max_probe = min(24.0, total_len - min_remaining_len_m)
    portal_results: list[tuple[float, float | None, int | None]] = []

    for is_end in (False, True):
        s_portal = total_len if is_end else 0.0
        px0, py0, tx0, ty0, _, _ = _point_and_frame_at(s_portal)
        in_tx, in_ty = (-tx0, -ty0) if is_end else (tx0, ty0)
        portal_ground_z = ground_sampler(px0, py0) if ground_sampler is not None else None

        best_trim = 0.0
        best_cz: float | None = None
        best_prio: int | None = None

        for c in ground_corridors:
            if not c.grade_terrain or c.points.shape[0] < 2:
                continue
            if c.key == own_key or c.key.startswith("ramp_"):
                continue
            search_pad = float(c.half_width_m) + deck_half + extra_clearance_m + 2.0
            cpts = c.points
            if (
                px0 < float(cpts[:, 0].min()) - search_pad
                or px0 > float(cpts[:, 0].max()) + search_pad
                or py0 < float(cpts[:, 1].min()) - search_pad
                or py0 > float(cpts[:, 1].max()) + search_pad
            ):
                continue

            d0, cux, cuy, cz = _dist_to_corridor(px0, py0, c)
            if d0 > float(c.half_width_m) + extra_clearance_m + deck_half:
                continue
            # Require the bridge portal to actually intrude near/inside the crossing corridor,
            # or meet a crossing corridor of comparable/higher class.
            if d0 > float(c.half_width_m) + 1.0 and int(c.priority) < int(road.priority):
                continue
            if abs(in_tx * cux + in_ty * cuy) >= max_collinear_dot:
                continue
            if portal_ground_z is not None and cz is not None and abs(portal_ground_z - cz) > max_z_diff_m:
                continue

            req_dist = float(c.half_width_m) + extra_clearance_m
            # Check whether the untrimmed portal (center or either outer parapet corner) intrudes
            _, _, _, _, nx0, ny0 = _point_and_frame_at(s_portal)
            min_corner_d0 = min(
                d0,
                _dist_to_corridor(px0 - deck_half * nx0, py0 - deck_half * ny0, c)[0],
                _dist_to_corridor(px0 + deck_half * nx0, py0 + deck_half * ny0, c)[0],
            )
            if min_corner_d0 >= req_dist:
                continue

            # Walk inward along the bridge in 0.5 m steps until center AND both outer parapet corners clear req_dist
            step = 0.5
            needed = 0.0
            d_walk = step
            while d_walk <= max_probe + 1e-6:
                s_cand = (total_len - d_walk) if is_end else d_walk
                cx, cy, _, _, nx, ny = _point_and_frame_at(s_cand)
                min_d = min(
                    _dist_to_corridor(cx, cy, c)[0],
                    _dist_to_corridor(cx - deck_half * nx, cy - deck_half * ny, c)[0],
                    _dist_to_corridor(cx + deck_half * nx, cy + deck_half * ny, c)[0],
                )
                needed = d_walk
                if min_d >= req_dist:
                    break
                d_walk += step

            if needed > best_trim:
                best_trim = needed
                best_cz = cz
                best_prio = int(c.priority)

        portal_results.append((best_trim, best_cz, best_prio))

    start_trim, start_cz, start_prio = portal_results[0]
    end_trim, end_cz, end_prio = portal_results[1]
    if start_trim <= 0.0 and end_trim <= 0.0:
        return BridgePortalTrimResult(road=road)

    max_total_trim = max(0.0, total_len - min_remaining_len_m)
    if start_trim + end_trim > max_total_trim:
        scale = max_total_trim / max(1e-6, start_trim + end_trim)
        start_trim *= scale
        end_trim *= scale

    trimmed_pts = _slice_polyline_xy_arc(pts, start_trim, total_len - end_trim)
    return BridgePortalTrimResult(
        road=replace(road, points=trimmed_pts),
        start_trimmed_m=float(start_trim),
        end_trimmed_m=float(end_trim),
        start_crossing_z=start_cz,
        end_crossing_z=end_cz,
        start_crossing_priority=start_prio,
        end_crossing_priority=end_prio,
    )


def detect_twin_bridge_suppressed_sides(bridge_roads: Sequence[Road]) -> dict[int, tuple[bool, bool]]:
    """Detect parallel/overlapping twin bridges and mark interior sides for parapet suppression.

    Dual-carriageway bridges separated laterally by less than the sum of their
    deck half-widths would otherwise place concrete curbs and steel guardrails
    inside the neighboring deck's traffic lanes. Samples multiple longitudinal
    stations along each span so staggered or converging twin bridges are caught.
    """
    suppressed: dict[int, tuple[bool, bool]] = {}
    items = [r for r in bridge_roads if getattr(r, "bridge", False) and r.points.shape[0] >= 2]
    if len(items) < 2:
        return suppressed

    sample_fracs = (0.15, 0.35, 0.50, 0.65, 0.85)
    for r in items:
        pts = r.points
        diffs = np.diff(pts, axis=0)
        lens = np.hypot(diffs[:, 0], diffs[:, 1])
        cum = np.concatenate(([0.0], np.cumsum(lens)))
        total = float(cum[-1])
        if total < 1.0:
            continue
        r_deck_half = 0.5 * (float(r.width_m) + SLAB_EXTRA_WIDTH_M)

        stations: list[tuple[float, float, float, float, float, float]] = []
        for frac in sample_fracs:
            d_s = frac * total
            idx = max(0, min(int(np.searchsorted(cum, d_s, side="right") - 1), len(lens) - 1))
            slen = float(lens[idx])
            t = 0.0 if slen <= 1e-6 else (d_s - float(cum[idx])) / slen
            mx = float(pts[idx, 0] + t * (pts[idx + 1, 0] - pts[idx, 0]))
            my = float(pts[idx, 1] + t * (pts[idx + 1, 1] - pts[idx, 1]))
            tx = float(diffs[idx, 0]) / max(1e-6, slen)
            ty = float(diffs[idx, 1]) / max(1e-6, slen)
            stations.append((mx, my, tx, ty, -ty, tx))

        sup_l = False
        sup_r = False
        for other in items:
            if other.osm_id == r.osm_id:
                continue
            o_pts = other.points
            o_half = 0.5 * (float(other.width_m) + SLAB_EXTRA_WIDTH_M)
            margin = o_half + r_deck_half + 1.0
            ox0, oy0 = float(o_pts[:, 0].min()) - margin, float(o_pts[:, 1].min()) - margin
            ox1, oy1 = float(o_pts[:, 0].max()) + margin, float(o_pts[:, 1].max()) + margin
            p0 = o_pts[:-1]
            p1 = o_pts[1:]
            seg = p1 - p0
            l2 = seg[:, 0] ** 2 + seg[:, 1] ** 2
            safe_l2 = np.where(l2 > 1e-9, l2, 1.0)
            for mx, my, tx, ty, nx, ny in stations:
                if mx < ox0 or mx > ox1 or my < oy0 or my > oy1:
                    continue
                proj_t = np.clip(((mx - p0[:, 0]) * seg[:, 0] + (my - p0[:, 1]) * seg[:, 1]) / safe_l2, 0.0, 1.0)
                cx = p0[:, 0] + proj_t * seg[:, 0]
                cy = p0[:, 1] + proj_t * seg[:, 1]
                d2 = (cx - mx) ** 2 + (cy - my) ** 2
                best_i = int(np.argmin(d2))
                center_dist = math.sqrt(float(d2[best_i]))
                if center_dist > r_deck_half + o_half + 0.35:
                    continue
                o_len = math.sqrt(float(l2[best_i]))
                if o_len <= 1e-6:
                    continue
                otx = float(seg[best_i, 0]) / o_len
                oty = float(seg[best_i, 1]) / o_len
                if abs(tx * otx + ty * oty) < 0.7:
                    continue
                side_proj = (float(cx[best_i]) - mx) * nx + (float(cy[best_i]) - my) * ny
                if side_proj < 0.0:
                    sup_l = True
                elif side_proj > 0.0:
                    sup_r = True
        if sup_l or sup_r:
            suppressed[r.osm_id] = (sup_l, sup_r)
    return suppressed


def snap_bridge_profile_portals(
    pts: np.ndarray,
    deck_z: np.ndarray,
    tz0: float | None,
    tz1: float | None,
    *,
    max_snap_m: float = 1.50,
    blend_len_m: float = 24.0,
    max_grade: float = DECK_MAX_GRADE + 0.02,
) -> np.ndarray:
    """Cosine-blend bridge portals onto final quantized TerrainBlock elevations.

    Guarantees zero step discontinuity (``z_out[0] == tz0``, ``z_out[-1] == tz1``
    when within ``max_snap_m``) while widening the blend window if necessary so
    snapping a portal never injects a steep launch-ramp kink into the deck.
    """
    z_out = np.asarray(deck_z, dtype=np.float64).copy()
    if pts.shape[0] < 2 or z_out.shape[0] != pts.shape[0]:
        return z_out
    diffs = np.diff(pts[:, :2], axis=0)
    seg_ds = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_ds)))
    total = float(cum[-1])
    if total <= 1e-3:
        return z_out

    grade_cap = max(0.03, float(max_grade))

    def _adaptive_blend_len(dz: float) -> float:
        # Peak slope of cosine blend is (pi/2) * |dz| / L; keep added slope <= 0.65 * grade_cap.
        needed = (math.pi * 0.5) * abs(dz) / max(0.02, grade_cap * 0.65)
        base = max(float(blend_len_m), needed)
        return min(base, total * 0.85)

    snapped0 = False
    snapped1 = False
    if tz0 is not None and math.isfinite(float(tz0)):
        dz0 = float(tz0) - float(z_out[0])
        if abs(dz0) <= max_snap_m:
            eff_blend0 = _adaptive_blend_len(dz0)
            if eff_blend0 > 1e-3:
                for i in range(z_out.size):
                    s = float(cum[i])
                    if s >= eff_blend0:
                        break
                    w = 0.5 * (1.0 + math.cos(math.pi * s / eff_blend0))
                    z_out[i] += dz0 * w
            z_out[0] = float(tz0)
            snapped0 = True

    if tz1 is not None and math.isfinite(float(tz1)):
        dz1 = float(tz1) - float(z_out[-1])
        if abs(dz1) <= max_snap_m:
            eff_blend1 = _adaptive_blend_len(dz1)
            if eff_blend1 > 1e-3:
                for i in range(z_out.size - 1, -1, -1):
                    s = total - float(cum[i])
                    if s >= eff_blend1:
                        break
                    w = 0.5 * (1.0 + math.cos(math.pi * s / eff_blend1))
                    z_out[i] += dz1 * w
            z_out[-1] = float(tz1)
            snapped1 = True

    # Post-snap grade relaxation keeping both snapped portals exact (0 cm step).
    if (snapped0 or snapped1) and z_out.size >= 3:
        z_pin0 = float(z_out[0])
        z_pin1 = float(z_out[-1])
        chord_grade = abs(z_pin1 - z_pin0) / total
        eff_g = max(grade_cap, chord_grade + 0.005)
        for _ in range(4):
            changed = False
            for i in range(1, z_out.size - 1):
                lim = eff_g * float(seg_ds[i - 1])
                lo = z_out[i - 1] - lim
                hi = z_out[i - 1] + lim
                if z_out[i] < lo:
                    z_out[i] = lo
                    changed = True
                elif z_out[i] > hi:
                    z_out[i] = hi
                    changed = True
            for i in range(z_out.size - 2, 0, -1):
                lim = eff_g * float(seg_ds[i])
                lo = z_out[i + 1] - lim
                hi = z_out[i + 1] + lim
                if z_out[i] < lo:
                    z_out[i] = lo
                    changed = True
                elif z_out[i] > hi:
                    z_out[i] = hi
                    changed = True
            z_out[0] = z_pin0
            z_out[-1] = z_pin1
            if not changed:
                break

    return z_out


def create_bridgehead_ramps(
    road: Road,
    settings: RoadSettings,
    deck_z: np.ndarray,
    ground_sampler: Callable[[float, float], float] | None = None,
    ramp_length_m: float | None = None,
    *,
    max_grade: float | None = None,
    bridge_ramp_grade: float | None = None,
    min_ramp_length_m: float = 70.0,
    far_z_override: tuple[float | None, float | None] | None = None,
    far_slope_override: tuple[float | None, float | None] | None = None,
    ramp_lengths: tuple[float | None, float | None] | None = None,
    priority_override: tuple[int | None, int | None] | None = None,
) -> list[RoadCorridor]:
    """Generate approach ramp corridors pinned to deck endpoints with 0cm step lip.

    Grading ramps smoothly connect existing terrain to the bridge deck level
    with eased vertical curves and grade-capped slopes, eliminating any vertical
    barrier, collision step, or launch ramp at bridge entrances.
    """
    from ivanovo2beam.roads.build import corridor_half_width_for
    from ivanovo2beam.roads.network import shoulder_material_for
    from ivanovo2beam.terrain.builder import RoadCorridor

    pts = road.points
    if pts.shape[0] < 2:
        return []

    if bridge_ramp_grade is not None and bridge_ramp_grade > 0.0:
        eff_max_grade = float(bridge_ramp_grade)
    elif max_grade is not None and max_grade > 0.0:
        eff_max_grade = float(max_grade)
    else:
        cfg_grade = getattr(settings, "bridge_ramp_grade", None)
        eff_max_grade = float(cfg_grade) if (cfg_grade is not None and float(cfg_grade) > 0.0) else RAMP_GRADE

    corridors: list[RoadCorridor] = []
    half_w = road.half_width_m
    corridor_half = corridor_half_width_for(road, settings)
    shoulder_material_key = shoulder_material_for(road.material_key)

    def _ramp_length(
        pt: np.ndarray,
        u_dir: np.ndarray,
        z_pin: float,
        explicit_len: float | None,
        override_far_z: float | None,
    ) -> float:
        if explicit_len is not None:
            return float(explicit_len)
        if ramp_length_m is not None:
            return float(ramp_length_m)
        if override_far_z is not None:
            dz = abs(z_pin - float(override_far_z))
        else:
            probe = pt + u_dir * min_ramp_length_m
            z_probe = ground_sampler(float(probe[0]), float(probe[1])) if ground_sampler is not None else z_pin
            dz = abs(z_pin - z_probe)
        # Account for the 1.5x peak slope factor of a C1 cubic Hermite vertical curve
        # so the mid-ramp transition stays within eff_max_grade.
        needed = (1.55 * dz) / max(0.01, eff_max_grade)
        return float(max(min_ramp_length_m, min(220.0, needed)))

    def _hermite_ramp(
        p0: np.ndarray,
        p1: np.ndarray,
        z0: float,
        z1: float,
        slope0: float,
        slope1: float,
        step_m: float = 2.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        n_pts = max(2, round(dist / step_m) + 1)
        ts = np.linspace(0.0, 1.0, n_pts)
        r_pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
        # C1 cubic Hermite spline matching terrain/approach end and bridge portal slope,
        # with tangent capping so steep transitions never overshoot into launch humps.
        chord = (z1 - z0) / max(1e-3, dist)
        slope_cap = max(eff_max_grade, min(0.09, abs(chord) * 1.25 + 0.02))
        s0 = max(-slope_cap, min(slope_cap, slope0))
        s1 = max(-slope_cap, min(slope_cap, slope1))

        t2 = ts * ts
        t3 = t2 * ts
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + ts
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2

        def _eval(sa: float, sb: float) -> np.ndarray:
            return h00 * z0 + h10 * (sa * dist) + h01 * z1 + h11 * (sb * dist)

        r_z = _eval(s0, s1)
        # If cubic Hermite exceeds the allowable peak slope or overshoots opposite to
        # chord direction, gently damp the non-portal tangent while preserving portal C1.
        if n_pts >= 3:
            seg_len = dist / (n_pts - 1)
            peak_grade = float(np.max(np.abs(np.diff(r_z))) / max(1e-6, seg_len))
            allowed_peak = max(eff_max_grade * 1.15, abs(chord) * 1.25 + 0.01)
            if peak_grade > allowed_peak:
                # Blend toward chord-aligned tangents to suppress overshoot humps
                for alpha in (0.75, 0.5, 0.25, 0.0):
                    cand_s0 = chord + alpha * (s0 - chord)
                    cand_s1 = chord + alpha * (s1 - chord)
                    cand_z = _eval(cand_s0, cand_s1)
                    cand_peak = float(np.max(np.abs(np.diff(cand_z))) / max(1e-6, seg_len))
                    r_z = cand_z
                    if cand_peak <= allowed_peak:
                        break
        r_z[0] = z0
        r_z[-1] = z1
        return r_pts, r_z

    # 1. Start bridgehead ramp (p_far -> pts[0])
    v_start = pts[0] - pts[1]
    v_start_len = float(np.hypot(v_start[0], v_start[1]))
    if v_start_len > 1e-4:
        u_start = v_start / v_start_len
        ov_far0 = far_z_override[0] if far_z_override is not None else None
        r_len = _ramp_length(
            pts[0],
            u_start,
            float(deck_z[0]),
            ramp_lengths[0] if ramp_lengths else None,
            ov_far0,
        )
        p_far = pts[0] + u_start * r_len
        z_pin = float(deck_z[0])
        if ov_far0 is not None:
            z_far = float(ov_far0)
        elif ground_sampler is not None:
            z_far = ground_sampler(float(p_far[0]), float(p_far[1]))
        else:
            z_far = z_pin
        slope_far_0 = float(far_slope_override[0]) if (far_slope_override and far_slope_override[0] is not None) else 0.0
        portal_slope_start = (float(deck_z[1]) - float(deck_z[0])) / v_start_len if deck_z.size >= 2 else 0.0
        ramp_pts, ramp_z = _hermite_ramp(p_far, pts[0], z_far, z_pin, slope_far_0, portal_slope_start)
        prio_0 = priority_override[0] if (priority_override and priority_override[0] is not None) else (road.priority + 20)
        corridors.append(
            RoadCorridor(
                points=ramp_pts,
                half_width_m=half_w,
                corridor_half_width_m=corridor_half,
                priority=prio_0,
                grade_terrain=True,
                material_key=road.material_key,
                shoulder_material_key=shoulder_material_key,
                key=f"ramp_start_way{road.osm_id}",
                surface_z=ramp_z,
                highway=getattr(road, "highway", ""),
                max_grade=eff_max_grade,
            )
        )

    # 2. End bridgehead ramp (pts[-1] -> p_far)
    v_end = pts[-1] - pts[-2]
    v_end_len = float(np.hypot(v_end[0], v_end[1]))
    if v_end_len > 1e-4:
        u_end = v_end / v_end_len
        ov_far1 = far_z_override[1] if far_z_override is not None else None
        r_len = _ramp_length(
            pts[-1],
            u_end,
            float(deck_z[-1]),
            ramp_lengths[1] if ramp_lengths else None,
            ov_far1,
        )
        p_far = pts[-1] + u_end * r_len
        z_pin = float(deck_z[-1])
        if ov_far1 is not None:
            z_far = float(ov_far1)
        elif ground_sampler is not None:
            z_far = ground_sampler(float(p_far[0]), float(p_far[1]))
        else:
            z_far = z_pin
        slope_far_1 = float(far_slope_override[1]) if (far_slope_override and far_slope_override[1] is not None) else 0.0
        portal_slope_end = (float(deck_z[-1]) - float(deck_z[-2])) / v_end_len if deck_z.size >= 2 else 0.0
        ramp_pts, ramp_z = _hermite_ramp(pts[-1], p_far, z_pin, z_far, portal_slope_end, slope_far_1)
        prio_1 = priority_override[1] if (priority_override and priority_override[1] is not None) else (road.priority + 20)
        corridors.append(
            RoadCorridor(
                points=ramp_pts,
                half_width_m=half_w,
                corridor_half_width_m=corridor_half,
                priority=prio_1,
                grade_terrain=True,
                material_key=road.material_key,
                shoulder_material_key=shoulder_material_key,
                key=f"ramp_end_way{road.osm_id}",
                surface_z=ramp_z,
                highway=getattr(road, "highway", ""),
                max_grade=eff_max_grade,
            )
        )

    return corridors
