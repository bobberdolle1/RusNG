"""Simulator-neutral External Asset Intermediate Representation (IR) & geometry tools.

Canonical Coordinate & UV Contract
----------------------------------
All geometry inside :class:`ExternalAssetIR` is normalized into a single
simulator-neutral canonical frame:

- **Axes**: Right-handed **Z-up**, metres (``+X = East``, ``+Y = North``, ``+Z = Up``).
- **UVs**: OpenGL bottom-left origin ``(u, v)`` (DirectX/CCD top-origin UVs are
  flipped ``v -> 1.0 - v`` at import time).
- **Winding**: Counter-clockwise front faces when viewed from outside.

From this single canonical IR:

- **BeamNG.drive** receives Torque3D LOD COLLADA 1.4.1 (``base00/start01/detail_*``,
  ``Colmesh-1`` + ``collision-1``, ``nulldetail<px>``) plus ``main.materials.json`` v1.5.
- **Future Assetto Corsa (FBX / KN5)** receives a single boundary transform
  ``(x, y, z)_Z_up -> (x - ox, z, -(y - oy))_Y_up`` (``det = +1``), ``1WALL_*``
  colliders, and ``ksPerPixel*`` material descriptors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

    from numpy.typing import NDArray

#: Fixed timestamp written into generated COLLADA files for byte determinism.
FIXED_COLLADA_TIMESTAMP = "2026-01-01T00:00:00"

#: BeamNG Torque3D binds textures on CHANNEL1.
BEAMNG_TEXCOORD_CHANNEL = "CHANNEL1"

#: Clean-room axis permutation Y-up -> Z-up with det = +1: (x, y, z) -> (x, -z, y).
P_Y_UP_TO_Z_UP: tuple[tuple[float, float, float], ...] = (
    (1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, 1.0, 0.0),
)

#: Exact inverse Z-up -> Y-up with det = +1: (x, y, z) -> (x, z, -y).
P_Z_UP_TO_Y_UP: tuple[tuple[float, float, float], ...] = (
    (1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, -1.0, 0.0),
)


# ---------------------------------------------------------------------------
# Coordinate & Matrix Transforms (det = +1)
# ---------------------------------------------------------------------------


def _matmul3(
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
) -> tuple[tuple[float, float, float], ...]:
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))  # type: ignore[misc]
        for i in range(3)
    )


def transform_positions_y_up_to_z_up(pts: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert ``(N, 3)`` Y-up metres ``(x, y, z)`` to Z-up ``(x, -z, y)`` (``det = +1``)."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.size == 0:
        return arr.reshape((-1, 3)).copy()
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0]
    out[:, 1] = -arr[:, 2]
    out[:, 2] = arr[:, 1]
    return out


def transform_normals_y_up_to_z_up(norms: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert ``(N, 3)`` Y-up normals to Z-up unit normals."""
    out = transform_positions_y_up_to_z_up(norms)
    if out.size == 0:
        return out
    lengths = np.linalg.norm(out, axis=-1, keepdims=True)
    safe = lengths > 1e-12
    out = np.where(safe, out / np.where(safe, lengths, 1.0), np.array([0.0, 0.0, 1.0]))
    return out


def transform_positions_z_up_to_y_up(
    pts: NDArray[np.float64],
    origin_xy: tuple[float, float] = (0.0, 0.0),
) -> NDArray[np.float64]:
    """Convert Z-up ``(x, y, z)`` to Y-up ``(x - ox, z, -(y - oy))`` for Assetto Corsa."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.size == 0:
        return arr.reshape((-1, 3)).copy()
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0] - ox
    out[:, 1] = arr[:, 2]
    out[:, 2] = -(arr[:, 1] - oy)
    return out


def conjugate_matrix_y_up_to_z_up(
    mat3: Sequence[float],
    *,
    row_major: bool = True,
    column_major_out: bool = True,
) -> list[float]:
    """Conjugate a 3x3 rotation matrix ``R_z = P @ R_y @ P^-1``."""
    r = (
        tuple(tuple(float(mat3[i * 3 + j]) for j in range(3)) for i in range(3))
        if row_major
        else tuple(tuple(float(mat3[j * 3 + i]) for j in range(3)) for i in range(3))
    )
    out = _matmul3(_matmul3(P_Y_UP_TO_Z_UP, r), P_Z_UP_TO_Y_UP)
    if column_major_out:
        return [out[i][j] for j in range(3) for i in range(3)]
    return [out[i][j] for i in range(3) for j in range(3)]


def quat_y_up_to_z_up(q: Sequence[float]) -> tuple[float, float, float, float]:
    """Convert a Y-up quaternion ``(x, y, z, w)`` into Z-up ``(x, -z, y, w)``."""
    x, y, z, w = (float(v) for v in q)
    return (x, -z, y, w)


def yaw_to_rot_matrix(yaw_rad: float) -> list[float]:
    """Convert a CCW world-XY yaw (radians) to BeamNG's row-vector ``rotationMatrix``."""
    c = round(math.cos(yaw_rad), 6)
    s = round(math.sin(yaw_rad), 6)
    return [c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0]


def dsf_heading_deg_to_beamng_yaw_rad(heading_cw_deg: float) -> float:
    """Convert X-Plane DSF compass heading (deg CW from North) to CCW Z-yaw rad.

    In OBJ8 ``(x, y, z)_Y_up -> (x, -z, y)_Z_up``, local ``-Z`` (North) maps
    to ``+Y`` (North) at ``yaw = 0``. Rotating clockwise from North by
    ``heading_cw_deg`` corresponds to ``-radians(heading_cw_deg)`` around ``+Z``.
    """
    return -math.radians(float(heading_cw_deg))


# ---------------------------------------------------------------------------
# 2D Convex Hull & Minimum-Area Oriented Bounding Box (OBB)
# ---------------------------------------------------------------------------


def convex_hull_2d(points_xy: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute the CCW 2D convex hull of ``(N, 2)`` points via Andrew's monotone chain."""
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.shape[0] < 3:
        return pts.copy()
    uniq = np.unique(np.round(pts, 7), axis=0)
    if uniq.shape[0] < 3:
        return uniq
    order = np.lexsort((uniq[:, 1], uniq[:, 0]))
    sorted_pts = uniq[order]

    def cross(o: NDArray[np.float64], a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[NDArray[np.float64]] = []
    for p in sorted_pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)
    upper: list[NDArray[np.float64]] = []
    for p in reversed(sorted_pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)
    hull = np.vstack((lower[:-1], upper[:-1]))
    return hull


def compute_obb_2d(points_xy: NDArray[np.float64]) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Compute minimum-area 2D OBB ``(center_xy, (length_m, width_m), major_axis_angle_rad)``.

    ``length_m >= width_m`` and ``major_axis_angle_rad`` is in ``(-pi/2, pi/2]``
    measured CCW from ``+X`` (East).
    """
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.shape[0] == 0:
        return ((0.0, 0.0), (0.0, 0.0), 0.0)
    hull = convex_hull_2d(pts)
    if hull.shape[0] < 2:
        p = hull[0]
        return ((float(p[0]), float(p[1])), (0.0, 0.0), 0.0)
    if hull.shape[0] == 2:
        d = hull[1] - hull[0]
        length = float(math.hypot(d[0], d[1]))
        ang = math.atan2(float(d[1]), float(d[0]))
        if ang > math.pi / 2.0:
            ang -= math.pi
        elif ang <= -math.pi / 2.0:
            ang += math.pi
        c = 0.5 * (hull[0] + hull[1])
        return ((float(c[0]), float(c[1])), (length, 0.0), ang)

    best_area = math.inf
    best_result: tuple[tuple[float, float], tuple[float, float], float] | None = None
    n = hull.shape[0]
    for i in range(n):
        edge = hull[(i + 1) % n] - hull[i]
        elen = float(math.hypot(edge[0], edge[1]))
        if elen <= 1e-12:
            continue
        ux, uy = float(edge[0] / elen), float(edge[1] / elen)
        vx, vy = -uy, ux
        proj_u = hull[:, 0] * ux + hull[:, 1] * uy
        proj_v = hull[:, 0] * vx + hull[:, 1] * vy
        u0, u1 = float(proj_u.min()), float(proj_u.max())
        v0, v1 = float(proj_v.min()), float(proj_v.max())
        span_u = u1 - u0
        span_v = v1 - v0
        area = span_u * span_v
        if area < best_area:
            best_area = area
            cu = 0.5 * (u0 + u1)
            cv = 0.5 * (v0 + v1)
            cx = cu * ux + cv * vx
            cy = cu * uy + cv * vy
            if span_u >= span_v:
                major_len, minor_len = span_u, span_v
                ang = math.atan2(uy, ux)
            else:
                major_len, minor_len = span_v, span_u
                ang = math.atan2(vy, vx)
            while ang > math.pi / 2.0:
                ang -= math.pi
            while ang <= -math.pi / 2.0:
                ang += math.pi
            best_result = ((cx, cy), (major_len, minor_len), ang)
    assert best_result is not None
    return best_result


# ---------------------------------------------------------------------------
# Simulator-Neutral Intermediate Representation (IR)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class MaterialIR:
    """Simulator-neutral PBR material description."""

    name: str
    albedo_path: Path | None = None
    lit_emissive_path: Path | None = None
    normal_path: Path | None = None
    roughness_path: Path | None = None
    opacity_path: Path | None = None
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    emissive_factor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    roughness_factor: float = 0.85
    alpha_test: bool = False
    alpha_ref: int = 128
    double_sided: bool = False
    ground_type: str = "CONCRETE"
    ac_shader: str = "ksPerPixel"


@dataclass(slots=True)
class MeshSubPartIR:
    """One indexed triangle sub-mesh in canonical Z-up space and OpenGL UVs."""

    name: str
    material_name: str
    positions: NDArray[np.float64]
    normals: NDArray[np.float64]
    uvs: NDArray[np.float64]
    indices: NDArray[np.int32]
    is_collision: bool = False
    double_sided: bool = False
    lod_min_m: float | None = None
    lod_max_m: float | None = None

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0])


@dataclass(frozen=True, slots=True)
class LODLevelSpec:
    """Configuration for one LOD tier."""

    name: str
    detail_px: int
    decimate_ratio: float = 1.0


@dataclass(slots=True)
class LODTierIR:
    """Materialized geometry for one LOD tier."""

    name: str
    detail_px: int
    submeshes: list[MeshSubPartIR]

    @property
    def triangle_count(self) -> int:
        return sum(sub.triangle_count for sub in self.submeshes)


@dataclass(slots=True)
class CollisionProxyIR:
    """Lightweight collision mesh for BeamNG ``Colmesh-1`` and AC ``1WALL_``."""

    mode: str
    submeshes: list[MeshSubPartIR]
    ac_collider_prefix: str = "1WALL_"

    @property
    def triangle_count(self) -> int:
        return sum(sub.triangle_count for sub in self.submeshes)


@dataclass(slots=True)
class ExternalAssetIR:
    """Universal simulator-neutral IR for an imported external 3D asset."""

    asset_id: str
    source_path: Path
    source_format: str
    source_sha256: str = ""
    up_axis_source: str = "Y_UP"
    materials: dict[str, MaterialIR] = field(default_factory=dict)
    submeshes: list[MeshSubPartIR] = field(default_factory=list)
    collision_submeshes: list[MeshSubPartIR] = field(default_factory=list)
    lods: list[LODTierIR] = field(default_factory=list)
    collision_proxy: CollisionProxyIR | None = None
    bounds_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bounds_max: tuple[float, float, float] = (0.0, 0.0, 0.0)
    recenter_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_visual_vertices(self) -> int:
        return sum(sub.vertex_count for sub in self.submeshes)

    @property
    def total_visual_triangles(self) -> int:
        return sum(sub.triangle_count for sub in self.submeshes)

    def all_visual_positions(self) -> NDArray[np.float64]:
        if not self.submeshes:
            return np.zeros((0, 3), dtype=np.float64)
        return np.vstack([sub.positions for sub in self.submeshes])

    def recompute_bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        pts = self.all_visual_positions()
        if pts.shape[0] == 0:
            self.bounds_min = (0.0, 0.0, 0.0)
            self.bounds_max = (0.0, 0.0, 0.0)
        else:
            lo = pts.min(axis=0)
            hi = pts.max(axis=0)
            self.bounds_min = (float(lo[0]), float(lo[1]), float(lo[2]))
            self.bounds_max = (float(hi[0]), float(hi[1]), float(hi[2]))
        return self.bounds_min, self.bounds_max


# ---------------------------------------------------------------------------
# Submesh Consolidation, Recentering & Scaling
# ---------------------------------------------------------------------------


def _recompute_triangle_normals(
    positions: NDArray[np.float64],
    indices: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Compute smooth vertex normals by area-weighted face normal accumulation."""
    normals = np.zeros_like(positions, dtype=np.float64)
    if indices.shape[0] == 0:
        return normals
    v0 = positions[indices[:, 0]]
    v1 = positions[indices[:, 1]]
    v2 = positions[indices[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(normals, indices[:, k], face_n)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    safe = lengths > 1e-12
    normals = np.where(safe, normals / np.where(safe, lengths, 1.0), np.array([0.0, 0.0, 1.0]))
    return normals


def consolidate_submeshes(submeshes: Sequence[MeshSubPartIR]) -> list[MeshSubPartIR]:
    """Merge submeshes sharing ``(material_name, is_collision, double_sided)``."""
    groups: dict[tuple[str, bool, bool], list[MeshSubPartIR]] = {}
    for sub in submeshes:
        if sub.triangle_count == 0 or sub.vertex_count == 0:
            continue
        key = (sub.material_name, bool(sub.is_collision), bool(sub.double_sided))
        groups.setdefault(key, []).append(sub)

    merged: list[MeshSubPartIR] = []
    for (mat, is_col, ds), parts in groups.items():
        if len(parts) == 1:
            part = parts[0]
            merged.append(
                MeshSubPartIR(
                    name=part.name,
                    material_name=mat,
                    positions=part.positions.copy(),
                    normals=part.normals.copy(),
                    uvs=part.uvs.copy(),
                    indices=part.indices.copy(),
                    is_collision=is_col,
                    double_sided=ds,
                )
            )
            continue
        pos_list: list[NDArray[np.float64]] = []
        norm_list: list[NDArray[np.float64]] = []
        uv_list: list[NDArray[np.float64]] = []
        idx_list: list[NDArray[np.int32]] = []
        v_offset = 0
        for p in parts:
            pos_list.append(p.positions)
            norm_list.append(p.normals)
            uv_list.append(p.uvs)
            idx_list.append(p.indices.astype(np.int32) + v_offset)
            v_offset += p.vertex_count
        merged.append(
            MeshSubPartIR(
                name=parts[0].name,
                material_name=mat,
                positions=np.vstack(pos_list),
                normals=np.vstack(norm_list),
                uvs=np.vstack(uv_list),
                indices=np.vstack(idx_list),
                is_collision=is_col,
                double_sided=ds,
            )
        )
    return merged


def recenter_asset_ir(
    ir: ExternalAssetIR,
    *,
    anchor_xy: str = "centroid",
    anchor_z: str = "min",
) -> tuple[float, float, float]:
    """Shift local geometry to its XY centroid and Z base to eliminate float32 jitter."""
    pts = ir.all_visual_positions()
    if pts.shape[0] == 0:
        return (0.0, 0.0, 0.0)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    if anchor_xy == "centroid":
        ox = 0.5 * float(lo[0] + hi[0])
        oy = 0.5 * float(lo[1] + hi[1])
    else:
        ox = 0.0
        oy = 0.0
    if anchor_z == "min":
        oz = float(lo[2])
    else:
        oz = 0.0
    shift = np.array([ox, oy, oz], dtype=np.float64)
    for sub in (*ir.submeshes, *ir.collision_submeshes):
        sub.positions = sub.positions - shift
    for tier in ir.lods:
        for sub in tier.submeshes:
            sub.positions = sub.positions - shift
    if ir.collision_proxy is not None:
        for sub in ir.collision_proxy.submeshes:
            sub.positions = sub.positions - shift
    ir.recenter_offset = (
        ir.recenter_offset[0] + ox,
        ir.recenter_offset[1] + oy,
        ir.recenter_offset[2] + oz,
    )
    ir.recompute_bounds()
    return ir.recenter_offset


def scale_asset_ir(ir: ExternalAssetIR, sx: float, sy: float, sz: float) -> None:
    """Scale IR positions in-place and renormalize normals."""
    vec = np.array([sx, sy, sz], dtype=np.float64)
    inv_vec = np.array([1.0 / sx, 1.0 / sy, 1.0 / sz], dtype=np.float64)
    for sub in (*ir.submeshes, *ir.collision_submeshes):
        sub.positions = sub.positions * vec
        n = sub.normals * inv_vec
        lens = np.linalg.norm(n, axis=-1, keepdims=True)
        sub.normals = np.where(lens > 1e-12, n / np.where(lens > 1e-12, lens, 1.0), n)
    ir.recompute_bounds()


# ---------------------------------------------------------------------------
# Deterministic LOD Decimation & Silhouette Box
# ---------------------------------------------------------------------------


def _make_box_submesh(
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
    *,
    name: str,
    material_name: str,
    is_collision: bool = False,
) -> MeshSubPartIR:
    """Create a watertight 12-triangle outward-wound axis-aligned box."""
    x0, y0, z0 = bounds_min
    x1, y1, z1 = bounds_max
    # Ensure non-degenerate thickness
    if x1 - x0 < 0.05:
        cx = 0.5 * (x0 + x1)
        x0, x1 = cx - 0.025, cx + 0.025
    if y1 - y0 < 0.05:
        cy = 0.5 * (y0 + y1)
        y0, y1 = cy - 0.025, cy + 0.025
    if z1 - z0 < 0.05:
        cz = 0.5 * (z0 + z1)
        z0, z1 = cz - 0.025, cz + 0.025

    faces = [
        # (p0, p1, p2, p3, normal) - CCW looking from outside
        ((x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (0.0, 0.0, -1.0)),  # bottom
        ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0.0, 0.0, 1.0)),   # top
        ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), (0.0, -1.0, 0.0)),  # -Y front
        ((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (0.0, 1.0, 0.0)),   # +Y back
        ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (-1.0, 0.0, 0.0)),  # -X left
        ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1), (1.0, 0.0, 0.0)),   # +X right
    ]
    positions: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    indices: list[tuple[int, int, int]] = []
    for p0, p1, p2, p3, n in faces:
        base = len(positions)
        positions.extend([p0, p1, p2, p3])
        normals.extend([n, n, n, n])
        uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        indices.append((base, base + 1, base + 2))
        indices.append((base, base + 2, base + 3))
    return MeshSubPartIR(
        name=name,
        material_name=material_name,
        positions=np.asarray(positions, dtype=np.float64),
        normals=np.asarray(normals, dtype=np.float64),
        uvs=np.asarray(uvs, dtype=np.float64),
        indices=np.asarray(indices, dtype=np.int32),
        is_collision=is_collision,
    )


def decimate_submesh(
    sub: MeshSubPartIR,
    ratio: float,
) -> MeshSubPartIR:
    """Deterministically decimate a submesh toward ``ratio`` of its triangles.

    Uses spatial vertex clustering tuned via binary search on voxel resolution
    (and falls back to a silhouette box for ultra-low ratios ``< 0.15`` when
    the source mesh is dense). Pure NumPy, zero external C dependencies.
    """
    if ratio >= 0.999 or sub.triangle_count <= 24:
        return MeshSubPartIR(
            name=sub.name,
            material_name=sub.material_name,
            positions=sub.positions.copy(),
            normals=sub.normals.copy(),
            uvs=sub.uvs.copy(),
            indices=sub.indices.copy(),
            is_collision=sub.is_collision,
            double_sided=sub.double_sided,
        )

    pos = sub.positions
    lo = pos.min(axis=0)
    hi = pos.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    if diag <= 1e-6:
        return sub

    if ratio <= 0.12 and sub.triangle_count >= 120:
        return _make_box_submesh(
            (float(lo[0]), float(lo[1]), float(lo[2])),
            (float(hi[0]), float(hi[1]), float(hi[2])),
            name=f"{sub.name}_box",
            material_name=sub.material_name,
            is_collision=sub.is_collision,
        )

    target_tris = max(12, int(round(sub.triangle_count * max(0.02, min(0.95, ratio)))))

    def _cluster(cell_size: float) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]]:
        q = np.floor((pos - lo) / max(cell_size, 1e-5)).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
        new_idx = inv[sub.indices]
        valid = (
            (new_idx[:, 0] != new_idx[:, 1])
            & (new_idx[:, 1] != new_idx[:, 2])
            & (new_idx[:, 2] != new_idx[:, 0])
        )
        kept = new_idx[valid]
        if kept.shape[0] == 0:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int32)
        num_clusters = int(inv.max()) + 1
        counts = np.bincount(inv, minlength=num_clusters).astype(np.float64)
        safe_c = np.maximum(counts, 1.0)[:, None]
        c_pos = np.zeros((num_clusters, 3), dtype=np.float64)
        c_uv = np.zeros((num_clusters, 2), dtype=np.float64)
        for d in range(3):
            c_pos[:, d] = np.bincount(inv, weights=pos[:, d], minlength=num_clusters)
        for d in range(2):
            c_uv[:, d] = np.bincount(inv, weights=sub.uvs[:, d], minlength=num_clusters)
        c_pos /= safe_c
        c_uv /= safe_c

        # Remove duplicate collapsed triangles (canonical sorted vertex tuple)
        sorted_k = np.sort(kept, axis=1)
        _, uniq_tri_idx = np.unique(sorted_k, axis=0, return_index=True)
        kept = kept[np.sort(uniq_tri_idx)]

        # Drop zero-area triangles
        v0 = c_pos[kept[:, 0]]
        v1 = c_pos[kept[:, 1]]
        v2 = c_pos[kept[:, 2]]
        area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
        kept = kept[area2 > 1e-8]
        if kept.shape[0] == 0:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int32)

        used, compact_inv = np.unique(kept.ravel(), return_inverse=True)
        final_idx = compact_inv.reshape((-1, 3)).astype(np.int32)
        return c_pos[used], c_uv[used], final_idx

    # Binary search cell size for target triangle count
    low_c = diag / 512.0
    high_c = diag / 3.0
    best_res: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]] | None = None
    best_err = math.inf
    for _ in range(14):
        mid = 0.5 * (low_c + high_c)
        res = _cluster(mid)
        ntris = int(res[2].shape[0])
        if ntris == 0:
            high_c = mid
            continue
        err = abs(ntris - target_tris)
        if err < best_err:
            best_err = err
            best_res = res
        if ntris > target_tris:
            low_c = mid
        else:
            high_c = mid

    if best_res is None or best_res[2].shape[0] == 0:
        return _make_box_submesh(
            (float(lo[0]), float(lo[1]), float(lo[2])),
            (float(hi[0]), float(hi[1]), float(hi[2])),
            name=f"{sub.name}_box",
            material_name=sub.material_name,
            is_collision=sub.is_collision,
        )

    c_pos, c_uv, final_idx = best_res
    c_norms = _recompute_triangle_normals(c_pos, final_idx)
    return MeshSubPartIR(
        name=sub.name,
        material_name=sub.material_name,
        positions=c_pos,
        normals=c_norms,
        uvs=c_uv,
        indices=final_idx,
        is_collision=sub.is_collision,
        double_sided=sub.double_sided,
    )


def build_lod_tiers(
    ir: ExternalAssetIR,
    levels: Sequence[LODLevelSpec],
    *,
    enabled: bool = True,
) -> list[LODTierIR]:
    """Generate multi-tier LOD meshes for ``ir`` and store them on ``ir.lods``."""
    consolidated = consolidate_submeshes(ir.submeshes)
    if not consolidated:
        ir.lods = []
        return []
    if not enabled or not levels:
        tier = LODTierIR(name="lod0", detail_px=120, submeshes=consolidated)
        ir.lods = [tier]
        return ir.lods

    tiers: list[LODTierIR] = []
    for spec in sorted(levels, key=lambda s: -s.detail_px):
        decimated = [decimate_submesh(sub, spec.decimate_ratio) for sub in consolidated]
        tiers.append(LODTierIR(name=spec.name, detail_px=int(spec.detail_px), submeshes=decimated))
    ir.lods = tiers
    return tiers


# ---------------------------------------------------------------------------
# Lightweight Watertight Colmesh-1 Proxy Builders
# ---------------------------------------------------------------------------


def _fibonacci_directions(count: int = 42) -> NDArray[np.float64]:
    """Deterministic unit vectors distributed over the unit sphere."""
    dirs = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(count):
        y = 1.0 - (i / float(count - 1)) * 2.0
        radius = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        dirs.append((math.cos(theta) * radius, math.sin(theta) * radius, y))
    return np.asarray(dirs, dtype=np.float64)


def _extruded_2d_hull_mesh(
    pts_3d: NDArray[np.float64],
    *,
    max_hull_verts: int = 48,
) -> MeshSubPartIR:
    """Build a watertight prism from the 2D XY convex hull between z_min and z_max."""
    z_min = float(pts_3d[:, 2].min())
    z_max = float(pts_3d[:, 2].max())
    if z_max - z_min < 0.05:
        z_max = z_min + 0.05
    hull_xy = convex_hull_2d(pts_3d[:, :2])
    if hull_xy.shape[0] < 3:
        lo = pts_3d.min(axis=0)
        hi = pts_3d.max(axis=0)
        return _make_box_submesh(
            (float(lo[0]), float(lo[1]), float(lo[2])),
            (float(hi[0]), float(hi[1]), float(hi[2])),
            name="Colmesh-1",
            material_name="colmesh",
            is_collision=True,
        )
    if hull_xy.shape[0] > max_hull_verts:
        step = max(1, hull_xy.shape[0] // max_hull_verts)
        hull_xy = hull_xy[::step]

    n = hull_xy.shape[0]
    bottom = np.column_stack((hull_xy, np.full(n, z_min, dtype=np.float64)))
    top = np.column_stack((hull_xy, np.full(n, z_max, dtype=np.float64)))
    positions = np.vstack((bottom, top))
    tris: list[tuple[int, int, int]] = []
    # Bottom cap (normal -Z, CW from above)
    for i in range(1, n - 1):
        tris.append((0, i + 1, i))
    # Top cap (normal +Z, CCW from above)
    for i in range(1, n - 1):
        tris.append((n, n + i, n + i + 1))
    # Side quads
    for i in range(n):
        j = (i + 1) % n
        tris.append((i, j, n + j))
        tris.append((i, n + j, n + i))
    idx = np.asarray(tris, dtype=np.int32)
    norms = _recompute_triangle_normals(positions, idx)
    uvs = np.zeros((positions.shape[0], 2), dtype=np.float64)
    return MeshSubPartIR(
        name="Colmesh-1",
        material_name="colmesh",
        positions=positions,
        normals=norms,
        uvs=uvs,
        indices=idx,
        is_collision=True,
    )


def _incremental_convex_hull_3d(
    pts: NDArray[np.float64],
    *,
    max_faces: int = 256,
) -> MeshSubPartIR | None:
    """Pure-NumPy incremental 3D convex hull on quantized support vertices."""
    if pts.shape[0] < 4:
        return None
    # Sample extreme support points across 42 sphere directions + 6 cardinal extremes
    dirs = _fibonacci_directions(42)
    support_idx = set()
    for d in dirs:
        dots = pts @ d
        support_idx.add(int(np.argmax(dots)))
    for axis in range(3):
        support_idx.add(int(np.argmin(pts[:, axis])))
        support_idx.add(int(np.argmax(pts[:, axis])))
    # Cap vertex count so face count stays well below max_faces (Euler: F <= 2V - 4)
    max_verts = max(8, min(len(support_idx), (max_faces + 4) // 2))
    cand = np.unique(np.round(pts[sorted(support_idx)], 4), axis=0)
    if cand.shape[0] > max_verts:
        step = cand.shape[0] / max_verts
        cand = cand[[int(i * step) for i in range(max_verts)]]
    if cand.shape[0] < 4:
        return None

    # Build initial non-degenerate tetrahedron
    p0_i = 0
    d1 = np.linalg.norm(cand - cand[p0_i], axis=-1)
    p1_i = int(np.argmax(d1))
    if d1[p1_i] < 1e-4:
        return None
    line_dir = cand[p1_i] - cand[p0_i]
    line_dir /= np.linalg.norm(line_dir)
    diff = cand - cand[p0_i]
    perp = diff - np.outer(diff @ line_dir, line_dir)
    d2 = np.linalg.norm(perp, axis=-1)
    p2_i = int(np.argmax(d2))
    if d2[p2_i] < 1e-4:
        return None
    plane_n = np.cross(cand[p1_i] - cand[p0_i], cand[p2_i] - cand[p0_i])
    plane_n_len = float(np.linalg.norm(plane_n))
    if plane_n_len < 1e-8:
        return None
    plane_n /= plane_n_len
    d3 = np.abs((cand - cand[p0_i]) @ plane_n)
    p3_i = int(np.argmax(d3))
    if d3[p3_i] < 1e-4:
        return None

    tet = [p0_i, p1_i, p2_i, p3_i]
    center = cand[tet].mean(axis=0)

    def _oriented_face(a: int, b: int, c: int) -> tuple[int, int, int]:
        n = np.cross(cand[b] - cand[a], cand[c] - cand[a])
        if float(np.dot(n, cand[a] - center)) < 0.0:
            return (a, c, b)
        return (a, b, c)

    faces: list[tuple[int, int, int]] = [
        _oriented_face(p0_i, p1_i, p2_i),
        _oriented_face(p0_i, p1_i, p3_i),
        _oriented_face(p0_i, p2_i, p3_i),
        _oriented_face(p1_i, p2_i, p3_i),
    ]

    used_set = set(tet)
    for vi in range(cand.shape[0]):
        if vi in used_set:
            continue
        p = cand[vi]
        visible: list[int] = []
        for fi, (a, b, c) in enumerate(faces):
            n = np.cross(cand[b] - cand[a], cand[c] - cand[a])
            nlen = float(np.linalg.norm(n))
            if nlen <= 1e-12:
                continue
            if float(np.dot(p - cand[a], n / nlen)) > 1e-6:
                visible.append(fi)
        if not visible:
            continue
        vis_set = set(visible)
        directed_edges: set[tuple[int, int]] = set()
        for fi in visible:
            a, b, c = faces[fi]
            directed_edges.add((a, b))
            directed_edges.add((b, c))
            directed_edges.add((c, a))
        horizon = [(u, v) for (u, v) in directed_edges if (v, u) not in directed_edges]
        faces = [f for fi, f in enumerate(faces) if fi not in vis_set]
        for u, v in horizon:
            faces.append(_oriented_face(u, v, vi))
        if len(faces) > max_faces:
            return None

    if len(faces) < 4:
        return None
    tri_arr = np.asarray(faces, dtype=np.int32)
    used_verts, compact_inv = np.unique(tri_arr.ravel(), return_inverse=True)
    final_pos = cand[used_verts]
    final_idx = compact_inv.reshape((-1, 3)).astype(np.int32)
    norms = _recompute_triangle_normals(final_pos, final_idx)
    uvs = np.zeros((final_pos.shape[0], 2), dtype=np.float64)
    return MeshSubPartIR(
        name="Colmesh-1",
        material_name="colmesh",
        positions=final_pos,
        normals=norms,
        uvs=uvs,
        indices=final_idx,
        is_collision=True,
    )


def build_collision_proxy(
    ir: ExternalAssetIR,
    *,
    mode: str = "proxy_hull",
    max_triangles: int = 256,
    ac_collider_prefix: str = "1WALL_",
) -> CollisionProxyIR:
    """Build a lightweight watertight ``Colmesh-1`` proxy for BeamNG & AC."""
    mode_norm = (mode or "proxy_hull").strip().lower()
    if mode_norm == "none":
        proxy = CollisionProxyIR(mode="none", submeshes=[], ac_collider_prefix=ac_collider_prefix)
        ir.collision_proxy = proxy
        return proxy

    if mode_norm == "colmesh_source" and ir.collision_submeshes:
        total_src = sum(s.triangle_count for s in ir.collision_submeshes)
        if total_src <= max_triangles:
            subs = [
                MeshSubPartIR(
                    name=f"Colmesh-{i + 1}",
                    material_name="colmesh",
                    positions=np.round(s.positions, 4),
                    normals=s.normals.copy(),
                    uvs=s.uvs.copy(),
                    indices=s.indices.copy(),
                    is_collision=True,
                )
                for i, s in enumerate(ir.collision_submeshes)
            ]
            proxy = CollisionProxyIR(
                mode="colmesh_source",
                submeshes=subs,
                ac_collider_prefix=ac_collider_prefix,
            )
            ir.collision_proxy = proxy
            return proxy
        # Too dense in source -> fall through to quantized proxy_hull
        mode_norm = "proxy_hull"

    pts = ir.all_visual_positions()
    if pts.shape[0] == 0:
        proxy = CollisionProxyIR(mode=mode_norm, submeshes=[], ac_collider_prefix=ac_collider_prefix)
        ir.collision_proxy = proxy
        return proxy

    # 0.1 mm float32-safe quantization (ccd2beam M2 invariant)
    q_pts = np.round(pts * 10000.0) / 10000.0
    lo = q_pts.min(axis=0)
    hi = q_pts.max(axis=0)

    if mode_norm == "proxy_boxes":
        max_boxes = max(1, min(6, max_triangles // 12))
        span = hi - lo
        # Split along dominant XY axis into occupied sub-boxes when asset is large
        boxes: list[MeshSubPartIR] = []
        if max_boxes >= 2 and (span[0] > 18.0 or span[1] > 18.0):
            axis = 0 if span[0] >= span[1] else 1
            n_bins = min(max_boxes, 4)
            edges = np.linspace(lo[axis], hi[axis], n_bins + 1)
            for bi in range(n_bins):
                if bi < n_bins - 1:
                    mask = (q_pts[:, axis] >= edges[bi]) & (q_pts[:, axis] < edges[bi + 1])
                else:
                    mask = (q_pts[:, axis] >= edges[bi]) & (q_pts[:, axis] <= edges[bi + 1])
                sub_pts = q_pts[mask]
                if sub_pts.shape[0] < 3:
                    continue
                slo = sub_pts.min(axis=0)
                shi = sub_pts.max(axis=0)
                boxes.append(
                    _make_box_submesh(
                        (float(slo[0]), float(slo[1]), float(slo[2])),
                        (float(shi[0]), float(shi[1]), float(shi[2])),
                        name=f"Colmesh-box-{len(boxes) + 1}",
                        material_name="colmesh",
                        is_collision=True,
                    )
                )
        if not boxes:
            boxes.append(
                _make_box_submesh(
                    (float(lo[0]), float(lo[1]), float(lo[2])),
                    (float(hi[0]), float(hi[1]), float(hi[2])),
                    name="Colmesh-1",
                    material_name="colmesh",
                    is_collision=True,
                )
            )
        # Consolidate boxes into single Colmesh-1 mesh
        merged_boxes = consolidate_submeshes(boxes)
        proxy = CollisionProxyIR(
            mode="proxy_boxes",
            submeshes=merged_boxes,
            ac_collider_prefix=ac_collider_prefix,
        )
        ir.collision_proxy = proxy
        return proxy

    # Default: proxy_hull
    hull_sub = _incremental_convex_hull_3d(q_pts, max_faces=max_triangles)
    if hull_sub is None:
        hull_sub = _extruded_2d_hull_mesh(q_pts, max_hull_verts=max(4, (max_triangles - 4) // 4))
    proxy = CollisionProxyIR(
        mode="proxy_hull",
        submeshes=[hull_sub],
        ac_collider_prefix=ac_collider_prefix,
    )
    ir.collision_proxy = proxy
    return proxy


# ---------------------------------------------------------------------------
# Foundation Skirt Generator (Prevents DEM Slope Float)
# ---------------------------------------------------------------------------


def add_foundation_skirt(
    ir: ExternalAssetIR,
    skirt_depth_m: float,
    *,
    material_name: str | None = None,
) -> MeshSubPartIR | None:
    """Generate a downward foundation plinth around the asset's base footprint.

    Prevents imported meshes sitting near ``z = 0`` from floating on 4 m DEM
    hillsides. Returns the added skirt submesh or ``None`` if unnecessary.
    """
    if skirt_depth_m <= 0.05 or not ir.submeshes:
        return None
    pts = ir.all_visual_positions()
    if pts.shape[0] < 3:
        return None
    z_min = float(pts[:, 2].min())
    z_max = float(pts[:, 2].max())
    # Only anchor assets whose base sits near local ground (not elevated signs/roof props)
    base_band = pts[pts[:, 2] <= z_min + max(0.75, 0.2 * (z_max - z_min))]
    if base_band.shape[0] < 3:
        base_band = pts
    hull_xy = convex_hull_2d(base_band[:, :2])
    if hull_xy.shape[0] < 3:
        return None

    target_mat = material_name or ir.submeshes[0].material_name
    z_top = z_min + 0.08
    z_bot = z_min - float(skirt_depth_m)

    positions: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    indices: list[tuple[int, int, int]] = []

    n = hull_xy.shape[0]
    for i in range(n):
        x0, y0 = float(hull_xy[i, 0]), float(hull_xy[i, 1])
        x1, y1 = float(hull_xy[(i + 1) % n, 0]), float(hull_xy[(i + 1) % n, 1])
        dx, dy = x1 - x0, y1 - y0
        elen = math.hypot(dx, dy)
        if elen < 1e-4:
            continue
        # Outward normal for CCW hull: (dy, -dx, 0)
        nx, ny = dy / elen, -dx / elen
        base = len(positions)
        positions.extend(
            [
                (x0, y0, z_bot),
                (x1, y1, z_bot),
                (x1, y1, z_top),
                (x0, y0, z_top),
            ]
        )
        normals.extend([(nx, ny, 0.0)] * 4)
        u_span = min(1.0, elen * 0.05)
        uvs.extend([(0.0, 0.0), (u_span, 0.0), (u_span, 0.05), (0.0, 0.05)])
        indices.append((base, base + 1, base + 2))
        indices.append((base, base + 2, base + 3))

    if not indices:
        return None
    skirt = MeshSubPartIR(
        name=f"{ir.asset_id}_skirt",
        material_name=target_mat,
        positions=np.asarray(positions, dtype=np.float64),
        normals=np.asarray(normals, dtype=np.float64),
        uvs=np.asarray(uvs, dtype=np.float64),
        indices=np.asarray(indices, dtype=np.int32),
        is_collision=False,
    )
    ir.submeshes.append(skirt)
    ir.recompute_bounds()
    return skirt


# ---------------------------------------------------------------------------
# BeamNG COLLADA 1.4.1 & main.materials.json v1.5 Writers
# ---------------------------------------------------------------------------


def _fmt_float_array(arr: NDArray[np.float64], precision: int = 7) -> str:
    flat = np.asarray(arr, dtype=np.float64).ravel()
    return " ".join(f"{v:.{precision}g}" for v in flat)


def _geometry_xml(
    geom_id: str,
    geom_name: str,
    submeshes: Sequence[MeshSubPartIR],
    *,
    include_uvs: bool = True,
) -> tuple[str, list[str]]:
    """Serialize one or more ``MeshSubPartIR`` blocks into one ``<geometry>``."""
    pos_parts = [s.positions for s in submeshes]
    norm_parts = [s.normals for s in submeshes]
    uv_parts = [s.uvs for s in submeshes]

    all_pos = np.vstack(pos_parts)
    all_norm = np.vstack(norm_parts)
    all_uv = np.vstack(uv_parts) if include_uvs else np.zeros((0, 2), dtype=np.float64)

    gid = escape(geom_id)
    gname = escape(geom_name)
    pos_text = _fmt_float_array(all_pos, precision=8)
    norm_text = _fmt_float_array(all_norm, precision=6)

    sources_xml = [
        f"""        <source id="{gid}-positions">
          <float_array id="{gid}-positions-array" count="{all_pos.shape[0] * 3}">{pos_text}</float_array>
          <technique_common>
            <accessor source="#{gid}-positions-array" count="{all_pos.shape[0]}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>""",
        f"""        <source id="{gid}-normals">
          <float_array id="{gid}-normals-array" count="{all_norm.shape[0] * 3}">{norm_text}</float_array>
          <technique_common>
            <accessor source="#{gid}-normals-array" count="{all_norm.shape[0]}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>""",
    ]
    if include_uvs:
        uv_text = _fmt_float_array(all_uv, precision=6)
        sources_xml.append(
            f"""        <source id="{gid}-map1">
          <float_array id="{gid}-map1-array" count="{all_uv.shape[0] * 2}">{uv_text}</float_array>
          <technique_common>
            <accessor source="#{gid}-map1-array" count="{all_uv.shape[0]}" stride="2">
              <param name="S" type="float"/><param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>"""
        )

    tris_xml: list[str] = []
    used_mats: list[str] = []
    v_offset = 0
    for sub in submeshes:
        idx = sub.indices.astype(np.int64) + v_offset
        v_offset += sub.vertex_count
        if include_uvs:
            p_str = " ".join(f"{i} {i} {i}" for i in idx.ravel())
            mat_attr = f' material="{escape(sub.material_name)}"'
            if sub.material_name not in used_mats:
                used_mats.append(sub.material_name)
            tris_xml.append(
                f"""        <triangles{mat_attr} count="{sub.triangle_count}">
          <input semantic="VERTEX" source="#{gid}-vertices" offset="0"/>
          <input semantic="NORMAL" source="#{gid}-normals" offset="1"/>
          <input semantic="TEXCOORD" source="#{gid}-map1" offset="2" set="0"/>
          <p>{p_str}</p>
        </triangles>"""
            )
        else:
            p_str = " ".join(f"{i} {i}" for i in idx.ravel())
            tris_xml.append(
                f"""        <triangles count="{sub.triangle_count}">
          <input semantic="VERTEX" source="#{gid}-vertices" offset="0"/>
          <input semantic="NORMAL" source="#{gid}-normals" offset="1"/>
          <p>{p_str}</p>
        </triangles>"""
            )

    xml = f"""    <geometry id="{gid}" name="{gname}">
      <mesh>
{chr(10).join(sources_xml)}
        <vertices id="{gid}-vertices">
          <input semantic="POSITION" source="#{gid}-positions"/>
        </vertices>
{chr(10).join(tris_xml)}
      </mesh>
    </geometry>"""
    return xml, used_mats


def asset_ir_to_dae_xml(
    ir: ExternalAssetIR,
    *,
    nulldetail_px: int = 4,
) -> str:
    """Serialize an :class:`ExternalAssetIR` to BeamNG COLLADA 1.4.1 XML.

    Follows verified BeamNG Torque3D conventions:
    - ``Z_UP``, ``<unit name="meter" meter="1"/>``
    - No ``size`` attribute on ``<accessor>``
    - ``CHANNEL1`` texcoord binding via ``<bind_vertex_input>``
    - ``base00/start01/detail_<id>_<px>`` LOD hierarchy
    - ``base00/start01/Colmesh-1`` + ``base00/collision-1`` marker node
    - ``base00/nulldetail<px>`` culling node
    """
    tiers = ir.lods if ir.lods else [LODTierIR(name="lod0", detail_px=120, submeshes=ir.submeshes)]
    tiers = [t for t in tiers if t.submeshes]
    if not tiers:
        raise ValueError(f"asset {ir.asset_id!r} has no visual geometry to export")

    geoms_xml: list[str] = []
    start01_children: list[str] = []
    all_mats: dict[str, MaterialIR] = dict(ir.materials)

    for tier in tiers:
        node_name = f"detail_{ir.asset_id}_{tier.detail_px}"
        geom_id = f"{node_name}-mesh"
        g_xml, mats = _geometry_xml(geom_id, node_name, tier.submeshes, include_uvs=True)
        geoms_xml.append(g_xml)
        for m in mats:
            all_mats.setdefault(m, MaterialIR(name=m))

        bind_lines = "\n".join(
            f"""                <instance_material symbol="{escape(m)}" target="#{escape(m)}">
                  <bind_vertex_input semantic="{BEAMNG_TEXCOORD_CHANNEL}" input_semantic="TEXCOORD" input_set="0"/>
                </instance_material>"""
            for m in mats
        )
        start01_children.append(
            f"""          <node id="{escape(node_name)}" name="{escape(node_name)}" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{escape(geom_id)}" name="{escape(node_name)}">
              <bind_material>
                <technique_common>
{bind_lines}
                </technique_common>
              </bind_material>
            </instance_geometry>
          </node>"""
        )

    collision_marker_xml = ""
    if ir.collision_proxy is not None and ir.collision_proxy.submeshes:
        col_subs = ir.collision_proxy.submeshes
        col_geom_id = f"{ir.asset_id}-colmesh"
        col_xml, _ = _geometry_xml(col_geom_id, "Colmesh-1", col_subs, include_uvs=False)
        geoms_xml.append(col_xml)
        start01_children.append(
            f"""          <node id="Colmesh-1" name="Colmesh-1" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{escape(col_geom_id)}" name="Colmesh-1"/>
          </node>"""
        )
        collision_marker_xml = """
        <node id="collision-1" name="collision-1" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>"""

    nulldetail_xml = ""
    if nulldetail_px > 0:
        nd_name = f"nulldetail{int(nulldetail_px)}"
        nulldetail_xml = f"""
        <node id="{nd_name}" name="{nd_name}" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>"""

    effects_xml: list[str] = []
    materials_xml: list[str] = []
    for mat_name in sorted(all_mats):
        m = all_mats[mat_name]
        r, g, b, _ = m.base_color_factor
        er, eg, eb = m.emissive_factor
        em = escape(mat_name)
        effects_xml.append(
            f"""    <effect id="{em}-effect">
      <profile_COMMON>
        <technique sid="common">
          <lambert>
            <emission>
              <color sid="emission">{er:.4f} {eg:.4f} {eb:.4f} 1</color>
            </emission>
            <diffuse>
              <color sid="diffuse">{r:.4f} {g:.4f} {b:.4f} 1</color>
            </diffuse>
            <index_of_refraction>
              <float sid="ior">1</float>
            </index_of_refraction>
          </lambert>
        </technique>
      </profile_COMMON>
    </effect>"""
        )
        materials_xml.append(
            f"""    <material id="{em}" name="{em}">
      <instance_effect url="#{em}-effect"/>
    </material>"""
        )

    return f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <asset>
    <contributor>
      <author>ivanovo2beam</author>
      <authoring_tool>ivanovo2beam external asset pipeline</authoring_tool>
    </contributor>
    <created>{FIXED_COLLADA_TIMESTAMP}</created>
    <modified>{FIXED_COLLADA_TIMESTAMP}</modified>
    <unit name="meter" meter="1"/>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_effects>
{chr(10).join(effects_xml)}
  </library_effects>
  <library_images/>
  <library_materials>
{chr(10).join(materials_xml)}
  </library_materials>
  <library_geometries>
{chr(10).join(geoms_xml)}
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="base00" name="base00" type="NODE">
        <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        <node id="start01" name="start01" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
{chr(10).join(start01_children)}
        </node>{collision_marker_xml}{nulldetail_xml}
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene>
    <instance_visual_scene url="#Scene"/>
  </scene>
</COLLADA>
"""


def write_asset_dae(
    ir: ExternalAssetIR,
    out_path: Path,
    *,
    nulldetail_px: int = 4,
) -> int:
    """Write BeamNG COLLADA 1.4.1 ``.dae`` file and return bytes written."""
    xml_text = asset_ir_to_dae_xml(ir, nulldetail_px=nulldetail_px)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(xml_text, encoding="utf-8")
    return len(xml_text.encode("utf-8"))


# ---------------------------------------------------------------------------
# Future Assetto Corsa (FBX / KN5) IR Adapter
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AssettoCorsaExportSpec:
    """Simulator-neutral -> Assetto Corsa (Y-up, rebased) export descriptor."""

    asset_id: str
    origin_xy: tuple[float, float]
    visual_nodes: list[dict[str, Any]]
    collider_nodes: list[dict[str, Any]]
    materials: list[dict[str, Any]]


def build_ac_export_spec(
    ir: ExternalAssetIR,
    *,
    ac_origin_xy: tuple[float, float] = (0.0, 0.0),
    world_xy: tuple[float, float] = (0.0, 0.0),
    world_z: float = 0.0,
    yaw_rad: float = 0.0,
    ac_shader_override: str | None = None,
) -> AssettoCorsaExportSpec:
    """Project canonical Z-up :class:`ExternalAssetIR` to AC Y-up sector space.

    Applies float32-safe sector origin rebasing ``(x - ox, z, -(y - oy))`` and
    formats collision meshes with AC's ``1WALL_`` prefix and ``ksPerPixel*``
    material definitions.
    """
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)

    def _to_ac_world(pts_local: NDArray[np.float64]) -> NDArray[np.float64]:
        wx = pts_local[:, 0] * c - pts_local[:, 1] * s + world_xy[0]
        wy = pts_local[:, 0] * s + pts_local[:, 1] * c + world_xy[1]
        wz = pts_local[:, 2] + world_z
        return transform_positions_z_up_to_y_up(
            np.column_stack((wx, wy, wz)),
            origin_xy=ac_origin_xy,
        )

    tiers = ir.lods if ir.lods else [LODTierIR(name="lod0", detail_px=120, submeshes=ir.submeshes)]
    visual_subs = tiers[0].submeshes if tiers else ir.submeshes
    visual_nodes = [
        {
            "node_name": f"{ir.asset_id}_{i}",
            "material": sub.material_name,
            "positions_yup": _to_ac_world(sub.positions),
            "indices": sub.indices.copy(),
            "is_renderable": True,
        }
        for i, sub in enumerate(visual_subs)
    ]

    collider_nodes: list[dict[str, Any]] = []
    if ir.collision_proxy is not None and ir.collision_proxy.submeshes:
        prefix = ir.collision_proxy.ac_collider_prefix or "1WALL_"
        for i, csub in enumerate(ir.collision_proxy.submeshes):
            collider_nodes.append(
                {
                    "node_name": f"{prefix}{ir.asset_id}_{i}",
                    "positions_yup": _to_ac_world(csub.positions),
                    "indices": csub.indices.copy(),
                    "is_renderable": False,
                }
            )

    ac_mats: list[dict[str, Any]] = []
    for name, mat in sorted(ir.materials.items()):
        shader = ac_shader_override or mat.ac_shader
        if mat.normal_path and shader == "ksPerPixel":
            shader = "ksPerPixelNM"
        elif mat.alpha_test and shader == "ksPerPixel":
            shader = "ksPerPixelAT"
        ac_mats.append(
            {
                "name": name,
                "shader": shader,
                "txDiffuse": mat.albedo_path.name if mat.albedo_path else "",
                "txNormal": mat.normal_path.name if mat.normal_path else "",
                "txEmissive": mat.lit_emissive_path.name if mat.lit_emissive_path else "",
                "double_sided": mat.double_sided,
            }
        )

    return AssettoCorsaExportSpec(
        asset_id=ir.asset_id,
        origin_xy=ac_origin_xy,
        visual_nodes=visual_nodes,
        collider_nodes=collider_nodes,
        materials=ac_mats,
    )
