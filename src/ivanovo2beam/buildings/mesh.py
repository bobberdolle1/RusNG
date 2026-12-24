"""Generate building geometry and write it as COLLADA.

BeamNG 0.39 loads plain ``.dae`` files directly. This module builds clean,
watertight building meshes with multi-material support, slope skirts for hillsides,
courtyard hole cutouts, and texture coordinates (UVs) suitable for native PBR materials.

Geometry:
- MeshBuilder manages vertices, normals, and texture coordinates with spatial indexing;
- Extrusion supports exterior rings, inner courtyard holes, and multi-height parts;
- Downhill slope skirts extend foundation walls downwards (min -3.0m) to prevent
  buildings from floating on slopes (such as Plyos bluffs or Uvod riverbanks);
- Texture UVs are mapped in real-world metres for seamless tileable brick, concrete,
  and wood textures;
- COLLADA 1.4.1 export supports multiple materials per mesh geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

import numpy as np
from shapely import constrained_delaunay_triangles
from shapely.geometry import Point, Polygon, box

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from ivanovo2beam.buildings.grammar import BuildingGrammar

try:
    from ivanovo2beam.buildings import materials as _bld_materials
except ImportError:  # pragma: no cover - standalone worktree fallback
    _bld_materials = None

#: Fallback tile widths/heights (metres) matching materials.py contract.
_FALLBACK_TILE_SIZES: dict[str, tuple[float, float]] = {
    "bld_brick_industrial": (2.4, 2.0),
    "bld_brick_khrushchevka": (2.4, 2.0),
    "bld_brick_residential": (2.4, 2.0),
    "bld_concrete_panel": (3.2, 2.8),
    "bld_plaster_civic": (4.0, 3.0),
    "bld_church_plaster": (4.0, 4.0),
    "bld_wood_wall": (3.2, 2.4),
    "bld_wood_sage": (3.2, 2.4),
    "bld_wood_ochre": (3.2, 2.4),
    "bld_wood_blue": (3.2, 2.4),
    "bld_wood_shed": (3.2, 2.4),
    "bld_plinth_stone": (3.2, 2.0),
    "bld_courtyard_pad": (4.0, 4.0),
    "bld_roof_tar": (4.0, 4.0),
    "bld_roof_slate": (2.2, 2.2),
    "bld_roof_metal": (2.0, 2.0),
    "bld_roof_metal_green": (2.0, 2.0),
    "bld_roof_metal_red": (2.0, 2.0),
    "bld_roof_metal_blue": (2.0, 2.0),
    "bld_roof_graphite": (2.0, 2.0),
    "bld_roof_terracotta": (2.2, 2.2),
}


def _build_fallback_atlas() -> dict[str, tuple[float, float, float, float, bool]]:
    """Return ``key -> (u0, v0, u1, v1, wrap_u)`` matching materials.py 2048x2048 OpenGL V layout."""
    pad = 4.0 / 2048.0
    out: dict[str, tuple[float, float, float, float, bool]] = {}

    # bld_atlas_facade: 4x4 grid (row 0 = top v 0.75..1.0, row 3 = bottom v 0.0..0.25)
    grid_rows = [
        ("win_apt_white_2pane", "win_apt_wood_3pane", "win_stairwell", "win_industrial_arch"),
        ("win_izba_nalichnik_white", "win_izba_nalichnik_blue", "win_izba_nalichnik_wood", "win_shop_storefront"),
        ("door_apt_entrance", "door_house_wood", "door_garage_metal", "balcony_panel_concrete"),
    ]
    for r_idx, names in enumerate(grid_rows):
        v1 = 1.0 - r_idx * 0.25 - pad
        v0 = 1.0 - (r_idx + 1) * 0.25 + pad
        for c_idx, key in enumerate(names):
            u0 = c_idx * 0.25 + pad
            u1 = (c_idx + 1) * 0.25 - pad
            out[key] = (u0, v0, u1, v1, False)

    # Row 3 top half: 4 seamless-U horizontal trim strips inside v 0.125..0.25 (64 px each)
    pad_trim = 2.0 / 2048.0
    trims = ("trim_nalichnik_eaves", "trim_concrete_cornice", "trim_metal_canopy", "trim_porch_steps")
    for s_idx, key in enumerate(trims):
        v1 = 0.25 - s_idx * 0.03125 - pad_trim
        v0 = 0.25 - (s_idx + 1) * 0.03125 + pad_trim
        out[key] = (0.0, v0, 1.0, v1, True)

    # Row 3 bottom half: 8 Cyrillic shop fascia signboards (4 cols x 2 rows inside v 0.0..0.125)
    shop_signs = (
        ("sign_shop_produkty", "sign_shop_apteka", "sign_shop_avtozapchasti", "sign_shop_pekarnya"),
        ("sign_shop_kafe", "sign_shop_khoztovary", "sign_shop_parikmakherskaya", "sign_shop_odezhda"),
    )
    for sr_idx, row_keys in enumerate(shop_signs):
        v1 = 0.125 - sr_idx * 0.0625 - pad
        v0 = 0.125 - (sr_idx + 1) * 0.0625 + pad
        for c_idx, key in enumerate(row_keys):
            u0 = c_idx * 0.25 + pad
            u1 = (c_idx + 1) * 0.25 - pad
            out[key] = (u0, v0, u1, v1, False)

    # bld_atlas_strips: 16 seamless-U 1-storey bands top-to-bottom
    strips = (
        "strip_khrushchevka_brick",
        "strip_khrushchevka_silicate",
        "strip_stalinka_ochre",
        "strip_brezhnevka_panel",
        "strip_brezhnevka_cream",
        "strip_plaster_sage",
        "strip_plaster_terracotta",
        "strip_industrial_brick",
        "strip_civic_plaster",
        "strip_commercial_shop",
        "strip_commercial_shop_brick",
        "strip_izba_wood_white",
        "strip_izba_painted_sage",
        "strip_izba_painted_blue",
        "strip_izba_painted_ochre",
        "strip_izba_brick_cottage",
    )
    n_strips = len(strips)
    for idx, key in enumerate(strips):
        v1 = 1.0 - idx / n_strips - pad_trim
        v0 = 1.0 - (idx + 1) / n_strips + pad_trim
        out[key] = (0.0, v0, 1.0, v1, True)

    # bld_atlas_fence: 11 seamless-U Russian fence/gate bands top-to-bottom
    fences = (
        "fence_wood_picket",
        "fence_wood_picket_painted",
        "fence_wood_solid",
        "fence_profnastil_green",
        "fence_profnastil_red",
        "fence_profnastil_galv",
        "fence_concrete_po2",
        "fence_gate_wood_metal",
        "fence_wrought_picket",
        "fence_yard_railing",
        "fence_hedge",
    )
    n_fences = len(fences)
    pad_fence = 3.0 / 2048.0
    for idx, key in enumerate(fences):
        v1 = 1.0 - idx / n_fences - pad_fence
        v0 = 1.0 - (idx + 1) / n_fences + pad_fence
        out[key] = (0.0, v0, 1.0, v1, True)

    return out


_FALLBACK_ATLAS = _build_fallback_atlas()


def map_atlas_uv_safe(region_key: str, u: float, v: float) -> tuple[float, float]:
    """Map local ``(u, v)`` into the shared atlas region, delegating to ``materials.py`` when present."""
    if _bld_materials is not None and hasattr(_bld_materials, "map_atlas_uv"):
        return _bld_materials.map_atlas_uv(region_key, u, v)
    reg = _FALLBACK_ATLAS.get(region_key)
    if reg is None:
        return (u, v)
    u0, v0, u1, v1, wrap_u = reg
    vv = max(0.0, min(1.0, v))
    mapped_v = v0 + vv * (v1 - v0)
    if wrap_u:
        return (u, mapped_v)
    uu = max(0.0, min(1.0, u))
    return (u0 + uu * (u1 - u0), mapped_v)


def material_tile_size(material_key: str) -> tuple[float, float]:
    """Return ``(tile_width_m, tile_height_m)`` for a free-tiling wall/roof material."""
    if _bld_materials is not None:
        pbr_cat = getattr(_bld_materials, "PBR_ARCH_MATERIALS", None)
        if pbr_cat is not None and material_key in pbr_cat:
            pspec = pbr_cat[material_key]
            return (float(pspec.tile_width_m), float(pspec.tile_height_m))
        catalog = getattr(_bld_materials, "ALL_BUILDING_MATERIALS", None) or getattr(
            _bld_materials, "BUILDING_MATERIALS", None
        )
        if catalog is not None:
            spec = catalog.get(material_key)
            if spec is not None:
                tw = float(getattr(spec, "tile_width_m", 3.2) if not isinstance(spec, dict) else spec.get("tile_width_m", 3.2))
                th = float(getattr(spec, "tile_height_m", 2.4) if not isinstance(spec, dict) else spec.get("tile_height_m", 2.4))
                return (tw, th)
    return _FALLBACK_TILE_SIZES.get(material_key, (3.2, 2.4))


def _glass_uv_quad(cell_idx: int) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return OpenGL-convention quad UVs for cell ``cell_idx`` in ``bld_glass_interiors``."""
    if _bld_materials is not None and hasattr(_bld_materials, "glass_interior_uv_rect"):
        u0, v0, u1, v1 = _bld_materials.glass_interior_uv_rect(cell_idx)
    else:
        idx = int(cell_idx) % 16
        c, r = idx % 4, idx // 4
        u0, u1 = c * 0.25 + 0.012, (c + 1) * 0.25 - 0.012
        v1, v0 = 1.0 - r * 0.25 - 0.012, 1.0 - (r + 1) * 0.25 + 0.012
    return ((u0, v0), (u1, v0), (u1, v1), (u0, v1))


def _plaque_uv_quad(cell_idx: int) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return OpenGL-convention quad UVs for plaque ``cell_idx`` in ``bld_plaque_atlas``."""
    if _bld_materials is not None and hasattr(_bld_materials, "plaque_atlas_uv_rect"):
        u0, v0, u1, v1 = _bld_materials.plaque_atlas_uv_rect(cell_idx)
    else:
        idx = int(cell_idx) % 16
        c, r = idx % 2, idx // 2
        u0, u1 = c * 0.5 + 0.008, (c + 1) * 0.5 - 0.008
        v1, v0 = 1.0 - r * 0.125 - 0.006, 1.0 - (r + 1) * 0.125 + 0.006
    return ((u0, v0), (u1, v0), (u1, v1), (u0, v1))


def _shop_sign_v2_uv_quad(cell_idx: int) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return OpenGL-convention quad UVs for sign ``cell_idx`` in ``bld_shop_signs_v2``."""
    if _bld_materials is not None and hasattr(_bld_materials, "shop_sign_v2_uv_rect"):
        u0, v0, u1, v1 = _bld_materials.shop_sign_v2_uv_rect(cell_idx)
    else:
        idx = int(cell_idx) % 16
        c, r = idx % 2, idx // 2
        u0, u1 = c * 0.5 + 0.006, (c + 1) * 0.5 - 0.006
        v1, v0 = 1.0 - r * 0.125 - 0.006, 1.0 - (r + 1) * 0.125 + 0.006
    return ((u0, v0), (u1, v0), (u1, v1), (u0, v1))

#: Fixed timestamp written into every generated DAE, so output is reproducible.
_FIXED_TIMESTAMP = "2026-01-01T00:00:00"

#: Roof pitch as a fraction of half the building depth.
_ROOF_PITCH = 0.30

#: Bounds on generated roof height, in metres.
_MIN_ROOF_M = 0.8
_MAX_ROOF_M = 4.5

_ROOF_ALIASES: dict[str, str] = {
    "flat": "flat",
    "flat_roof": "flat",
    "hip": "hip",
    "hipped": "hip",
    "pyramidal": "hip",
    "half-hipped": "hip",
    "skillion": "skillion",
    "lean_to": "skillion",
    "gable": "gable",
    "gabled": "gable",
    "pitched": "gable",
    "gambrel": "gable",
    "mansard": "gable",
    "hipped-and-gabled": "gable",
    "saltbox": "gable",
    "round": "gable",
}


def normalize_roof_shape(roof: str | None, fallback: str = "gable") -> str:
    """Normalise an OSM ``roof:shape`` tag into ``flat``, ``hip``, ``skillion``, or ``gable``."""
    key = (roof or fallback).strip().lower()
    return _ROOF_ALIASES.get(key, _ROOF_ALIASES.get(fallback.strip().lower(), "gable"))


@dataclass(slots=True)
class Mesh:
    """A flat-shaded triangle mesh with per-corner normals and UVs.

    Attributes:
        positions: Unique vertex positions.
        normals: Unique normal vectors.
        triangles: Triangles with ``(position_index, normal_index)`` pairs.
        uvs: Unique UV texture coordinates.
        triangle_uvs: Per-triangle UV indices ``(uv0, uv1, uv2)``.
        triangle_materials: Per-triangle material identifiers.
    """

    positions: list[tuple[float, float, float]] = field(default_factory=list)
    normals: list[tuple[float, float, float]] = field(default_factory=list)
    triangles: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = field(
        default_factory=list
    )
    uvs: list[tuple[float, float]] = field(default_factory=list)
    triangle_uvs: list[tuple[int, int, int]] = field(default_factory=list)
    triangle_materials: list[str] = field(default_factory=list)

    _position_index: dict[tuple[float, float, float], int] = field(
        default_factory=dict, repr=False, compare=False
    )
    _normal_index: dict[tuple[float, float, float], int] = field(
        default_factory=dict, repr=False, compare=False
    )
    _uv_index: dict[tuple[float, float], int] = field(
        default_factory=dict, repr=False, compare=False
    )

    def add_triangle(
        self,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        c: tuple[float, float, float],
        normal: tuple[float, float, float] | None = None,
        uv0: tuple[float, float] = (0.0, 0.0),
        uv1: tuple[float, float] = (1.0, 0.0),
        uv2: tuple[float, float] = (0.0, 1.0),
        material: str = "default",
    ) -> None:
        """Append a triangle, computing its normal if not provided."""
        rounded = tuple(_round3(p) for p in (a, b, c))
        if len(set(rounded)) < 3:
            return
        fn = normal if normal is not None else _face_normal(*rounded)
        if fn is None:
            return
        vi0 = self._vertex(rounded[0])
        vi1 = self._vertex(rounded[1])
        vi2 = self._vertex(rounded[2])
        ni = self._normal(fn)
        uvi0 = self._uv(uv0)
        uvi1 = self._uv(uv1)
        uvi2 = self._uv(uv2)

        self.triangles.append(((vi0, ni), (vi1, ni), (vi2, ni)))
        self.triangle_uvs.append((uvi0, uvi1, uvi2))
        self.triangle_materials.append(material)

    def add_triangle_smooth(
        self,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        c: tuple[float, float, float],
        n0: tuple[float, float, float],
        n1: tuple[float, float, float],
        n2: tuple[float, float, float],
        uv0: tuple[float, float] = (0.0, 0.0),
        uv1: tuple[float, float] = (1.0, 0.0),
        uv2: tuple[float, float] = (0.0, 1.0),
        material: str = "default",
    ) -> None:
        """Append a triangle with per-vertex smooth normals for curved surfaces."""
        rounded = tuple(_round3(p) for p in (a, b, c))
        if len(set(rounded)) < 3:
            return
        vi0 = self._vertex(rounded[0])
        vi1 = self._vertex(rounded[1])
        vi2 = self._vertex(rounded[2])
        ni0 = self._normal(n0)
        ni1 = self._normal(n1)
        ni2 = self._normal(n2)
        uvi0 = self._uv(uv0)
        uvi1 = self._uv(uv1)
        uvi2 = self._uv(uv2)
        self.triangles.append(((vi0, ni0), (vi1, ni1), (vi2, ni2)))
        self.triangle_uvs.append((uvi0, uvi1, uvi2))
        self.triangle_materials.append(material)

    def _vertex(self, position: tuple[float, float, float]) -> int:
        key = (round(position[0], 4), round(position[1], 4), round(position[2], 4))
        index = self._position_index.get(key)
        if index is None:
            index = len(self.positions)
            self._position_index[key] = index
            self.positions.append(key)
        return index

    def _normal(self, normal: tuple[float, float, float]) -> int:
        key = (round(normal[0], 5), round(normal[1], 5), round(normal[2], 5))
        index = self._normal_index.get(key)
        if index is None:
            index = len(self.normals)
            self._normal_index[key] = index
            self.normals.append(key)
        return index

    def _uv(self, uv: tuple[float, float]) -> int:
        key = (round(uv[0], 5), round(uv[1], 5))
        index = self._uv_index.get(key)
        if index is None:
            index = len(self.uvs)
            self._uv_index[key] = index
            self.uvs.append(key)
        return index

    @property
    def triangle_count(self) -> int:
        """Number of triangles in the mesh."""
        return len(self.triangles)

    def bounds_z(self) -> tuple[float, float]:
        """Return ``(min_z, max_z)`` over all vertices."""
        if not self.positions:
            return (0.0, 0.0)
        zs = [p[2] for p in self.positions]
        return (min(zs), max(zs))

    def unique_materials(self) -> list[str]:
        """Return distinct material keys in insertion order."""
        seen: set[str] = set()
        out: list[str] = []
        for mat in self.triangle_materials:
            if mat not in seen:
                seen.add(mat)
                out.append(mat)
        return out or ["default"]


def _round3(p: tuple[float, float, float]) -> tuple[float, float, float]:
    """Round a position the way the mesh stores it."""
    return (round(p[0], 4), round(p[1], 4), round(p[2], 4))


def _centre(values: NDArray[np.float64]) -> float:
    """Return the midpoint of a coordinate range."""
    return float((values.min() + values.max()) / 2.0)


def _face_normal(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> tuple[float, float, float] | None:
    """Return the unit normal of a triangle, or None if degenerate."""
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length < 1e-12:
        return None
    return (nx / length, ny / length, nz / length)


def roof_height_for(ring: NDArray[np.float64], klass_roof: str) -> float:
    """Return a plausible roof height for a footprint."""
    roof = normalize_roof_shape(klass_roof)
    if roof == "flat":
        return 0.0
    xs = ring[:, 0]
    ys = ring[:, 1]
    depth = min(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
    height = float(np.clip(depth * _ROOF_PITCH, _MIN_ROOF_M, _MAX_ROOF_M))
    return min(height, 2.2) if roof == "skillion" else height


class MeshBuilder:
    """Clean, robust mesh generator incorporating BeamNG.WorldForge principles.

    Manages spatial vertex deduplication, outward normal computation,
    wrapped wall UVs, top-down roof UVs, and multi-material groups.
    """

    def __init__(self) -> None:
        self.mesh = Mesh()

    def add_quad(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        p3: tuple[float, float, float],
        *,
        normal: tuple[float, float, float] | None = None,
        uvs: tuple[
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
        ] | None = None,
        material: str = "default",
    ) -> None:
        """Add a quad made of two triangles (p0, p1, p2) and (p0, p2, p3)."""
        if uvs is None:
            uv0, uv1, uv2, uv3 = (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)
        else:
            uv0, uv1, uv2, uv3 = uvs

        self.mesh.add_triangle(p0, p1, p2, normal=normal, uv0=uv0, uv1=uv1, uv2=uv2, material=material)
        self.mesh.add_triangle(p0, p2, p3, normal=normal, uv0=uv0, uv1=uv2, uv2=uv3, material=material)

    def add_wall_strip(
        self,
        ring: NDArray[np.float64],
        base_zs: Sequence[float],
        top_zs: Sequence[float],
        *,
        material: str = "wall",
        is_inner: bool = False,
        tile_width_m: float = 3.2,
        tile_height_m: float = 3.0,
    ) -> None:
        """Add vertical wall quads around a closed ring.

        Args:
            ring: Closed ``(n, 2)`` ring.
            base_zs: Base Z for each vertex.
            top_zs: Top Z for each vertex.
            material: Material key.
            is_inner: True if this is an inner courtyard ring.
            tile_width_m: Horizontal texture repeat size in metres.
            tile_height_m: Vertical texture repeat size in metres.
        """
        n = ring.shape[0] - 1
        s = 0.0
        min_base = min(base_zs)
        for i in range(n):
            x0, y0 = float(ring[i, 0]), float(ring[i, 1])
            x1, y1 = float(ring[i + 1, 0]), float(ring[i + 1, 1])
            edge_len = math.hypot(x1 - x0, y1 - y0)
            if edge_len < 1e-6:
                continue

            z_bot0 = float(base_zs[i])
            z_bot1 = float(base_zs[i + 1])
            z_top0 = float(top_zs[i])
            z_top1 = float(top_zs[i + 1])

            s0 = s
            s1 = s + edge_len
            s = s1

            u0 = s0 / tile_width_m
            u1 = s1 / tile_width_m
            v_bot0 = (z_bot0 - min_base) / tile_height_m
            v_bot1 = (z_bot1 - min_base) / tile_height_m
            v_top0 = (z_top0 - min_base) / tile_height_m
            v_top1 = (z_top1 - min_base) / tile_height_m

            p_bot0 = (x0, y0, z_bot0)
            p_bot1 = (x1, y1, z_bot1)
            p_top0 = (x0, y0, z_top0)
            p_top1 = (x1, y1, z_top1)

            if not is_inner:
                # CCW winding: outward wall normal
                self.add_quad(
                    p_bot0,
                    p_bot1,
                    p_top1,
                    p_top0,
                    uvs=((u0, v_bot0), (u1, v_bot1), (u1, v_top1), (u0, v_top0)),
                    material=material,
                )
            else:
                # CW winding for courtyard: inward facing wall normal
                self.add_quad(
                    p_bot1,
                    p_bot0,
                    p_top0,
                    p_top1,
                    uvs=((u1, v_bot1), (u0, v_bot0), (u0, v_top0), (u1, v_top1)),
                    material=material,
                )

    def add_roof_triangles(
        self,
        polygon: Polygon,
        lift_fn: Callable[[float, float], float],
        *,
        material: str = "roof",
        up: bool = True,
        tile_size_m: float = 4.0,
    ) -> None:
        """Triangulate a polygon (supporting holes) and emit oriented roof triangles."""
        if polygon.is_empty or polygon.area <= 0:
            return
        collection = constrained_delaunay_triangles(polygon)
        sub_polys = _iter_polygons(collection)
        for tri in sub_polys:
            # Only keep triangles inside the polygon (excluding courtyard holes!)
            if not polygon.contains(tri.representative_point()):
                continue
            coords = list(tri.exterior.coords)[:3]
            pts = [(float(p[0]), float(p[1])) for p in coords]
            area2 = (
                (pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1])
                - (pts[2][0] - pts[0][0]) * (pts[1][1] - pts[0][1])
            )
            if abs(area2) < 1e-9:
                continue
            order = pts if (area2 > 0) == up else pts[::-1]
            p0 = (order[0][0], order[0][1], lift_fn(*order[0]))
            p1 = (order[1][0], order[1][1], lift_fn(*order[1]))
            p2 = (order[2][0], order[2][1], lift_fn(*order[2]))
            uv0 = (order[0][0] / tile_size_m, order[0][1] / tile_size_m)
            uv1 = (order[1][0] / tile_size_m, order[1][1] / tile_size_m)
            uv2 = (order[2][0] / tile_size_m, order[2][1] / tile_size_m)
            self.mesh.add_triangle(p0, p1, p2, uv0=uv0, uv1=uv1, uv2=uv2, material=material)

    def append_mesh(
        self,
        src: Mesh,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
    ) -> None:
        """Merge ``src`` into this builder offset by ``(dx, dy, dz)`` in O(N) without rehashing."""
        if not src.triangles:
            return
        v_base = len(self.mesh.positions)
        n_base = len(self.mesh.normals)
        u_base = len(self.mesh.uvs)

        for px, py, pz in src.positions:
            self.mesh.positions.append((round(px + dx, 4), round(py + dy, 4), round(pz + dz, 4)))
        self.mesh.normals.extend(src.normals)
        self.mesh.uvs.extend(src.uvs)

        for tri in src.triangles:
            (v0, n0), (v1, n1), (v2, n2) = tri
            self.mesh.triangles.append(
                ((v0 + v_base, n0 + n_base), (v1 + v_base, n1 + n_base), (v2 + v_base, n2 + n_base))
            )
        for u0, u1, u2 in src.triangle_uvs:
            self.mesh.triangle_uvs.append((u0 + u_base, u1 + u_base, u2 + u_base))
        self.mesh.triangle_materials.extend(src.triangle_materials)

    def build(self) -> Mesh:
        """Return the completed mesh."""
        return self.mesh


def _iter_polygons(geom: object) -> list[Polygon]:
    """Extract valid non-empty Polygon parts from any Shapely geometry."""
    if isinstance(geom, Polygon):
        return [geom] if not geom.is_empty and geom.area > 1e-9 else []
    geoms = getattr(geom, "geoms", None)
    if geoms is None:
        return []
    result: list[Polygon] = []
    for sub in geoms:
        result.extend(_iter_polygons(sub))
    return result


def _principal_angle(ring: NDArray[np.float64]) -> float:
    """Return the orientation of the ring's longest edge, in radians."""
    deltas = np.diff(ring, axis=0)
    if deltas.size == 0:
        return 0.0
    lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    longest = int(np.argmax(lengths))
    return math.atan2(float(deltas[longest, 1]), float(deltas[longest, 0]))


def _split_ring_at_y(ring: NDArray[np.float64], cut_y: float) -> NDArray[np.float64]:
    """Insert vertices where any ring edge crosses ``y = cut_y``."""
    out: list[tuple[float, float]] = []
    n = ring.shape[0] - 1
    for i in range(n):
        x0, y0 = float(ring[i, 0]), float(ring[i, 1])
        x1, y1 = float(ring[i + 1, 0]), float(ring[i + 1, 1])
        out.append((x0, y0))
        if (y0 - cut_y) * (y1 - cut_y) < 0.0 and abs(y1 - y0) > 1e-12:
            t = (cut_y - y0) / (y1 - y0)
            out.append((x0 + t * (x1 - x0), cut_y))
    out.append(out[0])
    return np.asarray(out, dtype=np.float64)


def extrude_footprint(
    ring: NDArray[np.float64],
    *,
    height_m: float,
    roof: str = "gable",
    roof_height_m: float | None = None,
    holes: tuple[NDArray[np.float64], ...] = (),
    min_height_m: float = 0.0,
    skirt_depth_m: float = 0.0,
    ground_z_fn: Callable[[float, float], float] | None = None,
    wall_material: str = "wall",
    roof_material: str = "roof",
) -> Mesh:
    """Build a closed building mesh from a footprint.

    Centred on the footprint's centroid in X/Y with ground level at z = 0
    (or base offset min_height_m). Supports inner courtyard holes and downwards
    slope skirts.
    """
    if height_m <= 0:
        raise ValueError(f"height_m must be positive, got {height_m}")
    if ring.shape[0] < 4:
        raise ValueError(f"ring must be a closed polygon with >= 4 points, got {ring.shape[0]}")

    polygon = Polygon(ring, holes)
    if not polygon.is_valid or polygon.area <= 0:
        raise ValueError("ring does not describe a valid polygon")

    # Ensure exterior counter-clockwise winding
    signed_area = float(0.5 * np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1]))
    if signed_area < 0:
        ring = ring[::-1].copy()

    centre_x = _centre(ring[:, 0])
    centre_y = _centre(ring[:, 1])
    offset = np.array([centre_x, centre_y], dtype=np.float64)

    local_ring = ring - offset
    local_holes = [h - offset for h in holes]

    angle = _principal_angle(local_ring)
    cos_a, sin_a = math.cos(-angle), math.sin(-angle)
    rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)
    aligned_ring = local_ring @ rotation.T
    aligned_holes = [h @ rotation.T for h in local_holes]

    builder = MeshBuilder()
    _build_extruded_body(
        builder,
        aligned_ring,
        aligned_holes,
        height_m=height_m,
        roof=roof,
        roof_height_m=roof_height_m,
        min_height_m=min_height_m,
        skirt_depth_m=skirt_depth_m,
        wall_material=wall_material,
        roof_material=roof_material,
    )

    mesh = builder.build()

    # Rotate positions and normals back into local unrotated coordinates
    back = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    rotated_positions = []
    for x, y, z in mesh.positions:
        wx, wy = back @ np.array([x, y], dtype=np.float64)
        rotated_positions.append((round(float(wx), 4), round(float(wy), 4), z))
    mesh.positions = rotated_positions
    mesh._position_index = {p: i for i, p in enumerate(rotated_positions)}

    rotated_normals = []
    for nx, ny, nz in mesh.normals:
        wnx, wny = back @ np.array([nx, ny], dtype=np.float64)
        rotated_normals.append((round(float(wnx), 5), round(float(wny), 5), nz))
    mesh.normals = rotated_normals
    mesh._normal_index = {n: i for i, n in enumerate(rotated_normals)}

    return mesh


def _build_extruded_body(
    builder: MeshBuilder,
    ring: NDArray[np.float64],
    holes: list[NDArray[np.float64]],
    *,
    height_m: float,
    roof: str,
    roof_height_m: float | None,
    min_height_m: float,
    skirt_depth_m: float,
    wall_material: str,
    roof_material: str,
) -> None:
    """Build walls, roof and ground cap in the ridge-aligned local frame."""
    roof = normalize_roof_shape(roof)
    n_ring = ring.shape[0]
    base_z = min_height_m - skirt_depth_m
    top_z = min_height_m + height_m

    polygon = Polygon(ring, holes)
    minx, miny, maxx, maxy = polygon.bounds

    if roof == "flat" or (roof_height_m is not None and roof_height_m <= 0):
        # Walls
        builder.add_wall_strip(
            ring, [base_z] * n_ring, [top_z] * n_ring, material=wall_material, is_inner=False
        )
        for h in holes:
            nh = h.shape[0]
            builder.add_wall_strip(
                h, [base_z] * nh, [top_z] * nh, material=wall_material, is_inner=True
            )
        # Flat roof cap & ground cap
        builder.add_roof_triangles(polygon, lambda _x, _y: top_z, material=roof_material, up=True)
        builder.add_roof_triangles(polygon, lambda _x, _y: base_z, material=wall_material, up=False)
        return

    roof_height = (
        roof_height_for(ring, roof) if roof_height_m is None else max(0.0, roof_height_m)
    )
    if roof_height <= 0:
        builder.add_wall_strip(
            ring, [base_z] * n_ring, [top_z] * n_ring, material=wall_material, is_inner=False
        )
        for h in holes:
            nh = h.shape[0]
            builder.add_wall_strip(
                h, [base_z] * nh, [top_z] * nh, material=wall_material, is_inner=True
            )
        builder.add_roof_triangles(polygon, lambda _x, _y: top_z, material=roof_material, up=True)
        builder.add_roof_triangles(polygon, lambda _x, _y: base_z, material=wall_material, up=False)
        return

    xs = ring[:, 0]
    ys = ring[:, 1]
    centre_x = _centre(xs)
    centre_y = _centre(ys)
    half_x = max(1e-6, float(np.abs(xs - centre_x).max()))
    half_y = max(1e-6, float(np.abs(ys - centre_y).max()))

    if roof == "hip":
        builder.add_wall_strip(
            ring, [base_z] * n_ring, [top_z] * n_ring, material=wall_material, is_inner=False
        )
        for h in holes:
            nh = h.shape[0]
            builder.add_wall_strip(
                h, [base_z] * nh, [top_z] * nh, material=wall_material, is_inner=True
            )
        builder.add_roof_triangles(polygon, lambda _x, _y: base_z, material=wall_material, up=False)

        ridge_half = max(0.0, half_x - half_y)
        candidates = (
            [(centre_x - ridge_half, centre_y), (centre_x, centre_y), (centre_x + ridge_half, centre_y)]
            if ridge_half > 1e-3
            else [(centre_x, centre_y)]
        )
        ridge_pts = [
            pt
            for pt in candidates
            if polygon.contains(Point(pt)) and polygon.exterior.distance(Point(pt)) > 1e-3
        ]
        if not ridge_pts:
            rep = polygon.representative_point()
            ridge_pts = [(float(rep.x), float(rep.y))]

        max_dist = max(1e-6, max(polygon.exterior.distance(Point(pt)) for pt in ridge_pts))

        cut_ys = sorted({miny - 1.0, *(float(pt[1]) for pt in ridge_pts), maxy + 1.0})
        cut_xs = sorted({minx - 1.0, *(float(pt[0]) for pt in ridge_pts), maxx + 1.0})
        cells: list[Polygon] = []
        for ix in range(len(cut_xs) - 1):
            for iy in range(len(cut_ys) - 1):
                clipped = polygon.intersection(box(cut_xs[ix], cut_ys[iy], cut_xs[ix + 1], cut_ys[iy + 1]))
                cells.extend(_iter_polygons(clipped))

        def lift_hip(x: float, y: float) -> float:
            d = polygon.exterior.distance(Point(x, y))
            if d < 1e-6:
                return top_z
            return top_z + roof_height * min(1.0, d / max_dist)

        for cell in cells:
            builder.add_roof_triangles(cell, lift_hip, material=roof_material, up=True)
        return

    if roof == "skillion":
        span_y = max(1e-6, maxy - miny)

        def lift_skillion(_x: float, y: float) -> float:
            t = (y - miny) / span_y
            return top_z + roof_height * min(1.0, max(0.0, t))

        wall_tops = [lift_skillion(ring[i, 0], ring[i, 1]) for i in range(n_ring)]
        builder.add_wall_strip(
            ring, [base_z] * n_ring, wall_tops, material=wall_material, is_inner=False
        )
        for h in holes:
            nh = h.shape[0]
            h_tops = [lift_skillion(h[i, 0], h[i, 1]) for i in range(nh)]
            builder.add_wall_strip(
                h, [base_z] * nh, h_tops, material=wall_material, is_inner=True
            )
        builder.add_roof_triangles(polygon, lambda _x, _y: base_z, material=wall_material, up=False)
        builder.add_roof_triangles(polygon, lift_skillion, material=roof_material, up=True)
        return

    # Gable roof
    def lift_gable(x: float, y: float) -> float:
        _ = x
        t = abs(y - centre_y) / half_y
        return top_z + roof_height * (1.0 - min(1.0, t))

    split_ring = _split_ring_at_y(ring, centre_y)
    n_split = split_ring.shape[0]
    wall_tops = [lift_gable(split_ring[i, 0], split_ring[i, 1]) for i in range(n_split)]
    builder.add_wall_strip(
        split_ring, [base_z] * n_split, wall_tops, material=wall_material, is_inner=False
    )
    for h in holes:
        nh = h.shape[0]
        h_split = _split_ring_at_y(h, centre_y)
        nh_split = h_split.shape[0]
        h_tops = [lift_gable(h_split[i, 0], h_split[i, 1]) for i in range(nh_split)]
        builder.add_wall_strip(h_split, [base_z] * nh_split, h_tops, material=wall_material, is_inner=True)

    builder.add_roof_triangles(polygon, lambda _x, _y: base_z, material=wall_material, up=False)

    north = polygon.intersection(box(minx - 1.0, centre_y, maxx + 1.0, maxy + 1.0))
    south = polygon.intersection(box(minx - 1.0, miny - 1.0, maxx + 1.0, centre_y))
    for half in (north, south):
        for p in _iter_polygons(half):
            builder.add_roof_triangles(p, lift_gable, material=roof_material, up=True)


def add_prism_collider(
    builder: MeshBuilder,
    ring: NDArray[np.float64],
    holes: Sequence[NDArray[np.float64]] = (),
    *,
    base_z: float,
    top_z: float,
    simplify_m: float = 1.5,
) -> None:
    """Append a simplified flat-top prism to ``builder`` for ``Colmesh-1`` physics."""
    col_ring = ring
    if ring.shape[0] > 7 and not holes:
        poly = Polygon(ring).simplify(simplify_m, preserve_topology=True)
        if isinstance(poly, Polygon) and poly.is_valid and poly.area > 1.0:
            coords = np.asarray(poly.exterior.coords, dtype=np.float64)
            if coords.shape[0] >= 4:
                col_ring = coords
    signed_area = float(0.5 * np.sum(col_ring[:-1, 0] * col_ring[1:, 1] - col_ring[1:, 0] * col_ring[:-1, 1]))
    if signed_area < 0:
        col_ring = col_ring[::-1].copy()

    n_ring = col_ring.shape[0]
    builder.add_wall_strip(
        col_ring, [base_z] * n_ring, [top_z] * n_ring, material="colmesh", is_inner=False
    )
    for h in holes:
        nh = h.shape[0]
        h_area = float(0.5 * np.sum(h[:-1, 0] * h[1:, 1] - h[1:, 0] * h[:-1, 1]))
        h_ccw = h[::-1].copy() if h_area < 0 else h
        builder.add_wall_strip(
            h_ccw, [base_z] * nh, [top_z] * nh, material="colmesh", is_inner=True
        )
    poly_col = Polygon(col_ring, holes)
    builder.add_roof_triangles(poly_col, lambda _x, _y: top_z, material="colmesh", up=True)


# ---------------------------------------------------------------------------
# Expressive Procedural Russian Architecture & Multi-LOD Meshing
# ---------------------------------------------------------------------------


def _emit_oriented_prism(
    builder: MeshBuilder,
    origin: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
    *,
    s0: float,
    s1: float,
    d0: float,
    d1: float,
    z0: float,
    z1: float,
    material: str,
    atlas_region: str | None = None,
    tile_w: float = 2.0,
    tile_h: float = 2.0,
    skip_back: bool = False,
) -> None:
    """Emit an axis-aligned prism in an edge-local ``(s, d, z)`` frame."""
    ox, oy = origin
    tx, ty = tangent
    nx, ny = normal

    def pt(s: float, d: float, z: float) -> tuple[float, float, float]:
        return (ox + tx * s + nx * d, oy + ty * s + ny * d, z)

    p000 = pt(s0, d0, z0)
    p100 = pt(s1, d0, z0)
    p110 = pt(s1, d1, z0)
    p010 = pt(s0, d1, z0)
    p001 = pt(s0, d0, z1)
    p101 = pt(s1, d0, z1)
    p111 = pt(s1, d1, z1)
    p011 = pt(s0, d1, z1)

    if atlas_region:
        span_s = max(0.05, abs(s1 - s0))
        uv_f = (
            map_atlas_uv_safe(atlas_region, 0.0, 0.0),
            map_atlas_uv_safe(atlas_region, span_s / tile_w, 0.0),
            map_atlas_uv_safe(atlas_region, span_s / tile_w, 1.0),
            map_atlas_uv_safe(atlas_region, 0.0, 1.0),
        )
        uv_side = (
            map_atlas_uv_safe(atlas_region, 0.0, 0.0),
            map_atlas_uv_safe(atlas_region, 0.25, 0.0),
            map_atlas_uv_safe(atlas_region, 0.25, 1.0),
            map_atlas_uv_safe(atlas_region, 0.0, 1.0),
        )
        uv_cap = (
            map_atlas_uv_safe(atlas_region, 0.0, 0.0),
            map_atlas_uv_safe(atlas_region, span_s / tile_w, 0.0),
            map_atlas_uv_safe(atlas_region, span_s / tile_w, 0.5),
            map_atlas_uv_safe(atlas_region, 0.0, 0.5),
        )
        mat = "bld_atlas_facade"
    else:
        u0, u1 = 0.0, max(0.1, abs(s1 - s0) / tile_w)
        v0, v1 = 0.0, max(0.1, abs(z1 - z0) / tile_h)
        d_span = max(0.1, abs(d1 - d0) / tile_w)
        uv_f = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
        uv_side = ((0.0, v0), (d_span, v0), (d_span, v1), (0.0, v1))
        uv_cap = ((u0, 0.0), (u1, 0.0), (u1, d_span), (u0, d_span))
        mat = material

    # Front (+d1), optional back (+d0), right (+s1), left (+s0), top (+z1), bottom (+z0)
    builder.add_quad(p010, p110, p111, p011, uvs=uv_f, material=mat)
    if not skip_back:
        builder.add_quad(p100, p000, p001, p101, uvs=uv_f, material=mat)
    builder.add_quad(p110, p100, p101, p111, uvs=uv_side, material=mat)
    builder.add_quad(p000, p010, p011, p001, uvs=uv_side, material=mat)
    builder.add_quad(p011, p111, p101, p001, uvs=uv_cap, material=mat)
    builder.add_quad(p000, p100, p110, p010, uvs=uv_cap, material=mat)


def _emit_3d_recessed_window_bay(
    builder: MeshBuilder,
    origin: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
    *,
    s_edge_offset: float,
    s0: float,
    s1: float,
    z0: float,
    z1: float,
    min_base_z: float,
    open_w: float,
    open_h: float,
    sill_offset_z: float,
    recess_m: float,
    wall_material: str,
    tile_w: float,
    tile_h: float,
    frame_material: str = "bld_pbr_frame_white",
    reveal_material: str = "bld_pbr_trim_concrete",
    sill_material: str = "bld_pbr_frame_dark",
    glass_cell_idx: int = 0,
    panes_x: int = 2,
    has_transom: bool = False,
    emit_lintel_cap: bool = False,
    edge_blocked: bool = False,
) -> tuple[float, float, float, float]:
    """Emit a watertight PBR wall bay with TRUE 3D recessed window/storefront depth.

    Geometry emitted:
    - Outer wall piers, spandrel & lintel at ``d = 0`` with continuous world-space PBR UVs.
    - Shadowed 3D inner reveal jambs, lintel soffit & sill bed inset by ``recess_m`` (0.20-0.28m).
    - Reflective dark/tinted glass pane (``bld_glass_interiors``) with deterministic room/curtain cell.
    - Crisp 3D outer window frame, vertical mullions & optional horizontal transom bar.
    - Protruding exterior sill (``отлив``) casting crisp daylight shadows below every window.
    """
    ox, oy = origin
    tx, ty = tangent
    nx, ny = normal

    def wpt(s: float, d: float, z: float) -> tuple[float, float, float]:
        return (ox + tx * s + nx * d, oy + ty * s + ny * d, z)

    def wuv(s: float, z: float) -> tuple[float, float]:
        return ((s_edge_offset + s) / tile_w, (z - min_base_z) / tile_h)

    mid_s = 0.5 * (s0 + s1)
    hw = min(0.5 * open_w, max(0.18, 0.5 * (s1 - s0) - 0.14))
    os0 = mid_s - hw
    os1 = mid_s + hw
    oz0 = max(z0 + 0.04, z0 + sill_offset_z)
    oz1 = min(z1 - 0.14, oz0 + open_h)
    if oz1 <= oz0 + 0.30 or os1 <= os0 + 0.30:
        builder.add_quad(
            wpt(s0, 0.0, z0), wpt(s1, 0.0, z0), wpt(s1, 0.0, z1), wpt(s0, 0.0, z1),
            uvs=(wuv(s0, z0), wuv(s1, z0), wuv(s1, z1), wuv(s0, z1)),
            material=wall_material,
        )
        return (mid_s, mid_s, z0, z0)

    # 1. Outer PBR wall surround (left pier, right pier, spandrel, lintel)
    if os0 > s0 + 1e-4:
        builder.add_quad(
            wpt(s0, 0.0, z0), wpt(os0, 0.0, z0), wpt(os0, 0.0, z1), wpt(s0, 0.0, z1),
            uvs=(wuv(s0, z0), wuv(os0, z0), wuv(os0, z1), wuv(s0, z1)),
            material=wall_material,
        )
    if s1 > os1 + 1e-4:
        builder.add_quad(
            wpt(os1, 0.0, z0), wpt(s1, 0.0, z0), wpt(s1, 0.0, z1), wpt(os1, 0.0, z1),
            uvs=(wuv(os1, z0), wuv(s1, z0), wuv(s1, z1), wuv(os1, z1)),
            material=wall_material,
        )
    if oz0 > z0 + 1e-4:
        builder.add_quad(
            wpt(os0, 0.0, z0), wpt(os1, 0.0, z0), wpt(os1, 0.0, oz0), wpt(os0, 0.0, oz0),
            uvs=(wuv(os0, z0), wuv(os1, z0), wuv(os1, oz0), wuv(os0, oz0)),
            material=wall_material,
        )
    if z1 > oz1 + 1e-4:
        builder.add_quad(
            wpt(os0, 0.0, oz1), wpt(os1, 0.0, oz1), wpt(os1, 0.0, z1), wpt(os0, 0.0, z1),
            uvs=(wuv(os0, oz1), wuv(os1, oz1), wuv(os1, z1), wuv(os0, z1)),
            material=wall_material,
        )

    # 2. Inner shadowed 3D recess jambs, sill bed & lintel soffit
    d = -max(0.16, abs(recess_m))
    oh = oz1 - oz0
    # Left jamb (s = os0): faces +tangent into opening ((-N) x U = +T)
    builder.add_quad(
        wpt(os0, 0.0, oz0), wpt(os0, d, oz0), wpt(os0, d, oz1), wpt(os0, 0.0, oz1),
        uvs=((0.0, 0.0), (0.18, 0.0), (0.18, oh / 2.0), (0.0, oh / 2.0)),
        material=reveal_material,
    )
    # Right jamb (s = os1): faces -tangent into opening (N x U = -T)
    builder.add_quad(
        wpt(os1, d, oz0), wpt(os1, 0.0, oz0), wpt(os1, 0.0, oz1), wpt(os1, d, oz1),
        uvs=((0.0, 0.0), (0.18, 0.0), (0.18, oh / 2.0), (0.0, oh / 2.0)),
        material=reveal_material,
    )
    # Lintel soffit (z = oz1): faces -up into opening (T x N = -U)
    builder.add_quad(
        wpt(os0, d, oz1), wpt(os1, d, oz1), wpt(os1, 0.0, oz1), wpt(os0, 0.0, oz1),
        uvs=((0.0, 0.0), ((os1 - os0) / 2.0, 0.0), ((os1 - os0) / 2.0, 0.18), (0.0, 0.18)),
        material=reveal_material,
    )
    # Bottom sill bed (z = oz0): faces +up into opening (T x (-N) = +U)
    builder.add_quad(
        wpt(os0, 0.0, oz0), wpt(os1, 0.0, oz0), wpt(os1, d, oz0), wpt(os0, d, oz0),
        uvs=((0.0, 0.0), ((os1 - os0) / 2.0, 0.0), ((os1 - os0) / 2.0, 0.18), (0.0, 0.18)),
        material=reveal_material,
    )
    # 3. Reflective glass pane with varied interior curtain/blind/room cell
    d_glass = d + 0.025
    builder.add_quad(
        wpt(os0, d_glass, oz0), wpt(os1, d_glass, oz0), wpt(os1, d_glass, oz1), wpt(os0, d_glass, oz1),
        uvs=_glass_uv_quad(glass_cell_idx),
        material="bld_glass_interiors",
    )

    # 4. Crisp outward-facing window frame + vertical mullions + optional transom (proud of glass)
    d_frame = d_glass + 0.015
    fw = min(0.075, max(0.045, (os1 - os0) * 0.045))
    oh_f = max(0.05, oz1 - oz0)
    ow_f = max(0.05, os1 - os0)

    def _frame_strip(fs0: float, fs1: float, fz0: float, fz1: float) -> None:
        if fs1 <= fs0 + 1e-4 or fz1 <= fz0 + 1e-4:
            return
        u1 = max(0.05, (fs1 - fs0) / 1.5)
        v1 = max(0.05, (fz1 - fz0) / 1.5)
        builder.add_quad(
            wpt(fs0, d_frame, fz0),
            wpt(fs1, d_frame, fz0),
            wpt(fs1, d_frame, fz1),
            wpt(fs0, d_frame, fz1),
            uvs=((0.0, 0.0), (u1, 0.0), (u1, v1), (0.0, v1)),
            material=frame_material,
        )

    # Crisp outward-facing vertical mullions + optional transom (proud of glass; reveals frame perimeter)
    inner_w = ow_f - 2.0 * fw
    if panes_x >= 2 and inner_w > 0.45:
        mw = fw * 0.78
        for k in range(1, panes_x):
            ms = os0 + fw + inner_w * (k / panes_x)
            _frame_strip(ms - 0.5 * mw, ms + 0.5 * mw, oz0, oz1)
    if has_transom and oh_f >= 1.15:
        tz = oz1 - oh_f * 0.30
        th = fw * 0.78
        _frame_strip(os0, os1, tz - 0.5 * th, tz + 0.5 * th)

    # 5. Protruding exterior sloped metal/concrete window sill (отлив) — 1 outward quad (2 tris vs 12 tris)
    sill_d1 = 0.0 if edge_blocked else 0.075
    ss0, ss1 = os0 - 0.04, os1 + 0.04
    sz0, sz1 = oz0 - 0.045, oz0 + 0.008
    su1 = max(0.1, (ss1 - ss0) / 1.8)
    if sill_d1 > 0.0:
        builder.add_quad(
            wpt(ss0, sill_d1, sz0), wpt(ss1, sill_d1, sz0),
            wpt(ss1, 0.0, sz1), wpt(ss0, 0.0, sz1),
            uvs=((0.0, 0.0), (su1, 0.0), (su1, 0.12), (0.0, 0.12)),
            material=sill_material,
        )
    else:
        builder.add_quad(
            wpt(ss0, 0.008, sz0), wpt(ss1, 0.008, sz0),
            wpt(ss1, 0.008, sz1), wpt(ss0, 0.008, sz1),
            uvs=((0.0, 0.0), (su1, 0.0), (su1, 0.12), (0.0, 0.12)),
            material=sill_material,
        )

    # 6. Optional protruding lintel header cap on stalinka / civic facades (2 tris vs 12 tris)
    if emit_lintel_cap and not edge_blocked:
        ls0, ls1 = os0 - 0.08, os1 + 0.08
        lu1 = max(0.1, (ls1 - ls0) / 2.0)
        builder.add_quad(
            wpt(ls0, 0.045, oz1), wpt(ls1, 0.045, oz1),
            wpt(ls1, 0.045, oz1 + 0.11), wpt(ls0, 0.045, oz1 + 0.11),
            uvs=((0.0, 0.0), (lu1, 0.0), (lu1, 0.11), (0.0, 0.11)),
            material=reveal_material,
        )

    return (os0, os1, oz0, oz1)


def _emit_bay_recessed_opening(
    builder: MeshBuilder,
    origin: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
    *,
    s_edge_offset: float,
    s0: float,
    s1: float,
    z0: float,
    z1: float,
    min_base_z: float,
    open_w: float,
    open_h: float,
    sill_offset_z: float,
    recess_m: float,
    wall_material: str,
    opening_region: str,
    tile_w: float,
    tile_h: float,
) -> tuple[float, float, float, float]:
    """Cut a watertight recessed opening inside ``[s0..s1] x [z0..z1]``.

    Returns ``(os0, os1, oz0, oz1)`` of the opening aperture.
    """
    ox, oy = origin
    tx, ty = tangent
    nx, ny = normal

    def wpt(s: float, d: float, z: float) -> tuple[float, float, float]:
        return (ox + tx * s + nx * d, oy + ty * s + ny * d, z)

    def wuv(s: float, z: float) -> tuple[float, float]:
        return ((s_edge_offset + s) / tile_w, (z - min_base_z) / tile_h)

    mid_s = 0.5 * (s0 + s1)
    hw = min(0.5 * open_w, max(0.15, 0.5 * (s1 - s0) - 0.12))
    os0 = mid_s - hw
    os1 = mid_s + hw
    oz0 = max(z0, z0 + sill_offset_z)
    oz1 = min(z1 - 0.12, oz0 + open_h)
    if oz1 <= oz0 + 0.25 or os1 <= os0 + 0.25:
        builder.add_quad(
            wpt(s0, 0.0, z0),
            wpt(s1, 0.0, z0),
            wpt(s1, 0.0, z1),
            wpt(s0, 0.0, z1),
            uvs=(wuv(s0, z0), wuv(s1, z0), wuv(s1, z1), wuv(s0, z1)),
            material=wall_material,
        )
        return (mid_s, mid_s, z0, z0)

    # 1. Left & right full-height piers
    if os0 > s0 + 1e-4:
        builder.add_quad(
            wpt(s0, 0.0, z0),
            wpt(os0, 0.0, z0),
            wpt(os0, 0.0, z1),
            wpt(s0, 0.0, z1),
            uvs=(wuv(s0, z0), wuv(os0, z0), wuv(os0, z1), wuv(s0, z1)),
            material=wall_material,
        )
    if s1 > os1 + 1e-4:
        builder.add_quad(
            wpt(os1, 0.0, z0),
            wpt(s1, 0.0, z0),
            wpt(s1, 0.0, z1),
            wpt(os1, 0.0, z1),
            uvs=(wuv(os1, z0), wuv(s1, z0), wuv(s1, z1), wuv(os1, z1)),
            material=wall_material,
        )
    # 2. Spandrel below opening
    if oz0 > z0 + 1e-4:
        builder.add_quad(
            wpt(os0, 0.0, z0),
            wpt(os1, 0.0, z0),
            wpt(os1, 0.0, oz0),
            wpt(os0, 0.0, oz0),
            uvs=(wuv(os0, z0), wuv(os1, z0), wuv(os1, oz0), wuv(os0, oz0)),
            material=wall_material,
        )
    # 3. Lintel above opening
    if z1 > oz1 + 1e-4:
        builder.add_quad(
            wpt(os0, 0.0, oz1),
            wpt(os1, 0.0, oz1),
            wpt(os1, 0.0, z1),
            wpt(os0, 0.0, z1),
            uvs=(wuv(os0, oz1), wuv(os1, oz1), wuv(os1, z1), wuv(os0, z1)),
            material=wall_material,
        )

    # 4. Inner recess jambs, sill, lintel soffit + recessed glass/door face
    d = -abs(recess_m)
    # Left jamb (+tangent inward)
    builder.add_quad(
        wpt(os0, 0.0, oz0),
        wpt(os0, d, oz0),
        wpt(os0, d, oz1),
        wpt(os0, 0.0, oz1),
        uvs=((0.0, 0.0), (0.15, 0.0), (0.15, 0.5), (0.0, 0.5)),
        material=wall_material,
    )
    # Right jamb (-tangent inward)
    builder.add_quad(
        wpt(os1, d, oz0),
        wpt(os1, 0.0, oz0),
        wpt(os1, 0.0, oz1),
        wpt(os1, d, oz1),
        uvs=((0.0, 0.0), (0.15, 0.0), (0.15, 0.5), (0.0, 0.5)),
        material=wall_material,
    )
    # Sill (+Z upward)
    builder.add_quad(
        wpt(os0, 0.0, oz0),
        wpt(os1, 0.0, oz0),
        wpt(os1, d, oz0),
        wpt(os0, d, oz0),
        uvs=((0.0, 0.0), (0.5, 0.0), (0.5, 0.15), (0.0, 0.15)),
        material=wall_material,
    )
    # Lintel soffit (-Z downward)
    builder.add_quad(
        wpt(os0, d, oz1),
        wpt(os1, d, oz1),
        wpt(os1, 0.0, oz1),
        wpt(os0, 0.0, oz1),
        uvs=((0.0, 0.0), (0.5, 0.0), (0.5, 0.15), (0.0, 0.15)),
        material=wall_material,
    )
    # Recessed window/door quad
    builder.add_quad(
        wpt(os0, d, oz0),
        wpt(os1, d, oz0),
        wpt(os1, d, oz1),
        wpt(os0, d, oz1),
        uvs=(
            map_atlas_uv_safe(opening_region, 0.0, 0.0),
            map_atlas_uv_safe(opening_region, 1.0, 0.0),
            map_atlas_uv_safe(opening_region, 1.0, 1.0),
            map_atlas_uv_safe(opening_region, 0.0, 1.0),
        ),
        material="bld_atlas_facade",
    )
    return (os0, os1, oz0, oz1)


def _emit_nalichnik_frame(
    builder: MeshBuilder,
    origin: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
    *,
    os0: float,
    os1: float,
    oz0: float,
    oz1: float,
    depth_m: float,
    trim_region: str = "trim_nalichnik_eaves",
) -> None:
    """Emit lean proud 3D carved wooden window casings (``наличники``) around an izba window.

    Uses outward-facing quads only (no invisible back faces or occluded end caps
    against the wall): 10 tris per window instead of 48 tris (-79.2% geometry).
    """
    if os1 <= os0 + 0.1 or oz1 <= oz0 + 0.1:
        return
    frame_w = 0.11
    d1 = max(0.04, depth_m)
    dh = d1 + 0.03
    ds = d1 + 0.02
    ox, oy = origin
    tx, ty = tangent
    nx, ny = normal

    def pt(s: float, d: float, z: float) -> tuple[float, float, float]:
        return (ox + tx * s + nx * d, oy + ty * s + ny * d, z)

    def _uv_f(span_s: float) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
        u1 = max(0.05, span_s) / 2.0
        return (
            map_atlas_uv_safe(trim_region, 0.0, 0.0),
            map_atlas_uv_safe(trim_region, u1, 0.0),
            map_atlas_uv_safe(trim_region, u1, 1.0),
            map_atlas_uv_safe(trim_region, 0.0, 1.0),
        )

    # Lean proud carved pediment crown header + lower sill apron (4 tris vs 48 tris = -91.7%).
    # Window atlas textures already depict the side carved wooden frames cleanly.
    hs0, hs1 = os0 - frame_w - 0.05, os1 + frame_w + 0.05
    hz0, hz1 = oz1 + 0.02, oz1 + 0.22
    builder.add_quad(
        pt(hs0, dh, hz0), pt(hs1, dh, hz0), pt(hs1, dh, hz1), pt(hs0, dh, hz1),
        uvs=_uv_f(hs1 - hs0), material="bld_atlas_facade",
    )
    ss0, ss1 = os0 - frame_w - 0.03, os1 + frame_w + 0.03
    builder.add_quad(
        pt(ss0, ds, oz0 - 0.14), pt(ss1, ds, oz0 - 0.14), pt(ss1, ds, oz0), pt(ss0, ds, oz0),
        uvs=_uv_f(ss1 - ss0), material="bld_atlas_facade",
    )


_SHOP_SIGN_CYCLE: tuple[str, ...] = (
    "sign_shop_produkty",
    "sign_shop_apteka",
    "sign_shop_avtozapchasti",
    "sign_shop_pekarnya",
    "sign_shop_kafe",
    "sign_shop_khoztovary",
    "sign_shop_parikmakherskaya",
    "sign_shop_odezhda",
)


def _emit_porch_kryltso(
    builder: MeshBuilder,
    origin: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
    *,
    os0: float,
    os1: float,
    z_floor: float,
    z_door_top: float,
    wall_material: str,
    z_ground_base: float | None = None,
) -> None:
    """Emit a ground-anchored Russian covered porch (``крыльцо``) with steps, posts, and canopy."""
    ps0 = os0 - 0.35
    ps1 = os1 + 0.35
    depth = 1.15
    z_base = min(z_floor - 0.55, z_ground_base) if z_ground_base is not None else (z_floor - 0.55)
    step1_z = z_floor - 0.18
    step2_z = z_floor - 0.36
    # Solid grounded landing + two terraced descending steps extending to z_base (never floating!)
    _emit_oriented_prism(
        builder, origin, tangent, normal,
        s0=ps0, s1=ps1, d0=0.0, d1=depth, z0=z_base, z1=z_floor + 0.04,
        material="bld_plinth_stone", tile_w=2.0, tile_h=1.8,
    )
    _emit_oriented_prism(
        builder, origin, tangent, normal,
        s0=ps0 + 0.12, s1=ps1 - 0.12, d0=depth, d1=depth + 0.36, z0=z_base, z1=step1_z,
        material="bld_atlas_facade", atlas_region="trim_porch_steps", tile_w=2.0,
    )
    _emit_oriented_prism(
        builder, origin, tangent, normal,
        s0=ps0 + 0.22, s1=ps1 - 0.22, d0=depth + 0.36, d1=depth + 0.70, z0=z_base, z1=step2_z,
        material="bld_atlas_facade", atlas_region="trim_porch_steps", tile_w=2.0,
    )
    # Front support posts
    cz = z_door_top + 0.18
    _emit_oriented_prism(
        builder, origin, tangent, normal,
        s0=ps0 + 0.04, s1=ps0 + 0.16, d0=depth - 0.14, d1=depth - 0.02, z0=z_floor + 0.04, z1=cz,
        material=wall_material,
    )
    _emit_oriented_prism(
        builder, origin, tangent, normal,
        s0=ps1 - 0.16, s1=ps1 - 0.04, d0=depth - 0.14, d1=depth - 0.02, z0=z_floor + 0.04, z1=cz,
        material=wall_material,
    )
    # Sloped porch canopy
    _emit_oriented_prism(
        builder, origin, tangent, normal,
        s0=ps0 - 0.10, s1=ps1 + 0.10, d0=0.0, d1=depth + 0.18, z0=cz, z1=cz + 0.16,
        material="bld_atlas_facade", atlas_region="trim_metal_canopy", tile_w=2.0,
    )


def _emit_canopy_kozyrek(
    builder: MeshBuilder,
    origin: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
    *,
    os0: float,
    os1: float,
    z_floor: float,
    z_door_top: float,
    z_ground_base: float | None = None,
) -> None:
    """Emit a ground-anchored Soviet/modern entrance canopy (``козырёк``), cheek walls, and concrete stoop."""
    ps0 = os0 - 0.40
    ps1 = os1 + 0.40
    z_base = min(z_floor - 0.50, z_ground_base) if z_ground_base is not None else (z_floor - 0.50)
    # Solid grounded concrete threshold stoop extending down to z_base (zero mid-air gap on slopes!)
    _emit_oriented_prism(
        builder, origin, tangent, normal,
        s0=ps0, s1=ps1, d0=0.0, d1=0.95, z0=z_base, z1=z_floor + 0.03,
        material="bld_plinth_stone", tile_w=2.0, tile_h=1.8,
    )
    # Lower front entry step descending cleanly toward ground
    _emit_oriented_prism(
        builder, origin, tangent, normal,
        s0=ps0 + 0.12, s1=ps1 - 0.12, d0=0.95, d1=1.32, z0=z_base, z1=z_floor - 0.16,
        material="bld_atlas_facade", atlas_region="trim_porch_steps", tile_w=2.0,
    )
    # Compact side cheek walls / piers grounding the canopy
    cz = z_door_top + 0.12
    _emit_oriented_prism(
        builder, origin, tangent, normal,
        s0=ps0, s1=ps0 + 0.09, d0=0.0, d1=0.88, z0=z_floor + 0.03, z1=cz,
        material="bld_plinth_stone", tile_w=1.8, tile_h=1.8,
    )
    _emit_oriented_prism(
        builder, origin, tangent, normal,
        s0=ps1 - 0.09, s1=ps1, d0=0.0, d1=0.88, z0=z_floor + 0.03, z1=cz,
        material="bld_plinth_stone", tile_w=1.8, tile_h=1.8,
    )
    # Projecting metal/concrete canopy slab
    _emit_oriented_prism(
        builder, origin, tangent, normal,
        s0=ps0 - 0.05, s1=ps1 + 0.05, d0=0.0, d1=1.08, z0=cz, z1=cz + 0.15,
        material="bld_atlas_facade", atlas_region="trim_metal_canopy", tile_w=2.0,
    )


#: Semantic alias matching external callers expecting ``_emit_canopy_entrance``.
_emit_canopy_entrance = _emit_canopy_kozyrek


def _emit_shop_fascia_and_awning(
    builder: MeshBuilder,
    origin: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
    *,
    edge_len: float,
    z_ground: float,
    z_top: float,
    primary_sign_region: str,
    sign_slot_idx: int = 0,
    secondary_sign_slot_idx: int | None = None,
    use_v2_signs: bool = True,
) -> None:
    """Emit crisp modern 2020s Russian retail fascia signboard(s) + subtle projecting awning."""
    if edge_len < 4.0 or (z_top - z_ground) < 2.2:
        return
    ox, oy = origin
    tx, ty = tangent
    nx, ny = normal

    def pt(s: float, d: float, z: float) -> tuple[float, float, float]:
        return (ox + tx * s + nx * d, oy + ty * s + ny * d, z)

    # Position fascia cleanly at the top of the ground storey (just under the 2nd-floor slab)
    sign_h = min(0.72, max(0.48, (z_top - z_ground) * 0.22))
    z_sign_top = z_top - 0.05
    z_sign_bot = z_sign_top - sign_h
    if z_sign_bot < z_ground + 1.85:
        z_sign_bot = z_ground + 1.85
        z_sign_top = min(z_top, z_sign_bot + 0.55)
    if z_sign_top <= z_sign_bot + 0.30:
        return

    # Subtle continuous upper storefront cornice trim across the frontage
    _emit_oriented_prism(
        builder, origin, tangent, normal,
        s0=0.15, s1=edge_len - 0.15, d0=0.0, d1=0.09, z0=z_sign_top - 0.04, z1=z_sign_top + 0.06,
        material="bld_pbr_trim_concrete", tile_w=2.4, tile_h=1.0,
    )

    # Emit 1 signboard on compact fronts, or 2 varied Russian shop signs on long street facades (>= 18 m)
    if edge_len >= 18.0:
        try:
            p_idx = _SHOP_SIGN_CYCLE.index(primary_sign_region)
        except ValueError:
            p_idx = 0
        second_sign = _SHOP_SIGN_CYCLE[(p_idx + 3) % len(_SHOP_SIGN_CYCLE)]
        slot2_v2 = (sign_slot_idx + 5) % 16 if secondary_sign_slot_idx is None else secondary_sign_slot_idx
        sign_w = min(4.2, max(2.6, edge_len * 0.20))
        slots = [
            (edge_len * 0.28 - 0.5 * sign_w, edge_len * 0.28 + 0.5 * sign_w, primary_sign_region, sign_slot_idx),
            (edge_len * 0.72 - 0.5 * sign_w, edge_len * 0.72 + 0.5 * sign_w, second_sign, slot2_v2),
        ]
    else:
        sign_w = min(3.8, max(2.2, edge_len * 0.48))
        slots = [(0.5 * (edge_len - sign_w), 0.5 * (edge_len + sign_w), primary_sign_region, sign_slot_idx)]

    for s0_raw, s1_raw, reg_key, v2_idx in slots:
        s0 = max(0.35, s0_raw)
        s1 = min(edge_len - 0.35, s1_raw)
        if s1 - s0 < 1.8:
            continue
        # Signboard backing box (sits +0.13 m proud of wall)
        d_sign = 0.13
        if use_v2_signs:
            uv_front = _shop_sign_v2_uv_quad(v2_idx)
            sign_mat = "bld_shop_signs_v2"
        else:
            uv_front = (
                map_atlas_uv_safe(reg_key, 0.0, 0.0),
                map_atlas_uv_safe(reg_key, 1.0, 0.0),
                map_atlas_uv_safe(reg_key, 1.0, 1.0),
                map_atlas_uv_safe(reg_key, 0.0, 1.0),
            )
            sign_mat = "bld_atlas_facade"
        # Front Cyrillic signboard face
        builder.add_quad(
            pt(s0, d_sign, z_sign_bot),
            pt(s1, d_sign, z_sign_bot),
            pt(s1, d_sign, z_sign_top),
            pt(s0, d_sign, z_sign_top),
            uvs=uv_front,
            material=sign_mat,
        )
        # Sleek dark aluminum side/top/bottom casing of signboard box
        builder.add_quad(pt(s1, d_sign, z_sign_bot), pt(s1, 0.0, z_sign_bot), pt(s1, 0.0, z_sign_top), pt(s1, d_sign, z_sign_top), material="bld_pbr_frame_dark")
        builder.add_quad(pt(s0, 0.0, z_sign_bot), pt(s0, d_sign, z_sign_bot), pt(s0, d_sign, z_sign_top), pt(s0, 0.0, z_sign_top), material="bld_pbr_frame_dark")
        builder.add_quad(pt(s0, 0.0, z_sign_top), pt(s1, 0.0, z_sign_top), pt(s1, d_sign, z_sign_top), pt(s0, d_sign, z_sign_top), material="bld_pbr_frame_dark")

        # Sleek sloped dark-aluminum projecting shop awning directly below the signboard
        aw_d = 0.56
        aw_z_wall = z_sign_bot - 0.02
        aw_z_lip = aw_z_wall - 0.16
        aw_s0 = max(0.25, s0 - 0.22)
        aw_s1 = min(edge_len - 0.25, s1 + 0.22)
        builder.add_quad(pt(aw_s0, aw_d, aw_z_lip), pt(aw_s1, aw_d, aw_z_lip), pt(aw_s1, 0.0, aw_z_wall), pt(aw_s0, 0.0, aw_z_wall), material="bld_pbr_frame_dark")
        builder.add_quad(pt(aw_s0, 0.0, aw_z_wall - 0.05), pt(aw_s1, 0.0, aw_z_wall - 0.05), pt(aw_s1, aw_d, aw_z_lip - 0.05), pt(aw_s0, aw_d, aw_z_lip - 0.05), material="bld_pbr_frame_dark")
        builder.add_quad(pt(aw_s0, aw_d, aw_z_lip - 0.07), pt(aw_s1, aw_d, aw_z_lip - 0.07), pt(aw_s1, aw_d, aw_z_lip), pt(aw_s0, aw_d, aw_z_lip), material="bld_pbr_frame_dark")


def _emit_balcony(
    builder: MeshBuilder,
    origin: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
    *,
    s0: float,
    s1: float,
    z_floor: float,
    storey_h: float = 2.8,
    balcony_region: str = "balcony_panel_concrete",
    variant: int = 0,
    wall_mat: str = "bld_pbr_trim_concrete",
    glass_cell_idx: int = 0,
) -> None:
    """Emit a real 3D varied Russian balcony/loggia matching real Ivanovo streetscapes.

    Variants (deterministic per apartment):
      0 = open Soviet balcony (cutout wrought-iron railing + handrail + recessed door)
      1 = white PVC glazed loggia (corrugated lower cladding + crisp white mullions + reflective glass)
      2 = dark-framed enclosed balcony (modern aluminum frame + dark cladding + reflective glass)
      3 = solid plaster parapet balcony (Constructivist/Stalinka style + concrete coping rail)
    """
    bw = s1 - s0
    if bw < 1.2:
        return
    bs0 = s0 + bw * 0.14
    bs1 = s1 - bw * 0.14
    depth = 0.92
    ox, oy = origin
    tx, ty = tangent
    nx, ny = normal

    def pt(s: float, d: float, z: float) -> tuple[float, float, float]:
        return (ox + tx * s + nx * d, oy + ty * s + ny * d, z)

    z_slab = z_floor + 0.08
    z_bot = z_floor - 0.06
    z_top = z_floor + 1.04
    z_ceil = z_floor + max(2.25, storey_h - 0.12)
    span_w = bs1 - bs0

    # 1. Concrete floor slab (top, bottom, front = 6 tris; no hidden wall-facing back)
    u_sw = max(0.1, span_w / 2.0)
    u_sd = max(0.1, depth / 2.0)
    builder.add_quad(
        pt(bs0, depth, z_bot), pt(bs1, depth, z_bot), pt(bs1, depth, z_slab), pt(bs0, depth, z_slab),
        uvs=((0.0, 0.0), (u_sw, 0.0), (u_sw, 0.14), (0.0, 0.14)),
        material="bld_pbr_trim_concrete",
    )
    builder.add_quad(
        pt(bs0, depth, z_slab), pt(bs1, depth, z_slab), pt(bs1, 0.0, z_slab), pt(bs0, 0.0, z_slab),
        uvs=((0.0, 0.0), (u_sw, 0.0), (u_sw, u_sd), (0.0, u_sd)),
        material="bld_pbr_trim_concrete",
    )
    builder.add_quad(
        pt(bs0, 0.0, z_bot), pt(bs1, 0.0, z_bot), pt(bs1, depth, z_bot), pt(bs0, depth, z_bot),
        uvs=((0.0, 0.0), (u_sw, 0.0), (u_sw, u_sd), (0.0, u_sd)),
        material="bld_pbr_trim_concrete",
    )

    v_mode = variant % 4
    if v_mode == 0:
        # Open Soviet balcony: 3 double-sided cutout wrought-iron railing quads + slim top handrail (18 tris total)
        u_rail = max(0.5, span_w / 1.2)
        u_side = max(0.3, depth / 1.2)
        builder.add_quad(
            pt(bs0, depth - 0.03, z_slab), pt(bs1, depth - 0.03, z_slab),
            pt(bs1, depth - 0.03, z_top), pt(bs0, depth - 0.03, z_top),
            uvs=((0.0, 0.0), (u_rail, 0.0), (u_rail, 1.0), (0.0, 1.0)),
            material="bld_pbr_balcony_rail",
        )
        builder.add_quad(
            pt(bs0 + 0.03, 0.0, z_slab), pt(bs0 + 0.03, depth - 0.03, z_slab),
            pt(bs0 + 0.03, depth - 0.03, z_top), pt(bs0 + 0.03, 0.0, z_top),
            uvs=((0.0, 0.0), (u_side, 0.0), (u_side, 1.0), (0.0, 1.0)),
            material="bld_pbr_balcony_rail",
        )
        builder.add_quad(
            pt(bs1 - 0.03, depth - 0.03, z_slab), pt(bs1 - 0.03, 0.0, z_slab),
            pt(bs1 - 0.03, 0.0, z_top), pt(bs1 - 0.03, depth - 0.03, z_top),
            uvs=((0.0, 0.0), (u_side, 0.0), (u_side, 1.0), (0.0, 1.0)),
            material="bld_pbr_balcony_rail",
        )
        # Slim top handrail strip (front face)
        builder.add_quad(
            pt(bs0, depth, z_top), pt(bs1, depth, z_top),
            pt(bs1, depth, z_top + 0.045), pt(bs0, depth, z_top + 0.045),
            uvs=((0.0, 0.0), (u_rail, 0.0), (u_rail, 0.1), (0.0, 0.1)),
            material="bld_pbr_frame_dark",
        )
    else:
        # Lower solid/corrugated parapet cladding: 3 outward quads (front + left + right = 6 tris)
        clad_mat = "bld_pbr_balcony_cladding" if v_mode in {1, 2} else wall_mat
        if v_mode == 3:
            clad_mat = wall_mat
        u_cw = max(0.3, span_w / 1.4)
        u_cd = max(0.2, depth / 1.4)
        v_ch = max(0.2, (z_top - z_slab) / 1.2)
        builder.add_quad(
            pt(bs0, depth, z_slab), pt(bs1, depth, z_slab),
            pt(bs1, depth, z_top), pt(bs0, depth, z_top),
            uvs=((0.0, 0.0), (u_cw, 0.0), (u_cw, v_ch), (0.0, v_ch)),
            material=clad_mat,
        )
        builder.add_quad(
            pt(bs0, 0.0, z_slab), pt(bs0, depth, z_slab),
            pt(bs0, depth, z_top), pt(bs0, 0.0, z_top),
            uvs=((0.0, 0.0), (u_cd, 0.0), (u_cd, v_ch), (0.0, v_ch)),
            material=clad_mat,
        )
        builder.add_quad(
            pt(bs1, depth, z_slab), pt(bs1, 0.0, z_slab),
            pt(bs1, 0.0, z_top), pt(bs1, depth, z_top),
            uvs=((0.0, 0.0), (u_cd, 0.0), (u_cd, v_ch), (0.0, v_ch)),
            material=clad_mat,
        )
        if v_mode == 3:
            # Coping rail top cap (+Z) for open solid-parapet balcony (18 tris total)
            builder.add_quad(
                pt(bs0 - 0.02, depth + 0.03, z_top + 0.02), pt(bs1 + 0.02, depth + 0.03, z_top + 0.02),
                pt(bs1 + 0.02, depth - 0.11, z_top + 0.02), pt(bs0 - 0.02, depth - 0.11, z_top + 0.02),
                uvs=((0.0, 0.0), (u_cw, 0.0), (u_cw, 0.15), (0.0, 0.15)),
                material="bld_pbr_trim_concrete",
            )

    # Glazed loggia / enclosed balcony upper enclosure (variants 1 & 2: ~26 tris total!)
    if v_mode in {1, 2}:
        frame_mat = "bld_pbr_frame_white" if v_mode == 1 else "bld_pbr_frame_dark"
        glz_bot = z_top
        glz_top = z_ceil - 0.08
        # Front reflective glass pane + enclosed side panels (3 quads = 6 tris)
        builder.add_quad(
            pt(bs0, depth - 0.04, glz_bot), pt(bs1, depth - 0.04, glz_bot),
            pt(bs1, depth - 0.04, glz_top), pt(bs0, depth - 0.04, glz_top),
            uvs=_glass_uv_quad(glass_cell_idx),
            material="bld_glass_interiors",
        )
        side_mat = wall_mat if v_mode == 2 else "bld_pbr_frame_white"
        builder.add_quad(
            pt(bs0, 0.0, glz_bot), pt(bs0, depth - 0.04, glz_bot),
            pt(bs0, depth - 0.04, glz_top), pt(bs0, 0.0, glz_top),
            material=side_mat,
        )
        builder.add_quad(
            pt(bs1, depth - 0.04, glz_bot), pt(bs1, 0.0, glz_bot),
            pt(bs1, 0.0, glz_top), pt(bs1, depth - 0.04, glz_top),
            material=side_mat,
        )
        # Center vertical mullion strip + projecting upper metal visor front strip (4 tris)
        ms = 0.5 * (bs0 + bs1)
        builder.add_quad(
            pt(ms - 0.03, depth - 0.02, glz_bot), pt(ms + 0.03, depth - 0.02, glz_bot),
            pt(ms + 0.03, depth - 0.02, glz_top), pt(ms - 0.03, depth - 0.02, glz_top),
            material=frame_mat,
        )
        builder.add_quad(
            pt(bs0 - 0.04, depth + 0.06, glz_top), pt(bs1 + 0.04, depth + 0.06, glz_top),
            pt(bs1 + 0.04, depth + 0.06, glz_top + 0.09), pt(bs0 - 0.04, depth + 0.06, glz_top + 0.09),
            material="bld_pbr_frame_dark",
        )


def _emit_ac_unit(
    builder: MeshBuilder,
    origin: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
    *,
    s_center: float,
    z_base: float,
) -> None:
    """Emit a compact 3D wall-mounted AC compressor unit (visible faces only, 10 tris)."""
    ox, oy = origin
    tx, ty = tangent
    nx, ny = normal

    def pt(s: float, d: float, z: float) -> tuple[float, float, float]:
        return (ox + tx * s + nx * d, oy + ty * s + ny * d, z)

    s0, s1 = s_center - 0.36, s_center + 0.36
    d0, d1 = 0.04, 0.32
    z0, z1 = z_base, z_base + 0.52
    # Front, right, left, top visible exterior faces (8 tris) + dark fan grille (2 tris) = 10 tris
    builder.add_quad(pt(s0, d1, z0), pt(s1, d1, z0), pt(s1, d1, z1), pt(s0, d1, z1), material="bld_pbr_frame_white")
    builder.add_quad(pt(s1, d1, z0), pt(s1, d0, z0), pt(s1, d0, z1), pt(s1, d1, z1), material="bld_pbr_frame_white")
    builder.add_quad(pt(s0, d0, z0), pt(s0, d1, z0), pt(s0, d1, z1), pt(s0, d0, z1), material="bld_pbr_frame_white")
    builder.add_quad(pt(s0, d1, z1), pt(s1, d1, z1), pt(s1, d0, z1), pt(s0, d0, z1), material="bld_pbr_frame_white")
    builder.add_quad(
        pt(s_center - 0.28, 0.326, z_base + 0.08),
        pt(s_center + 0.08, 0.326, z_base + 0.08),
        pt(s_center + 0.08, 0.326, z_base + 0.44),
        pt(s_center - 0.28, 0.326, z_base + 0.44),
        material="bld_pbr_frame_dark",
    )


def _emit_downspout(
    builder: MeshBuilder,
    origin: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
    *,
    s_pos: float,
    z0: float,
    z1: float,
) -> None:
    """Emit a slim vertical galvanized corner rainwater downspout (visible faces only, 6 tris)."""
    ox, oy = origin
    tx, ty = tangent
    nx, ny = normal

    def pt(s: float, d: float, z: float) -> tuple[float, float, float]:
        return (ox + tx * s + nx * d, oy + ty * s + ny * d, z)

    s0, s1 = s_pos - 0.06, s_pos + 0.06
    d0, d1 = 0.02, 0.12
    v1 = max(0.1, abs(z1 - z0) / 2.0)
    uv = ((0.0, 0.0), (0.12, 0.0), (0.12, v1), (0.0, v1))
    builder.add_quad(pt(s0, d1, z0), pt(s1, d1, z0), pt(s1, d1, z1), pt(s0, d1, z1), uvs=uv, material="bld_pbr_roof_metal")
    builder.add_quad(pt(s1, d1, z0), pt(s1, d0, z0), pt(s1, d0, z1), pt(s1, d1, z1), uvs=uv, material="bld_pbr_roof_metal")
    builder.add_quad(pt(s0, d0, z0), pt(s0, d1, z0), pt(s0, d1, z1), pt(s0, d0, z1), uvs=uv, material="bld_pbr_roof_metal")


def _emit_house_plaque(
    builder: MeshBuilder,
    origin: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
    *,
    s_pos: float,
    z_base: float,
    plaque_idx: int = 0,
) -> None:
    """Emit a crisp Russian blue-white enamel corner street address plaque (from OSM addr:*)."""
    ox, oy = origin
    tx, ty = tangent
    nx, ny = normal

    def pt(s: float, d: float, z: float) -> tuple[float, float, float]:
        return (ox + tx * s + nx * d, oy + ty * s + ny * d, z)

    pw, ph = 0.88, 0.28
    builder.add_quad(
        pt(s_pos, 0.045, z_base),
        pt(s_pos + pw, 0.045, z_base),
        pt(s_pos + pw, 0.045, z_base + ph),
        pt(s_pos, 0.045, z_base + ph),
        uvs=_plaque_uv_quad(plaque_idx),
        material="bld_plaque_atlas",
    )


# ---------------------------------------------------------------------------
# Modular Multi-Typology Russian Orthodox Church Library
# ---------------------------------------------------------------------------


#: Normalized onion-dome (луковица) lathe silhouette profile: (r / R_max, z / H).
_ONION_DOME_PROFILE: tuple[tuple[float, float], ...] = (
    (0.76, 0.00),
    (0.86, 0.08),
    (1.00, 0.25),
    (0.92, 0.44),
    (0.62, 0.64),
    (0.30, 0.80),
    (0.11, 0.92),
    (0.02, 1.00),
)


def _emit_lightweight_pbr_window_bay(
    builder: MeshBuilder,
    origin: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
    *,
    s0: float,
    s1: float,
    z0: float,
    z1: float,
    open_w: float,
    open_h: float,
    sill_offset_z: float,
    sill_material: str = "bld_pbr_frame_dark",
    glass_cell_idx: int = 0,
    emit_sill: bool = True,
) -> tuple[float, float, float, float]:
    """Emit a lightweight flush Photo-PBR window: 1 glass quad + 1 slim exterior sill.

    Uses ~2 quads (4 triangles) per window instead of 22+ quads (44+ triangles) for
    Tier-B houses, garages, warehouses, and secondary buildings while keeping the
    exact same reflective dark smoked glass and 95-nit night interior atlas.
    """
    ox, oy = origin
    tx, ty = tangent
    nx, ny = normal

    def wpt(s: float, d: float, z: float) -> tuple[float, float, float]:
        return (ox + tx * s + nx * d, oy + ty * s + ny * d, z)

    mid_s = 0.5 * (s0 + s1)
    hw = min(0.5 * open_w, max(0.18, 0.5 * (s1 - s0) - 0.14))
    os0 = mid_s - hw
    os1 = mid_s + hw
    oz0 = max(z0 + 0.04, z0 + sill_offset_z)
    oz1 = min(z1 - 0.14, oz0 + open_h)
    if oz1 <= oz0 + 0.30 or os1 <= os0 + 0.30:
        return (mid_s, mid_s, z0, z0)

    # Reflective glass pane proud by 0.02 m (clean Z-buffer clearance, zero recessed reveals)
    guv = _glass_uv_quad(glass_cell_idx)
    builder.add_quad(
        wpt(os0, 0.02, oz0), wpt(os1, 0.02, oz0), wpt(os1, 0.02, oz1), wpt(os0, 0.02, oz1),
        uvs=guv, material="bld_glass_interiors",
    )
    if emit_sill:
        # Slim exterior sill/ledge strip proud by 0.05 m (single quad)
        sill_h = 0.06
        builder.add_quad(
            wpt(os0 - 0.04, 0.05, oz0 - sill_h),
            wpt(os1 + 0.04, 0.05, oz0 - sill_h),
            wpt(os1 + 0.04, 0.05, oz0),
            wpt(os0 - 0.04, 0.05, oz0),
            uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 0.1), (0.0, 0.1)),
            material=sill_material,
        )
    return (os0, os1, oz0, oz1)


def _emit_lathe_profile(
    builder: MeshBuilder,
    cx: float,
    cy: float,
    z_base: float,
    profile_rz: Sequence[tuple[float, float]],
    *,
    segments: int = 12,
    material: str = "bld_dome_gold",
    uv_scale_u: float = 1.0,
    world_uv: bool | None = None,
    smooth: bool = False,
) -> None:
    """Emit a closed revolved surface of revolution with outward CCW normals.

    When ``smooth=True``, computes analytical averaged radial+slope vertex normals
    per ring vertex so curved sheet-metal onion domes and cupolas reflect light
    smoothly instead of showing flat polygonal facets.
    """
    if segments < 3 or len(profile_rz) < 2:
        return
    use_world_uv = (not material.startswith("bld_dome_")) if world_uv is None else world_uv
    tile_w, tile_h = (4.0, 4.0) if material == "bld_church_plaster" else material_tile_size(material)
    n_prof = len(profile_rz)
    rings: list[list[tuple[float, float, float]]] = []
    ring_normals_rz: list[tuple[float, float]] = []
    for ri, (r, z_off) in enumerate(profile_rz):
        rr = max(0.0, float(r))
        zz = z_base + float(z_off)
        pts = [
            (
                cx + rr * math.cos(2.0 * math.pi * k / segments),
                cy + rr * math.sin(2.0 * math.pi * k / segments),
                zz,
            )
            for k in range(segments)
        ]
        rings.append(pts)
        if smooth:
            # Central-difference tangent (dr, dz) along the profile; outward CCW normal is (dz, -dr).
            ri_p = max(0, ri - 1)
            ri_n = min(n_prof - 1, ri + 1)
            dr = float(profile_rz[ri_n][0]) - float(profile_rz[ri_p][0])
            dz = float(profile_rz[ri_n][1]) - float(profile_rz[ri_p][1])
            nr, nz = dz, -dr
            nlen = math.hypot(nr, nz)
            if nlen < 1e-6:
                nr, nz = (1.0, 0.0)
            else:
                nr, nz = nr / nlen, nz / nlen
            # Near apex (r ~ 0), tilt normal gently upward so specular highlights converge smoothly
            if rr < 1e-3 and ri == n_prof - 1:
                nr, nz = 0.0, 1.0
            ring_normals_rz.append((nr, nz))

    n_rings = len(rings)
    cum_s: list[float] = [0.0]
    if use_world_uv:
        for ri in range(n_rings - 1):
            dr = float(profile_rz[ri + 1][0]) - float(profile_rz[ri][0])
            dz = float(profile_rz[ri + 1][1]) - float(profile_rz[ri][1])
            cum_s.append(cum_s[-1] + math.hypot(dr, dz))

    cos_tbl = [math.cos(2.0 * math.pi * k / segments) for k in range(segments)]
    sin_tbl = [math.sin(2.0 * math.pi * k / segments) for k in range(segments)]

    for ri in range(n_rings - 1):
        if use_world_uv:
            v0 = cum_s[ri] / tile_h
            v1 = cum_s[ri + 1] / tile_h
            r_mid = 0.5 * (max(0.0, float(profile_rz[ri][0])) + max(0.0, float(profile_rz[ri + 1][0])))
            circumference_m = 2.0 * math.pi * r_mid
            band_u_scale = max(0.25, circumference_m / tile_w)
        else:
            v0 = ri / (n_rings - 1)
            v1 = (ri + 1) / (n_rings - 1)
            band_u_scale = uv_scale_u
        r0 = rings[ri]
        r1 = rings[ri + 1]
        for k in range(segments):
            kn = (k + 1) % segments
            u0 = (k / segments) * band_u_scale
            u1 = ((k + 1) / segments) * band_u_scale
            if smooth:
                nr0, nz0 = ring_normals_rz[ri]
                nr1, nz1 = ring_normals_rz[ri + 1]
                n_0k = (nr0 * cos_tbl[k], nr0 * sin_tbl[k], nz0)
                n_0kn = (nr0 * cos_tbl[kn], nr0 * sin_tbl[kn], nz0)
                n_1k = (nr1 * cos_tbl[k], nr1 * sin_tbl[k], nz1)
                n_1kn = (nr1 * cos_tbl[kn], nr1 * sin_tbl[kn], nz1)
                builder.mesh.add_triangle_smooth(
                    r0[k], r0[kn], r1[kn],
                    n_0k, n_0kn, n_1kn,
                    uv0=(u0, v0), uv1=(u1, v0), uv2=(u1, v1),
                    material=material,
                )
                builder.mesh.add_triangle_smooth(
                    r0[k], r1[kn], r1[k],
                    n_0k, n_1kn, n_1k,
                    uv0=(u0, v0), uv1=(u1, v1), uv2=(u0, v1),
                    material=material,
                )
            else:
                builder.add_quad(
                    r0[k], r0[kn], r1[kn], r1[k],
                    uvs=((u0, v0), (u1, v0), (u1, v1), (u0, v1)),
                    material=material,
                )


def _emit_onion_dome(
    builder: MeshBuilder,
    cx: float,
    cy: float,
    z_neck: float,
    radius: float,
    height: float,
    *,
    segments: int = 24,
    material: str = "bld_dome_gold",
    smooth: bool = True,
) -> float:
    """Emit a smooth revolved Russian Orthodox onion dome (луковица). Returns apex Z."""
    profile = [(r_norm * radius, z_norm * height) for r_norm, z_norm in _ONION_DOME_PROFILE]
    _emit_lathe_profile(
        builder, cx, cy, z_neck, profile,
        segments=segments, material=material, uv_scale_u=1.0, smooth=smooth,
    )
    return z_neck + height


def _emit_orthodox_cross(
    builder: MeshBuilder,
    cx: float,
    cy: float,
    z_base: float,
    height: float,
    *,
    dome_material: str = "bld_dome_gold",
    include_orb: bool = True,
) -> float:
    """Emit a 3D metallic orb (яблоко) and 8-point Russian Orthodox cross. Returns top Z."""
    z_cur = z_base
    if include_orb:
        orb_r = max(0.09, height * 0.14)
        orb_prof = [
            (orb_r * math.sin(math.pi * t / 4.0), orb_r * (1.0 - math.cos(math.pi * t / 4.0)))
            for t in range(5)
        ]
        _emit_lathe_profile(builder, cx, cy, z_cur, orb_prof, segments=8, material=dome_material)
        z_cur += orb_r * 1.9

    cross_h = max(0.9, height)
    t_thick = max(0.04, cross_h * 0.045)
    # 1. Vertical mast
    _emit_oriented_prism(
        builder, (cx, cy), (1.0, 0.0), (0.0, 1.0),
        s0=-t_thick, s1=t_thick, d0=-t_thick, d1=t_thick,
        z0=z_cur, z1=z_cur + cross_h,
        material=dome_material, tile_w=1.0, tile_h=1.0,
    )
    # 2. Upper short titulus bar
    w_top = cross_h * 0.18
    z_t0 = z_cur + cross_h * 0.80
    _emit_oriented_prism(
        builder, (cx, cy), (1.0, 0.0), (0.0, 1.0),
        s0=-w_top, s1=w_top, d0=-t_thick * 0.85, d1=t_thick * 0.85,
        z0=z_t0, z1=z_t0 + t_thick * 1.8,
        material=dome_material, tile_w=1.0, tile_h=1.0,
    )
    # 3. Main wide crossbeam
    w_mid = cross_h * 0.34
    z_m0 = z_cur + cross_h * 0.56
    _emit_oriented_prism(
        builder, (cx, cy), (1.0, 0.0), (0.0, 1.0),
        s0=-w_mid, s1=w_mid, d0=-t_thick * 0.90, d1=t_thick * 0.90,
        z0=z_m0, z1=z_m0 + t_thick * 2.0,
        material=dome_material, tile_w=1.0, tile_h=1.0,
    )
    # 4. Slanted lower footrest (косая перекладина)
    w_low = cross_h * 0.22
    z_l_mid = z_cur + cross_h * 0.26
    ang = math.radians(24.0)
    tx = math.cos(ang)
    tz = math.sin(ang)
    p_l = (cx - tx * w_low, cy, z_l_mid - tz * w_low)
    p_r = (cx + tx * w_low, cy, z_l_mid + tz * w_low)
    b_off = t_thick * 1.3
    for dy_s in (-t_thick * 0.8, t_thick * 0.8):
        builder.add_quad(
            (p_l[0], cy + dy_s, p_l[2] - b_off),
            (p_r[0], cy + dy_s, p_r[2] - b_off),
            (p_r[0], cy + dy_s, p_r[2] + b_off),
            (p_l[0], cy + dy_s, p_l[2] + b_off),
            material=dome_material,
        )
    builder.add_quad(
        (p_l[0], cy - t_thick * 0.8, p_l[2] + b_off),
        (p_r[0], cy - t_thick * 0.8, p_r[2] + b_off),
        (p_r[0], cy + t_thick * 0.8, p_r[2] + b_off),
        (p_l[0], cy + t_thick * 0.8, p_l[2] + b_off),
        material=dome_material,
    )
    builder.add_quad(
        (p_r[0], cy - t_thick * 0.8, p_r[2] - b_off),
        (p_l[0], cy - t_thick * 0.8, p_l[2] - b_off),
        (p_l[0], cy + t_thick * 0.8, p_l[2] - b_off),
        (p_r[0], cy + t_thick * 0.8, p_r[2] - b_off),
        material=dome_material,
    )
    return z_cur + cross_h


def _emit_drum_and_onion_dome(
    builder: MeshBuilder,
    cx: float,
    cy: float,
    z_base: float,
    drum_r: float,
    drum_h: float,
    dome_r: float,
    dome_h: float,
    *,
    wall_mat: str,
    dome_mat: str,
    lod: int = 0,
    with_cross: bool = True,
    cross_h: float | None = None,
) -> float:
    """Emit a cylindrical/octagonal drum with pilasters, kokoshnik collar, arched windows, onion dome & cross."""
    drum_segs = 16 if lod == 0 else (10 if lod == 1 else 6)
    dome_segs = 24 if lod == 0 else (12 if lod == 1 else 6)
    drum_prof = [
        (drum_r * 1.07, 0.0),
        (drum_r, drum_h * 0.08),
        (drum_r, drum_h * 0.80),
        (drum_r * 1.11, drum_h * 0.85),
        (drum_r * 1.15, drum_h * 0.90),
        (drum_r * 1.06, drum_h * 0.95),
        (drum_r * 1.12, drum_h),
        (drum_r * 0.84, drum_h),
    ]
    _emit_lathe_profile(
        builder, cx, cy, z_base, drum_prof,
        segments=drum_segs, material=wall_mat, uv_scale_u=2.0, smooth=(lod == 0),
    )

    # Narrow arched slit windows + vertical pilasters around the drum on LOD0 & LOD1
    if lod <= 1 and drum_h >= 1.6 and drum_r >= 0.65:
        n_win = 8 if drum_r >= 1.35 else 4
        win_w = min(0.66, 2.0 * math.pi * drum_r / n_win * 0.48)
        win_h = min(2.05, drum_h * 0.56)
        wz0 = z_base + drum_h * 0.19
        uv_w = (
            map_atlas_uv_safe("win_industrial_arch", 0.0, 0.0),
            map_atlas_uv_safe("win_industrial_arch", 1.0, 0.0),
            map_atlas_uv_safe("win_industrial_arch", 1.0, 1.0),
            map_atlas_uv_safe("win_industrial_arch", 0.0, 1.0),
        )
        for k in range(n_win):
            th = 2.0 * math.pi * k / n_win
            nx, ny = math.cos(th), math.sin(th)
            tx, ty = -ny, nx
            wr = drum_r + 0.05
            wx, wy = cx + nx * wr, cy + ny * wr
            hw = 0.5 * win_w
            builder.add_quad(
                (wx - tx * hw, wy - ty * hw, wz0),
                (wx + tx * hw, wy + ty * hw, wz0),
                (wx + tx * hw, wy + ty * hw, wz0 + win_h),
                (wx - tx * hw, wy - ty * hw, wz0 + win_h),
                uvs=uv_w,
                material="bld_atlas_facade",
            )
            if lod == 0:
                # Slim vertical drum pilaster rib midway between windows
                th_p = 2.0 * math.pi * (k + 0.5) / n_win
                pnx, pny = math.cos(th_p), math.sin(th_p)
                ptx, pty = -pny, pnx
                _emit_oriented_prism(
                    builder,
                    (cx + pnx * drum_r, cy + pny * drum_r),
                    (ptx, pty),
                    (pnx, pny),
                    s0=-0.07, s1=0.07, d0=0.0, d1=0.09,
                    z0=z_base + drum_h * 0.06, z1=z_base + drum_h * 0.84,
                    material=wall_mat, tile_w=1.0, tile_h=2.0,
                )

    dome_apex = _emit_onion_dome(
        builder, cx, cy, z_base + drum_h, dome_r, dome_h,
        segments=dome_segs, material=dome_mat, smooth=True,
    )
    if with_cross and lod <= 1:
        ch = cross_h if cross_h is not None else max(1.1, dome_h * 0.62)
        return _emit_orthodox_cross(builder, cx, cy, dome_apex - 0.05, ch, dome_material=dome_mat, include_orb=(lod == 0))
    return dome_apex


def _emit_semicircular_apse(
    builder: MeshBuilder,
    cx: float,
    cy: float,
    z_base: float,
    z_top: float,
    radius: float,
    *,
    wall_mat: str,
    roof_mat: str,
    with_window: bool = True,
) -> None:
    """Emit a semicircular eastern altar apse with cornice, half-dome (конха) roof & arched window."""
    segs = 16
    h = max(1.0, z_top - z_base)
    wall_prof = [
        (radius * 1.04, 0.0),
        (radius, min(0.5, h * 0.12)),
        (radius, max(min(0.5, h * 0.12), h - 0.28)),
        (radius * 1.08, h),
    ]
    _emit_lathe_profile(builder, cx, cy, z_base, wall_prof, segments=segs, material=wall_mat, uv_scale_u=2.0, smooth=True)
    roof_h = max(0.9, radius * 0.78)
    cap_prof = [
        (radius * 1.10 * math.cos(0.5 * math.pi * t / 6.0), roof_h * math.sin(0.5 * math.pi * t / 6.0))
        for t in range(7)
    ]
    _emit_lathe_profile(builder, cx, cy, z_top, cap_prof, segments=segs, material=roof_mat, uv_scale_u=2.0, smooth=True)
    if with_window and radius >= 1.3 and h >= 3.2:
        uv_w = (
            map_atlas_uv_safe("win_industrial_arch", 0.0, 0.0),
            map_atlas_uv_safe("win_industrial_arch", 1.0, 0.0),
            map_atlas_uv_safe("win_industrial_arch", 1.0, 1.0),
            map_atlas_uv_safe("win_industrial_arch", 0.0, 1.0),
        )
        win_w = min(0.95, radius * 0.44)
        win_h = min(2.4, h * 0.46)
        wz0 = z_base + h * 0.28
        for ang in (-0.42, 0.0, 0.42) if radius >= 2.2 else (0.0,):
            nx_a, ny_a = math.cos(ang), math.sin(ang)
            tx_a, ty_a = -ny_a, nx_a
            wx, wy = cx + nx_a * (radius + 0.06), cy + ny_a * (radius + 0.06)
            hw = 0.5 * win_w
            builder.add_quad(
                (wx - tx_a * hw, wy - ty_a * hw, wz0),
                (wx + tx_a * hw, wy + ty_a * hw, wz0),
                (wx + tx_a * hw, wy + ty_a * hw, wz0 + win_h),
                (wx - tx_a * hw, wy - ty_a * hw, wz0 + win_h),
                uvs=uv_w,
                material="bld_atlas_facade",
            )


def _emit_zakomara_row(
    builder: MeshBuilder,
    ring: NDArray[np.float64],
    z_eave: float,
    *,
    wall_mat: str,
    roof_mat: str,
) -> None:
    """Emit crisp classical cornice bands, corner pilasters & compact recessed gable dormers.

    Replaces flat cardboard semicircular zakomary cutouts with authentic molded
    Russian Orthodox baroque eaves, horizontal cornice trim, and subtle recessed
    arched roof dormers matching real Preobrazhensky Cathedral proportions.
    """
    n = ring.shape[0] - 1
    for i in range(n):
        x0, y0 = float(ring[i, 0]), float(ring[i, 1])
        x1, y1 = float(ring[i + 1, 0]), float(ring[i + 1, 1])
        elen = math.hypot(x1 - x0, y1 - y0)
        if elen < 3.5:
            continue
        tx, ty = (x1 - x0) / elen, (y1 - y0) / elen
        nx, ny = ty, -tx
        # Lower frieze band + projecting main cornice band crowning every facade
        _emit_oriented_prism(
            builder, (x0, y0), (tx, ty), (nx, ny),
            s0=-0.04, s1=elen + 0.04, d0=0.0, d1=0.14,
            z0=z_eave - 0.56, z1=z_eave - 0.28,
            material=wall_mat, tile_w=2.8, tile_h=1.0,
        )
        _emit_oriented_prism(
            builder, (x0, y0), (tx, ty), (nx, ny),
            s0=-0.08, s1=elen + 0.08, d0=0.0, d1=0.30,
            z0=z_eave - 0.28, z1=z_eave + 0.06,
            material="bld_pbr_trim_concrete", tile_w=2.8, tile_h=1.0,
        )
        # Corner pilasters at both ends of each facade edge for crisp baroque relief
        for p_s in (0.18, elen - 0.18):
            _emit_oriented_prism(
                builder, (x0, y0), (tx, ty), (nx, ny),
                s0=p_s - 0.20, s1=p_s + 0.20, d0=0.0, d1=0.14,
                z0=z_eave - 4.2, z1=z_eave - 0.28,
                material="bld_pbr_trim_concrete", tile_w=1.8, tile_h=2.4,
            )
        if elen < 7.5:
            continue
        # Compact subtle recessed gable dormers with molded frames & dark smoked arched glazing
        n_dorm = max(1, min(3, round(elen / 7.5)))
        dw_step = elen / n_dorm
        dorm_w = min(1.85, dw_step * 0.30)
        dorm_h = min(1.35, max(0.85, dorm_w * 0.72))
        dorm_d = 0.28
        for k in range(n_dorm):
            s_mid = (k + 0.5) * dw_step
            hw = 0.5 * dorm_w
            # Solid molded dormer body sitting cleanly behind the cornice overhang
            _emit_oriented_prism(
                builder, (x0, y0), (tx, ty), (nx, ny),
                s0=s_mid - hw, s1=s_mid + hw, d0=-0.95, d1=dorm_d * 0.55,
                z0=z_eave + 0.04, z1=z_eave + dorm_h,
                material=wall_mat, tile_w=2.2, tile_h=1.6,
            )
            # Dark recessed glass opening on the front dormer face
            gw = hw * 0.58
            gh = dorm_h * 0.62
            gz0 = z_eave + dorm_h * 0.16
            guv = _glass_uv_quad((i * 5 + k) % 12)
            df = dorm_d * 0.55 + 0.02
            builder.add_quad(
                (x0 + tx * (s_mid - gw) + nx * df, y0 + ty * (s_mid - gw) + ny * df, gz0),
                (x0 + tx * (s_mid + gw) + nx * df, y0 + ty * (s_mid + gw) + ny * df, gz0),
                (x0 + tx * (s_mid + gw) + nx * df, y0 + ty * (s_mid + gw) + ny * df, gz0 + gh),
                (x0 + tx * (s_mid - gw) + nx * df, y0 + ty * (s_mid - gw) + ny * df, gz0 + gh),
                uvs=guv,
                material="bld_glass_interiors",
            )
            # Small pitched metal roof cap crowning the dormer
            cap_w = hw + 0.14
            cap_z = z_eave + dorm_h + 0.34
            _emit_oriented_prism(
                builder, (x0, y0), (tx, ty), (nx, ny),
                s0=s_mid - cap_w, s1=s_mid + cap_w, d0=-1.05, d1=dorm_d * 0.55 + 0.12,
                z0=z_eave + dorm_h, z1=cap_z,
                material=roof_mat, tile_w=2.0, tile_h=2.0,
            )


def _orthodox_church_nave_height(total_h: float, ctype: str) -> float:
    """Decompose OSM church ``height_m`` (apex of dome/cross) into realistic nave wall height."""
    if ctype == "bell_tower":
        return total_h * 0.28
    if total_h >= 12.0:
        return min(16.5, max(6.0, total_h * 0.46))
    return total_h


def _emit_orthodox_church(
    builder: MeshBuilder,
    polygon: Polygon,
    ring: NDArray[np.float64],
    *,
    grammar: BuildingGrammar,
    height_m: float,
    z_skirt: float,
    z_eave: float,
    wall_mat: str,
    roof_mat: str,
    tile_w: float,
    tile_h: float,
    roof_tw: float,
    lod: int,
    ground_z_fn: Callable[[float, float], float] | None = None,
) -> None:
    """Emit multi-typology Russian Orthodox church architecture with far-LOD silhouettes.

    Typologies:
      - ``single_dome``: village single-dome chapel/church with apse, drum, onion dome & cross.
      - ``five_dome``: 5-dome cathedral (пятиглавие) with central + 4 corner drums/domes/crosses.
      - ``tent_roof``: octagonal tent-roof (шатровый) church with tall tapered spire + onion dome.
      - ``bell_tower``: multi-tier bell tower (колокольня) calibrated to real OSM ``height_m``
        (e.g. Shuya Resurrection Cathedral bell tower ~106 m!).
    """
    minx, miny, maxx, maxy = polygon.bounds
    span_x = max(2.0, maxx - minx)
    span_y = max(2.0, maxy - miny)
    min_span = min(span_x, span_y)
    rep = polygon.representative_point()
    rx, ry = float(rep.x), float(rep.y)
    dome_mat = getattr(grammar, "dome_material", "bld_dome_gold")
    ctype = getattr(grammar, "church_typology", "single_dome")
    if ctype == "none":
        ctype = "single_dome"

    if ctype == "bell_tower":
        # Calibrate multi-tier proportions so the cross apex reaches ~height_m (e.g. 106 m in Shuya!).
        base_r = max(1.8, min_span * 0.48)
        total_h = max(12.0, height_m)
        z0 = z_eave - height_m
        t1_top = z0 + total_h * 0.28
        t2_top = z0 + total_h * 0.50
        t3_top = z0 + total_h * 0.68
        spire_top = z0 + total_h * 0.87
        dome_h = total_h * 0.065
        cross_h = max(2.0, total_h * 0.065)

        if lod >= 2:
            # Far-LOD recognizable stepped belltower silhouette!
            builder.add_wall_strip(ring, [z_skirt] * ring.shape[0], [t1_top] * ring.shape[0], material=wall_mat)
            builder.add_roof_triangles(polygon, lambda _x, _y: t1_top, material=roof_mat, up=True)
            _emit_lathe_profile(
                builder, rx, ry, t1_top,
                [(base_r * 0.82, 0.0), (base_r * 0.72, t2_top - t1_top), (base_r * 0.52, t3_top - t1_top), (base_r * 0.14, spire_top - t1_top), (0.04, z0 + total_h - t1_top)],
                segments=6, material=wall_mat,
            )
            return

        # Ground tier + entrance plinth already handled outside; emit upper cornice on ground tier
        builder.add_roof_triangles(polygon, lambda _x, _y: t1_top, material=roof_mat, up=True, tile_size_m=roof_tw)
        tier_specs = (
            (t1_top, t2_top, base_r * 0.78, 8 if lod == 0 else 6),
            (t2_top, t3_top, base_r * 0.58, 8 if lod == 0 else 6),
        )
        for zb, zt, tr, segs in tier_specs:
            # Main belfry tier with projecting cornice collar
            _emit_lathe_profile(
                builder, rx, ry, zb,
                [(tr * 1.06, 0.0), (tr, 0.4), (tr, zt - zb - 0.6), (tr * 1.09, zt - zb - 0.3), (tr * 1.09, zt - zb), (tr * 0.82, zt - zb)],
                segments=segs, material=wall_mat, uv_scale_u=2.0,
            )
            # Arched belfry sound openings + corner pilasters on LOD0
            if lod == 0:
                uv_w = (
                    map_atlas_uv_safe("win_industrial_arch", 0.0, 0.0),
                    map_atlas_uv_safe("win_industrial_arch", 1.0, 0.0),
                    map_atlas_uv_safe("win_industrial_arch", 1.0, 1.0),
                    map_atlas_uv_safe("win_industrial_arch", 0.0, 1.0),
                )
                oh = max(1.8, (zt - zb) * 0.58)
                ow = min(tr * 0.68, 2.6)
                for k in range(4):
                    th = 0.5 * math.pi * k
                    nx_t, ny_t = math.cos(th), math.sin(th)
                    tx_t, ty_t = -ny_t, nx_t
                    wx, wy = rx + nx_t * (tr + 0.07), ry + ny_t * (tr + 0.07)
                    builder.add_quad(
                        (wx - tx_t * ow * 0.5, wy - ty_t * ow * 0.5, zb + (zt - zb) * 0.20),
                        (wx + tx_t * ow * 0.5, wy + ty_t * ow * 0.5, zb + (zt - zb) * 0.20),
                        (wx + tx_t * ow * 0.5, wy + ty_t * ow * 0.5, zb + (zt - zb) * 0.20 + oh),
                        (wx - tx_t * ow * 0.5, wy - ty_t * ow * 0.5, zb + (zt - zb) * 0.20 + oh),
                        uvs=uv_w, material="bld_atlas_facade",
                    )
                    # Corner pilaster between belfry arches
                    th_p = th + 0.25 * math.pi
                    pnx, pny = math.cos(th_p), math.sin(th_p)
                    ptx, pty = -pny, pnx
                    _emit_oriented_prism(
                        builder,
                        (rx + pnx * (tr * 0.96), ry + pny * (tr * 0.96)),
                        (ptx, pty),
                        (pnx, pny),
                        s0=-0.22, s1=0.22, d0=0.0, d1=0.20,
                        z0=zb + 0.35, z1=zt - 0.55,
                        material=wall_mat, tile_w=1.5, tile_h=2.0,
                    )

        # Tapered octagonal spire + small onion dome + orb + Orthodox cross
        spire_segs = 8 if lod == 0 else 6
        _emit_lathe_profile(
            builder, rx, ry, t3_top,
            [(base_r * 0.56, 0.0), (base_r * 0.14, spire_top - t3_top)],
            segments=spire_segs, material=dome_mat, uv_scale_u=1.0,
        )
        dome_r = max(0.7, base_r * 0.24)
        dome_apex = _emit_onion_dome(
            builder, rx, ry, spire_top - 0.15, dome_r, dome_h,
            segments=(24 if lod == 0 else 10), material=dome_mat, smooth=True,
        )
        if lod <= 1:
            _emit_orthodox_cross(builder, rx, ry, dome_apex - 0.05, cross_h, dome_material=dome_mat, include_orb=(lod == 0))
        return

    # Match real Russian Orthodox cathedral roofs (Preobrazhensky Cathedral: royal blue standing-seam metal).
    # Keep green metal only when dome_mat is explicitly green.
    if dome_mat == "bld_dome_green" and roof_mat in {"bld_roof_metal", "bld_pbr_roof_metal"}:
        church_roof_mat = "bld_roof_metal_green"
    elif dome_mat in {"bld_dome_blue", "bld_dome_gold"} and roof_mat in {
        "bld_roof_metal",
        "bld_pbr_roof_metal",
        "bld_roof_metal_blue",
        "bld_roof_metal_green",
        "bld_pbr_roof_slate",
    }:
        church_roof_mat = "bld_pbr_roof_metal_blue"
    else:
        church_roof_mat = roof_mat
    church_roof_tw, _ = material_tile_size(church_roof_mat)

    # Standard nave roof: subtle raised hipped/vaulted cap rising behind the zakomary.
    # ``z_eave`` is already the decomposed nave wall top; ``height_m`` is the full OSM apex height.
    nave_h = _orthodox_church_nave_height(height_m, ctype)
    upper_h = max(3.5, height_m - nave_h)
    roof_h = max(1.2, min(3.8, grammar.roof_height_m))
    vault_h = min(1.25, max(0.55, min_span * 0.075)) if lod == 0 else 0.0
    if vault_h > 0.0:
        max_ext_d = max(1e-6, polygon.exterior.distance(Point(rx, ry)))

        def _lift_church_vault(x: float, y: float) -> float:
            d = polygon.exterior.distance(Point(x, y))
            return z_eave + vault_h * min(1.0, (d / max_ext_d) ** 0.85)

        builder.add_roof_triangles(polygon, _lift_church_vault, material=church_roof_mat, up=True, tile_size_m=church_roof_tw)
    else:
        builder.add_roof_triangles(polygon, lambda _x, _y: z_eave, material=church_roof_mat, up=True, tile_size_m=church_roof_tw)
    drum_deck_z = z_eave + vault_h * 0.42

    if lod == 0:
        # Deep 3D zakomaras along upper eaves + semicircular eastern altar apse(s)
        _emit_zakomara_row(builder, ring, z_eave, wall_mat=wall_mat, roof_mat=church_roof_mat)
        apse_r = max(1.5, min(3.9, min_span * 0.27))
        apse_z0 = max(z_skirt, z_eave - nave_h)
        apse_z1 = z_eave - nave_h * 0.16
        apse_cx = maxx - apse_r * 0.16
        _emit_semicircular_apse(
            builder, apse_cx, ry, apse_z0, apse_z1,
            apse_r, wall_mat=wall_mat, roof_mat=church_roof_mat, with_window=True,
        )
        # Traditional triple eastern apses on five-dome cathedrals
        if ctype == "five_dome" and span_y >= 10.0:
            side_r = max(1.1, apse_r * 0.68)
            side_off_y = min(span_y * 0.30, apse_r + side_r * 0.62)
            for sy in (-1.0, 1.0):
                _emit_semicircular_apse(
                    builder, maxx - side_r * 0.24, ry + sy * side_off_y,
                    apse_z0, apse_z1 - nave_h * 0.12,
                    side_r, wall_mat=wall_mat, roof_mat=church_roof_mat, with_window=True,
                )

    if grammar.landmark == "preobrazhensky":
        from ivanovo2beam.buildings.landmarks import emit_preobrazhensky

        emit_preobrazhensky(
            builder, ring, z_eave, z_eave - nave_h, wall_mat, dome_mat, lod, ground_z_fn,
        )
        return

    if ctype == "tent_roof":
        oct_r = max(1.8, min(4.8, min_span * 0.36))
        oct_h = max(2.2, min(upper_h * 0.30, height_m * 0.22))
        tent_h = max(5.0, min(16.0, max(oct_r * 2.6, upper_h * 0.50)))
        segs = 8 if lod == 0 else 6
        if lod >= 2:
            _emit_lathe_profile(
                builder, rx, ry, z_eave,
                [(oct_r, 0.0), (oct_r * 0.9, oct_h), (0.12, oct_h + tent_h)],
                segments=6, material=church_roof_mat,
            )
            return
        _emit_lathe_profile(
            builder, rx, ry, drum_deck_z,
            [(oct_r, 0.0), (oct_r, oct_h * 0.92), (oct_r * 1.08, oct_h), (oct_r * 0.96, oct_h)],
            segments=segs, material=wall_mat, uv_scale_u=2.0,
        )
        _emit_lathe_profile(
            builder, rx, ry, drum_deck_z + oct_h,
            [(oct_r * 1.05, 0.0), (oct_r * 0.18, tent_h)],
            segments=segs, material=church_roof_mat, uv_scale_u=2.0,
        )
        _emit_drum_and_onion_dome(
            builder, rx, ry, drum_deck_z + oct_h + tent_h - 0.15,
            drum_r=max(0.45, oct_r * 0.19), drum_h=max(0.9, tent_h * 0.14),
            dome_r=max(0.65, oct_r * 0.27), dome_h=max(1.3, tent_h * 0.20),
            wall_mat=wall_mat, dome_mat=dome_mat, lod=lod,
        )
        return

    # Single-dome chapel/church OR 5-dome cathedral (пятиглавие)
    # Allocate remaining upper height (above nave_h) prominently into drum + onion dome + cross.
    main_drum_r = max(1.25, min(3.8, min_span * (0.21 if ctype == "five_dome" else 0.24)))
    main_drum_h = max(2.4, min(max(6.2, upper_h * 0.44), height_m * 0.30 + roof_h * 0.30))
    main_dome_r = main_drum_r * 1.28
    main_dome_h = max(main_dome_r * 1.58, upper_h * 0.36)
    main_cross_h = max(1.6, min(4.2, upper_h * 0.20))

    if lod >= 2:
        # Preserve unmistakable dome silhouette even at far-horizon LOD2!
        _emit_onion_dome(builder, rx, ry, z_eave, main_dome_r, main_drum_h + main_dome_h, segments=6, material=dome_mat)
        if ctype == "five_dome":
            ox_c = max(main_drum_r * 1.75, span_x * 0.27)
            oy_c = max(main_drum_r * 1.75, span_y * 0.27)
            side_r = main_dome_r * 0.56
            side_h = (main_drum_h + main_dome_h) * 0.64
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    px, py = rx + sx * ox_c, ry + sy * oy_c
                    if polygon.contains(Point(px, py)):
                        _emit_onion_dome(builder, px, py, z_eave, side_r, side_h, segments=5, material=dome_mat)
        return

    _emit_drum_and_onion_dome(
        builder, rx, ry, z_eave - 0.10,
        drum_r=main_drum_r, drum_h=main_drum_h,
        dome_r=main_dome_r, dome_h=main_dome_h,
        cross_h=main_cross_h,
        wall_mat=wall_mat, dome_mat=dome_mat, lod=lod,
    )
    if ctype == "five_dome":
        side_drum_r = main_drum_r * 0.54
        side_drum_h = main_drum_h * 0.72
        side_dome_r = side_drum_r * 1.24
        side_dome_h = side_dome_r * 1.58
        side_cross_h = max(1.1, main_cross_h * 0.68)
        ox_c = min(span_x * 0.30, max(main_drum_r + side_dome_r + 0.6, span_x * 0.26))
        oy_c = min(span_y * 0.30, max(main_drum_r + side_dome_r + 0.6, span_y * 0.26))
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                px, py = rx + sx * ox_c, ry + sy * oy_c
                if polygon.buffer(-side_drum_r * 0.3).contains(Point(px, py)) or polygon.contains(Point(px, py)):
                    _emit_drum_and_onion_dome(
                        builder, px, py, z_eave - 0.10,
                        drum_r=side_drum_r, drum_h=side_drum_h,
                        dome_r=side_dome_r, dome_h=side_dome_h,
                        cross_h=side_cross_h,
                        wall_mat=wall_mat, dome_mat=dome_mat, lod=lod,
                    )
        # Attached tall multi-tier tapered baroque western bell tower (колокольня) & perimeter fence
        if max(span_x, span_y) >= 12.0 and lod <= 1:
            bt_r = max(1.8, min(3.6, min_span * 0.21))
            bt_x = minx + bt_r * 0.72
            bt_y = ry
            bt_z0 = max(z_skirt, z_eave - nave_h)
            bt_t1 = z_eave + max(4.2, upper_h * 0.40)
            bt_t2 = bt_t1 + max(4.8, upper_h * 0.38)
            bt_t3 = bt_t2 + max(3.6, upper_h * 0.28)
            bt_spire = bt_t3 + max(3.8, upper_h * 0.30)
            bt_tiers = (
                (bt_z0, bt_t1, bt_r, True),
                (bt_t1, bt_t2, bt_r * 0.80, True),
                (bt_t2, bt_t3, bt_r * 0.58, False),
            )
            for zb_t, zt_t, hw_t, has_belfry in bt_tiers:
                # Main square baroque shaft with molded projecting cornice band & base plinth
                _emit_oriented_prism(
                    builder, (bt_x, bt_y), (1.0, 0.0), (0.0, 1.0),
                    s0=-hw_t, s1=hw_t, d0=-hw_t, d1=hw_t,
                    z0=zb_t, z1=zt_t,
                    material=wall_mat, tile_w=tile_w, tile_h=tile_h,
                )
                # Projecting horizontal cornice collar between tiers
                c_hw = hw_t + 0.26
                _emit_oriented_prism(
                    builder, (bt_x, bt_y), (1.0, 0.0), (0.0, 1.0),
                    s0=-c_hw, s1=c_hw, d0=-c_hw, d1=c_hw,
                    z0=zt_t - 0.38, z1=zt_t + 0.08,
                    material="bld_pbr_trim_concrete", tile_w=2.4, tile_h=1.0,
                )
                # Steep blue metal hip collar skirt transition between tiers
                if lod == 0:
                    _emit_oriented_prism(
                        builder, (bt_x, bt_y), (1.0, 0.0), (0.0, 1.0),
                        s0=-c_hw + 0.04, s1=c_hw - 0.04, d0=-c_hw + 0.04, d1=c_hw - 0.04,
                        z0=zt_t + 0.08, z1=zt_t + 0.28,
                        material=church_roof_mat, tile_w=2.0, tile_h=2.0,
                    )
                # 4-sided recessed dark arched belfry openings + corner pilasters on LOD0
                if lod == 0:
                    tier_h = max(1.0, zt_t - zb_t)
                    open_w = max(0.75, hw_t * 0.72)
                    open_h = max(1.4, tier_h * (0.56 if has_belfry else 0.46))
                    oz0 = zb_t + tier_h * (0.20 if zb_t > bt_z0 + 0.1 else 0.52)
                    if oz0 + open_h < zt_t - 0.45:
                        guv = _glass_uv_quad(2)
                        for k in range(4):
                            th = 0.5 * math.pi * k
                            fnx, fny = math.cos(th), math.sin(th)
                            ftx, fty = -fny, fnx
                            fx, fy = bt_x + fnx * (hw_t + 0.03), bt_y + fny * (hw_t + 0.03)
                            ohw = 0.5 * open_w
                            # Dark recessed belfry sound opening
                            builder.add_quad(
                                (fx - ftx * ohw, fy - fty * ohw, oz0),
                                (fx + ftx * ohw, fy + fty * ohw, oz0),
                                (fx + ftx * ohw, fy + fty * ohw, oz0 + open_h),
                                (fx - ftx * ohw, fy - fty * ohw, oz0 + open_h),
                                uvs=guv, material="bld_glass_interiors",
                            )
                            # Flanking twin pilasters framing each belfry arch
                            for ps in (-hw_t + 0.18, hw_t - 0.18):
                                _emit_oriented_prism(
                                    builder, (bt_x + fnx * hw_t, bt_y + fny * hw_t), (ftx, fty), (fnx, fny),
                                    s0=ps - 0.16, s1=ps + 0.16, d0=0.0, d1=0.14,
                                    z0=zb_t + 0.18, z1=zt_t - 0.38,
                                    material="bld_pbr_trim_concrete", tile_w=1.5, tile_h=2.0,
                                )
            # Tapered royal-blue cupola roof + slender smooth 24-seg gilded cupola + orb + cross
            _emit_lathe_profile(
                builder, bt_x, bt_y, bt_t3 + 0.10,
                [(bt_r * 0.64, 0.0), (bt_r * 0.42, (bt_spire - bt_t3) * 0.45), (bt_r * 0.15, bt_spire - bt_t3)],
                segments=(16 if lod == 0 else 8), material=church_roof_mat, uv_scale_u=1.0, smooth=True,
            )
            bt_dome_r = max(0.55, bt_r * 0.22)
            bt_dome_h = bt_dome_r * 1.75
            bt_dome_mat = "bld_dome_gold" if dome_mat == "bld_dome_blue" else dome_mat
            bt_apex = _emit_onion_dome(
                builder, bt_x, bt_y, bt_spire - 0.12, bt_dome_r, bt_dome_h,
                segments=(24 if lod == 0 else 10), material=bt_dome_mat, smooth=True,
            )
            _emit_orthodox_cross(
                builder, bt_x, bt_y, bt_apex - 0.04, max(1.6, bt_dome_h * 0.90),
                dome_material=bt_dome_mat, include_orb=(lod == 0),
            )
        if lod == 0:
            _emit_church_perimeter_fence(
                builder, polygon, z_base=max(0.0, z_eave - nave_h), pillar_mat=wall_mat,
            )


def _emit_church_perimeter_fence(
    builder: MeshBuilder,
    polygon: Polygon,
    *,
    z_base: float,
    pillar_mat: str = "bld_church_plaster",
    offset_m: float = 4.5,
) -> None:
    """Emit a white brick-and-wrought-iron perimeter church fence around a cathedral footprint."""
    buf = polygon.buffer(offset_m, join_style=2)
    if buf.is_empty:
        return
    if hasattr(buf, "geoms"):
        buf = max(buf.geoms, key=lambda g: g.area)
    coords = np.asarray(buf.exterior.coords, dtype=np.float64)
    if coords.shape[0] < 4:
        return
    fence_h = 1.85
    rail_uv_v0, rail_uv_v1 = map_atlas_uv_safe("fence_wrought_picket", 0.0, 0.0)[1], map_atlas_uv_safe("fence_wrought_picket", 0.0, 1.0)[1]
    n_seg = coords.shape[0] - 1
    for i in range(n_seg):
        x0, y0 = float(coords[i, 0]), float(coords[i, 1])
        x1, y1 = float(coords[i + 1, 0]), float(coords[i + 1, 1])
        elen = math.hypot(x1 - x0, y1 - y0)
        if elen < 1.2:
            continue
        tx, ty = (x1 - x0) / elen, (y1 - y0) / elen
        nx, ny = ty, -tx
        # Low white brick base curb + wrought-iron railing strip
        builder.add_quad(
            (x0, y0, z_base), (x1, y1, z_base), (x1, y1, z_base + 0.55), (x0, y0, z_base + 0.55),
            uvs=((0.0, 0.0), (elen / 2.5, 0.0), (elen / 2.5, 0.35), (0.0, 0.35)),
            material=pillar_mat,
        )
        builder.add_quad(
            (x0, y0, z_base + 0.55), (x1, y1, z_base + 0.55), (x1, y1, z_base + fence_h), (x0, y0, z_base + fence_h),
            uvs=((0.0, rail_uv_v0), (elen / 2.5, rail_uv_v0), (elen / 2.5, rail_uv_v1), (0.0, rail_uv_v1)),
            material="bld_atlas_fence",
        )
        # Corner brick pillar with cap
        _emit_oriented_prism(
            builder, (x0, y0), (tx, ty), (nx, ny),
            s0=-0.22, s1=0.22, d0=-0.22, d1=0.22,
            z0=z_base, z1=z_base + fence_h + 0.32,
            material=pillar_mat, tile_w=1.2, tile_h=1.2,
        )


def _emit_industrial_chimney(
    builder: MeshBuilder,
    polygon: Polygon,
    *,
    z_base: float,
    height_m: float,
    lod: int = 0,
) -> None:
    """Emit a tapered red-and-white banded industrial smokestack (like Ivanovo textile mills)."""
    rep = polygon.representative_point()
    cx, cy = float(rep.x), float(rep.y)
    minx, miny, maxx, maxy = polygon.bounds
    base_r = max(1.1, min(3.8, 0.44 * min(maxx - minx, maxy - miny)))
    top_r = max(0.55, base_r * 0.48)
    total_h = max(16.0, height_m)
    segs = 12 if lod == 0 else (8 if lod == 1 else 6)
    n_bands = 6 if lod <= 1 else 3
    for bi in range(n_bands):
        t0 = bi / n_bands
        t1 = (bi + 1) / n_bands
        r0 = base_r + (top_r - base_r) * t0
        r1 = base_r + (top_r - base_r) * t1
        z0 = z_base + total_h * t0
        z1 = z_base + total_h * t1
        # Upper third uses alternating high-visibility aviation red/white bands
        if bi >= max(1, n_bands - 3) and bi % 2 == 1:
            mat = "bld_plaster_civic"
        else:
            mat = "bld_brick_industrial"
        _emit_lathe_profile(
            builder, cx, cy, z0,
            [(r0, 0.0), (r1, z1 - z0)],
            segments=segs, material=mat, uv_scale_u=2.0,
        )


def _emit_proud_window_box(
    builder: MeshBuilder,
    origin: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
    *,
    s0: float,
    s1: float,
    z0: float,
    z1: float,
    open_w: float,
    open_h: float,
    sill_offset_z: float,
    opening_region: str,
    has_nalichniki: bool,
    trim_region: str = "trim_nalichnik_eaves",
) -> tuple[float, float, float, float]:
    """Emit a lean proud window (or carved nalichnik) directly over a flat wall quad (no wall splitting)."""
    mid_s = 0.5 * (s0 + s1)
    hw = min(0.5 * open_w, max(0.20, 0.5 * (s1 - s0) - 0.14))
    os0 = mid_s - hw
    os1 = mid_s + hw
    oz0 = max(z0 + 0.1, z0 + sill_offset_z)
    oz1 = min(z1 - 0.12, oz0 + open_h)
    if oz1 <= oz0 + 0.25 or os1 <= os0 + 0.25:
        return (mid_s, mid_s, z0, z0)

    ox, oy = origin
    tx, ty = tangent
    nx, ny = normal

    def pt(s: float, d: float, z: float) -> tuple[float, float, float]:
        return (ox + tx * s + nx * d, oy + ty * s + ny * d, z)

    # Main window face sits at +0.04m proud of wall (zero z-fighting, 2 tris!)
    d_win = 0.04
    uv_w = (
        map_atlas_uv_safe(opening_region, 0.0, 0.0),
        map_atlas_uv_safe(opening_region, 1.0, 0.0),
        map_atlas_uv_safe(opening_region, 1.0, 1.0),
        map_atlas_uv_safe(opening_region, 0.0, 1.0),
    )
    builder.add_quad(
        pt(os0, d_win, oz0), pt(os1, d_win, oz0), pt(os1, d_win, oz1), pt(os0, d_win, oz1),
        uvs=uv_w, material="bld_atlas_facade",
    )
    if has_nalichniki:
        _emit_nalichnik_frame(
            builder, origin, tangent, normal,
            os0=os0, os1=os1, oz0=oz0, oz1=oz1,
            depth_m=0.08, trim_region=trim_region,
        )
    return (os0, os1, oz0, oz1)


def _det_mix32(a: int, b: int = 0, c: int = 0) -> int:
    """Pure deterministic 32-bit integer mixer (independent of PYTHONHASHSEED)."""
    h = (
        (int(a) & 0xFFFFFFFF) * 2654435761
        + (int(b) & 0xFFFFFFFF) * 2246822519
        + (int(c) & 0xFFFFFFFF) * 3266489917
        + 0x9E3779B9
    ) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x7FEB352D) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x846CA68B) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def _strip_floor_u_phases(building_seed: int, edge_idx: int, num_floors: int) -> list[float]:
    """Return deterministic per-floor horizontal U-phase offsets in ``{0.0, 0.25, 0.50, 0.75}``.

    Guarantees adjacent floors never share the same 4-bay phase so lit windows
    do not align into repeating identical vertical columns.
    """
    phases: list[float] = []
    prev_bay = -1
    for f_idx in range(max(0, num_floors)):
        h = _det_mix32(building_seed, edge_idx, f_idx)
        bay = h & 3
        if bay == prev_bay:
            bay = (bay + 1 + ((h >> 2) % 3)) & 3
        prev_bay = bay
        phases.append(bay * 0.25)
    return phases


def _emit_lod1_strip_walls(
    builder: MeshBuilder,
    ring: NDArray[np.float64],
    base_z: float,
    levels: int,
    storey_h: float,
    strip_region: str,
    *,
    tile_width_m: float = 12.0,
    building_seed: int = 0,
) -> None:
    """Emit simplified LOD1 per-storey quads mapped cleanly onto ``bld_atlas_strips``."""
    n = ring.shape[0] - 1
    s_accum = 0.0
    for i in range(n):
        x0, y0 = float(ring[i, 0]), float(ring[i, 1])
        x1, y1 = float(ring[i + 1, 0]), float(ring[i + 1, 1])
        elen = math.hypot(x1 - x0, y1 - y0)
        if elen < 1e-6:
            continue
        u0 = s_accum / tile_width_m
        u1 = (s_accum + elen) / tile_width_m
        s_accum += elen
        u_phases = _strip_floor_u_phases(building_seed, i, levels)
        for s_idx in range(levels):
            zb = base_z + s_idx * storey_h
            zt = base_z + (s_idx + 1) * storey_h
            u_shift = u_phases[s_idx]
            uv00 = map_atlas_uv_safe(strip_region, u0 + u_shift, 0.0)
            uv10 = map_atlas_uv_safe(strip_region, u1 + u_shift, 0.0)
            uv11 = map_atlas_uv_safe(strip_region, u1 + u_shift, 1.0)
            uv01 = map_atlas_uv_safe(strip_region, u0 + u_shift, 1.0)
            builder.add_quad(
                (x0, y0, zb),
                (x1, y1, zb),
                (x1, y1, zt),
                (x0, y0, zt),
                uvs=(uv00, uv10, uv11, uv01),
                material="bld_atlas_strips",
            )


def build_procedural_building_mesh(
    ring: NDArray[np.float64],
    *,
    grammar: BuildingGrammar,
    height_m: float,
    holes: Sequence[NDArray[np.float64]] = (),
    min_height_m: float = 0.0,
    skirt_depth_m: float = 0.0,
    lod: int = 0,
    blocked_edges: set[int] | None = None,
    entrance_points_local: Sequence[tuple[float, float, str]] = (),
    ground_z_fn: Callable[[float, float], float] | None = None,
    plaque_slot_idx: int | None = None,
    shop_sign_slot_idx: int | None = None,
    detail_tier: str = "A",
) -> Mesh:
    """Build an expressive procedural Russian building mesh for ``lod`` in ``{0, 1, 2}``.

    Preserves exact irregular/compound/courtyard OSM footprints while aligning
    ridge-based roofs to the building's principal axis and suppressing outward
    appendages on ``blocked_edges`` near roads.
    """
    if height_m <= 0:
        raise ValueError(f"height_m must be positive, got {height_m}")
    if ring.shape[0] < 4:
        raise ValueError(f"ring must be a closed polygon with >= 4 points, got {ring.shape[0]}")

    polygon = Polygon(ring, holes)
    if not polygon.is_valid or polygon.area <= 0:
        raise ValueError("ring does not describe a valid polygon")

    signed_area = float(0.5 * np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1]))
    if signed_area < 0:
        ring = ring[::-1].copy()

    centre_x = _centre(ring[:, 0])
    centre_y = _centre(ring[:, 1])
    offset = np.array([centre_x, centre_y], dtype=np.float64)

    local_ring = ring - offset
    local_holes = [h - offset for h in holes]

    angle = _principal_angle(local_ring)
    # Keep the altar to the east if the longest nave edge changes sides.
    if grammar.landmark == "preobrazhensky" and math.cos(angle) < 0:
        angle += math.pi
    cos_a, sin_a = math.cos(-angle), math.sin(-angle)
    rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)
    aligned_ring = local_ring @ rotation.T
    aligned_holes = [h @ rotation.T for h in local_holes]

    # Map entrance points into aligned frame to pick exact OSM entrance edges
    blocked = blocked_edges or set()
    entrance_edges: set[int] = set()
    if entrance_points_local:
        n_ext = aligned_ring.shape[0] - 1
        for ex, ey, _kind in entrance_points_local:
            al = np.array([ex - centre_x, ey - centre_y], dtype=np.float64) @ rotation.T
            best_i = -1
            best_d = float("inf")
            for i in range(n_ext):
                p0 = aligned_ring[i]
                p1 = aligned_ring[i + 1]
                seg_v = p1 - p0
                seg_l2 = float(seg_v[0] * seg_v[0] + seg_v[1] * seg_v[1])
                if seg_l2 < 1e-6:
                    continue
                t = float(np.clip(np.dot(al - p0, seg_v) / seg_l2, 0.0, 1.0))
                proj = p0 + t * seg_v
                d = float(math.hypot(al[0] - proj[0], al[1] - proj[1]))
                if d < best_d:
                    best_d = d
                    best_i = i
            if best_i >= 0 and best_d <= 2.5:
                entrance_edges.add(best_i)

    if not entrance_edges:
        # Pick longest non-blocked edge (or longest edge overall if all blocked)
        n_ext = aligned_ring.shape[0] - 1
        candidates = []
        for i in range(n_ext):
            elen = float(math.hypot(aligned_ring[i + 1, 0] - aligned_ring[i, 0], aligned_ring[i + 1, 1] - aligned_ring[i, 1]))
            if elen >= 2.2:
                candidates.append((i in blocked, -elen, i))
        if candidates:
            candidates.sort()
            entrance_edges.add(candidates[0][2])

    # The junction of 10 Avgusta and Sheremetevsky is the southern tip in world
    # coordinates, not necessarily vertex zero or the longest edge in the chunk.
    hotel_corner = None
    if grammar.landmark == "central_hotel":
        hotel_corner = int(np.argmin(ring[:-1, 1]))
        entrance_edges = {hotel_corner}
    elif grammar.landmark == "preobrazhensky":
        entrance_edges.clear()  # dedicated west and north portals

    back = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])

    aligned_ground_z: Callable[[float, float], float] | None = None
    if ground_z_fn is not None:
        def _sample_aligned(ax: float, ay: float) -> float:
            wx, wy = back @ np.array([ax, ay], dtype=np.float64)
            return float(ground_z_fn(float(wx) + centre_x, float(wy) + centre_y))

        aligned_ground_z = _sample_aligned

    building_seed = _det_mix32(
        int(round(centre_x * 10.0)),
        int(round(centre_y * 10.0)),
        (ring.shape[0] << 12) ^ int(round(height_m * 10.0)),
    )

    builder = MeshBuilder()
    _build_procedural_body(
        builder,
        aligned_ring,
        aligned_holes,
        grammar=grammar,
        height_m=height_m,
        min_height_m=min_height_m,
        skirt_depth_m=skirt_depth_m,
        lod=lod,
        blocked_edges=blocked,
        entrance_edges=entrance_edges,
        ground_z_fn=aligned_ground_z,
        hotel_corner=hotel_corner,
        building_seed=building_seed,
        plaque_slot_idx=plaque_slot_idx,
        shop_sign_slot_idx=shop_sign_slot_idx,
        detail_tier=detail_tier,
    )
    mesh = builder.build()

    rotated_positions = []
    for x, y, z in mesh.positions:
        wx, wy = back @ np.array([x, y], dtype=np.float64)
        rotated_positions.append((round(float(wx), 4), round(float(wy), 4), z))
    mesh.positions = rotated_positions
    mesh._position_index = {p: i for i, p in enumerate(rotated_positions)}

    rotated_normals = []
    for nx, ny, nz in mesh.normals:
        wnx, wny = back @ np.array([nx, ny], dtype=np.float64)
        rotated_normals.append((round(float(wnx), 5), round(float(wny), 5), nz))
    mesh.normals = rotated_normals
    mesh._normal_index = {n: i for i, n in enumerate(rotated_normals)}

    return mesh


def _build_procedural_body(
    builder: MeshBuilder,
    ring: NDArray[np.float64],
    holes: list[NDArray[np.float64]],
    *,
    grammar: BuildingGrammar,
    height_m: float,
    min_height_m: float,
    skirt_depth_m: float,
    lod: int,
    blocked_edges: set[int],
    entrance_edges: set[int],
    ground_z_fn: Callable[[float, float], float] | None = None,
    hotel_corner: int | None = None,
    building_seed: int = 0,
    plaque_slot_idx: int | None = None,
    shop_sign_slot_idx: int | None = None,
    detail_tier: str = "A",
) -> None:
    """Build LOD0/LOD1/LOD2 Russian architectural geometry in the ridge-aligned frame.

    ``detail_tier="A"`` emits full 3D recessed window bays, mullions, balconies, and
    micro-props for hero urban buildings. ``detail_tier="B"`` keeps the exact same
    BeamNG 0.41 Photo-PBR wall/roof/plinth materials and ``bld_glass_interiors``
    reflective glass but emits continuous walls + lightweight flush framed windows
    (~2 quads/window instead of 22+), cutting triangle count 5-7x.
    """
    is_tier_b = lod == 0 and hotel_corner is None and str(detail_tier or "A").upper() == "B"
    # Collapse material diversity on LOD1 and LOD2 so chunks stay <= 20 draw batches
    if lod >= 2:
        wall_mat = "bld_plaster_civic"
        roof_mat = "bld_plaster_civic"
        plinth_mat = grammar.plinth_material
    elif lod == 1:
        wall_mat = "bld_plaster_civic"
        roof_mat = "bld_roof_tar"
        plinth_mat = grammar.plinth_material
    else:
        pbr_w = getattr(grammar, "pbr_wall_material", None)
        pbr_r = getattr(grammar, "pbr_roof_material", None)
        wall_mat = pbr_w if pbr_w else grammar.wall_material
        roof_mat = pbr_r if pbr_r else grammar.roof_material
        plinth_mat = "bld_pbr_plinth_dark" if pbr_w else grammar.plinth_material
    tile_w, tile_h = material_tile_size(wall_mat)
    roof_tw, _ = material_tile_size(roof_mat)

    z_skirt = min_height_m - skirt_depth_m
    z_eave = min_height_m + height_m
    _urban_plinth_typologies = {
        "commercial_retail",
        "stalinka",
        "khrushchevka_brick",
        "khrushchevka_panel",
        "brezhnevka_panel",
        "modern_residential",
        "civic_public",
    }
    raw_plinth_h = grammar.plinth_height_m
    if hotel_corner is None and grammar.typology in _urban_plinth_typologies and min_height_m <= 0.5 and height_m >= 3.2:
        raw_plinth_h = max(raw_plinth_h, 0.90)
    plinth_h = min(raw_plinth_h, max(0.0, height_m - 1.4)) if lod == 0 or hotel_corner is not None else 0.0
    z_plinth = min_height_m + plinth_h

    polygon = Polygon(ring, holes)
    minx, miny, maxx, maxy = polygon.bounds
    if (
        getattr(grammar, "is_chimney", False)
        or (
            grammar.typology == "industrial_mill"
            and height_m >= 18.0
            and max(maxx - minx, maxy - miny) <= 9.0
        )
    ):
        _emit_industrial_chimney(builder, polygon, z_base=z_skirt, height_m=height_m + skirt_depth_m, lod=lod)
        return
    xs = ring[:, 0]
    ys = ring[:, 1]
    centre_x = _centre(xs)
    centre_y = _centre(ys)
    half_y = max(1e-6, float(np.abs(ys - centre_y).max()))

    roof_shape = grammar.roof_shape
    roof_h = grammar.roof_height_m
    is_ortho_church = grammar.typology == "church" and getattr(grammar, "is_orthodox_church", False)
    if is_ortho_church:
        wall_mat = "bld_pbr_plaster_church" if lod == 0 else "bld_church_plaster"
        tile_w, tile_h = material_tile_size(wall_mat)
    church_ctype = getattr(grammar, "church_typology", "single_dome") if is_ortho_church else "none"
    is_bell_tower = is_ortho_church and church_ctype == "bell_tower"
    church_nave_h = _orthodox_church_nave_height(height_m, church_ctype) if is_ortho_church else height_m
    if lod >= 2:
        if is_ortho_church:
            wall_t = min_height_m + church_nave_h
            builder.add_wall_strip(
                ring, [z_skirt] * ring.shape[0], [wall_t] * ring.shape[0],
                material=wall_mat, is_inner=False, tile_width_m=tile_w, tile_height_m=tile_h,
            )
            _emit_orthodox_church(
                builder, polygon, ring,
                grammar=grammar, height_m=height_m, z_skirt=z_skirt,
                z_eave=(z_eave if is_bell_tower else wall_t),
                wall_mat=wall_mat, roof_mat=roof_mat, tile_w=tile_w, tile_h=tile_h, roof_tw=roof_tw, lod=lod,
            )
            return
        # LOD2 emits a single ultra-cheap 2-material flat silhouette prism
        sil_top = z_eave + (0.45 * roof_h if roof_shape != "flat" and roof_h > 0 else 0.0)
        n_r = ring.shape[0]
        builder.add_wall_strip(
            ring, [z_skirt] * n_r, [sil_top] * n_r,
            material=wall_mat, is_inner=False, tile_width_m=tile_w, tile_height_m=tile_h,
        )
        builder.add_roof_triangles(polygon, lambda _x, _y: sil_top, material=roof_mat, up=True, tile_size_m=roof_tw)
        return

    # Effective main-wall top: bell towers step inward after 28% ground tier;
    # non-bell-tower Orthodox churches cap nave height so drums/onion domes rise prominently!
    wall_top_z = (min_height_m + church_nave_h) if is_ortho_church else z_eave

    # 1. Ground-anchored plinth/skirt strip (underground -3m floor cap omitted cleanly)
    is_house = grammar.typology in {"izba_wood", "house_brick"}
    is_garage = grammar.typology == "garage"
    is_urban_pbr_3d = (
        (lod == 0)
        and (not is_tier_b)
        and (not is_house)
        and (not is_garage)
        and (grammar.typology not in {"church", "place_of_worship_other", "shed"})
        and bool(getattr(grammar, "pbr_wall_material", None))
    )
    is_tier_b_pbr = (
        is_tier_b
        and (not is_garage)
        and (not is_ortho_church)
        and (grammar.typology not in {"place_of_worship_other"})
    )
    use_strip_walls = False
    if lod == 1:
        pass  # LOD1 emits single strip-textured wall directly from z_skirt to z_eave below
    elif z_plinth > z_skirt + 1e-4:
        p_mat = plinth_mat
        ptw, pth = material_tile_size(p_mat)
        n_r = ring.shape[0]
        builder.add_wall_strip(
            ring, [z_skirt] * n_r, [z_plinth] * n_r,
            material=p_mat, is_inner=False, tile_width_m=ptw, tile_height_m=pth,
        )
        for h in holes:
            nh = h.shape[0]
            builder.add_wall_strip(
                h, [z_skirt] * nh, [z_plinth] * nh,
                material=p_mat, is_inner=True, tile_width_m=ptw, tile_height_m=pth,
            )

    # 2. Main walls [z_plinth .. wall_top_z]
    upper_h = max(0.2, wall_top_z - z_plinth)
    upper_spans = None
    if hotel_corner is not None:
        from ivanovo2beam.buildings.landmarks import emit_hotel_corner

        upper_spans = emit_hotel_corner(
            builder, ring, hotel_corner, z_skirt, z_plinth, wall_top_z, grammar, lod,
        )
    if lod == 1 and not upper_spans:
        if is_ortho_church or is_garage:
            builder.add_wall_strip(
                ring, [z_skirt] * ring.shape[0], [wall_top_z] * ring.shape[0],
                material=wall_mat, is_inner=False, tile_width_m=tile_w, tile_height_m=tile_h,
            )
        else:
            levels_l1 = min(4, max(1, grammar.levels))
            sh_l1 = (wall_top_z - z_skirt) / levels_l1
            _emit_lod1_strip_walls(
                builder,
                ring,
                z_skirt,
                levels_l1,
                sh_l1,
                grammar.strip_region,
                building_seed=building_seed,
            )
    elif lod == 0:
        # LOD0: TRUE 3D recessed windows + reflective glass + BeamNG 2K scanned PBR walls!
        n_ext = ring.shape[0] - 1
        levels_0 = (
            1
            if is_bell_tower
            else (max(1, min(2, round(church_nave_h / 4.2))) if is_ortho_church else max(1, grammar.levels))
        )
        sh_0 = upper_h / levels_0
        s_edge_accum = 0.0
        is_apt = grammar.typology in {"khrushchevka_brick", "khrushchevka_panel", "stalinka", "brezhnevka_panel", "modern_residential"}
        is_house = grammar.typology in {"izba_wood", "house_brick"}
        is_brick_wall = "brick" in wall_mat
        frame_style = getattr(grammar, "pbr_frame_style", "white")
        frame_mat_default = {
            "dark": "bld_pbr_frame_dark",
            "wood": "bld_pbr_frame_wood",
        }.get(frame_style, "bld_pbr_frame_white")
        reveal_mat = "bld_pbr_trim_concrete"
        eff_plaque_idx = (building_seed % 16) if plaque_slot_idx is None else (plaque_slot_idx % 16)
        eff_sign_idx = (building_seed % 16) if shop_sign_slot_idx is None else (shop_sign_slot_idx % 16)
        use_strip_walls = False
        max_edge_len = max(
            (math.hypot(float(ring[k + 1, 0] - ring[k, 0]), float(ring[k + 1, 1] - ring[k, 1])) for k in range(n_ext)),
            default=0.0,
        )

        for i in range(n_ext):
            x0, y0 = float(ring[i, 0]), float(ring[i, 1])
            x1, y1 = float(ring[i + 1, 0]), float(ring[i + 1, 1])
            elen = math.hypot(x1 - x0, y1 - y0)
            if elen < 1e-6:
                continue
            tx, ty = (x1 - x0) / elen, (y1 - y0) / elen
            nx, ny = ty, -tx
            origin = (x0, y0)
            edge_blocked = i in blocked_edges
            is_ground_volume = min_height_m <= 0.5
            is_ent_edge = is_ground_volume and (i in entrance_edges)
            upper_span = upper_spans.get(i) if upper_spans else None

            # On steep downhill facades where local ground drops > 1.25 m below z_plinth,
            # extend dark grounded plinth + walk-out storefront strip down cleanly.
            if is_urban_pbr_3d and ground_z_fn is not None and is_ground_volume and elen >= 2.2:
                e_gz_min = min(
                    float(ground_z_fn(x0, y0)),
                    float(ground_z_fn(0.5 * (x0 + x1), 0.5 * (y0 + y1))),
                    float(ground_z_fn(x1, y1)),
                )
                if z_plinth - e_gz_min > 1.25:
                    z_wo_bot = max(z_skirt + 0.15, e_gz_min + 0.55)
                    if z_plinth - z_wo_bot >= 0.70:
                        u0 = s_edge_accum / tile_w
                        u1 = (s_edge_accum + elen) / tile_w
                        off_wo = 0.008
                        builder.add_quad(
                            (x0 + nx * off_wo, y0 + ny * off_wo, z_wo_bot),
                            (x1 + nx * off_wo, y1 + ny * off_wo, z_wo_bot),
                            (x1 + nx * off_wo, y1 + ny * off_wo, z_plinth),
                            (x0 + nx * off_wo, y0 + ny * off_wo, z_plinth),
                            uvs=((u0, 0.0), (u1, 0.0), (u1, (z_plinth - z_wo_bot) / 2.2), (u0, (z_plinth - z_wo_bot) / 2.2)),
                            material="bld_pbr_plinth_dark",
                        )

            # Non-3D-recessed buildings (izbas, wooden houses, garages, sheds, Orthodox churches)
            # emit their continuous PBR/atlas wall quad first.
            if not is_urban_pbr_3d:
                u0 = s_edge_accum / tile_w
                u1 = (s_edge_accum + elen) / tile_w
                v0 = (z_plinth - z_skirt) / tile_h
                v1 = (wall_top_z - z_skirt) / tile_h
                builder.add_quad(
                    (x0, y0, z_plinth), (x1, y1, z_plinth), (x1, y1, wall_top_z), (x0, y0, wall_top_z),
                    uvs=((u0, v0), (u1, v0), (u1, v1), (u0, v1)),
                    material=wall_mat,
                )

            if is_garage:
                # Garages emit rows of weathered metal garage doors — ZERO residential windows!
                if elen >= 2.8 and is_ent_edge and not edge_blocked:
                    n_doors = max(1, min(12, int(elen / 3.4)))
                    dbw = elen / n_doors
                    dw = min(2.65, dbw - 0.35)
                    dh = min(2.20, upper_h - 0.20)
                    if dh >= 1.5 and dw >= 1.4:
                        for d_idx in range(n_doors):
                            ds0 = d_idx * dbw
                            ds1 = (d_idx + 1) * dbw
                            _emit_proud_window_box(
                                builder, origin, (tx, ty), (nx, ny),
                                s0=ds0, s1=ds1, z0=z_plinth, z1=wall_top_z,
                                open_w=dw, open_h=dh, sill_offset_z=0.05,
                                opening_region="door_garage_metal", has_nalichniki=False,
                            )
                s_edge_accum += elen
                continue

            if elen < (5.0 if is_ortho_church else 2.2) or upper_h < 1.9:
                if is_urban_pbr_3d:
                    u0 = s_edge_accum / tile_w
                    u1 = (s_edge_accum + elen) / tile_w
                    v0 = (z_plinth - z_skirt) / tile_h
                    v1 = (wall_top_z - z_skirt) / tile_h
                    builder.add_quad(
                        (x0, y0, z_plinth), (x1, y1, z_plinth), (x1, y1, wall_top_z), (x0, y0, wall_top_z),
                        uvs=((u0, v0), (u1, v0), (u1, v1), (u0, v1)),
                        material=wall_mat,
                    )
                s_edge_accum += elen
                continue

            if is_ortho_church:
                max_bays = 3
                eff_bay_w = max(4.8, float(grammar.bay_width_m))
            else:
                max_bays = 4 if is_house else (10 if grammar.typology == "industrial_mill" else 16)
                eff_bay_w = max(3.5, float(grammar.bay_width_m)) if is_urban_pbr_3d else float(grammar.bay_width_m)
            n_bays = max(1, min(max_bays, int(elen / eff_bay_w)))
            bw = elen / n_bays
            ent_bays: set[int] = set()
            if is_ent_edge:
                if i == hotel_corner:
                    ent_bays = {0}
                elif is_apt and n_bays >= 5:
                    ent_bays = {b for b in range(1, n_bays - 1) if b % 4 == 2}
                    if not ent_bays:
                        ent_bays = {n_bays // 2}
                else:
                    ent_bays = {n_bays // 2}

            for s_idx in range(levels_0):
                zb = z_plinth + s_idx * sh_0
                zt = z_plinth + (s_idx + 1) * sh_0
                is_storefront_row = (
                    s_idx == 0
                    and is_ground_volume
                    and bool(grammar.ground_window_region or grammar.typology == "commercial_retail")
                )
                row_wall_mat = (
                    "bld_pbr_plinth_dark"
                    if (is_urban_pbr_3d and is_storefront_row and not edge_blocked)
                    else wall_mat
                )
                row_tw, row_th = material_tile_size(row_wall_mat)
                row_start, row_bays = 0.0, n_bays
                if upper_span is not None and s_idx >= 2:
                    row_start, row_end = upper_span
                    row_bays = max(1, round((row_end - row_start) / eff_bay_w))
                    bw = (row_end - row_start) / row_bays
                for b_idx in range(row_bays):
                    bs0 = row_start + b_idx * bw
                    bs1 = row_start + (b_idx + 1) * bw
                    if is_tier_b_pbr:
                        # Tier-B lightweight Photo-PBR: continuous wall quad already emitted;
                        # emit 1 flush glass quad + 1 slim exterior sill (zero recessed reveals / mullions).
                        g_hash = _det_mix32(building_seed, i * 17 + s_idx, b_idx * 13 + 7)
                        if s_idx == 0 and b_idx in ent_bays:
                            open_w = min(1.25 if is_apt else 1.05, bw - 0.40)
                            open_h = min(zt - zb - 0.30, 2.15)
                            sill_off = 0.05
                            glass_cell = 12 if is_storefront_row else 8
                            emit_sill = False
                        elif is_storefront_row:
                            open_w = min(bw - 0.42, max(1.60, bw * 0.72))
                            open_h = min(zt - zb - 0.65, max(1.60, (zt - zb) * 0.68))
                            sill_off = 0.30
                            glass_cell = 12 + (g_hash & 3)
                            emit_sill = True
                        else:
                            open_w = min(bw - 0.56, max(0.95, float(grammar.window_width_m)))
                            open_h = min(zt - zb - 0.50, max(1.00, float(grammar.window_height_m)))
                            sill_off = max(0.50, min(0.95, float(grammar.window_sill_m)))
                            glass_cell = g_hash % 12
                            emit_sill = True
                        _emit_lightweight_pbr_window_bay(
                            builder, origin, (tx, ty), (nx, ny),
                            s0=bs0, s1=bs1, z0=zb, z1=zt,
                            open_w=open_w, open_h=open_h, sill_offset_z=sill_off,
                            sill_material="bld_pbr_frame_dark",
                            glass_cell_idx=glass_cell,
                            emit_sill=emit_sill,
                        )
                        continue
                    if is_urban_pbr_3d:
                        # Compute deterministic varied apartment/storefront cell in bld_glass_interiors
                        g_hash = _det_mix32(building_seed, i * 17 + s_idx, b_idx * 13 + 7)
                        if is_storefront_row:
                            glass_cell = 12 + (g_hash & 3)
                            open_w = min(bw - 0.42, max(1.85, bw * 0.78))
                            open_h = min(zt - zb - 0.65, max(1.80, (zt - zb) * 0.72))
                            sill_off = 0.28
                            win_recess = 0.28
                            win_frame = "bld_pbr_frame_dark"
                            win_panes = 3 if open_w >= 2.1 else 2
                            win_transom = open_h >= 2.1
                        else:
                            glass_cell = g_hash % 12
                            open_w = min(bw - 0.56, max(1.10, float(grammar.window_width_m)))
                            open_h = min(zt - zb - 0.56, max(1.15, float(grammar.window_height_m)))
                            sill_off = max(0.55, min(0.95, float(grammar.window_sill_m)))
                            win_recess = 0.22
                            win_frame = frame_mat_default
                            win_panes = 3 if (grammar.typology in {"stalinka", "industrial_mill", "civic_soviet"} and open_w >= 1.55) else 2
                            win_transom = grammar.typology in {"stalinka", "civic_soviet", "industrial_mill"}

                        if s_idx == 0 and b_idx in ent_bays:
                            # Ground-floor entrance door recessed in PBR wall + grounded canopy/steps
                            ent_dw = min(1.38 if is_apt or grammar.typology in {"commercial_retail", "civic_soviet"} else 1.15, bw - 0.45)
                            ent_dh = min(2.25, (zt - zb) - 0.35)
                            os0, os1, oz0, oz1 = _emit_3d_recessed_window_bay(
                                builder, origin, (tx, ty), (nx, ny),
                                s_edge_offset=s_edge_accum, s0=bs0, s1=bs1, z0=zb, z1=zt,
                                min_base_z=z_skirt, open_w=ent_dw, open_h=ent_dh,
                                sill_offset_z=0.05, recess_m=0.28,
                                wall_material=row_wall_mat, tile_w=row_tw, tile_h=row_th,
                                frame_material="bld_pbr_frame_dark", reveal_material=reveal_mat,
                                sill_material="bld_pbr_plinth_dark",
                                glass_cell_idx=12 if is_storefront_row else 8,
                                panes_x=2, has_transom=True, emit_lintel_cap=False,
                                edge_blocked=edge_blocked,
                            )
                            if not edge_blocked and os1 > os0:
                                s_mid = 0.5 * (bs0 + bs1)
                                ent_x = x0 + tx * s_mid
                                ent_y = y0 + ty * s_mid
                                if ground_z_fn is not None and min_height_m <= 0.1:
                                    sampled_gz = float(ground_z_fn(ent_x, ent_y))
                                    clamped_gz = max(z_skirt + 0.30, min(z_eave - 2.60, sampled_gz))
                                    door_floor_z = clamped_gz + 0.14
                                    porch_ground_base = min(clamped_gz - 0.75, z_skirt)
                                    z_door_top_canopy = door_floor_z + 2.25
                                else:
                                    door_floor_z = min_height_m + min(plinth_h, 0.20)
                                    porch_ground_base = z_skirt
                                    z_door_top_canopy = max(door_floor_z + 2.05, oz1)
                                if grammar.has_canopy:
                                    _emit_canopy_kozyrek(
                                        builder, origin, (tx, ty), (nx, ny),
                                        os0=os0, os1=os1, z_floor=door_floor_z,
                                        z_door_top=z_door_top_canopy,
                                        z_ground_base=porch_ground_base,
                                    )
                        elif s_idx >= 1 and b_idx in ent_bays and is_apt and not edge_blocked:
                            # Tall stairwell landing window shifted slightly for Soviet pod'ezd rhythm
                            _emit_3d_recessed_window_bay(
                                builder, origin, (tx, ty), (nx, ny),
                                s_edge_offset=s_edge_accum, s0=bs0, s1=bs1, z0=zb, z1=zt,
                                min_base_z=z_skirt, open_w=min(1.15, bw - 0.45),
                                open_h=min(zt - zb - 0.40, grammar.window_height_m * 1.18),
                                sill_offset_z=0.35, recess_m=0.22,
                                wall_material=row_wall_mat, tile_w=row_tw, tile_h=row_th,
                                frame_material="bld_pbr_frame_dark", reveal_material=reveal_mat,
                                sill_material="bld_pbr_frame_dark",
                                glass_cell_idx=2 if (s_idx % 2 == 0) else 8,  # stairwell usually dark/blinds
                                panes_x=2, has_transom=True, emit_lintel_cap=is_brick_wall,
                            )
                        else:
                            # Standard TRUE 3D recessed window / ground-floor retail display window
                            _emit_3d_recessed_window_bay(
                                builder, origin, (tx, ty), (nx, ny),
                                s_edge_offset=s_edge_accum, s0=bs0, s1=bs1, z0=zb, z1=zt,
                                min_base_z=z_skirt, open_w=open_w, open_h=open_h,
                                sill_offset_z=sill_off, recess_m=win_recess,
                                wall_material=row_wall_mat, tile_w=row_tw, tile_h=row_th,
                                frame_material=win_frame, reveal_material=reveal_mat,
                                sill_material="bld_pbr_frame_dark",
                                glass_cell_idx=glass_cell,
                                panes_x=win_panes, has_transom=win_transom,
                                emit_lintel_cap=(grammar.typology in {"stalinka", "civic_soviet"}) and not is_storefront_row,
                                edge_blocked=edge_blocked,
                            )

                        # Real varied 3D balconies on upper residential floors (skip corner/entrance bays & narrow slab end walls)
                        is_slab_end_wall = (max_edge_len >= 16.0) and (elen < max_edge_len * 0.55)
                        if grammar.has_balconies and 1 <= s_idx <= min(12, levels_0 - 1) and not edge_blocked and not is_slab_end_wall and elen >= 6.5 and b_idx not in ent_bays:
                            emit_bal = (
                                ((b_idx + s_idx) % 2 == 0)
                                if grammar.balcony_pattern == "alternating"
                                else (b_idx % 3 != 0)
                            )
                            if emit_bal:
                                bal_hash = _det_mix32(building_seed, i * 29 + s_idx, b_idx * 19 + 3)
                                bal_var = 3 if grammar.typology == "stalinka" else (bal_hash % 3)
                                _emit_balcony(
                                    builder, origin, (tx, ty), (nx, ny),
                                    s0=bs0, s1=bs1, z_floor=zb, storey_h=sh_0,
                                    balcony_region=grammar.balcony_region,
                                    variant=bal_var,
                                    wall_mat=wall_mat,
                                    glass_cell_idx=bal_hash % 12,
                                )
                            elif getattr(grammar, "has_ac_units", False) and ((b_idx * 7 + s_idx * 3 + i) % 7 == 0):
                                _emit_ac_unit(
                                    builder, origin, (tx, ty), (nx, ny),
                                    s_center=0.5 * (bs0 + bs1) + bw * 0.28,
                                    z_base=zb + 0.55,
                                )
                        continue

                    # Legacy proud-box path (wooden izbas, brick cottages, Orthodox churches)
                    if s_idx == 0 and b_idx in ent_bays:
                        dw = min(2.6 if grammar.typology == "garage" else (1.30 if is_apt else 1.05), bw - 0.30)
                        dh = min(2.25, (zt - zb) - 0.18)
                        s_mid = 0.5 * (bs0 + bs1)
                        ent_x = x0 + tx * s_mid
                        ent_y = y0 + ty * s_mid
                        if ground_z_fn is not None and min_height_m <= 0.1:
                            sampled_gz = float(ground_z_fn(ent_x, ent_y))
                            clamped_gz = max(z_skirt + 0.30, min(z_eave - 2.60, sampled_gz))
                            step_rise = 0.28 if grammar.has_porch else 0.12
                            door_floor_z = clamped_gz + step_rise
                            dh = min(dh, max(1.90, z_eave - door_floor_z - 0.25))
                            porch_ground_base = min(clamped_gz - 0.75, z_skirt)
                        else:
                            step_rise = min(plinth_h, 0.32 if grammar.has_porch else 0.18)
                            door_floor_z = min_height_m + step_rise
                            porch_ground_base = z_skirt
                        door_top_lim = max(door_floor_z + dh + 0.16, zt)
                        os0, os1, oz0, oz1 = _emit_proud_window_box(
                            builder, origin, (tx, ty), (nx, ny),
                            s0=bs0, s1=bs1, z0=door_floor_z - 0.04, z1=door_top_lim,
                            open_w=dw, open_h=dh, sill_offset_z=0.04,
                            opening_region=grammar.door_region, has_nalichniki=False,
                        )
                        if not edge_blocked and os1 > os0:
                            if grammar.has_porch:
                                _emit_porch_kryltso(
                                    builder, origin, (tx, ty), (nx, ny),
                                    os0=os0, os1=os1, z_floor=door_floor_z, z_door_top=oz1,
                                    wall_material=wall_mat,
                                    z_ground_base=porch_ground_base,
                                )
                            elif grammar.has_canopy:
                                _emit_canopy_kozyrek(
                                    builder, origin, (tx, ty), (nx, ny),
                                    os0=os0, os1=os1, z_floor=door_floor_z, z_door_top=oz1,
                                    z_ground_base=porch_ground_base,
                                )
                    elif s_idx >= 1 and b_idx in ent_bays and is_apt and not edge_blocked:
                        _emit_proud_window_box(
                            builder, origin, (tx, ty), (nx, ny),
                            s0=bs0, s1=bs1, z0=zb, z1=zt,
                            open_w=min(1.15, bw - 0.35), open_h=min(zt - zb - 0.25, grammar.window_height_m * 1.2),
                            sill_offset_z=0.30, opening_region=grammar.stairwell_region, has_nalichniki=False,
                        )
                    elif bw >= (min(0.85, grammar.window_width_m) if is_ortho_church else grammar.window_width_m) + 0.30 and (zt - zb) >= grammar.window_height_m + 0.30:
                        win_reg = (
                            grammar.ground_window_region
                            if (s_idx == 0 and grammar.ground_window_region)
                            else grammar.window_region
                        )
                        _emit_proud_window_box(
                            builder, origin, (tx, ty), (nx, ny),
                            s0=bs0, s1=bs1, z0=zb, z1=zt,
                            open_w=(min(0.85, grammar.window_width_m) if is_ortho_church else grammar.window_width_m), open_h=grammar.window_height_m,
                            sill_offset_z=(0.45 if (s_idx == 0 and grammar.ground_window_region) else grammar.window_sill_m),
                            opening_region=win_reg,
                            has_nalichniki=(grammar.has_nalichniki and not edge_blocked),
                            trim_region=grammar.trim_region,
                        )

            # Vertical corner downspouts (водосточные трубы) on multi-storey urban blocks (Tier A only)
            if upper_span is None and not is_tier_b and getattr(grammar, "has_downspouts", False) and not edge_blocked and elen >= 6.0 and is_ground_volume:
                _emit_downspout(
                    builder, origin, (tx, ty), (nx, ny),
                    s_pos=0.22, z0=z_plinth, z1=wall_top_z,
                )
            # Crisp blue/white Russian enamel house/street address plaque beside entrance corner (Tier A only)
            if not is_tier_b and getattr(grammar, "has_street_plaque", False) and is_ent_edge and not edge_blocked and elen >= 6.0:
                _emit_house_plaque(
                    builder, origin, (tx, ty), (nx, ny),
                    s_pos=0.45, z_base=min(wall_top_z - 0.5, z_plinth + 2.35),
                    plaque_idx=eff_plaque_idx,
                )

            # Protruding dark plinth/tsokol coping collar for crisp base shadow line (Tier A only)
            if not is_tier_b and is_ground_volume and not edge_blocked and plinth_h >= 0.30 and elen >= 3.0 and (
                is_apt or grammar.typology in {"commercial_retail", "civic_soviet", "industrial_mill", "church"}
            ):
                _emit_oriented_prism(
                    builder, origin, (tx, ty), (nx, ny),
                    s0=0.0, s1=elen, d0=0.0, d1=0.09,
                    z0=max(z_skirt, z_plinth - 0.14), z1=z_plinth + 0.02,
                    material=plinth_mat, tile_w=2.4, tile_h=1.0,
                )

            # Projecting horizontal belt course separating ground storey from upper floors
            if (
                is_urban_pbr_3d
                and is_ground_volume
                and not edge_blocked
                and levels_0 >= 3
                and elen >= 5.0
            ):
                _emit_oriented_prism(
                    builder, origin, (tx, ty), (nx, ny),
                    s0=-0.03, s1=elen + 0.03, d0=0.0, d1=0.14,
                    z0=z_plinth + sh_0 - 0.10, z1=z_plinth + sh_0 + 0.06,
                    material="bld_pbr_trim_concrete", tile_w=2.6, tile_h=1.0,
                )

            # Projecting roofline cornice band (карниз) under flat-roof parapet
            if (
                not edge_blocked
                and grammar.roof_shape == "flat"
                and grammar.levels >= 3
                and elen >= 4.0
                and grammar.typology in {
                    "khrushchevka_brick", "khrushchevka_panel", "stalinka",
                    "brezhnevka_panel", "modern_residential", "commercial_retail", "civic_soviet",
                }
            ):
                _emit_oriented_prism(
                    builder, origin, (tx, ty), (nx, ny),
                    s0=-0.05, s1=elen + 0.05, d0=0.0, d1=0.34,
                    z0=z_eave - 0.28, z1=z_eave + 0.05,
                    material="bld_pbr_trim_concrete" if is_urban_pbr_3d else "bld_atlas_facade",
                    atlas_region=(None if is_urban_pbr_3d else "trim_concrete_cornice"),
                    tile_w=2.8, tile_h=1.0,
                )

            # Vertical pilasters on Ivanovo red-brick textile mills, stalinkas, civic & Orthodox churches (Tier A only)
            if not is_tier_b and grammar.has_pilasters and not edge_blocked and n_bays >= 2 and elen >= 8.0:
                pil_mat = "bld_pbr_trim_concrete" if (is_urban_pbr_3d and grammar.typology in {"stalinka", "civic_soviet"}) else wall_mat
                for b_idx in range(1, n_bays):
                    ps = b_idx * bw
                    _emit_oriented_prism(
                        builder, origin, (tx, ty), (nx, ny),
                        s0=ps - 0.16, s1=ps + 0.16, d0=0.0, d1=0.14, z0=z_plinth, z1=wall_top_z,
                        material=pil_mat, tile_w=tile_w, tile_h=tile_h,
                    )
            # Ground-floor commercial storefronts: crisp modern 2020s Russian fascia signboard(s) + dark awning (Tier A only)
            if (hotel_corner is None or upper_span is not None) and not is_tier_b and is_ground_volume and (grammar.has_fascia or (grammar.ground_window_region and levels_0 >= 2)) and not edge_blocked and elen >= 4.0:
                f_z_ground = z_plinth
                fz1 = min(z_eave, z_plinth + sh_0)
                if ground_z_fn is not None and not is_urban_pbr_3d:
                    e_mid_gz = float(ground_z_fn(0.5 * (x0 + x1), 0.5 * (y0 + y1)))
                    e_mid_gz = max(z_skirt + 0.30, min(z_eave - 2.70, e_mid_gz))
                    if e_mid_gz < z_plinth - 0.55:
                        f_z_ground = max(z_skirt + 0.35, e_mid_gz + 0.25)
                        fz1 = min(fz1, max(f_z_ground + 2.65, e_mid_gz + 3.15))
                    elif e_mid_gz > z_plinth + 0.25:
                        f_z_ground = e_mid_gz
                        fz1 = min(z_eave - 0.08, max(fz1, f_z_ground + 2.85))
                sign_reg = getattr(grammar, "shop_sign_region", None)
                if sign_reg and (is_ent_edge or grammar.typology == "commercial_retail" or elen >= 10.0):
                    if not is_ent_edge and sign_reg in _SHOP_SIGN_CYCLE:
                        s_i = (_SHOP_SIGN_CYCLE.index(sign_reg) + i) % len(_SHOP_SIGN_CYCLE)
                        edge_sign = _SHOP_SIGN_CYCLE[s_i]
                    else:
                        edge_sign = sign_reg
                    _emit_shop_fascia_and_awning(
                        builder,
                        origin,
                        (tx, ty),
                        (nx, ny),
                        edge_len=elen,
                        z_ground=f_z_ground,
                        z_top=fz1,
                        primary_sign_region=edge_sign,
                        sign_slot_idx=(eff_sign_idx if is_ent_edge else (eff_sign_idx + i) % 16),
                        use_v2_signs=True,
                    )
                else:
                    _emit_oriented_prism(
                        builder, origin, (tx, ty), (nx, ny),
                        s0=0.2, s1=elen - 0.2, d0=0.0, d1=0.09, z0=max(f_z_ground + 1.8, fz1 - 0.40), z1=fz1,
                        material="bld_pbr_trim_concrete" if is_urban_pbr_3d else "bld_atlas_facade",
                        atlas_region=(None if is_urban_pbr_3d else "trim_concrete_cornice"),
                        tile_w=2.8, tile_h=1.0,
                    )
            s_edge_accum += elen

    # Inner courtyard walls
    if lod < 2:
        inner_base = z_plinth if lod == 0 else z_skirt
        inner_mat = "bld_atlas_strips" if lod == 1 else ("bld_plaster_civic" if use_strip_walls else wall_mat)
        for h in holes:
            nh = h.shape[0]
            builder.add_wall_strip(
                h, [inner_base] * nh, [z_eave] * nh,
                material=inner_mat, is_inner=True, tile_width_m=tile_w, tile_height_m=tile_h,
            )

    # 3. Orthodox churches (multi-typology domes/belltowers with far-LOD silhouettes!)
    if is_ortho_church:
        _emit_orthodox_church(
            builder, polygon, ring,
            grammar=grammar, height_m=height_m, z_skirt=z_skirt,
            z_eave=(z_eave if is_bell_tower else wall_top_z),
            wall_mat=wall_mat, roof_mat=roof_mat, tile_w=tile_w, tile_h=tile_h, roof_tw=roof_tw, lod=lod,
            ground_z_fn=ground_z_fn,
        )
        return

    # 3b. Roof + Gable Attics + Overhangs + Rooftop Features
    trim_wall_mat = "bld_atlas_strips" if lod == 1 else ("bld_plaster_civic" if use_strip_walls else wall_mat)
    is_multistory_urban = (
        grammar.levels >= 3
        and grammar.typology in {
            "khrushchevka_brick",
            "khrushchevka_panel",
            "stalinka",
            "brezhnevka_panel",
            "modern_residential",
            "civic_soviet",
            "commercial_retail",
            "industrial_mill",
            "industrial_warehouse",
        }
    )
    if roof_shape == "flat" or roof_h <= 0.0:
        builder.add_roof_triangles(polygon, lambda _x, _y: z_eave, material=roof_mat, up=True, tile_size_m=roof_tw)
        if lod == 0 and (grammar.has_parapet or is_multistory_urban):
            parapet_h = grammar.parapet_height_m if (grammar.has_parapet and grammar.parapet_height_m > 0.05) else 0.42
            pz1 = z_eave + parapet_h
            n_r = ring.shape[0]
            builder.add_wall_strip(
                ring, [z_eave] * n_r, [pz1] * n_r,
                material=trim_wall_mat, is_inner=False, tile_width_m=tile_w, tile_height_m=tile_h,
            )
            # Thin inner parapet rim + coping cap so it reads crisply from street & aerial views
            inner_parapet = polygon.buffer(-0.28, join_style="mitre")
            if isinstance(inner_parapet, Polygon) and not inner_parapet.is_empty and inner_parapet.area > 4.0:
                ip_ring = np.asarray(inner_parapet.exterior.coords, dtype=np.float64)
                if footprint_ring_area_signed(ip_ring) < 0:
                    ip_ring = ip_ring[::-1].copy()
                nip = ip_ring.shape[0]
                builder.add_wall_strip(
                    ip_ring, [z_eave] * nip, [pz1] * nip,
                    material=trim_wall_mat, is_inner=True, tile_width_m=tile_w, tile_height_m=tile_h,
                )
                if is_multistory_urban:
                    parapet_cap = polygon.difference(inner_parapet)
                    for cap_poly in _iter_polygons(parapet_cap):
                        builder.add_roof_triangles(
                            cap_poly, lambda _x, _y: pz1,
                            material=("bld_pbr_trim_concrete" if is_urban_pbr_3d else "bld_plinth_stone"),
                            up=True, tile_size_m=2.0,
                        )
        if lod == 0 and not is_tier_b and (
            grammar.has_rooftop_penthouse
            or is_multistory_urban
            or (grammar.levels >= 2 and polygon.area >= 180.0 and grammar.typology in {"commercial_retail", "civic_soviet"})
        ):
            _emit_rooftop_superstructures(
                builder,
                polygon,
                z_base=z_eave,
                wall_mat=trim_wall_mat,
                roof_mat=roof_mat,
                tile_w=tile_w,
                tile_h=tile_h,
                roof_tw=roof_tw,
                emit_penthouse=(grammar.has_rooftop_penthouse or grammar.levels >= 4 or grammar.typology == "industrial_mill"),
            )
        return

    # Pitched roofs: determine overhang polygon for LOD0
    roof_poly = polygon
    if lod == 0 and grammar.eaves_overhang_m > 0.05 and not holes:
        try:
            ov = polygon.buffer(grammar.eaves_overhang_m, join_style="mitre").simplify(0.15, preserve_topology=True)
            if isinstance(ov, Polygon) and ov.is_valid and ov.area > polygon.area:
                roof_poly = ov
        except Exception:
            roof_poly = polygon

    if roof_shape == "skillion":
        span_y = max(1e-6, maxy - miny)

        def lift_skillion(_x: float, y: float) -> float:
            t = (y - miny) / span_y
            return z_eave + min(roof_h, 2.5) * min(1.0, max(0.0, t))

        wall_tops = [lift_skillion(ring[i, 0], ring[i, 1]) for i in range(ring.shape[0])]
        builder.add_wall_strip(
            ring, [z_eave] * ring.shape[0], wall_tops,
            material=trim_wall_mat, is_inner=False, tile_width_m=tile_w, tile_height_m=tile_h,
        )
        builder.add_roof_triangles(roof_poly, lift_skillion, material=roof_mat, up=True, tile_size_m=roof_tw)
        return

    if roof_shape in {"hip", "church_cupola"}:
        half_x = max(1e-6, float(np.abs(xs - centre_x).max()))
        ridge_half = max(0.0, half_x - half_y)
        candidates = (
            [(centre_x - ridge_half, centre_y), (centre_x, centre_y), (centre_x + ridge_half, centre_y)]
            if ridge_half > 1e-3
            else [(centre_x, centre_y)]
        )
        ridge_pts = [
            pt
            for pt in candidates
            if polygon.contains(Point(pt)) and polygon.exterior.distance(Point(pt)) > 1e-3
        ]
        if not ridge_pts:
            rep = polygon.representative_point()
            ridge_pts = [(float(rep.x), float(rep.y))]
        max_dist = max(1e-6, max(polygon.exterior.distance(Point(pt)) for pt in ridge_pts))
        rminx, rminy, rmaxx, rmaxy = roof_poly.bounds
        cut_ys = sorted({rminy - 1.0, *(float(pt[1]) for pt in ridge_pts), rmaxy + 1.0})
        cut_xs = sorted({rminx - 1.0, *(float(pt[0]) for pt in ridge_pts), rmaxx + 1.0})

        def lift_hip(x: float, y: float) -> float:
            d = polygon.exterior.distance(Point(x, y))
            if not polygon.contains(Point(x, y)):
                return z_eave - 0.10
            return z_eave + roof_h * min(1.0, d / max_dist)

        for ix in range(len(cut_xs) - 1):
            for iy in range(len(cut_ys) - 1):
                clipped = roof_poly.intersection(box(cut_xs[ix], cut_ys[iy], cut_xs[ix + 1], cut_ys[iy + 1]))
                for cell in _iter_polygons(clipped):
                    builder.add_roof_triangles(cell, lift_hip, material=roof_mat, up=True, tile_size_m=roof_tw)

        if roof_shape == "church_cupola" and lod == 0:
            rep = polygon.representative_point()
            rx, ry = float(rep.x), float(rep.y)
            drum_r = max(1.2, min(2.6, min(maxx - minx, maxy - miny) * 0.18))
            drum_z0 = z_eave + roof_h * 0.65
            drum_z1 = drum_z0 + max(1.8, roof_h * 1.1)
            _emit_oriented_prism(
                builder, (rx, ry), (1.0, 0.0), (0.0, 1.0),
                s0=-drum_r, s1=drum_r, d0=-drum_r, d1=drum_r, z0=drum_z0, z1=drum_z1,
                material=wall_mat, tile_w=tile_w, tile_h=tile_h,
            )
            # Tapered tent spire (4-sided pyramid)
            tip_z = drum_z1 + max(1.8, drum_r * 1.6)
            c00 = (rx - drum_r * 1.1, ry - drum_r * 1.1, drum_z1)
            c10 = (rx + drum_r * 1.1, ry - drum_r * 1.1, drum_z1)
            c11 = (rx + drum_r * 1.1, ry + drum_r * 1.1, drum_z1)
            c01 = (rx - drum_r * 1.1, ry + drum_r * 1.1, drum_z1)
            apex = (rx, ry, tip_z)
            builder.mesh.add_triangle(c00, c10, apex, material=roof_mat)
            builder.mesh.add_triangle(c10, c11, apex, material=roof_mat)
            builder.mesh.add_triangle(c11, c01, apex, material=roof_mat)
            builder.mesh.add_triangle(c01, c00, apex, material=roof_mat)
        elif lod == 0 and (grammar.has_chimney or (is_house and maxx - minx >= 4.5 and maxy - miny >= 4.5)):
            chim_mat = "bld_roof_metal" if (grammar.typology == "izba_wood" and int(abs(centre_x * 10.0)) % 3 == 1) else "bld_brick_residential"
            _emit_chimney(builder, polygon, z_eave + roof_h * 0.65, z_eave + roof_h + 0.85, chim_mat)
        elif lod == 0 and is_multistory_urban:
            _emit_vent_shaft(builder, float(centre_x), float(centre_y), z_eave + roof_h * 0.65, z_eave + roof_h + 0.65)
        return

    # Gable or Clerestory roof
    def lift_gable(_x: float, y: float) -> float:
        t = abs(y - centre_y) / half_y
        if t > 1.0:
            return z_eave - roof_h * (t - 1.0) * 0.5
        return z_eave + roof_h * (1.0 - t)

    split_ring = _split_ring_at_y(ring, centre_y)
    n_split = split_ring.shape[0]
    attic_tops = [max(z_eave, lift_gable(split_ring[i, 0], split_ring[i, 1])) for i in range(n_split)]
    if lod == 1:
        # Map LOD1 gable attics into solid-wall bottom margin of strip_region to avoid an extra batch
        u_att = map_atlas_uv_safe(grammar.strip_region, 0.0, 0.04)
        for k in range(n_split - 1):
            x0, y0 = float(split_ring[k, 0]), float(split_ring[k, 1])
            x1, y1 = float(split_ring[k + 1, 0]), float(split_ring[k + 1, 1])
            t0, t1 = attic_tops[k], attic_tops[k + 1]
            if max(t0, t1) <= z_eave + 1e-4:
                continue
            builder.add_quad(
                (x0, y0, z_eave), (x1, y1, z_eave), (x1, y1, t1), (x0, y0, t0),
                uvs=(u_att, u_att, u_att, u_att), material="bld_atlas_strips",
            )
    else:
        builder.add_wall_strip(
            split_ring, [z_eave] * n_split, attic_tops,
            material=trim_wall_mat, is_inner=False, tile_width_m=tile_w, tile_height_m=tile_h,
        )
    rminx, rminy, rmaxx, rmaxy = roof_poly.bounds
    north = roof_poly.intersection(box(rminx - 1.0, centre_y, rmaxx + 1.0, rmaxy + 1.0))
    south = roof_poly.intersection(box(rminx - 1.0, rminy - 1.0, rmaxx + 1.0, centre_y))
    for half in (north, south):
        for p in _iter_polygons(half):
            builder.add_roof_triangles(p, lift_gable, material=roof_mat, up=True, tile_size_m=roof_tw)

    if roof_shape == "clerestory" and lod == 0:
        # Raised longitudinal monitor lantern for Ivanovo textile mills
        mon_hw = max(0.8, min(2.4, half_y * 0.30))
        mon_hl = max(2.0, (maxx - minx) * 0.36)
        mon_z0 = z_eave + roof_h * 0.65
        mon_z1 = z_eave + roof_h + 1.15
        _emit_oriented_prism(
            builder, (centre_x, centre_y), (1.0, 0.0), (0.0, 1.0),
            s0=-mon_hl, s1=mon_hl, d0=-mon_hw, d1=mon_hw, z0=mon_z0, z1=mon_z1,
            material="bld_atlas_facade", atlas_region="win_industrial_arch", tile_w=3.2,
        )
        _emit_oriented_prism(
            builder, (centre_x, centre_y), (1.0, 0.0), (0.0, 1.0),
            s0=-mon_hl - 0.25, s1=mon_hl + 0.25, d0=-mon_hw - 0.25, d1=mon_hw + 0.25, z0=mon_z1, z1=mon_z1 + 0.25,
            material=roof_mat, tile_w=roof_tw, tile_h=roof_tw,
        )

    if lod == 0 and (grammar.has_chimney or (is_house and maxx - minx >= 4.5 and maxy - miny >= 4.5)):
        chim_mat = "bld_roof_metal" if (grammar.typology == "izba_wood" and int(abs(centre_x * 10.0)) % 3 == 1) else "bld_brick_residential"
        _emit_chimney(builder, polygon, z_eave + roof_h * 0.75, z_eave + roof_h + 0.85, chim_mat)
    elif lod == 0 and is_multistory_urban and maxx - minx >= 6.0 and maxy - miny >= 5.0:
        _emit_vent_shaft(builder, float(centre_x), float(centre_y), z_eave + roof_h * 0.72, z_eave + roof_h + 0.65)


def _emit_vent_shaft(
    builder: MeshBuilder,
    rx: float,
    ry: float,
    z0: float,
    z1: float,
    half_w: float = 0.32,
) -> None:
    """Emit a compact rooftop ventilation shaft with galvanized metal cap."""
    _emit_oriented_prism(
        builder, (rx, ry), (1.0, 0.0), (0.0, 1.0),
        s0=-half_w, s1=half_w, d0=-half_w, d1=half_w, z0=z0, z1=z1,
        material="bld_plinth_stone", tile_w=1.5, tile_h=1.2,
    )
    cap_hw = half_w + 0.09
    _emit_oriented_prism(
        builder, (rx, ry), (1.0, 0.0), (0.0, 1.0),
        s0=-cap_hw, s1=cap_hw, d0=-cap_hw, d1=cap_hw, z0=z1, z1=z1 + 0.14,
        material="bld_roof_metal", tile_w=1.5, tile_h=1.5,
    )


def _emit_rooftop_superstructures(
    builder: MeshBuilder,
    polygon: Polygon,
    *,
    z_base: float,
    wall_mat: str,
    roof_mat: str,
    tile_w: float,
    tile_h: float,
    roof_tw: float,
    emit_penthouse: bool,
) -> None:
    """Emit elevator machine rooms/penthouses and ventilation shafts on flat roofs."""
    minx, miny, maxx, maxy = polygon.bounds
    span_x = maxx - minx
    span_y = maxy - miny
    if span_x < 6.0 or span_y < 6.0:
        return
    safe_poly = polygon.buffer(-1.6)
    if not isinstance(safe_poly, Polygon) or safe_poly.is_empty:
        safe_poly = polygon

    rep = safe_poly.representative_point()
    rx, ry = float(rep.x), float(rep.y)

    if emit_penthouse:
        ph_pts: list[tuple[float, float]] = [(rx, ry)]
        if span_x > 20.0:
            c1 = (minx + span_x * 0.28, ry)
            c2 = (minx + span_x * 0.72, ry)
            pts_multi = [p for p in (c1, c2) if safe_poly.contains(Point(p))]
            if pts_multi:
                ph_pts = pts_multi
        for px, py in ph_pts:
            _emit_oriented_prism(
                builder, (px, py), (1.0, 0.0), (0.0, 1.0),
                s0=-1.45, s1=1.45, d0=-1.45, d1=1.45, z0=z_base, z1=z_base + 2.15,
                material=wall_mat, tile_w=tile_w, tile_h=tile_h,
            )
            _emit_oriented_prism(
                builder, (px, py), (1.0, 0.0), (0.0, 1.0),
                s0=-1.60, s1=1.60, d0=-1.60, d1=1.60, z0=z_base + 2.15, z1=z_base + 2.30,
                material=roof_mat, tile_w=roof_tw, tile_h=roof_tw,
            )

    # Ventilation shafts distributed along the roof interior
    vent_candidates = [
        (minx + span_x * 0.22, miny + span_y * 0.50),
        (minx + span_x * 0.50, miny + span_y * 0.50),
        (minx + span_x * 0.78, miny + span_y * 0.50),
    ]
    emitted_vents = 0
    for vx, vy in vent_candidates:
        if emit_penthouse and abs(vx - rx) < 2.2 and abs(vy - ry) < 2.2:
            continue
        if safe_poly.contains(Point(vx, vy)):
            _emit_vent_shaft(builder, vx, vy, z_base, z_base + 0.85)
            emitted_vents += 1
            if emitted_vents >= 2 and span_x < 18.0:
                break
    if emitted_vents == 0:
        vx, vy = (rx + 2.2, ry) if (emit_penthouse and safe_poly.contains(Point(rx + 2.2, ry))) else (rx, ry)
        if not emit_penthouse or (vx, vy) != (rx, ry):
            _emit_vent_shaft(builder, vx, vy, z_base, z_base + 0.85)


def _emit_chimney(
    builder: MeshBuilder,
    polygon: Polygon,
    z0: float,
    z1: float,
    material: str,
) -> None:
    """Emit a brick or metal chimney with flue cap rising cleanly through the roof slope."""
    rep = polygon.representative_point()
    rx, ry = float(rep.x) + 0.4, float(rep.y) + 0.3
    hw = 0.20 if material == "bld_roof_metal" else 0.28
    _emit_oriented_prism(
        builder, (rx, ry), (1.0, 0.0), (0.0, 1.0),
        s0=-hw, s1=hw, d0=-hw, d1=hw, z0=z0, z1=z1,
        material=material, tile_w=1.2, tile_h=1.2,
    )
    cap_hw = hw + 0.08
    _emit_oriented_prism(
        builder, (rx, ry), (1.0, 0.0), (0.0, 1.0),
        s0=-cap_hw, s1=cap_hw, d0=-cap_hw, d1=cap_hw, z0=z1, z1=z1 + 0.12,
        material="bld_roof_metal", tile_w=1.2, tile_h=1.2,
    )


def footprint_ring_area_signed(ring: NDArray[np.float64]) -> float:
    """Return signed 2D area of a closed ring."""
    x = ring[:, 0]
    y = ring[:, 1]
    return float(0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


# ---------------------------------------------------------------------------
# COLLADA 1.4.1 Export
# ---------------------------------------------------------------------------


def _format_floats(values: list[float], decimals: int = 3) -> str:
    """Format a float array compactly and deterministically."""
    fmt = f"{{:.{decimals}f}}"
    return " ".join(fmt.format(v).rstrip("0").rstrip(".") or "0" for v in values)


def _build_geometry_xml(
    geom_id: str,
    mesh: Mesh,
    mat_list: Sequence[str],
) -> str:
    """Serialize one visual ``<geometry>`` block for a :class:`Mesh`."""
    positions = _format_floats([c for p in mesh.positions for c in p], decimals=2)
    normals = _format_floats([c for n in mesh.normals for c in n], decimals=2)

    has_uvs = bool(mesh.uvs)
    if not has_uvs:
        uvs_str = "0 0"
        uv_count = 1
    else:
        uvs_str = _format_floats([c for uv in mesh.uvs for c in uv], decimals=3)
        uv_count = len(mesh.uvs)

    triangles_by_mat: dict[str, list[int]] = {}
    default_mat = mat_list[0]
    for idx, _tri in enumerate(mesh.triangles):
        m = mesh.triangle_materials[idx] if idx < len(mesh.triangle_materials) else default_mat
        if m not in mat_list:
            m = default_mat
        triangles_by_mat.setdefault(m, []).append(idx)

    triangles_xml = []
    for mat in mat_list:
        indices = triangles_by_mat.get(mat, [])
        if not indices:
            continue
        p_entries = []
        for tri_idx in indices:
            tri = mesh.triangles[tri_idx]
            uv_indices = (
                mesh.triangle_uvs[tri_idx]
                if tri_idx < len(mesh.triangle_uvs)
                else (0, 0, 0)
            )
            for corner_idx in range(3):
                vi, ni = tri[corner_idx]
                uvi = uv_indices[corner_idx] if has_uvs else 0
                p_entries.append(f"{vi} {ni} {uvi}")
        p_text = " ".join(p_entries)
        triangles_xml.append(
            f"""        <triangles material="{escape(mat)}" count="{len(indices)}">
          <input semantic="VERTEX" source="#{escape(geom_id)}-vertices" offset="0"/>
          <input semantic="NORMAL" source="#{escape(geom_id)}-normals" offset="1"/>
          <input semantic="TEXCOORD" source="#{escape(geom_id)}-map1" offset="2" set="0"/>
          <p>{p_text}</p>
        </triangles>"""
        )

    triangles_str = "\n".join(triangles_xml)
    return f"""    <geometry id="{escape(geom_id)}" name="{escape(geom_id)}">
      <mesh>
        <source id="{escape(geom_id)}-positions">
          <float_array id="{escape(geom_id)}-positions-array" count="{len(mesh.positions) * 3}">{positions}</float_array>
          <technique_common>
            <accessor source="#{escape(geom_id)}-positions-array" count="{len(mesh.positions)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{escape(geom_id)}-normals">
          <float_array id="{escape(geom_id)}-normals-array" count="{len(mesh.normals) * 3}">{normals}</float_array>
          <technique_common>
            <accessor source="#{escape(geom_id)}-normals-array" count="{len(mesh.normals)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{escape(geom_id)}-map1">
          <float_array id="{escape(geom_id)}-map1-array" count="{uv_count * 2}">{uvs_str}</float_array>
          <technique_common>
            <accessor source="#{escape(geom_id)}-map1-array" count="{uv_count}" stride="2">
              <param name="S" type="float"/><param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="{escape(geom_id)}-vertices">
          <input semantic="POSITION" source="#{escape(geom_id)}-positions"/>
        </vertices>
{triangles_str}
      </mesh>
    </geometry>"""


def mesh_to_dae_xml(
    mesh: Mesh,
    *,
    name: str,
    material_name: str | None = None,
    materials: Sequence[str] | None = None,
    colour: tuple[float, float, float] = (0.7, 0.7, 0.7),
    collision_mesh: Mesh | None = None,
    nulldetail_px: int | None = None,
    lod_meshes: Sequence[tuple[int, Mesh]] | None = None,
) -> str:
    """Serialise a mesh (or multi-tier LOD meshes) as a BeamNG-compatible COLLADA 1.4.1 document.

    Supports multiple materials, texture coordinates (map1), optional simplified
    ``Colmesh-1`` physics geometry, multi-tier Torque3D ``_a<px>`` LODs, and
    ``nulldetail`` LOD culling.
    """
    active_lods: list[tuple[int, Mesh]]
    if lod_meshes:
        active_lods = [(int(px), m) for px, m in lod_meshes if m.triangles]
    else:
        active_lods = [(12, mesh)]
    if not active_lods:
        active_lods = [(12, mesh)]

    if materials is None:
        if material_name:
            mat_list = [material_name]
        else:
            seen_mats: set[str] = set()
            mat_list = []
            for _px, lod_m in active_lods:
                for m in lod_m.unique_materials():
                    if m not in seen_mats:
                        seen_mats.add(m)
                        mat_list.append(m)
            if not mat_list:
                mat_list = ["default"]
    else:
        mat_list = list(materials)

    r, g, b = colour

    effects_xml = []
    materials_xml = []
    for mat in mat_list:
        effects_xml.append(
            f"""    <effect id="{escape(mat)}-effect">
      <profile_COMMON>
        <technique sid="common">
          <lambert>
            <emission>
              <color sid="emission">0 0 0 1</color>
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
            f"""    <material id="{escape(mat)}" name="{escape(mat)}">
      <instance_effect url="#{escape(mat)}-effect"/>
    </material>"""
        )

    instance_materials_xml = "\n".join(
        f'              <instance_material symbol="{escape(mat)}" target="#{escape(mat)}"/>'
        for mat in mat_list
    )

    effects_str = "\n".join(effects_xml)
    materials_str = "\n".join(materials_xml)

    vis_geoms_xml: list[str] = []
    vis_nodes_xml: list[str] = []
    for idx, (px, lod_m) in enumerate(active_lods):
        geom_id = f"{name}-mesh" if idx == 0 else f"{name}-lod{idx}-mesh"
        vis_geoms_xml.append(_build_geometry_xml(geom_id, lod_m, mat_list))
        vis_node_name = f"{escape(name)}_a{px}"
        vis_nodes_xml.append(
            f"""          <node id="{vis_node_name}" name="{vis_node_name}" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{escape(geom_id)}" name="{vis_node_name}">
              <bind_material>
                <technique_common>
{instance_materials_xml}
                </technique_common>
              </bind_material>
            </instance_geometry>
          </node>"""
        )
    geoms_str = "\n".join(vis_geoms_xml)

    col_geom_xml = ""
    col_node_xml = ""
    if collision_mesh is not None and collision_mesh.triangles and collision_mesh.positions:
        c_pos = _format_floats([c for p in collision_mesh.positions for c in p], decimals=2)
        c_norm = _format_floats([c for n in collision_mesh.normals for c in n], decimals=2)
        c_p = " ".join(
            f"{tri[corner_i][0]} {tri[corner_i][1]}"
            for tri in collision_mesh.triangles
            for corner_i in range(3)
        )
        col_geom_xml = f"""
    <geometry id="{escape(name)}-colmesh" name="{escape(name)}-colmesh">
      <mesh>
        <source id="{escape(name)}-colmesh-positions">
          <float_array id="{escape(name)}-colmesh-positions-array" count="{len(collision_mesh.positions) * 3}">{c_pos}</float_array>
          <technique_common>
            <accessor source="#{escape(name)}-colmesh-positions-array" count="{len(collision_mesh.positions)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{escape(name)}-colmesh-normals">
          <float_array id="{escape(name)}-colmesh-normals-array" count="{len(collision_mesh.normals) * 3}">{c_norm}</float_array>
          <technique_common>
            <accessor source="#{escape(name)}-colmesh-normals-array" count="{len(collision_mesh.normals)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="{escape(name)}-colmesh-vertices">
          <input semantic="POSITION" source="#{escape(name)}-colmesh-positions"/>
        </vertices>
        <triangles count="{len(collision_mesh.triangles)}">
          <input semantic="VERTEX" source="#{escape(name)}-colmesh-vertices" offset="0"/>
          <input semantic="NORMAL" source="#{escape(name)}-colmesh-normals" offset="1"/>
          <p>{c_p}</p>
        </triangles>
      </mesh>
    </geometry>"""
        col_node_xml = f"""
          <node id="Colmesh-1" name="Colmesh-1" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{escape(name)}-colmesh" name="Colmesh-1"/>
          </node>"""

    if col_node_xml or nulldetail_px is not None or len(active_lods) > 1:
        null_xml = (
            f"""
        <node id="nulldetail{nulldetail_px}" name="nulldetail{nulldetail_px}" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>"""
            if nulldetail_px is not None
            else ""
        )
        nodes_joined = "\n".join(vis_nodes_xml)
        visual_scene_xml = f"""      <node id="base00" name="base00" type="NODE">
        <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        <node id="start01" name="start01" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
{nodes_joined}{col_node_xml}
        </node>{null_xml}
      </node>"""
    else:
        visual_scene_xml = f"""      <node id="{escape(name)}" name="{escape(name)}" type="NODE">
        <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        <instance_geometry url="#{escape(name)}-mesh" name="{escape(name)}">
          <bind_material>
            <technique_common>
{instance_materials_xml}
            </technique_common>
          </bind_material>
        </instance_geometry>
      </node>"""

    return f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <asset>
    <contributor>
      <author>ivanovo2beam</author>
      <authoring_tool>ivanovo2beam building generator</authoring_tool>
    </contributor>
    <created>{_FIXED_TIMESTAMP}</created>
    <modified>{_FIXED_TIMESTAMP}</modified>
    <unit name="meter" meter="1"/>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_effects>
{effects_str}
  </library_effects>
  <library_images/>
  <library_materials>
{materials_str}
  </library_materials>
  <library_geometries>
{geoms_str}{col_geom_xml}
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
{visual_scene_xml}
    </visual_scene>
  </library_visual_scenes>
  <scene>
    <instance_visual_scene url="#Scene"/>
  </scene>
</COLLADA>
"""


def write_dae(
    path: Path,
    mesh: Mesh,
    *,
    name: str,
    material_name: str | None = None,
    materials: Sequence[str] | None = None,
    colour: tuple[float, float, float] = (0.7, 0.7, 0.7),
    collision_mesh: Mesh | None = None,
    nulldetail_px: int | None = None,
    lod_meshes: Sequence[tuple[int, Mesh]] | None = None,
) -> int:
    """Write a mesh (or multi-LOD mesh tuple list) as a COLLADA file."""
    if not mesh.triangles and not (lod_meshes and any(m.triangles for _, m in lod_meshes)):
        raise ValueError(f"refusing to write an empty mesh for {name!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    xml = mesh_to_dae_xml(
        mesh,
        name=name,
        material_name=material_name,
        materials=materials,
        colour=colour,
        collision_mesh=collision_mesh,
        nulldetail_px=nulldetail_px,
        lod_meshes=lod_meshes,
    )
    path.write_text(xml, encoding="utf-8")
    return len(xml)
