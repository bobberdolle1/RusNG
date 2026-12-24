"""Photo-matched Ivanovo details, in the building mesh's ridge-aligned frame."""

from __future__ import annotations

import math
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from ivanovo2beam.buildings.mesh import (
    MeshBuilder,
    _emit_3d_recessed_window_bay,
    _emit_drum_and_onion_dome,
    _emit_lathe_profile,
    _emit_lod1_strip_walls,
    _emit_onion_dome,
    _emit_oriented_prism,
    _emit_orthodox_cross,
    _glass_uv_quad,
    map_atlas_uv_safe,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from ivanovo2beam.buildings.grammar import BuildingGrammar

type _XY = tuple[float, float]

_X = (1.0, 0.0)
_SOUTH = (0.0, -1.0)
_BLUE = "bld_pbr_roof_metal_blue"
_GOLD = "bld_dome_gold"
_DARK = "bld_pbr_frame_dark"
_RED = "bld_pbr_plaster_oxide"
_WHITE = "bld_pbr_plaster_church"


def emit_hotel_corner(
    builder: MeshBuilder, ring: NDArray[np.float64], corner: int, skirt: float, base: float,
    eave: float, grammar: BuildingGrammar, lod: int,
) -> dict[int, tuple[float, float]]:
    """Return the uncut upper wall spans. The two lower storeys remain full width."""
    previous = (corner - 1) % (len(ring) - 1)
    storey = (eave - base) / grammar.levels
    sill = base + 2 * storey
    spans = {}
    depth = 1.28
    # Intersect the inward offsets rather than approximating the OSM corner as 90 degrees.
    a, b = ring[corner] - ring[previous], ring[corner + 1] - ring[corner]
    a /= math.hypot(*a)
    b /= math.hypot(*b)
    mitre = depth * (a[0] * b[1] - a[1] * b[0]) / (1.0 + a @ b)
    for i, bays, width in ((previous, 3, 10.6), (corner, 4, 13.4)):
        length = math.dist(ring[i], ring[i + 1])
        width = min(width, length - 3.0)
        starts = i == corner
        spans[i] = (width, length) if starts else (0.0, length - width)
        tangent = tuple(b if starts else a)
        normal = (tangent[1], -tangent[0])
        x, y = ring[corner]

        def pt(s, d, z, x=x, y=y, tangent=tangent, normal=normal):
            return (x + tangent[0] * s + normal[0] * d, y + tangent[1] * s + normal[1] * d, z)

        left, right = (0.0, width) if starts else (-width, 0.0)
        inner_left = left + mitre if starts else left
        inner_right = right if starts else right - mitre
        back = pt(0, -depth, 0)[:2]
        # Vertical red return at the transition to the uncut grey wing.
        end = right if starts else left
        d0, d1 = (-depth, 0.0) if starts else (0.0, -depth)
        builder.add_quad(pt(end, d0, sill), pt(end, d1, sill), pt(end, d1, eave), pt(end, d0, eave),
                         material=_RED, uvs=((0, 0), (0.4, 0), (0.4, 3.5), (0, 3.5)))
        bw = (inner_right - inner_left) / bays
        for floor in range(2, grammar.levels):
            z = base + floor * storey
            for j in range(bays):
                s = inner_left + bw * j
                corner_bay = j == (0 if starts else bays - 1)
                window_w = bw * (0.88 if corner_bay else 0.59)
                cell = (floor * 3 + j) % 12
                if lod == 0:
                    _emit_3d_recessed_window_bay(
                        builder, back, tangent, normal, s_edge_offset=0, s0=s, s1=s + bw,
                        z0=z, z1=z + storey, min_base_z=base, open_w=window_w, open_h=storey * 0.75,
                        sill_offset_z=0.38, recess_m=0.21, wall_material=_RED, tile_w=3.6, tile_h=3.2,
                        reveal_material=_RED, frame_material=_DARK, sill_material=_DARK, glass_cell_idx=cell,
                        panes_x=4 if corner_bay else 2, has_transom=True,
                    )
                else:
                    s0, s1 = s + (bw - window_w) / 2, s + (bw + window_w) / 2
                    d = -depth + 0.025
                    builder.add_quad(pt(s0, d, z + 0.38), pt(s1, d, z + 0.38),
                                     pt(s1, d, z + storey - 0.35), pt(s0, d, z + storey - 0.35),
                                     material="bld_glass_interiors", uvs=_glass_uv_quad(cell))
            # Continuous opaque parapet and a mitred deck/soffit, not a row of balcony boxes.
            h = z + 0.81
            builder.add_quad(pt(left, 0, z), pt(right, 0, z), pt(right, 0, h), pt(left, 0, h),
                             material=_WHITE, uvs=((0, 0), (width/3, 0), (width/3, 0.26), (0, 0.26)))
            builder.add_quad(pt(left, 0, z + 0.12), pt(right, 0, z + 0.12),
                             pt(inner_right, -depth, z + 0.12), pt(inner_left, -depth, z + 0.12), material=_WHITE)
            ceiling = z + storey
            builder.add_quad(pt(inner_left, -depth, ceiling), pt(inner_right, -depth, ceiling),
                             pt(right, 0, ceiling), pt(left, 0, ceiling), material="bld_pbr_plaster_grey")
            if lod == 0:
                lip_l = left + 0.12 if starts else left
                lip_r = right if starts else right - 0.12
                builder.add_quad(pt(left, 0, h), pt(right, 0, h), pt(lip_r, -0.12, h), pt(lip_l, -0.12, h), material=_WHITE)
                builder.add_quad(pt(lip_r, -0.12, z + 0.12), pt(lip_l, -0.12, z + 0.12),
                                 pt(lip_l, -0.12, h), pt(lip_r, -0.12, h), material=_WHITE)
                _emit_oriented_prism(builder, (x, y), tangent, normal, s0=left, s1=right, d0=-0.11, d1=-0.05,
                                     z0=h + 0.12, z1=h + 0.17, material=_DARK)
        if lod == 0:
            # Slender dark posts, including just one shared corner post.
            for s in ((0.15, width * 0.42) if starts else (-width * 0.43,)):
                _emit_oriented_prism(builder, (x, y), tangent, normal, s0=s - 0.11, s1=s + 0.11,
                                     d0=-0.28, d1=-0.04, z0=sill, z1=eave, material=_DARK)
        else:
            builder.add_quad(pt(inner_left, -depth, sill), pt(inner_right, -depth, sill),
                             pt(inner_right, -depth, eave), pt(inner_left, -depth, eave), material=_RED)
    if lod == 1:
        builder.add_wall_strip(ring, [skirt] * len(ring), [base] * len(ring), material="bld_plaster_civic")
        _emit_lod1_strip_walls(builder, ring, base, 2, storey, grammar.strip_region)
        for i in range(len(ring) - 1):
            edge = ring[i:i + 2]
            if i in spans:
                axis = (edge[1] - edge[0]) / math.dist(*edge)
                edge = edge[0] + np.outer(spans[i], axis)
            _emit_lod1_strip_walls(builder, edge, sill, grammar.levels - 2, storey, grammar.strip_region)
    return spans


def _arch(
    builder: MeshBuilder, center: _XY, tangent: _XY, bottom: float, spring: float,
    radius: float, half_width: float, depth: float, wall: str, lod: int,
) -> float:
    """Freestanding masonry arch with open throat, front and rear spandrels and deep intrados."""
    tx, ty = tangent
    normal = (ty, -tx)
    x, y = center

    def pt(s, d, z):
        return x + tx * s + ty * d, y + ty * s - tx * d, z

    top = spring + radius + 0.35
    for s0, s1 in ((-half_width, -radius), (radius, half_width)):
        _emit_oriented_prism(builder, center, tangent, normal, s0=s0, s1=s1, d0=-depth, d1=depth,
                             z0=bottom, z1=top, material=wall)
        if lod == 0:
            _emit_oriented_prism(builder, center, tangent, normal, s0=s0 - 0.09, s1=s1 + 0.09,
                                 d0=-depth - 0.10, d1=depth + 0.10, z0=spring - 0.19, z1=spring, material=wall)
    steps = 10 if lod == 0 else 6
    s0, z0 = -radius, spring
    for j in range(1, steps + 1):
        a = math.pi * j / steps
        s1, z1 = -radius * math.cos(a), spring + radius * math.sin(a)
        builder.add_quad(pt(s0, depth, z0), pt(s1, depth, z1), pt(s1, depth, top), pt(s0, depth, top), material=wall)
        builder.add_quad(pt(s1, -depth, z1), pt(s0, -depth, z0), pt(s0, -depth, top), pt(s1, -depth, top), material=wall)
        builder.add_quad(pt(s0, -depth, z0), pt(s1, -depth, z1), pt(s1, depth, z1), pt(s0, depth, z0), material=wall)
        s0, z0 = s1, z1
    return top


def _square(builder: MeshBuilder, center: _XY, half: float, bottom: float, top: float, material: str) -> None:
    _emit_oriented_prism(builder, center, _X, _SOUTH, s0=-half, s1=half, d0=-half, d1=half,
                         z0=bottom, z1=top, material=material)


def _belfry(builder: MeshBuilder, center: _XY, eave: float, wall: str, lod: int) -> None:
    """Two open, four-sided ringing chambers, scalloped crowns and a stepped blue tent."""
    x, y = center
    if lod == 2:
        _emit_lathe_profile(builder, x, y, eave, [(4.3, 0), (4.3, 9.5), (3.65, 9.5), (3.65, 17.4)],
                            segments=8, material=wall)
    else:
        _square(builder, center, 3.48, eave - 0.1, eave + 1.2, wall)
        for z, crown, half, opening, rise in ((1.2, 9.5, 3.36, 1.19, 3.55), (9.5, 17.45, 2.85, 1.03, 3.35)):
            bottom = eave + z
            _square(builder, center, half + 0.29, bottom - 0.25, bottom, _BLUE)
            for tx, ty in (_X, (0.0, 1.0), (-1.0, 0.0), _SOUTH):
                face = (x + ty * (half - 0.34), y - tx * (half - 0.34))
                top = _arch(builder, face, (tx, ty), bottom, bottom + rise, opening, half - 0.34, 0.34, wall, lod)
                if lod == 0:
                    for sign in (-1, 1):
                        s = sign * (half - 0.68)
                        _emit_oriented_prism(builder, face, (tx, ty), (ty, -tx), s0=s - 0.22, s1=s + 0.22,
                                             d0=0.32, d1=0.59, z0=bottom, z1=top, material=wall)
                    # Three rounded white kokoshniks read against the inset tier above.
                    for s, r in ((-1.55, 0.68), (0.0, 1.02), (1.55, 0.68)):
                        front = (face[0] + tx * s + ty * 0.42, face[1] + ty * s - tx * 0.42)
                        for k in range(6):
                            a, b = k * math.pi / 6, (k + 1) * math.pi / 6
                            builder.mesh.add_triangle((*front, top),
                                (front[0] + tx*r*math.cos(a), front[1] + ty*r*math.cos(a), top + r*math.sin(a)),
                                (front[0] + tx*r*math.cos(b), front[1] + ty*r*math.cos(b), top + r*math.sin(b)), material=wall)
            _square(builder, center, half + 0.20, top - 0.22, top + 0.05, wall)
            _square(builder, center, half - 0.23, top + 0.05, eave + crown, wall)
            if lod == 0:
                _emit_lathe_profile(builder, x, y, bottom + 1.35,
                                    [(0.82, 0), (0.86, 0.15), (0.62, 0.38), (0.42, 1.25), (0.1, 1.36), (0.1, 4)],
                                    segments=10, material=_GOLD)
    _emit_lathe_profile(builder, x, y, eave, [(3.9, 17.2), (3.0, 18.4), (2.9, 18.8), (1.9, 19.8),
                        (1.9, 20.25), (0.82, 21.7)], segments=8, material=_BLUE)
    _emit_lathe_profile(builder, x, y, eave, [(0.77, 21.4), (0.77, 22.1), (0.61, 22.3),
                        (0.61, 23.55), (0.75, 23.75)], segments=8, material=wall)
    apex = _emit_onion_dome(builder, x, y, eave + 23.7, 0.93, 1.85, segments=(16, 10, 6)[lod], material=_GOLD)
    if lod < 2:
        _emit_orthodox_cross(builder, x, y, apex - 0.04, 1.85, include_orb=lod == 0)


def _gate(builder: MeshBuilder, center: _XY, tangent: _XY, z: float, wall: str, lod: int) -> None:
    top = _arch(builder, center, tangent, z - 0.8, z + 3.1, 1.85, 3.35, 1.15, wall, lod)
    normal = (tangent[1], -tangent[0])
    _emit_oriented_prism(builder, center, tangent, normal, s0=-3.53, s1=3.53, d0=-1.59, d1=1.59,
                         z0=top - 0.08, z1=top + 0.28, material=wall)
    x, y = center
    _emit_lathe_profile(builder, x, y, top, [(1.58, 0.23), (2.15, 0.30), (1.98, 1.1), (1.48, 1.95), (0.69, 2.58)],
                        segments=12 if lod == 0 else 8, material=_BLUE)
    _emit_lathe_profile(builder, x, y, top, [(0.81, 2.49), (0.70, 2.75), (0.53, 2.85), (0.53, 4.12), (0.61, 4.22)],
                        segments=8, material=wall)
    apex = _emit_onion_dome(builder, x, y, top + 4.18, 0.71, 1.56, segments=12 if lod == 0 else 8, material="bld_dome_blue")
    _emit_orthodox_cross(builder, x, y, apex - 0.04, 1.28, include_orb=lod == 0)


def _precinct(
    builder: MeshBuilder, west: float, axis: float, wall: str, lod: int, ground: Callable[[float, float], float],
) -> None:
    # OSM religious landuse 462333267, surveyed relative to the west door, in metres.
    # The first gap is the Kolotilova gate; the other is the west processional entrance.
    boundary = ((-18.2, 18.7), (-7.1, 27.2), (65.1, 24.8), (67.8, -16.3), (61.0, -30.3),
                (29.8, -40.8), (8.5, -40.0), (-9.3, -28.6), (-18.2, -19.8), (-18.2, 18.7))
    v0 = map_atlas_uv_safe("fence_wrought_picket", 0, 0)[1]
    v1 = map_atlas_uv_safe("fence_wrought_picket", 0, 1)[1]
    for i, ((x, y), (x1, y1)) in enumerate(pairwise(boundary)):
        length = math.hypot(x1 - x, y1 - y)
        # Clockwise site boundary: reverse the run to face the street.
        tx, ty = (x - x1) / length, (y - y1) / length
        x, y = west + x1, axis + y1
        runs = [(0.0, length)]
        if i in (1, 8):
            mid = length - 30.2 if i == 1 else y1
            center = x + tx * mid, y + ty * mid
            runs = [(0.0, mid - 3.3), (mid + 3.3, length)]
            if i == 1:
                _gate(builder, center, (tx, ty), ground(*center), wall, lod)
        for start, end in runs:
            count = max(1, round((end - start) / 6.2))
            step = (end - start) / count
            for j in range(count + 1):
                s = start + j * step
                xy = (x + tx * s, y + ty * s)
                z = ground(*xy)
                if j:
                    # A sloping low masonry wall, blue coping and double-sided wrought pickets.
                    for low, high, mat in ((-0.8, 0.98, wall), (0.98, 1.16, _BLUE), (1.16, 2.63, "bld_atlas_fence")):
                        va, vb = (v0, v1) if mat == "bld_atlas_fence" else (0, (high - low) / 2.5)
                        builder.add_quad((*prev, last + low), (*xy, z + low), (*xy, z + high), (*prev, last + high),
                                         material=mat, uvs=((0, va), (step/2.5, va), (step/2.5, vb), (0, vb)))
                    if lod == 0:
                        builder.add_quad((*xy, z - 0.8), (*prev, last - 0.8), (*prev, last + 1.16), (*xy, z + 1.16), material=wall)
                if j < count or end < length:
                    _square(builder, xy, 0.29, z - 0.8, z + 2.86, wall)
                    _emit_lathe_profile(builder, *xy, z + 2.86, [(0.47, 0), (0, 0.53)], segments=4, material=_BLUE)
                prev, last = xy, z


def emit_preobrazhensky(
    builder: MeshBuilder, ring: NDArray[np.float64], eave: float, base: float, wall: str,
    dome: str, lod: int, ground_z_fn: Callable[[float, float], float] | None,
) -> None:
    """Separate the western bell tower from the five drums over the eastern square nave."""
    west = float(ring[:, 0].min())
    axis = float(ring[:-1][ring[:-1, 0] < west + 0.4, 1].mean())
    x, y = west + 32.0, axis + 0.3
    _belfry(builder, (west + 7.85, axis), eave, wall, lod)
    # Raised metal roof over the nave (the cruciform footprint itself is capped at eave).
    for tx, ty in (_X, (0.0, 1.0), (-1.0, 0.0), _SOUTH):
        def corner(s, r, h, tx=tx, ty=ty):
            return x + (tx * s + ty) * r, y + (ty * s - tx) * r, eave + h

        builder.add_quad(corner(-1, 11, 0), corner(1, 11, 0), corner(1, 8.3, 3.1), corner(-1, 8.3, 3.1), material=_BLUE)
    _square(builder, (x, y), 8.3, eave + 3.05, eave + 3.12, _BLUE)
    for dx, dy in ((0, 0), (-6, -6), (-6, 6), (6, -6), (6, 6)):
        main = not dx
        r, drum_h, dome_h = (3.25, 5.2, 6.4) if main else (1.42, 3.55, 2.95)
        if lod == 2:
            _emit_onion_dome(builder, x + dx, y + dy, eave + 3.1, r, drum_h + dome_h, segments=6, material=dome)
        else:
            _emit_drum_and_onion_dome(builder, x + dx, y + dy, eave + 3.1, r * 0.78, drum_h, r, dome_h,
                                      wall_mat=wall, dome_mat=dome, lod=lod, cross_h=2.2 if main else 1.35)
    if lod == 2:
        return

    def ground(x, y):
        return ground_z_fn(x, y) if ground_z_fn is not None else base

    _precinct(builder, west, axis, wall, lod, ground)
    for center, tangent in (((west - 0.4, axis), _SOUTH), ((west + 7.8, axis + 7.82), (-1.0, 0.0))):
        z = ground(*center)
        normal = tangent[1], -tangent[0]
        top = _arch(builder, center, tangent, z - 0.55, z + 2.35, 1.12, 1.86, 0.48, wall, lod)
        _emit_oriented_prism(builder, center, tangent, normal, s0=-1.13, s1=1.13, d0=-0.41, d1=-0.24,
                             z0=z + 0.15, z1=top - 0.28, material="bld_pbr_frame_wood")
        _emit_oriented_prism(builder, center, tangent, normal, s0=-2, s1=2, d0=-0.48, d1=0.98,
                             z0=z - 0.6, z1=z + 0.18, material="bld_plinth_stone")
        _emit_oriented_prism(builder, center, tangent, normal, s0=-1.98, s1=1.98, d0=-0.52, d1=0.82,
                             z0=top - 0.08, z1=top + 0.1, material=wall)
        _emit_lathe_profile(builder, *center, top, [(0, 0.11), (2.1, 0.11), (0, 1.82)], segments=8, material=_BLUE)
