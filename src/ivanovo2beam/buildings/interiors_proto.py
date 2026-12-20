"""Experimental opt-in Living Windows (Interior Mapping / room-box) prototype.

Offline generator providing:
1. A deterministic Russian room-variant library (seeded by OSM ID and window
   index via SHA-256 so output is stable across Python runs and regenerations).
2. A quality selector (``off | basic | room_box | shader``) where ``shader``
   safely falls back to ``room_box`` when stock BeamNG 0.41 lacks a native,
   level-scoped interior-mapping shader stage.
3. A geometry + Material v1.5 generator emitting recessed 3D room-box meshes
   (back wall, side walls, floor, ceiling, optional curtain/blind baffle, and
   outer reflective glass quad) for a single test building window grid.
4. Full compatibility with ``ivanovo2beam.beamng.night_lighting``'s
   ``Stages[1]`` emissive + ``instanceOpacity`` / ``instanceEmissive`` contract.
"""

from __future__ import annotations

import binascii
import hashlib
import math
import struct
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ivanovo2beam.beamng.night_lighting import make_window_emissive_stage
from ivanovo2beam.buildings.mesh import Mesh, MeshBuilder

if TYPE_CHECKING:  # pragma: no cover - typing only
    from numpy.typing import NDArray

LivingWindowsQuality = Literal["off", "basic", "room_box", "shader"]

#: Stock BeamNG 0.41.0.0.332972 has no built-in interior-mapping / POM shader
#: stage in ``defaultMat.hlsl`` (``parallaxInfo`` is unused), so custom HLSL
#: injection would require overriding core engine files.
NATIVE_INTERIOR_SHADER_SUPPORTED: bool = False

#: Fixed UUID namespace for prototype interior materials.
_INTERIOR_MATERIAL_NS = uuid.UUID("c41f7b8e-2d10-4b88-9a5e-61d0f87c3a11")

#: Canonical material keys emitted by the prototype.
MAT_INTERIOR_ATLAS = "bld_interior_atlas"
MAT_INTERIOR_CURTAIN = "bld_interior_curtain"
MAT_INTERIOR_GLASS = "bld_interior_glass"

VALID_QUALITIES: tuple[str, ...] = ("off", "basic", "room_box", "shader")


@dataclass(frozen=True, slots=True)
class RoomVariant:
    """Deterministic visual specification for one virtual room behind a window.

    Attributes:
        key: Stable variant identifier.
        title: Human-readable description.
        building_types: Compatible architectural roles.
        atlas_col: Column index in the 4x2 shared interior atlas.
        atlas_row: Row index in the 4x2 shared interior atlas (0 = top).
        depth_m: Physical room recess depth in metres behind the facade plane.
        wall_rgb: Approximate interior daylight tint in ``[0, 1]``.
        emissive_rgb: Night-time room glow tint in ``[0, 1]``.
        emissive_nits: Peak night emissive intensity for ``Stages[1]``.
        curtain_style: Curtain/blind mask style (``none|tulle|drapes|blinds|half_blind``).
        curtain_coverage: Fraction ``[0, 1]`` of the window opening occluded by curtains.
        night_role: Role key matching ``night_lighting.DEFAULT_ROLE_SCHEDULES``.
        lit_probability: Deterministic chance ``[0, 1]`` a window lights up at night.
    """

    key: str
    title: str
    building_types: tuple[str, ...]
    atlas_col: int
    atlas_row: int
    depth_m: float
    wall_rgb: tuple[float, float, float]
    emissive_rgb: tuple[float, float, float]
    emissive_nits: float
    curtain_style: str
    curtain_coverage: float
    night_role: str
    lit_probability: float

    def atlas_uv_rect(self, *, cols: int = 4, rows: int = 2, gutter: float = 0.004) -> tuple[float, float, float, float]:
        """Return OpenGL V-up ``(u0, v0, u1, v1)`` cell bounds in the interior atlas."""
        u0 = self.atlas_col / cols + gutter
        u1 = (self.atlas_col + 1) / cols - gutter
        v1 = 1.0 - self.atlas_row / rows - gutter
        v0 = 1.0 - (self.atlas_row + 1) / rows + gutter
        return (u0, v0, u1, v1)


#: Library of 8 Russian architectural interior room variants (4x2 atlas layout).
ROOM_VARIANTS: dict[str, RoomVariant] = {
    v.key: v
    for v in (
        RoomVariant(
            key="soviet_apartment",
            title="Soviet panel/brick apartment room with patterned wallpaper and tulle",
            building_types=("residential", "apartment", "khrushchevka", "brezhnevka"),
            atlas_col=0,
            atlas_row=0,
            depth_m=2.2,
            wall_rgb=(0.74, 0.68, 0.56),
            emissive_rgb=(1.00, 0.78, 0.48),
            emissive_nits=160.0,
            curtain_style="tulle",
            curtain_coverage=0.55,
            night_role="residential",
            lit_probability=0.62,
        ),
        RoomVariant(
            key="modern_apartment",
            title="Modern renovated apartment with light plaster and roller blind",
            building_types=("residential", "apartment", "modern"),
            atlas_col=1,
            atlas_row=0,
            depth_m=2.4,
            wall_rgb=(0.82, 0.81, 0.78),
            emissive_rgb=(0.98, 0.90, 0.76),
            emissive_nits=175.0,
            curtain_style="blinds",
            curtain_coverage=0.35,
            night_role="residential",
            lit_probability=0.68,
        ),
        RoomVariant(
            key="kitchen",
            title="Apartment kitchen with tiled backsplash and half-height blind",
            building_types=("residential", "apartment", "khrushchevka", "brezhnevka", "modern"),
            atlas_col=2,
            atlas_row=0,
            depth_m=1.9,
            wall_rgb=(0.78, 0.80, 0.77),
            emissive_rgb=(1.00, 0.88, 0.66),
            emissive_nits=190.0,
            curtain_style="half_blind",
            curtain_coverage=0.30,
            night_role="residential",
            lit_probability=0.72,
        ),
        RoomVariant(
            key="living_room",
            title="Living room with side drapes and warm evening / TV glow",
            building_types=("residential", "apartment", "khrushchevka", "brezhnevka", "modern"),
            atlas_col=3,
            atlas_row=0,
            depth_m=2.8,
            wall_rgb=(0.70, 0.66, 0.60),
            emissive_rgb=(0.92, 0.88, 0.96),
            emissive_nits=150.0,
            curtain_style="drapes",
            curtain_coverage=0.40,
            night_role="residential",
            lit_probability=0.70,
        ),
        RoomVariant(
            key="stairwell",
            title="Apartment stairwell landing with cool utilitarian lamp",
            building_types=("residential", "apartment", "khrushchevka", "brezhnevka", "stairwell"),
            atlas_col=0,
            atlas_row=1,
            depth_m=1.6,
            wall_rgb=(0.60, 0.64, 0.60),
            emissive_rgb=(0.92, 0.95, 0.88),
            emissive_nits=120.0,
            curtain_style="none",
            curtain_coverage=0.0,
            night_role="landmark",
            lit_probability=0.90,
        ),
        RoomVariant(
            key="office",
            title="Civic/commercial office bay with venetian blinds and fluorescent light",
            building_types=("office", "civic", "commercial"),
            atlas_col=1,
            atlas_row=1,
            depth_m=2.6,
            wall_rgb=(0.76, 0.78, 0.80),
            emissive_rgb=(0.88, 0.94, 1.00),
            emissive_nits=195.0,
            curtain_style="blinds",
            curtain_coverage=0.45,
            night_role="commercial",
            lit_probability=0.45,
        ),
        RoomVariant(
            key="shop",
            title="Ground-floor Russian storefront display bay",
            building_types=("shop", "retail", "commercial"),
            atlas_col=2,
            atlas_row=1,
            depth_m=2.5,
            wall_rgb=(0.80, 0.77, 0.70),
            emissive_rgb=(1.00, 0.94, 0.82),
            emissive_nits=220.0,
            curtain_style="none",
            curtain_coverage=0.0,
            night_role="commercial",
            lit_probability=0.92,
        ),
        RoomVariant(
            key="industrial",
            title="Brick textile mill / industrial workshop bay",
            building_types=("industrial", "factory", "warehouse"),
            atlas_col=3,
            atlas_row=1,
            depth_m=3.2,
            wall_rgb=(0.50, 0.48, 0.45),
            emissive_rgb=(0.86, 0.93, 1.00),
            emissive_nits=170.0,
            curtain_style="none",
            curtain_coverage=0.0,
            night_role="industrial",
            lit_probability=0.55,
        ),
    )
}


@dataclass(frozen=True, slots=True)
class QualityResolution:
    """Result of resolving a requested living-windows quality setting."""

    requested: str
    effective: str
    fell_back: bool
    reason: str | None = None


def resolve_quality(
    requested: str,
    *,
    shader_supported: bool = NATIVE_INTERIOR_SHADER_SUPPORTED,
) -> QualityResolution:
    """Resolve quality level, falling back from ``shader`` to ``room_box`` if unsafe."""
    norm = str(requested).strip().lower()
    if norm not in VALID_QUALITIES:
        raise ValueError(f"Unknown living windows quality {requested!r}; expected one of {VALID_QUALITIES}")
    if norm == "shader" and not shader_supported:
        return QualityResolution(
            requested="shader",
            effective="room_box",
            fell_back=True,
            reason=(
                "BeamNG 0.41 defaultMat.hlsl has no native interior-mapping/POM shader stage "
                "(parallaxInfo is unused); falling back safely to recessed 3D room_box geometry."
            ),
        )
    return QualityResolution(requested=norm, effective=norm, fell_back=False, reason=None)


def _deterministic_unit(osm_id: int | str, window_index: int, salt: str) -> float:
    """Return a deterministic float in ``[0, 1)`` using SHA-256."""
    payload = f"rusng:win:{osm_id}:{window_index}:{salt}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") / float(1 << 64)


def pick_room_variant(
    osm_id: int | str,
    window_index: int,
    *,
    building_type: str = "residential",
    floor: int = 0,
    is_stairwell_col: bool = False,
) -> RoomVariant:
    """Deterministically select a :class:`RoomVariant` for one building window."""
    if is_stairwell_col:
        return ROOM_VARIANTS["stairwell"]
    btype = building_type.strip().lower()
    if btype in {"shop", "retail"} and floor == 0:
        return ROOM_VARIANTS["shop"]
    if btype in {"industrial", "factory", "warehouse"}:
        return ROOM_VARIANTS["industrial"]
    if btype in {"office", "civic"}:
        return ROOM_VARIANTS["office"]

    # Residential / apartment pool weighted toward realistic Russian flats
    candidates = [
        v for v in ROOM_VARIANTS.values()
        if btype in v.building_types and v.key != "stairwell"
    ]
    if not candidates:
        candidates = [
            ROOM_VARIANTS["soviet_apartment"],
            ROOM_VARIANTS["modern_apartment"],
            ROOM_VARIANTS["kitchen"],
            ROOM_VARIANTS["living_room"],
        ]
    idx = int(_deterministic_unit(osm_id, window_index, "variant") * len(candidates))
    return candidates[min(idx, len(candidates) - 1)]


@dataclass(frozen=True, slots=True)
class WindowInstance:
    """Resolved deterministic metadata for one window in a facade grid."""

    osm_id: str
    window_index: int
    floor: int
    col: int
    center_x: float
    center_z: float
    width_m: float
    height_m: float
    variant: RoomVariant
    is_lit_at_night: bool
    curtain_seed: float


@dataclass(slots=True)
class LivingWindowsResult:
    """Output bundle for a single test building window grid."""

    quality: QualityResolution
    mesh: Mesh
    materials_json: dict[str, Any]
    windows: tuple[WindowInstance, ...]


def _map_rect_uv(rect: tuple[float, float, float, float], u: float, v: float) -> tuple[float, float]:
    u0, v0, u1, v1 = rect
    return (u0 + u * (u1 - u0), v0 + v * (v1 - v0))


def _add_room_box(
    builder: MeshBuilder,
    win: WindowInstance,
    *,
    facade_y: float = 0.0,
    include_glass: bool = True,
) -> None:
    """Emit a recessed 3D room box extending into ``+Y`` behind the facade plane.

    Convention: facade lies on ``y = facade_y`` with outward normal ``(0, -1, 0)``.
    The room recess extends from ``y = facade_y`` to ``y = facade_y + depth_m``.
    """
    hw = win.width_m * 0.5
    hh = win.height_m * 0.5
    x0, x1 = win.center_x - hw, win.center_x + hw
    z0, z1 = win.center_z - hh, win.center_z + hh
    y_front = facade_y
    y_back = facade_y + win.variant.depth_m

    rect = win.variant.atlas_uv_rect()
    uv00 = _map_rect_uv(rect, 0.0, 0.0)
    uv10 = _map_rect_uv(rect, 1.0, 0.0)
    uv11 = _map_rect_uv(rect, 1.0, 1.0)
    uv01 = _map_rect_uv(rect, 0.0, 1.0)

    # Back wall (faces -Y toward viewer outside window)
    builder.add_quad(
        (x0, y_back, z0),
        (x1, y_back, z0),
        (x1, y_back, z1),
        (x0, y_back, z1),
        normal=(0.0, -1.0, 0.0),
        uvs=(uv00, uv10, uv11, uv01),
        material=MAT_INTERIOR_ATLAS,
    )
    # Left wall (faces +X inward)
    builder.add_quad(
        (x0, y_front, z0),
        (x0, y_back, z0),
        (x0, y_back, z1),
        (x0, y_front, z1),
        normal=(1.0, 0.0, 0.0),
        uvs=(uv00, _map_rect_uv(rect, 0.25, 0.0), _map_rect_uv(rect, 0.25, 1.0), uv01),
        material=MAT_INTERIOR_ATLAS,
    )
    # Right wall (faces -X inward)
    builder.add_quad(
        (x1, y_back, z0),
        (x1, y_front, z0),
        (x1, y_front, z1),
        (x1, y_back, z1),
        normal=(-1.0, 0.0, 0.0),
        uvs=(_map_rect_uv(rect, 0.75, 0.0), uv10, uv11, _map_rect_uv(rect, 0.75, 1.0)),
        material=MAT_INTERIOR_ATLAS,
    )
    # Floor (faces +Z inward)
    builder.add_quad(
        (x0, y_front, z0),
        (x1, y_front, z0),
        (x1, y_back, z0),
        (x0, y_back, z0),
        normal=(0.0, 0.0, 1.0),
        uvs=(uv00, uv10, _map_rect_uv(rect, 1.0, 0.2), _map_rect_uv(rect, 0.0, 0.2)),
        material=MAT_INTERIOR_ATLAS,
    )
    # Ceiling (faces -Z inward)
    builder.add_quad(
        (x0, y_back, z1),
        (x1, y_back, z1),
        (x1, y_front, z1),
        (x0, y_front, z1),
        normal=(0.0, 0.0, -1.0),
        uvs=(_map_rect_uv(rect, 0.0, 0.8), _map_rect_uv(rect, 1.0, 0.8), uv11, uv01),
        material=MAT_INTERIOR_ATLAS,
    )

    # Optional recessed curtain/blind baffle plane slightly behind the outer glass
    if win.variant.curtain_style != "none" and win.variant.curtain_coverage > 0.0:
        y_curtain = facade_y + 0.14
        if win.variant.curtain_style == "blinds":
            drop = win.height_m * (0.25 + 0.55 * win.curtain_seed)
            zc0 = max(z0, z1 - drop)
            builder.add_quad(
                (x0, y_curtain, zc0),
                (x1, y_curtain, zc0),
                (x1, y_curtain, z1),
                (x0, y_curtain, z1),
                normal=(0.0, -1.0, 0.0),
                uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                material=MAT_INTERIOR_CURTAIN,
            )
        elif win.variant.curtain_style == "half_blind":
            zc1 = z0 + win.height_m * min(0.55, max(0.25, win.variant.curtain_coverage))
            builder.add_quad(
                (x0, y_curtain, z0),
                (x1, y_curtain, z0),
                (x1, y_curtain, zc1),
                (x0, y_curtain, zc1),
                normal=(0.0, -1.0, 0.0),
                uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                material=MAT_INTERIOR_CURTAIN,
            )
        else:
            # tulle / drapes: side-mounted or full translucent panel
            w_frac = min(0.45, max(0.15, win.variant.curtain_coverage * 0.5))
            dw = win.width_m * w_frac
            builder.add_quad(
                (x0, y_curtain, z0),
                (x0 + dw, y_curtain, z0),
                (x0 + dw, y_curtain, z1),
                (x0, y_curtain, z1),
                normal=(0.0, -1.0, 0.0),
                uvs=((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)),
                material=MAT_INTERIOR_CURTAIN,
            )
            builder.add_quad(
                (x1 - dw, y_curtain, z0),
                (x1, y_curtain, z0),
                (x1, y_curtain, z1),
                (x1 - dw, y_curtain, z1),
                normal=(0.0, -1.0, 0.0),
                uvs=((0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)),
                material=MAT_INTERIOR_CURTAIN,
            )

    if include_glass:
        builder.add_quad(
            (x0, y_front, z0),
            (x1, y_front, z0),
            (x1, y_front, z1),
            (x0, y_front, z1),
            normal=(0.0, -1.0, 0.0),
            uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            material=MAT_INTERIOR_GLASS,
        )


def _add_basic_quad(builder: MeshBuilder, win: WindowInstance, *, facade_y: float = 0.0) -> None:
    """Emit a flat single-quad window mapped into the interior atlas."""
    hw = win.width_m * 0.5
    hh = win.height_m * 0.5
    x0, x1 = win.center_x - hw, win.center_x + hw
    z0, z1 = win.center_z - hh, win.center_z + hh
    rect = win.variant.atlas_uv_rect()
    builder.add_quad(
        (x0, facade_y, z0),
        (x1, facade_y, z0),
        (x1, facade_y, z1),
        (x0, facade_y, z1),
        normal=(0.0, -1.0, 0.0),
        uvs=(
            _map_rect_uv(rect, 0.0, 0.0),
            _map_rect_uv(rect, 1.0, 0.0),
            _map_rect_uv(rect, 1.0, 1.0),
            _map_rect_uv(rect, 0.0, 1.0),
        ),
        material=MAT_INTERIOR_ATLAS,
    )


def build_interior_materials_json(level_id: str) -> dict[str, Any]:
    """Build BeamNG Material v1.5 definitions compatible with ``night_lighting.py``."""
    root = f"/levels/{level_id}/art/shapes/buildings"
    em_map = f"{root}/t_bld_interior_atlas_e.color.png"
    eo_map = f"{root}/t_bld_interior_atlas_eo.data.png"

    stage1 = make_window_emissive_stage(
        emissive_map=em_map,
        opacity_map=eo_map,
        base_color_map=em_map,
        emissive_factor=(1.0, 0.90, 0.72),
        emissive_intensity_nits=180.0,
    )

    return {
        MAT_INTERIOR_ATLAS: {
            "name": MAT_INTERIOR_ATLAS,
            "mapTo": MAT_INTERIOR_ATLAS,
            "class": "Material",
            "persistentId": str(uuid.uuid5(_INTERIOR_MATERIAL_NS, MAT_INTERIOR_ATLAS)),
            "Stages": [
                {
                    "baseColorMap": f"{root}/t_bld_interior_atlas_b.color.png",
                    "roughnessFactor": 0.92,
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                },
                stage1,
                {},
                {},
            ],
            "annotation": "BUILDINGS",
            "groundType": "CONCRETE",
            "materialTag0": "beamng",
            "materialTag1": "building",
            "materialTag2": "ivanovo2beam_proto",
            "translucentBlendOp": "None",
            "version": 1.5,
        },
        MAT_INTERIOR_CURTAIN: {
            "name": MAT_INTERIOR_CURTAIN,
            "mapTo": MAT_INTERIOR_CURTAIN,
            "class": "Material",
            "persistentId": str(uuid.uuid5(_INTERIOR_MATERIAL_NS, MAT_INTERIOR_CURTAIN)),
            "Stages": [
                {
                    "baseColorMap": f"{root}/t_bld_interior_curtain_b.color.png",
                    "opacityMap": f"{root}/t_bld_interior_curtain_o.data.png",
                    "roughnessFactor": 0.88,
                    "baseColorFactor": [0.95, 0.93, 0.88, 0.85],
                },
                {},
                {},
                {},
            ],
            "alphaTest": True,
            "alphaRef": 96,
            "doubleSided": True,
            "annotation": "BUILDINGS",
            "materialTag0": "beamng",
            "materialTag1": "building",
            "materialTag2": "ivanovo2beam_proto",
            "version": 1.5,
        },
        MAT_INTERIOR_GLASS: {
            "name": MAT_INTERIOR_GLASS,
            "mapTo": MAT_INTERIOR_GLASS,
            "class": "Material",
            "persistentId": str(uuid.uuid5(_INTERIOR_MATERIAL_NS, MAT_INTERIOR_GLASS)),
            "Stages": [
                {
                    "baseColorFactor": [0.18, 0.24, 0.30, 0.22],
                    "roughnessFactor": 0.08,
                    "metallicFactor": 0.0,
                    "clearCoatFactor": 1.0,
                    "clearCoatRoughnessFactor": 0.04,
                },
                {},
                {},
                {},
            ],
            "translucent": True,
            "translucentBlendOp": "PreMulAlpha",
            "castShadows": False,
            "annotation": "BUILDINGS",
            "materialTag0": "beamng",
            "materialTag1": "building",
            "materialTag2": "ivanovo2beam_proto",
            "version": 1.5,
        },
    }


def generate_window_grid_interiors(
    *,
    osm_id: int | str,
    level_id: str = "ivanovo_city_slice",
    building_type: str = "residential",
    floors: int = 5,
    cols: int = 6,
    bay_width_m: float = 3.0,
    storey_height_m: float = 2.8,
    window_width_m: float = 1.5,
    window_height_m: float = 1.5,
    base_z_m: float = 1.4,
    facade_y: float = 0.0,
    stairwell_col: int | None = None,
    quality: str = "room_box",
    include_glass: bool = True,
    shader_supported: bool = NATIVE_INTERIOR_SHADER_SUPPORTED,
) -> LivingWindowsResult:
    """Generate deterministic Living Windows geometry + Material v1.5 JSON for one facade grid."""
    if floors <= 0 or cols <= 0:
        raise ValueError(f"floors and cols must be positive, got floors={floors}, cols={cols}")

    qres = resolve_quality(quality, shader_supported=shader_supported)
    builder = MeshBuilder()
    windows: list[WindowInstance] = []

    if qres.effective == "off":
        return LivingWindowsResult(
            quality=qres,
            mesh=builder.build(),
            materials_json={},
            windows=(),
        )

    total_w = cols * bay_width_m
    start_x = -0.5 * total_w + 0.5 * bay_width_m
    win_idx = 0

    for floor in range(floors):
        cz = base_z_m + floor * storey_height_m + 0.5 * window_height_m
        for col in range(cols):
            cx = start_x + col * bay_width_m
            is_stair = stairwell_col is not None and col == stairwell_col
            variant = pick_room_variant(
                osm_id,
                win_idx,
                building_type=building_type,
                floor=floor,
                is_stairwell_col=is_stair,
            )
            is_lit = _deterministic_unit(osm_id, win_idx, "lit") < variant.lit_probability
            curtain_seed = _deterministic_unit(osm_id, win_idx, "curtain")

            win = WindowInstance(
                osm_id=str(osm_id),
                window_index=win_idx,
                floor=floor,
                col=col,
                center_x=cx,
                center_z=cz,
                width_m=window_width_m,
                height_m=window_height_m,
                variant=variant,
                is_lit_at_night=is_lit,
                curtain_seed=curtain_seed,
            )
            windows.append(win)

            if qres.effective == "basic":
                _add_basic_quad(builder, win, facade_y=facade_y)
            else:
                _add_room_box(builder, win, facade_y=facade_y, include_glass=include_glass)

            win_idx += 1

    materials = build_interior_materials_json(level_id)
    if qres.effective == "basic":
        # Basic mode uses only the shared atlas material.
        materials = {MAT_INTERIOR_ATLAS: materials[MAT_INTERIOR_ATLAS]}

    return LivingWindowsResult(
        quality=qres,
        mesh=builder.build(),
        materials_json=materials,
        windows=tuple(windows),
    )


#: Default edge length in pixels for synthesized interior & curtain PNG textures.
DEFAULT_INTERIOR_TEX_SIZE: int = 1024

#: Exact filenames referenced by :func:`build_interior_materials_json`.
INTERIOR_TEXTURE_FILES: tuple[str, ...] = (
    "t_bld_interior_atlas_b.color.png",
    "t_bld_interior_atlas_e.color.png",
    "t_bld_interior_atlas_eo.data.png",
    "t_bld_interior_curtain_b.color.png",
    "t_bld_interior_curtain_o.data.png",
)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = binascii.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _encode_png(pixels: NDArray[np.uint8]) -> bytes:
    """Encode a 2D grayscale or 3D RGB uint8 array as a deterministic PNG."""
    if pixels.ndim == 2:
        height, width = pixels.shape
        color_type = 0
        rows = np.ascontiguousarray(pixels)
    elif pixels.ndim == 3 and pixels.shape[2] == 3:
        height, width, _ = pixels.shape
        color_type = 2
        rows = np.ascontiguousarray(pixels).reshape(height, width * 3)
    else:
        raise ValueError(f"Expected (H, W) or (H, W, 3) uint8 array, got {pixels.shape}")

    scanlines = np.empty((height, rows.shape[1] + 1), dtype=np.uint8)
    scanlines[:, 0] = 0
    scanlines[:, 1:] = rows
    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(scanlines.tobytes(), level=6))
        + _png_chunk(b"IEND", b"")
    )


def _cell_rng(key: str) -> np.random.Generator:
    digest = hashlib.sha256(f"rusng:interior_tex:{key}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _synthesize_room_cell(
    variant: RoomVariant,
    cell_h: int,
    cell_w: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Synthesize ``(base_rgb, emissive_rgb, emissive_alpha)`` for one 4x2 atlas cell."""
    rng = _cell_rng(variant.key)
    # y=0 is top (ceiling), y=cell_h-1 is bottom (floor) in PNG raster order.
    vy = np.linspace(0.0, 1.0, cell_h, dtype=np.float32)[:, None]
    vx = np.linspace(0.0, 1.0, cell_w, dtype=np.float32)[None, :]

    wall = np.array(variant.wall_rgb, dtype=np.float32)[None, None, :]
    glow = np.array(variant.emissive_rgb, dtype=np.float32)[None, None, :]

    # Base room fill with subtle procedural grain.
    grain = rng.normal(0.0, 0.018, size=(cell_h, cell_w, 1)).astype(np.float32)
    base = np.broadcast_to(wall, (cell_h, cell_w, 3)).copy()

    # Subtle vertical wallpaper / tile / brick texture per variant.
    if variant.key == "soviet_apartment":
        stripe = 0.03 * np.sin(vx * 2.0 * np.pi * 10.0)
        base += stripe[:, :, None]
    elif variant.key == "kitchen":
        # Tiled backsplash band in middle height.
        tile_mask = (vy >= 0.48) & (vy <= 0.72)
        grout = ((np.floor(vx * 12.0) + np.floor(vy * 18.0)) % 2.0) * 0.04
        grid_line = (np.abs((vx * 12.0) % 1.0) < 0.07) | (np.abs((vy * 18.0) % 1.0) < 0.07)
        base = np.where(tile_mask[:, :, None], base * 1.05 - grout[:, :, None], base)
        base = np.where((tile_mask & grid_line)[:, :, None], base * 0.78, base)
    elif variant.key == "industrial":
        # Brick courses + dark structural columns.
        row_idx = np.floor(vy * 22.0)
        mortar = (np.abs((vy * 22.0) % 1.0) < 0.09) | (
            np.abs(((vx * 8.0 + 0.5 * (row_idx % 2.0)) % 1.0)) < 0.06
        )
        base = np.where(mortar[:, :, None], base * 0.72, base)
    elif variant.key == "office":
        # Subtle ceiling grid and vertical partition tone.
        part = np.abs(vx - 0.5) < 0.018
        base = np.where(part[:, :, None], base * 0.85, base)

    # Ceiling band (top 20% in PNG raster order).
    ceil_mask = vy < 0.20
    ceil_col = np.clip(wall * 0.82 + 0.16, 0.0, 1.0)
    base = np.where(ceil_mask[:, :, None], ceil_col, base)

    # Floor band (bottom 20% in PNG raster order).
    floor_mask = vy > 0.80
    floor_col = wall * 0.52
    base = np.where(floor_mask[:, :, None], floor_col, base)

    # Soft interior corner & edge ambient occlusion.
    edge_x = np.minimum(vx, 1.0 - vx)
    edge_y = np.minimum(vy, 1.0 - vy)
    ao = np.clip(0.55 + 0.45 * np.minimum(edge_x / 0.16, 1.0), 0.55, 1.0)
    ao = ao * np.clip(0.62 + 0.38 * np.minimum(edge_y / 0.14, 1.0), 0.62, 1.0)
    base *= ao[:, :, None]

    # Simple dark furniture / fixture silhouettes in the lower half for parallax depth.
    silhouette = np.zeros((cell_h, cell_w), dtype=np.float32)
    if variant.key in {"soviet_apartment", "living_room", "modern_apartment"}:
        # Sofa / low cabinet silhouette + framed wall picture.
        sofa = (vy >= 0.68) & (vy <= 0.88) & (vx >= 0.14) & (vx <= 0.86)
        frame = (vy >= 0.34) & (vy <= 0.50) & (vx >= 0.34) & (vx <= 0.66)
        frame_border = frame & ((vy < 0.36) | (vy > 0.48) | (vx < 0.365) | (vx > 0.635))
        silhouette = np.maximum(silhouette, sofa.astype(np.float32) * 0.55)
        base = np.where(frame[:, :, None], base * 0.88 + 0.04, base)
        base = np.where(frame_border[:, :, None], base * 0.45, base)
    elif variant.key == "kitchen":
        # Counter & upper wall cabinets.
        counter = (vy >= 0.68) & (vy <= 0.90) & (vx >= 0.06) & (vx <= 0.94)
        cabinet = (vy >= 0.28) & (vy <= 0.47) & (vx >= 0.10) & (vx <= 0.90)
        silhouette = np.maximum(silhouette, (counter | cabinet).astype(np.float32) * 0.45)
    elif variant.key == "stairwell":
        # Horizontal landing slab + handrail diagonal.
        rail = np.abs((vy - 0.65) - (vx - 0.5) * 0.35) < 0.018
        slab = (vy >= 0.78) & (vy <= 0.85)
        silhouette = np.maximum(silhouette, (rail | slab).astype(np.float32) * 0.50)
    elif variant.key == "office":
        # Desk + two subtle monitor rectangles.
        desk = (vy >= 0.72) & (vy <= 0.86) & (vx >= 0.12) & (vx <= 0.88)
        mon1 = (vy >= 0.56) & (vy <= 0.68) & (vx >= 0.22) & (vx <= 0.44)
        mon2 = (vy >= 0.56) & (vy <= 0.68) & (vx >= 0.56) & (vx <= 0.78)
        silhouette = np.maximum(silhouette, (desk | mon1 | mon2).astype(np.float32) * 0.48)
    elif variant.key == "shop":
        # Horizontal display shelving.
        shelf = (
            ((vy >= 0.42) & (vy <= 0.45))
            | ((vy >= 0.58) & (vy <= 0.61))
            | ((vy >= 0.74) & (vy <= 0.78))
        ) & (vx >= 0.08) & (vx <= 0.92)
        silhouette = np.maximum(silhouette, shelf.astype(np.float32) * 0.42)
    elif variant.key == "industrial":
        # Overhead gantry beam + vertical pipe.
        beam = (vy >= 0.22) & (vy <= 0.27)
        pipe = (vx >= 0.18) & (vx <= 0.23)
        silhouette = np.maximum(silhouette, (beam | pipe).astype(np.float32) * 0.60)

    base = np.clip(base * (1.0 - silhouette[:, :, None]) + grain, 0.04, 0.98)

    # Overhead ceiling lamp radial glow for night-time emissive map.
    lamp_dist = np.sqrt(((vx - 0.5) * 1.15) ** 2 + ((vy - 0.16) * 1.35) ** 2)
    lamp_falloff = np.exp(-(lamp_dist ** 2) / 0.34).astype(np.float32)
    lamp_core = ((vx - 0.5) ** 2 / 0.025 + (vy - 0.14) ** 2 / 0.008) <= 1.0
    emit_strength = np.clip(
        0.22 + 0.72 * lamp_falloff + 0.35 * lamp_core.astype(np.float32),
        0.0,
        1.0,
    )
    # Darken emissive slightly behind furniture silhouettes and near room borders.
    emit_strength *= (1.0 - 0.68 * silhouette) * ao
    emissive = np.clip(glow * emit_strength[:, :, None], 0.0, 1.0)

    # Night emissive opacity mask (high across lit interior, low at extreme shadowed corners).
    alpha = np.clip(0.35 + 0.65 * emit_strength, 0.0, 1.0)
    return base.astype(np.float32), emissive.astype(np.float32), alpha.astype(np.float32)


def synthesize_interior_textures(
    *,
    size: int = DEFAULT_INTERIOR_TEX_SIZE,
) -> dict[str, NDArray[np.uint8]]:
    """Synthesize deterministic ``size x size`` interior atlas and curtain PNG arrays.

    Returns a mapping ``filename -> uint8 numpy array`` covering all 5 entries in
    :data:`INTERIOR_TEXTURE_FILES`. Zero external dependencies beyond NumPy.
    """
    if size < 64 or size % 8 != 0:
        raise ValueError(f"size must be >= 64 and divisible by 8, got {size}")

    cols, rows = 4, 2
    cell_w = size // cols
    cell_h = size // rows

    atlas_b = np.zeros((size, size, 3), dtype=np.float32)
    atlas_e = np.zeros((size, size, 3), dtype=np.float32)
    atlas_eo = np.zeros((size, size), dtype=np.float32)

    for variant in ROOM_VARIANTS.values():
        x0 = variant.atlas_col * cell_w
        y0 = variant.atlas_row * cell_h
        b, e, eo = _synthesize_room_cell(variant, cell_h, cell_w)
        atlas_b[y0 : y0 + cell_h, x0 : x0 + cell_w] = b
        atlas_e[y0 : y0 + cell_h, x0 : x0 + cell_w] = e
        atlas_eo[y0 : y0 + cell_h, x0 : x0 + cell_w] = eo

    # Curtain / blind fabric + cutout alpha texture (size x size).
    rng_c = _cell_rng("curtain_fabric")
    cy = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    cx = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    pleats = 0.5 + 0.5 * np.sin(cx * 2.0 * np.pi * 14.0)
    weave = 0.5 + 0.5 * np.sin(cy * 2.0 * np.pi * 64.0)
    noise_c = rng_c.normal(0.0, 0.015, size=(size, size)).astype(np.float32)

    fabric_lum = np.clip(0.76 + 0.16 * pleats + 0.04 * weave + noise_c, 0.35, 0.96)
    curtain_b = np.stack(
        [
            fabric_lum * 0.97,
            fabric_lum * 0.94,
            fabric_lum * 0.88,
        ],
        axis=-1,
    )
    # Alpha mask stays well above alphaRef (96/255 ≈ 0.376) on pleats and hems,
    # with subtle lacy/slatted drop-outs in troughs for realistic fabric depth.
    slat = 0.14 * np.sin(cy * 2.0 * np.pi * 32.0)
    curtain_o = np.clip(0.42 + 0.46 * pleats + slat, 0.15, 0.98)

    return {
        "t_bld_interior_atlas_b.color.png": np.round(np.clip(atlas_b, 0.0, 1.0) * 255.0).astype(np.uint8),
        "t_bld_interior_atlas_e.color.png": np.round(np.clip(atlas_e, 0.0, 1.0) * 255.0).astype(np.uint8),
        "t_bld_interior_atlas_eo.data.png": np.round(np.clip(atlas_eo, 0.0, 1.0) * 255.0).astype(np.uint8),
        "t_bld_interior_curtain_b.color.png": np.round(np.clip(curtain_b, 0.0, 1.0) * 255.0).astype(np.uint8),
        "t_bld_interior_curtain_o.data.png": np.round(np.clip(curtain_o, 0.0, 1.0) * 255.0).astype(np.uint8),
    }


def write_interior_textures(
    shapes_dir: Path,
    *,
    size: int = DEFAULT_INTERIOR_TEX_SIZE,
) -> list[Path]:
    """Write all 5 deterministic interior & curtain PNG textures to ``shapes_dir``."""
    shapes_dir.mkdir(parents=True, exist_ok=True)
    textures = synthesize_interior_textures(size=size)
    written: list[Path] = []
    for filename, pixels in textures.items():
        out_path = shapes_dir / filename
        out_path.write_bytes(_encode_png(pixels))
        written.append(out_path)
    return written


def _signed_area_2d(ring: NDArray[np.float64]) -> float:
    n = ring.shape[0]
    if n < 3:
        return 0.0
    xs = ring[:, 0]
    ys = ring[:, 1]
    if n >= 2 and abs(xs[0] - xs[-1]) < 1e-9 and abs(ys[0] - ys[-1]) < 1e-9:
        xs = xs[:-1]
        ys = ys[:-1]
    return 0.5 * float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))


def emit_building_room_boxes(
    builder: MeshBuilder,
    ring_local: NDArray[np.float64],
    *,
    osm_id: int | str,
    base_z: float,
    height_m: float,
    building_type: str = "residential",
    min_height_m: float = 0.0,
    floor_height_m: float = 2.8,
    bay_width_m: float = 3.2,
    window_width_m: float = 1.45,
    window_height_m: float = 1.45,
    facade_inset_m: float = 0.03,
    max_windows_per_building: int = 24,
    include_glass: bool = True,
) -> int:
    """Emit recessed 3D room boxes along qualifying LOD0 hero building edges.

    Each room box is oriented along the edge's inward normal (derived from the
    polygon's signed area so it works identically for CW and CCW rings) and placed
    strictly inside the building footprint envelope. Returns the number of
    window room boxes emitted.
    """
    if ring_local.shape[0] < 4 or height_m < floor_height_m + 0.4:
        return 0
    if max_windows_per_building <= 0:
        return 0

    btype = building_type.strip().lower()
    if btype in {"shed", "garage", "hut", "kiosk"}:
        return 0

    signed_area = _signed_area_2d(ring_local)
    if abs(signed_area) < 12.0:
        return 0
    # For CCW ring (+area), inward normal of edge (tx, ty) is (-ty, tx).
    # For CW ring (-area), inward normal of edge (tx, ty) is (ty, -tx).
    inward_sign = 1.0 if signed_area > 0.0 else -1.0

    floors = max(1, int(height_m // floor_height_m))
    # Leave a small sill above ground/min_height and margin below eaves.
    z_start = base_z + min_height_m + 0.95 + 0.5 * window_height_m
    z_max = base_z + min_height_m + height_m - 0.55 - 0.5 * window_height_m
    if z_start > z_max:
        return 0

    emitted = 0
    win_idx = 0
    n_edges = ring_local.shape[0] - 1
    # Cap room depth so boxes stay well inside narrow buildings.
    approx_half_depth = max(0.8, min(2.4, math.sqrt(abs(signed_area)) * 0.22))

    for i in range(n_edges):
        if emitted >= max_windows_per_building:
            break
        x0, y0 = float(ring_local[i, 0]), float(ring_local[i, 1])
        x1, y1 = float(ring_local[i + 1, 0]), float(ring_local[i + 1, 1])
        edge_len = math.hypot(x1 - x0, y1 - y0)
        if edge_len < bay_width_m + 0.8:
            continue

        tx, ty = (x1 - x0) / edge_len, (y1 - y0) / edge_len
        inx, iny = -ty * inward_sign, tx * inward_sign
        outx, outy = -inx, -iny

        cols = max(1, int((edge_len - 0.8) // bay_width_m))
        total_span = cols * bay_width_m
        s_start = 0.5 * (edge_len - total_span) + 0.5 * bay_width_m

        for floor in range(floors):
            if emitted >= max_windows_per_building:
                break
            cz = base_z + min_height_m + floor * floor_height_m + 0.95 + 0.5 * window_height_m
            if cz > z_max:
                break
            hw = 0.5 * window_width_m
            hh = 0.5 * window_height_m
            z0, z1 = cz - hh, cz + hh

            for col in range(cols):
                if emitted >= max_windows_per_building:
                    break
                s = s_start + col * bay_width_m
                fx = x0 + tx * s + inx * facade_inset_m
                fy = y0 + ty * s + iny * facade_inset_m

                variant = pick_room_variant(
                    osm_id,
                    win_idx,
                    building_type=building_type,
                    floor=floor,
                )
                depth = min(variant.depth_m, approx_half_depth)
                curtain_seed = _deterministic_unit(osm_id, win_idx, "curtain")

                def _pt(u_off: float, d_off: float, z: float, _fx: float = fx, _fy: float = fy,
                        _tx: float = tx, _ty: float = ty, _inx: float = inx, _iny: float = iny) -> tuple[float, float, float]:
                    return (_fx + _tx * u_off + _inx * d_off, _fy + _ty * u_off + _iny * d_off, z)

                rect = variant.atlas_uv_rect()
                uv00 = _map_rect_uv(rect, 0.0, 0.0)
                uv10 = _map_rect_uv(rect, 1.0, 0.0)
                uv11 = _map_rect_uv(rect, 1.0, 1.0)
                uv01 = _map_rect_uv(rect, 0.0, 1.0)

                # Back wall (faces outward)
                builder.add_quad(
                    _pt(-hw, depth, z0),
                    _pt(hw, depth, z0),
                    _pt(hw, depth, z1),
                    _pt(-hw, depth, z1),
                    normal=(outx, outy, 0.0),
                    uvs=(uv00, uv10, uv11, uv01),
                    material=MAT_INTERIOR_ATLAS,
                )
                # Left side wall (faces +t)
                builder.add_quad(
                    _pt(-hw, 0.0, z0),
                    _pt(-hw, depth, z0),
                    _pt(-hw, depth, z1),
                    _pt(-hw, 0.0, z1),
                    normal=(tx, ty, 0.0),
                    uvs=(uv00, _map_rect_uv(rect, 0.25, 0.0), _map_rect_uv(rect, 0.25, 1.0), uv01),
                    material=MAT_INTERIOR_ATLAS,
                )
                # Right side wall (faces -t)
                builder.add_quad(
                    _pt(hw, depth, z0),
                    _pt(hw, 0.0, z0),
                    _pt(hw, 0.0, z1),
                    _pt(hw, depth, z1),
                    normal=(-tx, -ty, 0.0),
                    uvs=(_map_rect_uv(rect, 0.75, 0.0), uv10, uv11, _map_rect_uv(rect, 0.75, 1.0)),
                    material=MAT_INTERIOR_ATLAS,
                )
                # Floor (faces +Z)
                builder.add_quad(
                    _pt(-hw, 0.0, z0),
                    _pt(hw, 0.0, z0),
                    _pt(hw, depth, z0),
                    _pt(-hw, depth, z0),
                    normal=(0.0, 0.0, 1.0),
                    uvs=(uv00, uv10, _map_rect_uv(rect, 1.0, 0.2), _map_rect_uv(rect, 0.0, 0.2)),
                    material=MAT_INTERIOR_ATLAS,
                )
                # Ceiling (faces -Z)
                builder.add_quad(
                    _pt(-hw, depth, z1),
                    _pt(hw, depth, z1),
                    _pt(hw, 0.0, z1),
                    _pt(-hw, 0.0, z1),
                    normal=(0.0, 0.0, -1.0),
                    uvs=(_map_rect_uv(rect, 0.0, 0.8), _map_rect_uv(rect, 1.0, 0.8), uv11, uv01),
                    material=MAT_INTERIOR_ATLAS,
                )

                # Optional curtain / blind baffle
                if variant.curtain_style != "none" and variant.curtain_coverage > 0.0:
                    d_cur = min(0.14, depth * 0.25)
                    if variant.curtain_style == "blinds":
                        drop = window_height_m * (0.25 + 0.55 * curtain_seed)
                        zc0 = max(z0, z1 - drop)
                        builder.add_quad(
                            _pt(-hw, d_cur, zc0),
                            _pt(hw, d_cur, zc0),
                            _pt(hw, d_cur, z1),
                            _pt(-hw, d_cur, z1),
                            normal=(outx, outy, 0.0),
                            uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                            material=MAT_INTERIOR_CURTAIN,
                        )
                    elif variant.curtain_style == "half_blind":
                        zc1 = z0 + window_height_m * min(0.55, max(0.25, variant.curtain_coverage))
                        builder.add_quad(
                            _pt(-hw, d_cur, z0),
                            _pt(hw, d_cur, z0),
                            _pt(hw, d_cur, zc1),
                            _pt(-hw, d_cur, zc1),
                            normal=(outx, outy, 0.0),
                            uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                            material=MAT_INTERIOR_CURTAIN,
                        )
                    else:
                        w_frac = min(0.45, max(0.15, variant.curtain_coverage * 0.5))
                        dw = window_width_m * w_frac
                        builder.add_quad(
                            _pt(-hw, d_cur, z0),
                            _pt(-hw + dw, d_cur, z0),
                            _pt(-hw + dw, d_cur, z1),
                            _pt(-hw, d_cur, z1),
                            normal=(outx, outy, 0.0),
                            uvs=((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)),
                            material=MAT_INTERIOR_CURTAIN,
                        )
                        builder.add_quad(
                            _pt(hw - dw, d_cur, z0),
                            _pt(hw, d_cur, z0),
                            _pt(hw, d_cur, z1),
                            _pt(hw - dw, d_cur, z1),
                            normal=(outx, outy, 0.0),
                            uvs=((0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)),
                            material=MAT_INTERIOR_CURTAIN,
                        )

                if include_glass:
                    builder.add_quad(
                        _pt(-hw, 0.0, z0),
                        _pt(hw, 0.0, z0),
                        _pt(hw, 0.0, z1),
                        _pt(-hw, 0.0, z1),
                        normal=(outx, outy, 0.0),
                        uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                        material=MAT_INTERIOR_GLASS,
                    )

                emitted += 1
                win_idx += 1

    return emitted
