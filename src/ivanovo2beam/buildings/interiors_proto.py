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

import hashlib
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from ivanovo2beam.beamng.night_lighting import make_window_emissive_stage
from ivanovo2beam.buildings.mesh import Mesh, MeshBuilder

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
