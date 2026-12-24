"""Central Russian architectural PBR material and texture-atlas library.

Synthesizes deterministic, pure-NumPy/Pillow PBR texture sets (base color,
tangent-space OpenGL normal, roughness, optional metallic & opacity cutout)
into ``levels/<id>/art/shapes/buildings/`` and emits BeamNG Material v1.5
definitions into ``main.materials.json`` with zero ``WarningMaterial``.

Design & Draw-Call Hygiene:
- 12 seamlessly tileable wall, plinth, and courtyard materials (preserving all
  legacy ``bld_*`` keys for backward compatibility) plus 5 seamlessly tileable
  roof materials (weathered shifer slate, profnastil steel, bitumen tar).
- 3 shared master atlases / trim sheets covering all expressive facade detail,
  multi-storey LOD1 strips, and private-sector fencing with minimal draw calls:
  1. ``bld_atlas_facade`` (2048x2048): 12 discrete windows / carved nalichniki /
     doors / garage / balcony cells + 4 seamless-U horizontal trim bands.
  2. ``bld_atlas_strips`` (2048x2048): 8 seamless-U horizontal 1-storey facade
     strips (4 bays per repeat) for low-poly LOD1 and apartment blocks.
  3. ``bld_atlas_fence`` (1024x2048): 8 seamless-U horizontal fence & gate
     bands (wood picket with opacity cutout, profnastil, concrete PO-2 slabs,
     gates/wickets).

All AtlasRegion UVs follow COLLADA 1.4.1 / OpenGL bottom-origin V convention
(``v = 0`` at bottom, ``v = 1`` at top), matching ``buildings/mesh.py``.
"""

from __future__ import annotations

import binascii
import hashlib
import json
import math
import struct
import uuid
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

    from numpy.typing import NDArray

#: Fixed UUID namespace for building materials (matches legacy export.py).
_BUILDING_MATERIAL_NS = uuid.UUID("7a31b4e0-9112-4c28-98e6-1c8832a514d2")

#: Default edge length in pixels for tileable wall/roof PBR maps.
DEFAULT_TEX_SIZE: int = 512

#: Default edge length in pixels for master facade/strip atlases.
DEFAULT_ATLAS_SIZE: int = 2048

#: Default dimensions (width, height) for the horizontal fence strip atlas.
DEFAULT_FENCE_WIDTH: int = 1024
DEFAULT_FENCE_HEIGHT: int = 2048

#: Border gutter in pixels around atlas cells/bands (at reference resolution)
#: to prevent bilinear/mipmap bleeding across region boundaries.
ATLAS_GUTTER_PX: int = 4


@dataclass(frozen=True, slots=True)
class BuildingMaterialSpec:
    """BeamNG Material v1.5 specification for an architectural surface or atlas.

    Attributes:
        key: Material identifier bound in COLLADA ``<triangles material=...>``.
        title: Human-readable architectural description.
        ground_type: BeamNG groundType tag (``CONCRETE``, ``WOOD``, ``METAL``, etc.).
        texture_stem: Filename stem inside ``art/shapes/buildings/``. Variants with
            identical surface relief share ``geom_stem`` for ``_nm``/``_r``/``_m``.
        geom_stem: Shared geometry/relief filename stem for normal/roughness/metallic
            maps (defaults to ``texture_stem`` when equal).
        tile_width_m: Physical horizontal repeat in metres for free-tiling surfaces.
        tile_height_m: Physical vertical repeat in metres for free-tiling surfaces.
        normal_strength: Subtle BeamNG ``normalMapStrength`` scalar in ``Stages[0]``.
        roughness_factor: Scalar multiplier applied to ``roughnessMap``.
        metallic_factor: Scalar multiplier applied to ``metallicMap`` (or 0.0).
        has_metallic: Whether a ``_m.data.png`` map is emitted.
        alpha_test: Enable cutout alpha test (used for picket fences).
        alpha_ref: Cutout alpha threshold ``0..255``.
        double_sided: Render both front and back faces (used for thin fences).
        base_color_factor: RGBA tint in ``Stages[0].baseColorFactor``.
        is_atlas: True for shared multi-region atlas/trim-sheet materials.
    """

    key: str
    title: str
    ground_type: str
    texture_stem: str
    geom_stem: str | None = None
    tile_width_m: float = 3.2
    tile_height_m: float = 2.8
    normal_strength: float = 0.45
    roughness_factor: float = 1.0
    metallic_factor: float = 0.0
    has_metallic: bool = False
    alpha_test: bool = False
    alpha_ref: int = 0
    double_sided: bool = False
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    is_atlas: bool = False

    @property
    def relief_stem(self) -> str:
        """Stem used for ``_nm.normal.png``, ``_r.data.png``, and ``_m.data.png``."""
        return self.geom_stem or self.texture_stem

    @property
    def base_color_map(self) -> str:
        """Relative base-color texture filename emitted in ``art/shapes/buildings/``."""
        return f"{self.texture_stem}_b.color.png"

    @property
    def normal_map(self) -> str:
        """Relative tangent-space normal map filename."""
        return f"{self.relief_stem}_nm.normal.png"

    @property
    def roughness_map(self) -> str:
        """Relative roughness map filename."""
        return f"{self.relief_stem}_r.data.png"

    def persistent_id(self) -> str:
        """Deterministic UUIDv5 matching historical ``export.py`` IDs."""
        return str(uuid.uuid5(_BUILDING_MATERIAL_NS, self.key))

    def texture_paths(self, level_id: str) -> dict[str, str]:
        """Return BeamNG VFS texture paths under ``/levels/<id>/art/shapes/buildings/``."""
        root = f"/levels/{level_id}/art/shapes/buildings"
        rel_stem = self.relief_stem
        paths = {
            "baseColorMap": f"{root}/{self.texture_stem}_b.color.png",
            "normalMap": f"{root}/{rel_stem}_nm.normal.png",
            "roughnessMap": f"{root}/{rel_stem}_r.data.png",
        }
        if self.has_metallic:
            paths["metallicMap"] = f"{root}/{rel_stem}_m.data.png"
        if self.alpha_test:
            paths["opacityMap"] = f"{root}/{self.texture_stem}_o.data.png"
        return paths


@dataclass(frozen=True, slots=True)
class ExternalPBRMaterialSpec:
    """BeamNG Material v1.5 spec backed directly by official ``/assets/materials/*.dds`` PBR maps."""

    key: str
    title: str
    ground_type: str
    base_color_map: str
    normal_map: str
    roughness_map: str
    ao_map: str | None = None
    metallic_map: str | None = None
    opacity_map: str | None = None
    tile_width_m: float = 2.8
    tile_height_m: float = 2.8
    normal_strength: float = 0.85
    roughness_factor: float = 1.0
    metallic_factor: float = 0.0
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    alpha_test: bool = False
    alpha_ref: int = 0
    double_sided: bool = False
    dynamic_cubemap: bool = False
    clear_coat: float = 0.0
    clear_coat_roughness: float = 0.08

    def persistent_id(self) -> str:
        """Deterministic UUIDv5 matching building material ID conventions."""
        return str(uuid.uuid5(_BUILDING_MATERIAL_NS, self.key))


#: Alias for concise external imports.
MaterialSpec = BuildingMaterialSpec


@dataclass(frozen=True, slots=True)
class AtlasRegion:
    """Normalized OpenGL-convention (bottom-origin V) sub-rect inside an atlas.

    Attributes:
        key: Region identifier (e.g. ``"win_izba_nalichnik_white"``).
        material: Target BeamNG atlas material key (``"bld_atlas_facade"``, etc.).
        u0: Left U coordinate (inset by gutter for discrete cells; 0.0 if ``wrap_u``).
        v0: Bottom V coordinate (inset by gutter).
        u1: Right U coordinate (inset by gutter for discrete cells; 1.0 if ``wrap_u``).
        v1: Top V coordinate (inset by gutter).
        wrap_u: If True, U tiles seamlessly across ``[0, 1]`` for arbitrary edge lengths.
        tile_width_m: Recommended physical width in metres per 1.0 U repeat.
        tile_height_m: Recommended physical height in metres spanning ``[v0, v1]``.
    """

    key: str
    material: str
    u0: float
    v0: float
    u1: float
    v1: float
    wrap_u: bool
    tile_width_m: float
    tile_height_m: float

    @property
    def rect(self) -> tuple[float, float, float, float]:
        """Return ``(u0, v0, u1, v1)``."""
        return (self.u0, self.v0, self.u1, self.v1)

    def map_uv(self, u_local: float, v_local: float) -> tuple[float, float]:
        """Map local coordinates onto this atlas region.

        For ``wrap_u=False`` (discrete windows/doors), ``u_local`` is clamped to
        ``[0, 1]`` and mapped inside ``[u0, u1]``. For ``wrap_u=True`` (trim strips,
        facade strips, fences), ``u_local`` wraps freely along U while ``v_local``
        is clamped into ``[v0, v1]``.
        """
        v_clamped = min(max(float(v_local), 0.0), 1.0)
        v = self.v0 + v_clamped * (self.v1 - self.v0)
        if self.wrap_u:
            u = self.u0 + float(u_local) * (self.u1 - self.u0)
        else:
            u_clamped = min(max(float(u_local), 0.0), 1.0)
            u = self.u0 + u_clamped * (self.u1 - self.u0)
        return (u, v)


# ---------------------------------------------------------------------------
# Material Catalog (17 tileable surfaces + 3 shared master atlases = 20 total)
# ---------------------------------------------------------------------------

_MATERIAL_SPECS: tuple[BuildingMaterialSpec, ...] = (
    # --- Walls, Plinths & Courtyard Pads (12 tileable materials) ---
    BuildingMaterialSpec(
        key="bld_brick_industrial",
        title="Red-brick textile mills (BIM, NIM, Krasnaya Talka)",
        ground_type="CONCRETE",
        texture_stem="t_bld_brick_industrial",
        tile_width_m=2.4,
        tile_height_m=2.0,
        normal_strength=0.68,
    ),
    BuildingMaterialSpec(
        key="bld_brick_khrushchevka",
        title="Soviet silicate/ochre brick blocks (Khrushchevkas <=5F)",
        ground_type="CONCRETE",
        texture_stem="t_bld_brick_khrushchevka",
        geom_stem="t_bld_brick_industrial",
        tile_width_m=2.4,
        tile_height_m=2.0,
        normal_strength=0.68,
    ),
    BuildingMaterialSpec(
        key="bld_brick_residential",
        title="Muted red-brown brick for Russian private houses and cottages",
        ground_type="CONCRETE",
        texture_stem="t_bld_brick_residential",
        geom_stem="t_bld_brick_industrial",
        tile_width_m=2.4,
        tile_height_m=2.0,
        normal_strength=0.64,
    ),
    BuildingMaterialSpec(
        key="bld_concrete_panel",
        title="Soviet precast concrete panel blocks (Brezhnevkas >=6F)",
        ground_type="CONCRETE",
        texture_stem="t_bld_concrete_panel",
        tile_width_m=3.2,
        tile_height_m=2.8,
        normal_strength=0.70,
    ),
    BuildingMaterialSpec(
        key="bld_plaster_civic",
        title="Constructivist monuments and civic buildings (schools, clinics)",
        ground_type="CONCRETE",
        texture_stem="t_bld_plaster_civic",
        tile_width_m=4.0,
        tile_height_m=3.0,
        normal_strength=0.60,
    ),
    BuildingMaterialSpec(
        key="bld_wood_wall",
        title="Russian wooden houses (natural weathered timber clapboard)",
        ground_type="WOOD",
        texture_stem="t_bld_wood_wall",
        tile_width_m=3.2,
        tile_height_m=2.4,
        normal_strength=0.64,
    ),
    BuildingMaterialSpec(
        key="bld_wood_sage",
        title="Muted sage-green painted wooden siding (private houses & dachas)",
        ground_type="WOOD",
        texture_stem="t_bld_wood_sage",
        geom_stem="t_bld_wood_wall",
        tile_width_m=3.2,
        tile_height_m=2.4,
        normal_strength=0.62,
    ),
    BuildingMaterialSpec(
        key="bld_wood_ochre",
        title="Muted warm ochre painted wooden siding (private houses & dachas)",
        ground_type="WOOD",
        texture_stem="t_bld_wood_ochre",
        geom_stem="t_bld_wood_wall",
        tile_width_m=3.2,
        tile_height_m=2.4,
        normal_strength=0.62,
    ),
    BuildingMaterialSpec(
        key="bld_wood_blue",
        title="Faded slate-blue painted wooden siding (Russian village houses)",
        ground_type="WOOD",
        texture_stem="t_bld_wood_blue",
        geom_stem="t_bld_wood_wall",
        tile_width_m=3.2,
        tile_height_m=2.4,
        normal_strength=0.62,
    ),
    BuildingMaterialSpec(
        key="bld_wood_shed",
        title="Weathered timber planks for sheds, barns and outbuildings",
        ground_type="WOOD",
        texture_stem="t_bld_wood_shed",
        tile_width_m=3.2,
        tile_height_m=2.4,
        normal_strength=0.66,
    ),
    BuildingMaterialSpec(
        key="bld_plinth_stone",
        title="Natural light-medium weathered concrete plaster foundation plinth (tsokol)",
        ground_type="CONCRETE",
        texture_stem="t_bld_plinth_stone",
        tile_width_m=3.2,
        tile_height_m=2.0,
        normal_strength=0.62,
    ),
    BuildingMaterialSpec(
        key="bld_courtyard_pad",
        title="Compacted courtyard gravel and concrete yard pad",
        ground_type="DIRT",
        texture_stem="t_bld_courtyard_pad",
        tile_width_m=4.0,
        tile_height_m=4.0,
        normal_strength=0.55,
    ),
    # --- Roofs (5 tileable materials) ---
    BuildingMaterialSpec(
        key="bld_roof_slate",
        title="Weathered grey wavy shifer slate roofs for houses, sheds and churches",
        ground_type="CONCRETE",
        texture_stem="t_bld_roof_slate",
        tile_width_m=2.2,
        tile_height_m=2.2,
        normal_strength=0.68,
    ),
    BuildingMaterialSpec(
        key="bld_roof_metal",
        title="Galvanized corrugated profnastil metal roofs",
        ground_type="METAL",
        texture_stem="t_bld_roof_metal",
        tile_width_m=2.0,
        tile_height_m=2.0,
        normal_strength=0.66,
        metallic_factor=1.0,
        has_metallic=True,
    ),
    BuildingMaterialSpec(
        key="bld_roof_metal_green",
        title="Muted forest-green coated profnastil roofing for dachas and cottages",
        ground_type="METAL",
        texture_stem="t_bld_roof_metal_green",
        geom_stem="t_bld_roof_metal",
        tile_width_m=2.0,
        tile_height_m=2.0,
        normal_strength=0.62,
        metallic_factor=0.35,
        has_metallic=True,
    ),
    BuildingMaterialSpec(
        key="bld_roof_metal_red",
        title="Muted burgundy-terracotta coated profnastil roofing for Russian houses",
        ground_type="METAL",
        texture_stem="t_bld_roof_metal_red",
        geom_stem="t_bld_roof_metal",
        tile_width_m=2.0,
        tile_height_m=2.0,
        normal_strength=0.62,
        metallic_factor=0.35,
        has_metallic=True,
    ),
    BuildingMaterialSpec(
        key="bld_roof_tar",
        title="Built-up bitumen/ruberoid flat roof for apartment blocks and factories",
        ground_type="ASPHALT",
        texture_stem="t_bld_roof_tar",
        tile_width_m=4.0,
        tile_height_m=4.0,
        normal_strength=0.62,
    ),
    # --- Master Atlases & Trim Sheets (3 materials) ---
    BuildingMaterialSpec(
        key="bld_atlas_facade",
        title="Shared facade atlas: windows, carved nalichniki, doors, balconies & trims",
        ground_type="CONCRETE",
        texture_stem="t_bld_atlas_facade",
        tile_width_m=1.0,
        tile_height_m=1.0,
        normal_strength=0.70,
        metallic_factor=1.0,
        has_metallic=True,
        is_atlas=True,
    ),
    BuildingMaterialSpec(
        key="bld_atlas_strips",
        title="Shared 1-storey horizontal facade strips for LOD1 and apartment bays",
        ground_type="CONCRETE",
        texture_stem="t_bld_atlas_strips",
        tile_width_m=12.0,
        tile_height_m=3.0,
        normal_strength=0.70,
        metallic_factor=1.0,
        has_metallic=True,
        is_atlas=True,
    ),
    BuildingMaterialSpec(
        key="bld_atlas_fence",
        title="Shared Russian fence & gate strip atlas (wood, profnastil, PO-2, wrought picket, yard railing, hedge)",
        ground_type="WOOD",
        texture_stem="t_bld_atlas_fence",
        tile_width_m=2.5,
        tile_height_m=1.8,
        normal_strength=0.68,
        metallic_factor=1.0,
        has_metallic=True,
        alpha_test=True,
        alpha_ref=128,
        double_sided=True,
        is_atlas=True,
    ),
)

#: Master catalog keyed by BeamNG material name (core 20 materials).
BUILDING_MATERIALS: dict[str, BuildingMaterialSpec] = {m.key: m for m in _MATERIAL_SPECS}
BUILDING_MATERIAL_SPECS = BUILDING_MATERIALS

#: Dedicated metallic PBR materials for Russian Orthodox onion domes & crosses.
_DOME_MATERIAL_SPECS: tuple[BuildingMaterialSpec, ...] = (
    BuildingMaterialSpec(
        key="bld_dome_gold",
        title="Gilded gold-leaf Orthodox onion dome with standing seams",
        ground_type="METAL",
        texture_stem="t_bld_dome_gold",
        tile_width_m=2.0,
        tile_height_m=2.0,
        normal_strength=0.40,
        roughness_factor=1.0,
        metallic_factor=1.0,
        has_metallic=True,
    ),
    BuildingMaterialSpec(
        key="bld_dome_blue",
        title="Orthodox cobalt-blue painted dome with muted star speckles",
        ground_type="METAL",
        texture_stem="t_bld_dome_blue",
        tile_width_m=2.0,
        tile_height_m=2.0,
        normal_strength=0.40,
        roughness_factor=1.0,
        metallic_factor=1.0,
        has_metallic=True,
    ),
    BuildingMaterialSpec(
        key="bld_dome_green",
        title="Patinated emerald/malachite copper Orthodox dome with standing seams",
        ground_type="METAL",
        texture_stem="t_bld_dome_green",
        tile_width_m=2.0,
        tile_height_m=2.0,
        normal_strength=0.42,
        roughness_factor=1.0,
        metallic_factor=1.0,
        has_metallic=True,
    ),
)

#: Orthodox dome materials keyed by material name.
DOME_MATERIALS: dict[str, BuildingMaterialSpec] = {m.key: m for m in _DOME_MATERIAL_SPECS}

#: Additional regional roof palette variants (keeps core ``BUILDING_MATERIALS`` at 20).
_EXTENDED_ROOF_SPECS: tuple[BuildingMaterialSpec, ...] = (
    BuildingMaterialSpec(
        key="bld_roof_metal_blue",
        title="Deep muted cobalt-blue coated profnastil roofing",
        ground_type="METAL",
        texture_stem="t_bld_roof_metal_blue",
        geom_stem="t_bld_roof_metal",
        tile_width_m=2.0,
        tile_height_m=2.0,
        normal_strength=0.62,
        metallic_factor=0.35,
        has_metallic=True,
    ),
    BuildingMaterialSpec(
        key="bld_roof_graphite",
        title="Matte dark graphite standing-seam/profnastil urban roofing",
        ground_type="METAL",
        texture_stem="t_bld_roof_graphite",
        geom_stem="t_bld_roof_metal",
        tile_width_m=2.0,
        tile_height_m=2.0,
        normal_strength=0.64,
        metallic_factor=0.30,
        has_metallic=True,
    ),
    BuildingMaterialSpec(
        key="bld_roof_terracotta",
        title="Warm weathered terracotta-red pitched roofing",
        ground_type="CONCRETE",
        texture_stem="t_bld_roof_terracotta",
        geom_stem="t_bld_roof_slate",
        tile_width_m=2.2,
        tile_height_m=2.2,
        normal_strength=0.66,
    ),
)

#: Extended roof materials keyed by material name.
EXTENDED_ROOF_MATERIALS: dict[str, BuildingMaterialSpec] = {m.key: m for m in _EXTENDED_ROOF_SPECS}

#: Extended architectural materials (keeps core ``BUILDING_MATERIALS`` at 20).
_EXTENDED_ARCHITECTURAL_SPECS: tuple[BuildingMaterialSpec, ...] = (
    BuildingMaterialSpec(
        key="bld_church_plaster",
        title="Smooth whitewashed Russian Orthodox lime-plaster masonry",
        ground_type="CONCRETE",
        texture_stem="t_bld_church_plaster",
        tile_width_m=4.0,
        tile_height_m=4.0,
        normal_strength=0.28,
        roughness_factor=1.0,
    ),
)

#: Extended architectural materials keyed by material name.
EXTENDED_ARCHITECTURAL_MATERIALS: dict[str, BuildingMaterialSpec] = {
    m.key: m for m in _EXTENDED_ARCHITECTURAL_SPECS
}

#: Official BeamNG 0.41 shared 2K/1K scanned Photo-PBR architectural materials.
#: Every VFS path below is verified inside BeamNG 0.41 content/assets/materials/*.zip
#: (100% public, zero CCD dependencies, zero WarningMaterial).
_PBR_ARCH_SPECS: tuple[ExternalPBRMaterialSpec, ...] = (
    # --- Brick Walls (real scanned masonry) ---
    ExternalPBRMaterialSpec(
        key="bld_pbr_brick_red",
        title="Scanned red brick masonry (Ivanovo mills & brick blocks)",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/brick/brick_plain/t_bricks_red_01_b.color.dds",
        normal_map="/assets/materials/tileable/brick/brick_plain/t_bricks_red_01_nm.normal.dds",
        roughness_map="/assets/materials/tileable/brick/brick_plain/t_bricks_red_01_r.data.dds",
        ao_map="/assets/materials/tileable/brick/brick_plain/t_bricks_red_01_ao.data.dds",
        tile_width_m=2.2,
        tile_height_m=1.8,
        normal_strength=1.20,
        roughness_factor=0.95,
        base_color_factor=(0.76, 0.70, 0.66, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_brick_silicate",
        title="Soviet warm cream silicate brick (Khrushchevkas & Sheremetevsky Ave)",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/brick/t_brick_white_paint_01/t_brick_white_paint_01_b.color.dds",
        normal_map="/assets/materials/tileable/brick/t_brick_white_paint_01/t_brick_white_paint_01_nm.normal.dds",
        roughness_map="/assets/materials/tileable/brick/t_brick_white_paint_01/t_brick_white_paint_01_r.data.dds",
        ao_map="/assets/materials/tileable/brick/t_brick_white_paint_01/t_brick_white_paint_01_ao.data.dds",
        tile_width_m=2.2,
        tile_height_m=1.8,
        normal_strength=1.15,
        roughness_factor=0.94,
        base_color_factor=(0.70, 0.67, 0.61, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_brick_old",
        title="Weathered historic dark-red brick (Ivanovo textile mills & heritage)",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/brick/t_italy_bld_old_bricks/t_italy_bld_old_bricks_b.color.dds",
        normal_map="/assets/materials/tileable/brick/t_italy_bld_old_bricks/t_italy_bld_old_bricks_nm.normal.dds",
        roughness_map="/assets/materials/tileable/brick/t_italy_bld_old_bricks/t_italy_bld_old_bricks_r.data.dds",
        tile_width_m=2.4,
        tile_height_m=2.0,
        normal_strength=1.20,
        roughness_factor=0.96,
        base_color_factor=(0.72, 0.65, 0.60, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_brick_ochre",
        title="Warm ochre-tan Soviet brick (Khrushchevkas & residential blocks)",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/brick/m_bricks_01/t_bricks_01_b.color.dds",
        normal_map="/assets/materials/tileable/brick/m_bricks_01/t_bricks_01_nm.normal.dds",
        roughness_map="/assets/materials/tileable/brick/m_bricks_01/t_bricks_01_r.data.dds",
        ao_map="/assets/materials/tileable/brick/m_bricks_01/t_bricks_01_ao.data.dds",
        tile_width_m=2.2,
        tile_height_m=1.8,
        normal_strength=1.15,
        roughness_factor=0.94,
        base_color_factor=(0.78, 0.72, 0.62, 1.0),
    ),
    # --- Precast Concrete Panels (Brezhnevkas & modern blocks) ---
    ExternalPBRMaterialSpec(
        key="bld_pbr_panel_grey",
        title="Soviet precast concrete panel (cool weathered grey)",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast_01_b.color.dds",
        normal_map="/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast_01_nm.normal.dds",
        roughness_map="/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast_01_r.data.dds",
        ao_map="/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast_01_ao.data.dds",
        tile_width_m=3.2,
        tile_height_m=2.8,
        normal_strength=0.90,
        roughness_factor=0.92,
        base_color_factor=(0.58, 0.60, 0.62, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_panel_cream",
        title="Brutalist/Soviet precast concrete slabs (warm muted beige-grey)",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/concrete/slabs_brutalist/t_slabs_brutalist_b.color.dds",
        normal_map="/assets/materials/tileable/concrete/slabs_brutalist/t_slabs_brutalist_nm.normal.dds",
        roughness_map="/assets/materials/tileable/concrete/slabs_brutalist/t_slabs_brutalist_r.data.dds",
        ao_map="/assets/materials/tileable/concrete/slabs_brutalist/t_slabs_brutalist_ao.data.dds",
        tile_width_m=3.2,
        tile_height_m=2.8,
        normal_strength=0.90,
        roughness_factor=0.92,
        base_color_factor=(0.66, 0.63, 0.56, 1.0),
    ),
    # --- Stucco / Plaster (Constructivist, Stalinka & Civic landmarks) ---
    ExternalPBRMaterialSpec(
        key="bld_pbr_plaster_grey",
        title="Constructivist cool blue-grey stucco (matches Hotel Tsentralnaya / Sheremetevsky #1)",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_b.color.dds",
        normal_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_nm.normal.dds",
        roughness_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_r.data.dds",
        ao_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_ao.data.dds",
        tile_width_m=3.6,
        tile_height_m=3.2,
        normal_strength=0.75,
        roughness_factor=0.93,
        base_color_factor=(0.56, 0.60, 0.64, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_plaster_ochre",
        title="Warm weathered ochre stucco (Ivanovo Constructivist & Stalinist facades)",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/plaster/m_worn_brushed_plaster/t_worn_brushed_plaster_b.color.dds",
        normal_map="/assets/materials/tileable/plaster/m_worn_brushed_plaster/t_worn_brushed_plaster_nm.normal.dds",
        roughness_map="/assets/materials/tileable/plaster/m_worn_brushed_plaster/t_worn_brushed_plaster_r.data.dds",
        ao_map="/assets/materials/tileable/plaster/m_worn_brushed_plaster/t_worn_brushed_plaster_ao.data.dds",
        tile_width_m=3.6,
        tile_height_m=3.2,
        normal_strength=0.95,
        roughness_factor=0.94,
        base_color_factor=(0.68, 0.59, 0.42, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_plaster_terracotta",
        title="Muted pale terracotta plaster (Stalinka & Constructivist accent bays)",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/plaster/m_plaster_worn_01/t_plaster_worn_01_b.color.dds",
        normal_map="/assets/materials/tileable/plaster/m_plaster_worn_01/t_plaster_worn_01_nm.normal.dds",
        roughness_map="/assets/materials/tileable/plaster/m_plaster_worn_01/t_plaster_worn_01_r.data.dds",
        ao_map="/assets/materials/tileable/plaster/m_plaster_worn_01/t_plaster_worn_01_ao.data.dds",
        tile_width_m=3.6,
        tile_height_m=3.2,
        normal_strength=0.80,
        roughness_factor=0.94,
        base_color_factor=(0.68, 0.44, 0.36, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_plaster_sage",
        title="Muted sage-green plaster (civic & residential blocks)",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_b.color.dds",
        normal_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_nm.normal.dds",
        roughness_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_r.data.dds",
        ao_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_ao.data.dds",
        tile_width_m=3.6,
        tile_height_m=3.2,
        normal_strength=0.72,
        roughness_factor=0.94,
        base_color_factor=(0.50, 0.57, 0.52, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_plaster_cream",
        title="Weathered warm cream-stone stucco (never blown-out white)",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_b.color.dds",
        normal_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_nm.normal.dds",
        roughness_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_r.data.dds",
        ao_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_ao.data.dds",
        tile_width_m=3.6,
        tile_height_m=3.2,
        normal_strength=0.72,
        roughness_factor=0.93,
        base_color_factor=(0.68, 0.65, 0.58, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_plaster_church",
        title="Weathered warm off-white Orthodox church stucco plaster",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_b.color.dds",
        normal_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_nm.normal.dds",
        roughness_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_r.data.dds",
        ao_map="/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_ao.data.dds",
        tile_width_m=3.6,
        tile_height_m=3.2,
        normal_strength=0.65,
        roughness_factor=0.92,
        base_color_factor=(0.80, 0.79, 0.76, 1.0),
    ),
    # --- Grounding Plinths, Architectural Trim, Frames & Railings ---
    ExternalPBRMaterialSpec(
        key="bld_pbr_plinth_dark",
        title="Dark charcoal-grey concrete/stone tsokol plinth grounding buildings on sidewalks",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_b.color.dds",
        normal_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_nm.normal.dds",
        roughness_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_r.data.dds",
        ao_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_ao.data.dds",
        tile_width_m=2.6,
        tile_height_m=2.0,
        normal_strength=0.90,
        roughness_factor=0.92,
        base_color_factor=(0.36, 0.38, 0.40, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_trim_concrete",
        title="Weathered architectural concrete for reveals, sills, cornices & pilasters",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_b.color.dds",
        normal_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_nm.normal.dds",
        roughness_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_r.data.dds",
        ao_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_ao.data.dds",
        tile_width_m=2.4,
        tile_height_m=2.4,
        normal_strength=0.72,
        roughness_factor=0.90,
        base_color_factor=(0.64, 0.63, 0.60, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_frame_white",
        title="Crisp off-white PVC window frames, mullions & glazed loggias",
        ground_type="PLASTIC",
        base_color_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_b.color.dds",
        normal_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_nm.normal.dds",
        roughness_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_r.data.dds",
        tile_width_m=1.5,
        tile_height_m=1.5,
        normal_strength=0.18,
        roughness_factor=0.42,
        base_color_factor=(0.76, 0.76, 0.74, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_frame_dark",
        title="Dark charcoal aluminum window/storefront frames, sills & canopies",
        ground_type="METAL",
        base_color_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_b.color.dds",
        normal_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_nm.normal.dds",
        roughness_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_r.data.dds",
        tile_width_m=1.5,
        tile_height_m=1.5,
        normal_strength=0.15,
        roughness_factor=0.38,
        metallic_factor=0.52,
        base_color_factor=(0.17, 0.19, 0.21, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_frame_wood",
        title="Weathered dark-brown painted wood frames (Stalinka & heritage windows)",
        ground_type="WOOD",
        base_color_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_b.color.dds",
        normal_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_nm.normal.dds",
        roughness_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_r.data.dds",
        tile_width_m=1.5,
        tile_height_m=1.5,
        normal_strength=0.22,
        roughness_factor=0.62,
        base_color_factor=(0.30, 0.22, 0.17, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_balcony_cladding",
        title="Muted corrugated cladding for Soviet/modern renovated balconies",
        ground_type="METAL",
        base_color_map="/assets/materials/tileable/metal/corrugated_modern/t_metal_corrugated_01_b.color.dds",
        normal_map="/assets/materials/tileable/metal/corrugated_modern/t_metal_corrugated_01_nm.normal.dds",
        roughness_map="/assets/materials/tileable/metal/corrugated_modern/t_metal_corrugated_01_r.data.dds",
        ao_map="/assets/materials/tileable/metal/corrugated_modern/t_metal_corrugated_01_ao.data.dds",
        metallic_map="/assets/materials/tileable/metal/corrugated_modern/t_metal_corrugated_01_m.data.dds",
        tile_width_m=1.4,
        tile_height_m=1.2,
        normal_strength=0.85,
        roughness_factor=0.72,
        metallic_factor=0.35,
        base_color_factor=(0.56, 0.58, 0.60, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_balcony_rail",
        title="Cutout wrought-iron/steel balcony railing (open Soviet balconies)",
        ground_type="METAL",
        base_color_map="/assets/materials/trim/metal/railings/t_railings_01_b.color.dds",
        normal_map="/assets/materials/trim/metal/railings/t_railings_01_nm.normal.dds",
        roughness_map="/assets/materials/trim/metal/railings/t_railings_01_r.data.dds",
        ao_map="/assets/materials/trim/metal/railings/t_railings_01_ao.data.dds",
        opacity_map="/assets/materials/trim/metal/railings/t_railings_01_o.data.dds",
        tile_width_m=1.2,
        tile_height_m=1.0,
        normal_strength=0.75,
        roughness_factor=0.65,
        metallic_factor=0.60,
        base_color_factor=(0.24, 0.26, 0.28, 1.0),
        alpha_test=True,
        alpha_ref=120,
        double_sided=True,
    ),
    # --- Roofs (Real Scanned PBR) ---
    ExternalPBRMaterialSpec(
        key="bld_pbr_roof_tar",
        title="Weathered grey bitumen/gravel flat roof (apartment blocks & commercial)",
        ground_type="ASPHALT",
        base_color_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_b.color.dds",
        normal_map="/assets/materials/tileable/roofing/asphalt_roof/t_asphalt_roof_nm.normal.dds",
        roughness_map="/assets/materials/tileable/roofing/asphalt_roof/t_asphalt_roof_r.data.dds",
        ao_map="/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_ao.data.dds",
        tile_width_m=4.2,
        tile_height_m=4.2,
        normal_strength=0.95,
        roughness_factor=0.94,
        base_color_factor=(0.56, 0.57, 0.58, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_roof_metal",
        title="Standing-seam weathered galvanized steel roof & downspouts",
        ground_type="METAL",
        base_color_map="/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_b.color.dds",
        normal_map="/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_nm.normal.dds",
        roughness_map="/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_r.data.dds",
        ao_map="/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_ao.data.dds",
        metallic_map="/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_m.data.dds",
        tile_width_m=2.0,
        tile_height_m=2.0,
        normal_strength=0.80,
        roughness_factor=0.72,
        metallic_factor=0.68,
        base_color_factor=(0.56, 0.59, 0.62, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_roof_metal_blue",
        title="Royal-blue standing-seam metal roof for Russian Orthodox cathedrals",
        ground_type="METAL",
        base_color_map="/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_b.color.dds",
        normal_map="/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_nm.normal.dds",
        roughness_map="/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_r.data.dds",
        ao_map="/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_ao.data.dds",
        metallic_map="/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_m.data.dds",
        tile_width_m=2.0,
        tile_height_m=2.0,
        normal_strength=0.78,
        roughness_factor=0.58,
        metallic_factor=0.72,
        base_color_factor=(0.14, 0.28, 0.56, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_roof_slate",
        title="Weathered grey wavy slate roof (shifer)",
        ground_type="CONCRETE",
        base_color_map="/assets/materials/tileable/roofing/t_slate_rooftiles_01/t_slate_rooftiles_01_b.color.dds",
        normal_map="/assets/materials/tileable/roofing/t_slate_rooftiles_01/t_slate_rooftiles_01_nm.normal.dds",
        roughness_map="/assets/materials/tileable/roofing/t_slate_rooftiles_01/t_slate_rooftiles_01_r.data.dds",
        tile_width_m=2.2,
        tile_height_m=2.2,
        normal_strength=0.90,
        roughness_factor=0.94,
        base_color_factor=(0.60, 0.61, 0.63, 1.0),
    ),
    ExternalPBRMaterialSpec(
        key="bld_pbr_wood_clapboard",
        title="Weathered timber weatherboards (Russian wooden houses)",
        ground_type="WOOD",
        base_color_map="/assets/materials/tileable/wood/weatherboards/t_weatherboards_b.color.dds",
        normal_map="/assets/materials/tileable/wood/weatherboards/t_weatherboards_nm.normal.dds",
        roughness_map="/assets/materials/tileable/wood/weatherboards/t_weatherboards_r.data.dds",
        ao_map="/assets/materials/tileable/wood/weatherboards/t_weatherboards_ao.data.dds",
        tile_width_m=2.8,
        tile_height_m=2.2,
        normal_strength=0.90,
        roughness_factor=0.92,
        base_color_factor=(0.62, 0.54, 0.44, 1.0),
    ),
)

#: Official BeamNG 0.41 Photo-PBR building materials keyed by name.
PBR_ARCH_MATERIALS: dict[str, ExternalPBRMaterialSpec] = {m.key: m for m in _PBR_ARCH_SPECS}
# Same stucco maps as the hotel wings; only the pigment changes inside the loggias.
PBR_ARCH_MATERIALS["bld_pbr_plaster_oxide"] = replace(
    PBR_ARCH_MATERIALS["bld_pbr_plaster_grey"],
    key="bld_pbr_plaster_oxide",
    title="Iron-oxide red Constructivist loggia plaster",
    base_color_factor=(0.62, 0.095, 0.065, 1.0),
)

#: Additional dedicated architectural materials (local high-res glass interiors,
#: enamel address plaques & modern 2020s Russian retail fascia signboards).
_SPECIAL_ARCH_SPECS: tuple[BuildingMaterialSpec, ...] = (
    BuildingMaterialSpec(
        key="bld_glass_interiors",
        title="Reflective architectural glass with 16 varied room/curtain/storefront interiors & soft warm night glow",
        ground_type="METAL",
        texture_stem="t_bld_glass_interiors",
        tile_width_m=1.0,
        tile_height_m=1.0,
        normal_strength=0.22,
        roughness_factor=1.0,
        metallic_factor=1.0,
        has_metallic=True,
        is_atlas=True,
    ),
    BuildingMaterialSpec(
        key="bld_plaque_atlas",
        title="Crisp blue/white Russian enamel street address plaques (from OSM addr:* tags)",
        ground_type="METAL",
        texture_stem="t_bld_plaque_atlas",
        tile_width_m=1.0,
        tile_height_m=1.0,
        normal_strength=0.35,
        roughness_factor=1.0,
        metallic_factor=1.0,
        has_metallic=True,
        is_atlas=True,
    ),
    BuildingMaterialSpec(
        key="bld_shop_signs_v2",
        title="Modern 2020s Russian retail fascia signboard atlas (OSM name=* + authentic defaults)",
        ground_type="PLASTIC",
        texture_stem="t_bld_shop_signs_v2",
        tile_width_m=1.0,
        tile_height_m=1.0,
        normal_strength=0.35,
        roughness_factor=1.0,
        metallic_factor=1.0,
        has_metallic=True,
        is_atlas=True,
    ),
)

SPECIAL_ARCH_MATERIALS: dict[str, BuildingMaterialSpec] = {m.key: m for m in _SPECIAL_ARCH_SPECS}

#: Combined catalog of core 20 building materials plus Orthodox dome, extended roof,
#: architectural whitewash, and specialized glass/plaque/retail-sign atlases.
ALL_BUILDING_MATERIALS: dict[str, BuildingMaterialSpec] = {
    **BUILDING_MATERIALS,
    **DOME_MATERIALS,
    **EXTENDED_ROOF_MATERIALS,
    **EXTENDED_ARCHITECTURAL_MATERIALS,
    **SPECIAL_ARCH_MATERIALS,
}


# ---------------------------------------------------------------------------
# Atlas Region Registry (OpenGL V-up UV Coordinates)
# ---------------------------------------------------------------------------


def _cell_region(
    key: str,
    col: int,
    row_from_top: int,
    *,
    tile_width_m: float,
    tile_height_m: float,
    atlas_size: int = DEFAULT_ATLAS_SIZE,
    gutter: int = ATLAS_GUTTER_PX,
) -> AtlasRegion:
    """Create a discrete 4x4 cell region in ``bld_atlas_facade`` (inset by gutter)."""
    cell = atlas_size // 4
    x0_px = col * cell + gutter
    x1_px = (col + 1) * cell - gutter
    y_top_px = row_from_top * cell + gutter
    y_bot_px = (row_from_top + 1) * cell - gutter
    return AtlasRegion(
        key=key,
        material="bld_atlas_facade",
        u0=x0_px / atlas_size,
        v0=1.0 - y_bot_px / atlas_size,
        u1=x1_px / atlas_size,
        v1=1.0 - y_top_px / atlas_size,
        wrap_u=False,
        tile_width_m=tile_width_m,
        tile_height_m=tile_height_m,
    )


def _band_region(
    key: str,
    material: str,
    y_top_px: int,
    y_bot_px: int,
    *,
    atlas_height: int,
    tile_width_m: float,
    tile_height_m: float,
    gutter: int = ATLAS_GUTTER_PX,
) -> AtlasRegion:
    """Create a full-width seamless-U horizontal band region (V inset by gutter)."""
    return AtlasRegion(
        key=key,
        material=material,
        u0=0.0,
        v0=1.0 - (y_bot_px - gutter) / atlas_height,
        u1=1.0,
        v1=1.0 - (y_top_px + gutter) / atlas_height,
        wrap_u=True,
        tile_width_m=tile_width_m,
        tile_height_m=tile_height_m,
    )


def _rect_region(
    key: str,
    material: str,
    x0_px: int,
    y_top_px: int,
    x1_px: int,
    y_bot_px: int,
    *,
    atlas_width: int = DEFAULT_ATLAS_SIZE,
    atlas_height: int = DEFAULT_ATLAS_SIZE,
    wrap_u: bool = False,
    tile_width_m: float,
    tile_height_m: float,
    gutter: int = ATLAS_GUTTER_PX,
) -> AtlasRegion:
    """Create a discrete or wrapped rectangular region inside an atlas (inset by gutter)."""
    u0 = 0.0 if wrap_u else (x0_px + gutter) / atlas_width
    u1 = 1.0 if wrap_u else (x1_px - gutter) / atlas_width
    v0 = 1.0 - (y_bot_px - gutter) / atlas_height
    v1 = 1.0 - (y_top_px + gutter) / atlas_height
    return AtlasRegion(
        key=key,
        material=material,
        u0=u0,
        v0=v0,
        u1=u1,
        v1=v1,
        wrap_u=wrap_u,
        tile_width_m=tile_width_m,
        tile_height_m=tile_height_m,
    )


#: Generic non-trademarked Cyrillic shop fascia signboards baked into ``bld_atlas_facade``.
SHOP_SIGN_SPECS: tuple[tuple[str, str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]], ...] = (
    # (region_key, cyrillic_text, bg_rgb, fg_rgb, accent_rgb)
    ("sign_shop_produkty", "ПРОДУКТЫ", (46.0, 92.0, 58.0), (236.0, 234.0, 224.0), (192.0, 162.0, 96.0)),
    ("sign_shop_apteka", "АПТЕКА", (212.0, 220.0, 214.0), (36.0, 108.0, 62.0), (48.0, 134.0, 74.0)),
    ("sign_shop_avtozapchasti", "АВТОЗАПЧАСТИ", (48.0, 74.0, 114.0), (236.0, 234.0, 228.0), (206.0, 152.0, 66.0)),
    ("sign_shop_pekarnya", "ПЕКАРНЯ", (102.0, 58.0, 48.0), (236.0, 214.0, 164.0), (196.0, 154.0, 92.0)),
    ("sign_shop_kafe", "КАФЕ", (118.0, 58.0, 56.0), (238.0, 224.0, 192.0), (196.0, 154.0, 102.0)),
    ("sign_shop_khoztovary", "ХОЗТОВАРЫ", (54.0, 88.0, 96.0), (234.0, 234.0, 228.0), (176.0, 148.0, 96.0)),
    ("sign_shop_parikmakherskaya", "ПАРИКМАХЕРСКАЯ", (104.0, 72.0, 88.0), (236.0, 228.0, 226.0), (186.0, 152.0, 156.0)),
    ("sign_shop_odezhda", "ОДЕЖДА", (58.0, 64.0, 82.0), (234.0, 228.0, 214.0), (168.0, 142.0, 108.0)),
)


def _build_atlas_regions() -> dict[str, AtlasRegion]:
    regions: list[AtlasRegion] = [
        # --- bld_atlas_facade Row 0: Apartment / Civic / Industrial Windows ---
        _cell_region("win_apt_white_2pane", 0, 0, tile_width_m=1.5, tile_height_m=1.5),
        _cell_region("win_apt_wood_3pane", 1, 0, tile_width_m=1.8, tile_height_m=1.5),
        _cell_region("win_stairwell", 2, 0, tile_width_m=1.2, tile_height_m=2.2),
        _cell_region("win_industrial_arch", 3, 0, tile_width_m=2.2, tile_height_m=2.6),
        # --- bld_atlas_facade Row 1: Carved Nalichniki & Storefront ---
        _cell_region("win_izba_nalichnik_white", 0, 1, tile_width_m=1.4, tile_height_m=1.8),
        _cell_region("win_izba_nalichnik_blue", 1, 1, tile_width_m=1.4, tile_height_m=1.8),
        _cell_region("win_izba_nalichnik_wood", 2, 1, tile_width_m=1.6, tile_height_m=1.8),
        _cell_region("win_shop_storefront", 3, 1, tile_width_m=3.2, tile_height_m=2.8),
        # --- bld_atlas_facade Row 2: Doors, Garage & Balcony ---
        _cell_region("door_apt_entrance", 0, 2, tile_width_m=1.5, tile_height_m=2.3),
        _cell_region("door_house_wood", 1, 2, tile_width_m=1.2, tile_height_m=2.2),
        _cell_region("door_garage_metal", 2, 2, tile_width_m=2.8, tile_height_m=2.3),
        _cell_region("balcony_panel_concrete", 3, 2, tile_width_m=3.0, tile_height_m=1.2),
        # --- bld_atlas_facade Row 3 top half: 4 Seamless-U Horizontal Trim Strips (64 px each) ---
        _band_region("trim_nalichnik_eaves", "bld_atlas_facade", 1536, 1600, atlas_height=2048, tile_width_m=2.0, tile_height_m=0.35, gutter=2),
        _band_region("trim_concrete_cornice", "bld_atlas_facade", 1600, 1664, atlas_height=2048, tile_width_m=3.2, tile_height_m=0.35, gutter=2),
        _band_region("trim_metal_canopy", "bld_atlas_facade", 1664, 1728, atlas_height=2048, tile_width_m=2.0, tile_height_m=0.35, gutter=2),
        _band_region("trim_porch_steps", "bld_atlas_facade", 1728, 1792, atlas_height=2048, tile_width_m=2.0, tile_height_m=0.45, gutter=2),
    ]

    # --- bld_atlas_facade Row 3 bottom half: 8 Cyrillic Shop Fascia Signboards (4x2 grid of 512x128 px) ---
    for idx, (skey, _label, _bg, _fg, _acc) in enumerate(SHOP_SIGN_SPECS):
        col = idx % 4
        srow = idx // 4
        x0 = col * 512
        y0 = 1792 + srow * 128
        regions.append(
            _rect_region(
                skey,
                "bld_atlas_facade",
                x0,
                y0,
                x0 + 512,
                y0 + 128,
                atlas_width=2048,
                atlas_height=2048,
                wrap_u=False,
                tile_width_m=3.6,
                tile_height_m=0.75,
                gutter=4,
            )
        )

    # --- bld_atlas_strips: 16 Seamless-U Horizontal 1-Storey Facade Strips (128 px each) ---
    strip_names = (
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
    n_strips = len(strip_names)
    for idx, name in enumerate(strip_names):
        y0 = (idx * 2048) // n_strips
        y1 = ((idx + 1) * 2048) // n_strips
        regions.append(
            _band_region(
                name,
                "bld_atlas_strips",
                y0,
                y1,
                atlas_height=2048,
                tile_width_m=12.0,
                tile_height_m=3.0,
                gutter=2,
            )
        )

    # --- bld_atlas_fence: 11 Seamless-U Horizontal Russian Fence & Gate Bands ---
    fence_specs = (
        ("fence_wood_picket", 2.0, 1.5),
        ("fence_wood_picket_painted", 2.0, 1.5),
        ("fence_wood_solid", 2.5, 1.8),
        ("fence_profnastil_green", 2.5, 2.0),
        ("fence_profnastil_red", 2.5, 2.0),
        ("fence_profnastil_galv", 2.5, 2.0),
        ("fence_concrete_po2", 4.0, 2.2),
        ("fence_gate_wood_metal", 4.0, 1.9),
        ("fence_wrought_picket", 2.5, 1.5),
        ("fence_yard_railing", 2.0, 0.75),
        ("fence_hedge", 2.5, 1.35),
    )
    n_fences = len(fence_specs)
    for idx, (name, tw, th) in enumerate(fence_specs):
        y0 = (idx * 2048) // n_fences
        y1 = ((idx + 1) * 2048) // n_fences
        regions.append(
            _band_region(
                name,
                "bld_atlas_fence",
                y0,
                y1,
                atlas_height=2048,
                tile_width_m=tw,
                tile_height_m=th,
                gutter=3,
            )
        )

    return {r.key: r for r in regions}


#: All atlas sub-regions keyed by region identifier.
ATLAS_REGIONS: dict[str, AtlasRegion] = _build_atlas_regions()


def get_material_spec(key: str) -> BuildingMaterialSpec:
    """Return the :class:`BuildingMaterialSpec` for ``key``."""
    return BUILDING_MATERIALS[key]


def get_atlas_region(region_key: str) -> AtlasRegion:
    """Return the :class:`AtlasRegion` for ``region_key``."""
    return ATLAS_REGIONS[region_key]


def map_atlas_uv(region_key: str, u_local: float, v_local: float) -> tuple[float, float]:
    """Map local ``(u_local, v_local)`` coordinates onto the named atlas region."""
    return ATLAS_REGIONS[region_key].map_uv(u_local, v_local)


# ---------------------------------------------------------------------------
# Deterministic PNG Encoding & Procedural Noise / Normal Helpers
# ---------------------------------------------------------------------------


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = binascii.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _encode_png(pixels: NDArray[np.uint8]) -> bytes:
    """Encode a 2D grayscale, 3D RGB, or 3D RGBA uint8 array as deterministic PNG."""
    if pixels.ndim == 2:
        height, width = pixels.shape
        color_type = 0
        rows = np.ascontiguousarray(pixels)
    elif pixels.ndim == 3 and pixels.shape[2] == 3:
        height, width, _ = pixels.shape
        color_type = 2
        rows = np.ascontiguousarray(pixels).reshape(height, width * 3)
    elif pixels.ndim == 3 and pixels.shape[2] == 4:
        height, width, _ = pixels.shape
        color_type = 6
        rows = np.ascontiguousarray(pixels).reshape(height, width * 4)
    else:
        raise ValueError(f"expected (H, W), (H, W, 3), or (H, W, 4) uint8 array, got {pixels.shape}")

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


def _seeded_rng(seed_key: str) -> np.random.Generator:
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _periodic_fbm(
    height: int,
    width: int,
    octaves: Sequence[tuple[int, int, float]],
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    """Generate seamlessly periodic 2D FBM noise in roughly ``[-1, 1]``."""
    acc = np.zeros((height, width), dtype=np.float32)
    weight_sum = 0.0
    for cells_y, cells_x, weight in octaves:
        cy = max(2, min(cells_y, height))
        cx = max(2, min(cells_x, width))
        grid = rng.uniform(-1.0, 1.0, size=(cy, cx)).astype(np.float32)

        y_coords = np.arange(height, dtype=np.float32) * (cy / height)
        x_coords = np.arange(width, dtype=np.float32) * (cx / width)
        y0 = np.floor(y_coords).astype(np.intp) % cy
        x0 = np.floor(x_coords).astype(np.intp) % cx
        y1 = (y0 + 1) % cy
        x1 = (x0 + 1) % cx

        ty = y_coords - np.floor(y_coords)
        tx = x_coords - np.floor(x_coords)
        sy = (ty * ty * (3.0 - 2.0 * ty))[:, None]
        sx = (tx * tx * (3.0 - 2.0 * tx))[None, :]

        v00 = grid[y0[:, None], x0[None, :]]
        v01 = grid[y0[:, None], x1[None, :]]
        v10 = grid[y1[:, None], x0[None, :]]
        v11 = grid[y1[:, None], x1[None, :]]
        octave = (
            v00 * (1.0 - sx) * (1.0 - sy)
            + v01 * sx * (1.0 - sy)
            + v10 * (1.0 - sx) * sy
            + v11 * sx * sy
        )
        acc += weight * octave
        weight_sum += weight
    if weight_sum > 0.0:
        acc /= weight_sum
    return acc


def _height_to_normal(
    height_map: NDArray[np.float32],
    strength: float = 2.0,
    *,
    wrap_x: bool = True,
    wrap_y: bool = True,
) -> NDArray[np.uint8]:
    """Convert a scalar heightfield into an OpenGL (+Y up) tangent-space normal map."""
    if wrap_x:
        dx = 0.5 * (np.roll(height_map, -1, axis=1) - np.roll(height_map, 1, axis=1))
    else:
        dx = np.empty_like(height_map)
        dx[:, 1:-1] = 0.5 * (height_map[:, 2:] - height_map[:, :-2])
        dx[:, 0] = height_map[:, 1] - height_map[:, 0]
        dx[:, -1] = height_map[:, -1] - height_map[:, -2]

    if wrap_y:
        dy = 0.5 * (np.roll(height_map, -1, axis=0) - np.roll(height_map, 1, axis=0))
    else:
        dy = np.empty_like(height_map)
        dy[1:-1, :] = 0.5 * (height_map[2:, :] - height_map[:-2, :])
        dy[0, :] = height_map[1, :] - height_map[0, :]
        dy[-1, :] = height_map[-1, :] - height_map[-2, :]

    # OpenGL normal convention: +X right, +Y up (row increases downward -> +dy)
    nx = -strength * dx
    ny = strength * dy
    nz = np.ones_like(height_map, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    rgb = np.stack(
        (
            np.clip(np.rint((nx + 1.0) * 127.5), 0.0, 255.0),
            np.clip(np.rint((ny + 1.0) * 127.5), 0.0, 255.0),
            np.clip(np.rint((nz + 1.0) * 127.5), 128.0, 255.0),
        ),
        axis=-1,
    ).astype(np.uint8)
    return rgb


#: Maximum sRGB facade wall albedo (0..1) to prevent blown-out white walls in HDR sun.
MAX_FACADE_ALBEDO_SRGB: float = 0.72
_MAX_FACADE_U8: float = 255.0 * MAX_FACADE_ALBEDO_SRGB


def _clamp_u8(arr: NDArray[np.float32]) -> NDArray[np.uint8]:
    return np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)


def _clamp_facade_u8(arr: NDArray[np.float32]) -> NDArray[np.uint8]:
    """Clamp facade wall albedo so no channel exceeds :data:`MAX_FACADE_ALBEDO_SRGB`."""
    return np.clip(np.rint(arr), 0.0, _MAX_FACADE_U8).astype(np.uint8)


def _resize_bilinear(arr: NDArray[Any], out_h: int, out_w: int) -> NDArray[Any]:
    """Pure-NumPy bilinear resize for 2D or 3D arrays."""
    in_h, in_w = arr.shape[:2]
    if in_h == out_h and in_w == out_w:
        return arr
    ys = np.linspace(0.0, max(in_h - 1, 0), out_h, dtype=np.float32)
    xs = np.linspace(0.0, max(in_w - 1, 0), out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.intp)
    x0 = np.floor(xs).astype(np.intp)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    if arr.ndim == 3:
        wy = wy[..., None]
        wx = wx[..., None]
    f = arr.astype(np.float32)
    out = (
        f[y0[:, None], x0[None, :]] * (1.0 - wx) * (1.0 - wy)
        + f[y0[:, None], x1[None, :]] * wx * (1.0 - wy)
        + f[y1[:, None], x0[None, :]] * (1.0 - wx) * wy
        + f[y1[:, None], x1[None, :]] * wx * wy
    )
    if arr.dtype == np.uint8:
        return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
    return out.astype(arr.dtype)


def _pad_cell_into_atlas(
    dst: NDArray[Any],
    tile: NDArray[Any],
    col: int,
    row_from_top: int,
    cell_size: int,
    gutter: int,
) -> None:
    """Copy a tile into an atlas 4x4 cell, clamping border texels across the gutter."""
    inner = cell_size - 2 * gutter
    tile_arr = _resize_bilinear(tile, inner, inner)

    x0 = col * cell_size
    y0 = row_from_top * cell_size
    # Fill inner core
    dst[y0 + gutter : y0 + cell_size - gutter, x0 + gutter : x0 + cell_size - gutter] = tile_arr
    # Clamp border edges into gutter so mipmaps never sample neighbor cells
    for g in range(gutter):
        dst[y0 + g, x0 + gutter : x0 + cell_size - gutter] = tile_arr[0]
        dst[y0 + cell_size - 1 - g, x0 + gutter : x0 + cell_size - gutter] = tile_arr[-1]
    for g in range(gutter):
        dst[y0 : y0 + cell_size, x0 + g] = dst[y0 : y0 + cell_size, x0 + gutter]
        dst[y0 : y0 + cell_size, x0 + cell_size - 1 - g] = dst[
            y0 : y0 + cell_size, x0 + cell_size - 1 - gutter
        ]


def _pad_rect_into_atlas(
    dst: NDArray[Any],
    tile: NDArray[Any],
    x0: int,
    y0: int,
    rect_w: int,
    rect_h: int,
    gutter: int,
) -> None:
    """Copy a rectangular tile into ``[y0:y0+rect_h, x0:x0+rect_w]`` with gutter clamping."""
    inner_w = max(1, rect_w - 2 * gutter)
    inner_h = max(1, rect_h - 2 * gutter)
    tile_arr = _resize_bilinear(tile, inner_h, inner_w)
    dst[y0 + gutter : y0 + gutter + inner_h, x0 + gutter : x0 + gutter + inner_w] = tile_arr
    for g in range(gutter):
        dst[y0 + g, x0 + gutter : x0 + gutter + inner_w] = tile_arr[0]
        dst[y0 + rect_h - 1 - g, x0 + gutter : x0 + gutter + inner_w] = tile_arr[-1]
    for g in range(gutter):
        dst[y0 : y0 + rect_h, x0 + g] = dst[y0 : y0 + rect_h, x0 + gutter]
        dst[y0 : y0 + rect_h, x0 + rect_w - 1 - g] = dst[y0 : y0 + rect_h, x0 + gutter + inner_w - 1]


def _load_cyrillic_font(size_px: int, *, bold: bool = True) -> Any:
    """Load a crisp Cyrillic TrueType font (Windows or Linux) via Pillow, or fallback."""
    from ivanovo2beam.roads._raster import ImageFont

    candidates = (
        (
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\tahomabd.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        )
        if bold
        else (
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\tahoma.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        )
    )
    for fpath in candidates:
        if Path(fpath).is_file():
            try:
                return ImageFont.truetype(fpath, size=max(10, int(size_px)))
            except OSError:
                continue
    return ImageFont.load_default()


def _place_band_into_atlas(
    dst: NDArray[Any],
    band: NDArray[Any],
    y0: int,
    band_h: int,
    gutter: int,
) -> None:
    """Copy a full-width band into an atlas with vertical gutter clamping."""
    inner_h = band_h - 2 * gutter
    w = dst.shape[1]
    band_arr = _resize_bilinear(band, inner_h, w)

    dst[y0 + gutter : y0 + band_h - gutter, :] = band_arr
    for g in range(gutter):
        dst[y0 + g, :] = band_arr[0]
        dst[y0 + band_h - 1 - g, :] = band_arr[-1]


# ---------------------------------------------------------------------------
# Tileable Surface Generators (Brick, Concrete, Plaster, Wood, Plinth, Roofs)
# ---------------------------------------------------------------------------


def _brick_pattern(
    size: int,
    *,
    courses: int = 16,
    bricks_per_row: int = 8,
    seed_key: str,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Return ``(is_brick_mask, height, brick_id_jitter)`` for running-bond masonry."""
    rng = _seeded_rng(seed_key)
    yy = np.linspace(0.0, float(courses), size, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, float(bricks_per_row), size, endpoint=False, dtype=np.float32)[None, :]

    row_idx = np.floor(yy).astype(np.int32)
    fy = yy - row_idx

    stagger = 0.5 * (row_idx % 2)
    xx_shifted = (xx + stagger) % float(bricks_per_row)
    col_idx = np.floor(xx_shifted).astype(np.int32)
    fx = xx_shifted - col_idx

    mortar_y = 0.13
    mortar_x = 0.06
    bevel_y = np.clip(np.minimum(fy, 1.0 - fy) / mortar_y, 0.0, 1.0)
    bevel_x = np.clip(np.minimum(fx, 1.0 - fx) / mortar_x, 0.0, 1.0)
    brick_relief = np.minimum(bevel_x, bevel_y)
    is_brick = (fy > mortar_y * 0.65) & (fy < 1.0 - mortar_y * 0.65) & (fx > mortar_x * 0.65) & (
        fx < 1.0 - mortar_x * 0.65
    )

    per_brick_lut = rng.uniform(-1.0, 1.0, size=(courses, bricks_per_row)).astype(np.float32)
    jitter = per_brick_lut[row_idx % courses, col_idx % bricks_per_row]
    return is_brick.astype(np.float32), brick_relief.astype(np.float32), jitter


def _synth_brick(
    size: int,
    *,
    seed_key: str,
    brick_rgb: tuple[float, float, float],
    mortar_rgb: tuple[float, float, float],
    variation: tuple[float, float, float],
    soot_strength: float = 0.20,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng(seed_key)
    mask, relief, jitter = _brick_pattern(size, seed_key=seed_key)
    coarse = _periodic_fbm(size, size, ((3, 3, 0.55), (7, 7, 0.30), (16, 16, 0.15)), rng)
    grain = _periodic_fbm(size, size, ((24, 24, 0.5), (64, 64, 0.5)), rng)
    streaks = _periodic_fbm(size, size, ((2, 16, 0.6), (4, 32, 0.4)), rng)

    r = (
        brick_rgb[0]
        + jitter * variation[0]
        + coarse * 9.0
        + grain * 6.0
        - np.clip(streaks, 0.0, 1.0) * soot_strength * 45.0
    )
    g = (
        brick_rgb[1]
        + jitter * variation[1]
        + coarse * 7.0
        + grain * 5.0
        - np.clip(streaks, 0.0, 1.0) * soot_strength * 40.0
    )
    b = (
        brick_rgb[2]
        + jitter * variation[2]
        + coarse * 5.0
        + grain * 4.0
        - np.clip(streaks, 0.0, 1.0) * soot_strength * 35.0
    )
    brick_col = np.stack((r, g, b), axis=-1)
    mortar_col = np.stack(
        (
            mortar_rgb[0] + grain * 8.0 + coarse * 5.0,
            mortar_rgb[1] + grain * 8.0 + coarse * 5.0,
            mortar_rgb[2] + grain * 7.0 + coarse * 5.0,
        ),
        axis=-1,
    )
    albedo = brick_col * mask[..., None] + mortar_col * (1.0 - mask[..., None])
    height = relief * 0.88 + grain * 0.14
    normal = _height_to_normal(height, strength=3.6)
    rough = np.where(mask > 0.5, 0.82 + grain * 0.08 - jitter * 0.03, 0.94 + grain * 0.03)
    return _clamp_facade_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.62, 0.98) * 255.0)


def _synth_concrete_panel(size: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng(seed_key)
    yy = np.linspace(0.0, 2.0, size, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 2.0, size, endpoint=False, dtype=np.float32)[None, :]
    py = np.floor(yy).astype(np.int32)
    px = np.floor(xx).astype(np.int32)
    fy = yy - py
    fx = xx - px

    seam = np.minimum(np.minimum(fy, 1.0 - fy), np.minimum(fx, 1.0 - fx))
    seam_mask = np.clip(seam / 0.038, 0.0, 1.0)

    # Weathered Soviet precast panel mosaic/spandrel band + alternating warm/cool panel shift
    panel_shift = rng.uniform(-14.0, 14.0, size=(2, 2)).astype(np.float32)[py % 2, px % 2]
    warm_shift = rng.uniform(-6.0, 7.0, size=(2, 2)).astype(np.float32)[py % 2, px % 2]
    spandrel = (fy > 0.64).astype(np.float32) * 0.16
    coarse = _periodic_fbm(size, size, ((3, 3, 0.5), (8, 8, 0.35), (16, 16, 0.15)), rng)
    aggregate = _periodic_fbm(size, size, ((32, 32, 0.5), (80, 80, 0.5)), rng)
    rain = _periodic_fbm(size, size, ((2, 18, 0.6), (4, 36, 0.4)), rng)
    streak = np.clip(rain, 0.0, 1.0) * (1.0 - np.clip(fy * 1.15, 0.0, 1.0))
    damp_base = np.clip((fy - 0.72) / 0.28, 0.0, 1.0) * 0.16

    base = 104.0 + panel_shift - spandrel * 80.0 + coarse * 12.0 + aggregate * 9.0 - streak * 26.0
    # Darken recessed mastic joint clearly & add subtle damp base weathering
    base = base * (0.30 + 0.70 * seam_mask) * (1.0 - damp_base)
    albedo = np.stack((base + 4.5 + warm_shift, base + 1.5 + warm_shift * 0.4, base - 5.0 - warm_shift), axis=-1)
    height = seam_mask * 0.84 - spandrel * 0.16 + aggregate * 0.14 + coarse * 0.06
    normal = _height_to_normal(height, strength=3.8)
    rough = 0.84 + aggregate * 0.08 - (1.0 - seam_mask) * 0.18 + damp_base * 0.06
    return _clamp_facade_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.52, 0.97) * 255.0)


def _synth_plaster_civic(size: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng(seed_key)
    coarse = _periodic_fbm(size, size, ((3, 3, 0.5), (6, 6, 0.3), (12, 12, 0.2)), rng)
    trowel = _periodic_fbm(size, size, ((20, 20, 0.5), (48, 48, 0.5)), rng)
    damp = _periodic_fbm(size, size, ((2, 14, 0.6), (5, 28, 0.4)), rng)
    # Subtle vertical weathering gradient (bottom splash darkening + soft top cornice drip)
    v_norm = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]
    splash_bot = np.clip((v_norm - 0.82) / 0.18, 0.0, 1.0) * 0.10
    drip_top = np.clip((0.14 - v_norm) / 0.14, 0.0, 1.0) * 0.06
    weather_mult = 1.0 - splash_bot - drip_top

    # Muted Central Russian heritage ochre-stone plaster (never bleached pastel in HDR sun)
    rain_d = np.clip(damp, 0.0, 1.0)
    base_r = (148.0 + coarse * 13.0 + trowel * 6.5 - rain_d * 24.0) * weather_mult
    base_g = (131.0 + coarse * 11.5 + trowel * 6.0 - rain_d * 22.0) * weather_mult
    base_b = (100.0 + coarse * 9.0 + trowel * 5.0 - rain_d * 18.0) * weather_mult
    albedo = np.stack((base_r, base_g, base_b), axis=-1)
    height = coarse * 0.24 + trowel * 0.18
    normal = _height_to_normal(height, strength=2.6)
    rough = 0.86 + trowel * 0.07 + splash_bot * 0.25
    return _clamp_facade_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.68, 0.98) * 255.0)


def _synth_church_plaster(size: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize smooth warm whitewashed Russian lime-plaster (zero windows, no vertical banding)."""
    rng = _seeded_rng(seed_key)
    coarse = _periodic_fbm(size, size, ((3, 3, 0.50), (6, 6, 0.32), (12, 12, 0.18)), rng)
    trowel = _periodic_fbm(size, size, ((16, 16, 0.55), (36, 36, 0.45)), rng)
    grain = _periodic_fbm(size, size, ((48, 48, 0.60), (96, 96, 0.40)), rng)

    # Subtle isotropic limewash mottling and faint lime-mortar variation (no vertical streaks)
    mottle = coarse * 5.5 + trowel * 3.5 + grain * 2.0
    base_r = 216.0 + mottle
    base_g = 212.0 + mottle * 0.96
    base_b = 203.0 + mottle * 0.90
    albedo = np.stack((base_r, base_g, base_b), axis=-1)

    height = coarse * 0.12 + trowel * 0.10 + grain * 0.06
    normal = _height_to_normal(height, strength=1.15)
    rough = 0.84 + trowel * 0.03 + grain * 0.02
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.76, 0.94) * 255.0)


def _synth_wood_clapboard(
    size: int,
    *,
    seed_key: str,
    base_rgb: tuple[float, float, float],
    planks: int = 12,
    paint_wear: float = 0.22,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng(seed_key)
    yy = np.linspace(0.0, float(planks), size, endpoint=False, dtype=np.float32)[:, None]
    plank_idx = np.floor(yy).astype(np.int32)
    fy = yy - plank_idx

    # Overlapping bevel profile: thicker at bottom edge, sharp shadow step at seam
    bevel = np.where(fy < 0.08, fy / 0.08, 0.35 + 0.65 * fy)
    seam_shadow = np.clip(fy / 0.10, 0.0, 1.0) * 0.32 + 0.68

    grain = _periodic_fbm(size, size, ((24, 4, 0.5), (64, 8, 0.35), (128, 16, 0.15)), rng)
    weath = _periodic_fbm(size, size, ((3, 3, 0.6), (8, 8, 0.4)), rng)
    plank_lut = rng.uniform(-7.0, 7.0, size=(planks,)).astype(np.float32)
    plank_var = plank_lut[plank_idx % planks]

    bare_wood = np.array([112.0, 95.0, 76.0], dtype=np.float32)
    wear_mask = np.clip((weath + 0.35) * paint_wear + np.clip(1.0 - fy * 6.0, 0.0, 1.0) * paint_wear * 0.8, 0.0, 0.55)

    r = (base_rgb[0] + plank_var + grain * 9.0 + weath * 6.0) * (1.0 - wear_mask) + bare_wood[0] * wear_mask
    g = (base_rgb[1] + plank_var + grain * 8.0 + weath * 5.0) * (1.0 - wear_mask) + bare_wood[1] * wear_mask
    b = (base_rgb[2] + plank_var * 0.8 + grain * 6.0 + weath * 4.0) * (1.0 - wear_mask) + bare_wood[2] * wear_mask

    albedo = np.stack((r * seam_shadow, g * seam_shadow, b * seam_shadow), axis=-1)
    height = bevel * 0.88 + grain * 0.14
    normal = _height_to_normal(height, strength=3.4)
    rough = 0.80 + grain * 0.07 + wear_mask * 0.13
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.58, 0.97) * 255.0)


def _synth_wood_shed(size: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng(seed_key)
    xx = np.linspace(0.0, 10.0, size, endpoint=False, dtype=np.float32)[None, :]
    plank_idx = np.floor(xx).astype(np.int32)
    fx = xx - plank_idx
    gap = np.clip(np.minimum(fx, 1.0 - fx) / 0.055, 0.0, 1.0)

    grain = _periodic_fbm(size, size, ((4, 32, 0.5), (8, 80, 0.35), (16, 160, 0.15)), rng)
    weath = _periodic_fbm(size, size, ((4, 4, 0.6), (10, 10, 0.4)), rng)
    plank_lut = rng.uniform(-11.0, 11.0, size=(10,)).astype(np.float32)
    plank_var = plank_lut[plank_idx % 10]

    shade = 0.55 + 0.45 * gap
    r = (114.0 + plank_var + grain * 12.0 + weath * 8.0) * shade
    g = (101.0 + plank_var * 0.9 + grain * 10.5 + weath * 7.5) * shade
    b = (86.0 + plank_var * 0.8 + grain * 9.0 + weath * 6.5) * shade
    albedo = np.stack((r, g, b), axis=-1)
    height = gap * 0.80 + grain * 0.15
    normal = _height_to_normal(height, strength=2.6)
    rough = 0.88 + grain * 0.05
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.65, 0.98) * 255.0)


def _synth_plinth_stone(size: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Natural light-medium weathered Russian concrete plaster foundation (tsokol).

    Seamlessly periodic in both X and Y (no repeating horizontal cap bands or dark
    prison cinderblocks), so both compact 0.45 m flat plinths and deeper hillside
    foundation skirts look clean and architecturally authentic.
    """
    rng = _seeded_rng(seed_key)
    coarse = _periodic_fbm(size, size, ((2, 2, 0.50), (6, 6, 0.32), (14, 14, 0.18)), rng)
    grain = _periodic_fbm(size, size, ((24, 24, 0.50), (64, 64, 0.50)), rng)
    streaks = _periodic_fbm(size, size, ((2, 14, 0.60), (4, 32, 0.40)), rng)

    # Subtle wide precast concrete/plaster expansion seams (low contrast, periodic)
    xx = np.linspace(0.0, 2.0, size, endpoint=False, dtype=np.float32)[None, :]
    fx = xx - np.floor(xx)
    # Grounded weathered concrete plaster tsokol (~108-114 mean) with damp splash-back grime
    v_seam = np.clip(np.minimum(fx, 1.0 - fx) / 0.022, 0.0, 1.0)
    seam_shade = 0.80 + 0.20 * v_seam
    val = (112.0 + coarse * 10.5 + grain * 6.5 - np.clip(streaks, 0.0, 1.0) * 16.0) * seam_shade
    albedo = np.stack((val + 2.0, val + 0.8, val - 3.0), axis=-1)
    height = 0.62 + v_seam * 0.24 + coarse * 0.14 + grain * 0.12
    normal = _height_to_normal(height, strength=2.6)
    rough = 0.86 + grain * 0.07 - coarse * 0.04
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.66, 0.98) * 255.0)


def _synth_courtyard_pad(size: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng(seed_key)
    coarse = _periodic_fbm(size, size, ((3, 3, 0.5), (8, 8, 0.35), (18, 18, 0.15)), rng)
    grit = _periodic_fbm(size, size, ((40, 40, 0.55), (96, 96, 0.45)), rng)
    r = 114.0 + coarse * 12.0 + grit * 9.0
    g = 110.0 + coarse * 11.0 + grit * 8.5
    b = 100.0 + coarse * 9.5 + grit * 7.5
    albedo = np.stack((r, g, b), axis=-1)
    height = coarse * 0.20 + grit * 0.15
    normal = _height_to_normal(height, strength=1.8)
    rough = 0.90 + grit * 0.05
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.70, 0.98) * 255.0)


def _synth_roof_slate(size: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Weathered grey wavy asbestos-cement shifer roof."""
    rng = _seeded_rng(seed_key)
    x = np.linspace(0.0, 2.0 * math.pi * 12.0, size, endpoint=False, dtype=np.float32)[None, :]
    wave = 0.5 * np.sin(x) + 0.5
    yy = np.linspace(0.0, 2.0, size, endpoint=False, dtype=np.float32)[:, None]
    fy = yy - np.floor(yy)
    sheet_step = np.clip(fy / 0.04, 0.0, 1.0)
    seam_shadow = 0.72 + 0.28 * sheet_step

    moss = _periodic_fbm(size, size, ((4, 4, 0.55), (12, 12, 0.3), (28, 28, 0.15)), rng)
    grit = _periodic_fbm(size, size, ((32, 32, 0.5), (80, 80, 0.5)), rng)
    moss_mask = np.clip((moss - 0.12) * 1.4 * (1.1 - wave * 0.5), 0.0, 0.45)

    base = (88.0 + wave * 16.0 + grit * 7.0) * seam_shadow
    r = base * (1.0 - moss_mask) + 60.0 * moss_mask
    g = (base + 2.0) * (1.0 - moss_mask) + 70.0 * moss_mask
    b = (base + 4.0) * (1.0 - moss_mask) + 52.0 * moss_mask
    albedo = np.stack((r, g, b), axis=-1)
    height = wave * 0.84 + sheet_step * 0.22 + grit * 0.06
    normal = _height_to_normal(height, strength=3.6)
    rough = 0.86 + grit * 0.07 + moss_mask * 0.07
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.68, 0.98) * 255.0)


def _trapezoidal_ribs(width: int, ribs: int = 10) -> NDArray[np.float32]:
    u = np.linspace(0.0, float(ribs), width, endpoint=False, dtype=np.float32)
    f = u - np.floor(u)
    # Flat valley [0..0.34], slope [0.34..0.46], flat crest [0.46..0.72], slope [0.72..0.84], valley [0.84..1]
    prof = np.zeros_like(f)
    m1 = (f >= 0.34) & (f < 0.46)
    m2 = (f >= 0.46) & (f < 0.72)
    m3 = (f >= 0.72) & (f < 0.84)
    prof[m1] = (f[m1] - 0.34) / 0.12
    prof[m2] = 1.0
    prof[m3] = 1.0 - (f[m3] - 0.72) / 0.12
    return prof


def _synth_roof_profnastil(
    size: int,
    *,
    seed_key: str,
    base_rgb: tuple[float, float, float],
    metallic_val: float,
    rough_base: float,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng(seed_key)
    rib = _trapezoidal_ribs(size, ribs=10)[None, :]
    yy = np.linspace(0.0, 2.0, size, endpoint=False, dtype=np.float32)[:, None]
    fy = yy - np.floor(yy)
    overlap = np.clip(fy / 0.03, 0.0, 1.0)
    seam_shade = 0.76 + 0.24 * overlap

    weath = _periodic_fbm(size, size, ((3, 3, 0.55), (10, 10, 0.30), (24, 24, 0.15)), rng)
    scratch = _periodic_fbm(size, size, ((16, 48, 0.6), (32, 96, 0.4)), rng)

    highlight = (rib - 0.5) * 14.0 + weath * 8.0 + scratch * 4.0
    r = (base_rgb[0] + highlight) * seam_shade
    g = (base_rgb[1] + highlight) * seam_shade
    b = (base_rgb[2] + highlight) * seam_shade
    albedo = np.stack((r, g, b), axis=-1)
    height = rib * 0.88 + overlap * 0.16 + scratch * 0.03
    normal = _height_to_normal(height, strength=3.4)
    rough = np.full((size, size), rough_base, dtype=np.float32) + weath * 0.09 + scratch * 0.05
    metal = np.full((size, size), metallic_val, dtype=np.float32) - np.clip(weath, 0.0, 1.0) * 0.10
    return (
        _clamp_u8(albedo),
        normal,
        _clamp_u8(np.clip(rough, 0.22, 0.88) * 255.0),
        _clamp_u8(np.clip(metal, 0.0, 1.0) * 255.0),
    )


def _synth_roof_tar(size: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng(seed_key)
    xx = np.linspace(0.0, 4.0, size, endpoint=False, dtype=np.float32)[None, :]
    fx = xx - np.floor(xx)
    roll_seam = np.clip(fx / 0.035, 0.0, 1.0)
    seam_ridge = np.exp(-((fx - 0.025) / 0.015) ** 2) * 0.35
    coarse = _periodic_fbm(size, size, ((3, 3, 0.5), (9, 9, 0.35), (20, 20, 0.15)), rng)
    grit = _periodic_fbm(size, size, ((48, 48, 0.55), (110, 110, 0.45)), rng)

    # Built-up tar felt + gravel ballast texture + subtle weathered tonal depth
    val = (56.0 + coarse * 11.0 + grit * 9.0) * (0.72 + 0.28 * roll_seam) - seam_ridge * 20.0
    albedo = np.stack((val + 2.0, val + 2.0, val + 3.0), axis=-1)
    height = roll_seam * 0.28 + seam_ridge * 0.44 + grit * 0.24 + coarse * 0.12
    normal = _height_to_normal(height, strength=3.0)
    rough = 0.82 + grit * 0.08 - coarse * 0.08 - seam_ridge * 0.22
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.48, 0.96) * 255.0)


# ---------------------------------------------------------------------------
# Architectural Window / Door / Nalichnik / Balcony Tile Renderers
# ---------------------------------------------------------------------------


def _fill_rect(
    arr: NDArray[np.float32],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    value: float | tuple[float, float, float],
) -> None:
    x0c, x1c = max(0, x0), min(arr.shape[1], x1)
    y0c, y1c = max(0, y0), min(arr.shape[0], y1)
    if x1c > x0c and y1c > y0c:
        arr[y0c:y1c, x0c:x1c] = value


def _render_glass_interior(
    width: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rng: np.random.Generator,
    *,
    curtain_style: str = "split",
    warmth: float = 0.0,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Return ``(pane_rgb, pane_rough)`` for realistic deep interior + curtain + sky reflection."""
    h = max(1, y1 - y0)
    w = max(1, x1 - x0)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    # Deep recessed dark interior cavity + crisp upper sky reflection gradient
    sky_refl = np.clip(1.0 - yy * 1.25, 0.0, 1.0)
    r = 14.0 + sky_refl * 34.0 + warmth * 16.0
    g = 19.0 + sky_refl * 44.0 + warmth * 11.0
    b = 26.0 + sky_refl * 58.0
    rgb = np.stack((np.broadcast_to(r, (h, w)), np.broadcast_to(g, (h, w)), np.broadcast_to(b, (h, w))), axis=-1).copy()

    # Soft draped curtains, venetian blinds, dark unlit rooms, or warm daytime hint
    if curtain_style == "split":
        fold = 0.5 + 0.5 * np.sin(xx * math.pi * 10.0 + float(rng.uniform(0.0, 3.0)))
        left_mask = np.clip((0.34 - xx) / 0.14, 0.0, 1.0)
        right_mask = np.clip((xx - 0.66) / 0.14, 0.0, 1.0)
        curtain = np.maximum(left_mask, right_mask) * (0.52 + 0.28 * fold)
        curt_col = np.array([124.0 + warmth * 20.0, 118.0 + warmth * 14.0, 108.0], dtype=np.float32)
        rgb = rgb * (1.0 - curtain[..., None]) + curt_col * curtain[..., None]
    elif curtain_style == "lace":
        fold = 0.5 + 0.5 * np.sin(xx * math.pi * 14.0)
        lace = np.clip((0.68 - yy) * 0.45 + 0.36, 0.0, 0.64) * (0.50 + 0.28 * fold)
        lace_col = np.array([138.0, 134.0, 126.0], dtype=np.float32)
        rgb = rgb * (1.0 - lace[..., None]) + lace_col * lace[..., None]
    elif curtain_style == "blinds":
        slats = (np.sin(yy * math.pi * 22.0) > -0.2).astype(np.float32) * 0.56
        mask = (yy < 0.64).astype(np.float32) * slats
        blind_col = np.array([116.0, 118.0, 114.0], dtype=np.float32)
        rgb = rgb * (1.0 - mask[..., None]) + blind_col * mask[..., None]
    elif curtain_style == "dark":
        # Deep shadowed room / open dark window sash contrast
        rgb *= 0.62
        sheen = np.exp(-((xx - 0.28) / 0.22) ** 2) * sky_refl * 24.0
        rgb[..., 0] += sheen * 0.78
        rgb[..., 1] += sheen * 0.90
        rgb[..., 2] += sheen * 1.12
    elif curtain_style == "draped_warm":
        fold = 0.5 + 0.5 * np.sin(xx * math.pi * 8.0 + 0.8)
        curt = np.clip((0.46 - np.abs(xx - 0.5) * 0.65), 0.15, 0.65) * (0.45 + 0.30 * fold)
        drape_col = np.array([116.0, 96.0, 82.0], dtype=np.float32)
        rgb = rgb * (1.0 - curt[..., None]) + drape_col * curt[..., None]
    elif curtain_style == "shop_warm":
        # Rich ground-floor Russian commercial vitrine: warm interior light & merchandise shelving
        glow = np.clip(1.0 - np.abs(yy - 0.38) * 1.35, 0.0, 1.0)
        shelf = ((yy > 0.56) & (yy < 0.63)).astype(np.float32) * 0.42
        r_s = 58.0 + glow * 102.0 + sky_refl * 22.0 - shelf * 44.0
        g_s = 50.0 + glow * 80.0 + sky_refl * 26.0 - shelf * 38.0
        b_s = 38.0 + glow * 44.0 + sky_refl * 34.0 - shelf * 28.0
        rgb = np.stack(
            (np.broadcast_to(r_s, (h, w)), np.broadcast_to(g_s, (h, w)), np.broadcast_to(b_s, (h, w))),
            axis=-1,
        ).copy()
        card = (xx > 0.14) & (xx < 0.40) & (yy > 0.24) & (yy < 0.72)
        rgb[np.broadcast_to(card, (h, w))] *= np.array([1.10, 1.05, 0.94], dtype=np.float32)

    # Diagonal subtle sky reflection glint across panes for crisp BeamNG glass realism
    diag = np.clip(1.0 - np.abs((xx * 0.75 + yy * 0.65) - 0.35) / 0.22, 0.0, 1.0) * 16.0
    rgb[..., 0] += diag * 0.78
    rgb[..., 1] += diag * 0.92
    rgb[..., 2] += diag * 1.15

    # Subtle grime gradient near sill
    grime = np.clip((yy - 0.76) / 0.24, 0.0, 1.0) * 0.24
    rgb = rgb * (1.0 - grime[..., None]) + np.array([32.0, 32.0, 30.0], dtype=np.float32) * grime[..., None]
    rough = np.full((h, w), 0.08, dtype=np.float32) + grime * 0.22
    return rgb, rough


def _render_window_tile(
    size: int,
    *,
    height_px: int | None = None,
    seed_key: str,
    frame_rgb: tuple[float, float, float],
    surround_rgb: tuple[float, float, float],
    sill_rgb: tuple[float, float, float],
    panes_x: int = 2,
    has_transom: bool = False,
    curtain_style: str = "split",
    arched: bool = False,
    storefront: bool = False,
) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Render a recessed multi-pane window tile (square or rectangular for anisotropic strips)."""
    w = size
    h = size if height_px is None else height_px
    rng = _seeded_rng(seed_key)
    noise = _periodic_fbm(h, w, ((8, 8, 0.5), (24, 24, 0.5)), rng)
    albedo = np.zeros((h, w, 3), dtype=np.float32)
    albedo[..., 0] = surround_rgb[0] + noise * 7.0
    albedo[..., 1] = surround_rgb[1] + noise * 7.0
    albedo[..., 2] = surround_rgb[2] + noise * 6.0

    height = np.full((h, w), 0.86, dtype=np.float32) + noise * 0.04
    rough = np.full((h, w), 0.88, dtype=np.float32) + noise * 0.04
    metal = np.zeros((h, w), dtype=np.float32)

    pad_x = max(2, int(w * (0.04 if storefront else 0.07)))
    pad_top = max(2, int(h * (0.08 if storefront else 0.08)))
    pad_bot = max(2, int(h * (0.06 if storefront else 0.12)))
    ox0, oy0, ox1, oy1 = pad_x, pad_top, w - pad_x, h - pad_bot

    # Recessed masonry reveal & strong upper lintel AO shadow for authentic facade depth
    lintel_h = max(2, int(h * 0.055))
    _fill_rect(
        albedo,
        max(0, ox0 - 3),
        max(0, oy0 - lintel_h),
        min(w, ox1 + 3),
        oy0,
        (surround_rgb[0] * 0.62, surround_rgb[1] * 0.62, surround_rgb[2] * 0.62),
    )
    _fill_rect(height, max(0, ox0 - 3), max(0, oy0 - lintel_h), min(w, ox1 + 3), oy0, 0.96)
    # Dark inner reveal shadow (deeply recessed Russian masonry/panel opening)
    _fill_rect(albedo, ox0, oy0, ox1, oy1, (frame_rgb[0] * 0.36, frame_rgb[1] * 0.36, frame_rgb[2] * 0.36))
    _fill_rect(height, ox0, oy0, ox1, oy1, 0.22)

    fw_x = max(1, min(max(3, int(w * 0.05)), max(1, (ox1 - ox0) // 6)))
    fw_y = max(1, min(max(2, int(h * 0.05)), max(1, (oy1 - oy0) // 6)))
    ix0, iy0, ix1, iy1 = ox0 + fw_x, oy0 + fw_y, ox1 - fw_x, oy1 - fw_y

    # Outer sash frame
    _fill_rect(
        albedo,
        ox0 + max(1, fw_x // 3),
        oy0 + max(1, fw_y // 3),
        ox1 - max(1, fw_x // 3),
        oy1 - max(1, fw_y // 3),
        (frame_rgb[0] + noise[0, 0] * 3.0, frame_rgb[1] + noise[0, 0] * 3.0, frame_rgb[2] + noise[0, 0] * 3.0),
    )
    _fill_rect(height, ox0 + max(1, fw_x // 3), oy0 + max(1, fw_y // 3), ox1 - max(1, fw_x // 3), oy1 - max(1, fw_y // 3), 0.64)
    _fill_rect(rough, ox0 + max(1, fw_x // 3), oy0 + max(1, fw_y // 3), ox1 - max(1, fw_x // 3), oy1 - max(1, fw_y // 3), 0.62)

    # Commercial fascia header trim above storefront
    if storefront:
        _fill_rect(albedo, ox0, max(0, int(h * 0.01)), ox1, max(1, oy0 - 1), (156.0, 152.0, 144.0))
        _fill_rect(height, ox0, max(0, int(h * 0.01)), ox1, max(1, oy0 - 1), 0.94)
        _fill_rect(rough, ox0, max(0, int(h * 0.01)), ox1, max(1, oy0 - 1), 0.52)

    # Glass interior + curtains / warm shop interior
    warmth = float(rng.uniform(-0.2, 0.45))
    if ix1 > ix0 and iy1 > iy0:
        pane_rgb, pane_rough = _render_glass_interior(
            w, ix0, iy0, ix1, iy1, rng, curtain_style=curtain_style, warmth=warmth
        )
        albedo[iy0:iy1, ix0:ix1] = pane_rgb
        height[iy0:iy1, ix0:ix1] = 0.06
        rough[iy0:iy1, ix0:ix1] = pane_rough
        metal[iy0:iy1, ix0:ix1] = 0.16

    # Vertical mullions (scaled to physical width)
    mw_x = max(1, int(w * 0.028))
    mw_y = max(1, int(h * 0.028))
    span_w = ix1 - ix0
    for k in range(1, panes_x):
        mx = ix0 + (span_w * k) // panes_x
        _fill_rect(albedo, mx - mw_x // 2, iy0, mx + mw_x // 2 + 1, iy1, frame_rgb)
        _fill_rect(height, mx - mw_x // 2, iy0, mx + mw_x // 2 + 1, iy1, 0.58)
        _fill_rect(rough, mx - mw_x // 2, iy0, mx + mw_x // 2 + 1, iy1, 0.64)
        _fill_rect(metal, mx - mw_x // 2, iy0, mx + mw_x // 2 + 1, iy1, 0.0)

    # Transom bar / industrial horizontal bars
    if has_transom:
        ty = iy0 + int((iy1 - iy0) * 0.30)
        _fill_rect(albedo, ix0, ty - mw_y // 2, ix1, ty + mw_y // 2 + 1, frame_rgb)
        _fill_rect(height, ix0, ty - mw_y // 2, ix1, ty + mw_y // 2 + 1, 0.58)
        _fill_rect(rough, ix0, ty - mw_y // 2, ix1, ty + mw_y // 2 + 1, 0.64)
        _fill_rect(metal, ix0, ty - mw_y // 2, ix1, ty + mw_y // 2 + 1, 0.0)

    if arched:
        for row_frac in (0.25, 0.50, 0.75):
            hy = iy0 + int((iy1 - iy0) * row_frac)
            _fill_rect(albedo, ix0, hy - mw_y // 2, ix1, hy + max(1, mw_y // 2 + 1), frame_rgb)
            _fill_rect(height, ix0, hy - mw_y // 2, ix1, hy + max(1, mw_y // 2 + 1), 0.54)
            _fill_rect(rough, ix0, hy - mw_y // 2, ix1, hy + max(1, mw_y // 2 + 1), 0.68)
            _fill_rect(metal, ix0, hy - mw_y // 2, ix1, hy + max(1, mw_y // 2 + 1), 0.25)
        yy_a = np.arange(h, dtype=np.float32)[:, None]
        xx_a = np.arange(w, dtype=np.float32)[None, :]
        cx_a = 0.5 * (ox0 + ox1)
        cy_a = float(oy0) + h * 0.045
        rx_a = max(1.0, 0.5 * (ox1 - ox0))
        ry_a = max(1.0, h * 0.095)
        in_arch = (((xx_a - cx_a) / rx_a) ** 2 + ((yy_a - cy_a) / ry_a) ** 2 <= 1.0) & (yy_a <= cy_a)
        arch_band = in_arch & (yy_a < float(oy0 + fw_y))
        albedo[arch_band] = (104.0, 52.0, 40.0)
        height[arch_band] = 0.94

    # Exterior galvanized/concrete sill (отлив) + subtle under-sill shadow & rain dribble
    sill_y0 = oy1 - max(2, int(h * 0.03))
    sill_y1 = min(h - 1, oy1 + max(3, int(h * 0.048)))
    pad_s = max(3, int(w * 0.02))
    _fill_rect(albedo, ox0 - pad_s, sill_y0, ox1 + pad_s, sill_y1, sill_rgb)
    _fill_rect(height, ox0 - pad_s, sill_y0, ox1 + pad_s, sill_y1, 1.0)
    _fill_rect(rough, ox0 - pad_s, sill_y0, ox1 + pad_s, sill_y1, 0.40)
    _fill_rect(metal, ox0 - pad_s, sill_y0, ox1 + pad_s, sill_y1, 0.62)
    if sill_y1 < h:
        sh_y1 = min(h, sill_y1 + max(2, int(h * 0.045)))
        albedo[sill_y1:sh_y1, max(0, ox0 - pad_s) : min(w, ox1 + pad_s)] *= 0.68

    return _clamp_u8(albedo), height, rough, metal


def _render_nalichnik_tile(
    size: int,
    *,
    height_px: int | None = None,
    seed_key: str,
    casing_rgb: tuple[float, float, float],
    accent_rgb: tuple[float, float, float],
    surround_rgb: tuple[float, float, float],
    shutters: bool = False,
) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Render an authentic Central Russian carved wooden nalichnik window (square or rectangular)."""
    w = size
    h = size if height_px is None else height_px
    albedo_u8, height, rough, metal = _render_window_tile(
        w,
        height_px=h,
        seed_key=seed_key,
        frame_rgb=(176.0, 172.0, 162.0) if not shutters else (84.0, 62.0, 46.0),
        surround_rgb=surround_rgb,
        sill_rgb=casing_rgb,
        panes_x=2,
        has_transom=True,
        curtain_style="lace",
    )
    albedo = albedo_u8.astype(np.float32)

    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]

    px = max(2, int(w * 0.085))
    top_y = max(2, int(h * 0.11))
    bot_y = int(h * 0.87)
    pil_w = max(4, int(w * 0.062))

    casing_mask = np.zeros((h, w), dtype=np.float32)
    carving_relief = np.zeros((h, w), dtype=np.float32)

    # Side pilasters
    left_pil = (xx >= px - pil_w) & (xx <= px) & (yy >= top_y) & (yy <= bot_y + int(h * 0.06))
    right_pil = (xx >= w - px) & (xx <= w - px + pil_w) & (yy >= top_y) & (yy <= bot_y + int(h * 0.06))
    casing_mask[left_pil | right_pil] = 1.0
    left_flute = (xx >= px - pil_w + 2) & (xx <= px - 2) & (yy >= top_y + 2) & (yy <= bot_y + int(h * 0.05))
    right_flute = (xx >= w - px + 2) & (xx <= w - px + pil_w - 2) & (yy >= top_y + 2) & (yy <= bot_y + int(h * 0.05))
    carving_relief[left_flute | right_flute] = 0.72

    # Kokoshnik / triangular carved crown pediment
    crown_x0 = float(px - pil_w - max(2, int(w * 0.015)))
    crown_x1 = float(w - px + pil_w + max(2, int(w * 0.015)))
    crown_peak_y = float(max(0, int(h * 0.02)))
    crown_base_y = float(top_y + max(1, int(h * 0.05)))
    half_span = max(1.0, 0.5 * (crown_x1 - crown_x0))
    slope_y = crown_peak_y + (float(top_y + 2) - crown_peak_y) * (np.abs(xx - w * 0.5) / half_span)
    in_crown = (xx >= crown_x0) & (xx <= crown_x1) & (yy >= slope_y) & (yy <= crown_base_y)
    casing_mask[in_crown] = 1.0
    carving_relief[in_crown] = 0.88

    # Carved diamond medallion on crown
    cx, cy = float(w // 2), float(int(h * 0.085))
    rx_d = max(3.0, w * 0.024)
    ry_d = max(2.0, h * 0.028)
    in_diamond = (np.abs(xx - cx) / rx_d + np.abs(yy - cy) / ry_d) <= 1.0
    carving_relief[in_diamond] = 1.0

    # Lower carved sill apron (подзор) + scalloped drops
    apron_y0 = bot_y
    apron_y1 = int(h * 0.94)
    in_apron = (xx >= px - pil_w - 2) & (xx <= w - px + pil_w + 2) & (yy >= apron_y0) & (yy <= apron_y1)
    casing_mask[in_apron] = 1.0
    in_apron_inner = (xx >= px - pil_w) & (xx <= w - px + pil_w) & (yy >= apron_y0 + 1) & (yy <= apron_y1 - 1)
    carving_relief[in_apron_inner] = 0.82
    drop_h = max(2.0, h * 0.032)
    drop_hw = max(2.5, w * 0.018)
    for k in range(7):
        sx = px + (w - 2 * px) * (k + 0.5) / 7.0
        drop_y_lim = apron_y1 + drop_h * (1.0 - np.abs(xx - sx) / drop_hw)
        in_drop = (np.abs(xx - sx) <= drop_hw) & (yy >= apron_y1) & (yy <= drop_y_lim)
        casing_mask[in_drop] = 1.0

    if shutters:
        sw = max(4, int(w * 0.065))
        l_shut = (xx >= px - pil_w - sw) & (xx <= px - pil_w - 1) & (yy >= top_y + int(h * 0.06)) & (yy <= bot_y - 2)
        r_shut = (xx >= w - px + pil_w + 1) & (xx <= w - px + pil_w + sw) & (yy >= top_y + int(h * 0.06)) & (yy <= bot_y - 2)
        casing_mask[l_shut | r_shut] = 1.0
        slat_step = max(4, h // 24)
        in_louver_y = ((yy - (top_y + int(h * 0.10))) % slat_step) < 2.0
        l_louv = (xx >= px - pil_w - sw + 2) & (xx <= px - pil_w - 2) & (yy >= top_y + int(h * 0.10)) & (yy <= bot_y - 4) & in_louver_y
        r_louv = (xx >= w - px + pil_w + 2) & (xx <= w - px + pil_w + sw - 2) & (yy >= top_y + int(h * 0.10)) & (yy <= bot_y - 4) & in_louver_y
        carving_relief[l_louv | r_louv] = 0.67

    rng = _seeded_rng(seed_key + "_carve")
    grain = _periodic_fbm(h, w, ((16, 16, 0.5), (48, 48, 0.5)), rng)
    is_accent = carving_relief > 0.85
    c_r = np.where(is_accent, accent_rgb[0], casing_rgb[0]) + grain * 5.0
    c_g = np.where(is_accent, accent_rgb[1], casing_rgb[1]) + grain * 5.0
    c_b = np.where(is_accent, accent_rgb[2], casing_rgb[2]) + grain * 4.5

    m = casing_mask > 0.5
    albedo[m, 0] = c_r[m]
    albedo[m, 1] = c_g[m]
    albedo[m, 2] = c_b[m]
    height[m] = 0.92 + carving_relief[m] * 0.20
    rough[m] = 0.74 + grain[m] * 0.06
    metal[m] = 0.0
    return _clamp_u8(albedo), height, rough, metal


def _render_door_tile(
    size: int,
    *,
    seed_key: str,
    door_rgb: tuple[float, float, float],
    frame_rgb: tuple[float, float, float],
    surround_rgb: tuple[float, float, float],
    kind: str,
) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Render ``apt_entrance``, ``house_wood``, ``garage_metal``, or ``balcony`` tile."""
    rng = _seeded_rng(seed_key)
    noise = _periodic_fbm(size, size, ((8, 8, 0.5), (28, 28, 0.5)), rng)
    albedo = np.zeros((size, size, 3), dtype=np.float32)
    albedo[..., 0] = surround_rgb[0] + noise * 7.0
    albedo[..., 1] = surround_rgb[1] + noise * 7.0
    albedo[..., 2] = surround_rgb[2] + noise * 6.0
    height = np.full((size, size), 0.78, dtype=np.float32) + noise * 0.04
    rough = np.full((size, size), 0.84, dtype=np.float32) + noise * 0.04
    metal = np.zeros((size, size), dtype=np.float32)

    if kind == "balcony":
        # Weathered Soviet concrete/ribbed balcony balustrade (muted matte finish, no specular glare)
        parapet_y = int(size * 0.24)
        _fill_rect(albedo, 0, 0, size, parapet_y, (56.0, 60.0, 64.0))
        _fill_rect(rough, 0, 0, size, parapet_y, 0.42)
        _fill_rect(metal, 0, 0, size, parapet_y, 0.08)
        _fill_rect(height, 0, 0, size, parapet_y, 0.22)
        # Top painted steel handrail + subtle balusters
        _fill_rect(albedo, 0, int(size * 0.04), size, int(size * 0.11), (86.0, 90.0, 92.0))
        _fill_rect(height, 0, int(size * 0.04), size, int(size * 0.11), 0.92)
        _fill_rect(rough, 0, int(size * 0.04), size, int(size * 0.11), 0.62)
        _fill_rect(metal, 0, int(size * 0.04), size, int(size * 0.11), 0.25)
        # Matte weathered concrete/corrugated apron
        rib = _trapezoidal_ribs(size, ribs=12)[None, :]
        apron_h = size - parapet_y
        albedo[parapet_y:, :, 0] = door_rgb[0] * 0.88 + (rib - 0.5) * 12.0 + noise[parapet_y:] * 6.0
        albedo[parapet_y:, :, 1] = door_rgb[1] * 0.88 + (rib - 0.5) * 12.0 + noise[parapet_y:] * 6.0
        albedo[parapet_y:, :, 2] = door_rgb[2] * 0.88 + (rib - 0.5) * 11.0 + noise[parapet_y:] * 5.0
        height[parapet_y:, :] = 0.72 + np.broadcast_to(rib, (apron_h, size)) * 0.20
        rough[parapet_y:, :] = 0.86
        metal[parapet_y:, :] = 0.0
        return _clamp_u8(albedo), height, rough, metal

    px = int(size * (0.06 if kind == "garage_metal" else 0.14))
    py = int(size * 0.06)
    _fill_rect(albedo, px, py, size - px, size, frame_rgb)
    _fill_rect(height, px, py, size - px, size, 0.88)
    _fill_rect(rough, px, py, size - px, size, 0.68)

    fw = max(5, int(size * 0.04))
    dx0, dy0, dx1, dy1 = px + fw, py + fw, size - px - fw, size - 2
    _fill_rect(
        albedo,
        dx0,
        dy0,
        dx1,
        dy1,
        (door_rgb[0] + noise[0, 0] * 3.0, door_rgb[1] + noise[0, 0] * 3.0, door_rgb[2] + noise[0, 0] * 3.0),
    )
    albedo[dy0:dy1, dx0:dx1] += noise[dy0:dy1, dx0:dx1, None] * 6.0
    _fill_rect(height, dx0, dy0, dx1, dy1, 0.62)

    if kind == "apt_entrance":
        _fill_rect(rough, dx0, dy0, dx1, dy1, 0.52)
        _fill_rect(metal, dx0, dy0, dx1, dy1, 0.45)
        # Double steel leaf seam + intercom panel + blue/white enamel house number plaque
        mid = (dx0 + dx1) // 2 + int((dx1 - dx0) * 0.15)
        _fill_rect(albedo, mid - 2, dy0, mid + 2, dy1, (38.0, 40.0, 42.0))
        _fill_rect(height, mid - 2, dy0, mid + 2, dy1, 0.40)
        # Intercom keypad
        kx0, ky0 = mid + 8, int(size * 0.46)
        _fill_rect(albedo, kx0, ky0, kx0 + int(size * 0.06), ky0 + int(size * 0.10), (140.0, 142.0, 144.0))
        _fill_rect(metal, kx0, ky0, kx0 + int(size * 0.06), ky0 + int(size * 0.10), 0.75)
        # Enamel entrance/house number plaque beside upper frame
        pq_w = max(10, int(size * 0.14))
        pq_h = max(8, int(size * 0.09))
        pq_x0 = max(2, px - pq_w - 2) if px > pq_w + 4 else dx0 + 6
        pq_y0 = max(4, int(size * 0.16))
        _fill_rect(albedo, pq_x0, pq_y0, pq_x0 + pq_w, pq_y0 + pq_h, (46.0, 82.0, 132.0))
        _fill_rect(albedo, pq_x0 + 2, pq_y0 + 2, pq_x0 + pq_w - 2, pq_y0 + pq_h - 2, (226.0, 228.0, 230.0))
        _fill_rect(albedo, pq_x0 + 4, pq_y0 + pq_h // 2 - 2, pq_x0 + pq_w - 4, pq_y0 + pq_h // 2 + 2, (36.0, 62.0, 108.0))
        _fill_rect(rough, pq_x0, pq_y0, pq_x0 + pq_w, pq_y0 + pq_h, 0.25)
    elif kind == "house_wood":
        _fill_rect(rough, dx0, dy0, dx1, dy1, 0.76)
        # Vertical plank lines + upper small glass pane
        for k in range(1, 5):
            lx = dx0 + ((dx1 - dx0) * k) // 5
            _fill_rect(albedo, lx - 1, dy0, lx + 1, dy1, (door_rgb[0] * 0.7, door_rgb[1] * 0.7, door_rgb[2] * 0.7))
            _fill_rect(height, lx - 1, dy0, lx + 1, dy1, 0.45)
        gx0, gx1 = dx0 + int((dx1 - dx0) * 0.22), dx1 - int((dx1 - dx0) * 0.22)
        gy0, gy1 = dy0 + int((dy1 - dy0) * 0.10), dy0 + int((dy1 - dy0) * 0.34)
        pane_rgb, pane_r = _render_glass_interior(size, gx0, gy0, gx1, gy1, rng, curtain_style="none")
        albedo[gy0:gy1, gx0:gx1] = pane_rgb
        rough[gy0:gy1, gx0:gx1] = pane_r
        metal[gy0:gy1, gx0:gx1] = 0.15
    elif kind == "garage_metal":
        _fill_rect(rough, dx0, dy0, dx1, dy1, 0.58)
        _fill_rect(metal, dx0, dy0, dx1, dy1, 0.46)
        mid = (dx0 + dx1) // 2
        _fill_rect(albedo, mid - 3, dy0, mid + 3, dy1, (36.0, 38.0, 38.0))
        _fill_rect(height, mid - 3, dy0, mid + 3, dy1, 0.35)
        # Vertical steel ribs on both gate leaves + lower rust/mud splash weathering
        rib = _trapezoidal_ribs(dx1 - dx0, ribs=12)[None, :]
        yy_g = np.linspace(0.0, 1.0, dy1 - dy0, dtype=np.float32)[:, None]
        splash_g = np.clip((yy_g - 0.76) / 0.24, 0.0, 1.0)
        rust_patch = np.clip(noise[dy0:dy1, dx0:dx1] + 0.15, 0.0, 1.0) * splash_g * 0.65
        albedo[dy0:dy1, dx0:dx1] += (rib[..., None] - 0.5) * 14.0
        albedo[dy0:dy1, dx0:dx1, 0] = albedo[dy0:dy1, dx0:dx1, 0] * (1.0 - rust_patch) + 92.0 * rust_patch
        albedo[dy0:dy1, dx0:dx1, 1] = albedo[dy0:dy1, dx0:dx1, 1] * (1.0 - rust_patch) + 64.0 * rust_patch
        albedo[dy0:dy1, dx0:dx1, 2] = albedo[dy0:dy1, dx0:dx1, 2] * (1.0 - rust_patch) + 48.0 * rust_patch
        height[dy0:dy1, dx0:dx1] += rib * 0.18
        rough[dy0:dy1, dx0:dx1] = np.clip(rough[dy0:dy1, dx0:dx1] + rust_patch * 0.32, 0.40, 0.96)
        metal[dy0:dy1, dx0:dx1] = np.clip(metal[dy0:dy1, dx0:dx1] * (1.0 - rust_patch * 0.8), 0.0, 1.0)
        # Padlock hasp
        _fill_rect(albedo, mid - 8, int(size * 0.52), mid + 8, int(size * 0.58), (88.0, 74.0, 62.0))

    return _clamp_u8(albedo), height, rough, metal


# ---------------------------------------------------------------------------
# Master Atlas Synthesizers (bld_atlas_facade, bld_atlas_strips, bld_atlas_fence)
# ---------------------------------------------------------------------------


def _render_shop_sign_tile(
    width: int,
    height_px: int,
    *,
    seed_key: str,
    label: str,
    bg_rgb: tuple[float, float, float],
    fg_rgb: tuple[float, float, float],
    accent_rgb: tuple[float, float, float],
) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Render a crisp generic Cyrillic Russian commercial fascia signboard."""
    from ivanovo2beam.roads._raster import Image, ImageDraw

    # Render at minimum crisp working resolution then downsample cleanly if needed
    w = max(width, 256)
    h = max(height_px, 64)
    rng = _seeded_rng(seed_key)
    grit = _periodic_fbm(h, w, ((4, 16, 0.5), (12, 48, 0.5)), rng)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    # Subtle glossy signboard illumination gradient
    grad = 1.04 - 0.14 * yy
    alb = np.zeros((h, w, 3), dtype=np.float32)
    alb[..., 0] = bg_rgb[0] * grad + grit * 4.5
    alb[..., 1] = bg_rgb[1] * grad + grit * 4.5
    alb[..., 2] = bg_rgb[2] * grad + grit * 4.0

    h_arr = np.full((h, w), 0.78, dtype=np.float32)
    r_arr = np.full((h, w), 0.34, dtype=np.float32) + grit * 0.04
    m_arr = np.full((h, w), 0.08, dtype=np.float32)

    # Aluminum outer trim frame + clean horizontal accent bands
    bw = max(3, h // 14)
    frame_rgb = (124.0, 128.0, 132.0)
    alb[:bw, :] = frame_rgb
    alb[-bw:, :] = frame_rgb
    alb[:, :bw] = frame_rgb
    alb[:, -bw:] = frame_rgb
    h_arr[:bw, :] = 0.95
    h_arr[-bw:, :] = 0.95
    h_arr[:, :bw] = 0.95
    h_arr[:, -bw:] = 0.95
    r_arr[:bw, :] = 0.48
    r_arr[-bw:, :] = 0.48
    m_arr[:bw, :] = 0.55
    m_arr[-bw:, :] = 0.55

    acc_h = max(2, h // 18)
    alb[bw + 2 : bw + 2 + acc_h, bw + 4 : w - bw - 4] = accent_rgb
    alb[h - bw - 2 - acc_h : h - bw - 2, bw + 4 : w - bw - 4] = accent_rgb

    # Draw crisp Cyrillic lettering + optional pharmacy cross icon onto Pillow image
    img = Image.fromarray(_clamp_u8(alb), mode="RGB")
    draw = ImageDraw.Draw(img)
    fg_u8 = (int(fg_rgb[0]), int(fg_rgb[1]), int(fg_rgb[2]))
    acc_u8 = (int(accent_rgb[0]), int(accent_rgb[1]), int(accent_rgb[2]))
    shadow_u8 = (max(0, int(bg_rgb[0] * 0.45)), max(0, int(bg_rgb[1] * 0.45)), max(0, int(bg_rgb[2] * 0.45)))

    text_cx = w * 0.5
    max_text_w = w - 2 * bw - max(18, w // 12)
    if label == "АПТЕКА":
        # Crisp green medical cross icon on left
        icon_cx = bw + int(h * 0.58)
        icon_cy = h // 2
        arm = max(6, int(h * 0.27))
        thick = max(3, int(h * 0.11))
        draw.rectangle((icon_cx - arm, icon_cy - thick, icon_cx + arm, icon_cy + thick), fill=acc_u8)
        draw.rectangle((icon_cx - thick, icon_cy - arm, icon_cx + thick, icon_cy + arm), fill=acc_u8)
        text_cx = w * 0.56
        max_text_w = w - (icon_cx + arm + 12) - bw - 10

    font_size = max(12, int(h * 0.56))
    font = _load_cyrillic_font(font_size, bold=True)
    while font_size > 11:
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if tw <= max_text_w and th <= int(h * 0.62):
            break
        font_size = max(11, int(font_size * 0.86))
        font = _load_cyrillic_font(font_size, bold=True)

    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = text_cx - tw * 0.5 - bbox[0]
    ty = h * 0.5 - th * 0.5 - bbox[1]
    draw.text((tx + 1.5, ty + 1.5), label, font=font, fill=shadow_u8)
    draw.text((tx, ty), label, font=font, fill=fg_u8)

    out_alb = np.asarray(img, dtype=np.uint8)
    # Slightly raise normal relief on painted/acrylic lettering
    lum_diff = np.mean(np.abs(out_alb.astype(np.float32) - alb), axis=-1)
    text_mask = lum_diff > 18.0
    h_arr[text_mask] = 0.90
    r_arr[text_mask] = 0.28
    return out_alb, h_arr, r_arr, m_arr


def _synthesize_facade_atlas(
    atlas_size: int = DEFAULT_ATLAS_SIZE,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize ``bld_atlas_facade`` (windows, nalichniki, doors, balconies, trims & Cyrillic shop signs)."""
    albedo = np.zeros((atlas_size, atlas_size, 3), dtype=np.uint8)
    height = np.full((atlas_size, atlas_size), 0.7, dtype=np.float32)
    rough = np.full((atlas_size, atlas_size), 0.80, dtype=np.float32)
    metal = np.zeros((atlas_size, atlas_size), dtype=np.float32)

    cell = atlas_size // 4
    gutter = max(1, (ATLAS_GUTTER_PX * atlas_size) // DEFAULT_ATLAS_SIZE)
    inner = cell - 2 * gutter

    tiles: list[tuple[int, int, tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]]] = [
        # Row 0
        (0, 0, _render_window_tile(inner, seed_key="win_apt_white_2pane", frame_rgb=(210.0, 208.0, 204.0), surround_rgb=(146.0, 146.0, 142.0), sill_rgb=(162.0, 165.0, 168.0), panes_x=2, curtain_style="split")),
        (1, 0, _render_window_tile(inner, seed_key="win_apt_wood_3pane", frame_rgb=(194.0, 188.0, 174.0), surround_rgb=(172.0, 164.0, 148.0), sill_rgb=(150.0, 152.0, 154.0), panes_x=3, has_transom=True, curtain_style="lace")),
        (2, 0, _render_window_tile(inner, seed_key="win_stairwell", frame_rgb=(130.0, 134.0, 132.0), surround_rgb=(152.0, 150.0, 144.0), sill_rgb=(140.0, 142.0, 144.0), panes_x=2, has_transom=True, curtain_style="blinds")),
        (3, 0, _render_window_tile(inner, seed_key="win_industrial_arch", frame_rgb=(64.0, 66.0, 68.0), surround_rgb=(122.0, 68.0, 54.0), sill_rgb=(110.0, 108.0, 104.0), panes_x=3, arched=True, curtain_style="none")),
        # Row 1
        (0, 1, _render_nalichnik_tile(inner, seed_key="win_izba_nalichnik_white", casing_rgb=(204.0, 200.0, 192.0), accent_rgb=(184.0, 180.0, 170.0), surround_rgb=(132.0, 108.0, 86.0))),
        (1, 1, _render_nalichnik_tile(inner, seed_key="win_izba_nalichnik_blue", casing_rgb=(112.0, 144.0, 162.0), accent_rgb=(204.0, 202.0, 196.0), surround_rgb=(132.0, 108.0, 86.0))),
        (2, 1, _render_nalichnik_tile(inner, seed_key="win_izba_nalichnik_wood", casing_rgb=(118.0, 88.0, 62.0), accent_rgb=(156.0, 126.0, 92.0), surround_rgb=(128.0, 106.0, 84.0), shutters=True)),
        (3, 1, _render_window_tile(inner, seed_key="win_shop_storefront", frame_rgb=(74.0, 78.0, 84.0), surround_rgb=(176.0, 172.0, 164.0), sill_rgb=(138.0, 138.0, 134.0), panes_x=3, curtain_style="shop_warm", storefront=True)),
        # Row 2
        (0, 2, _render_door_tile(inner, seed_key="door_apt_entrance", door_rgb=(74.0, 80.0, 74.0), frame_rgb=(56.0, 58.0, 56.0), surround_rgb=(148.0, 146.0, 140.0), kind="apt_entrance")),
        (1, 2, _render_door_tile(inner, seed_key="door_house_wood", door_rgb=(118.0, 90.0, 64.0), frame_rgb=(88.0, 68.0, 48.0), surround_rgb=(132.0, 108.0, 86.0), kind="house_wood")),
        (2, 2, _render_door_tile(inner, seed_key="door_garage_metal", door_rgb=(84.0, 96.0, 86.0), frame_rgb=(62.0, 66.0, 64.0), surround_rgb=(138.0, 136.0, 132.0), kind="garage_metal")),
        (3, 2, _render_door_tile(inner, seed_key="balcony_panel_concrete", door_rgb=(152.0, 150.0, 144.0), frame_rgb=(118.0, 118.0, 114.0), surround_rgb=(146.0, 146.0, 142.0), kind="balcony")),
    ]

    for col, row, (t_alb, t_h, t_r, t_m) in tiles:
        _pad_cell_into_atlas(albedo, t_alb, col, row, cell, gutter)
        _pad_cell_into_atlas(height, t_h, col, row, cell, gutter)
        _pad_cell_into_atlas(rough, t_r, col, row, cell, gutter)
        _pad_cell_into_atlas(metal, t_m, col, row, cell, gutter)

    # Row 3 top half: 4 seamless-U horizontal trim bands (64 px each at 2048)
    band_h = cell // 8
    trim_gutter = max(1, (2 * atlas_size) // DEFAULT_ATLAS_SIZE)
    work_bh = max(32, band_h - 2 * trim_gutter)
    row3_y = 3 * cell

    # 3.0 trim_nalichnik_eaves (carved scalloped bargeboard podzor)
    rng_tr = _seeded_rng("facade_trims")
    n_tr = _periodic_fbm(work_bh, atlas_size, ((4, 32, 0.5), (12, 96, 0.5)), rng_tr)
    eave_alb = np.zeros((work_bh, atlas_size, 3), dtype=np.float32)
    eave_alb[..., 0] = 198.0 + n_tr * 8.0
    eave_alb[..., 1] = 195.0 + n_tr * 8.0
    eave_alb[..., 2] = 186.0 + n_tr * 7.0
    eave_h = np.full((work_bh, atlas_size), 0.75, dtype=np.float32) + n_tr * 0.08
    xx_sc = np.linspace(0.0, 32.0, atlas_size, endpoint=False, dtype=np.float32)[None, :]
    fx_sc = np.abs((xx_sc - np.floor(xx_sc)) - 0.5) * 2.0
    yy_sc = np.linspace(0.0, 1.0, work_bh, dtype=np.float32)[:, None]
    scallop = (yy_sc > 0.55 + 0.30 * (1.0 - fx_sc))
    eave_alb[scallop] *= 0.45
    eave_h[scallop] = 0.25
    _place_band_into_atlas(albedo, _clamp_u8(eave_alb), row3_y + 0 * band_h, band_h, trim_gutter)
    _place_band_into_atlas(height, eave_h, row3_y + 0 * band_h, band_h, trim_gutter)
    _place_band_into_atlas(rough, np.full((work_bh, atlas_size), 0.76, dtype=np.float32), row3_y + 0 * band_h, band_h, trim_gutter)
    _place_band_into_atlas(metal, np.zeros((work_bh, atlas_size), dtype=np.float32), row3_y + 0 * band_h, band_h, trim_gutter)

    # 3.1 trim_concrete_cornice
    corn_alb = np.zeros((work_bh, atlas_size, 3), dtype=np.float32)
    corn_grad = np.linspace(1.06, 0.84, work_bh, dtype=np.float32)[:, None]
    corn_alb[..., 0] = (164.0 + n_tr * 8.0) * corn_grad
    corn_alb[..., 1] = (162.0 + n_tr * 8.0) * corn_grad
    corn_alb[..., 2] = (156.0 + n_tr * 7.0) * corn_grad
    corn_h = np.broadcast_to(np.linspace(0.95, 0.40, work_bh, dtype=np.float32)[:, None], (work_bh, atlas_size)).copy()
    _place_band_into_atlas(albedo, _clamp_u8(corn_alb), row3_y + 1 * band_h, band_h, trim_gutter)
    _place_band_into_atlas(height, corn_h, row3_y + 1 * band_h, band_h, trim_gutter)
    _place_band_into_atlas(rough, np.full((work_bh, atlas_size), 0.86, dtype=np.float32), row3_y + 1 * band_h, band_h, trim_gutter)
    _place_band_into_atlas(metal, np.zeros((work_bh, atlas_size), dtype=np.float32), row3_y + 1 * band_h, band_h, trim_gutter)

    # 3.2 trim_metal_canopy (dark painted corrugated kozyrek / awning)
    rib_c = _trapezoidal_ribs(atlas_size, ribs=24)[None, :]
    can_alb = np.zeros((work_bh, atlas_size, 3), dtype=np.float32)
    can_alb[..., 0] = 66.0 + rib_c * 14.0 + n_tr * 5.0
    can_alb[..., 1] = 74.0 + rib_c * 14.0 + n_tr * 5.0
    can_alb[..., 2] = 78.0 + rib_c * 14.0 + n_tr * 5.0
    _place_band_into_atlas(albedo, _clamp_u8(can_alb), row3_y + 2 * band_h, band_h, trim_gutter)
    _place_band_into_atlas(height, 0.5 + np.broadcast_to(rib_c, (work_bh, atlas_size)) * 0.4, row3_y + 2 * band_h, band_h, trim_gutter)
    _place_band_into_atlas(rough, np.full((work_bh, atlas_size), 0.48, dtype=np.float32), row3_y + 2 * band_h, band_h, trim_gutter)
    _place_band_into_atlas(metal, np.full((work_bh, atlas_size), 0.45, dtype=np.float32), row3_y + 2 * band_h, band_h, trim_gutter)

    # 3.3 trim_porch_steps (3 horizontal concrete step treads)
    step_y = np.linspace(0.0, 3.0, work_bh, endpoint=False, dtype=np.float32)[:, None]
    sfy = step_y - np.floor(step_y)
    step_shade = np.where(sfy < 0.25, 0.78, 0.98)
    step_alb = np.zeros((work_bh, atlas_size, 3), dtype=np.float32)
    step_alb[..., 0] = (140.0 + n_tr * 9.0) * step_shade
    step_alb[..., 1] = (138.0 + n_tr * 9.0) * step_shade
    step_alb[..., 2] = (132.0 + n_tr * 8.0) * step_shade
    _place_band_into_atlas(albedo, _clamp_u8(step_alb), row3_y + 3 * band_h, band_h, trim_gutter)
    _place_band_into_atlas(height, np.broadcast_to(step_shade, (work_bh, atlas_size)).copy(), row3_y + 3 * band_h, band_h, trim_gutter)
    _place_band_into_atlas(rough, np.full((work_bh, atlas_size), 0.88, dtype=np.float32), row3_y + 3 * band_h, band_h, trim_gutter)
    _place_band_into_atlas(metal, np.zeros((work_bh, atlas_size), dtype=np.float32), row3_y + 3 * band_h, band_h, trim_gutter)

    # Row 3 bottom half: 8 Cyrillic shop fascia signboards (4 cols x 2 rows)
    sign_y0 = row3_y + 4 * band_h
    sign_h = cell // 4
    for idx, (skey, label, bg_rgb, fg_rgb, acc_rgb) in enumerate(SHOP_SIGN_SPECS):
        scol = idx % 4
        srow = idx // 4
        sx0 = scol * cell
        sy0 = sign_y0 + srow * sign_h
        s_alb, s_h, s_r, s_m = _render_shop_sign_tile(
            cell - 2 * gutter,
            sign_h - 2 * gutter,
            seed_key=skey,
            label=label,
            bg_rgb=bg_rgb,
            fg_rgb=fg_rgb,
            accent_rgb=acc_rgb,
        )
        _pad_rect_into_atlas(albedo, s_alb, sx0, sy0, cell, sign_h, gutter)
        _pad_rect_into_atlas(height, s_h, sx0, sy0, cell, sign_h, gutter)
        _pad_rect_into_atlas(rough, s_r, sx0, sy0, cell, sign_h, gutter)
        _pad_rect_into_atlas(metal, s_m, sx0, sy0, cell, sign_h, gutter)

    normal = _height_to_normal(height, strength=3.2, wrap_x=True, wrap_y=False)
    return albedo, normal, _clamp_u8(np.clip(rough, 0.04, 0.98) * 255.0), _clamp_u8(np.clip(metal, 0.0, 1.0) * 255.0)


def _synth_tinted_plaster(
    size: int,
    *,
    seed_key: str,
    base_rgb: tuple[float, float, float],
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng(seed_key)
    coarse = _periodic_fbm(size, size, ((3, 3, 0.5), (6, 6, 0.3), (12, 12, 0.2)), rng)
    trowel = _periodic_fbm(size, size, ((20, 20, 0.5), (48, 48, 0.5)), rng)
    damp = _periodic_fbm(size, size, ((2, 14, 0.6), (5, 30, 0.4)), rng)
    v_norm = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]
    splash_bot = np.clip((v_norm - 0.82) / 0.18, 0.0, 1.0) * 0.10
    drip_top = np.clip((0.14 - v_norm) / 0.14, 0.0, 1.0) * 0.06
    weather_mult = 1.0 - splash_bot - drip_top
    rain = np.clip(damp, 0.0, 1.0)
    r = (base_rgb[0] + coarse * 12.0 + trowel * 6.0 - rain * 22.0) * weather_mult
    g = (base_rgb[1] + coarse * 11.0 + trowel * 5.5 - rain * 20.0) * weather_mult
    b = (base_rgb[2] + coarse * 9.5 + trowel * 5.0 - rain * 17.0) * weather_mult
    albedo = np.stack((r, g, b), axis=-1)
    height = coarse * 0.24 + trowel * 0.18
    normal = _height_to_normal(height, strength=2.6)
    rough = 0.87 + trowel * 0.07 + splash_bot * 0.20
    return _clamp_facade_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.68, 0.98) * 255.0)


def _synth_tinted_panel(
    size: int,
    *,
    seed_key: str,
    base_rgb: tuple[float, float, float],
    spandrel_rgb: tuple[float, float, float],
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng(seed_key)
    yy = np.linspace(0.0, 2.0, size, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 2.0, size, endpoint=False, dtype=np.float32)[None, :]
    py = np.floor(yy).astype(np.int32)
    px = np.floor(xx).astype(np.int32)
    fy = yy - py
    fx = xx - px
    seam = np.minimum(np.minimum(fy, 1.0 - fy), np.minimum(fx, 1.0 - fx))
    seam_mask = np.clip(seam / 0.042, 0.0, 1.0)
    panel_shift = rng.uniform(-12.0, 12.0, size=(2, 2)).astype(np.float32)[py % 2, px % 2]
    is_span = (fy > 0.68).astype(np.float32)
    coarse = _periodic_fbm(size, size, ((3, 3, 0.5), (8, 8, 0.35), (16, 16, 0.15)), rng)
    agg = _periodic_fbm(size, size, ((32, 32, 0.5), (80, 80, 0.5)), rng)
    rain = _periodic_fbm(size, size, ((2, 18, 0.6), (4, 36, 0.4)), rng)
    streak = np.clip(rain, 0.0, 1.0) * (1.0 - np.clip(fy * 1.15, 0.0, 1.0)) * 22.0
    shade = 0.36 + 0.64 * seam_mask
    r = ((base_rgb[0] * (1.0 - is_span) + spandrel_rgb[0] * is_span) + panel_shift + coarse * 10.5 + agg * 7.5 - streak) * shade
    g = ((base_rgb[1] * (1.0 - is_span) + spandrel_rgb[1] * is_span) + panel_shift + coarse * 10.0 + agg * 7.0 - streak) * shade
    b = ((base_rgb[2] * (1.0 - is_span) + spandrel_rgb[2] * is_span) + panel_shift + coarse * 9.0 + agg * 6.5 - streak * 0.9) * shade
    albedo = np.stack((r, g, b), axis=-1)
    height = seam_mask * 0.85 - is_span * 0.14 + agg * 0.15
    normal = _height_to_normal(height, strength=3.6)
    rough = 0.85 + agg * 0.07 - (1.0 - seam_mask) * 0.16
    return _clamp_facade_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.52, 0.97) * 255.0)


def _strip_window_dims(work_w: int, work_bh: int, win_kind: str) -> tuple[int, int, int]:
    """Compute true physical-proportion ``(win_w_px, win_h_px, wy0)`` for 12m x 3m strips.

    A 2048x128 strip maps to 12m wide x 3m tall (4:1 pixel anisotropy), so square pixel
    windows look like 0.4m arrow slits! Scaling X and Y separately gives authentic wide
    Russian apartment windows, storefronts, industrial arches, and carved nalichniki.
    """
    bay_w = work_w // 4
    px_per_m_x = work_w / 12.0
    px_per_m_y = work_bh / 3.0
    if win_kind in {"storefront", "storefront_brick"}:
        win_w = min(int(bay_w * 0.82), max(16, int(round(2.40 * px_per_m_x))))
        win_h = min(int(work_bh * 0.80), max(16, int(round(2.35 * px_per_m_y))))
        wy0 = int(work_bh * 0.11)
    elif win_kind == "industrial":
        win_w = min(int(bay_w * 0.66), max(16, int(round(1.90 * px_per_m_x))))
        win_h = min(int(work_bh * 0.72), max(16, int(round(2.05 * px_per_m_y))))
        wy0 = int(work_bh * 0.13)
    elif win_kind in {"nalichnik_white", "nalichnik_blue", "nalichnik"}:
        win_w = min(int(bay_w * 0.52), max(14, int(round(1.45 * px_per_m_x))))
        win_h = min(int(work_bh * 0.60), max(14, int(round(1.65 * px_per_m_y))))
        wy0 = int(work_bh * 0.19)
    else:  # apt_pvc / apt_wood
        win_w = min(int(bay_w * 0.60), max(16, int(round(1.75 * px_per_m_x))))
        win_h = min(int(work_bh * 0.58), max(14, int(round(1.62 * px_per_m_y))))
        wy0 = int(work_bh * 0.19)
    return win_w, win_h, wy0


def _synthesize_strips_atlas(
    atlas_size: int = DEFAULT_ATLAS_SIZE,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize ``bld_atlas_strips`` (16 seamless-U horizontal 1-storey Russian facade strips)."""
    albedo = np.zeros((atlas_size, atlas_size, 3), dtype=np.uint8)
    height = np.full((atlas_size, atlas_size), 0.76, dtype=np.float32)
    rough = np.full((atlas_size, atlas_size), 0.86, dtype=np.float32)
    metal = np.zeros((atlas_size, atlas_size), dtype=np.float32)

    n_strips = 16
    gutter = max(1, (2 * atlas_size) // DEFAULT_ATLAS_SIZE)
    base_band_h = atlas_size // n_strips
    work_bh = max(64, base_band_h - 2 * gutter)
    work_w = max(512, atlas_size)
    bay_w = work_w // 4

    # Authentic muted, weathered Central Russian urban palettes (zero bleached pastel boxes in HDR sun!)
    brick_kh_a, _, brick_kh_r = _synth_brick(work_bh, seed_key="strip_kh", brick_rgb=(126.0, 78.0, 60.0), mortar_rgb=(132.0, 126.0, 114.0), variation=(14.0, 10.0, 8.0), soot_strength=0.22)
    brick_sil_a, _, brick_sil_r = _synth_brick(work_bh, seed_key="strip_sil", brick_rgb=(122.0, 117.0, 105.0), mortar_rgb=(98.0, 95.0, 88.0), variation=(11.0, 10.0, 8.0), soot_strength=0.22)
    brick_in_a, _, brick_in_r = _synth_brick(work_bh, seed_key="strip_in", brick_rgb=(112.0, 64.0, 52.0), mortar_rgb=(120.0, 112.0, 102.0), variation=(14.0, 9.0, 7.0), soot_strength=0.30)
    brick_co_a, _, brick_co_r = _synth_brick(work_bh, seed_key="strip_co", brick_rgb=(116.0, 72.0, 56.0), mortar_rgb=(126.0, 118.0, 106.0), variation=(13.0, 8.0, 6.0), soot_strength=0.18)
    stalinka_a, _, stalinka_r = _synth_tinted_plaster(work_bh, seed_key="strip_stalinka", base_rgb=(146.0, 118.0, 76.0))
    panel_cool_a, _, panel_cool_r = _synth_tinted_panel(work_bh, seed_key="strip_panel_cool", base_rgb=(100.0, 104.0, 108.0), spandrel_rgb=(82.0, 86.0, 90.0))
    panel_cream_a, _, panel_cream_r = _synth_tinted_panel(work_bh, seed_key="strip_panel_cream", base_rgb=(116.0, 109.0, 94.0), spandrel_rgb=(94.0, 87.0, 75.0))
    sage_a, _, sage_r = _synth_tinted_plaster(work_bh, seed_key="strip_sage", base_rgb=(98.0, 116.0, 106.0))
    terra_a, _, terra_r = _synth_tinted_plaster(work_bh, seed_key="strip_terra", base_rgb=(132.0, 90.0, 78.0))
    plaster_a, _, plaster_r = _synth_plaster_civic(work_bh, "strip_plaster")
    shop_stone_a, _, shop_stone_r = _synth_tinted_plaster(work_bh, seed_key="strip_shop_stone", base_rgb=(126.0, 122.0, 116.0))
    wood_nat_a, _, wood_nat_r = _synth_wood_clapboard(work_bh, seed_key="strip_wood_nat", base_rgb=(114.0, 88.0, 64.0), planks=10, paint_wear=0.08)
    wood_sage_a, _, wood_sage_r = _synth_wood_clapboard(work_bh, seed_key="strip_wood_sage", base_rgb=(82.0, 100.0, 80.0), planks=10, paint_wear=0.22)
    wood_blue_a, _, wood_blue_r = _synth_wood_clapboard(work_bh, seed_key="strip_wood_blue", base_rgb=(82.0, 102.0, 118.0), planks=10, paint_wear=0.22)
    wood_ochre_a, _, wood_ochre_r = _synth_wood_clapboard(work_bh, seed_key="strip_wood_ochre", base_rgb=(130.0, 106.0, 72.0), planks=10, paint_wear=0.22)

    def _tile_h(tile: NDArray[np.uint8]) -> NDArray[np.uint8]:
        reps = math.ceil(work_w / tile.shape[1])
        return np.tile(tile, (1, reps, 1) if tile.ndim == 3 else (1, reps))[:, :work_w]

    strip_configs = (
        ("strip_khrushchevka_brick", brick_kh_a, brick_kh_r, "apt_wood"),
        ("strip_khrushchevka_silicate", brick_sil_a, brick_sil_r, "apt_pvc"),
        ("strip_stalinka_ochre", stalinka_a, stalinka_r, "apt_wood"),
        ("strip_brezhnevka_panel", panel_cool_a, panel_cool_r, "apt_pvc"),
        ("strip_brezhnevka_cream", panel_cream_a, panel_cream_r, "apt_pvc"),
        ("strip_plaster_sage", sage_a, sage_r, "apt_pvc"),
        ("strip_plaster_terracotta", terra_a, terra_r, "apt_wood"),
        ("strip_industrial_brick", brick_in_a, brick_in_r, "industrial"),
        ("strip_civic_plaster", plaster_a, plaster_r, "apt_pvc"),
        ("strip_commercial_shop", shop_stone_a, shop_stone_r, "storefront"),
        ("strip_commercial_shop_brick", brick_kh_a, brick_kh_r, "storefront_brick"),
        ("strip_izba_wood_white", wood_nat_a, wood_nat_r, "nalichnik_white"),
        ("strip_izba_painted_sage", wood_sage_a, wood_sage_r, "nalichnik_blue"),
        ("strip_izba_painted_blue", wood_blue_a, wood_blue_r, "nalichnik_white"),
        ("strip_izba_painted_ochre", wood_ochre_a, wood_ochre_r, "nalichnik_white"),
        ("strip_izba_brick_cottage", brick_co_a, brick_co_r, "apt_wood"),
    )

    curtains = ("split", "dark", "lace", "blinds", "draped_warm", "split")
    for idx, (sname, sub_a, sub_r, win_kind) in enumerate(strip_configs):
        band_a = _tile_h(sub_a).copy()
        band_r = _tile_h(sub_r).astype(np.float32) / 255.0
        band_h_arr = np.full((work_bh, work_w), 0.78, dtype=np.float32)
        band_m = np.zeros((work_bh, work_w), dtype=np.float32)

        # Architectural storey details: belt courses, cornices, pilasters, slab troughs & attic vents
        if sname in {"strip_khrushchevka_brick", "strip_khrushchevka_silicate"}:
            b0, b1 = int(work_bh * 0.79), int(work_bh * 0.89)
            band_a[b0:b1, :, 0] = np.clip(band_a[b0:b1, :, 0].astype(np.float32) * 0.62 + 38.0, 0, 255).astype(np.uint8)
            band_a[b0:b1, :, 1] = np.clip(band_a[b0:b1, :, 1].astype(np.float32) * 0.62 + 36.0, 0, 255).astype(np.uint8)
            band_a[b0:b1, :, 2] = np.clip(band_a[b0:b1, :, 2].astype(np.float32) * 0.62 + 32.0, 0, 255).astype(np.uint8)
            band_h_arr[b0:b1, :] = 0.89
        elif sname in {"strip_stalinka_ochre", "strip_plaster_terracotta", "strip_plaster_sage", "strip_civic_plaster"}:
            c_h = max(3, int(work_bh * 0.09))
            band_a[:c_h, :] = (162, 156, 142)
            band_h_arr[:c_h, :] = 0.95
            band_a[c_h : c_h + max(2, c_h // 2), :] = (
                band_a[c_h : c_h + max(2, c_h // 2), :].astype(np.float32) * 0.68
            ).astype(np.uint8)
            sill_b0, sill_b1 = int(work_bh * 0.80), int(work_bh * 0.87)
            band_a[sill_b0:sill_b1, :] = (154, 148, 134)
            band_h_arr[sill_b0:sill_b1, :] = 0.90
            pil_w = max(8, bay_w // 12)
            for bay in range(4):
                px0 = bay * bay_w
                band_a[:, px0 : px0 + pil_w] = (154, 148, 134)
                band_h_arr[:, px0 : px0 + pil_w] = 0.92
        elif sname in {"strip_brezhnevka_panel", "strip_brezhnevka_cream"}:
            # Crisp dark horizontal floor-slab shadow seam + vertical panel seams between bays
            slab_h = max(2, work_bh // 18)
            band_a[:slab_h, :] = (66, 68, 70)
            band_h_arr[:slab_h, :] = 0.25
            seam_w = max(3, bay_w // 52)
            for bay in range(4):
                px0 = bay * bay_w
                band_a[:, px0 : px0 + seam_w] = (72, 74, 76)
                band_h_arr[:, px0 : px0 + seam_w] = 0.26
                # Subtle dark attic/vent slot near top spandrel on alternating bays
                if bay % 2 == (idx % 2):
                    vx0 = px0 + bay_w // 2 - max(6, bay_w // 20)
                    vx1 = px0 + bay_w // 2 + max(6, bay_w // 20)
                    vy0 = max(slab_h + 1, int(work_bh * 0.06))
                    vy1 = vy0 + max(3, work_bh // 18)
                    band_a[vy0:vy1, vx0:vx1] = (46, 48, 50)
                    band_h_arr[vy0:vy1, vx0:vx1] = 0.16
        elif sname in {"strip_commercial_shop", "strip_commercial_shop_brick"}:
            c_h = max(3, int(work_bh * 0.10))
            band_a[:c_h, :] = (154, 150, 142)
            band_h_arr[:c_h, :] = 0.95
            pil_w = max(8, bay_w // 10)
            pier_col = (108, 106, 102) if sname == "strip_commercial_shop" else (106, 68, 54)
            for bay in range(4):
                px0 = bay * bay_w
                band_a[:, px0 : px0 + pil_w] = pier_col
                band_h_arr[:, px0 : px0 + pil_w] = 0.92

        is_sf = win_kind in {"storefront", "storefront_brick"}
        win_w, win_h, wy0 = _strip_window_dims(work_w, work_bh, win_kind)
        is_panel_or_apt = win_kind in {"apt_pvc", "apt_wood"}

        for bay in range(4):
            wx0 = bay * bay_w + (bay_w - win_w) // 2
            c_style = curtains[(bay * 2 + idx) % len(curtains)]

            # Subtle recessed balcony shadow trough behind alternating residential bays
            if sname in {"strip_brezhnevka_panel", "strip_brezhnevka_cream", "strip_khrushchevka_brick"} and (bay + idx) % 3 == 1:
                bt0 = max(0, wx0 - max(10, bay_w // 14))
                bt1 = min(work_w, wx0 + win_w + max(10, bay_w // 14))
                band_a[: int(work_bh * 0.22), bt0:bt1] = (
                    band_a[: int(work_bh * 0.22), bt0:bt1].astype(np.float32) * 0.72
                ).astype(np.uint8)

            if win_kind == "apt_pvc":
                wa, wh, wr, wm = _render_window_tile(win_w, height_px=win_h, seed_key=f"{sname}_{bay}", frame_rgb=(192.0, 190.0, 184.0), surround_rgb=(122.0, 122.0, 118.0), sill_rgb=(140.0, 144.0, 148.0), panes_x=2, curtain_style=c_style)
            elif win_kind == "apt_wood":
                wa, wh, wr, wm = _render_window_tile(win_w, height_px=win_h, seed_key=f"{sname}_{bay}", frame_rgb=(180.0, 174.0, 160.0), surround_rgb=(134.0, 124.0, 110.0), sill_rgb=(130.0, 132.0, 134.0), panes_x=3, has_transom=True, curtain_style=c_style)
            elif win_kind == "industrial":
                wa, wh, wr, wm = _render_window_tile(win_w, height_px=win_h, seed_key=f"{sname}_{bay}", frame_rgb=(54.0, 56.0, 58.0), surround_rgb=(104.0, 52.0, 40.0), sill_rgb=(92.0, 90.0, 86.0), panes_x=3, arched=True, curtain_style="dark")
            elif is_sf:
                surr = (128.0, 124.0, 118.0) if win_kind == "storefront" else (118.0, 74.0, 58.0)
                wa, wh, wr, wm = _render_window_tile(win_w, height_px=win_h, seed_key=f"{sname}_{bay}", frame_rgb=(56.0, 60.0, 66.0), surround_rgb=surr, sill_rgb=(112.0, 112.0, 108.0), panes_x=3, curtain_style="shop_warm", storefront=True)
            elif win_kind == "nalichnik_white":
                wa, wh, wr, wm = _render_nalichnik_tile(win_w, height_px=win_h, seed_key=f"{sname}_{bay}", casing_rgb=(190.0, 186.0, 176.0), accent_rgb=(162.0, 158.0, 148.0), surround_rgb=(114.0, 88.0, 64.0))
            else:
                wa, wh, wr, wm = _render_nalichnik_tile(win_w, height_px=win_h, seed_key=f"{sname}_{bay}", casing_rgb=(96.0, 126.0, 144.0), accent_rgb=(188.0, 186.0, 180.0), surround_rgb=(82.0, 100.0, 80.0))

            band_a[wy0 : wy0 + win_h, wx0 : wx0 + win_w] = wa
            band_h_arr[wy0 : wy0 + win_h, wx0 : wx0 + win_w] = wh
            band_r[wy0 : wy0 + win_h, wx0 : wx0 + win_w] = wr
            band_m[wy0 : wy0 + win_h, wx0 : wx0 + win_w] = wm

            # Painted AC compressor unit under/beside select apartment windows
            if is_panel_or_apt and ((bay * 3 + idx) % 5 == 0):
                ac_w = max(12, win_w // 4)
                ac_h = max(8, work_bh // 9)
                ax0 = min(work_w - ac_w - 4, wx0 + win_w + max(6, bay_w // 28))
                ay0 = min(work_bh - ac_h - 3, wy0 + win_h - ac_h // 2)
                if ax0 > wx0 + win_w:
                    band_a[ay0 : ay0 + ac_h, ax0 : ax0 + ac_w] = (158, 156, 150)
                    # Dark circular fan grille placeholder inside AC unit
                    fx0 = ax0 + ac_w // 6
                    fx1 = ax0 + (ac_w * 3) // 5
                    fy0 = ay0 + ac_h // 5
                    fy1 = ay0 + (ac_h * 4) // 5
                    band_a[fy0:fy1, fx0:fx1] = (62, 64, 66)
                    band_h_arr[ay0 : ay0 + ac_h, ax0 : ax0 + ac_w] = 0.96
                    band_r[ay0 : ay0 + ac_h, ax0 : ax0 + ac_w] = 0.52
                    band_m[ay0 : ay0 + ac_h, ax0 : ax0 + ac_w] = 0.35

            # Vertical rain-streak grime dribbling directly beneath every sill
            sy_end = min(work_bh, wy0 + win_h + int(work_bh * 0.24))
            sy_start = min(work_bh, wy0 + win_h)
            if sy_end > sy_start:
                drip_grad = np.linspace(0.76, 1.0, sy_end - sy_start, dtype=np.float32)[:, None]
                for dx in (wx0 + 2, wx0 + win_w - max(10, win_w // 10)):
                    dx1 = min(work_w, dx + max(10, win_w // 10))
                    band_a[sy_start:sy_end, dx:dx1] = _clamp_u8(
                        band_a[sy_start:sy_end, dx:dx1].astype(np.float32) * drip_grad[..., None]
                    )

        # Pronounced vertical rain-streak / under-cornice & ground-contact AO weathering
        rng_ao = _seeded_rng(f"{sname}_ao")
        streaks_ao = _periodic_fbm(work_bh, work_w, ((2, 26, 0.6), (4, 68, 0.4)), rng_ao)
        yy_ao = np.linspace(0.0, 1.0, work_bh, dtype=np.float32)[:, None]
        top_ao = np.clip(yy_ao / 0.14, 0.0, 1.0)
        bot_ao = np.clip((1.0 - yy_ao) / 0.16, 0.0, 1.0)
        ao_shade = 0.76 + 0.24 * np.minimum(top_ao, bot_ao) - np.clip(streaks_ao, 0.0, 1.0) * (1.0 - yy_ao * 0.55) * 0.14
        band_a = _clamp_u8(band_a.astype(np.float32) * ao_shade[..., None])

        y0 = (idx * atlas_size) // n_strips
        y1 = ((idx + 1) * atlas_size) // n_strips
        band_h_dst = y1 - y0
        _place_band_into_atlas(albedo, band_a, y0, band_h_dst, gutter)
        _place_band_into_atlas(height, band_h_arr, y0, band_h_dst, gutter)
        _place_band_into_atlas(rough, band_r, y0, band_h_dst, gutter)
        _place_band_into_atlas(metal, band_m, y0, band_h_dst, gutter)

    normal = _height_to_normal(height, strength=3.4, wrap_x=True, wrap_y=False)
    return albedo, normal, _clamp_u8(np.clip(rough, 0.04, 0.98) * 255.0), _clamp_u8(np.clip(metal, 0.0, 1.0) * 255.0)


def _synthesize_fence_atlas(
    width: int = DEFAULT_FENCE_WIDTH,
    height_px: int = DEFAULT_FENCE_HEIGHT,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize ``bld_atlas_fence`` (11 seamless-U Russian fence/gate bands + strict binary opacity)."""
    albedo = np.zeros((height_px, width, 3), dtype=np.uint8)
    height = np.full((height_px, width), 0.70, dtype=np.float32)
    rough = np.full((height_px, width), 0.80, dtype=np.float32)
    metal = np.zeros((height_px, width), dtype=np.float32)
    opacity = np.full((height_px, width), 255, dtype=np.uint8)

    n_bands = 11
    gutter = max(1, (3 * height_px) // DEFAULT_FENCE_HEIGHT)

    def _picket_band(bh: int, seed_key: str, picket_rgb: tuple[float, float, float], rail_rgb: tuple[float, float, float]) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
        rng = _seeded_rng(seed_key)
        grain = _periodic_fbm(bh, width, ((4, 32, 0.5), (10, 96, 0.5)), rng)
        pickets = 16
        xx = np.linspace(0.0, float(pickets), width, endpoint=False, dtype=np.float32)[None, :]
        pidx = np.floor(xx).astype(np.int32)
        fx = xx - pidx
        yy = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None]

        cx_dist = np.abs(fx - 0.5)
        is_picket_x = cx_dist < 0.34
        tip_y = 0.04 + (cx_dist / 0.34) * 0.08
        is_picket = is_picket_x & (yy >= tip_y)
        is_rail = ((yy >= 0.24) & (yy <= 0.34)) | ((yy >= 0.74) & (yy <= 0.84))
        solid = is_picket | is_rail

        jitter = rng.uniform(-8.0, 8.0, size=(pickets,)).astype(np.float32)[pidx % pickets]
        alb = np.zeros((bh, width, 3), dtype=np.float32)
        alb[..., 0] = np.where(is_picket, picket_rgb[0] + jitter + grain * 9.0, rail_rgb[0] + grain * 6.0)
        alb[..., 1] = np.where(is_picket, picket_rgb[1] + jitter * 0.9 + grain * 8.0, rail_rgb[1] + grain * 5.5)
        alb[..., 2] = np.where(is_picket, picket_rgb[2] + jitter * 0.8 + grain * 7.0, rail_rgb[2] + grain * 5.0)
        h_arr = np.where(is_picket, 0.85, np.where(is_rail, 0.55, 0.50)).astype(np.float32) + grain * 0.06
        r_arr = np.full((bh, width), 0.84, dtype=np.float32) + grain * 0.04
        m_arr = np.zeros((bh, width), dtype=np.float32)
        op_arr = np.where(solid, 255, 0).astype(np.uint8)
        return _clamp_u8(alb), h_arr, r_arr, m_arr, op_arr

    def _profnastil_band(bh: int, seed_key: str, base_rgb: tuple[float, float, float], metal_val: float, rough_val: float) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
        rng = _seeded_rng(seed_key)
        rib = _trapezoidal_ribs(width, ribs=16)[None, :]
        weath = _periodic_fbm(bh, width, ((3, 6, 0.6), (10, 24, 0.4)), rng)
        yy = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None]
        splash = np.clip((yy - 0.82) / 0.18, 0.0, 1.0) * 0.25
        top_cap = (yy < 0.04)

        alb = np.zeros((bh, width, 3), dtype=np.float32)
        hi = (rib - 0.5) * 16.0 + weath * 7.0
        alb[..., 0] = (base_rgb[0] + hi) * (1.0 - splash) + 88.0 * splash
        alb[..., 1] = (base_rgb[1] + hi) * (1.0 - splash) + 82.0 * splash
        alb[..., 2] = (base_rgb[2] + hi) * (1.0 - splash) + 72.0 * splash
        alb[np.broadcast_to(top_cap, (bh, width))] = (76.0, 80.0, 82.0)

        h_arr = np.broadcast_to(rib, (bh, width)).copy() * 0.85 + 0.10
        h_arr[np.broadcast_to(top_cap, (bh, width))] = 0.98
        r_arr = np.full((bh, width), rough_val, dtype=np.float32) + splash * 0.35 + weath * 0.05
        m_arr = np.full((bh, width), metal_val, dtype=np.float32) * (1.0 - splash)
        op_arr = np.full((bh, width), 255, dtype=np.uint8)
        return _clamp_u8(alb), h_arr, r_arr, m_arr, op_arr

    def _po2_concrete_band(bh: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
        """Iconic Soviet ПО-2 precast diamond-waffle concrete fence slab (2 crisp panels)."""
        rng = _seeded_rng(seed_key)
        grain = _periodic_fbm(bh, width, ((8, 16, 0.5), (28, 64, 0.5)), rng)
        weath = _periodic_fbm(bh, width, ((3, 6, 0.6), (7, 14, 0.4)), rng)
        xx = np.linspace(0.0, 2.0, width, endpoint=False, dtype=np.float32)[None, :]
        fx = xx - np.floor(xx)
        yy = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None]

        # Precast concrete side joints, outer frame border, and top coping ridge
        is_joint = (fx < 0.015) | (fx > 0.985)
        is_post = ((fx >= 0.015) & (fx < 0.055)) | ((fx > 0.945) & (fx <= 0.985))
        in_panel = (fx >= 0.07) & (fx <= 0.93) & (yy >= 0.10) & (yy <= 0.88)
        is_top_cap = yy < 0.055

        # Crisp Soviet ПО-2 5x4 faceted diamond-pyramid grid with directional bevel shading
        dx = ((fx - 0.07) / 0.86) * 5.0
        dy = ((yy - 0.10) / 0.78) * 4.0
        lx = (dx - np.floor(dx)) - 0.5
        ly = (dy - np.floor(dy)) - 0.5
        ax = np.abs(lx) * 2.0
        ay = np.abs(ly) * 2.0
        # Flat-topped truncated pyramid bevel (iconic ПО-2 diamond waffle!)
        pyramid = np.clip((1.0 - np.maximum(ax, ay)) * 1.45, 0.0, 1.0)
        # Directional upper-left sun facet vs lower-right recessed shadow facet
        facet_shade = np.where(ay > ax, np.where(ly < 0.0, 14.0, -16.0), np.where(lx < 0.0, 10.0, -12.0))
        bevel_zone = (pyramid > 0.05) & (pyramid < 0.92)
        dir_ao = np.where(in_panel & bevel_zone, facet_shade, 0.0)
        crevice = np.where(in_panel & (pyramid <= 0.12), -24.0, 0.0)

        relief = np.where(is_joint, 0.12, np.where(in_panel, 0.25 + 0.70 * pyramid, 0.90))
        relief = np.where(is_top_cap, 0.96, relief)

        damp = 1.0 - np.clip((yy - 0.76) / 0.24, 0.0, 1.0) * 0.22
        base = (146.0 + (relief - 0.55) * 26.0 + dir_ao + crevice + grain * 7.5 + weath * 7.0) * damp
        base = np.where(is_joint, base * 0.55, np.where(is_post, base + 6.0, base))
        alb = np.stack((base + 1.5, base + 1.0, base - 2.5), axis=-1)
        r_arr = np.full((bh, width), 0.90, dtype=np.float32) + grain * 0.04
        m_arr = np.zeros((bh, width), dtype=np.float32)
        op_arr = np.full((bh, width), 255, dtype=np.uint8)
        return _clamp_u8(alb), relief + grain * 0.04, r_arr, m_arr, op_arr

    def _gate_band(bh: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
        """Double-leaf driveway gate (0..0.7) + pedestrian wicket (0.7..1.0)."""
        rng = _seeded_rng(seed_key)
        rib = _trapezoidal_ribs(width, ribs=18)[None, :]
        weath = _periodic_fbm(bh, width, ((4, 8, 0.5), (16, 32, 0.5)), rng)
        xx = np.linspace(0.0, 1.0, width, endpoint=False, dtype=np.float32)[None, :]
        yy = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None]

        seam = (xx < 0.015) | (np.abs(xx - 0.35) < 0.012) | (np.abs(xx - 0.70) < 0.015) | (xx > 0.985)
        frame = seam | (yy < 0.06) | (yy > 0.94)
        alb = np.zeros((bh, width, 3), dtype=np.float32)
        hi = (rib - 0.5) * 14.0 + weath * 6.0
        alb[..., 0] = np.where(frame, 62.0, 68.0 + hi)
        alb[..., 1] = np.where(frame, 66.0, 82.0 + hi)
        alb[..., 2] = np.where(frame, 64.0, 70.0 + hi)
        h_arr = np.where(frame, 0.92, 0.45 + rib * 0.38).astype(np.float32)
        r_arr = np.full((bh, width), 0.54, dtype=np.float32)
        m_arr = np.full((bh, width), 0.35, dtype=np.float32)
        op_arr = np.full((bh, width), 255, dtype=np.uint8)
        return _clamp_u8(alb), h_arr, r_arr, m_arr, op_arr

    def _wrought_picket_band(bh: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
        """Dark wrought-steel vertical picket railing (parks, schools, civic, stadiums)."""
        rng = _seeded_rng(seed_key)
        grit = _periodic_fbm(bh, width, ((4, 16, 0.5), (12, 48, 0.5)), rng)
        xx = np.linspace(0.0, 1.0, width, endpoint=False, dtype=np.float32)[None, :]
        yy = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None]

        # Vertical posts at x=0 and x=1 (periodic) + 14 crisp vertical steel pickets
        is_post = (xx < 0.024) | (xx > 0.976)
        px = (xx * 14.0) - np.floor(xx * 14.0)
        pdist = np.abs(px - 0.5)
        is_bar = (pdist < 0.13) & (yy >= 0.06) & (yy <= 0.90)
        # Decorative spear finials at top of each bar
        is_finial = (pdist < np.clip(0.24 * (yy - 0.01) / 0.07, 0.0, 0.24)) & (yy >= 0.01) & (yy < 0.09)
        # Top, upper-frieze, and bottom horizontal steel rails
        is_rail = (
            ((yy >= 0.10) & (yy <= 0.145))
            | ((yy >= 0.22) & (yy <= 0.26))
            | ((yy >= 0.85) & (yy <= 0.90))
        )
        # Decorative wrought-iron ring frieze between upper rails (7 circles across tile)
        rx = ((xx * 7.0) - np.floor(xx * 7.0)) - 0.5
        ry = (yy - 0.182) / 0.042
        r_rad = np.sqrt((rx * 2.2) ** 2 + ry ** 2)
        is_ring = (r_rad >= 0.58) & (r_rad <= 0.96) & (yy >= 0.13) & (yy <= 0.23)

        solid = is_post | is_bar | is_finial | is_rail | is_ring
        alb = np.zeros((bh, width, 3), dtype=np.float32)
        alb[..., 0] = 48.0 + grit * 9.0 + np.where(is_post, 8.0, 0.0)
        alb[..., 1] = 52.0 + grit * 9.0 + np.where(is_post, 8.0, 0.0)
        alb[..., 2] = 56.0 + grit * 10.0 + np.where(is_post, 8.0, 0.0)
        h_arr = np.where(is_post, 0.94, np.where(solid, 0.80, 0.45)).astype(np.float32)
        r_arr = np.full((bh, width), 0.46, dtype=np.float32) + grit * 0.08
        m_arr = np.full((bh, width), 0.55, dtype=np.float32)
        op_arr = np.where(solid, 255, 0).astype(np.uint8)
        return _clamp_u8(alb), h_arr, r_arr, m_arr, op_arr

    def _yard_railing_band(bh: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
        """Low Russian tubular steel apartment-yard / lawn railing (0.75 m, dark green-grey)."""
        rng = _seeded_rng(seed_key)
        grit = _periodic_fbm(bh, width, ((4, 16, 0.5), (12, 48, 0.5)), rng)
        xx = np.linspace(0.0, 1.0, width, endpoint=False, dtype=np.float32)[None, :]
        yy = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None]

        # Sturdy end posts extending to bottom + top/bottom tubular frame rails
        is_post = (xx < 0.030) | (xx > 0.970) | (np.abs(xx - 0.50) < 0.018)
        is_rail = ((yy >= 0.08) & (yy <= 0.16)) | ((yy >= 0.78) & (yy <= 0.85))
        # Classic Russian apartment-yard diagonal diamond/X tubular lattice inside each 1 m bay
        bx = (xx * 2.0) - np.floor(xx * 2.0)
        by = (yy - 0.12) / 0.70
        in_bay = (yy >= 0.12) & (yy <= 0.82)
        diag1 = np.abs(by - bx) < 0.095
        diag2 = np.abs(by - (1.0 - bx)) < 0.095
        mid_v = np.abs(bx - 0.50) < 0.032
        solid = is_post | is_rail | (in_bay & (diag1 | diag2 | mid_v))

        alb = np.zeros((bh, width, 3), dtype=np.float32)
        # Authentic Russian municipal dark green-grey painted steel (ЖКХ palette)
        alb[..., 0] = 56.0 + grit * 9.0
        alb[..., 1] = 84.0 + grit * 10.0
        alb[..., 2] = 66.0 + grit * 9.0
        h_arr = np.where(is_post, 0.92, np.where(solid, 0.80, 0.45)).astype(np.float32)
        r_arr = np.full((bh, width), 0.52, dtype=np.float32) + grit * 0.08
        m_arr = np.full((bh, width), 0.35, dtype=np.float32)
        op_arr = np.where(solid, 255, 0).astype(np.uint8)
        return _clamp_u8(alb), h_arr, r_arr, m_arr, op_arr

    def _hedge_band(bh: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
        """Dense clipped Russian urban privet hedge with organic top cutout."""
        rng = _seeded_rng(seed_key)
        leaf_big = _periodic_fbm(bh, width, ((6, 16, 0.5), (16, 48, 0.5)), rng)
        leaf_fine = _periodic_fbm(bh, width, ((24, 64, 0.55), (48, 128, 0.45)), rng)
        yy = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None]
        top_edge = 0.07 + 0.05 * np.clip(leaf_big[0:1, :] + 0.5, 0.0, 1.0)
        solid = yy >= top_edge

        shade = 0.72 + 0.28 * (1.0 - yy * 0.55)
        r = (58.0 + leaf_big * 14.0 + leaf_fine * 12.0) * shade
        g = (84.0 + leaf_big * 18.0 + leaf_fine * 15.0) * shade
        b = (50.0 + leaf_big * 10.0 + leaf_fine * 9.0) * shade
        alb = np.stack((r, g, b), axis=-1)
        h_arr = 0.55 + leaf_big * 0.22 + leaf_fine * 0.18
        r_arr = np.full((bh, width), 0.86, dtype=np.float32) + leaf_fine * 0.06
        m_arr = np.zeros((bh, width), dtype=np.float32)
        op_arr = np.where(solid, 255, 0).astype(np.uint8)
        return _clamp_u8(alb), h_arr, r_arr, m_arr, op_arr

    def _wood_solid_band(bh: int) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
        rng_ws = _seeded_rng("fence_wood_solid")
        ws_xx = np.linspace(0.0, 14.0, width, endpoint=False, dtype=np.float32)[None, :]
        ws_idx = np.floor(ws_xx).astype(np.int32)
        ws_fx = ws_xx - ws_idx
        ws_gap = np.clip(np.minimum(ws_fx, 1.0 - ws_fx) / 0.05, 0.0, 1.0)
        ws_grain = _periodic_fbm(bh, width, ((4, 32, 0.5), (12, 96, 0.5)), rng_ws)
        ws_var = rng_ws.uniform(-10.0, 10.0, size=(14,)).astype(np.float32)[ws_idx % 14]
        ws_shade = 0.58 + 0.42 * ws_gap
        ws_alb = _clamp_u8(
            np.stack(
                (
                    (118.0 + ws_var + ws_grain * 10.0) * ws_shade,
                    (100.0 + ws_var * 0.9 + ws_grain * 9.0) * ws_shade,
                    (82.0 + ws_var * 0.8 + ws_grain * 8.0) * ws_shade,
                ),
                axis=-1,
            )
        )
        ws_h = ws_gap * 0.80 + ws_grain * 0.10
        ws_r = np.full((bh, width), 0.86, dtype=np.float32)
        ws_m = np.zeros((bh, width), dtype=np.float32)
        ws_op = np.full((bh, width), 255, dtype=np.uint8)
        return ws_alb, ws_h, ws_r, ws_m, ws_op

    band_builders = (
        lambda bh: _picket_band(bh, "fence_wood_picket", (128.0, 110.0, 90.0), (104.0, 88.0, 72.0)),
        lambda bh: _picket_band(bh, "fence_wood_picket_painted", (108.0, 122.0, 104.0), (96.0, 106.0, 92.0)),
        _wood_solid_band,
        lambda bh: _profnastil_band(bh, "fence_profnastil_green", (60.0, 82.0, 63.0), 0.22, 0.50),
        lambda bh: _profnastil_band(bh, "fence_profnastil_red", (104.0, 58.0, 52.0), 0.22, 0.50),
        lambda bh: _profnastil_band(bh, "fence_profnastil_galv", (126.0, 130.0, 134.0), 0.78, 0.42),
        lambda bh: _po2_concrete_band(bh, "fence_concrete_po2"),
        lambda bh: _gate_band(bh, "fence_gate_wood_metal"),
        lambda bh: _wrought_picket_band(bh, "fence_wrought_picket"),
        lambda bh: _yard_railing_band(bh, "fence_yard_railing"),
        lambda bh: _hedge_band(bh, "fence_hedge"),
    )

    for idx, fn in enumerate(band_builders):
        y0 = (idx * height_px) // n_bands
        y1 = ((idx + 1) * height_px) // n_bands
        bh_dst = y1 - y0
        inner_bh = max(4, bh_dst - 2 * gutter)
        b_alb, b_h, b_r, b_m, b_op = fn(inner_bh)
        _place_band_into_atlas(albedo, b_alb, y0, bh_dst, gutter)
        _place_band_into_atlas(height, b_h, y0, bh_dst, gutter)
        _place_band_into_atlas(rough, b_r, y0, bh_dst, gutter)
        _place_band_into_atlas(metal, b_m, y0, bh_dst, gutter)
        _place_band_into_atlas(opacity, b_op, y0, bh_dst, gutter)

    opacity = np.where(opacity >= 128, 255, 0).astype(np.uint8)
    normal = _height_to_normal(height, strength=2.3, wrap_x=True, wrap_y=False)
    return albedo, normal, _clamp_u8(np.clip(rough, 0.10, 0.98) * 255.0), _clamp_u8(np.clip(metal, 0.0, 1.0) * 255.0), opacity


# ---------------------------------------------------------------------------
# Orthodox Dome Metallic PBR & Night Window Emissive Atlas Generators
# ---------------------------------------------------------------------------


def _synth_dome_surface(
    size: int,
    *,
    seed_key: str,
    base_rgb: tuple[float, float, float],
    metallic_val: float,
    rough_base: float,
    gores: int = 16,
    stars: bool = False,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize standing-seam metallic PBR maps for Russian Orthodox onion domes."""
    rng = _seeded_rng(seed_key)
    xx = np.linspace(0.0, float(gores), size, endpoint=False, dtype=np.float32)[None, :]
    fx = xx - np.floor(xx)
    # Raised standing-seam ridge between curved metal gores
    seam_dist = np.minimum(fx, 1.0 - fx)
    seam_ridge = np.exp(-((seam_dist / 0.045) ** 2))
    weath = _periodic_fbm(size, size, ((3, 6, 0.55), (10, 18, 0.30), (24, 36, 0.15)), rng)
    hammer = _periodic_fbm(size, size, ((28, 28, 0.6), (64, 64, 0.4)), rng)
    yy = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]

    # Subtle crown sheen gradient & patina near drum collar
    collar_ao = 0.86 + 0.14 * np.clip((1.0 - yy) / 0.25, 0.0, 1.0)
    mod = (1.0 + weath * 0.08 + hammer * 0.03 - seam_ridge * 0.16) * collar_ao
    alb = np.stack(
        (
            base_rgb[0] * mod,
            base_rgb[1] * mod,
            base_rgb[2] * mod,
        ),
        axis=-1,
    )
    metal = np.full((size, size), metallic_val, dtype=np.float32) - np.clip(weath, 0.0, 1.0) * 0.08
    rough = np.full((size, size), rough_base, dtype=np.float32) + weath * 0.07 + seam_ridge * 0.12

    if stars:
        # Muted painted gold stars on deep cobalt Orthodox domes (e.g. Epiphany / Trinity style)
        sy = (np.linspace(0.0, 6.0, size, endpoint=False, dtype=np.float32)[:, None])
        sx = (np.linspace(0.0, 8.0, size, endpoint=False, dtype=np.float32)[None, :])
        row_i = np.floor(sy).astype(np.int32)
        lx = ((sx + 0.5 * (row_i % 2)) - np.floor(sx + 0.5 * (row_i % 2))) - 0.5
        ly = (sy - row_i) - 0.5
        r_d = np.hypot(lx, ly)
        # 4-point star diamond shape
        star_m = ((np.abs(lx) + np.abs(ly) * 0.45) < 0.075) & (np.abs(ly) < 0.10)
        star_m |= ((np.abs(ly) + np.abs(lx) * 0.45) < 0.075) & (np.abs(lx) < 0.10)
        star_m |= r_d < 0.035
        star_m &= (yy > 0.12) & (yy < 0.88)
        alb[star_m] = (206.0, 178.0, 98.0)
        metal[star_m] = 0.90
        rough[star_m] = 0.24

    height = 0.55 + seam_ridge * 0.40 + hammer * 0.06 + weath * 0.04
    normal = _height_to_normal(height, strength=2.1)
    return (
        _clamp_u8(alb),
        normal,
        _clamp_u8(np.clip(rough, 0.16, 0.92) * 255.0),
        _clamp_u8(np.clip(metal, 0.0, 1.0) * 255.0),
    )


#: Warm-dominant Russian apartment & commercial night lighting tint palette (RGB 0..255).
#: Ordered with warm tungsten/amber entries repeated so cool TV glow appears only occasionally.
_NIGHT_WINDOW_PALETTE: tuple[tuple[float, float, float], ...] = (
    (255.0, 186.0, 102.0),  # 2500K warm amber living room lamp
    (255.0, 200.0, 122.0),  # 2700K warm incandescent
    (255.0, 212.0, 146.0),  # 3000K cozy warm LED
    (255.0, 174.0, 88.0),   # 2300K dim amber bedside lamp
    (248.0, 224.0, 178.0),  # 3300K soft warm cream
    (255.0, 196.0, 118.0),  # 2700K warm incandescent (weighted)
    (176.0, 214.0, 255.0),  # occasional cool blue-white TV / kitchen glow
)


def _sample_window_intensity(rng: np.random.Generator, *, storefront: bool) -> float:
    """Sample realistic per-pane brightness: dim cozy, warm tungsten, or modest bright.

    Capped well below 1.0 so BeamNG 0.41 HDR tonemapping never clips lit windows to
    blinding solid-white (#FFFFFF) sea-lantern rectangles.
    """
    if storefront:
        return float(rng.uniform(0.32, 0.56))
    roll = float(rng.random())
    if roll < 0.42:
        return float(rng.uniform(0.20, 0.38))  # dim cozy room
    if roll < 0.88:
        return float(rng.uniform(0.42, 0.66))  # warm tungsten living room
    return float(rng.uniform(0.72, 0.84))      # rare brighter room


def _render_emissive_window_mask(
    size: int,
    *,
    height_px: int | None = None,
    panes_x: int = 2,
    has_transom: bool = False,
    arched: bool = False,
    storefront: bool = False,
    rng: np.random.Generator,
    lit_prob: float = 0.42,
    palette: Sequence[tuple[float, float, float]] = _NIGHT_WINDOW_PALETTE,
    is_nalichnik: bool = False,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Return ``(emissive_rgb, opacity_u8)`` lighting ONLY interior glass panes (frames/walls strictly 0)."""
    w = size
    h = size if height_px is None else height_px
    em = np.zeros((h, w, 3), dtype=np.float32)
    op = np.zeros((h, w), dtype=np.float32)

    pad_x = max(2, int(w * (0.04 if storefront else 0.07)))
    pad_top = max(2, int(h * (0.08 if storefront else 0.08)))
    pad_bot = max(2, int(h * (0.06 if storefront else 0.12)))
    ox0, oy0, ox1, oy1 = pad_x, pad_top, w - pad_x, h - pad_bot
    fw_x = max(1, min(max(3, int(w * 0.05)), max(1, (ox1 - ox0) // 6)))
    fw_y = max(1, min(max(2, int(h * 0.05)), max(1, (oy1 - oy0) // 6)))
    ix0, iy0, ix1, iy1 = ox0 + fw_x, oy0 + fw_y, ox1 - fw_x, oy1 - fw_y
    if ix1 <= ix0 or iy1 <= iy0:
        return _clamp_u8(em), _clamp_u8(op)

    span_w = ix1 - ix0
    mw_x = max(2, int(w * 0.032))
    mw_y = max(1, int(h * 0.032))
    # Subtle room depth, curtain/blind silhouettes & brightness variation inside lit panes
    for k in range(panes_x):
        px0 = ix0 + (span_w * k) // panes_x + (mw_x // 2 + 1 if k > 0 else 0)
        px1 = ix0 + (span_w * (k + 1)) // panes_x - (mw_x // 2 if k < panes_x - 1 else 0)
        if px1 <= px0:
            continue
        if float(rng.random()) > lit_prob:
            continue
        col = palette[int(rng.integers(0, len(palette)))]
        intensity = _sample_window_intensity(rng, storefront=storefront)
        pw = px1 - px0
        ph = iy1 - iy0
        yy = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, pw, dtype=np.float32)[None, :]
        # Soft interior falloff near sash edges so panes never look like flat glowing stickers
        edge_x = 0.68 + 0.32 * np.sin(xx * math.pi)
        vert_grad = 0.72 + 0.28 * np.clip(1.0 - np.abs(yy - 0.42) * 1.35, 0.0, 1.0)
        shade_mod = edge_x * vert_grad

        if not storefront:
            style_roll = int(rng.integers(0, 4))
            if style_roll == 0:
                # Side draped curtains silencing outer strips
                fold = 0.85 + 0.15 * np.sin(xx * math.pi * 6.0 + float(rng.uniform(0.0, 3.0)))
                side = float(rng.uniform(0.18, 0.30))
                curt_l = np.clip((side - xx) / 0.10, 0.0, 1.0)
                curt_r = np.clip((xx - (1.0 - side)) / 0.10, 0.0, 1.0)
                curtain = np.maximum(curt_l, curt_r)
                shade_mod = shade_mod * (1.0 - curtain * 0.78) * fold
            elif style_roll == 1:
                # Partial upper venetian blinds / roller shade
                blind_h = float(rng.uniform(0.24, 0.48))
                slats = 0.62 + 0.38 * (np.sin(yy * math.pi * 16.0) > 0.0).astype(np.float32)
                in_blind = (yy < blind_h).astype(np.float32)
                shade_mod = shade_mod * (1.0 - in_blind * (1.0 - 0.24 * slats))
            elif style_roll == 2:
                # Cozy lower silhouette / sheer curtain across bottom corner
                slope = float(rng.uniform(0.55, 0.78))
                sil = np.clip((yy - slope) / 0.12, 0.0, 1.0) * np.clip((0.85 - np.abs(xx - 0.5)), 0.3, 1.0)
                shade_mod = shade_mod * (1.0 - sil * 0.68)
            else:
                # Soft sheer tulle fold texture
                tulle = 0.74 + 0.26 * np.sin(xx * math.pi * 8.0 + float(rng.uniform(0.0, 2.5)))
                shade_mod = shade_mod * tulle
        else:
            # Storefront display shelf / awning shadow silhouette
            shelf = ((yy > 0.58) & (yy < 0.66)).astype(np.float32) * 0.48
            top_shadow = np.clip((0.20 - yy) / 0.20, 0.0, 1.0) * 0.35
            shade_mod = shade_mod * (1.0 - shelf) * (1.0 - top_shadow)

        shade = np.clip(shade_mod * intensity, 0.0, 1.0)
        em[iy0:iy1, px0:px1, 0] = col[0] * shade
        em[iy0:iy1, px0:px1, 1] = col[1] * shade
        em[iy0:iy1, px0:px1, 2] = col[2] * shade
        op[iy0:iy1, px0:px1] = np.clip(shade * 255.0, 0.0, 255.0)

    # Mask out horizontal transom bar, muntin bars & dark mullions so frames stay strictly 0
    if has_transom:
        ty = iy0 + int((iy1 - iy0) * 0.30)
        em[max(0, ty - mw_y // 2) : min(h, ty + mw_y // 2 + 1), ix0:ix1] = 0.0
        op[max(0, ty - mw_y // 2) : min(h, ty + mw_y // 2 + 1), ix0:ix1] = 0.0
    if arched:
        for row_frac in (0.25, 0.50, 0.75):
            hy = iy0 + int((iy1 - iy0) * row_frac)
            em[max(0, hy - mw_y // 2) : min(h, hy + max(1, mw_y // 2 + 1)), ix0:ix1] = 0.0
            op[max(0, hy - mw_y // 2) : min(h, hy + max(1, mw_y // 2 + 1)), ix0:ix1] = 0.0
    elif not storefront and (iy1 - iy0) >= 16:
        # Subtle cross muntin bar on residential casement panes
        mid_y = iy0 + int((iy1 - iy0) * 0.54)
        bar_h = max(1, mw_y // 2)
        em[max(0, mid_y - bar_h) : min(h, mid_y + 1), ix0:ix1] = 0.0
        op[max(0, mid_y - bar_h) : min(h, mid_y + 1), ix0:ix1] = 0.0

    return _clamp_u8(em), _clamp_u8(op)


def _synthesize_facade_emissive(
    atlas_size: int = DEFAULT_ATLAS_SIZE,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize deterministic night ``(emissive_rgb, opacity_u8)`` for ``bld_atlas_facade``.

    ONLY window glass panes glow (rows 0-1: apartment, stairwell, industrial/church
    arched windows, carved nalichniki, shop storefronts). Doors, garages, balconies,
    trims, and sign headers stay strictly black (0, 0, 0).
    """
    em = np.zeros((atlas_size, atlas_size, 3), dtype=np.uint8)
    op = np.zeros((atlas_size, atlas_size), dtype=np.uint8)
    cell = atlas_size // 4
    gutter = max(1, (ATLAS_GUTTER_PX * atlas_size) // DEFAULT_ATLAS_SIZE)
    inner = cell - 2 * gutter

    specs = (
        # (col, row, seed, panes_x, transom, arched, storefront, is_nal, lit_prob, palette)
        (0, 0, "em_win_apt_white", 2, False, False, False, False, 0.42, _NIGHT_WINDOW_PALETTE),
        (1, 0, "em_win_apt_wood", 3, True, False, False, False, 0.40, _NIGHT_WINDOW_PALETTE),
        (2, 0, "em_win_stairwell", 2, True, False, False, False, 0.58, ((255.0, 210.0, 144.0), (220.0, 232.0, 245.0))),
        (3, 0, "em_win_ind_arch", 3, False, True, False, False, 0.42, ((190.0, 220.0, 255.0), (255.0, 198.0, 118.0))),
        (0, 1, "em_win_nal_white", 2, True, False, False, True, 0.44, _NIGHT_WINDOW_PALETTE[:5]),
        (1, 1, "em_win_nal_blue", 2, True, False, False, True, 0.42, _NIGHT_WINDOW_PALETTE[:5]),
        (2, 1, "em_win_nal_wood", 2, True, False, False, True, 0.38, _NIGHT_WINDOW_PALETTE[:5]),
        (3, 1, "em_win_storefront", 3, False, False, True, False, 0.48, ((235.0, 190.0, 132.0), (218.0, 198.0, 168.0))),
    )
    for col, row, skey, px, trans, arch, sf, is_nal, lp, pal in specs:
        t_em, t_op = _render_emissive_window_mask(
            inner,
            panes_x=px,
            has_transom=trans,
            arched=arch,
            storefront=sf,
            rng=_seeded_rng(skey),
            lit_prob=lp,
            palette=pal,
            is_nalichnik=is_nal,
        )
        _pad_cell_into_atlas(em, t_em, col, row, cell, gutter)
        _pad_cell_into_atlas(op, t_op, col, row, cell, gutter)

    return em, op


def _synthesize_strips_emissive(
    atlas_size: int = DEFAULT_ATLAS_SIZE,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize deterministic night ``(emissive_rgb, opacity_u8)`` for ``bld_atlas_strips``.

    Keeps ~55-60% of apartment panes naturally dark across the 4 window bays of each
    strip and varies dim cozy, warm tungsten, rare bright, and occasional cool TV glow
    with curtain/blind/mullion silhouettes. All walls, panel seams, cornices, and
    pilasters remain strictly (0, 0, 0) black.
    """
    em = np.zeros((atlas_size, atlas_size, 3), dtype=np.uint8)
    op = np.zeros((atlas_size, atlas_size), dtype=np.uint8)
    n_strips = 16
    gutter = max(1, (2 * atlas_size) // DEFAULT_ATLAS_SIZE)
    base_band_h = atlas_size // n_strips
    work_bh = max(64, base_band_h - 2 * gutter)
    work_w = max(512, atlas_size)
    bay_w = work_w // 4

    strip_win_kinds = (
        ("strip_khrushchevka_brick", "apt_wood", 0.44),
        ("strip_khrushchevka_silicate", "apt_pvc", 0.40),
        ("strip_stalinka_ochre", "apt_wood", 0.46),
        ("strip_brezhnevka_panel", "apt_pvc", 0.38),
        ("strip_brezhnevka_cream", "apt_pvc", 0.42),
        ("strip_plaster_sage", "apt_pvc", 0.40),
        ("strip_plaster_terracotta", "apt_wood", 0.44),
        ("strip_industrial_brick", "industrial", 0.42),
        ("strip_civic_plaster", "apt_pvc", 0.38),
        ("strip_commercial_shop", "storefront", 0.55),
        ("strip_commercial_shop_brick", "storefront", 0.55),
        ("strip_izba_wood_white", "nalichnik", 0.44),
        ("strip_izba_painted_sage", "nalichnik", 0.42),
        ("strip_izba_painted_blue", "nalichnik", 0.40),
        ("strip_izba_painted_ochre", "nalichnik", 0.46),
        ("strip_izba_brick_cottage", "apt_wood", 0.42),
    )

    for idx, (sname, win_kind, lit_prob) in enumerate(strip_win_kinds):
        band_em = np.zeros((work_bh, work_w, 3), dtype=np.uint8)
        band_op = np.zeros((work_bh, work_w), dtype=np.uint8)
        is_sf = win_kind == "storefront"
        is_ind = win_kind == "industrial"
        is_nal = win_kind == "nalichnik"
        win_w, win_h, wy0 = _strip_window_dims(work_w, work_bh, win_kind)

        any_lit = False
        for bay in range(4):
            wx0 = bay * bay_w + (bay_w - win_w) // 2
            rng = _seeded_rng(f"em_{sname}_bay{bay}")
            if is_sf:
                pal = ((235.0, 190.0, 132.0), (218.0, 198.0, 168.0))
                w_em, w_op = _render_emissive_window_mask(
                    win_w, height_px=win_h, panes_x=3, storefront=True, rng=rng, lit_prob=lit_prob, palette=pal
                )
            elif is_ind:
                pal = ((190.0, 220.0, 255.0), (255.0, 198.0, 118.0))
                w_em, w_op = _render_emissive_window_mask(
                    win_w, height_px=win_h, panes_x=3, arched=True, rng=rng, lit_prob=lit_prob, palette=pal
                )
            elif is_nal:
                w_em, w_op = _render_emissive_window_mask(
                    win_w, height_px=win_h, panes_x=2, has_transom=True, is_nalichnik=True, rng=rng, lit_prob=lit_prob,
                    palette=_NIGHT_WINDOW_PALETTE[:5],
                )
            else:
                w_em, w_op = _render_emissive_window_mask(
                    win_w,
                    height_px=win_h,
                    panes_x=(3 if win_kind == "apt_wood" else 2),
                    has_transom=(win_kind == "apt_wood"),
                    rng=rng,
                    lit_prob=lit_prob,
                    palette=_NIGHT_WINDOW_PALETTE,
                )
            if int(np.max(w_op)) > 0:
                any_lit = True
            band_em[wy0 : wy0 + win_h, wx0 : wx0 + win_w] = w_em
            band_op[wy0 : wy0 + win_h, wx0 : wx0 + win_w] = w_op

        # Guarantee at least 1 lit window pane per strip so no typology reads as 100% dead
        if not any_lit:
            bay = idx % 4
            wx0 = bay * bay_w + (bay_w - win_w) // 2
            rng = _seeded_rng(f"em_{sname}_fallback_bay{bay}")
            w_em, w_op = _render_emissive_window_mask(
                win_w,
                height_px=win_h,
                panes_x=(3 if win_kind in {"storefront", "industrial", "apt_wood"} else 2),
                has_transom=(win_kind in {"apt_wood", "nalichnik"}),
                arched=is_ind,
                storefront=is_sf,
                is_nalichnik=is_nal,
                rng=rng,
                lit_prob=0.80,
                palette=_NIGHT_WINDOW_PALETTE[:5],
            )
            band_em[wy0 : wy0 + win_h, wx0 : wx0 + win_w] = w_em
            band_op[wy0 : wy0 + win_h, wx0 : wx0 + win_w] = w_op

        y0 = (idx * atlas_size) // n_strips
        y1 = ((idx + 1) * atlas_size) // n_strips
        bh_dst = y1 - y0
        _place_band_into_atlas(em, band_em, y0, bh_dst, gutter)
        _place_band_into_atlas(op, band_op, y0, bh_dst, gutter)

    return em, op


# ---------------------------------------------------------------------------
# Dedicated High-Res Reflective Glass Interiors, Address Plaques & Modern Shop Signs
# ---------------------------------------------------------------------------

#: Default 16 modern 2020s Russian retail fascia signboards (generic, authentic, non-neon).
DEFAULT_SHOP_SIGNS_V2: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]], ...] = (
    ("АПТЕКА", (22.0, 74.0, 56.0), (228.0, 232.0, 226.0), (96.0, 186.0, 118.0)),
    ("ПРОДУКТЫ", (128.0, 40.0, 38.0), (232.0, 228.0, 218.0), (206.0, 166.0, 92.0)),
    ("КОФЕЙНЯ", (46.0, 38.0, 34.0), (226.0, 214.0, 194.0), (178.0, 128.0, 78.0)),
    ("ПЕКАРНЯ", (96.0, 62.0, 38.0), (234.0, 224.0, 204.0), (198.0, 152.0, 86.0)),
    ("ОПТИКА", (32.0, 54.0, 82.0), (226.0, 232.0, 236.0), (120.0, 168.0, 202.0)),
    ("ЦВЕТЫ", (38.0, 66.0, 50.0), (232.0, 224.0, 212.0), (198.0, 128.0, 134.0)),
    ("ПУНКТ ВЫДАЧИ", (58.0, 44.0, 88.0), (232.0, 230.0, 238.0), (172.0, 132.0, 206.0)),
    ("ПАРИКМАХЕРСКАЯ", (44.0, 48.0, 54.0), (228.0, 226.0, 220.0), (186.0, 158.0, 102.0)),
    ("ЮВЕЛИРНЫЙ", (74.0, 28.0, 36.0), (232.0, 216.0, 178.0), (196.0, 162.0, 96.0)),
    ("КНИГИ", (42.0, 62.0, 68.0), (230.0, 224.0, 210.0), (188.0, 134.0, 84.0)),
    ("КАФЕ", (58.0, 42.0, 36.0), (232.0, 222.0, 204.0), (196.0, 140.0, 82.0)),
    ("ОДЕЖДА", (50.0, 52.0, 58.0), (226.0, 226.0, 224.0), (164.0, 166.0, 172.0)),
    ("ХОЗТОВАРЫ", (48.0, 64.0, 84.0), (228.0, 228.0, 222.0), (188.0, 156.0, 88.0)),
    ("БАНК", (26.0, 60.0, 48.0), (228.0, 232.0, 226.0), (182.0, 166.0, 96.0)),
    ("ПОЧТА", (28.0, 56.0, 104.0), (232.0, 234.0, 238.0), (188.0, 198.0, 214.0)),
    ("АТЕЛЬЕ", (68.0, 46.0, 56.0), (230.0, 224.0, 216.0), (186.0, 148.0, 118.0)),
)

#: Default authentic Central Russian address plaques (fallback when OSM addr:* absent).
DEFAULT_ADDRESS_PLAQUES: tuple[tuple[str, str], ...] = (
    ("ПР. ШЕРЕМЕТЕВСКИЙ", "1"),
    ("ПР. ШЕРЕМЕТЕВСКИЙ", "3"),
    ("ПР. ШЕРЕМЕТЕВСКИЙ", "5"),
    ("ПР. ШЕРЕМЕТЕВСКИЙ", "7"),
    ("ПР. ШЕРЕМЕТЕВСКИЙ", "8"),
    ("ПР. ШЕРЕМЕТЕВСКИЙ", "11"),
    ("УЛ. СОВЕТСКАЯ", "6"),
    ("УЛ. СОВЕТСКАЯ", "9"),
    ("УЛ. СОВЕТСКАЯ", "10"),
    ("УЛ. СОВЕТСКАЯ", "14"),
    ("УЛ. СОВЕТСКАЯ", "22"),
    ("УЛ. 10 АВГУСТА", "18"),
    ("УЛ. 10 АВГУСТА", "20А"),
    ("УЛ. 10 АВГУСТА", "29"),
    ("УЛ. ПУШКИНА", "20"),
    ("ПР. ЛЕНИНА", "18"),
)

#: Which of the 16 cells in ``bld_glass_interiors`` are softly lit at night (4x4 grid).
#: Residential rows 0-2: 3 of 12 lit = 25%! Storefront row 3: 3 of 4 lit.
GLASS_INTERIOR_LIT_CELLS: frozenset[int] = frozenset({1, 6, 10, 12, 13, 15})
#: First 12 cells are residential apartments; last 4 cells (12..15) are ground-floor storefronts.
GLASS_RESIDENTIAL_CELL_COUNT: int = 12
GLASS_STOREFRONT_CELL_INDICES: tuple[int, ...] = (12, 13, 14, 15)


def glass_interior_uv_rect(cell_idx: int) -> tuple[float, float, float, float]:
    """Return ``(u0, v0, u1, v1)`` (OpenGL bottom-origin V) for cell ``0..15`` in ``bld_glass_interiors``."""
    idx = int(cell_idx) % 16
    col = idx % 4
    row_top = idx // 4  # 0 = top row
    pad = 0.012
    u0 = col * 0.25 + pad
    u1 = (col + 1) * 0.25 - pad
    v1 = 1.0 - row_top * 0.25 - pad
    v0 = 1.0 - (row_top + 1) * 0.25 + pad
    return (u0, v0, u1, v1)


def plaque_atlas_uv_rect(cell_idx: int) -> tuple[float, float, float, float]:
    """Return ``(u0, v0, u1, v1)`` (OpenGL bottom-origin V) for plaque ``0..15`` in ``bld_plaque_atlas``."""
    idx = int(cell_idx) % 16
    col = idx % 2
    row_top = idx // 2  # 2 cols x 8 rows for wide enamel street plaques
    pad_u, pad_v = 0.008, 0.006
    u0 = col * 0.5 + pad_u
    u1 = (col + 1) * 0.5 - pad_u
    v1 = 1.0 - row_top * 0.125 - pad_v
    v0 = 1.0 - (row_top + 1) * 0.125 + pad_v
    return (u0, v0, u1, v1)


def shop_sign_v2_uv_rect(cell_idx: int) -> tuple[float, float, float, float]:
    """Return ``(u0, v0, u1, v1)`` (OpenGL bottom-origin V) for sign ``0..15`` in ``bld_shop_signs_v2``."""
    idx = int(cell_idx) % 16
    col = idx % 2
    row_top = idx // 2  # 2 cols x 8 rows for wide crisp retail fascia signs
    pad_u, pad_v = 0.006, 0.006
    u0 = col * 0.5 + pad_u
    u1 = (col + 1) * 0.5 - pad_u
    v1 = 1.0 - row_top * 0.125 - pad_v
    v0 = 1.0 - (row_top + 1) * 0.125 + pad_v
    return (u0, v0, u1, v1)


def _synthesize_glass_interiors_atlas(
    size: int = 1024,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize reflective architectural glass + 16 varied room/curtain/storefront interiors.

    Returns ``(albedo, normal, roughness, metallic, emissive)`` at ``size x size``:
    - Low roughness (0.05-0.11) + subtle metallic/Fresnel sheen (0.14-0.22) + dynamicCubemap
      produce crisp sky-reflective dark-tinted glass by day!
    - 12 residential apartment cells with distinct dark interiors, draped curtains, venetian
      blinds, sheer tulle, and occasional warm room silhouettes. ONLY 3 of 12 (25%) emit soft
      warm tungsten glow at night (max RGB ~148/255, zero blinding #FFFFFF!).
    - 4 ground-floor retail storefront cells with dark interior depth, display shelves, and
      soft warm commercial glow at night (3 of 4 lit, max RGB ~135/255).
    """
    albedo = np.zeros((size, size, 3), dtype=np.uint8)
    height = np.full((size, size), 0.50, dtype=np.float32)
    rough = np.full((size, size), 0.075, dtype=np.float32)
    metal = np.full((size, size), 0.16, dtype=np.float32)
    emissive = np.zeros((size, size, 3), dtype=np.uint8)

    cell = size // 4
    yy = np.linspace(0.0, 1.0, cell, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, cell, dtype=np.float32)[None, :]

    res_styles = (
        ("dark", (10.0, 13.0, 17.0), (20.0, 24.0, 30.0)),           # 0 dark deep room
        ("lit_curtain", (54.0, 42.0, 30.0), (102.0, 82.0, 56.0)),   # 1 warm draped curtains (LIT)
        ("blinds", (18.0, 21.0, 25.0), (54.0, 56.0, 58.0)),         # 2 dark half-lowered blinds
        ("dark_sheer", (16.0, 19.0, 23.0), (48.0, 50.0, 52.0)),     # 3 muted unlit sheer tulle
        ("dark_room", (9.0, 12.0, 16.0), (26.0, 26.0, 28.0)),       # 4 deep dark interior
        ("curtain_cool", (14.0, 18.0, 23.0), (44.0, 50.0, 56.0)),   # 5 dark slate curtains
        ("lit_blinds", (48.0, 38.0, 28.0), (96.0, 78.0, 54.0)),     # 6 warm behind half-blinds (LIT)
        ("curtain_warm", (18.0, 16.0, 16.0), (52.0, 44.0, 38.0)),   # 7 dark warm drapes
        ("dark_deep", (8.0, 10.0, 14.0), (18.0, 22.0, 28.0)),       # 8 pure deep reflective glass
        ("balcony_door", (12.0, 15.0, 19.0), (46.0, 46.0, 44.0)),   # 9 dark glass + subtle drape
        ("lit_cozy", (46.0, 36.0, 26.0), (92.0, 68.0, 42.0)),       # 10 cozy dim amber lamp (LIT)
        ("blinds_full", (20.0, 23.0, 27.0), (58.0, 58.0, 56.0)),    # 11 muted dark room blinds
        ("shop_warm", (12.0, 14.0, 16.0), (52.0, 42.0, 30.0)),      # 12 deep dark retail glass (LIT)
        ("shop_cafe", (10.0, 12.0, 14.0), (48.0, 36.0, 26.0)),      # 13 dark cafe plate glass (LIT)
        ("shop_dark", (7.0, 10.0, 13.0), (22.0, 24.0, 28.0)),       # 14 closed dark storefront
        ("shop_bright", (14.0, 16.0, 18.0), (62.0, 52.0, 38.0)),    # 15 deep retail display (LIT)
    )

    for idx, (style, dark_rgb, acc_rgb) in enumerate(res_styles):
        col = idx % 4
        row = idx // 4
        rng = _seeded_rng(f"glass_int_{idx}_{style}")
        noise = _periodic_fbm(cell, cell, ((3, 3, 0.55), (8, 8, 0.45)), rng)
        is_shop = idx >= GLASS_RESIDENTIAL_CELL_COUNT
        is_lit = idx in GLASS_INTERIOR_LIT_CELLS

        # Subtle upper-sky Fresnel tint & recessed reveal darkening near perimeter edges
        sky_grad = np.clip(1.0 - yy * 0.80, 0.0, 1.0)
        edge_ao = np.clip(np.minimum(np.minimum(xx, 1.0 - xx), np.minimum(yy, 1.0 - yy)) / 0.16, 0.0, 1.0)
        ao = 0.48 + 0.52 * edge_ao

        c_alb = np.zeros((cell, cell, 3), dtype=np.float32)
        for ch in range(3):
            c_alb[..., ch] = dark_rgb[ch] + noise * 4.5
        # Subtle cool blue-grey sky sheen on upper glass ONLY (keeps glass deep & dark, never frosted milky!)
        c_alb[..., 0] += sky_grad * 5.0
        c_alb[..., 1] += sky_grad * 8.0
        c_alb[..., 2] += sky_grad * 12.0

        c_em = np.zeros((cell, cell, 3), dtype=np.float32)
        c_r = np.full((cell, cell), 0.052 + rng.uniform(-0.006, 0.008), dtype=np.float32) + noise * 0.008
        c_m = np.full((cell, cell), 0.08 if not is_shop else 0.06, dtype=np.float32)

        if not is_shop:
            # Subtle interior room depth features (muted curtains/blinds behind glossy dark glass)
            if "curtain" in style:
                side_w = float(rng.uniform(0.18, 0.28))
                fold = 0.72 + 0.28 * np.sin(xx * math.pi * 10.0 + float(rng.uniform(0.0, 3.0)))
                mask_l = np.clip((side_w - xx) / 0.07, 0.0, 1.0)
                mask_r = np.clip((xx - (1.0 - side_w)) / 0.07, 0.0, 1.0)
                curt = np.maximum(mask_l, mask_r) * fold * 0.72
                for ch in range(3):
                    c_alb[..., ch] = c_alb[..., ch] * (1.0 - curt) + acc_rgb[ch] * curt
                c_r = c_r + curt * 0.06
            elif "blinds" in style:
                b_frac = 0.78 if style == "blinds_full" else float(rng.uniform(0.28, 0.48))
                slats = 0.45 + 0.55 * np.clip(np.sin(yy * math.pi * 24.0), 0.0, 1.0)
                bm = (yy < b_frac).astype(np.float32) * slats * 0.45
                for ch in range(3):
                    c_alb[..., ch] = c_alb[..., ch] * (1.0 - bm) + acc_rgb[ch] * bm
                c_r = c_r + bm * 0.06
            elif "sheer" in style or "balcony" in style:
                sheer = (0.42 + 0.32 * np.sin(xx * math.pi * 12.0)) * 0.34
                for ch in range(3):
                    c_alb[..., ch] = c_alb[..., ch] * (1.0 - sheer) + acc_rgb[ch] * sheer
                c_r = c_r + sheer * 0.05
            # Deep interior floor/ceiling shadow band
            room_band = np.clip((yy - 0.52) / 0.30, 0.0, 1.0) * 0.28
            c_alb *= (1.0 - room_band)[..., None]

            if is_lit:
                # Soft warm tungsten glow ONLY on 3/12 residential cells (max ~152/255, zero #FFFFFF!)
                falloff = (0.60 + 0.40 * np.sin(xx * math.pi)) * (0.68 + 0.32 * np.clip(1.0 - np.abs(yy - 0.46) * 1.4, 0.0, 1.0))
                if style == "lit_curtain":
                    side = 0.24
                    curt = np.maximum(np.clip((side - xx) / 0.08, 0.0, 1.0), np.clip((xx - (1.0 - side)) / 0.08, 0.0, 1.0))
                    falloff = falloff * (1.0 - curt * 0.72)
                    em_col = (152.0, 114.0, 66.0)
                elif style == "lit_blinds":
                    slats = 0.35 + 0.65 * (np.sin(yy * math.pi * 24.0) > 0.0).astype(np.float32)
                    falloff = falloff * np.where(yy < 0.45, 0.45 * slats, 1.0)
                    em_col = (146.0, 112.0, 68.0)
                else:
                    em_col = (138.0, 94.0, 52.0)
                for ch in range(3):
                    c_em[..., ch] = em_col[ch] * falloff * edge_ao
        else:
            # Ground-floor retail display plate glass: deep dark reflective glass with subtle organic
            # interior depth (ZERO repetitive horizontal dashed white shelf bars!).
            top_shadow = np.clip((yy - 0.02) / 0.26, 0.0, 1.0)
            bot_fade = np.clip((1.0 - yy) / 0.28, 0.25, 1.0)
            depth_col = np.exp(-(((xx - float(rng.uniform(0.28, 0.72))) ** 2) / 0.08)) * (0.35 + 0.65 * top_shadow)
            pendant_x1 = float(rng.uniform(0.22, 0.36))
            pendant_x2 = float(rng.uniform(0.64, 0.78))
            pendant = (
                np.exp(-(((xx - pendant_x1) ** 2 + (yy - 0.26) ** 2) / 0.014))
                + np.exp(-(((xx - pendant_x2) ** 2 + (yy - 0.26) ** 2) / 0.014))
            )
            # Subtle vertical warm back-wall wash far inside shop (no horizontal stripes!)
            back_wash = np.clip(depth_col * 0.42 + pendant * 0.48, 0.0, 1.0) * bot_fade
            for ch in range(3):
                c_alb[..., ch] = c_alb[..., ch] * (1.0 - 0.35 * back_wash) + acc_rgb[ch] * 0.38 * back_wash
            # Crisp subtle diagonal sky reflection band across plate glass
            diag = np.exp(-((((xx * 0.7 + yy * 0.5) - float(rng.uniform(0.32, 0.68))) ** 2) / 0.018)) * 0.14
            c_alb[..., 0] += diag * 18.0
            c_alb[..., 1] += diag * 24.0
            c_alb[..., 2] += diag * 32.0
            if is_lit:
                em_base = (138.0, 108.0, 70.0) if style != "shop_bright" else (144.0, 124.0, 92.0)
                shop_mask = np.clip((0.35 * top_shadow + 0.55 * back_wash + 0.35 * pendant) * bot_fade, 0.0, 1.0)
                for ch in range(3):
                    c_em[..., ch] = em_base[ch] * shop_mask * (0.70 + 0.30 * edge_ao)

        c_alb *= ao[..., None]
        x0, x1 = col * cell, (col + 1) * cell
        y0, y1 = row * cell, (row + 1) * cell
        albedo[y0:y1, x0:x1] = _clamp_u8(c_alb)
        rough[y0:y1, x0:x1] = np.clip(c_r, 0.045, 0.42)
        metal[y0:y1, x0:x1] = c_m
        emissive[y0:y1, x0:x1] = _clamp_u8(c_em)
        # Subtle waviness in large glass panes so reflections feel subtly realistic
        height[y0:y1, x0:x1] = 0.5 + noise * 0.012

    normal = _height_to_normal(height, strength=0.65, wrap_x=False, wrap_y=False)
    return albedo, normal, _clamp_u8(rough * 255.0), _clamp_u8(metal * 255.0), emissive


def _render_plaque_cell(
    width: int,
    height_px: int,
    street: str,
    number: str,
) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Render one crisp Russian blue/white enamel street address plaque."""
    from ivanovo2beam.roads._raster import Image, ImageDraw

    w = max(256, width)
    h = max(64, height_px)
    bg = (22, 62, 118)
    fg = (232, 234, 236)
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Crisp enamel white double border
    bw = max(3, h // 18)
    draw.rectangle((bw, bw, w - bw - 1, h - bw - 1), outline=fg, width=max(2, h // 24))
    # Subtle divider separating street name (left) and bold house number (right)
    div_x = int(w * 0.72)
    draw.line((div_x, bw + 4, div_x, h - bw - 4), fill=(168, 186, 212), width=max(1, h // 40))

    st_txt = (street or "УЛ. СОВЕТСКАЯ").strip().upper()
    if len(st_txt) > 22:
        st_txt = st_txt[:21] + "."
    num_txt = (number or "1").strip().upper()
    if len(num_txt) > 6:
        num_txt = num_txt[:6]

    max_sw = div_x - bw - 18
    f_sz = max(12, int(h * 0.34))
    s_font = _load_cyrillic_font(f_sz, bold=True)
    while f_sz > 10:
        bb = draw.textbbox((0, 0), st_txt, font=s_font)
        if (bb[2] - bb[0]) <= max_sw:
            break
        f_sz = max(10, int(f_sz * 0.86))
        s_font = _load_cyrillic_font(f_sz, bold=True)
    bb = draw.textbbox((0, 0), st_txt, font=s_font)
    st_x = bw + (div_x - bw - (bb[2] - bb[0])) * 0.5 - bb[0]
    st_y = h * 0.5 - (bb[3] - bb[1]) * 0.5 - bb[1]
    draw.text((st_x, st_y), st_txt, font=s_font, fill=fg)

    max_nw = w - div_x - bw - 14
    n_sz = max(16, int(h * 0.56))
    n_font = _load_cyrillic_font(n_sz, bold=True)
    while n_sz > 12:
        bb = draw.textbbox((0, 0), num_txt, font=n_font)
        if (bb[2] - bb[0]) <= max_nw:
            break
        n_sz = max(12, int(n_sz * 0.86))
        n_font = _load_cyrillic_font(n_sz, bold=True)
    bb = draw.textbbox((0, 0), num_txt, font=n_font)
    nx = div_x + (w - div_x - bw - (bb[2] - bb[0])) * 0.5 - bb[0]
    ny = h * 0.5 - (bb[3] - bb[1]) * 0.5 - bb[1]
    draw.text((nx, ny), num_txt, font=n_font, fill=fg)

    alb = np.asarray(img, dtype=np.uint8)
    h_arr = np.full((h, w), 0.72, dtype=np.float32)
    r_arr = np.full((h, w), 0.30, dtype=np.float32)
    m_arr = np.full((h, w), 0.25, dtype=np.float32)
    return alb, h_arr, r_arr, m_arr


def _synthesize_plaque_atlas(
    labels: Sequence[tuple[str, str]] = (),
    atlas_size: int = 1024,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize a 2x8 (16-slot) crisp blue/white Russian enamel address plaque atlas."""
    items = list(labels)[:16]
    while len(items) < 16:
        items.append(DEFAULT_ADDRESS_PLAQUES[len(items) % len(DEFAULT_ADDRESS_PLAQUES)])

    alb = np.zeros((atlas_size, atlas_size, 3), dtype=np.uint8)
    h_arr = np.full((atlas_size, atlas_size), 0.72, dtype=np.float32)
    r_arr = np.full((atlas_size, atlas_size), 0.32, dtype=np.float32)
    m_arr = np.full((atlas_size, atlas_size), 0.22, dtype=np.float32)
    cw = atlas_size // 2
    ch = atlas_size // 8
    for idx, (street, number) in enumerate(items[:16]):
        col = idx % 2
        row = idx // 2
        ta, th, tr, tm = _render_plaque_cell(cw, ch, street, number)
        if ta.shape[0] != ch or ta.shape[1] != cw:
            ta = _resize_bilinear(ta.astype(np.float32), ch, cw).astype(np.uint8)
            th = _resize_bilinear(th, ch, cw)
            tr = _resize_bilinear(tr, ch, cw)
            tm = _resize_bilinear(tm, ch, cw)
        x0, y0 = col * cw, row * ch
        alb[y0 : y0 + ch, x0 : x0 + cw] = ta
        h_arr[y0 : y0 + ch, x0 : x0 + cw] = th
        r_arr[y0 : y0 + ch, x0 : x0 + cw] = tr
        m_arr[y0 : y0 + ch, x0 : x0 + cw] = tm
    nm = _height_to_normal(h_arr, strength=1.2, wrap_x=False, wrap_y=False)
    return alb, nm, _clamp_u8(r_arr * 255.0), _clamp_u8(m_arr * 255.0)


def _synthesize_shop_signs_v2_atlas(
    custom_labels: Sequence[str] = (),
    atlas_size: int = 1024,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize a 2x8 (16-slot) modern 2020s Russian retail fascia signboard atlas.

    Uses real OSM ``name=*`` labels when provided (first slots) and fills remaining slots
    with authentic varied Russian retail signs (АПТЕКА, ПРОДУКТЫ, КОФЕЙНЯ, ПЕКАРНЯ, ...).
    """
    specs: list[tuple[str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []
    # Reserve first slots for unique sanitized OSM retail names (up to 6) with refined palettes
    custom_palettes = (
        ((34.0, 44.0, 56.0), (230.0, 226.0, 218.0), (192.0, 152.0, 92.0)),
        ((64.0, 34.0, 38.0), (232.0, 226.0, 214.0), (196.0, 148.0, 86.0)),
        ((28.0, 62.0, 52.0), (230.0, 230.0, 224.0), (112.0, 178.0, 126.0)),
        ((46.0, 40.0, 36.0), (232.0, 222.0, 206.0), (186.0, 136.0, 84.0)),
    )
    seen_labels: set[str] = set()
    for raw in custom_labels:
        clean = (raw or "").strip().upper()
        if not clean or len(clean) < 2 or len(clean) > 20 or clean in seen_labels:
            continue
        seen_labels.add(clean)
        bg, fg, acc = custom_palettes[(len(specs)) % len(custom_palettes)]
        specs.append((clean, bg, fg, acc))
        if len(specs) >= 6:
            break
    for item in DEFAULT_SHOP_SIGNS_V2:
        if len(specs) >= 16:
            break
        if item[0] in seen_labels:
            continue
        specs.append(item)
        seen_labels.add(item[0])
    while len(specs) < 16:
        specs.append(DEFAULT_SHOP_SIGNS_V2[len(specs) % len(DEFAULT_SHOP_SIGNS_V2)])

    alb = np.zeros((atlas_size, atlas_size, 3), dtype=np.uint8)
    h_arr = np.full((atlas_size, atlas_size), 0.78, dtype=np.float32)
    r_arr = np.full((atlas_size, atlas_size), 0.34, dtype=np.float32)
    m_arr = np.full((atlas_size, atlas_size), 0.08, dtype=np.float32)
    cw = atlas_size // 2
    ch = atlas_size // 8
    for idx, (label, bg_rgb, fg_rgb, acc_rgb) in enumerate(specs[:16]):
        col = idx % 2
        row = idx // 2
        sa, sh, sr, sm = _render_shop_sign_tile(
            cw, ch, seed_key=f"shop_v2_{idx}_{label}",
            label=label, bg_rgb=bg_rgb, fg_rgb=fg_rgb, accent_rgb=acc_rgb,
        )
        if sa.shape[0] != ch or sa.shape[1] != cw:
            sa = _resize_bilinear(sa.astype(np.float32), ch, cw).astype(np.uint8)
            sh = _resize_bilinear(sh, ch, cw)
            sr = _resize_bilinear(sr, ch, cw)
            sm = _resize_bilinear(sm, ch, cw)
        x0, y0 = col * cw, row * ch
        alb[y0 : y0 + ch, x0 : x0 + cw] = sa
        h_arr[y0 : y0 + ch, x0 : x0 + cw] = sh
        r_arr[y0 : y0 + ch, x0 : x0 + cw] = sr
        m_arr[y0 : y0 + ch, x0 : x0 + cw] = sm
    nm = _height_to_normal(h_arr, strength=2.2, wrap_x=False, wrap_y=False)
    return alb, nm, _clamp_u8(r_arr * 255.0), _clamp_u8(m_arr * 255.0)


def write_address_plaque_atlas(
    shapes_dir: Path,
    labels: Sequence[tuple[str, str]] = (),
    *,
    atlas_size: int = 1024,
) -> list[Path]:
    """Write ``t_bld_plaque_atlas_*.png`` populated with real OSM ``addr:*`` plaques."""
    shapes_dir = Path(shapes_dir)
    shapes_dir.mkdir(parents=True, exist_ok=True)
    p_alb, p_nm, p_r, p_m = _synthesize_plaque_atlas(labels, atlas_size=atlas_size)
    outs = [
        ("t_bld_plaque_atlas_b.color.png", p_alb),
        ("t_bld_plaque_atlas_nm.normal.png", p_nm),
        ("t_bld_plaque_atlas_r.data.png", p_r),
        ("t_bld_plaque_atlas_m.data.png", p_m),
    ]
    paths: list[Path] = []
    for name, arr in outs:
        p = shapes_dir / name
        p.write_bytes(_encode_png(arr))
        paths.append(p)
    return paths


def write_shop_signs_v2_atlas(
    shapes_dir: Path,
    custom_labels: Sequence[str] = (),
    *,
    atlas_size: int = 1024,
) -> list[Path]:
    """Write ``t_bld_shop_signs_v2_*.png`` populated with OSM ``name=*`` + modern retail defaults."""
    shapes_dir = Path(shapes_dir)
    shapes_dir.mkdir(parents=True, exist_ok=True)
    s_alb, s_nm, s_r, s_m = _synthesize_shop_signs_v2_atlas(custom_labels, atlas_size=atlas_size)
    outs = [
        ("t_bld_shop_signs_v2_b.color.png", s_alb),
        ("t_bld_shop_signs_v2_nm.normal.png", s_nm),
        ("t_bld_shop_signs_v2_r.data.png", s_r),
        ("t_bld_shop_signs_v2_m.data.png", s_m),
    ]
    paths: list[Path] = []
    for name, arr in outs:
        p = shapes_dir / name
        p.write_bytes(_encode_png(arr))
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Texture & Material JSON Writers
# ---------------------------------------------------------------------------


def write_building_textures(
    shapes_dir: Path,
    *,
    tex_size: int = DEFAULT_TEX_SIZE,
    atlas_size: int = DEFAULT_ATLAS_SIZE,
    materials: Sequence[str] | None = None,
) -> list[Path]:
    """Generate and write all procedural PBR building & atlas PNG textures.

    Args:
        shapes_dir: Target ``levels/<id>/art/shapes/buildings`` directory.
        tex_size: Resolution for tileable wall/roof/plinth maps (default 512).
        atlas_size: Resolution for master facade & strip atlases (default 2048).
        materials: Optional subset of material keys to synthesize. Defaults to all
            materials in :data:`BUILDING_MATERIALS`.

    Returns:
        List of generated texture file paths.
    """
    shapes_dir = Path(shapes_dir)
    shapes_dir.mkdir(parents=True, exist_ok=True)
    selected_keys = list(materials) if materials is not None else list(ALL_BUILDING_MATERIALS.keys())
    selected_set = set(selected_keys)

    written: list[Path] = []
    written_stems: set[Path] = set()

    def _emit(filename: str, arr: NDArray[np.uint8]) -> None:
        out = shapes_dir / filename
        if out in written_stems:
            return
        out.write_bytes(_encode_png(arr))
        written_stems.add(out)
        written.append(out)

    # Tileable surface specs
    surface_specs: dict[str, tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8] | None]] = {}
    if "bld_brick_industrial" in selected_set:
        surface_specs["bld_brick_industrial"] = (*_synth_brick(tex_size, seed_key="bld_brick_industrial", brick_rgb=(114.0, 74.0, 64.0), mortar_rgb=(124.0, 118.0, 110.0), variation=(13.0, 9.0, 7.0), soot_strength=0.28), None)
    if "bld_brick_khrushchevka" in selected_set:
        surface_specs["bld_brick_khrushchevka"] = (*_synth_brick(tex_size, seed_key="bld_brick_khrushchevka", brick_rgb=(136.0, 102.0, 82.0), mortar_rgb=(132.0, 126.0, 114.0), variation=(12.0, 9.0, 8.0), soot_strength=0.20), None)
    if "bld_brick_residential" in selected_set:
        surface_specs["bld_brick_residential"] = (*_synth_brick(tex_size, seed_key="bld_brick_residential", brick_rgb=(116.0, 78.0, 66.0), mortar_rgb=(126.0, 120.0, 110.0), variation=(11.0, 8.0, 6.0), soot_strength=0.16), None)
    if "bld_concrete_panel" in selected_set:
        surface_specs["bld_concrete_panel"] = (*_synth_concrete_panel(tex_size, "bld_concrete_panel"), None)
    if "bld_plaster_civic" in selected_set:
        surface_specs["bld_plaster_civic"] = (*_synth_plaster_civic(tex_size, "bld_plaster_civic"), None)
    if "bld_church_plaster" in selected_set:
        surface_specs["bld_church_plaster"] = (*_synth_church_plaster(tex_size, "bld_church_plaster"), None)
    if "bld_wood_wall" in selected_set:
        surface_specs["bld_wood_wall"] = (*_synth_wood_clapboard(tex_size, seed_key="bld_wood_wall", base_rgb=(112.0, 88.0, 66.0), paint_wear=0.10), None)
    if "bld_wood_sage" in selected_set:
        surface_specs["bld_wood_sage"] = (*_synth_wood_clapboard(tex_size, seed_key="bld_wood_sage", base_rgb=(82.0, 98.0, 78.0), paint_wear=0.22), None)
    if "bld_wood_ochre" in selected_set:
        surface_specs["bld_wood_ochre"] = (*_synth_wood_clapboard(tex_size, seed_key="bld_wood_ochre", base_rgb=(126.0, 104.0, 70.0), paint_wear=0.22), None)
    if "bld_wood_blue" in selected_set:
        surface_specs["bld_wood_blue"] = (*_synth_wood_clapboard(tex_size, seed_key="bld_wood_blue", base_rgb=(82.0, 98.0, 114.0), paint_wear=0.22), None)
    if "bld_wood_shed" in selected_set:
        surface_specs["bld_wood_shed"] = (*_synth_wood_shed(tex_size, "bld_wood_shed"), None)
    if "bld_plinth_stone" in selected_set:
        surface_specs["bld_plinth_stone"] = (*_synth_plinth_stone(tex_size, "bld_plinth_stone"), None)
    if "bld_courtyard_pad" in selected_set:
        surface_specs["bld_courtyard_pad"] = (*_synth_courtyard_pad(tex_size, "bld_courtyard_pad"), None)
    if "bld_roof_slate" in selected_set:
        surface_specs["bld_roof_slate"] = (*_synth_roof_slate(tex_size, "bld_roof_slate"), None)
    if "bld_roof_metal" in selected_set:
        surface_specs["bld_roof_metal"] = _synth_roof_profnastil(tex_size, seed_key="bld_roof_metal", base_rgb=(114.0, 120.0, 124.0), metallic_val=0.58, rough_base=0.48)
    if "bld_roof_metal_green" in selected_set:
        surface_specs["bld_roof_metal_green"] = _synth_roof_profnastil(tex_size, seed_key="bld_roof_metal_green", base_rgb=(68.0, 92.0, 74.0), metallic_val=0.14, rough_base=0.68)
    if "bld_roof_metal_red" in selected_set:
        surface_specs["bld_roof_metal_red"] = _synth_roof_profnastil(tex_size, seed_key="bld_roof_metal_red", base_rgb=(106.0, 66.0, 62.0), metallic_val=0.16, rough_base=0.64)
    if "bld_roof_metal_blue" in selected_set:
        surface_specs["bld_roof_metal_blue"] = _synth_roof_profnastil(tex_size, seed_key="bld_roof_metal_blue", base_rgb=(72.0, 88.0, 104.0), metallic_val=0.18, rough_base=0.62)
    if "bld_roof_graphite" in selected_set:
        surface_specs["bld_roof_graphite"] = _synth_roof_profnastil(tex_size, seed_key="bld_roof_graphite", base_rgb=(58.0, 61.0, 66.0), metallic_val=0.26, rough_base=0.54)
    if "bld_roof_terracotta" in selected_set:
        slate_a, slate_nm, slate_r = _synth_roof_slate(tex_size, "bld_roof_terracotta")
        # Muted weathered russet-brown (~(110, 76, 64)) rather than bright salmon-orange
        terra = np.clip(
            slate_a.astype(np.float32) * np.array([1.22, 0.82, 0.68], dtype=np.float32),
            0.0,
            _MAX_FACADE_U8,
        ).astype(np.uint8)
        surface_specs["bld_roof_terracotta"] = (terra, slate_nm, slate_r, None)
    if "bld_roof_tar" in selected_set:
        surface_specs["bld_roof_tar"] = (*_synth_roof_tar(tex_size, "bld_roof_tar"), None)
    if "bld_dome_gold" in selected_set:
        surface_specs["bld_dome_gold"] = _synth_dome_surface(
            tex_size, seed_key="bld_dome_gold", base_rgb=(204.0, 168.0, 82.0), metallic_val=0.92, rough_base=0.22
        )
    if "bld_dome_blue" in selected_set:
        surface_specs["bld_dome_blue"] = _synth_dome_surface(
            tex_size, seed_key="bld_dome_blue", base_rgb=(54.0, 88.0, 138.0), metallic_val=0.35, rough_base=0.38, stars=True
        )
    if "bld_dome_green" in selected_set:
        surface_specs["bld_dome_green"] = _synth_dome_surface(
            tex_size, seed_key="bld_dome_green", base_rgb=(64.0, 114.0, 86.0), metallic_val=0.62, rough_base=0.34
        )

    for key, (alb, nm, rgh, met) in surface_specs.items():
        spec = ALL_BUILDING_MATERIALS[key]
        _emit(f"{spec.texture_stem}_b.color.png", alb)
        # Emit shared relief maps under relief_stem (and fallback if primary key wasn't requested)
        _emit(f"{spec.relief_stem}_nm.normal.png", nm)
        _emit(f"{spec.relief_stem}_r.data.png", rgh)
        if met is not None and spec.has_metallic:
            _emit(f"{spec.relief_stem}_m.data.png", met)

    # Master atlases
    if "bld_atlas_facade" in selected_set:
        f_alb, f_nm, f_r, f_m = _synthesize_facade_atlas(atlas_size)
        _emit("t_bld_atlas_facade_b.color.png", f_alb)
        _emit("t_bld_atlas_facade_nm.normal.png", f_nm)
        _emit("t_bld_atlas_facade_r.data.png", f_r)
        _emit("t_bld_atlas_facade_m.data.png", f_m)
        f_em, f_eo = _synthesize_facade_emissive(atlas_size)
        _emit("t_bld_atlas_facade_e.color.png", f_em)
        _emit("t_bld_atlas_facade_eo.data.png", f_eo)

    if "bld_atlas_strips" in selected_set:
        s_alb, s_nm, s_r, s_m = _synthesize_strips_atlas(atlas_size)
        _emit("t_bld_atlas_strips_b.color.png", s_alb)
        _emit("t_bld_atlas_strips_nm.normal.png", s_nm)
        _emit("t_bld_atlas_strips_r.data.png", s_r)
        _emit("t_bld_atlas_strips_m.data.png", s_m)
        s_em, s_eo = _synthesize_strips_emissive(atlas_size)
        _emit("t_bld_atlas_strips_e.color.png", s_em)
        _emit("t_bld_atlas_strips_eo.data.png", s_eo)

    if "bld_atlas_fence" in selected_set:
        fw = max(256, atlas_size // 2)
        fh = max(512, atlas_size)
        fe_alb, fe_nm, fe_r, fe_m, fe_op = _synthesize_fence_atlas(fw, fh)
        _emit("t_bld_atlas_fence_b.color.png", fe_alb)
        _emit("t_bld_atlas_fence_nm.normal.png", fe_nm)
        _emit("t_bld_atlas_fence_r.data.png", fe_r)
        _emit("t_bld_atlas_fence_m.data.png", fe_m)
        _emit("t_bld_atlas_fence_o.data.png", fe_op)

    if "bld_glass_interiors" in selected_set:
        g_size = min(1024, max(256, atlas_size // 2)) if atlas_size < 1024 else 1024
        g_alb, g_nm, g_r, g_m, g_em = _synthesize_glass_interiors_atlas(g_size)
        _emit("t_bld_glass_interiors_b.color.png", g_alb)
        _emit("t_bld_glass_interiors_nm.normal.png", g_nm)
        _emit("t_bld_glass_interiors_r.data.png", g_r)
        _emit("t_bld_glass_interiors_m.data.png", g_m)
        _emit("t_bld_glass_interiors_e.color.png", g_em)

    if "bld_plaque_atlas" in selected_set:
        p_size = min(1024, max(256, atlas_size // 2)) if atlas_size < 1024 else 1024
        p_alb, p_nm, p_r, p_m = _synthesize_plaque_atlas(atlas_size=p_size)
        _emit("t_bld_plaque_atlas_b.color.png", p_alb)
        _emit("t_bld_plaque_atlas_nm.normal.png", p_nm)
        _emit("t_bld_plaque_atlas_r.data.png", p_r)
        _emit("t_bld_plaque_atlas_m.data.png", p_m)

    if "bld_shop_signs_v2" in selected_set:
        sv_size = min(1024, max(256, atlas_size // 2)) if atlas_size < 1024 else 1024
        sv_alb, sv_nm, sv_r, sv_m = _synthesize_shop_signs_v2_atlas(atlas_size=sv_size)
        _emit("t_bld_shop_signs_v2_b.color.png", sv_alb)
        _emit("t_bld_shop_signs_v2_nm.normal.png", sv_nm)
        _emit("t_bld_shop_signs_v2_r.data.png", sv_r)
        _emit("t_bld_shop_signs_v2_m.data.png", sv_m)

    return written


def build_building_materials_json(
    level_id: str,
    extra_materials: Sequence[str] = (),
) -> dict[str, Any]:
    """Generate BeamNG Material v1.5 datablocks for all building, dome & atlas materials."""
    from ivanovo2beam.beamng import night_lighting as _nl

    _apply_s0 = getattr(_nl, "apply_window_emissive_to_stage0", None)

    materials_dict: dict[str, Any] = {}
    root = f"/levels/{level_id}/art/shapes/buildings"

    for key, spec in ALL_BUILDING_MATERIALS.items():
        paths = spec.texture_paths(level_id)
        stage: dict[str, Any] = {
            "baseColorMap": paths["baseColorMap"],
            "normalMap": paths["normalMap"],
            "normalMapStrength": spec.normal_strength,
            "roughnessMap": paths["roughnessMap"],
            "roughnessFactor": spec.roughness_factor,
            "baseColorFactor": list(spec.base_color_factor),
        }
        if "metallicMap" in paths:
            stage["metallicMap"] = paths["metallicMap"]
            stage["metallicFactor"] = spec.metallic_factor
        if "opacityMap" in paths:
            stage["opacityMap"] = paths["opacityMap"]

        stage1: dict[str, Any] = {}
        if key == "bld_glass_interiors":
            em_map = f"{root}/{spec.texture_stem}_e.color.png"
            # Realistic soft warm night window glow (110 nits — NEVER blinding #FFFFFF sea lanterns!)
            if _apply_s0 is not None:
                _apply_s0(
                    stage,
                    emissive_map=em_map,
                    emissive_factor=(1.0, 0.84, 0.62),
                    emissive_intensity_nits=110.0,
                )
            else:
                stage["emissive"] = True
                stage["emissiveMap"] = em_map
                stage["emissiveFactor"] = [1.0, 0.84, 0.62]
                stage["emissiveIntensityNits"] = 110.0
                stage["instanceEmissive"] = True
            stage.pop("instanceBaseColor", None)
            stage["clearCoatActive"] = True
            stage["clearCoatFactor"] = 0.62
            stage["clearCoatRoughnessFactor"] = 0.05
        elif key in {"bld_atlas_facade", "bld_atlas_strips"}:
            em_map = f"{root}/{spec.texture_stem}_e.color.png"
            # Official BeamNG 0.41 single-layer Stages[0] instanceEmissive pattern:
            # NO instanceBaseColor so daytime baseColor stays 100% untouched while
            # TSStatic.instanceColor RGB scales only emissiveMap (day=[0,0,0,1]).
            if _apply_s0 is not None:
                _apply_s0(
                    stage,
                    emissive_map=em_map,
                    emissive_factor=(1.0, 0.90, 0.72),
                    emissive_intensity_nits=950.0,
                )
            else:
                stage["emissive"] = True
                stage["emissiveMap"] = em_map
                stage["emissiveFactor"] = [1.0, 0.9, 0.72]
                stage["emissiveIntensityNits"] = 950.0
                stage["instanceEmissive"] = True
            stage.pop("instanceBaseColor", None)

        entry: dict[str, Any] = {
            "name": key,
            "mapTo": key,
            "class": "Material",
            "persistentId": spec.persistent_id(),
            "Stages": [stage, stage1, {}, {}],
            "annotation": "BUILDINGS",
            "groundType": spec.ground_type,
            "materialTag0": "beamng",
            "materialTag1": "building",
            "materialTag2": "ivanovo2beam",
            "translucentBlendOp": "None",
            "version": 1.5,
        }
        if key == "bld_glass_interiors":
            entry["dynamicCubemap"] = True
        if spec.alpha_test:
            entry["alphaTest"] = True
            entry["alphaRef"] = spec.alpha_ref
        if spec.double_sided:
            entry["doubleSided"] = True
        materials_dict[key] = entry

    # Emit verified BeamNG 0.41 official shared Photo-PBR building materials
    for key, pspec in PBR_ARCH_MATERIALS.items():
        pstage: dict[str, Any] = {
            "baseColorMap": pspec.base_color_map,
            "normalMap": pspec.normal_map,
            "normalMapStrength": pspec.normal_strength,
            "roughnessMap": pspec.roughness_map,
            "roughnessFactor": pspec.roughness_factor,
            "baseColorFactor": list(pspec.base_color_factor),
        }
        if pspec.ao_map:
            pstage["ambientOcclusionMap"] = pspec.ao_map
        if pspec.metallic_map:
            pstage["metallicMap"] = pspec.metallic_map
        if pspec.metallic_factor > 0.0:
            pstage["metallicFactor"] = pspec.metallic_factor
        if pspec.opacity_map:
            pstage["opacityMap"] = pspec.opacity_map
        if pspec.clear_coat > 0.0:
            pstage["clearCoatActive"] = True
            pstage["clearCoatFactor"] = pspec.clear_coat
            pstage["clearCoatRoughnessFactor"] = pspec.clear_coat_roughness

        pentry: dict[str, Any] = {
            "name": key,
            "mapTo": key,
            "class": "Material",
            "persistentId": pspec.persistent_id(),
            "Stages": [pstage, {}, {}, {}],
            "annotation": "BUILDINGS",
            "groundType": pspec.ground_type,
            "materialTag0": "beamng",
            "materialTag1": "building",
            "materialTag2": "ivanovo2beam",
            "translucentBlendOp": "None",
            "version": 1.5,
        }
        if pspec.alpha_test:
            pentry["alphaTest"] = True
            pentry["alphaRef"] = pspec.alpha_ref
        if pspec.double_sided:
            pentry["doubleSided"] = True
        if pspec.dynamic_cubemap:
            pentry["dynamicCubemap"] = True
        materials_dict[key] = pentry

    fallback_spec = BUILDING_MATERIALS["bld_plaster_civic"]
    fallback_paths = fallback_spec.texture_paths(level_id)
    for extra in extra_materials:
        if extra in materials_dict:
            continue
        mat_id = str(uuid.uuid5(_BUILDING_MATERIAL_NS, extra))
        materials_dict[extra] = {
            "name": extra,
            "mapTo": extra,
            "class": "Material",
            "persistentId": mat_id,
            "Stages": [
                {
                    "baseColorMap": fallback_paths["baseColorMap"],
                    "normalMap": fallback_paths["normalMap"],
                    "normalMapStrength": fallback_spec.normal_strength,
                    "roughnessMap": fallback_paths["roughnessMap"],
                    "roughnessFactor": fallback_spec.roughness_factor,
                    "baseColorFactor": list(fallback_spec.base_color_factor),
                },
                {},
                {},
                {},
            ],
            "annotation": "BUILDINGS",
            "groundType": "CONCRETE",
            "materialTag0": "beamng",
            "materialTag1": "building",
            "materialTag2": "ivanovo2beam",
            "translucentBlendOp": "None",
            "version": 1.5,
        }

    return materials_dict


def write_building_materials(
    path: Path,
    level_id: str,
    extra_materials: Sequence[str] = (),
    *,
    generate_textures: bool = True,
    tex_size: int = DEFAULT_TEX_SIZE,
    atlas_size: int = DEFAULT_ATLAS_SIZE,
) -> int:
    """Write ``levels/<id>/art/shapes/buildings/main.materials.json`` and its PBR textures."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if generate_textures:
        write_building_textures(path.parent, tex_size=tex_size, atlas_size=atlas_size)
    data = build_building_materials_json(level_id, extra_materials)
    text = json.dumps(data, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    return len(text)
