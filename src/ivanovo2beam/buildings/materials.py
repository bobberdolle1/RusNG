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
from dataclasses import dataclass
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
        normal_strength=0.50,
    ),
    BuildingMaterialSpec(
        key="bld_brick_khrushchevka",
        title="Soviet silicate/ochre brick blocks (Khrushchevkas <=5F)",
        ground_type="CONCRETE",
        texture_stem="t_bld_brick_khrushchevka",
        geom_stem="t_bld_brick_industrial",
        tile_width_m=2.4,
        tile_height_m=2.0,
        normal_strength=0.55,
    ),
    BuildingMaterialSpec(
        key="bld_brick_residential",
        title="Muted red-brown brick for Russian private houses and cottages",
        ground_type="CONCRETE",
        texture_stem="t_bld_brick_residential",
        geom_stem="t_bld_brick_industrial",
        tile_width_m=2.4,
        tile_height_m=2.0,
        normal_strength=0.48,
    ),
    BuildingMaterialSpec(
        key="bld_concrete_panel",
        title="Soviet precast concrete panel blocks (Brezhnevkas >=6F)",
        ground_type="CONCRETE",
        texture_stem="t_bld_concrete_panel",
        tile_width_m=3.2,
        tile_height_m=2.8,
        normal_strength=0.55,
    ),
    BuildingMaterialSpec(
        key="bld_plaster_civic",
        title="Constructivist monuments and civic buildings (schools, clinics)",
        ground_type="CONCRETE",
        texture_stem="t_bld_plaster_civic",
        tile_width_m=4.0,
        tile_height_m=3.0,
        normal_strength=0.40,
    ),
    BuildingMaterialSpec(
        key="bld_wood_wall",
        title="Russian wooden houses (natural weathered timber clapboard)",
        ground_type="WOOD",
        texture_stem="t_bld_wood_wall",
        tile_width_m=3.2,
        tile_height_m=2.4,
        normal_strength=0.48,
    ),
    BuildingMaterialSpec(
        key="bld_wood_sage",
        title="Muted sage-green painted wooden siding (private houses & dachas)",
        ground_type="WOOD",
        texture_stem="t_bld_wood_sage",
        geom_stem="t_bld_wood_wall",
        tile_width_m=3.2,
        tile_height_m=2.4,
        normal_strength=0.45,
    ),
    BuildingMaterialSpec(
        key="bld_wood_ochre",
        title="Muted warm ochre painted wooden siding (private houses & dachas)",
        ground_type="WOOD",
        texture_stem="t_bld_wood_ochre",
        geom_stem="t_bld_wood_wall",
        tile_width_m=3.2,
        tile_height_m=2.4,
        normal_strength=0.45,
    ),
    BuildingMaterialSpec(
        key="bld_wood_blue",
        title="Faded slate-blue painted wooden siding (Russian village houses)",
        ground_type="WOOD",
        texture_stem="t_bld_wood_blue",
        geom_stem="t_bld_wood_wall",
        tile_width_m=3.2,
        tile_height_m=2.4,
        normal_strength=0.45,
    ),
    BuildingMaterialSpec(
        key="bld_wood_shed",
        title="Weathered timber planks for sheds, barns and outbuildings",
        ground_type="WOOD",
        texture_stem="t_bld_wood_shed",
        tile_width_m=3.2,
        tile_height_m=2.4,
        normal_strength=0.52,
    ),
    BuildingMaterialSpec(
        key="bld_plinth_stone",
        title="Dark concrete and stone foundation plinth (tsokol)",
        ground_type="CONCRETE",
        texture_stem="t_bld_plinth_stone",
        tile_width_m=3.0,
        tile_height_m=1.2,
        normal_strength=0.58,
    ),
    BuildingMaterialSpec(
        key="bld_courtyard_pad",
        title="Compacted courtyard gravel and concrete yard pad",
        ground_type="DIRT",
        texture_stem="t_bld_courtyard_pad",
        tile_width_m=4.0,
        tile_height_m=4.0,
        normal_strength=0.35,
    ),
    # --- Roofs (5 tileable materials) ---
    BuildingMaterialSpec(
        key="bld_roof_slate",
        title="Weathered grey wavy shifer slate roofs for houses, sheds and churches",
        ground_type="CONCRETE",
        texture_stem="t_bld_roof_slate",
        tile_width_m=2.2,
        tile_height_m=2.2,
        normal_strength=0.55,
    ),
    BuildingMaterialSpec(
        key="bld_roof_metal",
        title="Galvanized corrugated profnastil metal roofs",
        ground_type="METAL",
        texture_stem="t_bld_roof_metal",
        tile_width_m=2.0,
        tile_height_m=2.0,
        normal_strength=0.50,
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
        normal_strength=0.45,
        metallic_factor=0.30,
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
        normal_strength=0.45,
        metallic_factor=0.30,
        has_metallic=True,
    ),
    BuildingMaterialSpec(
        key="bld_roof_tar",
        title="Built-up bitumen/ruberoid flat roof for apartment blocks and factories",
        ground_type="ASPHALT",
        texture_stem="t_bld_roof_tar",
        tile_width_m=4.0,
        tile_height_m=4.0,
        normal_strength=0.45,
    ),
    # --- Master Atlases & Trim Sheets (3 materials) ---
    BuildingMaterialSpec(
        key="bld_atlas_facade",
        title="Shared facade atlas: windows, carved nalichniki, doors, balconies & trims",
        ground_type="CONCRETE",
        texture_stem="t_bld_atlas_facade",
        tile_width_m=1.0,
        tile_height_m=1.0,
        normal_strength=0.62,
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
        normal_strength=0.58,
        metallic_factor=1.0,
        has_metallic=True,
        is_atlas=True,
    ),
    BuildingMaterialSpec(
        key="bld_atlas_fence",
        title="Shared private-sector fence & gate strip atlas (picket, profnastil, PO-2)",
        ground_type="WOOD",
        texture_stem="t_bld_atlas_fence",
        tile_width_m=2.5,
        tile_height_m=1.8,
        normal_strength=0.50,
        metallic_factor=1.0,
        has_metallic=True,
        alpha_test=True,
        alpha_ref=128,
        double_sided=True,
        is_atlas=True,
    ),
)

#: Master catalog keyed by BeamNG material name.
BUILDING_MATERIALS: dict[str, BuildingMaterialSpec] = {m.key: m for m in _MATERIAL_SPECS}
BUILDING_MATERIAL_SPECS = BUILDING_MATERIALS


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
        # --- bld_atlas_facade Row 3: 4 Seamless-U Horizontal Trim Strips (128 px each) ---
        _band_region("trim_nalichnik_eaves", "bld_atlas_facade", 1536, 1664, atlas_height=2048, tile_width_m=2.0, tile_height_m=0.35),
        _band_region("trim_concrete_cornice", "bld_atlas_facade", 1664, 1792, atlas_height=2048, tile_width_m=3.2, tile_height_m=0.35),
        _band_region("trim_metal_canopy", "bld_atlas_facade", 1792, 1920, atlas_height=2048, tile_width_m=2.0, tile_height_m=0.35),
        _band_region("trim_porch_steps", "bld_atlas_facade", 1920, 2048, atlas_height=2048, tile_width_m=2.0, tile_height_m=0.45),
    ]

    # --- bld_atlas_strips: 8 Seamless-U Horizontal 1-Storey Facade Strips (256 px each) ---
    strip_names = (
        "strip_khrushchevka_brick",
        "strip_brezhnevka_panel",
        "strip_industrial_brick",
        "strip_civic_plaster",
        "strip_commercial_shop",
        "strip_izba_wood_white",
        "strip_izba_painted_sage",
        "strip_izba_brick_cottage",
    )
    for idx, name in enumerate(strip_names):
        y0 = idx * 256
        regions.append(
            _band_region(
                name,
                "bld_atlas_strips",
                y0,
                y0 + 256,
                atlas_height=2048,
                tile_width_m=12.0,
                tile_height_m=3.0,
            )
        )

    # --- bld_atlas_fence: 8 Seamless-U Horizontal Fence & Gate Bands (256 px each) ---
    fence_specs = (
        ("fence_wood_picket", 2.0, 1.5),
        ("fence_wood_picket_painted", 2.0, 1.5),
        ("fence_wood_solid", 2.5, 1.8),
        ("fence_profnastil_green", 2.5, 2.0),
        ("fence_profnastil_red", 2.5, 2.0),
        ("fence_profnastil_galv", 2.5, 2.0),
        ("fence_concrete_po2", 4.0, 2.5),
        ("fence_gate_wood_metal", 4.0, 2.0),
    )
    for idx, (name, tw, th) in enumerate(fence_specs):
        y0 = idx * 256
        regions.append(
            _band_region(
                name,
                "bld_atlas_fence",
                y0,
                y0 + 256,
                atlas_height=2048,
                tile_width_m=tw,
                tile_height_m=th,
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


def _clamp_u8(arr: NDArray[np.float32]) -> NDArray[np.uint8]:
    return np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)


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
    height = relief * 0.85 + grain * 0.12
    normal = _height_to_normal(height, strength=2.6)
    rough = np.where(mask > 0.5, 0.82 + grain * 0.06 - jitter * 0.03, 0.94 + grain * 0.03)
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.55, 0.98) * 255.0)


def _synth_concrete_panel(size: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng(seed_key)
    yy = np.linspace(0.0, 2.0, size, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 2.0, size, endpoint=False, dtype=np.float32)[None, :]
    py = np.floor(yy).astype(np.int32)
    px = np.floor(xx).astype(np.int32)
    fy = yy - py
    fx = xx - px

    seam = np.minimum(np.minimum(fy, 1.0 - fy), np.minimum(fx, 1.0 - fx))
    seam_mask = np.clip(seam / 0.032, 0.0, 1.0)

    # Subtle Soviet precast panel mosaic/spandrel band + alternating warm/cool panel shift
    panel_shift = rng.uniform(-12.0, 12.0, size=(2, 2)).astype(np.float32)[py % 2, px % 2]
    warm_shift = rng.uniform(-5.0, 6.0, size=(2, 2)).astype(np.float32)[py % 2, px % 2]
    spandrel = (fy > 0.62).astype(np.float32) * 0.14
    coarse = _periodic_fbm(size, size, ((3, 3, 0.5), (8, 8, 0.35), (16, 16, 0.15)), rng)
    aggregate = _periodic_fbm(size, size, ((32, 32, 0.5), (80, 80, 0.5)), rng)
    rain = _periodic_fbm(size, size, ((2, 18, 0.6), (4, 36, 0.4)), rng)
    streak = np.clip(rain, 0.0, 1.0) * (1.0 - np.clip(fy * 1.4, 0.0, 1.0))

    base = 148.0 + panel_shift - spandrel * 110.0 + coarse * 11.0 + aggregate * 8.0 - streak * 20.0
    # Darken recessed mastic joint clearly
    base = base * (0.42 + 0.58 * seam_mask)
    albedo = np.stack((base + 3.5 + warm_shift, base + 1.5 + warm_shift * 0.4, base - 3.5 - warm_shift), axis=-1)
    height = seam_mask * 0.78 - spandrel * 0.15 + aggregate * 0.12 + coarse * 0.05
    normal = _height_to_normal(height, strength=2.6)
    rough = 0.84 + aggregate * 0.06 - (1.0 - seam_mask) * 0.20
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.42, 0.97) * 255.0)


def _synth_plaster_civic(size: int, seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng(seed_key)
    coarse = _periodic_fbm(size, size, ((3, 3, 0.5), (6, 6, 0.3), (12, 12, 0.2)), rng)
    trowel = _periodic_fbm(size, size, ((20, 20, 0.5), (48, 48, 0.5)), rng)
    damp = _periodic_fbm(size, size, ((2, 12, 0.6), (5, 24, 0.4)), rng)

    # Warm Central Russian heritage cream-ochre plaster with subtle aged dampness
    base_r = 186.0 + coarse * 12.0 + trowel * 5.5 - np.clip(damp, 0.0, 1.0) * 18.0
    base_g = 168.0 + coarse * 10.5 + trowel * 5.0 - np.clip(damp, 0.0, 1.0) * 16.5
    base_b = 132.0 + coarse * 8.5 + trowel * 4.5 - np.clip(damp, 0.0, 1.0) * 14.0
    albedo = np.stack((base_r, base_g, base_b), axis=-1)
    height = coarse * 0.20 + trowel * 0.14
    normal = _height_to_normal(height, strength=1.6)
    rough = 0.87 + trowel * 0.05
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.65, 0.98) * 255.0)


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
    height = bevel * 0.85 + grain * 0.12
    normal = _height_to_normal(height, strength=2.4)
    rough = 0.78 + grain * 0.06 + wear_mask * 0.14
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.55, 0.97) * 255.0)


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
    rng = _seeded_rng(seed_key)
    mask, relief, jitter = _brick_pattern(size, courses=6, bricks_per_row=6, seed_key=seed_key)
    grain = _periodic_fbm(size, size, ((16, 16, 0.5), (48, 48, 0.5)), rng)
    yy_norm = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    # Darker weathered concrete/stone foundation plinth (tsokol) with ground-splash dampening
    cap_course = (yy_norm < 0.13).astype(np.float32)
    cap_shadow = np.clip((yy_norm - 0.13) / 0.06, 0.0, 1.0)
    cap_AO = 0.82 + 0.18 * cap_shadow
    damp = 0.72 + 0.28 * (1.0 - np.clip((yy_norm - 0.55) / 0.45, 0.0, 1.0))

    stone_val = (88.0 + jitter * 10.0 + grain * 9.0) * damp * cap_AO
    mortar_val = (62.0 + grain * 5.0) * damp * cap_AO
    val = stone_val * mask + mortar_val * (1.0 - mask)
    val = val * (1.0 - cap_course) + (104.0 + grain * 6.0) * cap_course
    albedo = np.stack((val + 2.0, val + 1.0, val - 3.0), axis=-1)
    height = np.where(cap_course > 0.5, 0.96, relief * 0.78 + grain * 0.16)
    normal = _height_to_normal(height, strength=2.6)
    rough = 0.86 + grain * 0.05
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.62, 0.98) * 255.0)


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

    base = (104.0 + wave * 14.0 + grit * 6.0) * seam_shadow
    r = base * (1.0 - moss_mask) + 74.0 * moss_mask
    g = (base + 2.0) * (1.0 - moss_mask) + 84.0 * moss_mask
    b = (base + 5.0) * (1.0 - moss_mask) + 66.0 * moss_mask
    albedo = np.stack((r, g, b), axis=-1)
    height = wave * 0.78 + sheet_step * 0.20 + grit * 0.05
    normal = _height_to_normal(height, strength=2.6)
    rough = 0.87 + grit * 0.05 + moss_mask * 0.06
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
    height = rib * 0.85 + overlap * 0.14 + scratch * 0.02
    normal = _height_to_normal(height, strength=2.6)
    rough = np.full((size, size), rough_base, dtype=np.float32) + weath * 0.08 + scratch * 0.04
    metal = np.full((size, size), metallic_val, dtype=np.float32) - np.clip(weath, 0.0, 1.0) * 0.10
    return (
        _clamp_u8(albedo),
        normal,
        _clamp_u8(np.clip(rough, 0.25, 0.90) * 255.0),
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
    val = (66.0 + coarse * 11.0 + grit * 9.0) * (0.76 + 0.24 * roll_seam) - seam_ridge * 18.0
    albedo = np.stack((val + 2.0, val + 2.0, val + 3.0), axis=-1)
    height = roll_seam * 0.25 + seam_ridge * 0.40 + grit * 0.22 + coarse * 0.10
    normal = _height_to_normal(height, strength=2.2)
    rough = 0.80 + grit * 0.07 - coarse * 0.07 - seam_ridge * 0.18
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.50, 0.96) * 255.0)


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
    size: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rng: np.random.Generator,
    *,
    curtain_style: str = "split",
    warmth: float = 0.0,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Return ``(pane_rgb, pane_rough)`` for realistic interior + curtain + sky reflection."""
    h = max(1, y1 - y0)
    w = max(1, x1 - x0)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    # Deep interior gradient + subtle sky reflection gradient
    sky_refl = np.clip(1.0 - yy * 1.15, 0.0, 1.0)
    r = 26.0 + sky_refl * 34.0 + warmth * 14.0
    g = 32.0 + sky_refl * 42.0 + warmth * 10.0
    b = 39.0 + sky_refl * 50.0
    rgb = np.stack((np.broadcast_to(r, (h, w)), np.broadcast_to(g, (h, w)), np.broadcast_to(b, (h, w))), axis=-1).copy()

    # Soft draped curtains or venetian blinds behind glass
    if curtain_style == "split":
        fold = 0.5 + 0.5 * np.sin(xx * math.pi * 10.0 + float(rng.uniform(0.0, 3.0)))
        left_mask = np.clip((0.36 - xx) / 0.14, 0.0, 1.0)
        right_mask = np.clip((xx - 0.64) / 0.14, 0.0, 1.0)
        curtain = np.maximum(left_mask, right_mask) * (0.55 + 0.25 * fold)
        curt_col = np.array([154.0, 148.0, 136.0], dtype=np.float32)
        rgb = rgb * (1.0 - curtain[..., None]) + curt_col * curtain[..., None]
    elif curtain_style == "lace":
        fold = 0.5 + 0.5 * np.sin(xx * math.pi * 14.0)
        lace = np.clip((0.68 - yy) * 0.5 + 0.45, 0.0, 0.75) * (0.55 + 0.25 * fold)
        lace_col = np.array([170.0, 166.0, 158.0], dtype=np.float32)
        rgb = rgb * (1.0 - lace[..., None]) + lace_col * lace[..., None]
    elif curtain_style == "blinds":
        slats = (np.sin(yy * math.pi * 24.0) > -0.2).astype(np.float32) * 0.55
        mask = (yy < 0.62).astype(np.float32) * slats
        blind_col = np.array([142.0, 144.0, 140.0], dtype=np.float32)
        rgb = rgb * (1.0 - mask[..., None]) + blind_col * mask[..., None]

    # Subtle grime gradient near sill
    grime = np.clip((yy - 0.75) / 0.25, 0.0, 1.0) * 0.18
    rgb = rgb * (1.0 - grime[..., None]) + np.array([48.0, 48.0, 45.0], dtype=np.float32) * grime[..., None]
    rough = np.full((h, w), 0.08, dtype=np.float32) + grime * 0.25
    return rgb, rough


def _render_window_tile(
    size: int,
    *,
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
    """Render a recessed multi-pane window tile with sill, frame, glass, and curtains."""
    rng = _seeded_rng(seed_key)
    noise = _periodic_fbm(size, size, ((8, 8, 0.5), (24, 24, 0.5)), rng)
    albedo = np.zeros((size, size, 3), dtype=np.float32)
    albedo[..., 0] = surround_rgb[0] + noise * 7.0
    albedo[..., 1] = surround_rgb[1] + noise * 7.0
    albedo[..., 2] = surround_rgb[2] + noise * 6.0

    height = np.full((size, size), 0.85, dtype=np.float32) + noise * 0.04
    rough = np.full((size, size), 0.86, dtype=np.float32) + noise * 0.04
    metal = np.zeros((size, size), dtype=np.float32)

    pad_x = int(size * (0.06 if storefront else 0.10))
    pad_top = int(size * (0.14 if storefront else 0.08))
    pad_bot = int(size * (0.08 if storefront else 0.12))
    ox0, oy0, ox1, oy1 = pad_x, pad_top, size - pad_x, size - pad_bot

    # Recessed masonry reveal & upper lintel AO shadow for authentic facade depth
    lintel_h = max(3, int(size * 0.045))
    _fill_rect(
        albedo,
        max(0, ox0 - 2),
        max(0, oy0 - lintel_h),
        min(size, ox1 + 2),
        oy0,
        (surround_rgb[0] * 0.72, surround_rgb[1] * 0.72, surround_rgb[2] * 0.72),
    )
    _fill_rect(height, max(0, ox0 - 2), max(0, oy0 - lintel_h), min(size, ox1 + 2), oy0, 0.95)
    _fill_rect(albedo, ox0, oy0, ox1, oy1, (frame_rgb[0] * 0.48, frame_rgb[1] * 0.48, frame_rgb[2] * 0.48))
    _fill_rect(height, ox0, oy0, ox1, oy1, 0.30)

    fw = max(4, int(size * 0.05))
    ix0, iy0, ix1, iy1 = ox0 + fw, oy0 + fw, ox1 - fw, oy1 - fw

    # Outer sash frame
    _fill_rect(
        albedo,
        ox0 + 2,
        oy0 + 2,
        ox1 - 2,
        oy1 - 2,
        (frame_rgb[0] + noise[0, 0] * 3.0, frame_rgb[1] + noise[0, 0] * 3.0, frame_rgb[2] + noise[0, 0] * 3.0),
    )
    _fill_rect(height, ox0 + 2, oy0 + 2, ox1 - 2, oy1 - 2, 0.62)
    _fill_rect(rough, ox0 + 2, oy0 + 2, ox1 - 2, oy1 - 2, 0.62)

    # Commercial fascia signboard above storefront
    if storefront:
        _fill_rect(albedo, ox0, int(size * 0.02), ox1, oy0 - 2, (54.0, 62.0, 70.0))
        _fill_rect(height, ox0, int(size * 0.02), ox1, oy0 - 2, 0.92)
        _fill_rect(rough, ox0, int(size * 0.02), ox1, oy0 - 2, 0.45)

    # Glass interior + curtains
    warmth = float(rng.uniform(-0.2, 0.4))
    pane_rgb, pane_rough = _render_glass_interior(size, ix0, iy0, ix1, iy1, rng, curtain_style=curtain_style, warmth=warmth)
    albedo[iy0:iy1, ix0:ix1] = pane_rgb
    height[iy0:iy1, ix0:ix1] = 0.10
    rough[iy0:iy1, ix0:ix1] = pane_rough
    metal[iy0:iy1, ix0:ix1] = 0.16

    # Vertical mullions
    mw = max(3, int(size * 0.028))
    span_w = ix1 - ix0
    for k in range(1, panes_x):
        mx = ix0 + (span_w * k) // panes_x
        _fill_rect(albedo, mx - mw // 2, iy0, mx + mw // 2 + 1, iy1, frame_rgb)
        _fill_rect(height, mx - mw // 2, iy0, mx + mw // 2 + 1, iy1, 0.56)
        _fill_rect(rough, mx - mw // 2, iy0, mx + mw // 2 + 1, iy1, 0.64)
        _fill_rect(metal, mx - mw // 2, iy0, mx + mw // 2 + 1, iy1, 0.0)

    # Transom bar / industrial horizontal bars
    if has_transom:
        ty = iy0 + int((iy1 - iy0) * 0.30)
        _fill_rect(albedo, ix0, ty - mw // 2, ix1, ty + mw // 2 + 1, frame_rgb)
        _fill_rect(height, ix0, ty - mw // 2, ix1, ty + mw // 2 + 1, 0.56)
        _fill_rect(rough, ix0, ty - mw // 2, ix1, ty + mw // 2 + 1, 0.64)
        _fill_rect(metal, ix0, ty - mw // 2, ix1, ty + mw // 2 + 1, 0.0)

    if arched:
        # Industrial multi-bar grid + segmented brick arch lintel
        for row_frac in (0.25, 0.50, 0.75):
            hy = iy0 + int((iy1 - iy0) * row_frac)
            _fill_rect(albedo, ix0, hy - mw // 2, ix1, hy + mw // 2, frame_rgb)
            _fill_rect(height, ix0, hy - mw // 2, ix1, hy + mw // 2, 0.52)
            _fill_rect(rough, ix0, hy - mw // 2, ix1, hy + mw // 2, 0.68)
            _fill_rect(metal, ix0, hy - mw // 2, ix1, hy + mw // 2, 0.25)
        # Segmented brick arch lintel via pure-NumPy ellipse equation
        yy_a = np.arange(size, dtype=np.float32)[:, None]
        xx_a = np.arange(size, dtype=np.float32)[None, :]
        cx_a = 0.5 * (ox0 + ox1)
        cy_a = float(oy0) + size * 0.045
        rx_a = max(1.0, 0.5 * (ox1 - ox0))
        ry_a = max(1.0, size * 0.095)
        in_arch = (((xx_a - cx_a) / rx_a) ** 2 + ((yy_a - cy_a) / ry_a) ** 2 <= 1.0) & (yy_a <= cy_a)
        arch_band = in_arch & (yy_a < float(oy0 + fw))
        albedo[arch_band] = (118.0, 62.0, 48.0)
        height[arch_band] = 0.92

    # Exterior galvanized/concrete sill (отлив)
    sill_y0 = oy1 - max(4, int(size * 0.03))
    sill_y1 = min(size - 2, oy1 + max(6, int(size * 0.045)))
    _fill_rect(albedo, ox0 - 6, sill_y0, ox1 + 6, sill_y1, sill_rgb)
    _fill_rect(height, ox0 - 6, sill_y0, ox1 + 6, sill_y1, 1.0)
    _fill_rect(rough, ox0 - 6, sill_y0, ox1 + 6, sill_y1, 0.45)
    _fill_rect(metal, ox0 - 6, sill_y0, ox1 + 6, sill_y1, 0.55)

    return _clamp_u8(albedo), height, rough, metal


def _render_nalichnik_tile(
    size: int,
    *,
    seed_key: str,
    casing_rgb: tuple[float, float, float],
    accent_rgb: tuple[float, float, float],
    surround_rgb: tuple[float, float, float],
    shutters: bool = False,
) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Render an authentic Central Russian carved wooden nalichnik window."""
    albedo_u8, height, rough, metal = _render_window_tile(
        size,
        seed_key=seed_key,
        frame_rgb=(196.0, 192.0, 182.0) if not shutters else (92.0, 70.0, 52.0),
        surround_rgb=surround_rgb,
        sill_rgb=casing_rgb,
        panes_x=2,
        has_transom=True,
        curtain_style="lace",
    )
    albedo = albedo_u8.astype(np.float32)

    # Pure-NumPy carved casing & folk relief masks
    yy = np.arange(size, dtype=np.float32)[:, None]
    xx = np.arange(size, dtype=np.float32)[None, :]

    px = int(size * 0.11)
    top_y = int(size * 0.12)
    bot_y = int(size * 0.87)
    pil_w = max(8, int(size * 0.07))

    casing_mask = np.zeros((size, size), dtype=np.float32)
    carving_relief = np.zeros((size, size), dtype=np.float32)

    # Side pilasters
    left_pil = (xx >= px - pil_w) & (xx <= px) & (yy >= top_y) & (yy <= bot_y + int(size * 0.06))
    right_pil = (xx >= size - px) & (xx <= size - px + pil_w) & (yy >= top_y) & (yy <= bot_y + int(size * 0.06))
    casing_mask[left_pil | right_pil] = 1.0
    left_flute = (xx >= px - pil_w + 3) & (xx <= px - 3) & (yy >= top_y + 4) & (yy <= bot_y + int(size * 0.05))
    right_flute = (xx >= size - px + 3) & (xx <= size - px + pil_w - 3) & (yy >= top_y + 4) & (yy <= bot_y + int(size * 0.05))
    carving_relief[left_flute | right_flute] = 0.70

    # Kokoshnik / triangular carved crown pediment
    crown_x0 = float(px - pil_w - 6)
    crown_x1 = float(size - px + pil_w + 6)
    crown_peak_y = float(int(size * 0.02))
    crown_base_y = float(top_y + int(size * 0.05))
    half_span = max(1.0, 0.5 * (crown_x1 - crown_x0))
    slope_y = crown_peak_y + (float(top_y + 4) - crown_peak_y) * (np.abs(xx - size * 0.5) / half_span)
    in_crown = (xx >= crown_x0) & (xx <= crown_x1) & (yy >= slope_y) & (yy <= crown_base_y)
    casing_mask[in_crown] = 1.0
    carving_relief[in_crown] = 0.86

    # Carved diamond medallion on crown
    cx, cy = float(size // 2), float(int(size * 0.085))
    r_d = max(5.0, size * 0.025)
    in_diamond = (np.abs(xx - cx) + np.abs(yy - cy)) <= r_d
    carving_relief[in_diamond] = 1.0

    # Lower carved sill apron (подзор) + scalloped drops
    apron_y0 = bot_y
    apron_y1 = int(size * 0.94)
    in_apron = (xx >= px - pil_w - 4) & (xx <= size - px + pil_w + 4) & (yy >= apron_y0) & (yy <= apron_y1)
    casing_mask[in_apron] = 1.0
    in_apron_inner = (xx >= px - pil_w) & (xx <= size - px + pil_w) & (yy >= apron_y0 + 3) & (yy <= apron_y1 - 3)
    carving_relief[in_apron_inner] = 0.82
    drop_h = max(3.0, size * 0.03)
    for k in range(7):
        sx = px + (size - 2 * px) * (k + 0.5) / 7.0
        drop_y_lim = apron_y1 + drop_h * (1.0 - np.abs(xx - sx) / 6.0)
        in_drop = (np.abs(xx - sx) <= 6.0) & (yy >= apron_y1) & (yy <= drop_y_lim)
        casing_mask[in_drop] = 1.0

    if shutters:
        # Carved wooden shutters flanking pilasters
        sw = max(8, int(size * 0.065))
        l_shut = (xx >= px - pil_w - sw) & (xx <= px - pil_w - 1) & (yy >= top_y + int(size * 0.06)) & (yy <= bot_y - 2)
        r_shut = (xx >= size - px + pil_w + 1) & (xx <= size - px + pil_w + sw) & (yy >= top_y + int(size * 0.06)) & (yy <= bot_y - 2)
        casing_mask[l_shut | r_shut] = 1.0
        slat_step = max(6, size // 28)
        in_louver_y = ((yy - (top_y + int(size * 0.10))) % slat_step) < 3.0
        l_louv = (xx >= px - pil_w - sw + 3) & (xx <= px - pil_w - 4) & (yy >= top_y + int(size * 0.10)) & (yy <= bot_y - 6) & in_louver_y
        r_louv = (xx >= size - px + pil_w + 4) & (xx <= size - px + pil_w + sw - 3) & (yy >= top_y + int(size * 0.10)) & (yy <= bot_y - 6) & in_louver_y
        carving_relief[l_louv | r_louv] = 0.67

    # Apply subtle weathered accent on pediment/apron carving
    rng = _seeded_rng(seed_key + "_carve")
    grain = _periodic_fbm(size, size, ((16, 16, 0.5), (48, 48, 0.5)), rng)
    is_accent = carving_relief > 0.85
    c_r = np.where(is_accent, accent_rgb[0], casing_rgb[0]) + grain * 5.0
    c_g = np.where(is_accent, accent_rgb[1], casing_rgb[1]) + grain * 5.0
    c_b = np.where(is_accent, accent_rgb[2], casing_rgb[2]) + grain * 4.5

    m = casing_mask > 0.5
    albedo[m, 0] = c_r[m]
    albedo[m, 1] = c_g[m]
    albedo[m, 2] = c_b[m]
    height[m] = 0.92 + carving_relief[m] * 0.18
    rough[m] = 0.72 + grain[m] * 0.06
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
        # Concrete/corrugated balcony balustrade (bottom 72% solid parapet + top 28% rail/glass)
        parapet_y = int(size * 0.28)
        _fill_rect(albedo, 0, 0, size, parapet_y, (42.0, 46.0, 50.0))
        _fill_rect(rough, 0, 0, size, parapet_y, 0.12)
        _fill_rect(metal, 0, 0, size, parapet_y, 0.16)
        _fill_rect(height, 0, 0, size, parapet_y, 0.15)
        # Top handrail
        _fill_rect(albedo, 0, int(size * 0.06), size, int(size * 0.13), (68.0, 72.0, 74.0))
        _fill_rect(height, 0, int(size * 0.06), size, int(size * 0.13), 0.95)
        _fill_rect(rough, 0, int(size * 0.06), size, int(size * 0.13), 0.45)
        _fill_rect(metal, 0, int(size * 0.06), size, int(size * 0.13), 0.65)
        # Ribbed concrete/metal apron
        rib = _trapezoidal_ribs(size, ribs=12)[None, :]
        apron_h = size - parapet_y
        albedo[parapet_y:, :, 0] = door_rgb[0] + (rib - 0.5) * 14.0 + noise[parapet_y:] * 6.0
        albedo[parapet_y:, :, 1] = door_rgb[1] + (rib - 0.5) * 14.0 + noise[parapet_y:] * 6.0
        albedo[parapet_y:, :, 2] = door_rgb[2] + (rib - 0.5) * 13.0 + noise[parapet_y:] * 5.0
        height[parapet_y:, :] = 0.72 + np.broadcast_to(rib, (apron_h, size)) * 0.22
        rough[parapet_y:, :] = 0.78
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
        # Double steel leaf seam + intercom panel + house plaque
        mid = (dx0 + dx1) // 2 + int((dx1 - dx0) * 0.15)
        _fill_rect(albedo, mid - 2, dy0, mid + 2, dy1, (38.0, 40.0, 42.0))
        _fill_rect(height, mid - 2, dy0, mid + 2, dy1, 0.40)
        # Intercom keypad
        kx0, ky0 = mid + 8, int(size * 0.46)
        _fill_rect(albedo, kx0, ky0, kx0 + int(size * 0.06), ky0 + int(size * 0.10), (140.0, 142.0, 144.0))
        _fill_rect(metal, kx0, ky0, kx0 + int(size * 0.06), ky0 + int(size * 0.10), 0.75)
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
        _fill_rect(rough, dx0, dy0, dx1, dy1, 0.56)
        _fill_rect(metal, dx0, dy0, dx1, dy1, 0.48)
        mid = (dx0 + dx1) // 2
        _fill_rect(albedo, mid - 3, dy0, mid + 3, dy1, (36.0, 38.0, 38.0))
        _fill_rect(height, mid - 3, dy0, mid + 3, dy1, 0.35)
        # Vertical steel ribs on both gate leaves
        rib = _trapezoidal_ribs(dx1 - dx0, ribs=12)[None, :]
        albedo[dy0:dy1, dx0:dx1] += (rib[..., None] - 0.5) * 14.0
        height[dy0:dy1, dx0:dx1] += rib * 0.18
        # Padlock hasp
        _fill_rect(albedo, mid - 8, int(size * 0.52), mid + 8, int(size * 0.58), (88.0, 74.0, 62.0))

    return _clamp_u8(albedo), height, rough, metal


# ---------------------------------------------------------------------------
# Master Atlas Synthesizers (bld_atlas_facade, bld_atlas_strips, bld_atlas_fence)
# ---------------------------------------------------------------------------


def _synthesize_facade_atlas(
    atlas_size: int = DEFAULT_ATLAS_SIZE,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize ``bld_atlas_facade`` (windows, nalichniki, doors, balconies & 4 trims)."""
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
        (3, 1, _render_window_tile(inner, seed_key="win_shop_storefront", frame_rgb=(58.0, 62.0, 66.0), surround_rgb=(162.0, 158.0, 150.0), sill_rgb=(110.0, 110.0, 108.0), panes_x=3, curtain_style="blinds", storefront=True)),
        # Row 2
        (0, 2, _render_door_tile(inner, seed_key="door_apt_entrance", door_rgb=(74.0, 80.0, 74.0), frame_rgb=(56.0, 58.0, 56.0), surround_rgb=(148.0, 146.0, 140.0), kind="apt_entrance")),
        (1, 2, _render_door_tile(inner, seed_key="door_house_wood", door_rgb=(118.0, 90.0, 64.0), frame_rgb=(88.0, 68.0, 48.0), surround_rgb=(132.0, 108.0, 86.0), kind="house_wood")),
        (2, 2, _render_door_tile(inner, seed_key="door_garage_metal", door_rgb=(84.0, 96.0, 86.0), frame_rgb=(62.0, 66.0, 64.0), surround_rgb=(138.0, 136.0, 132.0), kind="garage_metal")),
        (3, 2, _render_door_tile(inner, seed_key="balcony_panel_concrete", door_rgb=(156.0, 154.0, 148.0), frame_rgb=(120.0, 120.0, 118.0), surround_rgb=(148.0, 148.0, 144.0), kind="balcony")),
    ]

    for col, row, (t_alb, t_h, t_r, t_m) in tiles:
        _pad_cell_into_atlas(albedo, t_alb, col, row, cell, gutter)
        _pad_cell_into_atlas(height, t_h, col, row, cell, gutter)
        _pad_cell_into_atlas(rough, t_r, col, row, cell, gutter)
        _pad_cell_into_atlas(metal, t_m, col, row, cell, gutter)

    # Row 3: 4 seamless-U horizontal trim bands
    band_h = cell // 4
    inner_bh = band_h - 2 * gutter
    row3_y = 3 * cell

    # 3.0 trim_nalichnik_eaves (carved scalloped bargeboard podzor)
    rng_tr = _seeded_rng("facade_trims")
    n_tr = _periodic_fbm(inner_bh, atlas_size, ((4, 32, 0.5), (12, 96, 0.5)), rng_tr)
    eave_alb = np.zeros((inner_bh, atlas_size, 3), dtype=np.float32)
    eave_alb[..., 0] = 198.0 + n_tr * 8.0
    eave_alb[..., 1] = 195.0 + n_tr * 8.0
    eave_alb[..., 2] = 186.0 + n_tr * 7.0
    eave_h = np.full((inner_bh, atlas_size), 0.75, dtype=np.float32) + n_tr * 0.08
    # Scalloped folk cutout motif along bottom third
    xx_sc = np.linspace(0.0, 32.0, atlas_size, endpoint=False, dtype=np.float32)[None, :]
    fx_sc = np.abs((xx_sc - np.floor(xx_sc)) - 0.5) * 2.0
    yy_sc = np.linspace(0.0, 1.0, inner_bh, dtype=np.float32)[:, None]
    scallop = (yy_sc > 0.55 + 0.30 * (1.0 - fx_sc))
    eave_alb[scallop] *= 0.45
    eave_h[scallop] = 0.25
    _place_band_into_atlas(albedo, _clamp_u8(eave_alb), row3_y + 0 * band_h, band_h, gutter)
    _place_band_into_atlas(height, eave_h, row3_y + 0 * band_h, band_h, gutter)
    _place_band_into_atlas(rough, np.full((inner_bh, atlas_size), 0.76, dtype=np.float32), row3_y + 0 * band_h, band_h, gutter)
    _place_band_into_atlas(metal, np.zeros((inner_bh, atlas_size), dtype=np.float32), row3_y + 0 * band_h, band_h, gutter)

    # 3.1 trim_concrete_cornice
    corn_alb = np.zeros((inner_bh, atlas_size, 3), dtype=np.float32)
    corn_grad = np.linspace(1.06, 0.84, inner_bh, dtype=np.float32)[:, None]
    corn_alb[..., 0] = (158.0 + n_tr * 9.0) * corn_grad
    corn_alb[..., 1] = (156.0 + n_tr * 9.0) * corn_grad
    corn_alb[..., 2] = (150.0 + n_tr * 8.0) * corn_grad
    corn_h = np.broadcast_to(np.linspace(0.95, 0.40, inner_bh, dtype=np.float32)[:, None], (inner_bh, atlas_size)).copy()
    _place_band_into_atlas(albedo, _clamp_u8(corn_alb), row3_y + 1 * band_h, band_h, gutter)
    _place_band_into_atlas(height, corn_h, row3_y + 1 * band_h, band_h, gutter)
    _place_band_into_atlas(rough, np.full((inner_bh, atlas_size), 0.86, dtype=np.float32), row3_y + 1 * band_h, band_h, gutter)
    _place_band_into_atlas(metal, np.zeros((inner_bh, atlas_size), dtype=np.float32), row3_y + 1 * band_h, band_h, gutter)

    # 3.2 trim_metal_canopy (dark painted corrugated kozyrek)
    rib_c = _trapezoidal_ribs(atlas_size, ribs=24)[None, :]
    can_alb = np.zeros((inner_bh, atlas_size, 3), dtype=np.float32)
    can_alb[..., 0] = 66.0 + rib_c * 14.0 + n_tr * 5.0
    can_alb[..., 1] = 72.0 + rib_c * 14.0 + n_tr * 5.0
    can_alb[..., 2] = 76.0 + rib_c * 14.0 + n_tr * 5.0
    _place_band_into_atlas(albedo, _clamp_u8(can_alb), row3_y + 2 * band_h, band_h, gutter)
    _place_band_into_atlas(height, 0.5 + np.broadcast_to(rib_c, (inner_bh, atlas_size)) * 0.4, row3_y + 2 * band_h, band_h, gutter)
    _place_band_into_atlas(rough, np.full((inner_bh, atlas_size), 0.48, dtype=np.float32), row3_y + 2 * band_h, band_h, gutter)
    _place_band_into_atlas(metal, np.full((inner_bh, atlas_size), 0.55, dtype=np.float32), row3_y + 2 * band_h, band_h, gutter)

    # 3.3 trim_porch_steps (3 horizontal concrete step treads)
    step_y = np.linspace(0.0, 3.0, inner_bh, endpoint=False, dtype=np.float32)[:, None]
    sfy = step_y - np.floor(step_y)
    step_shade = np.where(sfy < 0.25, 0.72, 0.96)
    step_alb = np.zeros((inner_bh, atlas_size, 3), dtype=np.float32)
    step_alb[..., 0] = (132.0 + n_tr * 10.0) * step_shade
    step_alb[..., 1] = (130.0 + n_tr * 10.0) * step_shade
    step_alb[..., 2] = (124.0 + n_tr * 9.0) * step_shade
    _place_band_into_atlas(albedo, _clamp_u8(step_alb), row3_y + 3 * band_h, band_h, gutter)
    _place_band_into_atlas(height, np.broadcast_to(step_shade, (inner_bh, atlas_size)).copy(), row3_y + 3 * band_h, band_h, gutter)
    _place_band_into_atlas(rough, np.full((inner_bh, atlas_size), 0.88, dtype=np.float32), row3_y + 3 * band_h, band_h, gutter)
    _place_band_into_atlas(metal, np.zeros((inner_bh, atlas_size), dtype=np.float32), row3_y + 3 * band_h, band_h, gutter)

    # Note: discrete cells do not wrap across each other, while Row 3 wraps X
    normal = _height_to_normal(height, strength=2.3, wrap_x=True, wrap_y=False)
    return albedo, normal, _clamp_u8(np.clip(rough, 0.04, 0.98) * 255.0), _clamp_u8(np.clip(metal, 0.0, 1.0) * 255.0)


def _synthesize_strips_atlas(
    atlas_size: int = DEFAULT_ATLAS_SIZE,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize ``bld_atlas_strips`` (8 seamless-U horizontal 1-storey facade strips)."""
    albedo = np.zeros((atlas_size, atlas_size, 3), dtype=np.uint8)
    height = np.full((atlas_size, atlas_size), 0.75, dtype=np.float32)
    rough = np.full((atlas_size, atlas_size), 0.85, dtype=np.float32)
    metal = np.zeros((atlas_size, atlas_size), dtype=np.float32)

    band_h = atlas_size // 8
    gutter = max(1, (ATLAS_GUTTER_PX * atlas_size) // DEFAULT_ATLAS_SIZE)
    inner_bh = band_h - 2 * gutter
    bay_w = atlas_size // 4

    # Prepare wall tile substrates sized to inner_bh (1 storey) and tiled horizontally
    brick_kh_a, brick_kh_n, brick_kh_r = _synth_brick(inner_bh, seed_key="strip_kh", brick_rgb=(164.0, 126.0, 102.0), mortar_rgb=(172.0, 164.0, 148.0), variation=(12.0, 10.0, 8.0), soot_strength=0.12)
    brick_in_a, _, brick_in_r = _synth_brick(inner_bh, seed_key="strip_in", brick_rgb=(132.0, 82.0, 68.0), mortar_rgb=(148.0, 140.0, 130.0), variation=(13.0, 8.0, 7.0), soot_strength=0.22)
    brick_co_a, _, brick_co_r = _synth_brick(inner_bh, seed_key="strip_co", brick_rgb=(142.0, 92.0, 72.0), mortar_rgb=(156.0, 148.0, 136.0), variation=(12.0, 8.0, 6.0), soot_strength=0.10)
    panel_a, _, panel_r = _synth_concrete_panel(inner_bh, "strip_panel")
    plaster_a, _, plaster_r = _synth_plaster_civic(inner_bh, "strip_plaster")
    wood_nat_a, _, wood_nat_r = _synth_wood_clapboard(inner_bh, seed_key="strip_wood_nat", base_rgb=(138.0, 110.0, 82.0), planks=10, paint_wear=0.05)
    wood_sage_a, _, wood_sage_r = _synth_wood_clapboard(inner_bh, seed_key="strip_wood_sage", base_rgb=(104.0, 122.0, 98.0), planks=10, paint_wear=0.20)

    def _tile_h(tile: NDArray[np.uint8]) -> NDArray[np.uint8]:
        reps = math.ceil(atlas_size / tile.shape[1])
        return np.tile(tile, (1, reps, 1) if tile.ndim == 3 else (1, reps))[:, :atlas_size]

    strip_configs = (
        ("strip_khrushchevka_brick", brick_kh_a, brick_kh_r, "apt_wood"),
        ("strip_brezhnevka_panel", panel_a, panel_r, "apt_pvc"),
        ("strip_industrial_brick", brick_in_a, brick_in_r, "industrial"),
        ("strip_civic_plaster", plaster_a, plaster_r, "apt_pvc"),
        ("strip_commercial_shop", plaster_a, plaster_r, "storefront"),
        ("strip_izba_wood_white", wood_nat_a, wood_nat_r, "nalichnik_white"),
        ("strip_izba_painted_sage", wood_sage_a, wood_sage_r, "nalichnik_blue"),
        ("strip_izba_brick_cottage", brick_co_a, brick_co_r, "apt_wood"),
    )

    curtains = ("split", "lace", "blinds", "split")
    for idx, (sname, sub_a, sub_r, win_kind) in enumerate(strip_configs):
        band_a = _tile_h(sub_a).copy()
        band_r = _tile_h(sub_r).astype(np.float32) / 255.0
        band_h_arr = np.full((inner_bh, atlas_size), 0.78, dtype=np.float32)
        band_m = np.zeros((inner_bh, atlas_size), dtype=np.float32)

        # Architectural storey depth: belt courses, panel seams, and civic pilasters
        if sname == "strip_khrushchevka_brick":
            # Pale silicate belt course under sills & upper lintel header
            b0, b1 = int(inner_bh * 0.76), int(inner_bh * 0.88)
            band_a[b0:b1, :, 0] = np.clip(band_a[b0:b1, :, 0].astype(np.float32) * 0.65 + 68.0, 0, 255).astype(np.uint8)
            band_a[b0:b1, :, 1] = np.clip(band_a[b0:b1, :, 1].astype(np.float32) * 0.65 + 64.0, 0, 255).astype(np.uint8)
            band_a[b0:b1, :, 2] = np.clip(band_a[b0:b1, :, 2].astype(np.float32) * 0.65 + 56.0, 0, 255).astype(np.uint8)
            band_h_arr[b0:b1, :] = 0.88
        elif sname == "strip_brezhnevka_panel":
            # Top floor slab cornice seam + subtle sage-taupe spandrel band under windows
            sp0, sp1 = int(inner_bh * 0.76), inner_bh
            band_a[sp0:sp1, :, 0] = np.clip(band_a[sp0:sp1, :, 0].astype(np.float32) * 0.86, 0, 255).astype(np.uint8)
            band_a[sp0:sp1, :, 1] = np.clip(band_a[sp0:sp1, :, 1].astype(np.float32) * 0.88, 0, 255).astype(np.uint8)
            band_a[sp0:sp1, :, 2] = np.clip(band_a[sp0:sp1, :, 2].astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
            band_a[: max(2, inner_bh // 24), :] = (92, 92, 90)
            band_h_arr[: max(2, inner_bh // 24), :] = 0.35
        elif sname == "strip_civic_plaster":
            # Lighter cream cornice trim & bay pilasters for Russian civic/historic facades
            c_h = max(3, int(inner_bh * 0.08))
            band_a[:c_h, :] = (204, 196, 176)
            band_h_arr[:c_h, :] = 0.94
            pil_w = max(4, bay_w // 10)
            for bay in range(4):
                px0 = bay * bay_w
                band_a[:, px0 : px0 + pil_w] = (198, 188, 166)
                band_h_arr[:, px0 : px0 + pil_w] = 0.90
        elif sname == "strip_commercial_shop":
            # Darker weathered stone/granite ground-floor contrast band + top fascia cornice
            band_a[:, :, 0] = np.clip(band_a[:, :, 0].astype(np.float32) * 0.46 + 14.0, 0, 255).astype(np.uint8)
            band_a[:, :, 1] = np.clip(band_a[:, :, 1].astype(np.float32) * 0.48 + 14.0, 0, 255).astype(np.uint8)
            band_a[:, :, 2] = np.clip(band_a[:, :, 2].astype(np.float32) * 0.50 + 16.0, 0, 255).astype(np.uint8)
            c_h = max(3, int(inner_bh * 0.09))
            band_a[:c_h, :] = (132, 128, 120)
            band_h_arr[:c_h, :] = 0.94
            pil_w = max(5, bay_w // 8)
            for bay in range(4):
                px0 = bay * bay_w
                band_a[:, px0 : px0 + pil_w] = (78, 76, 72)
                band_h_arr[:, px0 : px0 + pil_w] = 0.92

        win_w = int(bay_w * (0.72 if win_kind == "storefront" else 0.42))
        win_h = int(inner_bh * (0.78 if win_kind in {"storefront", "industrial"} else 0.56))
        win_sz = min(win_w, win_h)
        wy0 = int(inner_bh * (0.12 if win_kind == "storefront" else 0.20))

        for bay in range(4):
            wx0 = bay * bay_w + (bay_w - win_sz) // 2
            c_style = curtains[(bay + idx) % len(curtains)]
            if win_kind == "apt_pvc":
                wa, wh, wr, wm = _render_window_tile(win_sz, seed_key=f"{sname}_{bay}", frame_rgb=(210.0, 208.0, 204.0), surround_rgb=(150.0, 150.0, 146.0), sill_rgb=(162.0, 165.0, 168.0), panes_x=2, curtain_style=c_style)
            elif win_kind == "apt_wood":
                wa, wh, wr, wm = _render_window_tile(win_sz, seed_key=f"{sname}_{bay}", frame_rgb=(194.0, 188.0, 174.0), surround_rgb=(168.0, 156.0, 138.0), sill_rgb=(150.0, 152.0, 154.0), panes_x=3, has_transom=True, curtain_style=c_style)
            elif win_kind == "industrial":
                wa, wh, wr, wm = _render_window_tile(win_sz, seed_key=f"{sname}_{bay}", frame_rgb=(64.0, 66.0, 68.0), surround_rgb=(122.0, 62.0, 48.0), sill_rgb=(110.0, 108.0, 104.0), panes_x=3, arched=True, curtain_style="none")
            elif win_kind == "storefront":
                wa, wh, wr, wm = _render_window_tile(win_sz, seed_key=f"{sname}_{bay}", frame_rgb=(58.0, 62.0, 66.0), surround_rgb=(168.0, 158.0, 142.0), sill_rgb=(110.0, 110.0, 108.0), panes_x=3, curtain_style="blinds", storefront=True)
            elif win_kind == "nalichnik_white":
                wa, wh, wr, wm = _render_nalichnik_tile(win_sz, seed_key=f"{sname}_{bay}", casing_rgb=(204.0, 200.0, 192.0), accent_rgb=(184.0, 180.0, 170.0), surround_rgb=(138.0, 110.0, 82.0))
            else:  # nalichnik_blue
                wa, wh, wr, wm = _render_nalichnik_tile(win_sz, seed_key=f"{sname}_{bay}", casing_rgb=(112.0, 144.0, 162.0), accent_rgb=(204.0, 202.0, 196.0), surround_rgb=(104.0, 122.0, 98.0))

            band_a[wy0 : wy0 + win_sz, wx0 : wx0 + win_sz] = wa
            band_h_arr[wy0 : wy0 + win_sz, wx0 : wx0 + win_sz] = wh
            band_r[wy0 : wy0 + win_sz, wx0 : wx0 + win_sz] = wr
            band_m[wy0 : wy0 + win_sz, wx0 : wx0 + win_sz] = wm

        y0 = idx * band_h
        _place_band_into_atlas(albedo, band_a, y0, band_h, gutter)
        _place_band_into_atlas(height, band_h_arr, y0, band_h, gutter)
        _place_band_into_atlas(rough, band_r, y0, band_h, gutter)
        _place_band_into_atlas(metal, band_m, y0, band_h, gutter)

    normal = _height_to_normal(height, strength=2.2, wrap_x=True, wrap_y=False)
    return albedo, normal, _clamp_u8(np.clip(rough, 0.04, 0.98) * 255.0), _clamp_u8(np.clip(metal, 0.0, 1.0) * 255.0)


def _synthesize_fence_atlas(
    width: int = DEFAULT_FENCE_WIDTH,
    height_px: int = DEFAULT_FENCE_HEIGHT,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize ``bld_atlas_fence`` (8 seamless-U fence/gate bands + opacity cutout)."""
    albedo = np.zeros((height_px, width, 3), dtype=np.uint8)
    height = np.full((height_px, width), 0.70, dtype=np.float32)
    rough = np.full((height_px, width), 0.80, dtype=np.float32)
    metal = np.zeros((height_px, width), dtype=np.float32)
    opacity = np.full((height_px, width), 255, dtype=np.uint8)

    band_h = height_px // 8
    gutter = max(1, (ATLAS_GUTTER_PX * height_px) // DEFAULT_FENCE_HEIGHT)
    inner_bh = band_h - 2 * gutter

    def _picket_band(seed_key: str, picket_rgb: tuple[float, float, float], rail_rgb: tuple[float, float, float]) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
        rng = _seeded_rng(seed_key)
        grain = _periodic_fbm(inner_bh, width, ((4, 32, 0.5), (10, 96, 0.5)), rng)
        pickets = 16
        xx = np.linspace(0.0, float(pickets), width, endpoint=False, dtype=np.float32)[None, :]
        pidx = np.floor(xx).astype(np.int32)
        fx = xx - pidx
        yy = np.linspace(0.0, 1.0, inner_bh, dtype=np.float32)[:, None]

        # Pointed picket top profile
        cx_dist = np.abs(fx - 0.5)
        is_picket_x = cx_dist < 0.34
        tip_y = 0.04 + (cx_dist / 0.34) * 0.08
        is_picket = is_picket_x & (yy >= tip_y)
        is_rail = ((yy >= 0.24) & (yy <= 0.34)) | ((yy >= 0.74) & (yy <= 0.84))
        solid = is_picket | is_rail

        jitter = rng.uniform(-8.0, 8.0, size=(pickets,)).astype(np.float32)[pidx % pickets]
        alb = np.zeros((inner_bh, width, 3), dtype=np.float32)
        alb[..., 0] = np.where(is_picket, picket_rgb[0] + jitter + grain * 9.0, rail_rgb[0] + grain * 6.0)
        alb[..., 1] = np.where(is_picket, picket_rgb[1] + jitter * 0.9 + grain * 8.0, rail_rgb[1] + grain * 5.5)
        alb[..., 2] = np.where(is_picket, picket_rgb[2] + jitter * 0.8 + grain * 7.0, rail_rgb[2] + grain * 5.0)
        # Keep non-opaque pixels tinted cleanly so mipmap blending never darkens edges
        h_arr = np.where(is_picket, 0.85, np.where(is_rail, 0.55, 0.50)).astype(np.float32) + grain * 0.06
        r_arr = np.full((inner_bh, width), 0.84, dtype=np.float32) + grain * 0.04
        m_arr = np.zeros((inner_bh, width), dtype=np.float32)
        op_arr = np.where(solid, 255, 0).astype(np.uint8)
        return _clamp_u8(alb), h_arr, r_arr, m_arr, op_arr

    def _profnastil_band(seed_key: str, base_rgb: tuple[float, float, float], metal_val: float, rough_val: float) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
        rng = _seeded_rng(seed_key)
        rib = _trapezoidal_ribs(width, ribs=16)[None, :]
        weath = _periodic_fbm(inner_bh, width, ((3, 6, 0.6), (10, 24, 0.4)), rng)
        yy = np.linspace(0.0, 1.0, inner_bh, dtype=np.float32)[:, None]
        splash = np.clip((yy - 0.82) / 0.18, 0.0, 1.0) * 0.25
        top_cap = (yy < 0.04)

        alb = np.zeros((inner_bh, width, 3), dtype=np.float32)
        hi = (rib - 0.5) * 16.0 + weath * 7.0
        alb[..., 0] = (base_rgb[0] + hi) * (1.0 - splash) + 88.0 * splash
        alb[..., 1] = (base_rgb[1] + hi) * (1.0 - splash) + 82.0 * splash
        alb[..., 2] = (base_rgb[2] + hi) * (1.0 - splash) + 72.0 * splash
        alb[np.broadcast_to(top_cap, (inner_bh, width))] = (76.0, 80.0, 82.0)

        h_arr = np.broadcast_to(rib, (inner_bh, width)).copy() * 0.85 + 0.10
        h_arr[np.broadcast_to(top_cap, (inner_bh, width))] = 0.98
        r_arr = np.full((inner_bh, width), rough_val, dtype=np.float32) + splash * 0.35 + weath * 0.05
        m_arr = np.full((inner_bh, width), metal_val, dtype=np.float32) * (1.0 - splash)
        op_arr = np.full((inner_bh, width), 255, dtype=np.uint8)
        return _clamp_u8(alb), h_arr, r_arr, m_arr, op_arr

    def _po2_concrete_band(seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
        """Classic Soviet PO-2 precast diamond-waffle concrete fence slab (2 panels)."""
        rng = _seeded_rng(seed_key)
        grain = _periodic_fbm(inner_bh, width, ((8, 16, 0.5), (28, 64, 0.5)), rng)
        weath = _periodic_fbm(inner_bh, width, ((3, 6, 0.6), (7, 14, 0.4)), rng)
        xx = np.linspace(0.0, 2.0, width, endpoint=False, dtype=np.float32)[None, :]
        fx = xx - np.floor(xx)
        yy = np.linspace(0.0, 1.0, inner_bh, dtype=np.float32)[:, None]

        # Post + outer perimeter frame
        in_panel = (fx > 0.06) & (fx < 0.94) & (yy > 0.09) & (yy < 0.89)
        # 4x3 grid of pyramidal diamond reliefs inside each panel
        dx = ((fx - 0.06) / 0.88) * 4.0
        dy = ((yy - 0.09) / 0.80) * 3.0
        ux = np.abs((dx - np.floor(dx)) - 0.5) * 2.0
        uy = np.abs((dy - np.floor(dy)) - 0.5) * 2.0
        pyramid = np.clip(1.0 - np.maximum(ux, uy), 0.0, 1.0)
        relief = np.where(in_panel, 0.35 + 0.60 * pyramid, 0.88)

        damp = 1.0 - np.clip((yy - 0.78) / 0.22, 0.0, 1.0) * 0.20
        base = (138.0 + (relief - 0.6) * 22.0 + grain * 8.0 + weath * 7.0) * damp
        alb = np.stack((base + 1.0, base + 1.0, base - 2.0), axis=-1)
        r_arr = np.full((inner_bh, width), 0.90, dtype=np.float32) + grain * 0.04
        m_arr = np.zeros((inner_bh, width), dtype=np.float32)
        op_arr = np.full((inner_bh, width), 255, dtype=np.uint8)
        return _clamp_u8(alb), relief + grain * 0.05, r_arr, m_arr, op_arr

    def _gate_band(seed_key: str) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
        """Double-leaf driveway gate (0..0.7) + pedestrian wicket (0.7..1.0)."""
        rng = _seeded_rng(seed_key)
        rib = _trapezoidal_ribs(width, ribs=18)[None, :]
        weath = _periodic_fbm(inner_bh, width, ((4, 8, 0.5), (16, 32, 0.5)), rng)
        xx = np.linspace(0.0, 1.0, width, endpoint=False, dtype=np.float32)[None, :]
        yy = np.linspace(0.0, 1.0, inner_bh, dtype=np.float32)[:, None]

        # Frame stiles & seams at 0.0, 0.35, 0.70, 0.98
        seam = (xx < 0.015) | (np.abs(xx - 0.35) < 0.012) | (np.abs(xx - 0.70) < 0.015) | (xx > 0.985)
        frame = seam | (yy < 0.06) | (yy > 0.94)
        alb = np.zeros((inner_bh, width, 3), dtype=np.float32)
        hi = (rib - 0.5) * 14.0 + weath * 6.0
        alb[..., 0] = np.where(frame, 62.0, 68.0 + hi)
        alb[..., 1] = np.where(frame, 66.0, 82.0 + hi)
        alb[..., 2] = np.where(frame, 64.0, 70.0 + hi)
        h_arr = np.where(frame, 0.92, 0.45 + rib * 0.38).astype(np.float32)
        r_arr = np.full((inner_bh, width), 0.54, dtype=np.float32)
        m_arr = np.full((inner_bh, width), 0.35, dtype=np.float32)
        op_arr = np.full((inner_bh, width), 255, dtype=np.uint8)
        return _clamp_u8(alb), h_arr, r_arr, m_arr, op_arr

    # Solid weathered wood band reusing clapboard/vertical boards
    rng_ws = _seeded_rng("fence_wood_solid")
    ws_xx = np.linspace(0.0, 14.0, width, endpoint=False, dtype=np.float32)[None, :]
    ws_idx = np.floor(ws_xx).astype(np.int32)
    ws_fx = ws_xx - ws_idx
    ws_gap = np.clip(np.minimum(ws_fx, 1.0 - ws_fx) / 0.05, 0.0, 1.0)
    ws_grain = _periodic_fbm(inner_bh, width, ((4, 32, 0.5), (12, 96, 0.5)), rng_ws)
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
    ws_r = np.full((inner_bh, width), 0.86, dtype=np.float32)
    ws_m = np.zeros((inner_bh, width), dtype=np.float32)
    ws_op = np.full((inner_bh, width), 255, dtype=np.uint8)

    bands = (
        _picket_band("fence_wood_picket", (128.0, 110.0, 90.0), (104.0, 88.0, 72.0)),
        _picket_band("fence_wood_picket_painted", (108.0, 122.0, 104.0), (96.0, 106.0, 92.0)),
        (ws_alb, ws_h, ws_r, ws_m, ws_op),
        _profnastil_band("fence_profnastil_green", (60.0, 82.0, 63.0), 0.22, 0.50),
        _profnastil_band("fence_profnastil_red", (104.0, 58.0, 52.0), 0.22, 0.50),
        _profnastil_band("fence_profnastil_galv", (126.0, 130.0, 134.0), 0.78, 0.42),
        _po2_concrete_band("fence_concrete_po2"),
        _gate_band("fence_gate_wood_metal"),
    )

    for idx, (b_alb, b_h, b_r, b_m, b_op) in enumerate(bands):
        y0 = idx * band_h
        _place_band_into_atlas(albedo, b_alb, y0, band_h, gutter)
        _place_band_into_atlas(height, b_h, y0, band_h, gutter)
        _place_band_into_atlas(rough, b_r, y0, band_h, gutter)
        _place_band_into_atlas(metal, b_m, y0, band_h, gutter)
        _place_band_into_atlas(opacity, b_op, y0, band_h, gutter)

    normal = _height_to_normal(height, strength=2.3, wrap_x=True, wrap_y=False)
    return albedo, normal, _clamp_u8(np.clip(rough, 0.10, 0.98) * 255.0), _clamp_u8(np.clip(metal, 0.0, 1.0) * 255.0), opacity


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
    selected_keys = list(materials) if materials is not None else list(BUILDING_MATERIALS.keys())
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
        surface_specs["bld_brick_industrial"] = (*_synth_brick(tex_size, seed_key="bld_brick_industrial", brick_rgb=(132.0, 82.0, 68.0), mortar_rgb=(148.0, 140.0, 130.0), variation=(13.0, 8.0, 7.0), soot_strength=0.22), None)
    if "bld_brick_khrushchevka" in selected_set:
        surface_specs["bld_brick_khrushchevka"] = (*_synth_brick(tex_size, seed_key="bld_brick_khrushchevka", brick_rgb=(164.0, 126.0, 102.0), mortar_rgb=(172.0, 164.0, 148.0), variation=(12.0, 10.0, 8.0), soot_strength=0.12), None)
    if "bld_brick_residential" in selected_set:
        surface_specs["bld_brick_residential"] = (*_synth_brick(tex_size, seed_key="bld_brick_residential", brick_rgb=(136.0, 90.0, 74.0), mortar_rgb=(150.0, 144.0, 134.0), variation=(11.0, 8.0, 6.0), soot_strength=0.10), None)
    if "bld_concrete_panel" in selected_set:
        surface_specs["bld_concrete_panel"] = (*_synth_concrete_panel(tex_size, "bld_concrete_panel"), None)
    if "bld_plaster_civic" in selected_set:
        surface_specs["bld_plaster_civic"] = (*_synth_plaster_civic(tex_size, "bld_plaster_civic"), None)
    if "bld_wood_wall" in selected_set:
        surface_specs["bld_wood_wall"] = (*_synth_wood_clapboard(tex_size, seed_key="bld_wood_wall", base_rgb=(134.0, 108.0, 82.0), paint_wear=0.06), None)
    if "bld_wood_sage" in selected_set:
        surface_specs["bld_wood_sage"] = (*_synth_wood_clapboard(tex_size, seed_key="bld_wood_sage", base_rgb=(104.0, 120.0, 98.0), paint_wear=0.20), None)
    if "bld_wood_ochre" in selected_set:
        surface_specs["bld_wood_ochre"] = (*_synth_wood_clapboard(tex_size, seed_key="bld_wood_ochre", base_rgb=(150.0, 128.0, 90.0), paint_wear=0.20), None)
    if "bld_wood_blue" in selected_set:
        surface_specs["bld_wood_blue"] = (*_synth_wood_clapboard(tex_size, seed_key="bld_wood_blue", base_rgb=(102.0, 120.0, 134.0), paint_wear=0.20), None)
    if "bld_wood_shed" in selected_set:
        surface_specs["bld_wood_shed"] = (*_synth_wood_shed(tex_size, "bld_wood_shed"), None)
    if "bld_plinth_stone" in selected_set:
        surface_specs["bld_plinth_stone"] = (*_synth_plinth_stone(tex_size, "bld_plinth_stone"), None)
    if "bld_courtyard_pad" in selected_set:
        surface_specs["bld_courtyard_pad"] = (*_synth_courtyard_pad(tex_size, "bld_courtyard_pad"), None)
    if "bld_roof_slate" in selected_set:
        surface_specs["bld_roof_slate"] = (*_synth_roof_slate(tex_size, "bld_roof_slate"), None)
    if "bld_roof_metal" in selected_set:
        surface_specs["bld_roof_metal"] = _synth_roof_profnastil(tex_size, seed_key="bld_roof_metal", base_rgb=(124.0, 130.0, 135.0), metallic_val=0.78, rough_base=0.42)
    if "bld_roof_metal_green" in selected_set:
        surface_specs["bld_roof_metal_green"] = _synth_roof_profnastil(tex_size, seed_key="bld_roof_metal_green", base_rgb=(60.0, 82.0, 62.0), metallic_val=0.25, rough_base=0.50)
    if "bld_roof_metal_red" in selected_set:
        surface_specs["bld_roof_metal_red"] = _synth_roof_profnastil(tex_size, seed_key="bld_roof_metal_red", base_rgb=(110.0, 72.0, 66.0), metallic_val=0.25, rough_base=0.50)
    if "bld_roof_tar" in selected_set:
        surface_specs["bld_roof_tar"] = (*_synth_roof_tar(tex_size, "bld_roof_tar"), None)

    for key, (alb, nm, rgh, met) in surface_specs.items():
        spec = BUILDING_MATERIALS[key]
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

    if "bld_atlas_strips" in selected_set:
        s_alb, s_nm, s_r, s_m = _synthesize_strips_atlas(atlas_size)
        _emit("t_bld_atlas_strips_b.color.png", s_alb)
        _emit("t_bld_atlas_strips_nm.normal.png", s_nm)
        _emit("t_bld_atlas_strips_r.data.png", s_r)
        _emit("t_bld_atlas_strips_m.data.png", s_m)

    if "bld_atlas_fence" in selected_set:
        fw = max(256, atlas_size // 2)
        fh = max(512, atlas_size)
        fe_alb, fe_nm, fe_r, fe_m, fe_op = _synthesize_fence_atlas(fw, fh)
        _emit("t_bld_atlas_fence_b.color.png", fe_alb)
        _emit("t_bld_atlas_fence_nm.normal.png", fe_nm)
        _emit("t_bld_atlas_fence_r.data.png", fe_r)
        _emit("t_bld_atlas_fence_m.data.png", fe_m)
        _emit("t_bld_atlas_fence_o.data.png", fe_op)

    return written


def build_building_materials_json(
    level_id: str,
    extra_materials: Sequence[str] = (),
) -> dict[str, Any]:
    """Generate BeamNG Material v1.5 datablocks for all building & atlas materials."""
    materials_dict: dict[str, Any] = {}

    for key, spec in BUILDING_MATERIALS.items():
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

        entry: dict[str, Any] = {
            "name": key,
            "mapTo": key,
            "class": "Material",
            "persistentId": spec.persistent_id(),
            "Stages": [stage, {}, {}, {}],
            "annotation": "BUILDINGS",
            "groundType": spec.ground_type,
            "materialTag0": "beamng",
            "materialTag1": "building",
            "materialTag2": "ivanovo2beam",
            "translucentBlendOp": "None",
            "version": 1.5,
        }
        if spec.alpha_test:
            entry["alphaTest"] = True
            entry["alphaRef"] = spec.alpha_ref
        if spec.double_sided:
            entry["doubleSided"] = True
        materials_dict[key] = entry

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
