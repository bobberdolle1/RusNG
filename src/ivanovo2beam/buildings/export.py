"""Building generation: OSM footprints in, BeamNG meshes and objects out.

Design:
1. Spatial Chunk Batching (Default):
   Batches buildings into 500m x 500m sector `.dae` files
   (`art/shapes/buildings/chunk_<ix>_<iy>.dae`) with `meshCulling: true` and
   `collisionType: "Visible Mesh Final"`. This cuts 14,000 separate TSStatic
   objects down to ~100 batched chunks with zero scaling shear and exact real-world
   footprints!
2. Slope Skirts:
   Wall skirts extend downwards on slopes (min -3.0m) to anchor buildings into
   hillsides (Plyos bluffs, Uvod riverbanks) so they never float.
3. Ivanovo Oblast Typology & PBR Materials:
   - Red-brick textile mills (БИМ, НИМ, Красная Талка) on industrial/brick;
   - Soviet panel blocks (Khrushchevkas <=5F brick, Brezhnevkas >=6F precast concrete);
   - Constructivist monuments & civic buildings (plaster/concrete);
   - Russian wooden houses (izbas with timber cladding & pitched roofs).
   Emits `levels/<id>/art/shapes/buildings/main.materials.json` referencing stock
   BeamNG textures so there is zero WarningMaterial.
4. Legacy / Standalone Archetype Support:
   Preserved for single-building instances or offline prototype testing.
"""

from __future__ import annotations

import json
import math
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from shapely import STRtree
from shapely.geometry import Point

from ivanovo2beam.beamng.level import stable_uuid
from ivanovo2beam.buildings.fences import (
    FenceSegment,
    build_road_keepout_geoms,
    emit_fence_segment_geometry,
    emit_yard_pad_geometry,
    generate_private_sector_yards,
)
from ivanovo2beam.buildings.footprints import (
    BUILDING_CLASSES,
    BuildingFootprint,
    building_class_for,
    filter_suppressed_buildings,
    select_priority_buildings,
)
from ivanovo2beam.buildings.grammar import BuildingGrammar, classify_building_grammar
from ivanovo2beam.buildings.mesh import (
    MeshBuilder,
    _centre,
    add_prism_collider,
    build_procedural_building_mesh,
    extrude_footprint,
    normalize_roof_shape,
    roof_height_for,
    write_dae,
)

try:
    from ivanovo2beam.buildings import materials as _bld_materials
except ImportError:  # pragma: no cover - standalone worktree fallback
    _bld_materials = None

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

    from numpy.typing import NDArray

#: Fixed UUID namespace for building materials.
_BUILDING_MATERIAL_NS = uuid.UUID("7a31b4e0-9112-4c28-98e6-1c8832a514d2")

#: Default spatial sector chunk size in metres.
DEFAULT_CHUNK_SIZE_M = 750.0

#: Hard maximum visual LOD0 triangles per exported building ``.dae`` chunk.
#: Keeps every ``.dae`` well below BeamNG 0.41's 256 MiB GPU page / bindless arena cap.
MAX_CHUNK_TRIS = 150_000

# Splitting DAEs limits individual allocations, not the resident vertex buffers.
# In BeamNG 0.41 the D3D12 byte arena is shared across level transitions (16 ×
# 256 MiB). A recessed bay costs ~25 triangles vs four on a flush facade.
# Budget bays, not buildings: a large apartment block can have 1,000+ bays.
_MAX_RECESSED_BAYS = 150_000
# Even flush windows and periodic fence posts compete with vehicle textures
# on regional levels. Keep the existing strip atlas and colliders on overflow.
_MAX_FLUSH_BAYS = 610_000
_MAX_DETAILED_FENCES = 12_000

#: Default Torque3D TrailingNumber pixel-size LOD thresholds (LOD0, LOD1, LOD2).
DEFAULT_LOD_THRESHOLDS: tuple[int, int, int] = (900, 320, 18)

#: Default nulldetail culling threshold in pixels.
DEFAULT_NULLDETAIL_PX = 6

#: Footprint area above which a building gets its own exact mesh in archetype mode.
UNIQUE_AREA_M2 = 1500.0

#: Number of archetype variants generated per building class.
VARIANTS_PER_CLASS = 4

#: Native BeamNG PBR texture sets for Ivanovo architectural typologies.
BUILDING_MATERIALS: dict[str, dict[str, Any]] = {
    "bld_brick_industrial": {
        "title": "Red-brick textile mills (BIM, NIM, Krasnaya Talka)",
        "groundType": "CONCRETE",
        "baseColorMap": "/assets/materials/tileable/brick/brick_plain/t_bricks_red_01_b.color.dds",
        "normalMap": "/assets/materials/tileable/brick/brick_plain/t_bricks_red_01_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/brick/brick_plain/t_bricks_red_01_r.data.dds",
        "baseColorFactor": [0.65, 0.25, 0.20, 1.0],
    },
    "bld_concrete_panel": {
        "title": "Soviet precast concrete panel blocks (Brezhnevkas >=6F)",
        "groundType": "CONCRETE",
        "baseColorMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_b.color.dds",
        "normalMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_r.data.dds",
        "baseColorFactor": [0.70, 0.70, 0.68, 1.0],
    },
    "bld_brick_khrushchevka": {
        "title": "Soviet brick blocks (Khrushchevkas <=5F)",
        "groundType": "CONCRETE",
        "baseColorMap": "/assets/materials/tileable/brick/ind_blockwall/t_concrete_cinderblock_01_b.color.dds",
        "normalMap": "/assets/materials/tileable/brick/ind_blockwall/t_concrete_cinderblock_01_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/brick/ind_blockwall/t_concrete_cinderblock_01_r.data.dds",
        "baseColorFactor": [0.72, 0.62, 0.54, 1.0],
    },
    "bld_plaster_civic": {
        "title": "Constructivist monuments and civic buildings (schools, clinics)",
        "groundType": "CONCRETE",
        "baseColorMap": "/assets/materials/tileable/plaster/m_plaster_float/t_plaster_float_b.color.dds",
        "normalMap": "/assets/materials/tileable/plaster/m_plaster_float/t_plaster_float_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/plaster/m_plaster_float/t_plaster_float_r.data.dds",
        "baseColorFactor": [0.78, 0.76, 0.72, 1.0],
    },
    "bld_wood_wall": {
        "title": "Russian wooden houses (izbas, private sector, Plyos merchants)",
        "groundType": "WOOD",
        "baseColorMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_b.color.dds",
        "normalMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_r.data.dds",
        "baseColorFactor": [0.60, 0.50, 0.40, 1.0],
    },
    "bld_wood_sage": {
        "title": "Muted sage-green painted wooden siding (Russian private houses & dachas)",
        "groundType": "WOOD",
        "baseColorMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_b.color.dds",
        "normalMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_r.data.dds",
        "baseColorFactor": [0.46, 0.55, 0.44, 1.0],
    },
    "bld_wood_ochre": {
        "title": "Muted warm ochre painted wooden siding (Russian private houses & dachas)",
        "groundType": "WOOD",
        "baseColorMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_b.color.dds",
        "normalMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_r.data.dds",
        "baseColorFactor": [0.66, 0.57, 0.41, 1.0],
    },
    "bld_wood_blue": {
        "title": "Faded slate-blue painted wooden siding (Russian village houses)",
        "groundType": "WOOD",
        "baseColorMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_b.color.dds",
        "normalMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_r.data.dds",
        "baseColorFactor": [0.48, 0.56, 0.62, 1.0],
    },
    "bld_wood_shed": {
        "title": "Weathered timber planks for sheds, barns and outbuildings",
        "groundType": "WOOD",
        "baseColorMap": "/assets/materials/tileable/wood/ut_bld_wood_old/t_ut_bld_wood_old_b.color.dds",
        "normalMap": "/assets/materials/tileable/wood/ut_bld_wood_old/t_ut_bld_wood_old_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/wood/ut_bld_wood_old/t_ut_bld_wood_old_r.data.dds",
        "baseColorFactor": [0.54, 0.48, 0.41, 1.0],
    },
    "bld_brick_residential": {
        "title": "Muted red-brown brick for Russian private houses and cottages",
        "groundType": "CONCRETE",
        "baseColorMap": "/assets/materials/tileable/brick/brick_plain/t_bricks_red_01_b.color.dds",
        "normalMap": "/assets/materials/tileable/brick/brick_plain/t_bricks_red_01_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/brick/brick_plain/t_bricks_red_01_r.data.dds",
        "baseColorFactor": [0.58, 0.36, 0.28, 1.0],
    },
    "bld_roof_tar": {
        "title": "Flat tar roof for apartment blocks and factories",
        "groundType": "ASPHALT",
        "baseColorMap": "/assets/materials/tileable/roofing/asphalt_roof/t_asphalt_roof_b.color.dds",
        "normalMap": "/assets/materials/tileable/roofing/asphalt_roof/t_asphalt_roof_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/roofing/asphalt_roof/t_asphalt_roof_r.data.dds",
        "baseColorFactor": [0.20, 0.20, 0.22, 1.0],
    },
    "bld_roof_slate": {
        "title": "Weathered grey slate (shifer) roofs for houses, sheds and churches",
        "groundType": "CONCRETE",
        "baseColorMap": "/assets/materials/tileable/roofing/t_slate_rooftiles_01/t_slate_rooftiles_01_b.color.dds",
        "normalMap": "/assets/materials/tileable/roofing/t_slate_rooftiles_01/t_slate_rooftiles_01_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/roofing/t_slate_rooftiles_01/t_slate_rooftiles_01_r.data.dds",
        "baseColorFactor": [0.40, 0.41, 0.44, 1.0],
    },
    "bld_roof_metal": {
        "title": "Galvanized sheet metal roofs for domestic and industrial buildings",
        "groundType": "METAL",
        "baseColorMap": "/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_b.color.dds",
        "normalMap": "/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_r.data.dds",
        "baseColorFactor": [0.45, 0.48, 0.52, 1.0],
    },
    "bld_roof_metal_green": {
        "title": "Muted forest-green metal roofing for Russian dachas and cottages",
        "groundType": "METAL",
        "baseColorMap": "/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_b.color.dds",
        "normalMap": "/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_r.data.dds",
        "baseColorFactor": [0.24, 0.35, 0.26, 1.0],
    },
    "bld_roof_metal_red": {
        "title": "Muted burgundy-terracotta metal roofing for Russian houses",
        "groundType": "METAL",
        "baseColorMap": "/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_b.color.dds",
        "normalMap": "/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/metal/m_si_metal_roof/t_si_metal_roof_r.data.dds",
        "baseColorFactor": [0.45, 0.25, 0.22, 1.0],
    },
    "bld_plinth_stone": {
        "title": "Foundation plinth (tsokol) stone/concrete masonry",
        "groundType": "CONCRETE",
        "baseColorMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_b.color.dds",
        "normalMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_r.data.dds",
        "baseColorFactor": [0.48, 0.47, 0.45, 1.0],
    },
    "bld_courtyard_pad": {
        "title": "Private-sector courtyard gravel/earth hardpack pad",
        "groundType": "GRAVEL",
        "baseColorMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_b.color.dds",
        "normalMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_r.data.dds",
        "baseColorFactor": [0.46, 0.43, 0.38, 1.0],
    },
    "bld_atlas_facade": {
        "title": "Russian facade detail atlas (windows, nalichniki, doors, balconies, trims)",
        "groundType": "CONCRETE",
        "baseColorMap": "/assets/materials/tileable/plaster/m_plaster_float/t_plaster_float_b.color.dds",
        "normalMap": "/assets/materials/tileable/plaster/m_plaster_float/t_plaster_float_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/plaster/m_plaster_float/t_plaster_float_r.data.dds",
        "baseColorFactor": [0.76, 0.74, 0.70, 1.0],
    },
    "bld_atlas_strips": {
        "title": "Russian 1-storey facade strip atlas for LOD1",
        "groundType": "CONCRETE",
        "baseColorMap": "/assets/materials/tileable/plaster/m_plaster_float/t_plaster_float_b.color.dds",
        "normalMap": "/assets/materials/tileable/plaster/m_plaster_float/t_plaster_float_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/plaster/m_plaster_float/t_plaster_float_r.data.dds",
        "baseColorFactor": [0.72, 0.70, 0.66, 1.0],
    },
    "bld_atlas_fence": {
        "title": "Russian private-sector fence & gate atlas (picket, profnastil, PO-2)",
        "groundType": "WOOD",
        "baseColorMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_b.color.dds",
        "normalMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_nm.normal.dds",
        "roughnessMap": "/assets/materials/tileable/wood/weatherboards/t_weatherboards_r.data.dds",
        "baseColorFactor": [0.58, 0.54, 0.48, 1.0],
    },
}

if _bld_materials is not None and hasattr(_bld_materials, "BUILDING_MATERIALS"):
    BUILDING_MATERIALS = _bld_materials.BUILDING_MATERIALS  # type: ignore[assignment]


_HOUSE_WALL_PALETTE: tuple[str, ...] = (
    "bld_wood_wall",
    "bld_wood_sage",
    "bld_wood_ochre",
    "bld_wood_blue",
    "bld_wood_wall",
    "bld_brick_residential",
)

_HOUSE_ROOF_PALETTE: tuple[str, ...] = (
    "bld_roof_slate",
    "bld_roof_metal",
    "bld_roof_metal_green",
    "bld_roof_metal_red",
    "bld_roof_slate",
)


def resolve_building_materials(footprint: BuildingFootprint) -> tuple[str, str]:
    """Return ``(wall_material, roof_material)`` for an Ivanovo building footprint."""
    mat_hint = (footprint.material or "").strip().lower()
    klass = footprint.klass
    oid = abs(int(footprint.osm_id))

    # 1. Wall material
    if klass == "industrial":
        wall_mat = "bld_brick_industrial"
    elif mat_hint in {"brick", "red_brick"}:
        wall_mat = (
            "bld_brick_residential"
            if klass in {"house", "yes"} and footprint.area_m2 <= 300.0
            else "bld_brick_industrial"
        )
    elif mat_hint in {"wood", "timber", "log"}:
        wall_mat = "bld_wood_shed" if klass == "shed" else "bld_wood_wall"
    elif mat_hint in {"concrete", "panel"}:
        wall_mat = "bld_concrete_panel"
    elif mat_hint in {"plaster", "stucco", "pebbledash"} or klass in {"school", "hospital", "commercial"}:
        wall_mat = "bld_plaster_civic"
    elif klass == "apartments":
        wall_mat = "bld_brick_khrushchevka" if footprint.levels <= 5.0 else "bld_concrete_panel"
    elif klass == "shed":
        wall_mat = "bld_wood_shed"
    elif klass == "garage":
        wall_mat = "bld_concrete_panel" if oid % 2 == 0 else "bld_brick_khrushchevka"
    elif klass == "house":
        wall_mat = _HOUSE_WALL_PALETTE[oid % len(_HOUSE_WALL_PALETTE)]
    elif klass == "yes":
        if footprint.area_m2 < 40.0:
            wall_mat = "bld_wood_shed"
        elif footprint.area_m2 <= 260.0 and footprint.levels <= 2.5:
            wall_mat = _HOUSE_WALL_PALETTE[oid % len(_HOUSE_WALL_PALETTE)]
        else:
            wall_mat = "bld_brick_khrushchevka" if footprint.levels <= 5.0 else "bld_plaster_civic"
    else:
        wall_mat = "bld_plaster_civic"

    # 2. Roof material
    roof_shape = normalize_roof_shape(footprint.roof_shape, building_class_for(klass).roof)
    if roof_shape == "flat" or klass in {"apartments", "hospital", "commercial"}:
        roof_mat = "bld_roof_tar"
    elif klass == "industrial":
        roof_mat = "bld_roof_metal" if oid % 2 == 0 else "bld_roof_tar"
    elif klass == "shed":
        roof_mat = "bld_roof_slate" if oid % 3 != 0 else "bld_roof_metal"
    elif klass in {"house", "yes", "church"}:
        roof_mat = _HOUSE_ROOF_PALETTE[oid % len(_HOUSE_ROOF_PALETTE)]
    else:
        roof_mat = "bld_roof_tar"

    return wall_mat, roof_mat


def build_building_materials_json(
    level_id: str,
    extra_materials: Sequence[str] = (),
) -> dict[str, Any]:
    """Generate BeamNG Material v1.5 datablocks for all building materials."""
    if _bld_materials is not None and hasattr(_bld_materials, "build_building_materials_json"):
        return _bld_materials.build_building_materials_json(level_id, extra_materials)

    materials_dict: dict[str, Any] = {}

    for key, spec in BUILDING_MATERIALS.items():
        stage: dict[str, Any] = {}
        if "baseColorMap" in spec:
            stage["baseColorMap"] = spec["baseColorMap"]
        elif "colorMap" in spec:
            stage["baseColorMap"] = spec["colorMap"]
        if "normalMap" in spec:
            stage["normalMap"] = spec["normalMap"]
        if "roughnessMap" in spec:
            stage["roughnessMap"] = spec["roughnessMap"]
        if "baseColorFactor" in spec:
            stage["baseColorFactor"] = list(spec["baseColorFactor"])

        mat_id = str(uuid.uuid5(_BUILDING_MATERIAL_NS, key))
        materials_dict[key] = {
            "name": key,
            "mapTo": key,
            "class": "Material",
            "persistentId": mat_id,
            "Stages": [stage],
            "annotation": "BUILDINGS",
            "groundType": spec.get("groundType", "CONCRETE"),
            "materialTag0": "beamng",
            "materialTag1": "building",
            "materialTag2": "ivanovo2beam",
            "version": 1.5,
        }

    # Also map any extra material names (such as archetype materials)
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
                    "baseColorMap": "/assets/materials/tileable/plaster/m_plaster_float/t_plaster_float_b.color.dds",
                    "normalMap": "/assets/materials/tileable/plaster/m_plaster_float/t_plaster_float_nm.normal.dds",
                    "roughnessMap": "/assets/materials/tileable/plaster/m_plaster_float/t_plaster_float_r.data.dds",
                    "baseColorFactor": [0.78, 0.76, 0.72, 1.0],
                },
            ],
            "annotation": "BUILDINGS",
            "groundType": "CONCRETE",
            "materialTag0": "beamng",
            "materialTag1": "building",
            "version": 1.5,
        }

    return materials_dict


def write_building_materials(
    path: Path,
    level_id: str,
    extra_materials: Sequence[str] = (),
    *,
    generate_textures: bool = True,
) -> int:
    """Write ``levels/<id>/art/shapes/buildings/main.materials.json`` (and textures when materials.py is available)."""
    if _bld_materials is not None and hasattr(_bld_materials, "write_building_materials"):
        return _bld_materials.write_building_materials(
            path, level_id, extra_materials, generate_textures=generate_textures
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    data = build_building_materials_json(level_id, extra_materials)
    text = json.dumps(data, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    return len(text)


@dataclass(frozen=True, slots=True)
class Archetype:
    """A shared building mesh that instances are placed from."""

    key: str
    klass: str
    dae_path: str
    material_name: str
    colour: tuple[float, float, float]
    width_m: float
    depth_m: float
    height_m: float
    area_m2: float
    triangle_count: int


@dataclass(slots=True)
class BuildingExportStats:
    """Diagnostics from building export."""

    buildings: int = 0
    instances: int = 0
    unique_meshes: int = 0
    archetypes: int = 0
    chunks: int = 0
    triangles: int = 0
    lod0_triangles: int = 0
    lod1_triangles: int = 0
    lod2_triangles: int = 0
    colmesh_triangles: int = 0
    fences: int = 0
    yards: int = 0
    suppressed: int = 0
    max_batches_per_chunk: int = 0
    total_material_batches: int = 0
    lod0_buildings: int = 0
    tier_a_buildings: int = 0
    tier_b_buildings: int = 0
    bytes_written: int = 0
    by_class: dict[str, int] = field(default_factory=dict)
    by_typology: dict[str, int] = field(default_factory=dict)
    placements_skipped: int = 0
    private_yards: list[Any] = field(default_factory=list, repr=False)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary."""
        return {
            "buildings": self.buildings,
            "instances": self.instances,
            "unique_meshes": self.unique_meshes,
            "archetypes": self.archetypes,
            "chunks": self.chunks,
            "triangles": self.triangles,
            "lod0_triangles": self.lod0_triangles,
            "lod1_triangles": self.lod1_triangles,
            "lod2_triangles": self.lod2_triangles,
            "colmesh_triangles": self.colmesh_triangles,
            "fences": self.fences,
            "yards": self.yards,
            "suppressed": self.suppressed,
            "max_batches_per_chunk": self.max_batches_per_chunk,
            "total_material_batches": self.total_material_batches,
            "lod0_buildings": self.lod0_buildings,
            "tier_a_buildings": self.tier_a_buildings,
            "tier_b_buildings": self.tier_b_buildings,
            "mesh_bytes": self.bytes_written,
            "by_class": dict(sorted(self.by_class.items(), key=lambda kv: -kv[1])),
            "by_typology": dict(sorted(self.by_typology.items(), key=lambda kv: -kv[1])),
            "placements_skipped": self.placements_skipped,
        }


def _bbox(ring: NDArray[np.float64]) -> tuple[float, float, float, float]:
    """Return ``(width, depth, centre_x, centre_y)`` of a ring."""
    xs = ring[:, 0]
    ys = ring[:, 1]
    return (
        float(xs.max() - xs.min()),
        float(ys.max() - ys.min()),
        float((xs.min() + xs.max()) / 2.0),
        float((ys.min() + ys.max()) / 2.0),
    )


def choose_prototypes(
    buildings: Sequence[BuildingFootprint],
    *,
    variants_per_class: int = VARIANTS_PER_CLASS,
) -> dict[str, BuildingFootprint]:
    """Pick representative footprints to build archetype meshes from."""
    by_class: dict[str, list[BuildingFootprint]] = {}
    for building in buildings:
        by_class.setdefault(building.klass, []).append(building)

    prototypes: dict[str, BuildingFootprint] = {}
    for klass, members in sorted(by_class.items()):
        members = sorted(members, key=lambda b: (b.area_m2, b.osm_id))
        count = max(1, min(variants_per_class, len(members)))
        seen_areas: set[float] = set()
        variant_idx = 0
        for index in range(count):
            lo = round(index * len(members) / count)
            hi = max(lo + 1, round((index + 1) * len(members) / count))
            bucket = members[lo:hi]
            candidate = bucket[len(bucket) // 2]
            area_key = round(candidate.area_m2, 3)
            if area_key in seen_areas:
                continue
            seen_areas.add(area_key)
            prototypes[f"{klass}_{variant_idx}"] = candidate
            variant_idx += 1
    return prototypes


def build_archetypes(
    prototypes: dict[str, BuildingFootprint],
    *,
    level_id: str,
    shapes_dir: Path,
    asset_prefix: str,
) -> dict[str, Archetype]:
    """Generate the archetype meshes and write them to disk."""
    archetypes: dict[str, Archetype] = {}
    for key, prototype in sorted(prototypes.items()):
        klass = building_class_for(prototype.klass)
        roof_height = roof_height_for(prototype.ring, klass.roof)
        mesh = extrude_footprint(
            prototype.ring,
            height_m=prototype.height_m,
            roof=klass.roof,
            roof_height_m=roof_height,
        )
        material_name = f"{level_id}_building_{key}"
        path = shapes_dir / f"{key}.dae"
        write_dae(
            path,
            mesh,
            name=f"{level_id}_bld_{key}",
            material_name=material_name,
            colour=klass.colour,
        )
        width, depth, _, _ = _bbox(prototype.ring)
        archetypes[key] = Archetype(
            key=key,
            klass=prototype.klass,
            dae_path=f"{asset_prefix}/{key}.dae",
            material_name=material_name,
            colour=klass.colour,
            width_m=max(width, 0.5),
            depth_m=max(depth, 0.5),
            height_m=prototype.height_m + roof_height,
            area_m2=prototype.area_m2,
            triangle_count=mesh.triangle_count,
        )
    return archetypes


def _sample_ground(build: Any, x: float, y: float) -> float:
    """Return the built terrain elevation at a world point."""
    elevations = getattr(build, "elevations", None)
    if elevations is None:
        return 0.0
    origin_x = getattr(build, "origin_x", 0.0)
    origin_y = getattr(build, "origin_y", 0.0)
    cell = getattr(build, "cell_size_m", 1.0)
    n = elevations.shape[0]
    col = int(np.clip(round((x - origin_x) / cell), 0, n - 1))
    row = int(np.clip(round((y - origin_y) / cell), 0, n - 1))
    return float(elevations[row, col])


def _collect_corridor_points(roads: Sequence[Any] | None) -> NDArray[np.float64] | None:
    """Subsample major drivable road vertices for spatial priority scoring."""
    if not roads:
        return None
    pts: list[NDArray[np.float64]] = []
    for road in roads:
        if not getattr(road, "drivable", True):
            continue
        arr = getattr(road, "points", None)
        if arr is not None and len(arr) >= 2:
            pts.append(arr[:: max(1, len(arr) // 8)])
    if not pts:
        return None
    return np.vstack(pts)


def _compute_blocked_edges(
    ring: NDArray[np.float64],
    keepout_tree: STRtree | None,
    keepout_geoms: Sequence[Any],
    *,
    probe_dist_m: float = 1.25,
) -> set[int]:
    """Return exterior edge indices whose outward appendages would encroach on a road."""
    if keepout_tree is None or not keepout_geoms:
        return set()
    blocked: set[int] = set()
    n = ring.shape[0] - 1
    for i in range(n):
        x0, y0 = float(ring[i, 0]), float(ring[i, 1])
        x1, y1 = float(ring[i + 1, 0]), float(ring[i + 1, 1])
        elen = math.hypot(x1 - x0, y1 - y0)
        if elen < 1e-4:
            continue
        tx, ty = (x1 - x0) / elen, (y1 - y0) / elen
        nx, ny = ty, -tx
        mx = 0.5 * (x0 + x1) + nx * probe_dist_m
        my = 0.5 * (y0 + y1) + ny * probe_dist_m
        probe = Point(mx, my)
        hits = keepout_tree.query(probe)
        for h_idx in hits:
            if keepout_geoms[int(h_idx)].contains(probe):
                blocked.add(i)
                break
    return blocked


def export_buildings(
    buildings: Sequence[BuildingFootprint],
    build: Any,
    *,
    level_id: str,
    level_dir: Path,
    batch_chunks: bool = True,
    chunk_size_m: float = DEFAULT_CHUNK_SIZE_M,
    variants_per_class: int = VARIANTS_PER_CLASS,
    unique_area_m2: float = UNIQUE_AREA_M2,
    max_instances: int | None = None,
    terrain_bounds: tuple[float, float, float, float] | None = None,
    suppressed_osm_ids: set[int] | None = None,
    suppression_geoms: Sequence[Any] | None = None,
    roads: Sequence[Any] | None = None,
    explicit_barriers: Sequence[FenceSegment] | None = None,
    generate_fences: bool = True,
    lod_thresholds: tuple[int, int, int] = DEFAULT_LOD_THRESHOLDS,
    nulldetail_px: int = DEFAULT_NULLDETAIL_PX,
    priority_selection: bool = True,
    generate_textures: bool = True,
    road_corridor_lod0_radius_m: float = 35.0,
    generate_yard_pads: bool = False,
    local_overrides: dict[str, Any] | None = None,
    split_phase_per_chunk: bool | None = None,
    living_windows: str = "off",
    max_chunk_tris: int = MAX_CHUNK_TRIS,
) -> tuple[list[dict[str, Any]], BuildingExportStats]:
    """Turn footprints into BeamNG objects, 3-tier LOD chunks, fences, and materials.

    When ``batch_chunks=True`` (the default), buildings and private-sector yards are
    batched into spatial sector DAE chunks (default ``500 m``) with 3-tier Torque3D
    LODs (``LOD0`` expressive facades, ``LOD1`` atlas strips, ``LOD2`` cheap
    silhouettes + ``nulldetail``), downwards slope skirts, zero-encroachment
    appendages, and lightweight ``Colmesh-1`` prism collision proxies.

    When ``batch_chunks=False``, falls back to individual TSStatic archetype instances.
    """
    stats = BuildingExportStats()
    if not buildings:
        return ([], stats)

    shapes_dir = level_dir / "art" / "shapes" / "buildings"
    if shapes_dir.exists():
        shutil.rmtree(shapes_dir)
    shapes_dir.mkdir(parents=True, exist_ok=True)

    selected = list(buildings)
    if terrain_bounds is not None:
        bx0, by0, bx1, by1 = terrain_bounds
        in_bounds: list[BuildingFootprint] = []
        for b in selected:
            xs = b.ring[:, 0]
            ys = b.ring[:, 1]
            if float(xs.min()) >= bx0 and float(xs.max()) <= bx1 and float(ys.min()) >= by0 and float(ys.max()) <= by1:
                in_bounds.append(b)
            else:
                stats.placements_skipped += 1
        selected = in_bounds

    overrides = local_overrides or {}
    ovr_excluded = {
        int(x) for x in (overrides.get("excluded_building_ids") or overrides.get("suppressed_osm_ids") or ())
    }
    eff_suppressed = set(suppressed_osm_ids or ()) | ovr_excluded

    # Pre-chunk suppression hook for external hero landmark replacement (P5/P6) & local overrides
    if eff_suppressed or suppression_geoms:
        selected, suppressed_count = filter_suppressed_buildings(
            selected, suppressed_osm_ids=eff_suppressed, suppression_geoms=suppression_geoms
        )
        stats.suppressed += suppressed_count

    if max_instances is not None and len(selected) > max_instances:
        if batch_chunks and priority_selection:
            corridor_pts = _collect_corridor_points(roads)
            selected = select_priority_buildings(
                selected, max_instances, corridor_points=corridor_pts, cell_size_m=chunk_size_m
            )
        else:
            selected.sort(key=lambda b: (-b.area_m2, b.osm_id))
            selected = selected[: max(0, max_instances)]

    asset_prefix = f"/levels/{level_id}/art/shapes/buildings"

    lw_mode = str(living_windows or "off").strip().lower()
    use_room_box = lw_mode == "room_box"

    # Collect deterministic real OSM street address plaques & retail shop names (up to 16 / 6 slots)
    plaque_labels: list[tuple[str, str]] = []
    plaque_slot_map: dict[tuple[str, str], int] = {}
    shop_labels: list[str] = []
    shop_sign_slot_map: dict[str, int] = {}
    if batch_chunks:
        for _fp in selected:
            _st = (_fp.tags.get("addr:street") or "").strip()
            _hn = (_fp.tags.get("addr:housenumber") or "").strip()
            if _st and _hn and (_st.upper(), _hn.upper()) not in plaque_slot_map and len(plaque_labels) < 16:
                key = (_st.upper(), _hn.upper())
                plaque_slot_map[key] = len(plaque_labels)
                plaque_labels.append((_st, _hn))
            _is_shop = bool(
                _fp.shop
                or _fp.amenity in {"cafe", "restaurant", "bank", "pharmacy", "post_office", "fast_food", "bar", "bakery"}
            )
            _nm = (_fp.name or _fp.tags.get("name") or "").strip()
            if _is_shop and 2 <= len(_nm) <= 20 and _nm.upper() not in shop_sign_slot_map and len(shop_labels) < 6:
                shop_sign_slot_map[_nm.upper()] = len(shop_labels)
                shop_labels.append(_nm)

    if batch_chunks:
        objects = _export_buildings_chunked(
            selected,
            build,
            level_id=level_id,
            shapes_dir=shapes_dir,
            asset_prefix=asset_prefix,
            chunk_size_m=chunk_size_m,
            roads=roads,
            explicit_barriers=explicit_barriers,
            generate_fences=generate_fences,
            lod_thresholds=lod_thresholds,
            nulldetail_px=nulldetail_px,
            road_corridor_lod0_radius_m=road_corridor_lod0_radius_m,
            generate_yard_pads=generate_yard_pads,
            local_overrides=overrides,
            split_phase_per_chunk=split_phase_per_chunk,
            living_windows=lw_mode,
            plaque_slot_map=plaque_slot_map,
            shop_sign_slot_map=shop_sign_slot_map,
            max_chunk_tris=max_chunk_tris,
            stats=stats,
        )
    else:
        objects = _export_buildings_archetypes(
            selected,
            build,
            level_id=level_id,
            shapes_dir=shapes_dir,
            asset_prefix=asset_prefix,
            variants_per_class=variants_per_class,
            unique_area_m2=unique_area_m2,
            stats=stats,
        )

    # Emit main.materials.json (and procedural atlas/tile textures via materials.py when present)
    materials_path = shapes_dir / "main.materials.json"
    extra_mats = (
        []
        if batch_chunks
        else [o["shapeName"].rsplit("/", 1)[-1].replace(".dae", "") for o in objects]
    )
    stats.bytes_written += write_building_materials(
        materials_path, level_id, extra_materials=extra_mats, generate_textures=generate_textures
    )
    if generate_textures and _bld_materials is not None:
        if plaque_labels and hasattr(_bld_materials, "write_address_plaque_atlas"):
            p_paths = _bld_materials.write_address_plaque_atlas(shapes_dir, plaque_labels)
            stats.bytes_written += sum(p.stat().st_size for p in p_paths)
        if shop_labels and hasattr(_bld_materials, "write_shop_signs_v2_atlas"):
            s_paths = _bld_materials.write_shop_signs_v2_atlas(shapes_dir, shop_labels)
            stats.bytes_written += sum(p.stat().st_size for p in s_paths)

    # Strictly opt-in Living Windows material + 1024x1024 texture synthesis.
    if use_room_box and batch_chunks:
        from ivanovo2beam.buildings.interiors_proto import (
            DEFAULT_INTERIOR_TEX_SIZE,
            build_interior_materials_json,
            write_interior_textures,
        )

        tex_paths = write_interior_textures(shapes_dir, size=DEFAULT_INTERIOR_TEX_SIZE)
        stats.bytes_written += sum(p.stat().st_size for p in tex_paths)
        existing_mats = json.loads(materials_path.read_text(encoding="utf-8"))
        existing_mats.update(build_interior_materials_json(level_id))
        merged_text = json.dumps(existing_mats, indent=2, ensure_ascii=False)
        materials_path.write_text(merged_text, encoding="utf-8")
        stats.bytes_written += len(merged_text)

    for footprint in selected:
        stats.by_class[footprint.klass] = stats.by_class.get(footprint.klass, 0) + 1
    stats.buildings = len(selected)

    return (objects, stats)


def _export_buildings_chunked(
    buildings: Sequence[BuildingFootprint],
    build: Any,
    *,
    level_id: str,
    shapes_dir: Path,
    asset_prefix: str,
    chunk_size_m: float,
    roads: Sequence[Any] | None,
    explicit_barriers: Sequence[FenceSegment] | None,
    generate_fences: bool,
    lod_thresholds: tuple[int, int, int],
    nulldetail_px: int,
    road_corridor_lod0_radius_m: float,
    generate_yard_pads: bool,
    local_overrides: dict[str, Any] | None = None,
    split_phase_per_chunk: bool | None = None,
    living_windows: str = "off",
    plaque_slot_map: dict[tuple[str, str], int] | None = None,
    shop_sign_slot_map: dict[str, int] | None = None,
    max_chunk_tris: int = MAX_CHUNK_TRIS,
    stats: BuildingExportStats,
) -> list[dict[str, Any]]:
    """Batch buildings & private-sector fences into 3-tier LOD sector ``.dae`` chunks."""
    from shapely.geometry import LineString as _LineString

    from ivanovo2beam.buildings.mesh import map_atlas_uv_safe

    use_room_box = str(living_windows or "off").strip().lower() == "room_box"
    _emit_room_boxes = None
    if use_room_box:
        from ivanovo2beam.buildings.interiors_proto import emit_building_room_boxes as _emit_room_boxes

    overrides = local_overrides or {}
    b_ovr_map: dict[str, dict[str, Any]] = {
        str(k): dict(v) for k, v in (overrides.get("building_overrides") or {}).items() if isinstance(v, dict)
    }
    excluded_yard_ids = {int(x) for x in (overrides.get("excluded_yard_ids") or ())}

    grammars_by_idx: list[BuildingGrammar] = []
    grammars_by_oid: dict[int, BuildingGrammar] = {}
    for fp in buildings:
        b_ovr = b_ovr_map.get(str(fp.osm_id))
        gram = classify_building_grammar(fp, overrides=b_ovr)
        grammars_by_idx.append(gram)
        grammars_by_oid[fp.osm_id] = gram
        stats.by_typology[gram.typology] = stats.by_typology.get(gram.typology, 0) + 1

    road_keepout_geoms = build_road_keepout_geoms(roads, extra_margin_m=0.8)
    road_keepout_tree = STRtree(road_keepout_geoms) if road_keepout_geoms else None

    _street_classes = {
        "motorway",
        "motorway_link",
        "trunk",
        "trunk_link",
        "primary",
        "primary_link",
        "secondary",
        "secondary_link",
        "tertiary",
        "tertiary_link",
        "unclassified",
        "residential",
        "living_street",
    }
    streets = [
        r for r in (roads or ())
        if getattr(r, "drivable", True)
        and getattr(r, "highway", "residential") in _street_classes
        and getattr(r, "points", None) is not None
        and len(r.points) >= 2
    ]
    road_lod0_tree = STRtree([_LineString(r.points) for r in streets]) if streets else None
    arterials = {"trunk", "primary", "secondary", "tertiary"}

    # Adaptive chunk grid size: keep GpuCull instances well below BeamNG 0.41's 16-page
    # bindless arena cap on large cities (> 10k buildings) while keeping tight culling on slices.
    n_total_blds = len(buildings)
    if n_total_blds > 25_000:
        chunk_size_m = max(float(chunk_size_m), 500.0)
    elif n_total_blds > 10_000:
        chunk_size_m = max(float(chunk_size_m), 450.0)

    # Reserve recessed facades for landmarks, then visible retail and main
    # streets. Overflow retains its footprint, windows, PBR and collision.
    _TIER_A_CIVIC_TYPES = {"commercial_retail", "civic_soviet", "stalinka"}
    lod0_flags: list[bool] = []
    facade_candidates: list[tuple[int, int, int, int, bool]] = []
    tier_a_set: set[int] = set()
    lod0_yard_candidates: list[BuildingFootprint] = []
    for idx, (fp, gram) in enumerate(zip(buildings, grammars_by_idx, strict=True)):
        nearby = (
            road_lod0_tree.query(Point(*fp.centroid), predicate="dwithin", distance=road_corridor_lod0_radius_m)
            if road_lod0_tree is not None and road_corridor_lod0_radius_m > 0.0
            else ()
        )
        is_street_adjacent = road_lod0_tree is None or len(nearby) > 0
        is_church = bool(getattr(gram, "is_orthodox_church", False)) or fp.klass == "church"
        is_multi_story = fp.levels >= 3.0 or fp.height_m >= 8.5
        is_civic_2f = (gram.typology in _TIER_A_CIVIC_TYPES or fp.klass in {"commercial", "retail", "civic", "hotel", "university"}) and fp.levels >= 2.0
        is_hero = (
            is_street_adjacent
            or fp.area_m2 >= 350.0
            or is_multi_story
            or is_church
            or bool(gram.landmark)
            or fp.klass in {"school", "hospital", "industrial", "commercial", "apartments"}
        )
        lod0_flags.append(is_hero)
        if is_church or gram.landmark:
            tier_a_set.add(idx)
        elif is_hero:
            arterial = any(getattr(streets[i], "highway", "") in arterials for i in nearby)
            priority = 4 * arterial + 2 * is_street_adjacent + int(bool(gram.shop_label) or is_civic_2f)
            bays = max(1, round(_LineString(fp.ring).length / gram.bay_width_m)) * max(1, gram.levels)
            recessed = is_multi_story or is_civic_2f or (bool(fp.entrances) and is_street_adjacent)
            facade_candidates.append((-priority, fp.osm_id, idx, bays, recessed))
        if is_street_adjacent and fp.osm_id not in excluded_yard_ids and not b_ovr_map.get(str(fp.osm_id), {}).get("skip_yard"):
            lod0_yard_candidates.append(fp)

    remaining = _MAX_RECESSED_BAYS
    flush_remaining = _MAX_FLUSH_BAYS
    facade_candidates.sort()
    for _rank, _oid, idx, bays, recessed in facade_candidates:
        if recessed and bays <= remaining:
            tier_a_set.add(idx)
            remaining -= bays
        elif bays <= flush_remaining:
            flush_remaining -= bays
        else:
            lod0_flags[idx] = False
    stats.lod0_buildings = sum(lod0_flags)

    detail_tiers: list[str] = ["A" if i in tier_a_set else "B" for i in range(n_total_blds)]
    for is_hero, tier in zip(lod0_flags, detail_tiers, strict=True):
        if is_hero:
            if tier == "A":
                stats.tier_a_buildings += 1
            else:
                stats.tier_b_buildings += 1

    # Private-sector yards + explicit OSM barriers (gated to street-corridor / hero plots)
    yards = (
        generate_private_sector_yards(
            lod0_yard_candidates,
            grammars_by_oid,
            roads=roads,
            explicit_barriers=explicit_barriers,
            synthesize_outbuildings=False,
        )
        if generate_fences
        else []
    )
    stats.yards = len(yards)
    stats.private_yards = list(yards)

    # Group buildings, fences, yard pads, and yard outbuildings into spatial chunks
    chunks_bld: dict[tuple[int, int], list[tuple[BuildingFootprint, BuildingGrammar, bool, str]]] = {}
    for fp, gram, is_lod0, d_tier in zip(buildings, grammars_by_idx, lod0_flags, detail_tiers, strict=True):
        cx, cy = fp.centroid
        ix = math.floor(cx / chunk_size_m)
        iy = math.floor(cy / chunk_size_m)
        chunks_bld.setdefault((ix, iy), []).append((fp, gram, is_lod0, d_tier))

    chunks_fences: dict[tuple[int, int], list[FenceSegment]] = {}
    chunks_pads: dict[tuple[int, int], list[Any]] = {}
    chunks_outblds: dict[tuple[int, int], list[Any]] = {}

    if generate_fences:
        for seg in explicit_barriers or ():
            if seg.points.shape[0] < 2:
                continue
            mx = float(seg.points[:, 0].mean())
            my = float(seg.points[:, 1].mean())
            key = (math.floor(mx / chunk_size_m), math.floor(my / chunk_size_m))
            chunks_fences.setdefault(key, []).append(seg)
            stats.fences += 1
        for yard in yards:
            if yard.plot_ring.shape[0] < 3:
                continue
            yx = float(yard.plot_ring[:-1, 0].mean())
            yy = float(yard.plot_ring[:-1, 1].mean())
            key = (math.floor(yx / chunk_size_m), math.floor(yy / chunk_size_m))
            for seg in yard.fences:
                chunks_fences.setdefault(key, []).append(seg)
                stats.fences += 1
            if yard.yard_pad is not None:
                chunks_pads.setdefault(key, []).append(yard.yard_pad)
            for outb in yard.outbuildings:
                chunks_outblds.setdefault(key, []).append(outb)

    all_chunk_keys = sorted(set(chunks_bld) | set(chunks_fences) | set(chunks_pads) | set(chunks_outblds))
    objects: list[dict[str, Any]] = []
    lod0_px, lod1_px, lod2_px = lod_thresholds

    def ground_fn(wx: float, wy: float) -> float:
        return _sample_ground(build, wx, wy)

    from ivanovo2beam.beamng.night_lighting import DEFAULT_ROLE_SCHEDULES, make_lit_tsstatic_fields
    from ivanovo2beam.buildings.grammar import deterministic_unit

    _role_prefix_and_buckets: dict[str, tuple[str, int]] = {
        "residential": ("rusng_bldg_lit", 6),
        "commercial": ("rusng_shop_lit", 3),
        "industrial": ("rusng_ind_lit", 2),
        "landmark": ("rusng_landmark_lit", 2),
        "none": ("chunk", 1),
    }

    if split_phase_per_chunk is None:
        build_extent = float(getattr(build, "extent_m", 0.0) or 0.0)
        eff_split_phase = (build_extent < 16000.0) and (n_total_blds <= 8_000)
    else:
        eff_split_phase = bool(split_phase_per_chunk)

    for ix, iy in all_chunk_keys:
        chunk_cx = (ix + 0.5) * chunk_size_m
        chunk_cy = (iy + 0.5) * chunk_size_m
        offset = np.array([chunk_cx, chunk_cy], dtype=np.float64)

        # Partition buildings by (night_role, phase_bucket) adhering to sky-night contract #13.
        # On large maps (>= 16 km or > 8,000 buildings) or when split_phase_per_chunk=False, assign
        # one deterministic phase bucket per (chunk, role) so neighboring chunks stagger at dusk
        # without exploding chunk counts & BeamNG GpuCull bindless arena pages.
        chunk_hash = abs((ix * 73856093) ^ (iy * 19349663))
        sub_buckets: dict[tuple[str, int], list[tuple[BuildingFootprint, BuildingGrammar, bool, str]]] = {}
        for item in chunks_bld.get((ix, iy), ()):
            fp_i, gram_i, _, _ = item
            role = getattr(gram_i, "night_role", "residential") or "residential"
            if role not in _role_prefix_and_buckets:
                role = "residential"
            _pfx, n_buckets = _role_prefix_and_buckets[role]
            if n_buckets <= 1:
                b_idx = 0
            elif eff_split_phase:
                b_idx = int(deterministic_unit(fp_i.osm_id, 409) * n_buckets) % n_buckets
            else:
                b_idx = chunk_hash % n_buckets
            sub_buckets.setdefault((role, b_idx), []).append(item)

        has_nonlit_items = bool(
            chunks_fences.get((ix, iy)) or chunks_pads.get((ix, iy)) or chunks_outblds.get((ix, iy))
        )
        if not sub_buckets and has_nonlit_items:
            sub_buckets[("none", 0)] = []

        # Attach fences, pads, and synthesized outbuildings to the non-lit bucket if present,
        # otherwise to the first emitted lit bucket so a 1-house chunk stays strictly 1 TSStatic.
        sorted_keys = sorted(sub_buckets.keys(), key=lambda rk: (0 if rk[0] == "none" else 1, rk[0], rk[1]))
        misc_target_key = sorted_keys[0] if (sorted_keys and has_nonlit_items) else None

        for role, b_idx in sorted_keys:
            pfx, _n_b = _role_prefix_and_buckets[role]
            base_chunk_name = f"chunk_{ix}_{iy}" if role == "none" else f"{pfx}_{ix}_{iy}_g{b_idx}"
            base_dae_stem = (
                f"chunk_{ix}_{iy}"
                if (len(sorted_keys) == 1 or role == "none")
                else f"chunk_{ix}_{iy}_{role}_g{b_idx}"
            )

            parts: list[tuple[MeshBuilder, MeshBuilder, MeshBuilder, MeshBuilder]] = []
            lod0_b = MeshBuilder()
            lod1_b = MeshBuilder()
            lod2_b = MeshBuilder()
            col_b = MeshBuilder()

            for footprint, gram, is_lod0, d_tier in sub_buckets[(role, b_idx)]:
                cx, cy = footprint.centroid
                ground_z = _sample_ground(build, cx, cy)
                ring_local = footprint.ring - offset
                holes_local = [h - offset for h in footprint.holes]

                sample_pts = list(footprint.ring[:-1])
                for k in range(footprint.ring.shape[0] - 1):
                    sample_pts.append(0.5 * (footprint.ring[k] + footprint.ring[k + 1]))
                corner_zs = [_sample_ground(build, float(pt[0]), float(pt[1])) for pt in sample_pts]
                min_corner = min(corner_zs) if corner_zs else ground_z
                max_corner = max(corner_zs) if corner_zs else ground_z
                target_anchor = min(ground_z, min_corner + 1.15)
                max_uphill_embed = min(3.2, max(0.45, footprint.height_m - 2.6))
                anchor_z = max(target_anchor, max_corner - max_uphill_embed)
                anchor_z = max(min_corner - 0.05, min(anchor_z, max_corner))
                skirt_depth = max(3.0, (anchor_z - min_corner) + 2.0)

                blocked_edges = (
                    _compute_blocked_edges(footprint.ring, road_keepout_tree, road_keepout_geoms)
                    if is_lod0
                    else set()
                )

                try:
                    b_cx = _centre(ring_local[:, 0])
                    b_cy = _centre(ring_local[:, 1])

                    def local_ground(lx: float, ly: float, *, cx: float = chunk_cx, cy: float = chunk_cy, z: float = anchor_z) -> float:
                        return _sample_ground(build, lx + cx, ly + cy) - z

                    m1 = build_procedural_building_mesh(
                        ring_local,
                        grammar=gram,
                        height_m=footprint.height_m,
                        holes=holes_local,
                        min_height_m=footprint.min_height_m,
                        skirt_depth_m=skirt_depth,
                        lod=1,
                        ground_z_fn=local_ground,
                    )
                    if is_lod0:
                        _p_key = (
                            (getattr(gram, "addr_street", "") or "").upper(),
                            (getattr(gram, "addr_housenumber", "") or "").upper(),
                        )
                        _p_slot = plaque_slot_map.get(_p_key) if plaque_slot_map else None
                        _s_key = (getattr(gram, "shop_label", "") or "").upper()
                        _s_slot = shop_sign_slot_map.get(_s_key) if shop_sign_slot_map else None
                        m0 = build_procedural_building_mesh(
                            ring_local,
                            grammar=gram,
                            height_m=footprint.height_m,
                            holes=holes_local,
                            min_height_m=footprint.min_height_m,
                            skirt_depth_m=skirt_depth,
                            lod=0,
                            blocked_edges=blocked_edges,
                            entrance_points_local=[
                                (ex - chunk_cx, ey - chunk_cy, ek) for ex, ey, ek in footprint.entrances
                            ],
                            ground_z_fn=local_ground,
                            plaque_slot_idx=_p_slot,
                            shop_sign_slot_idx=_s_slot,
                            detail_tier=d_tier,
                        )
                    else:
                        m0 = m1
                    m2 = build_procedural_building_mesh(
                        ring_local,
                        grammar=gram,
                        height_m=footprint.height_m,
                        holes=holes_local,
                        min_height_m=footprint.min_height_m,
                        skirt_depth_m=skirt_depth,
                        lod=2,
                    )

                    # Hard per-chunk triangle cap: split oversized buckets cleanly into _p0, _p1, ...
                    if (
                        max_chunk_tris > 0
                        and lod0_b.mesh.triangle_count > 0
                        and lod0_b.mesh.triangle_count + m0.triangle_count > max_chunk_tris
                    ):
                        parts.append((lod0_b, lod1_b, lod2_b, col_b))
                        lod0_b = MeshBuilder()
                        lod1_b = MeshBuilder()
                        lod2_b = MeshBuilder()
                        col_b = MeshBuilder()

                    lod0_b.append_mesh(m0, b_cx, b_cy, anchor_z)
                    if _emit_room_boxes is not None and is_lod0:
                        _emit_room_boxes(
                            lod0_b,
                            ring_local,
                            osm_id=footprint.osm_id,
                            base_z=anchor_z,
                            height_m=footprint.height_m,
                            building_type=footprint.klass,
                            min_height_m=footprint.min_height_m,
                        )
                    lod1_b.append_mesh(m1, b_cx, b_cy, anchor_z)
                    lod2_b.append_mesh(m2, b_cx, b_cy, anchor_z)

                    roof_h = gram.roof_height_m
                    col_top_z = (
                        anchor_z
                        + footprint.min_height_m
                        + footprint.height_m
                        + (0.45 * roof_h if gram.roof_shape != "flat" and not gram.is_orthodox_church else 0.0)
                    )
                    col_base_z = anchor_z + footprint.min_height_m - skirt_depth
                    add_prism_collider(
                        col_b,
                        ring_local,
                        holes_local,
                        base_z=col_base_z,
                        top_z=col_top_z,
                    )
                except Exception:
                    stats.placements_skipped += 1
                    continue

            if (role, b_idx) == misc_target_key:
                for outb in chunks_outblds.get((ix, iy), ()):
                    try:
                        out_fp = BuildingFootprint(
                            osm_id=outb.osm_id,
                            ring=outb.ring,
                            klass=outb.klass,
                            height_m=outb.height_m,
                            levels=1.0,
                            name="",
                            area_m2=16.0,
                            height_source="default",
                            roof_shape=outb.roof_shape,
                        )
                        out_gram = classify_building_grammar(out_fp)
                        ring_local = outb.ring - offset
                        cx, cy = out_fp.centroid
                        gz = _sample_ground(build, cx, cy)
                        czs = [_sample_ground(build, float(pt[0]), float(pt[1])) for pt in outb.ring[:-1]]
                        az = max(gz, (max(czs) if czs else gz) - 0.15)
                        sd = max(2.0, (az - (min(czs) if czs else gz)) + 1.5)
                        b_cx = _centre(ring_local[:, 0])
                        b_cy = _centre(ring_local[:, 1])
                        m0 = build_procedural_building_mesh(
                            ring_local, grammar=out_gram, height_m=outb.height_m, skirt_depth_m=sd, lod=0
                        )
                        m1 = build_procedural_building_mesh(
                            ring_local, grammar=out_gram, height_m=outb.height_m, skirt_depth_m=sd, lod=1
                        )
                        lod0_b.append_mesh(m0, b_cx, b_cy, az)
                        lod1_b.append_mesh(m1, b_cx, b_cy, az)
                        add_prism_collider(col_b, ring_local, base_z=az - sd, top_z=az + outb.height_m)
                    except Exception:
                        continue

                if generate_yard_pads:
                    for pad in chunks_pads.get((ix, iy), ()):
                        emit_yard_pad_geometry(lod0_b, pad, chunk_offset=(chunk_cx, chunk_cy), ground_z_fn=ground_fn)

                for seg in chunks_fences.get((ix, iy), ()):
                    emit_fence_segment_geometry(
                        lod0_b, col_b, seg,
                        chunk_offset=(chunk_cx, chunk_cy), ground_z_fn=ground_fn,
                        atlas_uv_fn=map_atlas_uv_safe, lod=0,
                        detailed=stats.fences <= _MAX_DETAILED_FENCES,
                    )

            parts.append((lod0_b, lod1_b, lod2_b, col_b))
            non_empty_parts = [p for p in parts if p[0].mesh.triangle_count > 0]
            multi_part = len(non_empty_parts) > 1

            for p_idx, (p_lod0_b, p_lod1_b, p_lod2_b, p_col_b) in enumerate(non_empty_parts):
                chunk_name = f"{base_chunk_name}_p{p_idx}" if multi_part else base_chunk_name
                dae_stem = f"{base_dae_stem}_p{p_idx}" if multi_part else base_dae_stem

                lod0_mesh = p_lod0_b.build()
                lod1_mesh = p_lod1_b.build()
                lod2_mesh = p_lod2_b.build()
                col_mesh = p_col_b.build()

                lod_list: list[tuple[int, Any]] = [(lod0_px, lod0_mesh)]
                if lod1_mesh.triangle_count > 0:
                    lod_list.append((lod1_px, lod1_mesh))
                if lod2_mesh.triangle_count > 0:
                    lod_list.append((lod2_px, lod2_mesh))

                seen_mats: set[str] = set()
                chunk_mats: list[str] = []
                chunk_batches = 0
                for _, m in lod_list:
                    um = m.unique_materials()
                    chunk_batches += len(um)
                    for mat in um:
                        if mat not in seen_mats:
                            seen_mats.add(mat)
                            chunk_mats.append(mat)
                stats.max_batches_per_chunk = max(stats.max_batches_per_chunk, chunk_batches)
                stats.total_material_batches += chunk_batches

                dae_filename = f"{dae_stem}.dae"
                dae_path = shapes_dir / dae_filename
                written = write_dae(
                    dae_path,
                    lod0_mesh,
                    name=f"{level_id}_{dae_stem}",
                    materials=chunk_mats,
                    collision_mesh=col_mesh if col_mesh.triangle_count > 0 else None,
                    nulldetail_px=nulldetail_px,
                    lod_meshes=lod_list,
                )

                stats.bytes_written += written
                stats.chunks += 1
                stats.lod0_triangles += lod0_mesh.triangle_count
                stats.lod1_triangles += lod1_mesh.triangle_count
                stats.lod2_triangles += lod2_mesh.triangle_count
                stats.colmesh_triangles += col_mesh.triangle_count
                stats.triangles += lod0_mesh.triangle_count

                obj_entry: dict[str, Any] = {
                    "name": chunk_name,
                    "class": "TSStatic",
                    "persistentId": stable_uuid(level_id, "building_chunk", chunk_name),
                    "__parent": "buildings",
                    "position": [round(chunk_cx, 4), round(chunk_cy, 4), 0.0],
                    "shapeName": f"{asset_prefix}/{dae_filename}",
                    "scale": [1.0, 1.0, 1.0],
                    "collisionType": "Collision Mesh" if col_mesh.triangle_count > 0 else "Visible Mesh Final",
                    "decalType": "None",
                    "meshCulling": True,
                    "useInstanceRenderData": True,
                    "annotation": "BUILDINGS",
                }
                if role != "none":
                    sched = DEFAULT_ROLE_SCHEDULES.get(role) or DEFAULT_ROLE_SCHEDULES["residential"]
                    pal = sched.palette_rgb
                    u_t = deterministic_unit((ix * 73856093) ^ (iy * 19349663) ^ (b_idx * 83492791), 421)
                    tint = pal[int(u_t * len(pal)) % len(pal)]
                    group_seed = ((abs(ix * 31 + iy * 17) % 97) * 6) + b_idx
                    obj_entry.update(make_lit_tsstatic_fields(role, group_index=group_seed, tint_rgb=tint))
                    # BeamNG 0.41 single-layer Stages[0] instanceEmissive: day MUST be [0,0,0,1]
                    # so windows stay dark in daylight; store warm/cool tint in rusngNightTint.
                    obj_entry["instanceColor"] = [0.0, 0.0, 0.0, 1.0]
                    obj_entry["rusngNightTint"] = f"{tint[0]:.4f} {tint[1]:.4f} {tint[2]:.4f}"
                elif seen_mats & {"bld_atlas_facade", "bld_atlas_strips"}:
                    # Non-lit chunks carrying facade/strip atlases (e.g. garages) must NOT
                    # default to [1,1,1,1] and glow full-bright during daytime!
                    obj_entry["instanceColor"] = [0.0, 0.0, 0.0, 1.0]
                objects.append(obj_entry)

    return objects


def _export_buildings_archetypes(
    selected: list[BuildingFootprint],
    build: Any,
    *,
    level_id: str,
    shapes_dir: Path,
    asset_prefix: str,
    variants_per_class: int,
    unique_area_m2: float,
    stats: BuildingExportStats,
) -> list[dict[str, Any]]:
    """Legacy archetype mode: place individual TSStatic instances."""
    large = [b for b in selected if b.area_m2 >= unique_area_m2]
    small = [b for b in selected if b.area_m2 < unique_area_m2]

    raw_prototypes = choose_prototypes(small, variants_per_class=variants_per_class)
    proto_by_class: dict[str, list[tuple[str, BuildingFootprint]]] = {}
    for key, proto in sorted(raw_prototypes.items()):
        proto_by_class.setdefault(proto.klass, []).append((key, proto))

    chosen_keys: dict[int, str] = {}
    used_prototypes: dict[str, BuildingFootprint] = {}
    for idx, footprint in enumerate(small):
        proto_candidates = proto_by_class.get(footprint.klass)
        if not proto_candidates:
            continue
        best_key, best_proto = min(
            proto_candidates,
            key=lambda item: abs(math.log(max(item[1].area_m2, 1.0) / max(footprint.area_m2, 1.0))),
        )
        chosen_keys[idx] = best_key
        used_prototypes[best_key] = best_proto

    archetypes = build_archetypes(
        used_prototypes,
        level_id=level_id,
        shapes_dir=shapes_dir,
        asset_prefix=asset_prefix,
    )
    stats.archetypes = len(archetypes)
    stats.bytes_written += sum(
        (shapes_dir / f"{key}.dae").stat().st_size
        for key in archetypes
        if (shapes_dir / f"{key}.dae").is_file()
    )
    stats.triangles += sum(a.triangle_count for a in archetypes.values())

    objects: list[dict[str, Any]] = []

    def place(
        footprint: BuildingFootprint,
        shape_name: str,
        *,
        scale: tuple[float, float, float],
        roof: str,
    ) -> None:
        _width, _depth, cx, cy = _bbox(footprint.ring)
        ground = _sample_ground(build, cx, cy)
        objects.append(
            {
                "class": "TSStatic",
                "persistentId": stable_uuid(level_id, "building", f"way{footprint.osm_id}"),
                "__parent": "buildings",
                "position": [round(cx, 4), round(cy, 4), round(ground, 4)],
                "shapeName": shape_name,
                "scale": [round(scale[0], 5), round(scale[1], 5), round(scale[2], 5)],
                "collisionType": "Visible Mesh Final",
                "decalType": "None",
                "useInstanceRenderData": True,
                "annotation": "BUILDINGS",
            }
        )

    for idx, footprint in enumerate(small):
        chosen_key = chosen_keys.get(idx)
        archetype = archetypes.get(chosen_key) if chosen_key is not None else None
        if archetype is None:
            stats.placements_skipped += 1
            continue
        width, depth, _, _ = _bbox(footprint.ring)
        klass = building_class_for(footprint.klass)
        roof_height = roof_height_for(footprint.ring, klass.roof)
        place(
            footprint,
            archetype.dae_path,
            scale=(
                width / archetype.width_m,
                depth / archetype.depth_m,
                (footprint.height_m + roof_height) / archetype.height_m,
            ),
            roof=klass.roof,
        )
        stats.instances += 1

    for footprint in large:
        klass = building_class_for(footprint.klass)
        roof_height = roof_height_for(footprint.ring, klass.roof)
        try:
            mesh = extrude_footprint(
                footprint.ring,
                height_m=footprint.height_m,
                roof=klass.roof,
                roof_height_m=roof_height,
            )
        except ValueError:
            stats.placements_skipped += 1
            continue
        name = f"b{footprint.osm_id}"
        written = write_dae(
            shapes_dir / f"{name}.dae",
            mesh,
            name=f"{level_id}_{name}",
            material_name=f"{level_id}_building_{name}",
            colour=klass.colour,
        )
        stats.bytes_written += written
        stats.unique_meshes += 1
        stats.triangles += mesh.triangle_count
        place(footprint, f"{asset_prefix}/{name}.dae", scale=(1.0, 1.0, 1.0), roof=klass.roof)

    return objects


def archetype_summary(archetypes: dict[str, Archetype]) -> str:
    """Return a one-line summary of an archetype library."""
    triangles = sum(a.triangle_count for a in archetypes.values())
    return f"{len(archetypes)} archetypes, {triangles} triangles total"


#: Roof form per class, re-exported for callers that only need the mapping.
ROOF_BY_CLASS: dict[str, str] = {key: spec.roof for key, spec in BUILDING_CLASSES.items()}
