"""Native BeamNG 0.39 forest instancing and deterministic placement.

Generates:
1. ``levels/<id>/forest/<item>.forest4.json`` for high-FPS tree instancing;
2. ``levels/<id>/art/forest/managedItemData.json`` registering Central Russian
   species mix referencing stock BeamNG meshes by path (zero copied assets!);
3. ``levels/<id>/art/forest/main.materials.json`` mapping bark, branch, and leaf
   materials with alpha test and double-sided lighting;
4. Scene objects: ``theForest`` and ``ForestWindEmitter`` in ``level_objects/vegetation``.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from shapely import STRtree, contains_xy, unary_union
from shapely import distance as shapely_distance
from shapely import points as shapely_points
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.validation import make_valid

try:
    from PIL import Image, ImageDraw

    # Quick probe to ensure C extension (_imaging) is actually usable
    _probe = Image.new("1", (1, 1), 0)
    _HAS_PIL = True
except (ImportError, OSError, Exception):
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    _HAS_PIL = False

try:
    from affine import Affine
    from rasterio.features import rasterize as _rio_rasterize

    _HAS_RASTERIO = True
except (ImportError, OSError, Exception):
    Affine = None  # type: ignore[assignment,misc]
    _rio_rasterize = None  # type: ignore[assignment]
    _HAS_RASTERIO = False

from ivanovo2beam.beamng.level import stable_uuid
from ivanovo2beam.beamng.materials import DEFAULT_MATERIAL_ORDER
from ivanovo2beam.vegetation.extract import TreePoint, VegetationArea
from ivanovo2beam.vegetation.groundcover import (
    EXCLUDED_TERRAIN_LAYERS,
    VALID_SEASONS,
    export_groundcover,
)
from ivanovo2beam.world_constraints import (
    DEFAULT_FLOOD_MARGIN_M,
    DEFAULT_FLOOD_SEARCH_RADIUS_M,
    DEFAULT_WATER_BANK_MARGIN_M,
    WaterElevationGuard,
    build_water_keepout_polygons,
    extract_polygon_list,
    extract_water_polygons,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Iterable, Iterator, Sequence

    from ivanovo2beam.buildings.footprints import BuildingFootprint

#: Deterministic UUID namespace for forest items and materials.
_FOREST_NS = uuid.UUID("9c42a5e0-4182-41f6-b192-3a55b1f0981b")

#: Priority order for area kinds when allocating max_trees budget.
_KIND_PRIORITY: dict[str, int] = {
    "forest": 0,
    "scrub": 1,
    "meadow": 2,
    "farmland": 3,
}

#: Road-corridor distance bucket (m) for prioritizing roadside forests.
_CORRIDOR_BUCKET_M = 250.0

#: Spatial density zoning distances and target densities (stems / ha).
_ROADSIDE_ZONE_M = 80.0
_CORRIDOR_VISIBLE_ZONE_M = 250.0
_FOREST_EDGE_BUFFER_M = 35.0
_EDGE_TAPER_WIDTH_M = 10.0
_BACKDROP_DISTANCE_M = 500.0
_DEFAULT_ROADSIDE_DENSITY_PER_HA = 275.0
_DEFAULT_VISIBLE_CORRIDOR_DENSITY_PER_HA = 215.0
_DEFAULT_CORE_DENSITY_PER_HA = 140.0
_DEFAULT_BACKDROP_DENSITY_PER_HA = 55.0
_DEFAULT_SAPLING_ROADSIDE_PER_HA = 110.0
_DEFAULT_SAPLING_VISIBLE_CORRIDOR_PER_HA = 85.0
_DEFAULT_SAPLING_CORE_PER_HA = 50.0
_DEFAULT_EDGE_UNDERGROWTH_PER_HA = 165.0
_DEFAULT_VISIBLE_UNDERGROWTH_PER_HA = 100.0
_DEFAULT_CORE_FERN_PER_HA = 22.0
_DEFAULT_CORE_BUSH_FALLBACK_PER_HA = 55.0

#: Rural road keepout margin outside asphalt edge (m) when not urban/bridge.
_RURAL_ROAD_KEEPOUT_MARGIN_M = 6.5
#: Urban road keepout margin outside curb edge (m) so boulevard trees >=2.6m clear can spawn.
_URBAN_ROAD_KEEPOUT_MARGIN_M = 2.6
#: Minimum clearance (m) from road curb edge for urban boulevard avenue trees.
_BOULEVARD_CURB_CLEARANCE_M = 2.6
#: Minimum clearance (m) from road curb edge for urban shrubs/hedges in medians (>=1.8m, clears 4m medians).
_BOULEVARD_BUSH_CURB_CLEARANCE_M = 2.05
#: Minimum clearance (m) from road curb edge for courtyard/verge edge bushes (outside hardscape & medians).
_COURTYARD_BUSH_CURB_CLEARANCE_M = 1.8
#: Minimum clearance (m) from building walls for urban trees and bushes.
_URBAN_TREE_BLD_MARGIN_M = 3.2
_URBAN_BUSH_BLD_MARGIN_M = 2.0
#: Minimum clearance (m) from road curb edge for explicit OSM natural=tree / tree_row.
_EXPLICIT_TREE_CURB_CLEARANCE_M = 1.8
#: Minimum clearance (m) from pedestrian fences and poles/masts for trees and shrubs.
_URBAN_FENCE_CLEARANCE_M = 1.8
_URBAN_POLE_CLEARANCE_M = 1.8
#: Nominal spacing (m) between trees along an OSM natural=tree_row polyline.
_TREE_ROW_SPACING_M = 8.0
#: Default minimum share of max_trees reserved for urban greenery + roadside belts before rural fill.
_DEFAULT_MIN_URBAN_SHARE = 0.45
#: Fraction of reserved urban+belt share guaranteed for rural highway/railway shelterbelts (~28.8k on 320k).
_SHELTERBELT_RESERVED_FRACTION = 0.20
#: Sightline triangle arm distance (m) back along each leg from junction center (beyond half_w).
_SIGHTLINE_ARM_M = 12.0
#: Crosswalk sightline keepout radius (m).
_CROSSWALK_KEEPOUT_M = 6.0
#: Minimum clearance (m) from emitted urban hardscape (sidewalks, walkways, bus pads, driveways, aprons, AZS).
_URBAN_HARDSCAPE_KEEPOUT_MARGIN_M = 0.9
#: Default outward clearance (m) around caller-supplied exclusion polygons (AZS, playgrounds, parking, plazas).
_DEFAULT_EXCLUSION_MARGIN_M = 1.0
#: Urban park / square target densities (stems / ha).
_PARK_CANOPY_DENSITY_PER_HA = 85.0
_PARK_SHRUB_DENSITY_PER_HA = 45.0
_URBAN_GREEN_DENSITY_PER_HA = 48.0
#: Urban open-block sightline infill grid size (m) and per-hectare target stem ranges.
_URBAN_INFILL_CELL_M = 100.0
_URBAN_INFILL_CORE_TARGET_RANGE = (42, 56)
_URBAN_INFILL_BLOCK_TARGET_RANGE = (34, 46)
_URBAN_INFILL_GAP_TARGET_RANGE = (22, 35)
#: Terrain layers that come from broad OSM commercial/industrial landcover or dilated building halos
#: and may be bypassed in urban_exact_mode when exact 2D urban_hardscape_geoms are supplied.
_URBAN_RELAXED_TERRAIN_LAYERS = frozenset({"Concrete", "Asphalt_worn"})
#: Rural highway shelterbelt (лесополоса) road classes and minimum road clearance (m).
_SHELTERBELT_ROAD_CLASSES = frozenset({"trunk", "primary", "secondary"})
_SHELTERBELT_MIN_ROAD_CLEARANCE_M = 8.5
#: Terrain material names (lowercased) that represent water or wet riverbeds and must never receive trees.
#: Matches real ``DEFAULT_MATERIAL_ORDER`` layer names (``RiverbankSoil``) as well as Water / WaterBed.
_WATER_TERRAIN_LAYER_NAMES = frozenset(
    {
        "water",
        "waterbed",
        "riverwater",
        "riverbanksoil",
        "lake",
        "ocean",
    }
)

#: Minimum groundcover fern spacing (m) and minimum clearance from woody trunks (m).
_FERN_SPACING_M = 0.9
_FERN_TRUNK_CLEARANCE_M = 0.8

#: Priority highway classes used when ranking roadside forest proximity.
_PRIORITY_HIGHWAY_CLASSES = frozenset(
    {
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
    }
)

#: Low-priority rural paths/tracks ignored as corridor anchors when paved/main roads exist.
_LOW_PRIORITY_HIGHWAY_CLASSES = frozenset(
    {
        "track",
        "path",
        "footway",
        "cycleway",
        "steps",
    }
)

#: Per-polygon tree cap in Pass 1 so every roadside forest gets coverage.
_PASS1_MAX_TREES_PER_POLY = 300

#: Default terrain grid resolution / cell size fallbacks.
_DEFAULT_GRID_SIZE = 2048
_DEFAULT_CELL_SIZE_M = 1.0

#: Minimum trunk-to-trunk spacing in metres to prevent overlapping trees.
_MIN_TREE_SPACING_M = 2.5

#: Standard BeamNG install directories probed when auto-detecting .link sources.
_DEFAULT_BEAMNG_CANDIDATES: tuple[Path, ...] = (
    Path(r"F:\SteamLibrary\steamapps\common\BeamNG.drive"),
    Path(r"C:\Program Files (x86)\Steam\steamapps\common\BeamNG.drive"),
    Path(r"D:\SteamLibrary\steamapps\common\BeamNG.drive"),
)

#: Offline Central Russian summer mix (10 species: birch, beech, oak, bushes) using /assets/.
SPECIES_DATA: dict[str, dict[str, Any]] = {
    # 1. Silver Birch (Берёза)
    "tree_aspen_forest_a": {
        "class": "TSForestItemData",
        "shapeFile": "/assets/meshes/foliage/trees_library/birch/tree_aspen_forest_a.dae",
        "radius": 0.35,
        "mass": 10.0,
        "windScale": 0.5,
        "lodReflectScalar": 0.0,
        "category": "birch",
    },
    "tree_aspen_forest_b": {
        "class": "TSForestItemData",
        "shapeFile": "/assets/meshes/foliage/trees_library/birch/tree_aspen_forest_b.dae",
        "radius": 0.35,
        "mass": 10.0,
        "windScale": 0.5,
        "lodReflectScalar": 0.0,
        "category": "birch",
    },
    "tree_aspen_large_a": {
        "class": "TSForestItemData",
        "shapeFile": "/assets/meshes/foliage/trees_library/birch/tree_aspen_large_a.dae",
        "radius": 0.35,
        "mass": 10.0,
        "windScale": 0.5,
        "lodReflectScalar": 0.0,
        "category": "birch",
    },
    "tree_aspen_small_a": {
        "class": "TSForestItemData",
        "shapeFile": "/assets/meshes/foliage/trees_library/birch/tree_aspen_small_a.dae",
        "radius": 0.30,
        "mass": 10.0,
        "windScale": 0.5,
        "lodReflectScalar": 0.0,
        "category": "birch",
    },
    # 2. Broadleaf Canopy & Undergrowth (Бук)
    "tree_beech_forest_a": {
        "class": "TSForestItemData",
        "shapeFile": "/assets/meshes/foliage/trees_library/beech/tree_beech_forest_a.dae",
        "radius": 0.40,
        "mass": 10.0,
        "windScale": 0.5,
        "lodReflectScalar": 0.0,
        "category": "beech",
    },
    "tree_beech_small_b": {
        "class": "TSForestItemData",
        "shapeFile": "/assets/meshes/foliage/trees_library/beech/tree_beech_small_b.dae",
        "radius": 0.32,
        "mass": 10.0,
        "windScale": 0.5,
        "lodReflectScalar": 0.0,
        "category": "beech",
    },
    "tree_beech_bush_a": {
        "class": "ForestItemData",
        "shapeFile": "/assets/meshes/foliage/trees_library/beech/tree_beech_bush_a.dae",
        "radius": 0.30,
        "snapRotationToTerrain": True,
        "lodReflectScalar": 0.0,
        "category": "bush",
    },
    # 3. English Oak (Дуб)
    "tree_oak_forest_a": {
        "class": "TSForestItemData",
        "shapeFile": "/assets/meshes/foliage/trees_library/oak/tree_oak_forest_a.dae",
        "radius": 0.50,
        "mass": 100.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "oak",
    },
    "tree_oak_sml_a": {
        "class": "TSForestItemData",
        "shapeFile": "/assets/meshes/foliage/trees_library/oak/tree_oak_sml_a.dae",
        "radius": 0.35,
        "mass": 20.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "oak",
    },
    "tree_oak_bush_a": {
        "class": "TSForestItemData",
        "shapeFile": "/assets/meshes/foliage/trees_library/oak/tree_oak_bush_a.dae",
        "radius": 0.30,
        "mass": 2.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "bush",
    },
}

#: Stock tree/fern shapes linked from east_coast_usa & italy via .link files.
#: Linking east_coast_usa birch/beech/oak ships their 1024x1024 pre-baked summer
#: green .imposter.dds files cleanly (avoiding global temp/assets/ cache).
#: Notice ``scots_pine_tree`` avoids colliding with Material ``scots_pine``.
LINKED_SPECIES_DATA: dict[str, dict[str, Any]] = {
    "tree_aspen_forest_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_aspen/tree_aspen_forest_a.dae",
        "radius": 0.35,
        "mass": 40.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "birch",
    },
    "tree_aspen_forest_b": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_aspen/tree_aspen_forest_b.dae",
        "radius": 0.35,
        "mass": 45.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "birch",
    },
    "tree_aspen_large_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_aspen/tree_aspen_large_a.dae",
        "radius": 0.35,
        "mass": 50.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "birch",
    },
    "tree_aspen_small_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_aspen/tree_aspen_small_a.dae",
        "radius": 0.30,
        "mass": 15.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "birch",
    },
    "tree_beech_forest_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_beech/tree_beech_forest_a.dae",
        "radius": 0.40,
        "mass": 20.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "beech",
    },
    "tree_beech_small_b": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_beech/tree_beech_small_b.dae",
        "radius": 0.32,
        "mass": 10.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "beech",
    },
    "tree_beech_bush_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_beech/tree_beech_bush_a.dae",
        "radius": 0.30,
        "mass": 2.0,
        "windScale": 0.4,
        "snapRotationToTerrain": True,
        "lodReflectScalar": 0.0,
        "category": "bush",
    },
    "tree_oak_forest_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_oak/tree_oak_forest_a.dae",
        "radius": 0.50,
        "mass": 100.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "oak",
    },
    "tree_oak_sml_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_oak/tree_oak_sml_a.dae",
        "radius": 0.35,
        "mass": 20.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "oak",
    },
    "tree_oak_bush_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_oak/tree_oak_bush_a.dae",
        "radius": 0.30,
        "mass": 2.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "bush",
    },
    "tree_douglasfir_large_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_douglasfir/tree_douglasfir_large_a.dae",
        "radius": 0.50,
        "mass": 70.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "conifer",
    },
    "tree_douglasfir_small_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_douglasfir/tree_douglasfir_small_a.dae",
        "radius": 0.35,
        "mass": 15.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "conifer",
    },
    "tree_douglasfir_small_b": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_douglasfir/tree_douglasfir_small_b.dae",
        "radius": 0.35,
        "mass": 10.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "conifer",
    },
    "tree_douglasfir_bush_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_douglasfir/tree_douglasfir_bush_a.dae",
        "radius": 0.25,
        "mass": 2.0,
        "windScale": 0.5,
        "lodReflectScalar": 0.0,
        "category": "conifer_bush",
    },
    "scots_pine_tree": {
        "class": "TSForestItemData",
        "sourceShape": "levels/italy/art/shapes/trees/trees_italy/scots_pine.dae",
        "radius": 0.60,
        "mass": 10.0,
        "windScale": 0.5,
        "lodReflectScalar": 0.0,
        "category": "conifer",
    },
    "lush_ferns_01_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/groundcover/lush_ferns_01_a.dae",
        "radius": 0.25,
        "mass": 2.0,
        "windScale": 0.4,
        "snapRotationToTerrain": True,
        "lodReflectScalar": 0.0,
        "category": "fern",
    },
    "lush_ferns_02_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/groundcover/lush_ferns_02_a.dae",
        "radius": 0.20,
        "mass": 1.0,
        "windScale": 0.4,
        "snapRotationToTerrain": True,
        "lodReflectScalar": 0.0,
        "category": "fern",
    },
    # Additional multi-tier saplings, clumps, and edge bushes from east_coast_usa
    "tree_aspen_large_b": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_aspen/tree_aspen_large_b.dae",
        "radius": 0.35,
        "mass": 50.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "birch",
    },
    "tree_aspen_small_b": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_aspen/tree_aspen_small_b.dae",
        "radius": 0.28,
        "mass": 12.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "birch",
    },
    "tree_aspen_forest_group": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_aspen/tree_aspen_forest_group.dae",
        "radius": 0.45,
        "mass": 65.0,
        "windScale": 0.35,
        "lodReflectScalar": 0.0,
        "category": "birch",
    },
    "tree_aspen_bush_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_aspen/tree_aspen_bush_a.dae",
        "radius": 0.28,
        "mass": 2.0,
        "windScale": 0.4,
        "snapRotationToTerrain": True,
        "lodReflectScalar": 0.0,
        "category": "bush",
    },
    "tree_aspen_bush_b": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_aspen/tree_aspen_bush_b.dae",
        "radius": 0.28,
        "mass": 2.0,
        "windScale": 0.4,
        "snapRotationToTerrain": True,
        "lodReflectScalar": 0.0,
        "category": "bush",
    },
    "tree_beech_small_c": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_beech/tree_beech_small_c.dae",
        "radius": 0.30,
        "mass": 10.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "beech",
    },
    "tree_beech_small_d": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_beech/tree_beech_small_d.dae",
        "radius": 0.32,
        "mass": 14.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "beech",
    },
    "tree_aspen_small_d": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_aspen/tree_aspen_small_d.dae",
        "radius": 0.24,
        "mass": 10.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "birch",
    },
    "tree_beech_forest_group": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_beech/tree_beech_forest_group.dae",
        "radius": 0.50,
        "mass": 60.0,
        "windScale": 0.35,
        "lodReflectScalar": 0.0,
        "category": "beech",
    },
    "tree_beech_bush_b": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_beech/tree_beech_bush_b.dae",
        "radius": 0.30,
        "mass": 2.0,
        "windScale": 0.4,
        "snapRotationToTerrain": True,
        "lodReflectScalar": 0.0,
        "category": "bush",
    },
    "tree_beech_bush_c": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_beech/tree_beech_bush_c.dae",
        "radius": 0.30,
        "mass": 2.0,
        "windScale": 0.4,
        "snapRotationToTerrain": True,
        "lodReflectScalar": 0.0,
        "category": "bush",
    },
    "tree_oak_sml_b": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_oak/tree_oak_sml_b.dae",
        "radius": 0.32,
        "mass": 18.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "oak",
    },
    "tree_oak_large_a": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_oak/tree_oak_large_a.dae",
        "radius": 0.55,
        "mass": 120.0,
        "windScale": 0.35,
        "lodReflectScalar": 0.0,
        "category": "oak",
    },
    "tree_beech_large_b": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_beech/tree_beech_large_b.dae",
        "radius": 0.45,
        "mass": 35.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "beech",
    },
    "tree_oak_bush_b": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_oak/tree_oak_bush_b.dae",
        "radius": 0.30,
        "mass": 2.0,
        "windScale": 0.4,
        "snapRotationToTerrain": True,
        "lodReflectScalar": 0.0,
        "category": "bush",
    },
    "tree_douglasfir_large_b": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_douglasfir/tree_douglasfir_large_b.dae",
        "radius": 0.50,
        "mass": 70.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "conifer",
    },
    "tree_douglasfir_small_c": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_douglasfir/tree_douglasfir_small_c.dae",
        "radius": 0.32,
        "mass": 12.0,
        "windScale": 0.4,
        "lodReflectScalar": 0.0,
        "category": "conifer",
    },
    "tree_douglasfir_group": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_douglasfir/tree_douglasfir_group.dae",
        "radius": 0.60,
        "mass": 90.0,
        "windScale": 0.35,
        "lodReflectScalar": 0.0,
        "category": "conifer",
    },
    "tree_douglasfir_bush_b": {
        "class": "TSForestItemData",
        "sourceShape": "levels/east_coast_usa/art/shapes/trees/trees_douglasfir/tree_douglasfir_bush_b.dae",
        "radius": 0.25,
        "mass": 2.0,
        "windScale": 0.5,
        "lodReflectScalar": 0.0,
        "category": "conifer_bush",
    },
}

#: Category weights in offline broadleaved forests (birch 58%, beech 24%, oak 18%).
FOREST_SPECIES_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_aspen_large_a", 0.18),
    ("tree_aspen_forest_a", 0.16),
    ("tree_aspen_forest_b", 0.12),
    ("tree_aspen_small_a", 0.12),
    ("tree_beech_forest_a", 0.14),
    ("tree_beech_small_b", 0.10),
    ("tree_oak_forest_a", 0.10),
    ("tree_oak_sml_a", 0.08),
]

#: Central Russian mixed summer canopy when linked conifers are active.
FOREST_MIXED_CONIFER_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_aspen_large_a", 0.10),
    ("tree_aspen_large_b", 0.06),
    ("tree_aspen_forest_a", 0.10),
    ("tree_aspen_forest_b", 0.08),
    ("tree_aspen_forest_group", 0.06),
    ("tree_aspen_small_a", 0.05),
    ("tree_beech_forest_a", 0.08),
    ("tree_beech_forest_group", 0.05),
    ("tree_beech_small_b", 0.05),
    ("tree_oak_forest_a", 0.06),
    ("tree_oak_sml_a", 0.04),
    ("tree_douglasfir_large_a", 0.07),
    ("tree_douglasfir_large_b", 0.04),
    ("tree_douglasfir_group", 0.04),
    ("tree_douglasfir_small_a", 0.04),
    ("tree_douglasfir_small_b", 0.03),
    ("scots_pine_tree", 0.05),
]

#: Needle-leaved forest weights when OSM ``leaf_type=needleleaved`` and conifers exist.
FOREST_NEEDLE_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_douglasfir_large_a", 0.18),
    ("tree_douglasfir_large_b", 0.12),
    ("tree_douglasfir_group", 0.08),
    ("tree_douglasfir_small_a", 0.12),
    ("tree_douglasfir_small_b", 0.10),
    ("tree_douglasfir_small_c", 0.08),
    ("scots_pine_tree", 0.20),
    ("tree_aspen_forest_a", 0.07),
    ("tree_aspen_small_a", 0.05),
]

#: Mid-story sapling distribution for multi-tier forest structure.
FOREST_SAPLING_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_aspen_small_a", 0.35),
    ("tree_aspen_small_b", 0.20),
    ("tree_beech_small_b", 0.18),
    ("tree_beech_small_c", 0.12),
    ("tree_oak_sml_a", 0.09),
    ("tree_oak_sml_b", 0.06),
]

FOREST_SAPLING_WITH_CONIFER_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_aspen_small_a", 0.24),
    ("tree_aspen_small_b", 0.15),
    ("tree_beech_small_b", 0.14),
    ("tree_beech_small_c", 0.10),
    ("tree_oak_sml_a", 0.08),
    ("tree_oak_sml_b", 0.05),
    ("tree_douglasfir_small_a", 0.09),
    ("tree_douglasfir_small_b", 0.08),
    ("tree_douglasfir_small_c", 0.07),
]

SCRUB_SPECIES_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_beech_bush_a", 0.26),
    ("tree_beech_bush_b", 0.14),
    ("tree_beech_bush_c", 0.10),
    ("tree_oak_bush_a", 0.16),
    ("tree_oak_bush_b", 0.09),
    ("tree_aspen_bush_a", 0.10),
    ("tree_aspen_bush_b", 0.05),
    ("tree_aspen_small_a", 0.06),
    ("tree_beech_small_b", 0.04),
]

SCRUB_WITH_CONIFER_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_beech_bush_a", 0.20),
    ("tree_beech_bush_b", 0.12),
    ("tree_beech_bush_c", 0.08),
    ("tree_oak_bush_a", 0.12),
    ("tree_oak_bush_b", 0.08),
    ("tree_aspen_bush_a", 0.10),
    ("tree_aspen_bush_b", 0.05),
    ("tree_douglasfir_bush_a", 0.11),
    ("tree_douglasfir_bush_b", 0.07),
    ("tree_aspen_small_a", 0.04),
    ("tree_beech_small_b", 0.03),
]

FERN_SPECIES_DISTRIBUTION: list[tuple[str, float]] = [
    ("lush_ferns_01_a", 0.55),
    ("lush_ferns_02_a", 0.45),
]

#: Old/thick gnarled forest specimens forbidden in built-up urban streets, parks,
#: courtyards, and yards (reserved for rural forests & highway shelterbelts).
#: Measured DBH / root flare in east_coast_usa.zip:
#:   tree_oak_large_a: DBH 1.54m, root flare 2.59m
#:   tree_beech_large_b: DBH 2.10m, root flare 3.03m
#:   tree_oak_forest_a: 15.9m tall, root flare 0.86m
#:   tree_beech_forest_a: 20.2m tall, root flare 0.72m
URBAN_FORBIDDEN_FOREST_SPECIES: frozenset[str] = frozenset(
    {
        "tree_oak_large_a",
        "tree_oak_forest_a",
        "tree_beech_forest_a",
        "tree_beech_large_b",
        "tree_beech_forest_group",
        "tree_aspen_forest_group",
        "tree_douglasfir_large_a",
        "tree_douglasfir_large_b",
        "tree_douglasfir_group",
        "scots_pine_tree",
    }
)

#: Per-species measured trunk diameter at ~1.4m (east_coast_usa.zip) for urban canopy trees.
URBAN_SPECIES_TRUNK_DIAMETER_M: dict[str, float] = {
    "tree_beech_small_b": 0.43,
    "tree_beech_small_c": 0.36,
    "tree_beech_small_d": 0.50,
    "tree_oak_sml_a": 0.55,
    "tree_oak_sml_b": 0.47,
    "tree_aspen_large_a": 0.32,
    "tree_aspen_large_b": 0.25,
    "tree_aspen_forest_a": 0.34,
    "tree_aspen_forest_b": 0.36,
    "tree_aspen_small_b": 0.24,
    "tree_aspen_small_d": 0.18,
}

#: Urban scale caps keeping street/courtyard trunk diameters within ~0.25-0.45 m
#: (young slender birch saplings down to ~0.18 m) and natural 6-11 m heights.
URBAN_SPECIES_SCALE_LIMITS: dict[str, tuple[float, float]] = {
    "tree_beech_small_b": (0.70, 0.96),   # DBH 0.30-0.41m, h 8.0-10.9m
    "tree_beech_small_c": (0.78, 1.08),   # DBH 0.28-0.39m, h 7.7-10.7m
    "tree_beech_small_d": (0.64, 0.88),   # DBH 0.32-0.44m, h 7.8-10.7m
    "tree_oak_sml_a": (0.66, 0.82),       # DBH 0.36-0.45m, h 5.6-7.0m
    "tree_oak_sml_b": (0.70, 0.94),       # DBH 0.33-0.44m, h 6.7-8.9m
    "tree_aspen_large_a": (0.80, 1.12),   # DBH 0.26-0.36m, h 8.0-11.2m
    "tree_aspen_large_b": (0.86, 1.16),   # DBH 0.22-0.29m, h 8.6-11.6m
    "tree_aspen_forest_a": (0.68, 0.88),  # DBH 0.23-0.30m (offline/park fallback)
    "tree_aspen_forest_b": (0.64, 0.82),  # DBH 0.23-0.30m (offline fallback)
    "tree_aspen_small_a": (0.72, 0.92),   # compact young birch/aspen
    "tree_aspen_small_b": (0.95, 1.20),   # DBH 0.23-0.29m, h 5.7-7.2m
    "tree_aspen_small_d": (0.95, 1.22),   # DBH 0.17-0.22m, h 7.5-9.6m
    "tree_douglasfir_small_a": (0.72, 1.00),
    "tree_douglasfir_small_b": (0.72, 1.00),
    "tree_douglasfir_small_c": (0.72, 1.00),
}

#: Private-sector yard & orchard greenery (палисадники / огороды): slender urban specimens + shrubs.
PRIVATE_YARD_SPECIES_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_oak_sml_a", 0.15),
    ("tree_oak_sml_b", 0.10),
    ("tree_beech_small_b", 0.15),
    ("tree_beech_small_c", 0.10),
    ("tree_aspen_large_a", 0.08),
    ("tree_aspen_small_b", 0.07),
    ("tree_beech_bush_a", 0.13),
    ("tree_beech_bush_b", 0.07),
    ("tree_oak_bush_a", 0.09),
    ("tree_aspen_bush_a", 0.06),
]

#: Urban boulevard avenue trees (аллеи): slender Russian street-tree analogs (linden/maple/birch/poplar)
#: — 70% broad-leaf beech/young-oak canopy, 20% slender birch/aspen, 10% understory boulevard shrubs.
#: Never uses gnarled giant forest oak/beech specimens.
URBAN_BOULEVARD_SPECIES_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_beech_small_b", 0.20),
    ("tree_beech_small_c", 0.16),
    ("tree_beech_small_d", 0.12),
    ("tree_oak_sml_a", 0.12),
    ("tree_oak_sml_b", 0.10),
    ("tree_aspen_large_a", 0.08),
    ("tree_aspen_large_b", 0.06),
    ("tree_aspen_small_b", 0.03),
    ("tree_aspen_small_d", 0.03),
    ("tree_beech_bush_a", 0.05),
    ("tree_oak_bush_a", 0.05),
]

#: Urban courtyard & pocket-park clusters (дворы / скверы): ~60% slender leafy trees +
#: ~40% dense eye-level shrubs & courtyard hedges (zero gnarled forest specimens).
COURTYARD_SPECIES_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_beech_small_b", 0.14),
    ("tree_beech_small_c", 0.12),
    ("tree_beech_small_d", 0.07),
    ("tree_oak_sml_a", 0.09),
    ("tree_oak_sml_b", 0.07),
    ("tree_aspen_large_a", 0.06),
    ("tree_aspen_large_b", 0.05),
    ("tree_beech_bush_a", 0.16),
    ("tree_beech_bush_b", 0.07),
    ("tree_oak_bush_a", 0.11),
    ("tree_aspen_bush_a", 0.06),
]

#: Urban verge/hedge shrub mix used for boulevard & open-block understory accents.
URBAN_SHRUB_SPECIES_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_beech_bush_a", 0.34),
    ("tree_beech_bush_b", 0.22),
    ("tree_oak_bush_a", 0.26),
    ("tree_aspen_bush_a", 0.18),
]

#: Lush broadleaf bushes framing apartment courtyard edges (beech & oak bushes).
COURTYARD_EDGE_BUSH_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_beech_bush_a", 0.38),
    ("tree_beech_bush_b", 0.27),
    ("tree_oak_bush_a", 0.35),
]

#: Rural highway & railway shelterbelt canopy mix (лесополосы: birch, oak, beech, pine/fir).
SHELTERBELT_CANOPY_SPECIES_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_aspen_large_a", 0.16),
    ("tree_aspen_forest_a", 0.12),
    ("tree_oak_forest_a", 0.15),
    ("tree_oak_large_a", 0.08),
    ("tree_oak_sml_a", 0.08),
    ("tree_beech_forest_a", 0.13),
    ("tree_beech_small_b", 0.08),
    ("scots_pine_tree", 0.11),
    ("tree_douglasfir_large_a", 0.09),
]

#: Rural shelterbelt roadside edge shrubs & young saplings.
SHELTERBELT_SHRUB_SPECIES_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_beech_bush_a", 0.24),
    ("tree_beech_bush_b", 0.14),
    ("tree_oak_bush_a", 0.18),
    ("tree_aspen_bush_a", 0.14),
    ("tree_aspen_small_a", 0.12),
    ("tree_beech_small_b", 0.10),
    ("tree_oak_sml_a", 0.08),
]


#: Riparian bank woodland mix (Ivanovo rivers/lakes: birch, willow/alder & dense moist shrubs).
RIPARIAN_SPECIES_DISTRIBUTION: list[tuple[str, float]] = [
    ("tree_aspen_forest_a", 0.14),
    ("tree_aspen_forest_b", 0.10),
    ("tree_aspen_large_a", 0.08),
    ("tree_aspen_small_a", 0.18),
    ("tree_beech_forest_a", 0.07),
    ("tree_beech_small_b", 0.14),
    ("tree_beech_bush_a", 0.13),
    ("tree_aspen_bush_a", 0.12),
    ("tree_oak_sml_a", 0.04),
]


@dataclass(frozen=True, slots=True)
class ForestSeasonPalette:
    """Season-aware vegetation composition and foliage material tint profile.

    Provides clean architectural hooks for ``summer``, ``autumn``, ``winter``,
    and ``spring`` while preserving BeamNG ``groundType`` contracts for
    ``Snow Anywhere`` mod compatibility.
    """

    season: str
    groundcover_season: str
    foliage_tint_by_category: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict
    )
    conifer_weight_mult: float = 1.0
    deciduous_weight_mult: float = 1.0
    bush_density_mult: float = 1.0
    fern_density_mult: float = 1.0
    snow_anywhere_compatible: bool = True


FOREST_SEASON_PALETTES: dict[str, ForestSeasonPalette] = {
    "summer": ForestSeasonPalette(
        season="summer",
        groundcover_season="summer",
        foliage_tint_by_category={},
        conifer_weight_mult=1.0,
        deciduous_weight_mult=1.0,
        bush_density_mult=1.0,
        fern_density_mult=1.0,
        snow_anywhere_compatible=True,
    ),
    "autumn": ForestSeasonPalette(
        season="autumn",
        groundcover_season="autumn",
        foliage_tint_by_category={
            "birch": (1.16, 0.94, 0.44, 1.0),
            "beech": (1.12, 0.78, 0.40, 1.0),
            "oak": (1.08, 0.72, 0.36, 1.0),
            "conifer": (0.90, 0.94, 0.88, 1.0),
            "fern": (1.12, 0.84, 0.46, 1.0),
        },
        conifer_weight_mult=1.05,
        deciduous_weight_mult=1.0,
        bush_density_mult=0.92,
        fern_density_mult=0.75,
        snow_anywhere_compatible=True,
    ),
    "winter": ForestSeasonPalette(
        season="winter",
        groundcover_season="winter",
        foliage_tint_by_category={
            "birch": (0.76, 0.76, 0.78, 1.0),
            "beech": (0.72, 0.70, 0.72, 1.0),
            "oak": (0.70, 0.66, 0.66, 1.0),
            "conifer": (0.84, 0.88, 0.90, 1.0),
            "fern": (0.74, 0.72, 0.70, 1.0),
            "bark": (0.92, 0.94, 0.96, 1.0),
        },
        conifer_weight_mult=1.35,
        deciduous_weight_mult=0.80,
        bush_density_mult=0.40,
        fern_density_mult=0.0,
        snow_anywhere_compatible=True,
    ),
    "spring": ForestSeasonPalette(
        season="spring",
        groundcover_season="spring",
        foliage_tint_by_category={
            "birch": (1.04, 1.08, 0.86, 1.0),
            "beech": (1.02, 1.06, 0.84, 1.0),
            "oak": (1.02, 1.05, 0.86, 1.0),
            "conifer": (0.98, 1.02, 0.94, 1.0),
            "fern": (1.02, 1.06, 0.88, 1.0),
        },
        conifer_weight_mult=1.0,
        deciduous_weight_mult=1.0,
        bush_density_mult=0.88,
        fern_density_mult=0.60,
        snow_anywhere_compatible=True,
    ),
}


def resolve_forest_season_palette(season: str = "summer") -> ForestSeasonPalette:
    """Resolve the :class:`ForestSeasonPalette` for ``season``."""
    key = (season or "summer").strip().lower()
    if key not in FOREST_SEASON_PALETTES:
        valid = ", ".join(VALID_SEASONS)
        raise ValueError(f"Unsupported forest season {season!r}; expected one of: {valid}")
    return FOREST_SEASON_PALETTES[key]


def _material_foliage_category(mat_key: str, spec: dict[str, Any]) -> str | None:
    """Classify a stock tree material key for seasonal tint modulation."""
    if spec.get("collisionProxy"):
        return None
    low = mat_key.lower()
    if "bark" in low or "trunk" in low or "branch" in low:
        return "bark"
    if "birch" in low:
        return "birch"
    if "beech" in low:
        return "beech"
    if "oak" in low or "moss" in low:
        return "oak"
    if "fir" in low or "pine" in low:
        return "conifer"
    if "forest_vegetation" in low:
        return "fern"
    return None


def _is_bush_species(sp_key: str) -> bool:
    """Return True if ``sp_key`` is a shrub/bush forest item rather than a canopy tree."""
    return "bush" in sp_key

#: Verified summer tree and groundcover materials referencing direct /assets/ DDS textures.
STOCK_TREE_MATERIALS: dict[str, dict[str, Any]] = {
    # Birch (summer green t_birch_leaves — never autumn/industrial t_birch_leaves_ind!)
    "Birch_Bark_01": {
        "baseColorMap": "/assets/materials/tree/birch/t_birch_bark/t_birch_bark_b.color.dds",
        "normalMap": "/assets/materials/tree/birch/t_birch_bark/t_birch_bark_nm.normal.dds",
        "roughnessMap": "/assets/materials/tree/birch/t_birch_bark/t_birch_bark_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/birch/t_birch_bark/t_birch_bark_ao.data.dds",
        "baseColorFactor": [0.854701996, 0.854701996, 0.854701996, 1.0],
        "groundType": "WOOD",
    },
    "Birch_Branch_01": {
        "baseColorMap": "/assets/materials/tree/birch/t_birch_branch/t_birch_branch_b.color.dds",
        "normalMap": "/assets/materials/tree/birch/t_birch_branch/t_birch_branch_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/birch/t_birch_branch/t_birch_branch_o.data.dds",
        "roughnessMap": "/assets/materials/tree/birch/t_birch_branch/t_birch_branch_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/birch/t_birch_branch/t_birch_branch_ao.data.dds",
        "baseColorFactor": [0.608137012, 0.608137012, 0.608137012, 1.0],
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 60,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 0.01,
        "groundType": "WOOD",
    },
    "m_ind_birch_leaves_01": {
        "baseColorMap": "/assets/materials/tree/birch/t_birch_leaves/t_birch_leaves_b.color.dds",
        "normalMap": "/assets/materials/tree/birch/t_birch_leaves/t_birch_leaves_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/birch/t_birch_leaves/t_birch_leaves_o.data.dds",
        "roughnessMap": "/assets/materials/tree/birch/t_birch_leaves/t_birch_leaves_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/birch/t_birch_leaves/t_birch_leaves_ao.data.dds",
        "baseColorFactor": [0.996078491, 0.996078491, 0.996078491, 1.0],
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 100,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "LEAVES_THIN",
    },
    "Birch_Leaves_01": {
        "baseColorMap": "/assets/materials/tree/birch/t_birch_leaves/t_birch_leaves_b.color.dds",
        "normalMap": "/assets/materials/tree/birch/t_birch_leaves/t_birch_leaves_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/birch/t_birch_leaves/t_birch_leaves_o.data.dds",
        "roughnessMap": "/assets/materials/tree/birch/t_birch_leaves/t_birch_leaves_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/birch/t_birch_leaves/t_birch_leaves_ao.data.dds",
        "baseColorFactor": [0.996078491, 0.996078491, 0.996078491, 1.0],
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 100,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "LEAVES_THIN",
    },
    "m_birch_leaves_distant": {
        "baseColorMap": "/assets/materials/tree/birch/t_birch_leaves_distant/t_birch_leaves_distant_b.color.dds",
        "normalMap": "/assets/materials/tree/birch/t_birch_leaves_distant/t_birch_leaves_distant_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/birch/t_birch_leaves_distant/t_birch_leaves_distant_o.data.dds",
        "roughnessMap": "/assets/materials/tree/birch/t_birch_leaves_distant/t_birch_leaves_distant_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/birch/t_birch_leaves_distant/t_birch_leaves_distant_ao.data.dds",
        "alphaTest": True,
        "alphaRef": 80,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "LEAVES_THIN",
    },
    # Beech (summer green)
    "beech_trunk": {
        "baseColorMap": "/assets/materials/tree/beech/t_beech_trunk/t_beech_bark_b.color.dds",
        "normalMap": "/assets/materials/tree/beech/t_beech_trunk/t_beech_bark_nm.normal.dds",
        "roughnessMap": "/assets/materials/tree/beech/t_beech_trunk/t_beech_bark_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/beech/t_beech_trunk/t_beech_bark_ao.data.dds",
        "baseColorFactor": [0.872313976, 0.854497015, 0.757090986, 1.0],
        "groundType": "WOOD",
    },
    "beech_branch_01": {
        "baseColorMap": "/assets/materials/tree/beech/t_beech_branch_01/t_beech_branch_b.color.dds",
        "normalMap": "/assets/materials/tree/beech/t_beech_branch_01/t_beech_branch_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/beech/t_beech_branch_01/t_beech_branch_o.data.dds",
        "roughnessMap": "/assets/materials/tree/beech/t_beech_branch_01/t_beech_branch_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/beech/t_beech_branch_01/t_beech_branch_ao.data.dds",
        "baseColorFactor": [0.766642988, 0.766642988, 0.766642988, 1.0],
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 75,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 0.01,
        "groundType": "WOOD",
    },
    "beech_leaves": {
        "baseColorMap": "/assets/materials/tree/beech/t_beech_leaves/t_beech_leaves_b.color.dds",
        "normalMap": "/assets/materials/tree/beech/t_beech_leaves/t_beech_leaves_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/beech/t_beech_leaves/t_beech_leaves_o.data.dds",
        "roughnessMap": "/assets/materials/tree/beech/t_beech_leaves/t_beech_leaves_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/beech/t_beech_leaves/t_beech_leaves_ao.data.dds",
        "baseColorFactor": [0.992156923, 0.992156923, 0.992156923, 1.0],
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 105,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "LEAVES_THIN",
    },
    "beech_blocker": {
        "baseColorMap": "/assets/materials/tree/beech/t_beech_blocker/t_beech_blocker_b.color.dds",
        "normalMap": "/assets/materials/tree/beech/t_beech_blocker/t_beech_blocker_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/beech/t_beech_blocker/t_beech_blocker_o.data.dds",
        "roughnessMap": "/assets/materials/tree/beech/t_beech_blocker/t_beech_blocker_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/beech/t_beech_blocker/t_beech_blocker_ao.data.dds",
        "baseColorFactor": [0.769913971, 0.828284979, 0.682407975, 1.0],
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 90,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "WOOD",
    },
    # Compiled .cdae material names for beech meshes
    "m_ind_beech_leaves": {
        "baseColorMap": "/assets/materials/tree/beech/t_beech_leaves/t_beech_leaves_b.color.dds",
        "normalMap": "/assets/materials/tree/beech/t_beech_leaves/t_beech_leaves_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/beech/t_beech_leaves/t_beech_leaves_o.data.dds",
        "roughnessMap": "/assets/materials/tree/beech/t_beech_leaves/t_beech_leaves_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/beech/t_beech_leaves/t_beech_leaves_ao.data.dds",
        "baseColorFactor": [0.992156923, 0.992156923, 0.992156923, 1.0],
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 105,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "LEAVES_THIN",
    },
    "m_ind_beech_blocker": {
        "baseColorMap": "/assets/materials/tree/beech/t_beech_blocker/t_beech_blocker_b.color.dds",
        "normalMap": "/assets/materials/tree/beech/t_beech_blocker/t_beech_blocker_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/beech/t_beech_blocker/t_beech_blocker_o.data.dds",
        "roughnessMap": "/assets/materials/tree/beech/t_beech_blocker/t_beech_blocker_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/beech/t_beech_blocker/t_beech_blocker_ao.data.dds",
        "baseColorFactor": [0.769913971, 0.828284979, 0.682407975, 1.0],
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 90,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "WOOD",
    },
    "m_beech_leaves_distant": {
        "baseColorMap": "/assets/materials/tree/beech/t_beech_leaves_distant/t_beech_leaves_distant_b.color.dds",
        "normalMap": "/assets/materials/tree/beech/t_beech_leaves_distant/t_beech_leaves_distant_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/beech/t_beech_leaves_distant/t_beech_leaves_distant_o.data.dds",
        "roughnessMap": "/assets/materials/tree/beech/t_beech_leaves_distant/t_beech_leaves_distant_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/beech/t_beech_leaves_distant/t_beech_leaves_distant_ao.data.dds",
        "alphaTest": True,
        "alphaRef": 80,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "LEAVES_THIN",
    },
    # Oak (summer green t_oak_leaves_02)
    "Oak_bark_01": {
        "baseColorMap": "/assets/materials/tree/oak/t_oak_bark/t_oak_bark_b.color.dds",
        "normalMap": "/assets/materials/tree/oak/t_oak_bark/t_oak_bark_nm.normal.dds",
        "roughnessMap": "/assets/materials/tree/oak/t_oak_bark/t_oak_bark_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/oak/t_oak_bark/t_oak_bark_ao.data.dds",
        "baseColorFactor": [0.862744987, 0.862744987, 0.862744987, 1.0],
        "groundType": "WOOD",
    },
    "Oak_branch_01": {
        "baseColorMap": "/assets/materials/tree/oak/t_oak_branch_01/t_oak_branch_b.color.dds",
        "normalMap": "/assets/materials/tree/oak/t_oak_branch_01/t_oak_branch_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/oak/t_oak_branch_01/t_oak_branch_o.data.dds",
        "roughnessMap": "/assets/materials/tree/oak/t_oak_branch_01/t_oak_branch_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/oak/t_oak_branch_01/t_oak_branch_ao.data.dds",
        "baseColorFactor": [0.590524971, 0.590524971, 0.590524971, 1.0],
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 50,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 0.01,
        "groundType": "WOOD",
    },
    "Oak_branch_02": {
        "baseColorMap": "/assets/materials/tree/oak/t_oak_branch_02/t_oak_branch_02_b.color.dds",
        "normalMap": "/assets/materials/tree/oak/t_oak_branch_02/t_oak_branch_02_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/oak/t_oak_branch_02/t_oak_branch_02_o.data.dds",
        "roughnessMap": "/assets/materials/tree/oak/t_oak_branch_02/t_oak_branch_02_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/oak/t_oak_branch_02/t_oak_branch_02_ao.data.dds",
        "baseColorFactor": [0.471644998, 0.471644998, 0.471644998, 1.0],
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 75,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 0.01,
        "groundType": "WOOD",
    },
    "Moss_01": {
        "baseColorMap": "/assets/materials/tree/oak/t_moss/t_moss_b.color.dds",
        "normalMap": "/assets/materials/tree/oak/t_moss/t_moss_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/oak/t_moss/t_moss_o.data.dds",
        "roughnessMap": "/assets/materials/tree/oak/t_moss/t_moss_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/oak/t_moss/t_moss_ao.data.dds",
        "baseColorFactor": [0.996078491, 0.996078491, 0.996078491, 1.0],
        "alphaTest": True,
        "alphaRef": 139,
        "doubleSided": True,
        "translucentZWrite": True,
        "groundType": "GRASS",
    },
    "m_oak_leaves_01": {
        "baseColorMap": "/assets/materials/tree/oak/t_oak_leaves_02/t_oak_leaves_02_b.color.dds",
        "normalMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_o.data.dds",
        "roughnessMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_ao.data.dds",
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 120,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "translucentZWrite": True,
        "groundType": "LEAVES_THIN",
    },
    "m_oak_leaves_02": {
        "baseColorMap": "/assets/materials/tree/oak/t_oak_leaves_02/t_oak_leaves_02_b.color.dds",
        "normalMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_o.data.dds",
        "roughnessMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_ao.data.dds",
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 120,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "translucentZWrite": True,
        "groundType": "LEAVES_THIN",
    },
    "oak_leaves_01": {
        "baseColorMap": "/assets/materials/tree/oak/t_oak_leaves_02/t_oak_leaves_02_b.color.dds",
        "normalMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_o.data.dds",
        "roughnessMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_ao.data.dds",
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 120,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "translucentZWrite": True,
        "groundType": "LEAVES_THIN",
    },
    "oak_leaves_02": {
        "baseColorMap": "/assets/materials/tree/oak/t_oak_leaves_02/t_oak_leaves_02_b.color.dds",
        "normalMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_o.data.dds",
        "roughnessMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/oak/t_oak_leaves_01/t_oak_leaves_ao.data.dds",
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 120,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "translucentZWrite": True,
        "groundType": "LEAVES_THIN",
    },
    "m_oak_leaves_distant": {
        "baseColorMap": "/assets/materials/tree/oak/t_oak_leaves_distant/t_oak_leaves_distant_b.color.dds",
        "normalMap": "/assets/materials/tree/oak/t_oak_leaves_distant/t_oak_leaves_distant_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/oak/t_oak_leaves_distant/t_oak_leaves_distant_o.data.dds",
        "roughnessMap": "/assets/materials/tree/oak/t_oak_leaves_distant/t_oak_leaves_distant_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/oak/t_oak_leaves_distant/t_oak_leaves_distant_ao.data.dds",
        "alphaTest": True,
        "alphaRef": 90,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "LEAVES_THIN",
    },
    # Douglas Fir / Spruce (linked meshes from east_coast_usa, direct /assets/ textures)
    "fir_bark": {
        "baseColorMap": "/assets/materials/tree/fir/t_fir_bark/t_fir_bark_b.color.dds",
        "normalMap": "/assets/materials/tree/fir/t_fir_bark/t_fir_bark_nm.normal.dds",
        "roughnessMap": "/assets/materials/tree/fir/t_fir_bark/t_fir_bark_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/fir/t_fir_bark/t_fir_bark_ao.data.dds",
        "baseColorFactor": [0.726626992, 0.726619005, 0.726619005, 1.0],
        "groundType": "WOOD",
    },
    "fir_leaves": {
        "baseColorMap": "/assets/materials/tree/fir/t_fir_leaves/t_fir_leaves_b.color.dds",
        "normalMap": "/assets/materials/tree/fir/t_fir_leaves/t_fir_leaves_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/fir/t_fir_leaves/t_fir_leaves_o.data.dds",
        "roughnessMap": "/assets/materials/tree/fir/t_fir_leaves/t_fir_leaves_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/fir/t_fir_leaves/t_fir_leaves_ao.data.dds",
        "baseColorFactor": [0.996078491, 0.996078491, 0.996078491, 1.0],
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 75,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "LEAVES_THIN",
    },
    "fir_leaves_02": {
        "baseColorMap": "/assets/materials/tree/fir/t_fir_leaves_02/t_fir_leaves_02_b.color.dds",
        "normalMap": "/assets/materials/tree/fir/t_fir_leaves/t_fir_leaves_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/fir/t_fir_leaves/t_fir_leaves_o.data.dds",
        "roughnessMap": "/assets/materials/tree/fir/t_fir_leaves/t_fir_leaves_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/fir/t_fir_leaves/t_fir_leaves_ao.data.dds",
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 75,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "LEAVES_THIN",
    },
    "fir_leaves_dead": {
        "baseColorMap": "/assets/materials/tree/fir/t_fir_leaves_dead/t_fir_leaves_dead_b.color.dds",
        "normalMap": "/assets/materials/tree/fir/t_fir_leaves_dead/t_fir_leaves_dead_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/fir/t_fir_leaves_dead/t_fir_leaves_dead_o.data.dds",
        "roughnessMap": "/assets/materials/tree/fir/t_fir_leaves_dead/t_fir_leaves_dead_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/fir/t_fir_leaves_dead/t_fir_leaves_dead_ao.data.dds",
        "baseColorFactor": [0.727016985, 0.727016985, 0.727016985, 1.0],
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 76,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 0.1,
        "groundType": "LEAVES_THIN",
    },
    "m_fir_leaves_distant": {
        "baseColorMap": "/assets/materials/tree/fir/t_fir_leaves_distant/t_fir_leaves_distant_b.color.dds",
        "normalMap": "/assets/materials/tree/fir/t_fir_leaves_distant/t_fir_leaves_distant_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/fir/t_fir_leaves_distant/t_fir_leaves_distant_o.data.dds",
        "roughnessMap": "/assets/materials/tree/fir/t_fir_leaves_distant/t_fir_leaves_distant_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/fir/t_fir_leaves_distant/t_fir_leaves_distant_ao.data.dds",
        "alphaTest": True,
        "alphaRef": 65,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "LEAVES_THIN",
    },
    "m_fir_leaves_distant_02": {
        "baseColorMap": "/assets/materials/tree/fir/t_fir_leaves_distant_02/t_fir_leaves_distant_02_b.color.dds",
        "normalMap": "/assets/materials/tree/fir/t_fir_leaves_distant/t_fir_leaves_distant_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/fir/t_fir_leaves_distant/t_fir_leaves_distant_o.data.dds",
        "roughnessMap": "/assets/materials/tree/fir/t_fir_leaves_distant/t_fir_leaves_distant_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/fir/t_fir_leaves_distant/t_fir_leaves_distant_ao.data.dds",
        "alphaTest": True,
        "alphaRef": 65,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "LEAVES_THIN",
    },
    # Scots Pine (linked mesh from italy, direct /assets/ textures)
    "scots_pine_trunk": {
        "baseColorMap": "/assets/materials/tree/scots_pine/t_scots_pine_trunk/t_scots_pine_bark_b.color.dds",
        "normalMap": "/assets/materials/tree/scots_pine/t_scots_pine_trunk/t_scots_pine_bark_nm.normal.dds",
        "roughnessMap": "/assets/materials/tree/scots_pine/t_scots_pine_trunk/t_scots_pine_bark_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/scots_pine/t_scots_pine_trunk/t_scots_pine_bark_ao.data.dds",
        "baseColorFactor": [0.674180984, 0.674180984, 0.674180984, 1.0],
        "groundType": "WOOD",
    },
    "scots_pine_branches": {
        "baseColorMap": "/assets/materials/tree/scots_pine/t_scots_pine_branches/t_scots_pine_branches_b.color.dds",
        "normalMap": "/assets/materials/tree/scots_pine/t_scots_pine_branches/t_scots_pine_branches_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/scots_pine/t_scots_pine_branches/t_scots_pine_branches_o.data.dds",
        "roughnessMap": "/assets/materials/tree/scots_pine/t_scots_pine_branches/t_scots_pine_branches_r.data.dds",
        "baseColorFactor": [0.586121976, 0.586121976, 0.586121976, 1.0],
        "alphaTest": True,
        "alphaRef": 80,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 0.01,
        "groundType": "WOOD",
    },
    "scots_pine": {
        "baseColorMap": "/assets/materials/tree/scots_pine/t_scots_pine/t_scots_pine_b.color.dds",
        "normalMap": "/assets/materials/tree/scots_pine/t_scots_pine/t_scots_pine_nm.normal.dds",
        "opacityMap": "/assets/materials/tree/scots_pine/t_scots_pine/t_scots_pine_o.data.dds",
        "roughnessMap": "/assets/materials/tree/scots_pine/t_scots_pine/t_scots_pine_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/tree/scots_pine/t_scots_pine/t_scots_pine_ao.data.dds",
        "baseColorFactor": [0.999989986, 1.0, 0.999994993, 1.0],
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 80,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "LEAVES_THIN",
    },
    # Lush Ferns groundcover (linked meshes from east_coast_usa, direct /assets/ textures)
    "forest_vegetation": {
        "baseColorMap": "/assets/materials/foliage/groundcover/t_forest_vegetation/t_undergrowth_01_b.color.dds",
        "normalMap": "/assets/materials/foliage/groundcover/t_forest_vegetation/t_undergrowth_01_nm.normal.dds",
        "opacityMap": "/assets/materials/foliage/groundcover/t_forest_vegetation/t_undergrowth_01_o.data.dds",
        "roughnessMap": "/assets/materials/foliage/groundcover/t_forest_vegetation/t_undergrowth_01_r.data.dds",
        "ambientOcclusionMap": "/assets/materials/foliage/groundcover/t_forest_vegetation/t_undergrowth_01_ao.data.dds",
        "pixelSpecular": True,
        "alphaTest": True,
        "alphaRef": 80,
        "doubleSided": True,
        "subSurface": True,
        "subSurfaceIntensity": 1.0,
        "groundType": "LEAVES_THIN",
    },
    # Collision proxy materials
    "leaves_strong": {
        "collisionProxy": True,
        "groundDepth": 0.6,
        "groundType": "leaves_strong",
    },
    "leaves_thin": {
        "collisionProxy": True,
        "groundDepth": 0.3,
        "groundType": "leaves_thin",
    },
}


@dataclass(slots=True)
class VegetationExportStats:
    """Diagnostics from vegetation/forest export."""

    total_trees: int = 0
    by_species: dict[str, int] = field(default_factory=dict)
    species_types: int = 0
    groundcover_layers: int = 0
    groundcover_max_elements: int = 0
    files_written: int = 0
    bytes_written: int = 0
    skipped_road: int = 0
    skipped_building: int = 0
    skipped_water: int = 0
    skipped_flooded: int = 0
    skipped_exclusion: int = 0
    skipped_sightline: int = 0
    skipped_spacing: int = 0
    skipped_budget: int = 0
    urban_trees_placed: int = 0
    osm_tree_points_placed: int = 0
    tree_row_trees_placed: int = 0
    urban_infill_trees_placed: int = 0
    shelterbelt_trees_placed: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-serialisable summary."""
        return {
            "total_trees": self.total_trees,
            "species_types": self.species_types,
            "by_species": dict(sorted(self.by_species.items(), key=lambda kv: -kv[1])),
            "groundcover_layers": self.groundcover_layers,
            "groundcover_max_elements": self.groundcover_max_elements,
            "files_written": self.files_written,
            "bytes_written": self.bytes_written,
            "skipped_road": self.skipped_road,
            "skipped_building": self.skipped_building,
            "skipped_water": self.skipped_water,
            "skipped_flooded": self.skipped_flooded,
            "skipped_exclusion": self.skipped_exclusion,
            "skipped_sightline": self.skipped_sightline,
            "skipped_spacing": self.skipped_spacing,
            "skipped_budget": self.skipped_budget,
            "urban_trees_placed": self.urban_trees_placed,
            "osm_tree_points_placed": self.osm_tree_points_placed,
            "tree_row_trees_placed": self.tree_row_trees_placed,
            "urban_infill_trees_placed": self.urban_infill_trees_placed,
            "shelterbelt_trees_placed": self.shelterbelt_trees_placed,
        }


def _rasterize_disk(mask: np.ndarray, cx: float, cy: float, r_px: float) -> None:
    """Rasterize a filled circle of radius r_px at (cx, cy) onto mask."""
    if r_px <= 0:
        return
    sz_r, sz_c = mask.shape
    min_r = max(0, math.floor(cy - r_px))
    max_r = min(sz_r - 1, math.ceil(cy + r_px))
    r2 = r_px * r_px
    for r in range(min_r, max_r + 1):
        dy = (r + 0.5) - cy
        rem = r2 - dy * dy
        if rem >= 0:
            dx = math.sqrt(rem)
            c_start = max(0, math.ceil(cx - dx - 0.5))
            c_end = min(sz_c - 1, math.floor(cx + dx - 0.5))
            if c_start <= c_end:
                mask[r, c_start : c_end + 1] = True


def _rasterize_polygon(mask: np.ndarray, poly_pts: Sequence[tuple[float, float]]) -> None:
    """Rasterize a 2D polygon (given as [(col, row), ...]) onto mask using scanline fill."""
    n = len(poly_pts)
    if n < 3:
        return
    sz_r, sz_c = mask.shape
    min_r = max(0, math.floor(min(p[1] for p in poly_pts)))
    max_r = min(sz_r - 1, math.ceil(max(p[1] for p in poly_pts)))
    if min_r > max_r:
        return

    # Collect non-horizontal edges
    edges: list[tuple[float, float, float, float]] = []
    for i in range(n):
        p1 = poly_pts[i]
        p2 = poly_pts[(i + 1) % n]
        if p1[1] == p2[1]:
            continue
        if p1[1] < p2[1]:
            edges.append((p1[0], p1[1], p2[0], p2[1]))
        else:
            edges.append((p2[0], p2[1], p1[0], p1[1]))

    for r in range(min_r, max_r + 1):
        y = r + 0.5
        nodes: list[float] = []
        for x1, y1, x2, y2 in edges:
            if y1 <= y < y2:
                nodes.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        nodes.sort()
        for i in range(0, len(nodes) - 1, 2):
            c_start = max(0, math.ceil(nodes[i] - 0.5))
            c_end = min(sz_c - 1, math.floor(nodes[i + 1] - 0.5))
            if c_start <= c_end:
                mask[r, c_start : c_end + 1] = True


def _rasterize_polyline(
    mask: np.ndarray, pts: Sequence[tuple[float, float]], width_px: int | float
) -> None:
    """Rasterize a thick polyline onto mask using capsule segments."""
    if len(pts) < 2:
        return
    h = max(0.5, float(width_px) / 2.0)
    for i in range(len(pts) - 1):
        c1, r1 = pts[i]
        c2, r2 = pts[i + 1]
        _rasterize_disk(mask, c1, r1, h)
        _rasterize_disk(mask, c2, r2, h)
        dc = c2 - c1
        dr = r2 - r1
        dist = math.hypot(dc, dr)
        if dist > 1e-6:
            nc = -dr / dist
            nr = dc / dist
            p0 = (c1 + nc * h, r1 + nr * h)
            p1 = (c2 + nc * h, r2 + nr * h)
            p2 = (c2 - nc * h, r2 - nr * h)
            p3 = (c1 - nc * h, r1 - nr * h)
            _rasterize_polygon(mask, [p0, p1, p2, p3])


class _RasterCanvas:
    """Unified raster canvas supporting PIL (if available) with pure-NumPy fallback."""

    def __init__(self, sz: int) -> None:
        self._sz = sz
        if _HAS_PIL and Image is not None and ImageDraw is not None:
            self._img: Any | None = Image.new("1", (sz, sz), 0)
            self._draw: Any | None = ImageDraw.Draw(self._img)
            self._mask: np.ndarray | None = None
        else:
            self._img = None
            self._draw = None
            self._mask = np.zeros((sz, sz), dtype=bool)

    def line(self, pts: list[tuple[float, float]], width: int) -> None:
        if self._draw is not None:
            self._draw.line(pts, fill=1, width=width)
        elif self._mask is not None:
            _rasterize_polyline(self._mask, pts, width)

    def polygon(self, pts: list[tuple[float, float]]) -> None:
        if self._draw is not None:
            self._draw.polygon(pts, fill=1)
        elif self._mask is not None:
            _rasterize_polygon(self._mask, pts)

    def polygon_with_holes(
        self,
        ext_pts: list[tuple[float, float]],
        hole_pts_list: Sequence[list[tuple[float, float]]],
    ) -> None:
        """Rasterize a polygon with interior holes without erasing prior canvas marks."""
        if not hole_pts_list:
            self.polygon(ext_pts)
            return
        if len(ext_pts) < 3:
            return
        xs = [p[0] for p in ext_pts]
        ys = [p[1] for p in ext_pts]
        c0 = max(0, math.floor(min(xs)) - 1)
        r0 = max(0, math.floor(min(ys)) - 1)
        c1 = min(self._sz, math.ceil(max(xs)) + 2)
        r1 = min(self._sz, math.ceil(max(ys)) + 2)
        w = c1 - c0
        h = r1 - r0
        if w <= 0 or h <= 0:
            return

        shifted_ext = [(p[0] - c0, p[1] - r0) for p in ext_pts]
        shifted_holes = [[(p[0] - c0, p[1] - r0) for p in hole] for hole in hole_pts_list if len(hole) >= 3]

        if self._img is not None and Image is not None and ImageDraw is not None:
            local_img = Image.new("1", (w, h), 0)
            local_draw = ImageDraw.Draw(local_img)
            local_draw.polygon(shifted_ext, fill=1)
            for hole in shifted_holes:
                local_draw.polygon(hole, fill=0)
            # OR-paste local mask onto main canvas so holes never clear prior roads/buildings
            self._img.paste(1, (c0, r0), local_img)
        elif self._mask is not None:
            local = np.zeros((h, w), dtype=bool)
            _rasterize_polygon(local, shifted_ext)
            if shifted_holes:
                hole_mask = np.zeros((h, w), dtype=bool)
                for hole in shifted_holes:
                    _rasterize_polygon(hole_mask, hole)
                local &= ~hole_mask
            self._mask[r0:r1, c0:c1] |= local

    def to_mask(self) -> np.ndarray:
        if self._img is not None:
            return np.array(self._img, dtype=bool, copy=True)
        if self._mask is not None:
            return self._mask
        return np.zeros((1, 1), dtype=bool)


def _resolve_float(obj: Any, attr: str, fallback: float | None, default: float) -> float:
    """Resolve a float attribute from ``obj``, treating ``None`` as missing."""
    val = getattr(obj, attr, None) if obj is not None else None
    if val is not None:
        return float(val)
    if fallback is not None:
        return float(fallback)
    return default


def _resolve_grid_params(
    build: Any,
    *,
    grid_size: int | None = None,
    cell_size_m: float | None = None,
    origin_x: float | None = None,
    origin_y: float | None = None,
) -> tuple[int, float, float, float]:
    """Resolve terrain grid (size, origin_x, origin_y, cell_size_m) consistently."""
    elevations = getattr(build, "elevations", None) if build is not None else None
    if elevations is not None:
        sz = int(elevations.shape[0])
    else:
        sz = int(grid_size) if grid_size is not None else _DEFAULT_GRID_SIZE
    ox = _resolve_float(build, "origin_x", origin_x, 0.0)
    oy = _resolve_float(build, "origin_y", origin_y, 0.0)
    cell = _resolve_float(build, "cell_size_m", cell_size_m, _DEFAULT_CELL_SIZE_M)
    return sz, ox, oy, cell


def _rasterize_buffered_ring(
    canvas: _RasterCanvas,
    ring: np.ndarray,
    to_pixel: Any,
    buffer_m: float,
) -> None:
    """Rasterize a world-space polygon ring onto ``canvas`` with optional outward buffer."""
    if buffer_m > 0:
        try:
            geom: Any = Polygon(ring)
            if not geom.is_valid:
                geom = make_valid(geom)
            buffered = geom.buffer(buffer_m)
            polys: list[Polygon] = []
            if isinstance(buffered, Polygon):
                polys = [buffered]
            elif isinstance(buffered, MultiPolygon):
                polys = list(buffered.geoms)
            elif hasattr(buffered, "geoms"):
                polys = [g for g in buffered.geoms if isinstance(g, Polygon)]
            if polys:
                for p in polys:
                    if not p.is_empty and p.area > 0:
                        pix_pts = [
                            to_pixel(float(c[0]), float(c[1])) for c in p.exterior.coords
                        ]
                        canvas.polygon(pix_pts)
                return
        except Exception:
            pass
    pix_pts = [to_pixel(float(p[0]), float(p[1])) for p in ring]
    canvas.polygon(pix_pts)


_URBAN_ROAD_CLASSES = frozenset(
    {
        "residential",
        "living_street",
        "service",
        "footway",
        "pedestrian",
        "cycleway",
    }
)


def _build_building_centroid_tree(
    buildings: Sequence[BuildingFootprint] | None,
) -> tuple[STRtree | None, np.ndarray | None]:
    """Build an ``STRtree`` of building centroids for fast urban proximity checks."""
    if not buildings:
        return None, None
    pts: list[Point] = []
    for bld in buildings:
        ring = getattr(bld, "ring", None)
        if ring is None and isinstance(bld, np.ndarray):
            ring = bld
        if ring is None or len(ring) < 3:
            continue
        arr = np.asarray(ring, dtype=np.float64)
        pts.append(Point(float(arr[:, 0].mean()), float(arr[:, 1].mean())))
    if not pts:
        return None, None
    return STRtree(pts), np.asarray(pts, dtype=object)


def _is_urban_road(
    road: Any,
    pts: Sequence[Any],
    bld_tree: STRtree | None,
    bld_arr: np.ndarray | None,
    *,
    urban_radius_m: float = 90.0,
) -> bool:
    """Return True when ``road`` is an urban street or passes near buildings."""
    hw = str(getattr(road, "highway", "") or "").strip().lower()
    if hw in _URBAN_ROAD_CLASSES:
        return True
    if bld_tree is None or bld_arr is None or len(pts) < 2:
        return False
    line = LineString([(float(p[0]), float(p[1])) for p in pts])
    if line.is_empty:
        return False
    return len(bld_tree.query(line.buffer(urban_radius_m))) > 0


def _rasterize_shapely_polygon(
    canvas: _RasterCanvas,
    poly: Polygon,
    to_pixel: Any,
) -> None:
    """Rasterize a Shapely Polygon onto ``canvas``, preserving interior holes."""
    if poly.is_empty or poly.area <= 0.0:
        return
    ext_pts = [to_pixel(float(c[0]), float(c[1])) for c in poly.exterior.coords]
    hole_pts = [
        [to_pixel(float(c[0]), float(c[1])) for c in ring.coords]
        for ring in poly.interiors
        if len(ring.coords) >= 4
    ]
    canvas.polygon_with_holes(ext_pts, hole_pts)


def _road_keepout_half_width(road: Any, *, is_urban: bool) -> float:
    """Return half-width (m) for road keepout including shoulders/sidewalks: tighter urban, +6.5m rural/bridge."""
    width_m = float(getattr(road, "width_m", 6.0) or 6.0)
    half_w = float(getattr(road, "half_width_m", None) or (width_m * 0.5))
    shoulder_m = float(getattr(road, "shoulder_width_m", 0.0) or 0.0)
    sidewalk_m = float(getattr(road, "sidewalk_width_m", 0.0) or 0.0)
    base_hw = half_w + shoulder_m + sidewalk_m
    if getattr(road, "bridge", False):
        return base_hw + _RURAL_ROAD_KEEPOUT_MARGIN_M
    if is_urban:
        return base_hw + _URBAN_ROAD_KEEPOUT_MARGIN_M
    return base_hw + _RURAL_ROAD_KEEPOUT_MARGIN_M


def _collect_exclusion_polygons(
    exclusion_polygons: Sequence[Any] | None,
    *,
    margin_m: float = _DEFAULT_EXCLUSION_MARGIN_M,
) -> list[Polygon]:
    """Convert caller-supplied exclusion polygons (AZS, playgrounds, parking, plazas) into Polygons."""
    if not exclusion_polygons:
        return []
    out: list[Polygon] = []
    for item in exclusion_polygons:
        out.extend(extract_polygon_list(item, margin_m=margin_m))
    return out


def _collect_urban_hardscape_polygons(
    urban_hardscape_geoms: Sequence[Any] | None,
    *,
    margin_m: float = _URBAN_HARDSCAPE_KEEPOUT_MARGIN_M,
) -> list[Polygon]:
    """Convert emitted urban hardscape geometries into buffered keepout Polygons."""
    if not urban_hardscape_geoms:
        return []
    out: list[Polygon] = []
    for item in urban_hardscape_geoms:
        if item is None:
            continue
        geom: Any = None
        if isinstance(item, (Polygon, MultiPolygon)) or hasattr(item, "geom_type"):
            geom = item
        elif hasattr(item, "polygon") and item.polygon is not None:
            geom = item.polygon
        else:
            ring = getattr(item, "ring", None)
            if ring is None:
                ring = item
            try:
                pts = np.asarray(ring, dtype=np.float64)
                if pts.ndim == 2 and pts.shape[0] >= 3:
                    geom = Polygon(pts)
            except (TypeError, ValueError):
                geom = None
        if geom is None or getattr(geom, "is_empty", True):
            continue
        if not getattr(geom, "is_valid", True):
            geom = make_valid(geom)
        if margin_m > 0.0:
            geom = geom.buffer(margin_m)
        out.extend(_geom_to_polygons(geom))
    return out


#: Strict tree keepout margin around religious buildings (churches, cathedrals, chapels).
CHURCH_TREE_KEEPOUT_M: float = 15.0
_PREOBRAZHENSKY_ID = 123304196
_PREOBRAZHENSKY_PLAZA_M = 4.0

_RELIGIOUS_BUILDING_VALUES = frozenset({
    "church",
    "cathedral",
    "chapel",
    "monastery",
    "mosque",
    "synagogue",
    "place_of_worship",
})


def _is_religious_building(bld: Any) -> bool:
    """Return True if ``bld`` represents a church, cathedral, chapel, or place of worship."""
    for attr in ("building_tag", "klass", "archetype"):
        val = str(getattr(bld, attr, "") or "").strip().lower()
        if val in _RELIGIOUS_BUILDING_VALUES:
            return True
    tags = getattr(bld, "tags", None) or {}
    if isinstance(tags, dict):
        if str(tags.get("building", "")).strip().lower() in _RELIGIOUS_BUILDING_VALUES:
            return True
        if str(tags.get("amenity", "")).strip().lower() == "place_of_worship":
            return True
    return False


def _building_clearance(bld: Any) -> float:
    if getattr(bld, "osm_id", None) == _PREOBRAZHENSKY_ID:
        return _PREOBRAZHENSKY_PLAZA_M
    return CHURCH_TREE_KEEPOUT_M if _is_religious_building(bld) else 2.0


def _cathedral_origin(poly: Polygon) -> tuple[float, float]:
    """Centre of the surveyed footprint envelope; independent of winding and ring sampling."""
    x0, y0, x1, y1 = poly.bounds
    return (x0 + x1) / 2, (y0 + y1) / 2


def _collect_keepout_shapes(
    roads: Sequence[Any] | None,
    buildings: Sequence[BuildingFootprint] | None,
    water: Sequence[Any] | None,
    railways: Sequence[Any] | None,
    urban_hardscape_geoms: Sequence[Any] | None = None,
    exclusion_polygons: Sequence[Any] | None = None,
    *,
    water_bank_margin_m: float = DEFAULT_WATER_BANK_MARGIN_M,
    exclusion_margin_m: float = _DEFAULT_EXCLUSION_MARGIN_M,
) -> list[Any]:
    """Build world-space Shapely polygons for rasterio keep-out rasterization."""
    shapes: list[Any] = []
    bld_tree, bld_arr = _build_building_centroid_tree(buildings)

    if roads:
        for road in roads:
            pts = getattr(road, "points", None)
            if pts is None and isinstance(road, (list, tuple)):
                pts = road
            if pts is None or len(pts) < 2:
                continue
            is_urban = _is_urban_road(road, pts, bld_tree, bld_arr)
            half_w = _road_keepout_half_width(road, is_urban=is_urban)
            geom = LineString([(float(p[0]), float(p[1])) for p in pts]).buffer(half_w)
            if not geom.is_empty:
                shapes.append(geom)

    if railways:
        for rail in railways:
            pts = getattr(rail, "points", None)
            if pts is None and isinstance(rail, (list, tuple)):
                pts = rail
            if pts is None or len(pts) < 2:
                continue
            rail_w = float(getattr(rail, "width_m", 0.0) or 0.0)
            geom = LineString([(float(p[0]), float(p[1])) for p in pts]).buffer(
                max(4.5, rail_w * 0.5 + 2.5)
            )
            if not geom.is_empty:
                shapes.append(geom)

    if buildings:
        for bld in buildings:
            ring = getattr(bld, "ring", None)
            if ring is None and isinstance(bld, np.ndarray):
                ring = bld
            if ring is None or len(ring) < 3:
                continue
            poly: Any = Polygon(ring)
            if not poly.is_valid:
                poly = make_valid(poly)
            margin_m = _building_clearance(bld)
            geom = poly.buffer(margin_m)
            if not geom.is_empty:
                shapes.append(geom)

    if water:
        shapes.extend(build_water_keepout_polygons(water, bank_margin_m=water_bank_margin_m))

    if urban_hardscape_geoms:
        shapes.extend(_collect_urban_hardscape_polygons(urban_hardscape_geoms))

    if exclusion_polygons:
        shapes.extend(_collect_exclusion_polygons(exclusion_polygons, margin_m=exclusion_margin_m))

    return shapes


def build_keepout_mask(
    build: Any,
    roads: Sequence[Any] | None = None,
    buildings: Sequence[BuildingFootprint] | None = None,
    water: Sequence[Any] | None = None,
    railways: Sequence[Any] | None = None,
    *,
    urban_hardscape_geoms: Sequence[Any] | None = None,
    exclusion_polygons: Sequence[Any] | None = None,
    water_bank_margin_m: float = DEFAULT_WATER_BANK_MARGIN_M,
    exclusion_margin_m: float = _DEFAULT_EXCLUSION_MARGIN_M,
    grid_size: int | None = None,
    cell_size_m: float | None = None,
    origin_x: float | None = None,
    origin_y: float | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Build a fast 2D boolean keep-out mask raster (True = keep out).

    Burns road corridors + shoulders + sidewalks, railways, water bodies
    (respecting ``outer_ring`` and preserving dry ``inner_rings`` islands with
    shoreline buffer), linear rivers, building footprints (+2 m wall clearance),
    urban hardscape polygons (+0.9 m), and custom ``exclusion_polygons`` (AZS,
    playgrounds, sports pitches, parking lots, hardscape plazas) into a boolean
    raster mask for O(1) clearance checks.
    """
    sz, ox, oy, cell = _resolve_grid_params(
        build,
        grid_size=grid_size,
        cell_size_m=cell_size_m,
        origin_x=origin_x,
        origin_y=origin_y,
    )

    if not _HAS_PIL and _HAS_RASTERIO and _rio_rasterize is not None and Affine is not None:
        shapes = _collect_keepout_shapes(
            roads,
            buildings,
            water,
            railways,
            urban_hardscape_geoms=urban_hardscape_geoms,
            exclusion_polygons=exclusion_polygons,
            water_bank_margin_m=water_bank_margin_m,
            exclusion_margin_m=exclusion_margin_m,
        )
        if not shapes:
            mask = np.zeros((sz, sz), dtype=bool)
        else:
            transform = Affine(cell, 0.0, ox - 0.5 * cell, 0.0, cell, oy - 0.5 * cell)
            burned = _rio_rasterize(
                [(g, 1) for g in shapes],
                out_shape=(sz, sz),
                transform=transform,
                fill=0,
                dtype=np.uint8,
                all_touched=True,
            )
            mask = burned.astype(bool)
        _mask_excluded_terrain_layers(mask, build)
        return mask, ox, oy, cell

    canvas = _RasterCanvas(sz)

    def to_pixel(wx: float, wy: float) -> tuple[float, float]:
        col = (wx - ox) / cell
        row = (wy - oy) / cell
        return (col, row)

    # 1. Roads
    if roads:
        bld_tree, bld_arr = _build_building_centroid_tree(buildings)
        for road in roads:
            pts = getattr(road, "points", None)
            if pts is None and isinstance(road, (list, tuple)):
                pts = road
            if pts is None or len(pts) < 2:
                continue
            is_urban = _is_urban_road(road, pts, bld_tree, bld_arr)
            clearance_m = 2.0 * _road_keepout_half_width(road, is_urban=is_urban)
            width_px = max(1, round(clearance_m / cell))
            pix_pts = [to_pixel(float(p[0]), float(p[1])) for p in pts]
            canvas.line(pix_pts, width=width_px)

    # 2. Railways
    if railways:
        for rail in railways:
            pts = getattr(rail, "points", None)
            if pts is None and isinstance(rail, (list, tuple)):
                pts = rail
            if pts is None or len(pts) < 2:
                continue
            rail_w = float(getattr(rail, "width_m", 0.0) or 0.0)
            width_px = max(1, round(max(9.0, rail_w + 5.0) / cell))
            pix_pts = [to_pixel(float(p[0]), float(p[1])) for p in pts]
            canvas.line(pix_pts, width=width_px)

    # 3. Buildings (+2m clearance around walls/eaves)
    if buildings:
        for bld in buildings:
            ring = getattr(bld, "ring", None)
            if ring is None and isinstance(bld, np.ndarray):
                ring = bld
            if ring is None or len(ring) < 3:
                continue
            _rasterize_buffered_ring(canvas, np.asarray(ring, dtype=np.float64), to_pixel, _building_clearance(bld))

    # 4. Water (outer_ring + inner_rings island holes + shoreline buffer, plus rivers)
    if water:
        for w_poly in build_water_keepout_polygons(water, bank_margin_m=water_bank_margin_m):
            _rasterize_shapely_polygon(canvas, w_poly, to_pixel)

    # 5. Urban hardscape (sidewalks, walkways, bus pads, driveways, aprons, AZS forecourts +0.9m)
    if urban_hardscape_geoms:
        for poly in _collect_urban_hardscape_polygons(urban_hardscape_geoms):
            _rasterize_shapely_polygon(canvas, poly, to_pixel)

    # 6. Custom exclusion polygons (AZS sites, playgrounds, sports pitches, parking lots, plazas)
    if exclusion_polygons:
        for poly in _collect_exclusion_polygons(exclusion_polygons, margin_m=exclusion_margin_m):
            _rasterize_shapely_polygon(canvas, poly, to_pixel)

    mask = canvas.to_mask()
    _mask_excluded_terrain_layers(mask, build)
    return mask, ox, oy, cell


def _mask_excluded_terrain_layers(mask: np.ndarray, build: Any) -> None:
    """Burn non-vegetated terrain materials (roads, concrete, sand, pebbles) into ``mask``."""
    layers = getattr(build, "layers", None) if build is not None else None
    materials = getattr(build, "materials", None) if build is not None else None
    if layers is None or materials is None or getattr(layers, "shape", None) != mask.shape:
        return
    excluded_indices = [
        idx for idx, name in enumerate(materials) if str(name) in EXCLUDED_TERRAIN_LAYERS
    ]
    if excluded_indices:
        mask |= np.isin(layers, excluded_indices)


def discover_beamng_dir(beamng_dir: str | Path | bool | None = None) -> Path | None:
    """Resolve a local BeamNG.drive installation directory if present.

    Pass ``beamng_dir=False`` to force offline mode (using ``/assets/`` fallback
    meshes only). When ``beamng_dir`` is ``None``, probes ``BEAMNG_DIR``,
    ``BEAMNG_INSTALL``, and standard Windows install locations.
    """
    if beamng_dir is False:
        return None
    if beamng_dir is not None:
        candidate = Path(beamng_dir)
        return candidate if (candidate / "content" / "levels").is_dir() else None

    for env_var in ("BEAMNG_DIR", "BEAMNG_INSTALL"):
        val = os.environ.get(env_var)
        if val:
            candidate = Path(val)
            if (candidate / "content" / "levels").is_dir():
                return candidate

    for candidate in _DEFAULT_BEAMNG_CANDIDATES:
        if (candidate / "content" / "levels").is_dir():
            return candidate
    return None


def _level_archive_entries(
    beamng_path: Path,
    src_level: str,
    cache: dict[str, set[str]],
) -> set[str]:
    """Return normalized archive/directory paths inside ``content/levels/<src_level>``."""
    if src_level in cache:
        return cache[src_level]
    entries: set[str] = set()
    zip_path = beamng_path / "content" / "levels" / f"{src_level}.zip"
    if zip_path.is_file():
        try:
            with zipfile.ZipFile(zip_path) as zf:
                entries = {name.replace("\\", "/").lstrip("/") for name in zf.namelist()}
        except (zipfile.BadZipFile, OSError):
            entries = set()
    else:
        dir_path = beamng_path / "content" / "levels" / src_level
        if dir_path.is_dir():
            content_root = beamng_path / "content"
            entries = {
                p.relative_to(content_root).as_posix()
                for p in dir_path.rglob("*")
                if p.is_file()
            }
    cache[src_level] = entries
    return entries


def prepare_linked_species(
    level_id: str,
    level_dir: Path,
    beamng_dir: Path | None,
) -> tuple[dict[str, dict[str, Any]], int, int]:
    """Emit zero-copy ``.link`` pointers + companion imposter/asset links.

    Link files point from ``levels/<level_id>/art/shapes/linked/<src_level>/...``
    to stock meshes inside ``east_coast_usa`` (Douglas fir, lush ferns) and
    ``italy`` (Scots pine). Material textures in ``main.materials.json`` always
    reference ``/assets/...`` directly (never link-to-link).
    """
    linked_root = level_dir / "art" / "shapes" / "linked"
    if linked_root.exists():
        shutil.rmtree(linked_root, ignore_errors=True)
    if beamng_dir is None:
        return {}, 0, 0

    cache: dict[str, set[str]] = {}
    active_linked: dict[str, dict[str, Any]] = {}
    files_written = 0
    bytes_written = 0

    for key, spec in LINKED_SPECIES_DATA.items():
        source_shape = str(spec["sourceShape"]).lstrip("/")
        parts = source_shape.split("/")
        if len(parts) < 5 or parts[0] != "levels" or parts[2:4] != ["art", "shapes"]:
            continue
        src_level = parts[1]
        rel_after_shapes = "/".join(parts[4:])
        entries = _level_archive_entries(beamng_dir, src_level, cache)
        if source_shape not in entries:
            continue

        targets: list[tuple[str, str]] = [(source_shape, rel_after_shapes)]
        if source_shape.lower().endswith(".dae"):
            cdae_src = source_shape[:-4] + ".cdae"
            cdae_rel = rel_after_shapes[:-4] + ".cdae"
            if cdae_src in entries:
                targets.append((cdae_src, cdae_rel))
        for suffix in (".asset.json", ".imposter.dds", ".imposter_normals.dds"):
            comp_src = source_shape + suffix
            if comp_src in entries:
                targets.append((comp_src, rel_after_shapes + suffix))

        for src_rel, local_rel in targets:
            link_path = linked_root / src_level / f"{local_rel}.link"
            link_path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps({"path": f"/{src_rel}", "type": "normal"}, indent=2) + "\n"
            link_path.write_text(payload, encoding="utf-8")
            files_written += 1
            bytes_written += len(payload)

        entry_spec = dict(spec)
        entry_spec["shapeFile"] = (
            f"/levels/{level_id}/art/shapes/linked/{src_level}/{rel_after_shapes}"
        )
        active_linked[key] = entry_spec

    return active_linked, files_written, bytes_written


def build_managed_item_data_json(
    extra_species: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate ``managedItemData.json`` registering all Central Russian species."""
    combined: dict[str, dict[str, Any]] = dict(SPECIES_DATA)
    if extra_species:
        combined.update(extra_species)
    out: dict[str, Any] = {}
    for key, spec in sorted(combined.items()):
        item_id = str(uuid.uuid5(_FOREST_NS, f"item_{key}"))
        entry: dict[str, Any] = {
            "name": key,
            "internalName": key,
            "class": spec.get("class", "TSForestItemData"),
            "persistentId": item_id,
            "shapeFile": spec["shapeFile"],
            "lodReflectScalar": float(spec.get("lodReflectScalar", 0.0)),
        }
        if "radius" in spec:
            entry["radius"] = spec["radius"]
        if "mass" in spec:
            entry["mass"] = spec["mass"]
        if "windScale" in spec:
            entry["windScale"] = spec["windScale"]
        if "snapRotationToTerrain" in spec:
            entry["snapRotationToTerrain"] = spec["snapRotationToTerrain"]
        if "dampingCoefficient" in spec:
            entry["dampingCoefficient"] = spec["dampingCoefficient"]
        out[key] = entry
    return out


def build_forest_materials_json(*, season: str = "summer") -> dict[str, Any]:
    """Generate ``art/forest/main.materials.json`` for tree textures (season-aware)."""
    palette = resolve_forest_season_palette(season)
    out: dict[str, Any] = {}
    for key, spec in sorted(STOCK_TREE_MATERIALS.items()):
        mat_id = str(uuid.uuid5(_FOREST_NS, f"mat_{key}"))
        if spec.get("collisionProxy"):
            entry: dict[str, Any] = {
                "name": key,
                "mapTo": key,
                "class": "Material",
                "persistentId": mat_id,
                "Stages": [{}, {}, {}, {}],
                "annotation": "NATURE",
                "groundDepth": spec.get("groundDepth", 0.6),
                "groundType": spec.get("groundType", key),
            }
            out[key] = entry
            continue

        stage: dict[str, Any] = {}
        if "baseColorMap" in spec:
            stage["baseColorMap"] = spec["baseColorMap"]
        elif "colorMap" in spec:
            stage["baseColorMap"] = spec["colorMap"]
        cat = _material_foliage_category(key, spec)
        tint = palette.foliage_tint_by_category.get(cat) if cat is not None else None
        if "baseColorFactor" in spec:
            base_f = list(spec["baseColorFactor"])
            if tint is not None:
                stage["baseColorFactor"] = [
                    round(min(1.0, max(0.0, base_f[i] * tint[i])), 6) for i in range(4)
                ]
            else:
                stage["baseColorFactor"] = base_f
        elif tint is not None:
            stage["baseColorFactor"] = [round(min(1.0, max(0.0, tint[i])), 6) for i in range(4)]
        if "normalMap" in spec:
            stage["normalMap"] = spec["normalMap"]
        if "roughnessMap" in spec:
            stage["roughnessMap"] = spec["roughnessMap"]
        if "ambientOcclusionMap" in spec:
            stage["ambientOcclusionMap"] = spec["ambientOcclusionMap"]
        if "opacityMap" in spec:
            stage["opacityMap"] = spec["opacityMap"]
        if spec.get("pixelSpecular"):
            stage["pixelSpecular"] = True

        entry = {
            "name": key,
            "mapTo": key,
            "class": "Material",
            "persistentId": mat_id,
            "Stages": [stage, {}, {}, {}],
            "annotation": "NATURE",
            "groundType": spec.get("groundType", "LEAVES_THIN"),
            "materialTag0": "vegetation",
            "materialTag1": "beamng",
            "materialTag2": "Natural",
            "version": 1.5,
        }
        if spec.get("alphaTest"):
            entry["alphaTest"] = True
            entry["alphaRef"] = int(spec.get("alphaRef", 75))
        if spec.get("doubleSided"):
            entry["doubleSided"] = True
            entry["invertBackFaceNormals"] = True
        if spec.get("subSurface"):
            entry["subSurface"] = True
            entry["subSurfaceIntensity"] = float(spec.get("subSurfaceIntensity", 1.0))
        if spec.get("translucentZWrite"):
            entry["translucentZWrite"] = True
        out[key] = entry
    return out


def _sample_ground(build: Any, x: float, y: float) -> float:
    """Return ground elevation at world point."""
    if build is None:
        return 0.0
    elevations = getattr(build, "elevations", None)
    if elevations is None:
        return 0.0
    n, ox, oy, cell = _resolve_grid_params(build)
    col = int(np.clip(round((x - ox) / cell), 0, n - 1))
    row = int(np.clip(round((y - oy) / cell), 0, n - 1))
    return float(elevations[row, col])


def _geom_to_polygons(geom: Any) -> list[Polygon]:
    """Extract valid non-empty Polygon parts from any Shapely geometry."""
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 0 else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty and g.area > 0]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_geom_to_polygons(g))
        return out
    return []


def _extract_valid_polygons(area: VegetationArea) -> list[Polygon]:
    """Build valid Polygon(s) from a VegetationArea, repairing self-intersections."""
    geom: Any = Polygon(area.ring, area.holes)
    if not geom.is_valid:
        geom = make_valid(geom)
    return _geom_to_polygons(geom)


def _sample_building_anchors(
    buildings: Sequence[Any] | None,
    *,
    cell_m: float = 50.0,
) -> list[tuple[float, float]]:
    """Return grid-thinned ``(x, y)`` centroids for buildings/settlements."""
    if not buildings:
        return []
    seen_cells: set[tuple[int, int]] = set()
    anchors: list[tuple[float, float]] = []
    for bld in buildings:
        ring = getattr(bld, "ring", None)
        if ring is None and isinstance(bld, np.ndarray):
            ring = bld
        if ring is None or len(ring) < 3:
            continue
        arr = np.asarray(ring, dtype=np.float64)
        cx = float(arr[:, 0].mean())
        cy = float(arr[:, 1].mean())
        key = (math.floor(cx / cell_m), math.floor(cy / cell_m))
        if key not in seen_cells:
            seen_cells.add(key)
            anchors.append((cx, cy))
    return anchors


def _iter_water_geoms(water: Sequence[Any] | None) -> list[Any]:
    """Extract valid river LineStrings and water-body Polygons (reading outer_ring + inner_rings)."""
    geoms: list[Any] = []
    if not water:
        return geoms
    seen_ids: set[int] = set()
    for w in water:
        if w is None or id(w) in seen_ids:
            continue
        seen_ids.add(id(w))
        geoms.extend(extract_water_polygons(w))
        pts = getattr(w, "points", None)
        if pts is not None and len(pts) >= 2:
            line = LineString([(float(p[0]), float(p[1])) for p in pts])
            if not line.is_empty and line.length > 0:
                geoms.append(line)
    return geoms


def _collect_corridor_points(
    roads: Sequence[Any] | None,
    railways: Sequence[Any] | None,
    *,
    water: Sequence[Any] | None = None,
    buildings: Sequence[Any] | None = None,
) -> np.ndarray | None:
    """Collect sample points from highways, railways, rivers, and settlements."""
    priority_chunks: list[np.ndarray] = []
    paved_chunks: list[np.ndarray] = []
    all_chunks: list[np.ndarray] = []
    has_priority_road = False

    if roads:
        for item in roads:
            pts = getattr(item, "points", None)
            if pts is None and isinstance(item, (list, tuple)):
                pts = item
            if pts is None or len(pts) == 0:
                continue
            arr = np.asarray(pts, dtype=np.float64)[:, :2]
            step = max(1, len(arr) // 16)
            sampled = arr[::step]
            all_chunks.append(sampled)
            hw = str(getattr(item, "highway", "") or "").strip().lower()
            if hw in _PRIORITY_HIGHWAY_CLASSES:
                has_priority_road = True
                priority_chunks.append(sampled)
            if hw not in _LOW_PRIORITY_HIGHWAY_CLASSES:
                paved_chunks.append(sampled)

    extra_chunks: list[np.ndarray] = []
    if railways:
        for item in railways:
            pts = getattr(item, "points", None)
            if pts is None and isinstance(item, (list, tuple)):
                pts = item
            if pts is None or len(pts) == 0:
                continue
            arr = np.asarray(pts, dtype=np.float64)[:, :2]
            step = max(1, len(arr) // 16)
            extra_chunks.append(arr[::step])

    for geom in _iter_water_geoms(water):
        coords = (
            list(geom.exterior.coords)
            if isinstance(geom, Polygon)
            else (list(geom.coords) if isinstance(geom, LineString) else [])
        )
        if coords:
            arr = np.asarray(coords, dtype=np.float64)[:, :2]
            step = max(1, len(arr) // 16)
            extra_chunks.append(arr[::step])

    bld_anchors = _sample_building_anchors(buildings)
    if bld_anchors:
        extra_chunks.append(np.asarray(bld_anchors, dtype=np.float64))

    if has_priority_road or paved_chunks:
        chosen = priority_chunks if has_priority_road else paved_chunks
        combined = chosen + extra_chunks
        if combined:
            return np.vstack(combined)

    combined_all = all_chunks + extra_chunks
    if not combined_all:
        return None
    return np.vstack(combined_all)


def _build_corridor_tree(
    roads: Sequence[Any] | None,
    railways: Sequence[Any] | None,
    *,
    water: Sequence[Any] | None = None,
    buildings: Sequence[Any] | None = None,
) -> tuple[STRtree | None, np.ndarray | None]:
    """Build an ``STRtree`` over visible corridor roads, railways, water, and settlements."""
    priority_lines: list[Any] = []
    other_lines: list[Any] = []
    has_priority_road = False

    if roads:
        for item in roads:
            pts = getattr(item, "points", None)
            if pts is None and isinstance(item, (list, tuple)):
                pts = item
            if pts is None or len(pts) < 2:
                continue
            line = LineString([(float(p[0]), float(p[1])) for p in pts])
            if line.is_empty or line.length <= 0:
                continue
            hw = str(getattr(item, "highway", "") or "").strip().lower()
            if hw in _PRIORITY_HIGHWAY_CLASSES:
                has_priority_road = True
            if hw not in _LOW_PRIORITY_HIGHWAY_CLASSES:
                priority_lines.append(line)
            else:
                other_lines.append(line)

    geoms: list[Any] = list(priority_lines) if (has_priority_road or priority_lines) else (priority_lines + other_lines)

    if railways:
        for item in railways:
            pts = getattr(item, "points", None)
            if pts is None and isinstance(item, (list, tuple)):
                pts = item
            if pts is None or len(pts) < 2:
                continue
            line = LineString([(float(p[0]), float(p[1])) for p in pts])
            if not line.is_empty and line.length > 0:
                geoms.append(line)

    geoms.extend(_iter_water_geoms(water))
    for bx, by in _sample_building_anchors(buildings):
        geoms.append(Point(bx, by))

    if not geoms:
        return None, None
    return STRtree(geoms), np.asarray(geoms, dtype=object)


def _query_corridor_distances(
    xs: np.ndarray,
    ys: np.ndarray,
    corridor_tree: STRtree,
    corridor_arr: np.ndarray,
) -> np.ndarray:
    """Return vectorized distance (m) from ``(xs, ys)`` to the nearest corridor anchor."""
    pts = shapely_points(xs, ys)
    nearest_idx = corridor_tree.nearest(pts)
    return np.asarray(shapely_distance(pts, corridor_arr[nearest_idx]), dtype=np.float64)


def _estimate_corridor_zone_fractions(
    poly: Polygon,
    corridor_tree: STRtree | None,
    corridor_arr: np.ndarray | None,
) -> tuple[float, float, float, float]:
    """Estimate area fractions inside ``poly`` at <=80m, 80..250m, 250..500m, and >500m."""
    if corridor_tree is None or corridor_arr is None:
        return 0.0, 0.0, 1.0, 0.0
    minx, miny, maxx, maxy = poly.bounds
    if maxx <= minx or maxy <= miny:
        return 0.0, 0.0, 1.0, 0.0

    span = max(maxx - minx, maxy - miny)
    grid_n = 24 if span > 400.0 else 16
    xs_g = np.linspace(minx, maxx, grid_n)[1:-1]
    ys_g = np.linspace(miny, maxy, grid_n)[1:-1]

    def _classify_single(d: float) -> tuple[float, float, float, float]:
        if d <= _ROADSIDE_ZONE_M:
            return (1.0, 0.0, 0.0, 0.0)
        if d <= _CORRIDOR_VISIBLE_ZONE_M:
            return (0.0, 1.0, 0.0, 0.0)
        if d <= _BACKDROP_DISTANCE_M:
            return (0.0, 0.0, 1.0, 0.0)
        return (0.0, 0.0, 0.0, 1.0)

    if xs_g.size == 0 or ys_g.size == 0:
        cx, cy = (minx + maxx) * 0.5, (miny + maxy) * 0.5
        d = float(_query_corridor_distances(np.array([cx]), np.array([cy]), corridor_tree, corridor_arr)[0])
        return _classify_single(d)

    gx, gy = np.meshgrid(xs_g, ys_g)
    fx = gx.ravel()
    fy = gy.ravel()
    inside = contains_xy(poly, fx, fy)
    if not np.any(inside):
        rep = poly.representative_point()
        d = float(_query_corridor_distances(np.array([rep.x]), np.array([rep.y]), corridor_tree, corridor_arr)[0])
        return _classify_single(d)

    dists = _query_corridor_distances(fx[inside], fy[inside], corridor_tree, corridor_arr)
    n = float(dists.size)
    f_near = float(np.sum(dists <= _ROADSIDE_ZONE_M)) / n
    f_vis = float(np.sum((dists > _ROADSIDE_ZONE_M) & (dists <= _CORRIDOR_VISIBLE_ZONE_M))) / n
    f_mid = float(np.sum((dists > _CORRIDOR_VISIBLE_ZONE_M) & (dists <= _BACKDROP_DISTANCE_M))) / n
    f_far = float(np.sum(dists > _BACKDROP_DISTANCE_M)) / n
    return f_near, f_vis, f_mid, f_far


def _area_corridor_distance(
    area: VegetationArea,
    corridor_pts: np.ndarray | None,
    *,
    corridor_tree: STRtree | None = None,
    corridor_arr: np.ndarray | None = None,
) -> float:
    """Return distance (m) from ``area`` bounding box to nearest corridor anchor."""
    if corridor_tree is not None and corridor_arr is not None:
        bbox_geom = box(*area.bounds)
        nearest_idx = int(corridor_tree.nearest(bbox_geom))
        return float(shapely_distance(bbox_geom, corridor_arr[nearest_idx]))
    if corridor_pts is None or corridor_pts.shape[0] == 0:
        return 0.0
    minx, miny, maxx, maxy = area.bounds
    dx = np.maximum(0.0, np.maximum(minx - corridor_pts[:, 0], corridor_pts[:, 0] - maxx))
    dy = np.maximum(0.0, np.maximum(miny - corridor_pts[:, 1], corridor_pts[:, 1] - maxy))
    return float(np.sqrt(np.min(dx * dx + dy * dy)))


def _area_corridor_distances_batch(
    areas: Sequence[VegetationArea],
    corridor_pts: np.ndarray | None,
    corridor_tree: STRtree | None,
    corridor_arr: np.ndarray | None,
) -> list[float]:
    """Vectorized corridor distance (m) for a sequence of ``VegetationArea``s."""
    if not areas:
        return []
    if corridor_tree is not None and corridor_arr is not None:
        bboxes = [box(*a.bounds) for a in areas]
        nearest_idx = corridor_tree.nearest(bboxes)
        dists = shapely_distance(bboxes, corridor_arr[nearest_idx])
        return [float(d) for d in dists]
    return [_area_corridor_distance(a, corridor_pts) for a in areas]


def _normalize_distribution(
    dist: Sequence[tuple[str, float]],
    active_species: dict[str, dict[str, Any]],
) -> tuple[list[str], np.ndarray]:
    """Filter ``dist`` to ``active_species`` and return ``(keys, normalized_weights)``."""
    filtered = [(k, w) for k, w in dist if k in active_species and w > 0]
    if not filtered:
        return [], np.empty(0, dtype=np.float64)
    keys = [k for k, _ in filtered]
    weights = np.array([w for _, w in filtered], dtype=np.float64)
    weights /= weights.sum()
    return keys, weights


def _apply_season_species_weights(
    dist: Sequence[tuple[str, float]],
    active_species: dict[str, dict[str, Any]],
    season_palette: ForestSeasonPalette | None = None,
) -> tuple[list[str], np.ndarray]:
    """Normalize a species distribution with optional seasonal conifer/deciduous weighting."""
    if season_palette is None or (
        season_palette.conifer_weight_mult == 1.0 and season_palette.deciduous_weight_mult == 1.0
    ):
        return _normalize_distribution(dist, active_species)
    adjusted: list[tuple[str, float]] = []
    for k, w in dist:
        spec = active_species.get(k)
        if spec is None:
            continue
        cat = str(spec.get("category", "")).lower()
        mult = (
            season_palette.conifer_weight_mult
            if "conifer" in cat
            else season_palette.deciduous_weight_mult
        )
        adjusted.append((k, w * mult))
    return _normalize_distribution(adjusted, active_species)


def _select_forest_canopy_mix(
    leaf_type: str | None,
    active_species: dict[str, dict[str, Any]],
    *,
    area_name: str | None = None,
    season_palette: ForestSeasonPalette | None = None,
) -> tuple[list[str], np.ndarray]:
    """Select canopy species mix respecting ``leaf_type``, riparian biome, and seasonal palette."""
    has_conifers = any(k in active_species for k in ("tree_douglasfir_large_a", "scots_pine_tree"))
    lt = (leaf_type or "").strip().lower()
    if lt == "riparian" or (area_name or "").strip().lower() == "riparian woodland":
        return _apply_season_species_weights(
            RIPARIAN_SPECIES_DISTRIBUTION, active_species, season_palette
        )
    if has_conifers and lt == "needleleaved":
        return _apply_season_species_weights(
            FOREST_NEEDLE_DISTRIBUTION, active_species, season_palette
        )
    if has_conifers and lt != "broadleaved":
        return _apply_season_species_weights(
            FOREST_MIXED_CONIFER_DISTRIBUTION, active_species, season_palette
        )
    return _apply_season_species_weights(
        FOREST_SPECIES_DISTRIBUTION, active_species, season_palette
    )


def _select_sapling_mix(
    leaf_type: str | None,
    active_species: dict[str, dict[str, Any]],
) -> tuple[list[str], np.ndarray]:
    """Select mid-story sapling species mix."""
    has_conifers = any(k in active_species for k in ("tree_douglasfir_small_a", "tree_douglasfir_small_b"))
    lt = (leaf_type or "").strip().lower()
    if has_conifers and lt != "broadleaved":
        return _normalize_distribution(FOREST_SAPLING_WITH_CONIFER_DISTRIBUTION, active_species)
    return _normalize_distribution(FOREST_SAPLING_DISTRIBUTION, active_species)


def _select_undergrowth_mix(
    active_species: dict[str, dict[str, Any]],
    *,
    prefer_ferns: bool = False,
    woody_only: bool = False,
) -> tuple[list[str], np.ndarray]:
    """Select shrub/fern undergrowth mix according to available species."""
    has_ferns = any(k in active_species for k in ("lush_ferns_01_a", "lush_ferns_02_a"))
    has_conifer_bush = "tree_douglasfir_bush_a" in active_species
    if prefer_ferns and has_ferns and not woody_only:
        return _normalize_distribution(FERN_SPECIES_DISTRIBUTION, active_species)
    scrub_dist = SCRUB_WITH_CONIFER_DISTRIBUTION if has_conifer_bush else SCRUB_SPECIES_DISTRIBUTION
    if has_ferns and not woody_only:
        combined = [(k, w * 0.72) for k, w in scrub_dist] + [
            (k, w * 0.28) for k, w in FERN_SPECIES_DISTRIBUTION
        ]
        return _normalize_distribution(combined, active_species)
    return _normalize_distribution(scrub_dist, active_species)


def _too_close_in_grid(
    cx: float,
    cy: float,
    grid: dict[tuple[int, int], list[tuple[float, float]]],
    cell_size: float,
    min_dist_sq: float,
) -> bool:
    """Return True if ``(cx, cy)`` is within ``sqrt(min_dist_sq)`` of any point in ``grid``."""
    gx = math.floor(cx / cell_size)
    gy = math.floor(cy / cell_size)
    # Avenue canopies need a wider neighbourhood than the shared 2.5 m woody grid.
    if min_dist_sq > cell_size * cell_size:
        radius = math.ceil(math.sqrt(min_dist_sq) / cell_size)
        offsets = range(-radius, radius + 1)
    else:
        offsets = (-1, 0, 1)
    for dx in offsets:
        for dy in offsets:
            for px, py in grid.get((gx + dx, gy + dy), ()):
                if (cx - px) ** 2 + (cy - py) ** 2 < min_dist_sq:
                    return True
    return False


def _build_grove_species_picker(
    species_keys: list[str],
    species_weights: np.ndarray,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Precompute spatial grove bias masks for birch/oak vs conifer/beech clustering."""
    birch_oak = np.array(
        [("aspen" in k or "oak" in k) for k in species_keys],
        dtype=bool,
    )
    conifer_beech = np.array(
        [("douglasfir" in k or "scots_pine" in k or "beech" in k) for k in species_keys],
        dtype=bool,
    )
    has_clusters = bool(len(species_keys) >= 4 and np.any(birch_oak) and np.any(conifer_beech))
    return has_clusters, birch_oak, conifer_beech


def _is_mask_clear(
    x: float,
    y: float,
    mask: np.ndarray,
    ox: float,
    oy: float,
    cell: float,
) -> bool:
    """Return True when ``(x, y)`` lies within ``mask`` bounds and is not masked."""
    n_mask = mask.shape[0]
    col = round((x - ox) / cell)
    row = round((y - oy) / cell)
    if col < 0 or col >= n_mask or row < 0 or row >= n_mask:
        return False
    return not bool(mask[row, col])


def _clamp_urban_scale_range(
    sp_key: str,
    scale_range: tuple[float, float],
) -> tuple[float, float]:
    """Clamp urban tree scale ranges so trunk diameters remain slender (~0.25-0.45 m)."""
    lim = URBAN_SPECIES_SCALE_LIMITS.get(sp_key)
    if lim is None:
        return scale_range
    lo = max(scale_range[0], lim[0])
    hi = min(scale_range[1], lim[1])
    if lo > hi:
        return lim
    return (lo, hi)


def _clamp_urban_scale(sp_key: str, scale: float) -> float:
    """Clamp a single urban tree instance scale to its species trunk-diameter limit."""
    lim = URBAN_SPECIES_SCALE_LIMITS.get(sp_key)
    if lim is None:
        return scale
    return max(lim[0], min(lim[1], scale))


def _emit_tree_instance(
    cx_f: float,
    cy_f: float,
    sp_key: str,
    rng: np.random.Generator,
    *,
    elevations: Any,
    g_sz: int,
    g_ox: float,
    g_oy: float,
    g_cell: float,
    scale_range: tuple[float, float],
    spacing_cells: dict[tuple[int, int], list[tuple[float, float]]],
    min_spacing_m: float,
    trees_by_type: dict[str, list[dict[str, Any]]],
    explicit_scale: float | None = None,
    urban_mode: bool = False,
    ground_z: float | None = None,
) -> None:
    """Append one deterministic tree instance and register it in ``spacing_cells``."""
    if ground_z is not None:
        gz = ground_z
    elif elevations is not None:
        ec = int(np.clip(round((cx_f - g_ox) / g_cell), 0, g_sz - 1))
        er = int(np.clip(round((cy_f - g_oy) / g_cell), 0, g_sz - 1))
        gz = float(elevations[er, ec])
    else:
        gz = 0.0

    eff_range = _clamp_urban_scale_range(sp_key, scale_range) if urban_mode else scale_range
    s_min, s_max = eff_range
    yaw = float(rng.uniform(0.0, 2 * math.pi))
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)
    if explicit_scale is not None:
        raw_scale = float(explicit_scale)
        scale = float(round(_clamp_urban_scale(sp_key, raw_scale) if urban_mode else raw_scale, 4))
    else:
        scale = float(round(rng.uniform(s_min, s_max), 4))

    rot_mat = [
        round(cos_y, 6),
        round(sin_y, 6),
        0.0,
        round(-sin_y, 6),
        round(cos_y, 6),
        0.0,
        0.0,
        0.0,
        1.0,
    ]

    trees_by_type[sp_key].append(
        {
            "ctxid": 0,
            "pos": [round(cx_f, 4), round(cy_f, 4), round(gz, 4)],
            "rotationMatrix": rot_mat,
            "scale": scale,
            "type": sp_key,
        }
    )
    gx = math.floor(cx_f / min_spacing_m)
    gy = math.floor(cy_f / min_spacing_m)
    spacing_cells.setdefault((gx, gy), []).append((cx_f, cy_f))


def _build_junction_sightline_geoms(
    roads: Sequence[Any] | None,
    crosswalks: Sequence[tuple[float, float]] | None = None,
) -> list[Polygon]:
    """Build corner sightline triangles at road junctions and clear zones at crosswalks."""
    sight_geoms: list[Polygon] = []

    if roads:
        j_lines: list[LineString] = []
        j_halves: list[float] = []
        for road in roads:
            if getattr(road, "tunnel", False) or not getattr(road, "drivable", True):
                continue
            hw_cls = str(getattr(road, "highway", "") or "").strip().lower()
            if hw_cls in _LOW_PRIORITY_HIGHWAY_CLASSES:
                continue
            pts = getattr(road, "points", None)
            if pts is None and isinstance(road, (list, tuple)):
                pts = road
            if pts is None or len(pts) < 2:
                continue
            line = LineString([(float(p[0]), float(p[1])) for p in pts])
            if line.is_empty or line.length < 2.0:
                continue
            width_m = float(getattr(road, "width_m", 6.0) or 6.0)
            half_w = float(getattr(road, "half_width_m", None) or (width_m * 0.5))
            j_lines.append(line)
            j_halves.append(half_w)

        if len(j_lines) >= 2:
            j_tree = STRtree(j_lines)
            raw_pts: list[tuple[float, float]] = []
            for i, line_i in enumerate(j_lines):
                for j_idx in j_tree.query(line_i.buffer(0.6)):
                    j = int(j_idx)
                    if j <= i:
                        continue
                    line_j = j_lines[j]
                    if line_i.intersects(line_j):
                        inter = line_i.intersection(line_j)
                        if isinstance(inter, Point):
                            raw_pts.append((float(inter.x), float(inter.y)))
                        elif hasattr(inter, "geoms"):
                            for g in inter.geoms:
                                if isinstance(g, Point):
                                    raw_pts.append((float(g.x), float(g.y)))
                                elif isinstance(g, LineString) and g.length > 0:
                                    raw_pts.append((float(g.coords[0][0]), float(g.coords[0][1])))
                                    raw_pts.append((float(g.coords[-1][0]), float(g.coords[-1][1])))
                    elif line_i.distance(line_j) <= 0.5:
                        from shapely.ops import nearest_points

                        pa, pb = nearest_points(line_i, line_j)
                        raw_pts.append(((float(pa.x) + float(pb.x)) * 0.5, (float(pa.y) + float(pb.y)) * 0.5))

            # Cluster nearby intersection points within 2.5 m into distinct junctions
            clusters: list[tuple[float, float]] = []
            for px, py in raw_pts:
                if not any((px - cx) ** 2 + (py - cy) ** 2 <= 6.25 for cx, cy in clusters):
                    clusters.append((px, py))

            j_arr = np.asarray(j_lines, dtype=object)
            for jx, jy in clusters:
                j_pt = Point(jx, jy)
                legs: list[tuple[tuple[float, float], float, float]] = []
                for r_idx in j_tree.query(j_pt.buffer(2.5)):
                    idx = int(r_idx)
                    line = j_arr[idx]
                    half_w = j_halves[idx]
                    total_len = float(line.length)
                    proj_s = float(line.project(j_pt))
                    if proj_s > 2.5:
                        p_back = line.interpolate(max(0.0, proj_s - 4.0))
                        dx = float(p_back.x) - jx
                        dy = float(p_back.y) - jy
                        d = math.hypot(dx, dy)
                        if d > 1e-6:
                            legs.append(((dx / d, dy / d), half_w, proj_s))
                    rem = total_len - proj_s
                    if rem > 2.5:
                        p_fwd = line.interpolate(min(total_len, proj_s + 4.0))
                        dx = float(p_fwd.x) - jx
                        dy = float(p_fwd.y) - jy
                        d = math.hypot(dx, dy)
                        if d > 1e-6:
                            legs.append(((dx / d, dy / d), half_w, rem))

                for a_i in range(len(legs)):
                    ua, hwa, la = legs[a_i]
                    for b_i in range(a_i + 1, len(legs)):
                        ub, hwb, lb = legs[b_i]
                        dot = ua[0] * ub[0] + ua[1] * ub[1]
                        if -0.90 < dot < 0.90:
                            da = min(la, hwa + _SIGHTLINE_ARM_M)
                            db = min(lb, hwb + _SIGHTLINE_ARM_M)
                            if da >= 3.0 and db >= 3.0:
                                tri = Polygon(
                                    [
                                        (jx, jy),
                                        (jx + da * ua[0], jy + da * ua[1]),
                                        (jx + db * ub[0], jy + db * ub[1]),
                                    ]
                                ).buffer(1.0)
                                sight_geoms.extend(_geom_to_polygons(tri))

    if crosswalks:
        for cx, cy in crosswalks:
            sight_geoms.append(Point(float(cx), float(cy)).buffer(_CROSSWALK_KEEPOUT_M))

    return sight_geoms


def _collect_obstacle_geoms(items: Sequence[Any] | None) -> list[Any]:
    """Normalize pedestrian fence / pole / obstacle specs into Shapely geometries.

    Accepts Shapely geometries, polylines/rings, ``(x, y)`` tuples/lists, or
    objects exposing ``.geometry``, ``.ring``, ``.points``, ``.points_xy``,
    ``.xy``, ``.pos``, or ``.position``.
    """
    if not items:
        return []
    out: list[Any] = []
    for item in items:
        if item is None:
            continue
        geom_attr = getattr(item, "geom_type", None)
        if geom_attr is not None:
            if not getattr(item, "is_empty", True):
                out.append(item)
            continue
        sub_geom = getattr(item, "geometry", None)
        if sub_geom is not None and getattr(sub_geom, "geom_type", None) is not None:
            if not getattr(sub_geom, "is_empty", True):
                out.append(sub_geom)
            continue
        ring = getattr(item, "ring", None)
        if ring is not None and len(ring) >= 3:
            poly = Polygon([(float(p[0]), float(p[1])) for p in ring])
            if not poly.is_valid:
                poly = make_valid(poly)
            out.extend(_geom_to_polygons(poly))
            continue
        pts = getattr(item, "points_xy", None)
        if pts is None:
            pts = getattr(item, "points", None)
        if pts is not None and len(pts) >= 2:
            line = LineString([(float(p[0]), float(p[1])) for p in pts])
            if not line.is_empty and line.length > 0.0:
                out.append(line)
            continue
        xy = getattr(item, "xy", None)
        if xy is None:
            xy = getattr(item, "pos", None)
        if xy is None:
            xy = getattr(item, "position", None)
        if xy is not None and len(xy) >= 2:
            out.append(Point(float(xy[0]), float(xy[1])))
            continue
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            if isinstance(item[0], (int, float)) and isinstance(item[1], (int, float)):
                out.append(Point(float(item[0]), float(item[1])))
            else:
                line = LineString([(float(p[0]), float(p[1])) for p in item])
                if not line.is_empty and line.length > 0.0:
                    out.append(line)
    return out


class _KeepoutContext:
    """Exact geometric, flooded-bank elevation, and terrain-layer keepout validator."""

    def __init__(
        self,
        build: Any,
        mask: np.ndarray,
        ox: float,
        oy: float,
        cell: float,
        *,
        roads: Sequence[Any] | None = None,
        buildings: Sequence[BuildingFootprint] | None = None,
        water: Sequence[Any] | None = None,
        railways: Sequence[Any] | None = None,
        crosswalks: Sequence[tuple[float, float]] | None = None,
        urban_hardscape_geoms: Sequence[Any] | None = None,
        exclusion_polygons: Sequence[Any] | None = None,
        fences: Sequence[Any] | None = None,
        poles: Sequence[Any] | None = None,
        fence_clearance_m: float = _URBAN_FENCE_CLEARANCE_M,
        pole_clearance_m: float = _URBAN_POLE_CLEARANCE_M,
        exclusion_margin_m: float = _DEFAULT_EXCLUSION_MARGIN_M,
        water_bank_margin_m: float = DEFAULT_WATER_BANK_MARGIN_M,
        flood_margin_m: float = DEFAULT_FLOOD_MARGIN_M,
        stats: VegetationExportStats,
    ) -> None:
        self.mask = mask
        self.ox = ox
        self.oy = oy
        self.cell = cell
        self.n_mask = int(mask.shape[0])
        self.stats = stats
        self.water_bank_margin_m = max(0.0, float(water_bank_margin_m))
        self.flood_margin_m = float(flood_margin_m)
        self.exclusion_margin_m = max(0.0, float(exclusion_margin_m))
        self.fence_clearance_m = max(_URBAN_FENCE_CLEARANCE_M, float(fence_clearance_m))
        self.pole_clearance_m = max(_URBAN_POLE_CLEARANCE_M, float(pole_clearance_m))

        self.elevations: Any = getattr(build, "elevations", None) if build is not None else None
        self.g_sz, self.g_ox, self.g_oy, self.g_cell = _resolve_grid_params(build)

        layers = getattr(build, "layers", None) if build is not None else None
        materials = getattr(build, "materials", None) if build is not None else None
        if layers is not None and materials is not None and getattr(layers, "shape", None) == mask.shape:
            self.layers: Any = layers
            self.excluded_indices = np.array(
                [idx for idx, name in enumerate(materials) if str(name) in EXCLUDED_TERRAIN_LAYERS],
                dtype=np.int64,
            )
            self._excluded_set = frozenset(int(i) for i in self.excluded_indices.tolist())
            strict_urban_names = EXCLUDED_TERRAIN_LAYERS - _URBAN_RELAXED_TERRAIN_LAYERS
            self.strict_urban_indices = np.array(
                [idx for idx, name in enumerate(materials) if str(name) in strict_urban_names],
                dtype=np.int64,
            )
            self._strict_urban_set = frozenset(int(i) for i in self.strict_urban_indices.tolist())
            self.water_layer_indices = np.array(
                [
                    idx
                    for idx, name in enumerate(materials)
                    if str(name).strip().lower() in _WATER_TERRAIN_LAYER_NAMES
                ],
                dtype=np.int64,
            )
            self._water_layer_set = frozenset(int(i) for i in self.water_layer_indices.tolist())
        else:
            self.layers = None
            self.excluded_indices = np.empty(0, dtype=np.int64)
            self._excluded_set = frozenset()
            self.strict_urban_indices = np.empty(0, dtype=np.int64)
            self._strict_urban_set = frozenset()
            self.water_layer_indices = np.empty(0, dtype=np.int64)
            self._water_layer_set = frozenset()

        # Water keepout geometries (outer_ring + preserved inner_rings islands + bank margin, plus rivers)
        water_geoms = build_water_keepout_polygons(water, bank_margin_m=self.water_bank_margin_m)
        self.water_tree = STRtree(water_geoms) if water_geoms else None
        self.water_elev_guard = WaterElevationGuard(
            water,
            flood_margin_m=self.flood_margin_m,
            search_radius_m=DEFAULT_FLOOD_SEARCH_RADIUS_M,
        )

        # Building geometries (unbuffered; queried via C-level dwithin for exact margin clearance)
        bld_polys: list[Polygon] = []
        cathedral_paths: list[Polygon] = []
        if buildings:
            for bld in buildings:
                ring = getattr(bld, "ring", None)
                if ring is None and isinstance(bld, np.ndarray):
                    ring = bld
                if ring is None or len(ring) < 3:
                    continue
                pb: Any = Polygon(ring)
                if not pb.is_valid:
                    pb = make_valid(pb)
                bld_polys.extend(_geom_to_polygons(pb))
                if getattr(bld, "osm_id", None) == _PREOBRAZHENSKY_ID and not pb.is_empty:
                    ox_cat, oy_cat = _cathedral_origin(pb)
                    # Keep both the north gate and the western bell-tower approach open
                    # through later random courtyard, shrub and park infill passes, too.
                    cathedral_paths.append(pb.buffer(_PREOBRAZHENSKY_PLAZA_M))
                    for a, b in (((-19, 37), (-2, -3)), ((-52, -24), (-17, -10))):
                        cathedral_paths.append(LineString([
                            (ox_cat + a[0], oy_cat + a[1]), (ox_cat + b[0], oy_cat + b[1]),
                        ]).buffer(4.0))
        self.bld_tree = STRtree(bld_polys) if bld_polys else None
        self.bld_arr = np.asarray(bld_polys, dtype=object) if bld_polys else None

        # Sightline geometries
        sight_geoms = _build_junction_sightline_geoms(roads, crosswalks)
        sight_geoms.extend(cathedral_paths)
        self.sight_tree = STRtree(sight_geoms) if sight_geoms else None

        # Road & railway geometries
        road_lines: list[LineString] = []
        road_halves: list[float] = []
        road_is_bridge: list[bool] = []
        urban_road_bufs: list[Polygon] = []
        max_road_hw = 4.0
        if roads:
            for road in roads:
                if getattr(road, "tunnel", False):
                    continue
                pts = getattr(road, "points", None)
                if pts is None and isinstance(road, (list, tuple)):
                    pts = road
                if pts is None or len(pts) < 2:
                    continue
                line = LineString([(float(p[0]), float(p[1])) for p in pts])
                if line.is_empty or line.length <= 0:
                    continue
                width_m = float(getattr(road, "width_m", 6.0) or 6.0)
                half_w = float(getattr(road, "half_width_m", None) or (width_m * 0.5))
                shoulder_m = float(getattr(road, "shoulder_width_m", 0.0) or 0.0)
                sidewalk_m = float(getattr(road, "sidewalk_width_m", 0.0) or 0.0)
                eff_hw = half_w + shoulder_m + sidewalk_m
                is_br = bool(getattr(road, "bridge", False))
                max_road_hw = max(max_road_hw, eff_hw)
                road_lines.append(line)
                road_halves.append(eff_hw)
                road_is_bridge.append(is_br)
                u_margin = _RURAL_ROAD_KEEPOUT_MARGIN_M if is_br else _BOULEVARD_CURB_CLEARANCE_M
                urban_road_bufs.extend(_geom_to_polygons(line.buffer(eff_hw + u_margin)))

        rail_lines: list[LineString] = []
        if railways:
            for rail in railways:
                pts = getattr(rail, "points", None)
                if pts is None and isinstance(rail, (list, tuple)):
                    pts = rail
                if pts is None or len(pts) < 2:
                    continue
                line = LineString([(float(p[0]), float(p[1])) for p in pts])
                if not line.is_empty and line.length > 0:
                    rail_lines.append(line)
                    rail_w = float(getattr(rail, "width_m", 0.0) or 0.0)
                    urban_road_bufs.extend(_geom_to_polygons(line.buffer(max(4.5, rail_w * 0.5 + 2.5))))

        self.road_tree = STRtree(road_lines) if road_lines else None
        self.road_arr = np.asarray(road_lines, dtype=object) if road_lines else None
        self.road_halves = road_halves
        self.road_is_bridge = road_is_bridge
        self.max_road_hw = max_road_hw
        self.urban_road_buf_tree = STRtree(urban_road_bufs) if urban_road_bufs else None

        self.rail_tree = STRtree(rail_lines) if rail_lines else None
        self.rail_arr = np.asarray(rail_lines, dtype=object) if rail_lines else None

        hardscape_polys = _collect_urban_hardscape_polygons(urban_hardscape_geoms, margin_m=0.0)
        self.hardscape_tree = STRtree(hardscape_polys) if hardscape_polys else None

        exclusion_polys = _collect_exclusion_polygons(exclusion_polygons, margin_m=0.0)
        self.exclusion_tree = STRtree(exclusion_polys) if exclusion_polys else None

        fence_geoms = _collect_obstacle_geoms(fences)
        self.fence_tree = STRtree(fence_geoms) if fence_geoms else None

        pole_geoms = _collect_obstacle_geoms(poles)
        self.pole_tree = STRtree(pole_geoms) if pole_geoms else None

    def _sample_min_elev(self, x: float, y: float) -> float:
        """Return minimum of nearest-cell and bilinear terrain Z to catch sagging shoreline DEMs."""
        if self.elevations is None:
            return math.inf
        fx = (x - self.g_ox) / self.g_cell
        fy = (y - self.g_oy) / self.g_cell
        max_idx = self.g_sz - 1
        c_near = int(np.clip(round(fx), 0, max_idx))
        r_near = int(np.clip(round(fy), 0, max_idx))
        z_near = float(self.elevations[r_near, c_near])

        c0 = int(np.clip(math.floor(fx), 0, max_idx))
        r0 = int(np.clip(math.floor(fy), 0, max_idx))
        c1 = min(max_idx, c0 + 1)
        r1 = min(max_idx, r0 + 1)
        tx = min(1.0, max(0.0, fx - c0))
        ty = min(1.0, max(0.0, fy - r0))
        z00 = float(self.elevations[r0, c0])
        z10 = float(self.elevations[r0, c1])
        z01 = float(self.elevations[r1, c0])
        z11 = float(self.elevations[r1, c1])
        z_bi = (
            z00 * (1.0 - tx) * (1.0 - ty)
            + z10 * tx * (1.0 - ty)
            + z01 * (1.0 - tx) * ty
            + z11 * tx * ty
        )
        return min(z_near, z_bi)

    def _sample_min_elev_batch(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vectorized minimum of nearest-cell and bilinear terrain elevation."""
        if self.elevations is None:
            return np.full(xs.shape, math.inf, dtype=np.float64)
        fx = (xs - self.g_ox) / self.g_cell
        fy = (ys - self.g_oy) / self.g_cell
        max_idx = self.g_sz - 1
        c_near = np.clip(np.rint(fx).astype(np.int64), 0, max_idx)
        r_near = np.clip(np.rint(fy).astype(np.int64), 0, max_idx)
        z_near = np.asarray(self.elevations[r_near, c_near], dtype=np.float64)

        c0 = np.clip(np.floor(fx).astype(np.int64), 0, max_idx)
        r0 = np.clip(np.floor(fy).astype(np.int64), 0, max_idx)
        c1 = np.minimum(max_idx, c0 + 1)
        r1 = np.minimum(max_idx, r0 + 1)
        tx = np.clip(fx - c0, 0.0, 1.0)
        ty = np.clip(fy - r0, 0.0, 1.0)
        z_bi = (
            np.asarray(self.elevations[r0, c0], dtype=np.float64) * (1.0 - tx) * (1.0 - ty)
            + np.asarray(self.elevations[r0, c1], dtype=np.float64) * tx * (1.0 - ty)
            + np.asarray(self.elevations[r1, c0], dtype=np.float64) * (1.0 - tx) * ty
            + np.asarray(self.elevations[r1, c1], dtype=np.float64) * tx * ty
        )
        return np.minimum(z_near, z_bi)

    def is_flooded_bank(self, x: float, y: float) -> bool:
        """Return True if ``(x, y)`` lies near water with terrain Z <= local_water_z + flood_margin."""
        if self.elevations is None or not self.water_elev_guard.has_surfaces:
            return False
        z_min = self._sample_min_elev(x, y)
        return self.water_elev_guard.is_flooded(x, y, z_min)

    def is_in_bounds(self, x: float, y: float) -> bool:
        col = round((x - self.ox) / self.cell)
        row = round((y - self.oy) / self.cell)
        return 0 <= col < self.n_mask and 0 <= row < self.n_mask

    def is_water_layer(self, x: float, y: float) -> bool:
        if self.layers is None or not self._water_layer_set:
            return False
        col = round((x - self.ox) / self.cell)
        row = round((y - self.oy) / self.cell)
        if col < 0 or col >= self.n_mask or row < 0 or row >= self.n_mask:
            return True
        return int(self.layers[row, col]) in self._water_layer_set

    def is_excluded_layer(self, x: float, y: float) -> bool:
        if self.layers is None or not self._excluded_set:
            return False
        col = round((x - self.ox) / self.cell)
        row = round((y - self.oy) / self.cell)
        if col < 0 or col >= self.n_mask or row < 0 or row >= self.n_mask:
            return True
        return int(self.layers[row, col]) in self._excluded_set

    def _blocked_layer_set(self, urban_exact_mode: bool) -> frozenset[int]:
        """Return terrain layer indices that reject candidates for the active mode.

        - Rural fills (``urban_exact_mode=False``): block all ``EXCLUDED_TERRAIN_LAYERS``.
        - Coarse grids (``cell >= 3.0 m``) in ``urban_exact_mode=True``: rely on exact 2D
          road, hardscape, building, water, and sightline geometry (only ``Water`` terrain blocked).
        - Fine grids (``cell <= 1.5 m``) in ``urban_exact_mode=True`` WITH explicit
          ``urban_hardscape_geoms``: exact 2D ``hardscape_tree`` already guards every sidewalk,
          driveway, apron, parking bay, and AZS forecourt (``>= 0.9 m``), so relax broad
          ``Concrete``/``Asphalt_worn`` landcover layers while still blocking ``Asphalt``,
          ``Sand``, ``Pebbles``, ``Rock``, ``Bridge``, ``Gravel``, ``Sidewalk``, etc.
        - Fine/medium grids WITHOUT ``urban_hardscape_geoms``: block all ``EXCLUDED_TERRAIN_LAYERS``.
        """
        if not urban_exact_mode:
            return self._excluded_set
        if self.cell >= 3.0:
            return frozenset()
        if self.hardscape_tree is None:
            return self._excluded_set
        if self.cell <= 1.5:
            return self._strict_urban_set
        return frozenset()

    def _blocked_layer_indices(self, urban_exact_mode: bool) -> np.ndarray:
        """Vectorized counterpart of ``_blocked_layer_set``."""
        if not urban_exact_mode:
            return self.excluded_indices
        if self.cell >= 3.0:
            return np.empty(0, dtype=np.int64)
        if self.hardscape_tree is None:
            return self.excluded_indices
        if self.cell <= 1.5:
            return self.strict_urban_indices
        return np.empty(0, dtype=np.int64)

    def _is_blocked_terrain_layer(self, x: float, y: float, urban_exact_mode: bool) -> bool:
        blocked = self._blocked_layer_set(urban_exact_mode)
        if self.layers is None or not blocked:
            return False
        col = round((x - self.ox) / self.cell)
        row = round((y - self.oy) / self.cell)
        if col < 0 or col >= self.n_mask or row < 0 or row >= self.n_mask:
            return True
        return int(self.layers[row, col]) in blocked

    def check_point(
        self,
        x: float,
        y: float,
        *,
        road_margin_m: float,
        bld_margin_m: float = 2.0,
        woody_cells: dict[tuple[int, int], list[tuple[float, float]]] | None = None,
        min_spacing_sq: float = _MIN_TREE_SPACING_M * _MIN_TREE_SPACING_M,
        check_sightline: bool = True,
        count_rejection: bool = True,
        urban_exact_mode: bool = False,
    ) -> bool:
        """Check exact keepout, sightline, terrain layer, and spacing for one candidate."""
        if not self.is_in_bounds(x, y):
            return False
        pt = Point(x, y)

        if self.is_water_layer(x, y) or (
            self.water_tree is not None and len(self.water_tree.query(pt, predicate="intersects")) > 0
        ):
            if count_rejection:
                self.stats.skipped_water += 1
            return False

        if self.is_flooded_bank(x, y):
            if count_rejection:
                self.stats.skipped_water += 1
                self.stats.skipped_flooded += 1
            return False

        if self.exclusion_tree is not None:
            ex_d = max(0.0, self.exclusion_margin_m - 1e-9)
            if len(self.exclusion_tree.query(pt, predicate="dwithin", distance=ex_d)) > 0:
                if count_rejection:
                    self.stats.skipped_exclusion += 1
                return False

        if self.fence_tree is not None:
            fn_d = max(0.0, self.fence_clearance_m - 1e-9)
            if len(self.fence_tree.query(pt, predicate="dwithin", distance=fn_d)) > 0:
                if count_rejection:
                    self.stats.skipped_exclusion += 1
                return False

        if self.pole_tree is not None:
            pl_d = max(0.0, self.pole_clearance_m - 1e-9)
            if len(self.pole_tree.query(pt, predicate="dwithin", distance=pl_d)) > 0:
                if count_rejection:
                    self.stats.skipped_exclusion += 1
                return False

        if self.bld_tree is not None:
            bld_d = max(0.0, float(bld_margin_m) - 1e-9)
            if len(self.bld_tree.query(pt, predicate="dwithin", distance=bld_d)) > 0:
                if count_rejection:
                    self.stats.skipped_building += 1
                return False

        if check_sightline and self.sight_tree is not None and len(self.sight_tree.query(pt, predicate="intersects")) > 0:
            if count_rejection:
                self.stats.skipped_sightline += 1
            return False

        if self.hardscape_tree is not None:
            hs_d = max(0.0, _URBAN_HARDSCAPE_KEEPOUT_MARGIN_M - 1e-9)
            if len(self.hardscape_tree.query(pt, predicate="dwithin", distance=hs_d)) > 0:
                if count_rejection:
                    self.stats.skipped_road += 1
                return False

        if self._is_blocked_terrain_layer(x, y, urban_exact_mode):
            if count_rejection:
                self.stats.skipped_road += 1
            return False

        if self.road_tree is not None and self.road_arr is not None:
            probe_r = self.max_road_hw + max(road_margin_m, _RURAL_ROAD_KEEPOUT_MARGIN_M) + 0.5
            guard_narrow_median = road_margin_m < _BOULEVARD_BUSH_CURB_CLEARANCE_M
            close_roads = 0
            for r_idx in self.road_tree.query(box(x - probe_r, y - probe_r, x + probe_r, y + probe_r)):
                idx = int(r_idx)
                hw_i = self.road_halves[idx]
                req = hw_i + (
                    _RURAL_ROAD_KEEPOUT_MARGIN_M if self.road_is_bridge[idx] else max(0.0, road_margin_m)
                )
                d_road = float(pt.distance(self.road_arr[idx]))
                if d_road < req:
                    if count_rejection:
                        self.stats.skipped_road += 1
                    return False
                if guard_narrow_median and d_road < hw_i + 2.5:
                    close_roads += 1
                    if close_roads >= 2:
                        if count_rejection:
                            self.stats.skipped_road += 1
                        return False

        if self.rail_tree is not None and len(self.rail_tree.query(pt, predicate="dwithin", distance=4.5 - 1e-9)) > 0:
            if count_rejection:
                self.stats.skipped_road += 1
            return False

        if woody_cells is not None and _too_close_in_grid(
            x, y, woody_cells, _MIN_TREE_SPACING_M, min_spacing_sq
        ):
            if count_rejection:
                self.stats.skipped_spacing += 1
            return False

        return True

    def filter_sightlines_batch(self, cand_xs: np.ndarray, cand_ys: np.ndarray) -> np.ndarray:
        """Return boolean mask of points NOT inside junction/crosswalk sightlines."""
        n = cand_xs.size
        keep = np.ones(n, dtype=bool)
        if n == 0 or self.sight_tree is None:
            return keep
        pts = shapely_points(cand_xs, cand_ys)
        hits = self.sight_tree.query(pts, predicate="intersects")
        if hits.shape[1] > 0:
            bad = np.unique(hits[0])
            keep[bad] = False
            self.stats.skipped_sightline += int(bad.size)
        return keep

    def filter_exact_batch(
        self,
        cand_xs: np.ndarray,
        cand_ys: np.ndarray,
        *,
        bld_margin_m: float = 2.0,
        urban_exact_mode: bool = False,
    ) -> np.ndarray:
        """Exact vectorized urban keepout check (no coarse terrain-road dilation)."""
        n = cand_xs.size
        keep = np.ones(n, dtype=bool)
        if n == 0:
            return keep

        cols = np.rint((cand_xs - self.ox) / self.cell).astype(np.int64)
        rows = np.rint((cand_ys - self.oy) / self.cell).astype(np.int64)
        in_b = (cols >= 0) & (cols < self.n_mask) & (rows >= 0) & (rows < self.n_mask)
        keep &= in_b
        if not np.any(keep):
            return keep

        idx_cur = np.flatnonzero(keep)
        pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])

        if idx_cur.size > 0:
            bad_water = np.zeros(idx_cur.size, dtype=bool)
            if self.layers is not None and self.water_layer_indices.size > 0:
                bad_water |= np.isin(self.layers[rows[idx_cur], cols[idx_cur]], self.water_layer_indices)
            if self.water_tree is not None:
                hits = self.water_tree.query(pts, predicate="intersects")
                if hits.shape[1] > 0:
                    bad_water[np.unique(hits[0])] = True
            if np.any(bad_water):
                self.stats.skipped_water += int(bad_water.sum())
                keep[idx_cur[bad_water]] = False
                idx_cur = np.flatnonzero(keep)
                pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])

        if idx_cur.size > 0 and self.elevations is not None and self.water_elev_guard.has_surfaces:
            z_mins = self._sample_min_elev_batch(cand_xs[idx_cur], cand_ys[idx_cur])
            dry = self.water_elev_guard.filter_dry_batch(
                cand_xs[idx_cur], cand_ys[idx_cur], z_mins
            )
            if not np.all(dry):
                n_flood = int((~dry).sum())
                self.stats.skipped_water += n_flood
                self.stats.skipped_flooded += n_flood
                keep[idx_cur[~dry]] = False
                idx_cur = np.flatnonzero(keep)
                pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])

        if self.exclusion_tree is not None and idx_cur.size > 0:
            ex_d = max(0.0, self.exclusion_margin_m - 1e-9)
            hits = self.exclusion_tree.query(pts, predicate="dwithin", distance=ex_d)
            if hits.shape[1] > 0:
                bad_local = np.unique(hits[0])
                self.stats.skipped_exclusion += int(bad_local.size)
                keep[idx_cur[bad_local]] = False
                idx_cur = np.flatnonzero(keep)
                pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])

        if self.fence_tree is not None and idx_cur.size > 0:
            fn_d = max(0.0, self.fence_clearance_m - 1e-9)
            hits = self.fence_tree.query(pts, predicate="dwithin", distance=fn_d)
            if hits.shape[1] > 0:
                bad_local = np.unique(hits[0])
                self.stats.skipped_exclusion += int(bad_local.size)
                keep[idx_cur[bad_local]] = False
                idx_cur = np.flatnonzero(keep)
                pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])

        if self.pole_tree is not None and idx_cur.size > 0:
            pl_d = max(0.0, self.pole_clearance_m - 1e-9)
            hits = self.pole_tree.query(pts, predicate="dwithin", distance=pl_d)
            if hits.shape[1] > 0:
                bad_local = np.unique(hits[0])
                self.stats.skipped_exclusion += int(bad_local.size)
                keep[idx_cur[bad_local]] = False
                idx_cur = np.flatnonzero(keep)
                pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])

        if self.bld_tree is not None and idx_cur.size > 0:
            bld_d = max(0.0, float(bld_margin_m) - 1e-9)
            hits = self.bld_tree.query(pts, predicate="dwithin", distance=bld_d)
            if hits.shape[1] > 0:
                bad_local = np.unique(hits[0])
                self.stats.skipped_building += int(bad_local.size)
                keep[idx_cur[bad_local]] = False
                idx_cur = np.flatnonzero(keep)
                pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])

        if self.sight_tree is not None and idx_cur.size > 0:
            hits = self.sight_tree.query(pts, predicate="intersects")
            if hits.shape[1] > 0:
                bad_local = np.unique(hits[0])
                self.stats.skipped_sightline += int(bad_local.size)
                keep[idx_cur[bad_local]] = False
                idx_cur = np.flatnonzero(keep)
                pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])

        if self.hardscape_tree is not None and idx_cur.size > 0:
            hs_d = max(0.0, _URBAN_HARDSCAPE_KEEPOUT_MARGIN_M - 1e-9)
            hits = self.hardscape_tree.query(pts, predicate="dwithin", distance=hs_d)
            if hits.shape[1] > 0:
                bad_local = np.unique(hits[0])
                self.stats.skipped_road += int(bad_local.size)
                keep[idx_cur[bad_local]] = False
                idx_cur = np.flatnonzero(keep)
                pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])

        if idx_cur.size > 0:
            bad_road = np.zeros(idx_cur.size, dtype=bool)
            blocked_idx = self._blocked_layer_indices(urban_exact_mode)
            if self.layers is not None and blocked_idx.size > 0:
                bad_road |= np.isin(self.layers[rows[idx_cur], cols[idx_cur]], blocked_idx)
            if self.urban_road_buf_tree is not None:
                hits = self.urban_road_buf_tree.query(pts, predicate="intersects")
                if hits.shape[1] > 0:
                    bad_road[np.unique(hits[0])] = True
            if np.any(bad_road):
                n_bad = int(bad_road.sum())
                self.stats.skipped_road += n_bad
                keep[idx_cur[bad_road]] = False

        return keep

    def filter_exact_water_and_exclusions_batch(
        self,
        cand_xs: np.ndarray,
        cand_ys: np.ndarray,
    ) -> np.ndarray:
        """Exact vectorized check for waterbodies, flooded banks, and custom exclusion polygons.

        Applied on the raster-mask placement path as well so coarse 4 m terrain cells
        never leak trunks into water, onto sagging banks (``z <= water_z + 0.35 m``),
        or inside AZS/playground/parking exclusion polygons.
        """
        n = cand_xs.size
        keep = np.ones(n, dtype=bool)
        if n == 0:
            return keep
        idx_cur = np.flatnonzero(keep)

        if self.water_tree is not None and idx_cur.size > 0:
            pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])
            hits = self.water_tree.query(pts, predicate="intersects")
            if hits.shape[1] > 0:
                bad = np.unique(hits[0])
                self.stats.skipped_water += int(bad.size)
                keep[idx_cur[bad]] = False
                idx_cur = np.flatnonzero(keep)

        if idx_cur.size > 0 and self.elevations is not None and self.water_elev_guard.has_surfaces:
            z_mins = self._sample_min_elev_batch(cand_xs[idx_cur], cand_ys[idx_cur])
            dry = self.water_elev_guard.filter_dry_batch(
                cand_xs[idx_cur], cand_ys[idx_cur], z_mins
            )
            if not np.all(dry):
                n_flood = int((~dry).sum())
                self.stats.skipped_water += n_flood
                self.stats.skipped_flooded += n_flood
                keep[idx_cur[~dry]] = False
                idx_cur = np.flatnonzero(keep)

        if self.exclusion_tree is not None and idx_cur.size > 0:
            pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])
            ex_d = max(0.0, self.exclusion_margin_m - 1e-9)
            hits = self.exclusion_tree.query(pts, predicate="dwithin", distance=ex_d)
            if hits.shape[1] > 0:
                bad = np.unique(hits[0])
                self.stats.skipped_exclusion += int(bad.size)
                keep[idx_cur[bad]] = False
                idx_cur = np.flatnonzero(keep)

        if self.fence_tree is not None and idx_cur.size > 0:
            pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])
            fn_d = max(0.0, self.fence_clearance_m - 1e-9)
            hits = self.fence_tree.query(pts, predicate="dwithin", distance=fn_d)
            if hits.shape[1] > 0:
                bad = np.unique(hits[0])
                self.stats.skipped_exclusion += int(bad.size)
                keep[idx_cur[bad]] = False
                idx_cur = np.flatnonzero(keep)

        if self.pole_tree is not None and idx_cur.size > 0:
            pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])
            pl_d = max(0.0, self.pole_clearance_m - 1e-9)
            hits = self.pole_tree.query(pts, predicate="dwithin", distance=pl_d)
            if hits.shape[1] > 0:
                bad = np.unique(hits[0])
                self.stats.skipped_exclusion += int(bad.size)
                keep[idx_cur[bad]] = False
                idx_cur = np.flatnonzero(keep)

        if self.hardscape_tree is not None and idx_cur.size > 0:
            pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])
            hs_d = max(0.0, _URBAN_HARDSCAPE_KEEPOUT_MARGIN_M - 1e-9)
            hits = self.hardscape_tree.query(pts, predicate="dwithin", distance=hs_d)
            if hits.shape[1] > 0:
                bad = np.unique(hits[0])
                self.stats.skipped_road += int(bad.size)
                keep[idx_cur[bad]] = False
                idx_cur = np.flatnonzero(keep)

        if self.bld_tree is not None and idx_cur.size > 0:
            pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])
            hits = self.bld_tree.query(pts, predicate="dwithin", distance=2.0 - 1e-9)
            if hits.shape[1] > 0:
                bad = np.unique(hits[0])
                self.stats.skipped_building += int(bad.size)
                keep[idx_cur[bad]] = False
                idx_cur = np.flatnonzero(keep)

        if self.urban_road_buf_tree is not None and idx_cur.size > 0:
            pts = shapely_points(cand_xs[idx_cur], cand_ys[idx_cur])
            hits = self.urban_road_buf_tree.query(pts, predicate="intersects")
            if hits.shape[1] > 0:
                bad = np.unique(hits[0])
                self.stats.skipped_road += int(bad.size)
                keep[idx_cur[bad]] = False

        return keep

    def attribute_masked_rejections(self, rej_xs: np.ndarray, rej_ys: np.ndarray) -> None:
        """Attribute raster-masked candidates inside a polygon to water/building/sightline/road."""
        n = rej_xs.size
        if n == 0:
            return
        rem = np.ones(n, dtype=bool)
        pts = shapely_points(rej_xs, rej_ys)

        if self.water_tree is not None:
            hits = self.water_tree.query(pts, predicate="intersects")
            if hits.shape[1] > 0:
                bad = np.unique(hits[0])
                self.stats.skipped_water += int(bad.size)
                rem[bad] = False

        if self.bld_tree is not None and np.any(rem):
            idx_r = np.flatnonzero(rem)
            hits = self.bld_tree.query(pts[idx_r], predicate="dwithin", distance=2.0)
            if hits.shape[1] > 0:
                bad = np.unique(hits[0])
                self.stats.skipped_building += int(bad.size)
                rem[idx_r[bad]] = False

        if self.sight_tree is not None and np.any(rem):
            idx_r = np.flatnonzero(rem)
            hits = self.sight_tree.query(pts[idx_r], predicate="intersects")
            if hits.shape[1] > 0:
                bad = np.unique(hits[0])
                self.stats.skipped_sightline += int(bad.size)
                rem[idx_r[bad]] = False

        leftover = int(rem.sum())
        if leftover > 0:
            self.stats.skipped_road += leftover


_VegetationValidator = _KeepoutContext


def _populate_polygon(
    poly: Polygon,
    n_target: int,
    rng: np.random.Generator,
    species_keys: list[str],
    species_weights: np.ndarray,
    *,
    mask: np.ndarray,
    ox: float,
    oy: float,
    cell: float,
    elevations: Any,
    g_sz: int,
    g_ox: float,
    g_oy: float,
    g_cell: float,
    spacing_cells: dict[tuple[int, int], list[tuple[float, float]]],
    trees_by_type: dict[str, list[dict[str, Any]]],
    min_spacing_m: float = _MIN_TREE_SPACING_M,
    avoid_cells: dict[tuple[int, int], list[tuple[float, float]]] | None = None,
    avoid_cell_size_m: float = _MIN_TREE_SPACING_M,
    avoid_radius_m: float = _FERN_TRUNK_CLEARANCE_M,
    corridor_tree: STRtree | None = None,
    corridor_arr: np.ndarray | None = None,
    road_dist_range: tuple[float, float] | None = None,
    scale_range: tuple[float, float] = (0.85, 1.25),
    taper_boundary: Any = None,
    edge_taper_m: float = 0.0,
    taper_mode: str = "none",
    keepout_ctx: _KeepoutContext | None = None,
    exact_keepout: bool = False,
    bld_margin_m: float = 2.0,
    urban_exact_mode: bool = False,
) -> int:
    """Place up to ``n_target`` deterministic instances inside ``poly``."""
    if n_target <= 0 or not species_keys:
        return 0
    minx, miny, maxx, maxy = poly.bounds
    if maxx <= minx or maxy <= miny:
        return 0

    s_minx, s_miny, s_maxx, s_maxy = minx, miny, maxx, maxy
    if road_dist_range is not None and corridor_tree is not None and corridor_arr is not None:
        _, d_max = road_dist_range
        if math.isfinite(d_max):
            nearby_idx = corridor_tree.query(poly.buffer(d_max))
            if len(nearby_idx) == 0:
                return 0
            b_arr = np.array([corridor_arr[idx].bounds for idx in nearby_idx], dtype=np.float64)
            s_minx = max(minx, float(b_arr[:, 0].min()) - d_max)
            s_miny = max(miny, float(b_arr[:, 1].min()) - d_max)
            s_maxx = min(maxx, float(b_arr[:, 2].max()) + d_max)
            s_maxy = min(maxy, float(b_arr[:, 3].max()) + d_max)
            if s_maxx <= s_minx or s_maxy <= s_miny:
                return 0

    n_mask = mask.shape[0]
    min_spacing_sq = min_spacing_m * min_spacing_m
    avoid_sq = avoid_radius_m * avoid_radius_m
    placed = 0
    attempt_mult = 40 if road_dist_range is not None else 18
    max_attempts = max(n_target * attempt_mult, n_target + 300)
    attempts = 0
    has_clusters, birch_oak_mask, conifer_beech_mask = _build_grove_species_picker(
        species_keys, species_weights
    )

    while placed < n_target and attempts < max_attempts:
        rem_attempts = max_attempts - attempts
        rem_needed = n_target - placed
        batch_size = min(rem_attempts, max(rem_needed * 3, 64))
        attempts += batch_size

        cand_xs = rng.uniform(s_minx, s_maxx, size=batch_size)
        cand_ys = rng.uniform(s_miny, s_maxy, size=batch_size)

        cols = np.rint((cand_xs - ox) / cell).astype(np.int64)
        rows = np.rint((cand_ys - oy) / cell).astype(np.int64)
        valid = (cols >= 0) & (cols < n_mask) & (rows >= 0) & (rows < n_mask)
        if not np.any(valid):
            continue

        cand_xs = cand_xs[valid]
        cand_ys = cand_ys[valid]

        if exact_keepout and keepout_ctx is not None:
            inside = contains_xy(poly, cand_xs, cand_ys)
            if not np.any(inside):
                continue
            cand_xs = cand_xs[inside]
            cand_ys = cand_ys[inside]
            clear = keepout_ctx.filter_exact_batch(
                cand_xs,
                cand_ys,
                bld_margin_m=bld_margin_m,
                urban_exact_mode=urban_exact_mode,
            )
            if not np.any(clear):
                continue
            cand_xs = cand_xs[clear]
            cand_ys = cand_ys[clear]
        else:
            clear = ~mask[rows[valid], cols[valid]]
            if keepout_ctx is not None and not np.all(clear):
                rej_xs = cand_xs[~clear]
                rej_ys = cand_ys[~clear]
                rej_inside = contains_xy(poly, rej_xs, rej_ys)
                if np.any(rej_inside):
                    keepout_ctx.attribute_masked_rejections(rej_xs[rej_inside], rej_ys[rej_inside])
            if not np.any(clear):
                continue

            cand_xs = cand_xs[clear]
            cand_ys = cand_ys[clear]
            inside = contains_xy(poly, cand_xs, cand_ys)
            if not np.any(inside):
                continue

            cand_xs = cand_xs[inside]
            cand_ys = cand_ys[inside]

            if keepout_ctx is not None:
                exact_ok = keepout_ctx.filter_exact_water_and_exclusions_batch(cand_xs, cand_ys)
                if not np.any(exact_ok):
                    continue
                cand_xs = cand_xs[exact_ok]
                cand_ys = cand_ys[exact_ok]

                sight_ok = keepout_ctx.filter_sightlines_batch(cand_xs, cand_ys)
                if not np.any(sight_ok):
                    continue
                cand_xs = cand_xs[sight_ok]
                cand_ys = cand_ys[sight_ok]

        if road_dist_range is not None and corridor_tree is not None and corridor_arr is not None:
            d_min, d_max = road_dist_range
            dists = _query_corridor_distances(cand_xs, cand_ys, corridor_tree, corridor_arr)
            in_band = (dists >= d_min) & (dists <= d_max)
            if not np.any(in_band):
                continue
            cand_xs = cand_xs[in_band]
            cand_ys = cand_ys[in_band]

        if edge_taper_m > 0 and taper_boundary is not None and taper_mode != "none":
            pts_edge = shapely_points(cand_xs, cand_ys)
            d_edge = np.asarray(shapely_distance(pts_edge, taper_boundary), dtype=np.float64)
            clump = 0.5 + 0.5 * np.sin(cand_xs * 0.17 + cand_ys * 0.13) * np.cos(
                cand_xs * 0.09 - cand_ys * 0.19
            )
            if taper_mode == "canopy":
                keep_prob = np.clip((d_edge - 2.0) / edge_taper_m, 0.06, 1.0) * (
                    0.65 + 0.35 * clump
                )
            else:  # "edge_shrub" — dense along 0..18m boundary, fading slightly at outermost 0..3m
                keep_prob = np.clip(0.30 + 0.70 * (d_edge / 4.0), 0.25, 1.0) * (
                    0.60 + 0.40 * clump
                )
            keep_mask = rng.random(cand_xs.size) < keep_prob
            if not np.any(keep_mask):
                continue
            cand_xs = cand_xs[keep_mask]
            cand_ys = cand_ys[keep_mask]

        for cx_f, cy_f in zip(cand_xs.tolist(), cand_ys.tolist(), strict=True):
            if _too_close_in_grid(cx_f, cy_f, spacing_cells, min_spacing_m, min_spacing_sq):
                if keepout_ctx is not None:
                    keepout_ctx.stats.skipped_spacing += 1
                continue
            if avoid_cells is not None and _too_close_in_grid(
                cx_f, cy_f, avoid_cells, avoid_cell_size_m, avoid_sq
            ):
                if keepout_ctx is not None:
                    keepout_ctx.stats.skipped_spacing += 1
                continue

            pick_weights = species_weights
            if has_clusters:
                grove = (
                    0.65 * math.sin(cx_f * 0.023 + cy_f * 0.017) * math.cos(cx_f * 0.013 - cy_f * 0.029)
                    + 0.35 * math.sin(cx_f * 0.0085 - cy_f * 0.011 + 1.2)
                )
                if grove > 0.14:
                    w_mod = np.where(
                        birch_oak_mask, 1.55, np.where(conifer_beech_mask, 0.62, 1.0)
                    )
                    pick_weights = species_weights * w_mod
                    pick_weights /= pick_weights.sum()
                elif grove < -0.14:
                    w_mod = np.where(
                        conifer_beech_mask, 1.55, np.where(birch_oak_mask, 0.62, 1.0)
                    )
                    pick_weights = species_weights * w_mod
                    pick_weights /= pick_weights.sum()

            sp_key = str(rng.choice(species_keys, p=pick_weights))
            # Natural age-cohort scale modulation (prevents flat tabletop canopy heights)
            s_min, s_max = scale_range
            cohort_u = float(0.5 * (rng.random() + rng.random()))
            local_height_mod = 0.06 * math.sin(cx_f * 0.019 - cy_f * 0.021)
            natural_scale = min(
                s_max,
                max(s_min, s_min + (s_max - s_min) * min(1.0, max(0.0, cohort_u + local_height_mod))),
            )
            _emit_tree_instance(
                cx_f,
                cy_f,
                sp_key,
                rng,
                elevations=elevations,
                g_sz=g_sz,
                g_ox=g_ox,
                g_oy=g_oy,
                g_cell=g_cell,
                scale_range=scale_range,
                spacing_cells=spacing_cells,
                min_spacing_m=min_spacing_m,
                trees_by_type=trees_by_type,
                explicit_scale=natural_scale,
                urban_mode=urban_exact_mode,
            )
            placed += 1
            if placed >= n_target:
                break

    return placed


@dataclass(slots=True)
class _PlacementJob:
    """One zone placement task inside a polygon."""

    poly: Polygon
    target: int
    rng: np.random.Generator
    species_keys: list[str]
    species_weights: np.ndarray
    is_fern: bool = False
    road_dist_range: tuple[float, float] | None = None
    scale_range: tuple[float, float] = (0.85, 1.25)
    taper_boundary: Any = None
    edge_taper_m: float = 0.0
    taper_mode: str = "none"
    zone_tier: int = 1


def _append_zone_tier_jobs(
    jobs: list[_PlacementJob],
    poly: Polygon,
    area_ha: float,
    rng: np.random.Generator,
    *,
    canopy_keys: list[str],
    canopy_weights: np.ndarray,
    sapling_keys: list[str],
    sapling_weights: np.ndarray,
    bush_keys: list[str],
    bush_weights: np.ndarray,
    fern_keys: list[str],
    fern_weights: np.ndarray,
    has_ferns: bool,
    canopy_density: float,
    sapling_density: float,
    bush_density: float,
    fern_density: float,
    density_scale: float,
    road_dist_range: tuple[float, float] | None,
    zone_tier: int,
    canopy_scale: tuple[float, float] = (0.90, 1.35),
    taper_boundary: Any = None,
    edge_taper_m: float = 0.0,
    canopy_taper_mode: str = "none",
    shrub_taper_mode: str = "none",
    min_canopy: int = 0,
    bush_density_mult: float = 1.0,
    fern_density_mult: float = 1.0,
) -> None:
    """Append canopy, sapling, bush, and fern jobs for one distance band."""
    if area_ha <= 0.0:
        return
    n_canopy = max(min_canopy, round(area_ha * canopy_density * density_scale))
    if n_canopy > 0 and canopy_keys:
        jobs.append(
            _PlacementJob(
                poly,
                n_canopy,
                rng,
                canopy_keys,
                canopy_weights,
                road_dist_range=road_dist_range,
                scale_range=canopy_scale,
                taper_boundary=taper_boundary,
                edge_taper_m=edge_taper_m,
                taper_mode=canopy_taper_mode,
                zone_tier=zone_tier,
            )
        )
    if sapling_density > 0.0 and sapling_keys:
        n_sap = round(area_ha * sapling_density * density_scale)
        if n_sap > 0:
            jobs.append(
                _PlacementJob(
                    poly,
                    n_sap,
                    rng,
                    sapling_keys,
                    sapling_weights,
                    road_dist_range=road_dist_range,
                    scale_range=(0.65, 0.96),
                    taper_boundary=taper_boundary,
                    edge_taper_m=edge_taper_m,
                    taper_mode=shrub_taper_mode,
                    zone_tier=zone_tier,
                )
            )
    if bush_density > 0.0 and bush_density_mult > 0.0 and bush_keys:
        n_bush = round(area_ha * bush_density * density_scale * bush_density_mult)
        if n_bush > 0:
            jobs.append(
                _PlacementJob(
                    poly,
                    n_bush,
                    rng,
                    bush_keys,
                    bush_weights,
                    road_dist_range=road_dist_range,
                    scale_range=(0.75, 1.22),
                    taper_boundary=taper_boundary,
                    edge_taper_m=edge_taper_m,
                    taper_mode=shrub_taper_mode,
                    zone_tier=zone_tier,
                )
            )
    if has_ferns and fern_density > 0.0 and fern_density_mult > 0.0 and fern_keys:
        n_fern = round(area_ha * fern_density * density_scale * fern_density_mult)
        if n_fern > 0:
            jobs.append(
                _PlacementJob(
                    poly,
                    n_fern,
                    rng,
                    fern_keys,
                    fern_weights,
                    is_fern=True,
                    road_dist_range=road_dist_range,
                    scale_range=(0.85, 1.30),
                    zone_tier=zone_tier,
                )
            )


def _build_forest_zone_jobs(
    poly: Polygon,
    area: VegetationArea,
    rng: np.random.Generator,
    active_species: dict[str, dict[str, Any]],
    density_scale: float,
    corridor_tree: STRtree | None,
    corridor_arr: np.ndarray | None,
    *,
    season_palette: ForestSeasonPalette | None = None,
) -> list[_PlacementJob]:
    """Split a forest polygon into multi-tier canopy, sapling, edge-shrub, and backdrop jobs."""
    canopy_keys, canopy_weights = _select_forest_canopy_mix(
        area.leaf_type,
        active_species,
        area_name=area.name,
        season_palette=season_palette,
    )
    sapling_keys, sapling_weights = _select_sapling_mix(area.leaf_type, active_species)
    bush_keys, bush_weights = _select_undergrowth_mix(active_species, woody_only=True)
    fern_mult = season_palette.fern_density_mult if season_palette is not None else 1.0
    bush_mult = season_palette.bush_density_mult if season_palette is not None else 1.0
    has_ferns = (
        fern_mult > 0.0
        and any(k in active_species for k in ("lush_ferns_01_a", "lush_ferns_02_a"))
    )
    fern_keys, fern_weights = _select_undergrowth_mix(
        active_species, prefer_ferns=has_ferns
    )

    core_geom: Any = poly.buffer(-_FOREST_EDGE_BUFFER_M)
    if core_geom is not None and not core_geom.is_valid:
        core_geom = make_valid(core_geom)
    core_polys = _geom_to_polygons(core_geom)

    if not core_polys:
        edge_polys = [poly]
    else:
        edge_geom: Any = poly.difference(core_geom)
        if not edge_geom.is_valid:
            edge_geom = make_valid(edge_geom)
        edge_polys = _geom_to_polygons(edge_geom)

    outer_boundary = poly.boundary
    has_corridor = corridor_tree is not None and corridor_arr is not None
    jobs: list[_PlacementJob] = []
    common_kw: dict[str, Any] = {
        "canopy_keys": canopy_keys,
        "canopy_weights": canopy_weights,
        "sapling_keys": sapling_keys,
        "sapling_weights": sapling_weights,
        "bush_keys": bush_keys,
        "bush_weights": bush_weights,
        "fern_keys": fern_keys,
        "fern_weights": fern_weights,
        "has_ferns": has_ferns,
        "density_scale": density_scale,
        "bush_density_mult": bush_mult,
        "fern_density_mult": fern_mult,
    }

    # 1. Edge perimeter band (<=35m from forest boundary / clearings):
    #    split by corridor distance so visible 0..250m edges populate before far corners
    for ep in edge_polys:
        ep_ha = ep.area / 10000.0
        if has_corridor:
            f_near, f_vis, f_mid, f_far = _estimate_corridor_zone_fractions(
                ep, corridor_tree, corridor_arr
            )
            f_belt0 = f_near + f_vis
            if f_belt0 > 0.0:
                _append_zone_tier_jobs(
                    jobs,
                    ep,
                    ep_ha * f_belt0,
                    rng,
                    **common_kw,
                    canopy_density=_DEFAULT_ROADSIDE_DENSITY_PER_HA,
                    sapling_density=_DEFAULT_SAPLING_ROADSIDE_PER_HA,
                    bush_density=_DEFAULT_EDGE_UNDERGROWTH_PER_HA,
                    fern_density=0.0,
                    road_dist_range=(0.0, _CORRIDOR_VISIBLE_ZONE_M),
                    zone_tier=0,
                    canopy_scale=(0.88, 1.32),
                    taper_boundary=outer_boundary,
                    edge_taper_m=_EDGE_TAPER_WIDTH_M,
                    canopy_taper_mode="canopy",
                    shrub_taper_mode="edge_shrub",
                    min_canopy=(1 if ep.area >= 200.0 else 0),
                )
            if f_mid > 0.0:
                _append_zone_tier_jobs(
                    jobs,
                    ep,
                    ep_ha * f_mid,
                    rng,
                    **common_kw,
                    canopy_density=_DEFAULT_CORE_DENSITY_PER_HA,
                    sapling_density=_DEFAULT_SAPLING_CORE_PER_HA,
                    bush_density=_DEFAULT_CORE_BUSH_FALLBACK_PER_HA,
                    fern_density=0.0,
                    road_dist_range=(_CORRIDOR_VISIBLE_ZONE_M, _BACKDROP_DISTANCE_M),
                    zone_tier=1,
                    canopy_scale=(0.88, 1.32),
                    taper_boundary=outer_boundary,
                    edge_taper_m=_EDGE_TAPER_WIDTH_M,
                    canopy_taper_mode="canopy",
                    shrub_taper_mode="edge_shrub",
                )
            if f_far > 0.0:
                _append_zone_tier_jobs(
                    jobs,
                    ep,
                    ep_ha * f_far,
                    rng,
                    **common_kw,
                    canopy_density=_DEFAULT_BACKDROP_DENSITY_PER_HA,
                    sapling_density=0.0,
                    bush_density=0.0,
                    fern_density=0.0,
                    road_dist_range=(_BACKDROP_DISTANCE_M, math.inf),
                    zone_tier=2,
                    canopy_scale=(0.90, 1.32),
                    taper_boundary=outer_boundary,
                    edge_taper_m=_EDGE_TAPER_WIDTH_M,
                    canopy_taper_mode="canopy",
                )
        else:
            _append_zone_tier_jobs(
                jobs,
                ep,
                ep_ha,
                rng,
                **common_kw,
                canopy_density=_DEFAULT_ROADSIDE_DENSITY_PER_HA,
                sapling_density=_DEFAULT_SAPLING_ROADSIDE_PER_HA,
                bush_density=_DEFAULT_EDGE_UNDERGROWTH_PER_HA,
                fern_density=0.0,
                road_dist_range=None,
                zone_tier=0,
                canopy_scale=(0.88, 1.32),
                taper_boundary=outer_boundary,
                edge_taper_m=_EDGE_TAPER_WIDTH_M,
                canopy_taper_mode="canopy",
                shrub_taper_mode="edge_shrub",
                min_canopy=(1 if ep.area >= 200.0 else 0),
            )

    # 2. Core interior: dense 0..250m visible corridor belts, medium 250..500m core, sparse >500m backdrop
    for cp in core_polys:
        cp_ha = cp.area / 10000.0
        f_near, f_vis, f_mid, f_far = _estimate_corridor_zone_fractions(
            cp, corridor_tree, corridor_arr
        )
        if has_corridor:
            if f_near > 0.0:
                _append_zone_tier_jobs(
                    jobs,
                    cp,
                    cp_ha * f_near,
                    rng,
                    **common_kw,
                    canopy_density=_DEFAULT_ROADSIDE_DENSITY_PER_HA,
                    sapling_density=_DEFAULT_SAPLING_ROADSIDE_PER_HA,
                    bush_density=_DEFAULT_EDGE_UNDERGROWTH_PER_HA,
                    fern_density=_DEFAULT_CORE_FERN_PER_HA,
                    road_dist_range=(0.0, _ROADSIDE_ZONE_M),
                    zone_tier=0,
                    canopy_scale=(0.90, 1.35),
                )
            if f_vis > 0.0:
                _append_zone_tier_jobs(
                    jobs,
                    cp,
                    cp_ha * f_vis,
                    rng,
                    **common_kw,
                    canopy_density=_DEFAULT_VISIBLE_CORRIDOR_DENSITY_PER_HA,
                    sapling_density=_DEFAULT_SAPLING_VISIBLE_CORRIDOR_PER_HA,
                    bush_density=_DEFAULT_VISIBLE_UNDERGROWTH_PER_HA,
                    fern_density=_DEFAULT_CORE_FERN_PER_HA,
                    road_dist_range=(_ROADSIDE_ZONE_M, _CORRIDOR_VISIBLE_ZONE_M),
                    zone_tier=0,
                    canopy_scale=(0.90, 1.35),
                )
            if f_mid > 0.0:
                _append_zone_tier_jobs(
                    jobs,
                    cp,
                    cp_ha * f_mid,
                    rng,
                    **common_kw,
                    canopy_density=_DEFAULT_CORE_DENSITY_PER_HA,
                    sapling_density=_DEFAULT_SAPLING_CORE_PER_HA,
                    bush_density=_DEFAULT_CORE_BUSH_FALLBACK_PER_HA,
                    fern_density=_DEFAULT_CORE_FERN_PER_HA * 0.7,
                    road_dist_range=(_CORRIDOR_VISIBLE_ZONE_M, _BACKDROP_DISTANCE_M),
                    zone_tier=1,
                    canopy_scale=(0.90, 1.35),
                )
            if f_far > 0.0:
                _append_zone_tier_jobs(
                    jobs,
                    cp,
                    cp_ha * f_far,
                    rng,
                    **common_kw,
                    canopy_density=_DEFAULT_BACKDROP_DENSITY_PER_HA,
                    sapling_density=0.0,
                    bush_density=0.0,
                    fern_density=0.0,
                    road_dist_range=(_BACKDROP_DISTANCE_M, math.inf),
                    zone_tier=2,
                    canopy_scale=(0.92, 1.32),
                )
        else:
            _append_zone_tier_jobs(
                jobs,
                cp,
                cp_ha,
                rng,
                **common_kw,
                canopy_density=_DEFAULT_CORE_DENSITY_PER_HA,
                sapling_density=_DEFAULT_SAPLING_CORE_PER_HA,
                bush_density=_DEFAULT_CORE_BUSH_FALLBACK_PER_HA,
                fern_density=_DEFAULT_CORE_FERN_PER_HA,
                road_dist_range=None,
                zone_tier=1,
                canopy_scale=(0.90, 1.35),
            )

    return jobs


def _build_riparian_woodland_areas(
    water: Sequence[Any] | None,
    existing_areas: Sequence[VegetationArea],
    bounds: tuple[float, float, float, float],
    *,
    water_bank_margin_m: float = DEFAULT_WATER_BANK_MARGIN_M,
) -> list[VegetationArea]:
    """Create narrow riverside/lakeshore woodland strips outside water keepout.

    Reads ``WaterBody.outer_ring`` and preserves ``inner_rings`` dry island banks
    while keeping the entire water surface + shoreline margin strictly tree-free.
    """
    if not water:
        return []
    inner_bank_m = max(3.0, float(water_bank_margin_m) + 0.5)
    outer_bank_m = inner_bank_m + 23.0
    strip_geoms: list[Any] = []
    seen_ids: set[int] = set()
    for w in water:
        if w is None or id(w) in seen_ids:
            continue
        seen_ids.add(id(w))
        for poly_w in extract_water_polygons(w):
            band = poly_w.buffer(outer_bank_m).difference(poly_w.buffer(inner_bank_m))
            if not band.is_empty:
                strip_geoms.append(band)

        pts = getattr(w, "points", None)
        if pts is not None and len(pts) >= 2:
            width_m = float(getattr(w, "width_m", 8.0) or 8.0)
            line = LineString([(float(p[0]), float(p[1])) for p in pts])
            if not line.is_empty and line.length > 0:
                inner_r = max(2.5, width_m * 0.5 + inner_bank_m)
                outer_r = inner_r + 23.0
                band = line.buffer(outer_r, cap_style="flat").difference(
                    line.buffer(inner_r, cap_style="flat")
                )
                if not band.is_empty:
                    strip_geoms.append(band)

    if not strip_geoms:
        return []

    merged: Any = unary_union(strip_geoms)
    if not merged.is_valid:
        merged = make_valid(merged)
    merged = merged.intersection(box(*bounds))
    if not merged.is_valid:
        merged = make_valid(merged)

    covered = [
        a.to_polygon()
        for a in existing_areas
        if a.kind in {"forest", "farmland"}
    ]
    if covered:
        excl = unary_union([g for g in covered if not g.is_empty])
        if not excl.is_empty:
            merged = merged.difference(excl)
            if not merged.is_valid:
                merged = make_valid(merged)

    riparian: list[VegetationArea] = []
    polys = sorted(_geom_to_polygons(merged), key=lambda p: -p.area)
    for idx, poly in enumerate(polys[:128], start=1):
        if poly.area < 200.0:
            continue
        sp: Any = poly.simplify(3.0, preserve_topology=True)
        if not sp.is_valid:
            sp = make_valid(sp)
        for part in _geom_to_polygons(sp):
            if part.area < 200.0:
                continue
            ext = np.asarray(part.exterior.coords, dtype=np.float64)
            holes = tuple(
                np.asarray(i.coords, dtype=np.float64)
                for i in part.interiors
                if len(i.coords) >= 4
            )
            riparian.append(
                VegetationArea(
                    osm_id=-8_000_000_000 - idx,
                    ring=ext,
                    kind="forest",
                    holes=holes,
                    area_m2=float(part.area),
                    leaf_type="broadleaved",
                    name="Riparian Woodland",
                )
            )
    return riparian


_NON_YARD_BUILDING_CLASSES = frozenset(
    {
        "garage",
        "garages",
        "shed",
        "industrial",
        "warehouse",
        "commercial",
        "retail",
        "transformer_tower",
        "substation",
        "bridge",
        "roof",
        "hangar",
        "barn",
        "greenhouse",
        "kiosk",
        "service",
        "apartments",
        "dormitory",
        "school",
        "hospital",
        "university",
        "public",
        "civic",
    }
)

_COURTYARD_BUILDING_CLASSES = frozenset(
    {
        "apartments",
        "dormitory",
        "public",
        "civic",
        "school",
        "hospital",
        "university",
    }
)


def _build_urban_core_grid(
    buildings: Sequence[BuildingFootprint] | None,
    *,
    cell_m: float = 250.0,
) -> dict[tuple[int, int], int]:
    """Build a coarse 250 m gross-floor-area grid for urban-core priority sorting (O(B)).

    Weights each building by gross floor area (``area_m2 * levels / 100``, clamped to
    ``[1, 120]``) so multi-storey urban cores (Ivanovo, Kokhma, Shuya) always outrank
    dense tiny-garage / dacha suburbs.
    """
    grid: dict[tuple[int, int], int] = {}
    if not buildings:
        return grid
    for bld in buildings:
        ring = getattr(bld, "ring", None)
        if ring is None and isinstance(bld, np.ndarray):
            ring = bld
        if ring is None or len(ring) < 3:
            continue
        arr = np.asarray(ring, dtype=np.float64)
        cx = float(arr[:, 0].mean())
        cy = float(arr[:, 1].mean())
        area_m2 = float(getattr(bld, "area_m2", 0.0) or 0.0)
        if area_m2 <= 0.0:
            x_a = arr[:, 0]
            y_a = arr[:, 1]
            area_m2 = 0.5 * abs(float(np.dot(x_a, np.roll(y_a, -1)) - np.dot(y_a, np.roll(x_a, -1))))
        levels = getattr(bld, "levels", None)
        if levels is None:
            height_m = getattr(bld, "height_m", None)
            eff_levels = max(1.0, float(height_m) / 3.2) if height_m is not None else 1.0
        else:
            eff_levels = max(1.0, float(levels))
        weight = max(1, min(120, round(max(area_m2, 25.0) * eff_levels / 100.0)))
        key = (math.floor(cx / cell_m), math.floor(cy / cell_m))
        grid[key] = grid.get(key, 0) + weight
    return grid


def _urban_core_score(
    x: float,
    y: float,
    core_grid: dict[tuple[int, int], int] | None,
    *,
    cell_m: float = 250.0,
) -> int:
    """Return 3x3 smoothed urban building-density score around ``(x, y)``."""
    if not core_grid:
        return 0
    gx = math.floor(x / cell_m)
    gy = math.floor(y / cell_m)
    total = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            total += core_grid.get((gx + dx, gy + dy), 0)
    return total


def _select_urban_tree_mix(
    leaf_type: str | None,
    active_species: dict[str, dict[str, Any]],
) -> tuple[list[str], np.ndarray]:
    """Select slender canopy/avenue tree species (no bushes or gnarled forest oaks/beeches)."""
    lt = (leaf_type or "").strip().lower()
    if lt == "needleleaved":
        slender_conifers = [
            (k, w)
            for k, w in FOREST_NEEDLE_DISTRIBUTION
            if not _is_bush_species(k) and k not in URBAN_FORBIDDEN_FOREST_SPECIES
        ]
        keys, weights = _normalize_distribution(slender_conifers, active_species)
        if keys:
            return keys, weights
    canopy_only = [
        (k, w)
        for k, w in URBAN_BOULEVARD_SPECIES_DISTRIBUTION
        if not _is_bush_species(k) and k not in URBAN_FORBIDDEN_FOREST_SPECIES
    ]
    keys, weights = _normalize_distribution(canopy_only, active_species)
    if keys:
        return keys, weights
    fallback = [
        (k, w) for k, w in URBAN_BOULEVARD_SPECIES_DISTRIBUTION if not _is_bush_species(k)
    ]
    return _normalize_distribution(fallback, active_species)


def _place_osm_tree_points(
    tree_points: Sequence[TreePoint] | None,
    *,
    budget: int,
    active_species: dict[str, dict[str, Any]],
    keepout_ctx: _KeepoutContext,
    elevations: Any,
    g_sz: int,
    g_ox: float,
    g_oy: float,
    g_cell: float,
    woody_cells: dict[tuple[int, int], list[tuple[float, float]]],
    trees_by_type: dict[str, list[dict[str, Any]]],
    urban_core_grid: dict[tuple[int, int], int] | None = None,
) -> int:
    """Layer 1a: Place explicit OSM ``natural=tree`` nodes at highest priority."""
    if not tree_points or budget <= 0:
        if tree_points and budget <= 0:
            keepout_ctx.stats.skipped_budget += len(tree_points)
        return 0

    placed = 0
    min_spacing_sq = _MIN_TREE_SPACING_M * _MIN_TREE_SPACING_M
    ordered = sorted(
        tree_points,
        key=lambda tp: (
            -_urban_core_score(float(tp.xy[0]), float(tp.xy[1]), urban_core_grid),
            int(tp.osm_id),
            float(tp.xy[0]),
            float(tp.xy[1]),
        ),
    )
    for tp in ordered:
        if placed >= budget:
            keepout_ctx.stats.skipped_budget += 1
            continue
        px, py = float(tp.xy[0]), float(tp.xy[1])
        if not keepout_ctx.check_point(
            px,
            py,
            road_margin_m=_EXPLICIT_TREE_CURB_CLEARANCE_M,
            bld_margin_m=2.0,
            woody_cells=woody_cells,
            min_spacing_sq=min_spacing_sq,
            urban_exact_mode=True,
        ):
            continue
        s_keys, s_weights = _select_urban_tree_mix(tp.leaf_type, active_species)
        if not s_keys:
            continue
        rng = np.random.Generator(np.random.PCG64(abs(int(tp.osm_id)) ^ 0x7E33))
        sp_key = str(rng.choice(s_keys, p=s_weights))
        explicit_scale: float | None = None
        if tp.height_m is not None:
            explicit_scale = max(0.55, min(1.50, float(tp.height_m) / 10.0))
        _emit_tree_instance(
            px,
            py,
            sp_key,
            rng,
            elevations=elevations,
            g_sz=g_sz,
            g_ox=g_ox,
            g_oy=g_oy,
            g_cell=g_cell,
            scale_range=(0.80, 1.08),
            spacing_cells=woody_cells,
            min_spacing_m=_MIN_TREE_SPACING_M,
            trees_by_type=trees_by_type,
            explicit_scale=explicit_scale,
            urban_mode=(explicit_scale is None),
        )
        placed += 1
        keepout_ctx.stats.osm_tree_points_placed += 1
        keepout_ctx.stats.urban_trees_placed += 1

    return placed


def _place_osm_tree_rows(
    tree_rows: Sequence[Any] | None,
    *,
    budget: int,
    active_species: dict[str, dict[str, Any]],
    keepout_ctx: _KeepoutContext,
    elevations: Any,
    g_sz: int,
    g_ox: float,
    g_oy: float,
    g_cell: float,
    woody_cells: dict[tuple[int, int], list[tuple[float, float]]],
    trees_by_type: dict[str, list[dict[str, Any]]],
    urban_core_grid: dict[tuple[int, int], int] | None = None,
) -> int:
    """Layer 1b: Place real alley trees every ~8m along OSM ``natural=tree_row`` polylines."""
    if not tree_rows:
        return 0

    parsed: list[tuple[int, int, LineString, str | None]] = []
    for idx, row in enumerate(tree_rows):
        if isinstance(row, tuple) and len(row) >= 2:
            oid = int(row[0])
            pts = row[1]
            lt = str(row[2]) if len(row) >= 3 and row[2] is not None else None
        else:
            oid = int(getattr(row, "osm_id", idx) or idx)
            pts = getattr(row, "points_xy", None)
            if pts is None:
                pts = getattr(row, "points", None)
            lt_val = getattr(row, "leaf_type", None)
            lt = str(lt_val) if lt_val is not None else None
        if pts is None or len(pts) < 2:
            continue
        line = LineString([(float(p[0]), float(p[1])) for p in pts])
        if not line.is_empty and line.length > 0.5:
            mid = line.interpolate(line.length * 0.5)
            score = _urban_core_score(float(mid.x), float(mid.y), urban_core_grid)
            parsed.append((score, oid, line, lt))

    if not parsed:
        return 0

    parsed.sort(key=lambda item: (-item[0], item[1], -item[2].length))
    placed = 0
    min_spacing_sq = _MIN_TREE_SPACING_M * _MIN_TREE_SPACING_M

    for idx, (_score, oid, line, leaf_type) in enumerate(parsed):
        s_keys, s_weights = _select_urban_tree_mix(leaf_type, active_species)
        if not s_keys:
            continue
        total_len = float(line.length)
        n_cand = max(1, round(total_len / _TREE_ROW_SPACING_M))
        if budget <= 0 or placed >= budget:
            keepout_ctx.stats.skipped_budget += n_cand
            continue

        rng = np.random.Generator(np.random.PCG64(abs(oid) ^ 0x7E00 ^ idx))
        if n_cand == 1:
            stations = [total_len * 0.5]
        else:
            margin = min(2.0, total_len * 0.12)
            stations = np.linspace(margin, total_len - margin, n_cand).tolist()

        for s_raw in stations:
            if placed >= budget:
                keepout_ctx.stats.skipped_budget += 1
                continue
            s = float(np.clip(s_raw + rng.uniform(-0.45, 0.45), 0.0, total_len))
            pt = line.interpolate(s)
            p0 = line.interpolate(max(0.0, s - 0.5))
            p1 = line.interpolate(min(total_len, s + 0.5))
            dx = float(p1.x - p0.x)
            dy = float(p1.y - p0.y)
            seg_len = math.hypot(dx, dy)
            lat_jitter = float(rng.uniform(-0.35, 0.35))
            if seg_len > 1e-6:
                px = float(pt.x) + (-dy / seg_len) * lat_jitter
                py = float(pt.y) + (dx / seg_len) * lat_jitter
            else:
                px = float(pt.x)
                py = float(pt.y)

            if not keepout_ctx.check_point(
                px,
                py,
                road_margin_m=_EXPLICIT_TREE_CURB_CLEARANCE_M,
                bld_margin_m=2.0,
                woody_cells=woody_cells,
                min_spacing_sq=min_spacing_sq,
                urban_exact_mode=True,
            ):
                continue

            sp_key = str(rng.choice(s_keys, p=s_weights))
            _emit_tree_instance(
                px,
                py,
                sp_key,
                rng,
                elevations=elevations,
                g_sz=g_sz,
                g_ox=g_ox,
                g_oy=g_oy,
                g_cell=g_cell,
                scale_range=(0.80, 1.08),
                spacing_cells=woody_cells,
                min_spacing_m=_MIN_TREE_SPACING_M,
                trees_by_type=trees_by_type,
                urban_mode=True,
            )
            placed += 1
            keepout_ctx.stats.tree_row_trees_placed += 1
            keepout_ctx.stats.urban_trees_placed += 1

    return placed


def _place_urban_park_areas(
    urban_areas: Sequence[VegetationArea],
    *,
    budget: int,
    active_species: dict[str, dict[str, Any]],
    keepout_ctx: _KeepoutContext,
    density_scale: float,
    elevations: Any,
    g_sz: int,
    g_ox: float,
    g_oy: float,
    g_cell: float,
    woody_cells: dict[tuple[int, int], list[tuple[float, float]]],
    trees_by_type: dict[str, list[dict[str, Any]]],
    remaining_targets: dict[int, int],
    urban_core_grid: dict[tuple[int, int], int] | None = None,
) -> int:
    """Layer 2: Populate urban parks, gardens, playgrounds, and town squares."""
    if not urban_areas or budget <= 0:
        return 0

    placed = 0

    def _area_sort_key(a: VegetationArea) -> tuple[int, int, float, int]:
        minx, miny, maxx, maxy = a.bounds
        score = _urban_core_score((minx + maxx) * 0.5, (miny + maxy) * 0.5, urban_core_grid)
        return (-(score // 10), 0 if a.kind == "park" else 1, -a.area_m2, a.osm_id)

    ordered = sorted(urban_areas, key=_area_sort_key)
    bush_keys, bush_weights = _normalize_distribution(URBAN_SHRUB_SPECIES_DISTRIBUTION, active_species)

    for area in ordered:
        polys = _extract_valid_polygons(area)
        if not polys:
            continue
        rng = np.random.Generator(np.random.PCG64(abs(int(area.osm_id)) ^ 0x9A4C))
        is_park = area.kind == "park"
        c_keys, c_weights = (
            _select_urban_tree_mix(area.leaf_type, active_species)
            if is_park
            else _normalize_distribution(COURTYARD_SPECIES_DISTRIBUTION, active_species)
        )

        for p_idx, poly in enumerate(polys):
            key_id = int(area.osm_id) * 1000 + p_idx
            area_ha = float(poly.area) / 10000.0
            if key_id in remaining_targets:
                n_canopy_target = remaining_targets[key_id]
                n_bush_target = 0
            elif is_park:
                min_c = 2 if poly.area >= 150.0 else (1 if poly.area >= 70.0 else 0)
                n_canopy_target = max(min_c, round(area_ha * _PARK_CANOPY_DENSITY_PER_HA * density_scale))
                n_bush_target = round(area_ha * _PARK_SHRUB_DENSITY_PER_HA * density_scale)
            else:
                min_c = 1 if poly.area >= 300.0 else 0
                n_canopy_target = max(min_c, round(area_ha * _URBAN_GREEN_DENSITY_PER_HA * density_scale))
                n_bush_target = 0

            if placed >= budget:
                total_rem = n_canopy_target + n_bush_target
                if total_rem > 0:
                    remaining_targets[key_id] = total_rem
                    keepout_ctx.stats.skipped_budget += total_rem
                continue

            cap_c = min(n_canopy_target, budget - placed)
            got_c = 0
            if cap_c > 0 and c_keys:
                got_c = _populate_polygon(
                    poly,
                    cap_c,
                    rng,
                    c_keys,
                    c_weights,
                    mask=keepout_ctx.mask,
                    ox=keepout_ctx.ox,
                    oy=keepout_ctx.oy,
                    cell=keepout_ctx.cell,
                    elevations=elevations,
                    g_sz=g_sz,
                    g_ox=g_ox,
                    g_oy=g_oy,
                    g_cell=g_cell,
                    spacing_cells=woody_cells,
                    trees_by_type=trees_by_type,
                    min_spacing_m=3.4 if is_park else 3.8,
                    scale_range=(0.84, 1.24),
                    keepout_ctx=keepout_ctx,
                    exact_keepout=True,
                    bld_margin_m=_URBAN_TREE_BLD_MARGIN_M if is_park else _URBAN_BUSH_BLD_MARGIN_M,
                    urban_exact_mode=True,
                )
                placed += got_c
                keepout_ctx.stats.urban_trees_placed += got_c

            cap_b = min(n_bush_target, budget - placed)
            got_b = 0
            if cap_b > 0 and bush_keys:
                got_b = _populate_polygon(
                    poly,
                    cap_b,
                    rng,
                    bush_keys,
                    bush_weights,
                    mask=keepout_ctx.mask,
                    ox=keepout_ctx.ox,
                    oy=keepout_ctx.oy,
                    cell=keepout_ctx.cell,
                    elevations=elevations,
                    g_sz=g_sz,
                    g_ox=g_ox,
                    g_oy=g_oy,
                    g_cell=g_cell,
                    spacing_cells=woody_cells,
                    trees_by_type=trees_by_type,
                    min_spacing_m=2.5,
                    scale_range=(0.78, 1.18),
                    keepout_ctx=keepout_ctx,
                    exact_keepout=True,
                    bld_margin_m=_URBAN_BUSH_BLD_MARGIN_M,
                    urban_exact_mode=True,
                )
                placed += got_b
                keepout_ctx.stats.urban_trees_placed += got_b

            leftover = max(0, (n_canopy_target - got_c) + (n_bush_target - got_b))
            if placed >= budget and leftover > 0:
                remaining_targets[key_id] = leftover
                keepout_ctx.stats.skipped_budget += leftover
            else:
                remaining_targets[key_id] = 0

    return placed


def _place_private_yard_greenery(
    buildings: Sequence[BuildingFootprint] | None,
    *,
    budget: int,
    active_species: dict[str, dict[str, Any]],
    keepout_ctx: _KeepoutContext,
    elevations: Any,
    g_sz: int,
    g_ox: float,
    g_oy: float,
    g_cell: float,
    woody_cells: dict[tuple[int, int], list[tuple[float, float]]],
    trees_by_type: dict[str, list[dict[str, Any]]],
    visited_buildings: set[int] | None = None,
    urban_core_grid: dict[tuple[int, int], int] | None = None,
) -> int:
    """Layer 4b: Place 2-6 deterministic yard/orchard trees & bushes around private houses."""
    if not buildings or budget <= 0:
        return 0
    s_keys, s_weights = _normalize_distribution(PRIVATE_YARD_SPECIES_DISTRIBUTION, active_species)
    if not s_keys:
        return 0

    candidates: list[tuple[int, int, int, Polygon, float]] = []
    for idx, bld in enumerate(buildings):
        if visited_buildings is not None and idx in visited_buildings:
            continue
        ring = getattr(bld, "ring", None)
        if ring is None and isinstance(bld, np.ndarray):
            ring = bld
        if ring is None or len(ring) < 3:
            continue
        poly: Any = Polygon(ring)
        if not poly.is_valid:
            poly = make_valid(poly)
        if poly.is_empty:
            continue

        area_m2 = float(getattr(bld, "area_m2", 0.0) or poly.area)
        if area_m2 <= 12.0 or area_m2 >= 280.0:
            continue
        levels = getattr(bld, "levels", None)
        if levels is not None and float(levels) > 2.5:
            continue
        height_m = getattr(bld, "height_m", None)
        if height_m is not None and float(height_m) > 10.5:
            continue
        klass = str(getattr(bld, "klass", "") or "").strip().lower()
        if klass in _NON_YARD_BUILDING_CLASSES:
            continue

        osm_id = abs(int(getattr(bld, "osm_id", idx) or idx))
        cx = float(poly.centroid.x)
        cy = float(poly.centroid.y)
        score = _urban_core_score(cx, cy, urban_core_grid)
        candidates.append((score, osm_id, idx, poly, area_m2))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    placed = 0
    tree_spacing_sq = 3.2 * 3.2
    bush_spacing_sq = _MIN_TREE_SPACING_M * _MIN_TREE_SPACING_M

    for _score, osm_id, idx, poly, area_m2 in candidates:
        if placed >= budget:
            keepout_ctx.stats.skipped_budget += 1
            break

        rng = np.random.Generator(np.random.PCG64(osm_id ^ 0x5A17))
        n_target = min(int(rng.integers(2, 7)), budget - placed)

        cx = float(poly.centroid.x)
        cy = float(poly.centroid.y)
        approx_r = math.sqrt(area_m2 / math.pi)
        local_placed = 0
        for _ in range(n_target * 8):
            if local_placed >= n_target or placed >= budget:
                break
            sp_key = str(rng.choice(s_keys, p=s_weights))
            is_bush = _is_bush_species(sp_key)
            min_wall = 2.2 if is_bush else 3.5
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = approx_r + float(rng.uniform(min_wall, 16.0))
            px = cx + dist * math.cos(theta)
            py = cy + dist * math.sin(theta)
            wall_dist = float(poly.distance(Point(px, py)))
            if wall_dist < min_wall or wall_dist > 16.0:
                continue
            if not keepout_ctx.check_point(
                px,
                py,
                road_margin_m=(_BOULEVARD_BUSH_CURB_CLEARANCE_M if is_bush else _BOULEVARD_CURB_CLEARANCE_M),
                bld_margin_m=(_URBAN_BUSH_BLD_MARGIN_M if is_bush else _URBAN_TREE_BLD_MARGIN_M),
                woody_cells=woody_cells,
                min_spacing_sq=(bush_spacing_sq if is_bush else tree_spacing_sq),
                urban_exact_mode=True,
            ):
                continue
            _emit_tree_instance(
                px,
                py,
                sp_key,
                rng,
                elevations=elevations,
                g_sz=g_sz,
                g_ox=g_ox,
                g_oy=g_oy,
                g_cell=g_cell,
                scale_range=((0.74, 1.12) if is_bush else (0.76, 1.06)),
                spacing_cells=woody_cells,
                min_spacing_m=_MIN_TREE_SPACING_M,
                trees_by_type=trees_by_type,
                urban_mode=not is_bush,
            )
            local_placed += 1
            placed += 1
            keepout_ctx.stats.urban_trees_placed += 1

        if visited_buildings is not None and local_placed >= n_target:
            visited_buildings.add(idx)

    return placed


def _sample_point_outside_building(
    poly: Polygon,
    rng: np.random.Generator,
    min_dist: float,
    max_dist: float,
) -> tuple[float, float] | None:
    """Sample a point outside a building polygon along its perimeter normal (handles slabs/L-shapes)."""
    ext = poly.exterior
    perim = float(ext.length)
    if perim <= 1e-3:
        return None
    s = float(rng.uniform(0.0, perim))
    p_mid = ext.interpolate(s)
    p0 = ext.interpolate(max(0.0, s - 0.5))
    p1 = ext.interpolate(min(perim, s + 0.5))
    dx = float(p1.x - p0.x)
    dy = float(p1.y - p0.y)
    seg_len = math.hypot(dx, dy)
    if seg_len <= 1e-6:
        cx, cy = float(poly.centroid.x), float(poly.centroid.y)
        ux = float(p_mid.x) - cx
        uy = float(p_mid.y) - cy
        ulen = math.hypot(ux, uy)
        if ulen <= 1e-6:
            return None
        nx, ny = ux / ulen, uy / ulen
    else:
        # Candidate normal; orient outward away from polygon interior
        nx, ny = dy / seg_len, -dx / seg_len
        if poly.contains(Point(float(p_mid.x) + nx * 0.25, float(p_mid.y) + ny * 0.25)):
            nx, ny = -nx, -ny
    angle = math.atan2(ny, nx) + float(rng.uniform(-0.65, 0.65))
    d_out = float(rng.uniform(min_dist, max_dist))
    return float(p_mid.x) + d_out * math.cos(angle), float(p_mid.y) + d_out * math.sin(angle)


# Surveyed fence of OSM religious precinct 462333267 relative to the cathedral
# footprint centre. Set trunks 3 m in from the fence, leaving the gate axis open.
_CATHEDRAL_TREES = (
    (-37, 5), (-28, 10), (-20, 13), (-1, 19), (9, 23), (20, 27),
    (30, 21), (35, 12), (-36, -5), (-28, -29), (-18, -36), (30, -24),
)
_AVENUE_NAMES = ("Шереметевский проспект", "Васильевская улица", "проспект Ленина")


def _street_tree_sites(
    roads: Sequence[Any] | None, buildings: Sequence[BuildingFootprint] | None,
) -> Iterator[tuple[tuple[float, float], ...]]:
    """One station per tree, with alternative verge offsets where pavement is wider."""
    for fp in buildings or ():
        if getattr(fp, "osm_id", None) == _PREOBRAZHENSKY_ID:
            cx, cy = _cathedral_origin(Polygon(fp.ring))
            for x, y in _CATHEDRAL_TREES:
                yield ((cx + x, cy + y),)
            break
    avenues = (road for road in roads or () if getattr(road, "name", "") in _AVENUE_NAMES)
    for road in sorted(avenues, key=lambda r: _AVENUE_NAMES.index(r.name)):
        if getattr(road, "bridge", False) or getattr(road, "tunnel", False) or len(road.points) < 2:
            continue
        line = LineString(road.points)
        length = line.length
        half = float(road.width_m) * 0.5
        for s in range(7, int(length) - 5, 10):
            a, b = line.interpolate(s - 1), line.interpolate(s + 1)
            dx, dy = b.x - a.x, b.y - a.y
            norm = math.hypot(dx, dy)
            if norm < 0.01:
                continue
            mx, my = line.interpolate(s).coords[0][:2]
            for sign in (-1, 1):
                nx, ny = -dy * sign / norm, dx * sign / norm
                yield tuple(
                    (mx + nx * (half + offset), my + ny * (half + offset))
                    for offset in (4.8, 6.4, 8.0, 9.5)
                )


def _plant_street_rows(
    sites: Iterable[tuple[tuple[float, float], ...]],
    ctx: _KeepoutContext,
    woody_cells: dict[tuple[int, int], list[tuple[float, float]]],
    trees_by_type: dict[str, list[dict[str, Any]]],
    budget: int,
) -> int:
    """Reserve tall mature birches and beech for clear boulevard verges before generic infill."""
    placed = 0
    limit = min(budget, 480)
    for station in sites:
        if placed >= limit:
            break
        for x, y in station:
            if not ctx.check_point(
                x, y, road_margin_m=_BOULEVARD_CURB_CLEARANCE_M, bld_margin_m=4.5,
                woody_cells=woody_cells, min_spacing_sq=5.0**2, urban_exact_mode=True,
            ):
                continue
            # World-coordinate seed keeps cropped maps and partial refreshes consistent.
            seed = (round(x * 10) * 73856093 ^ round(y * 10) * 19349663) & 0xFFFFFFFF
            rng = np.random.default_rng(seed)
            key = "tree_aspen_large_a" if seed % 3 else "tree_beech_small_b"
            _emit_tree_instance(
                x, y, key, rng, elevations=ctx.elevations, g_sz=ctx.g_sz,
                g_ox=ctx.g_ox, g_oy=ctx.g_oy, g_cell=ctx.g_cell,
                scale_range=(0.93, 1.12), spacing_cells=woody_cells,
                min_spacing_m=_MIN_TREE_SPACING_M, trees_by_type=trees_by_type, urban_mode=True,
                # Nearest-cell heights alone can leave a floating root flare on coarse downslopes.
                ground_z=ctx._sample_min_elev(x, y) if ctx.elevations is not None else None,
            )
            placed += 1
            ctx.stats.urban_trees_placed += 1
            break
    return placed


def street_tree_instances(
    build: Any, roads: Sequence[Any], buildings: Sequence[BuildingFootprint], *,
    existing_xy: Iterable[tuple[float, float]] = (),
    urban_hardscape_geoms: Sequence[Any] | None = None,
    crosswalks: Sequence[tuple[float, float]] | None = None,
    exclusion_polygons: Sequence[Any] | None = None,
    railways: Sequence[Any] | None = None,
    water: Sequence[Any] | None = None,
    budget: int = 480,
) -> list[dict[str, Any]]:
    """Generate only new native forest instances for an incremental street-detail refresh."""
    sites = list(_street_tree_sites(roads, buildings))
    if not sites or budget <= 0:
        return []
    # The exact validator uses the raster shape, not its values. Avoid a second full-size
    # terrain mask, and process only objects within reach of a planting station.
    sz, ox, oy, cell = _resolve_grid_params(build)
    mask = np.broadcast_to(False, (sz, sz))
    stations = STRtree([Point(station[0]) for station in sites])

    def nearby(geom: Any) -> bool:
        return len(stations.query(geom, predicate="dwithin", distance=40.0)) > 0

    ctx = _KeepoutContext(
        build, mask, ox, oy, cell,
        roads=[r for r in roads if len(r.points) >= 2 and nearby(LineString(r.points))],
        buildings=[fp for fp in buildings if nearby(Polygon(fp.ring))],
        railways=railways, water=water, crosswalks=crosswalks,
        urban_hardscape_geoms=urban_hardscape_geoms, exclusion_polygons=exclusion_polygons,
        stats=VegetationExportStats(),
    )
    cells: dict[tuple[int, int], list[tuple[float, float]]] = {}
    step = _MIN_TREE_SPACING_M
    buckets = {(math.floor(x / 16), math.floor(y / 16)) for station in sites for x, y in station}
    vicinity = {(i + di, j + dj) for i, j in buckets for di in (-1, 0, 1) for dj in (-1, 0, 1)}
    for x, y in existing_xy:
        if (math.floor(x / 16), math.floor(y / 16)) in vicinity:
            cells.setdefault((math.floor(x / step), math.floor(y / step)), []).append((x, y))
    trees: dict[str, list[dict[str, Any]]] = {"tree_aspen_large_a": [], "tree_beech_small_b": []}
    _plant_street_rows(sites, ctx, cells, trees, budget)
    return [tree for items in trees.values() for tree in items]


def _place_urban_boulevard_and_courtyard_trees(
    roads: Sequence[Any] | None,
    buildings: Sequence[BuildingFootprint] | None,
    *,
    budget: int,
    active_species: dict[str, dict[str, Any]],
    keepout_ctx: _KeepoutContext,
    elevations: Any,
    g_sz: int,
    g_ox: float,
    g_oy: float,
    g_cell: float,
    woody_cells: dict[tuple[int, int], list[tuple[float, float]]],
    trees_by_type: dict[str, list[dict[str, Any]]],
    visited_roads: set[int] | None = None,
    visited_courtyards: set[int] | None = None,
    urban_core_grid: dict[tuple[int, int], int] | None = None,
) -> int:
    """Layer 3 & 4a: Rhythmic two-sided street avenues, verge shrubs & dense 10-22 stem courtyards."""
    if budget <= 0:
        return 0

    placed = 0
    bld_tree, bld_arr = _build_building_centroid_tree(buildings)

    # Pre-collect eligible urban roads (Layer 3) & courtyard buildings (Layer 4a), sorted
    # by gross-floor-area urban core score so downtown avenues & courtyards fill first.
    ave_keys, ave_weights = _select_urban_tree_mix(None, active_species)
    shrub_keys, shrub_weights = _normalize_distribution(URBAN_SHRUB_SPECIES_DISTRIBUTION, active_species)
    urban_roads: list[tuple[int, int, int, LineString, float, int]] = []
    if roads and ave_keys and bld_tree is not None and bld_arr is not None:
        for idx, road in enumerate(roads):
            if visited_roads is not None and idx in visited_roads:
                continue
            if getattr(road, "tunnel", False) or getattr(road, "bridge", False):
                continue
            pts = getattr(road, "points", None)
            if pts is None and isinstance(road, (list, tuple)):
                pts = road
            if pts is None or len(pts) < 2:
                continue
            line = LineString([(float(p[0]), float(p[1])) for p in pts])
            if line.is_empty or line.length < 16.0:
                continue
            width_m = float(getattr(road, "width_m", 6.0) or 6.0)
            half_w = float(getattr(road, "half_width_m", None) or (width_m * 0.5))
            hw = str(getattr(road, "highway", "") or "").strip().lower()
            if hw in _LOW_PRIORITY_HIGHWAY_CLASSES or hw in {"service", "motorway", "motorway_link"}:
                continue
            nearby_blds = len(bld_tree.query(line, predicate="dwithin", distance=90.0))
            if nearby_blds >= 2 or (hw in {"residential", "living_street"} and nearby_blds >= 1):
                osm_id = abs(int(getattr(road, "osm_id", idx) or idx))
                mid = line.interpolate(line.length * 0.5)
                score = _urban_core_score(float(mid.x), float(mid.y), urban_core_grid)
                urban_roads.append((score, nearby_blds, osm_id, line, half_w, idx))
        urban_roads.sort(key=lambda item: (-item[0], -item[1], item[2], item[5]))

    c_keys, c_weights = _normalize_distribution(COURTYARD_SPECIES_DISTRIBUTION, active_species)
    courtyard_blds: list[tuple[int, float, int, int, Polygon]] = []
    if buildings and c_keys:
        for idx, bld in enumerate(buildings):
            if visited_courtyards is not None and idx in visited_courtyards:
                continue
            ring = getattr(bld, "ring", None)
            if ring is None and isinstance(bld, np.ndarray):
                ring = bld
            if ring is None or len(ring) < 3:
                continue
            poly = Polygon(ring)
            if not poly.is_valid:
                poly = make_valid(poly)
            if poly.is_empty:
                continue
            area_m2 = float(getattr(bld, "area_m2", 0.0) or poly.area)
            levels = getattr(bld, "levels", None)
            klass = str(getattr(bld, "klass", "") or "").strip().lower()
            is_courtyard = (
                area_m2 >= 280.0
                or (levels is not None and float(levels) >= 3.0)
                or klass in _COURTYARD_BUILDING_CLASSES
            )
            if not is_courtyard:
                continue
            osm_id = abs(int(getattr(bld, "osm_id", idx) or idx))
            cx = float(poly.centroid.x)
            cy = float(poly.centroid.y)
            score = _urban_core_score(cx, cy, urban_core_grid)
            courtyard_blds.append((score, area_m2, osm_id, idx, poly))
        courtyard_blds.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))

    ave_spacing_sq = 5.0 * 5.0
    bush_spacing_sq = _MIN_TREE_SPACING_M * _MIN_TREE_SPACING_M

    def _run_boulevard_roads(road_cap: int, *, record_budget_skip: bool) -> None:
        nonlocal placed
        if not urban_roads or placed >= road_cap:
            return
        for _score, _nb, osm_id, line, half_w, idx in urban_roads:
            if visited_roads is not None and idx in visited_roads:
                continue
            if placed >= road_cap:
                if record_budget_skip:
                    keepout_ctx.stats.skipped_budget += 1
                break
            rng = np.random.Generator(np.random.PCG64(osm_id ^ 0xA11E ^ idx))
            total_len = float(line.length)
            road_completed = True

            for side_idx, sign in enumerate((1.0, -1.0)):
                if placed >= road_cap:
                    if record_budget_skip:
                        keepout_ctx.stats.skipped_budget += 1
                    road_completed = False
                    break
                s = float(rng.uniform(4.5, 11.5)) + (2.5 if side_idx == 1 else 0.0)
                st_count = 0
                run_species = str(rng.choice(ave_keys, p=ave_weights))

                while s < total_len - 4.0:
                    if placed >= road_cap:
                        if record_budget_skip:
                            keepout_ctx.stats.skipped_budget += 1
                        road_completed = False
                        break

                    p0 = line.interpolate(max(0.0, s - 1.0))
                    p1 = line.interpolate(min(total_len, s + 1.0))
                    dx = float(p1.x - p0.x)
                    dy = float(p1.y - p0.y)
                    seg_len = math.hypot(dx, dy)
                    if seg_len > 1e-6:
                        nx = -dy / seg_len
                        ny = dx / seg_len
                        mid = line.interpolate(s)

                        # Try verge offsets outward so trees land cleanly behind sidewalks (>=0.9m clear)
                        placed_here = False
                        for base_off in (2.9, 4.2, 5.8):
                            offset = half_w + base_off + float(rng.uniform(-0.25, 0.35))
                            px = float(mid.x) + sign * nx * offset
                            py = float(mid.y) + sign * ny * offset
                            if keepout_ctx.check_point(
                                px,
                                py,
                                road_margin_m=_BOULEVARD_CURB_CLEARANCE_M,
                                bld_margin_m=_URBAN_TREE_BLD_MARGIN_M,
                                woody_cells=woody_cells,
                                min_spacing_sq=ave_spacing_sq,
                                urban_exact_mode=True,
                            ):
                                sp_key = (
                                    run_species
                                    if float(rng.random()) < 0.65
                                    else str(rng.choice(ave_keys, p=ave_weights))
                                )
                                _emit_tree_instance(
                                    px,
                                    py,
                                    sp_key,
                                    rng,
                                    elevations=elevations,
                                    g_sz=g_sz,
                                    g_ox=g_ox,
                                    g_oy=g_oy,
                                    g_cell=g_cell,
                                    scale_range=(0.76, 1.08),
                                    spacing_cells=woody_cells,
                                    min_spacing_m=_MIN_TREE_SPACING_M,
                                    trees_by_type=trees_by_type,
                                    urban_mode=True,
                                )
                                placed += 1
                                keepout_ctx.stats.urban_trees_placed += 1
                                placed_here = True
                                break

                        # Verge-to-courtyard low shrub/hedge accent clusters (strictly clear of hardscape & narrow medians)
                        if shrub_keys and placed < road_cap and float(rng.random()) < (0.26 if placed_here else 0.22):
                            s_sh = min(total_len - 3.5, s + float(rng.uniform(3.5, 6.5)))
                            m_sh = line.interpolate(s_sh)
                            for sh_base in (1.85, 2.55, 3.8, 5.4):
                                sh_off = half_w + sh_base + float(rng.uniform(-0.18, 0.28))
                                sx = float(m_sh.x) + sign * nx * sh_off
                                sy = float(m_sh.y) + sign * ny * sh_off
                                if keepout_ctx.check_point(
                                    sx,
                                    sy,
                                    road_margin_m=_COURTYARD_BUSH_CURB_CLEARANCE_M,
                                    bld_margin_m=_URBAN_BUSH_BLD_MARGIN_M,
                                    woody_cells=woody_cells,
                                    min_spacing_sq=bush_spacing_sq,
                                    urban_exact_mode=True,
                                ):
                                    sh_key = str(rng.choice(shrub_keys, p=shrub_weights))
                                    _emit_tree_instance(
                                        sx,
                                        sy,
                                        sh_key,
                                        rng,
                                        elevations=elevations,
                                        g_sz=g_sz,
                                        g_ox=g_ox,
                                        g_oy=g_oy,
                                        g_cell=g_cell,
                                        scale_range=(0.78, 1.16),
                                        spacing_cells=woody_cells,
                                        min_spacing_m=_MIN_TREE_SPACING_M,
                                        trees_by_type=trees_by_type,
                                    )
                                    placed += 1
                                    keepout_ctx.stats.urban_trees_placed += 1
                                    break

                    st_count += 1
                    s += float(rng.uniform(11.0, 16.0))
                    if st_count % int(rng.integers(5, 9)) == 0:
                        run_species = str(rng.choice(ave_keys, p=ave_weights))
                        s += float(rng.uniform(5.0, 10.0))

            if visited_roads is not None and road_completed:
                visited_roads.add(idx)

    # Split budget ~55% boulevards / ~45% courtyards when both exist so boulevards across a
    # 32.8 km map cannot starve downtown courtyards, then spill any unused courtyard budget back.
    if urban_roads and courtyard_blds:
        road_pass1_cap = min(budget, max(1, round(budget * 0.55)))
        _run_boulevard_roads(road_pass1_cap, record_budget_skip=False)
    elif urban_roads:
        _run_boulevard_roads(budget, record_budget_skip=True)

    # Layer 4a: Dense 10-22 stem courtyard & pocket-park tree + shrub clusters around apartments/civic
    if courtyard_blds and placed < budget:

        tree_court_spacing_sq = 3.6 * 3.6
        bush_court_spacing_sq = _MIN_TREE_SPACING_M * _MIN_TREE_SPACING_M
        edge_b_keys, edge_b_weights = _normalize_distribution(
            COURTYARD_EDGE_BUSH_DISTRIBUTION, active_species
        )

        for _score, _area_m2, osm_id, idx, poly in courtyard_blds:
            if placed >= budget:
                keepout_ctx.stats.skipped_budget += 1
                break

            rng = np.random.Generator(np.random.PCG64(osm_id ^ 0xC047))
            n_target = min(int(rng.integers(10, 23)), budget - placed)
            local_placed = 0

            # Sub-pass 1: Framing courtyard edge bushes (beech/oak bushes at wall_dist >= 2.2m, curb >= 1.6m)
            if edge_b_keys and placed < budget:
                n_edge = min(int(rng.integers(3, 7)), max(1, n_target // 3), budget - placed)
                edge_placed = 0
                for _ in range(n_edge * 8):
                    if edge_placed >= n_edge or local_placed >= n_target or placed >= budget:
                        break
                    sample_e = _sample_point_outside_building(poly, rng, 2.2, 9.5)
                    if sample_e is None:
                        continue
                    ex, ey = sample_e
                    w_dist = float(poly.distance(Point(ex, ey)))
                    if w_dist < 2.2 or w_dist > 9.5:
                        continue
                    if not keepout_ctx.check_point(
                        ex,
                        ey,
                        road_margin_m=_COURTYARD_BUSH_CURB_CLEARANCE_M,
                        bld_margin_m=_URBAN_BUSH_BLD_MARGIN_M,
                        woody_cells=woody_cells,
                        min_spacing_sq=bush_court_spacing_sq,
                        urban_exact_mode=True,
                    ):
                        continue
                    eb_key = str(rng.choice(edge_b_keys, p=edge_b_weights))
                    _emit_tree_instance(
                        ex,
                        ey,
                        eb_key,
                        rng,
                        elevations=elevations,
                        g_sz=g_sz,
                        g_ox=g_ox,
                        g_oy=g_oy,
                        g_cell=g_cell,
                        scale_range=(0.80, 1.20),
                        spacing_cells=woody_cells,
                        min_spacing_m=_MIN_TREE_SPACING_M,
                        trees_by_type=trees_by_type,
                    )
                    edge_placed += 1
                    local_placed += 1
                    placed += 1
                    keepout_ctx.stats.urban_trees_placed += 1

            max_tries = max(1, (n_target - local_placed)) * 7
            for _ in range(max_tries):
                if local_placed >= n_target or placed >= budget:
                    break
                sp_key = str(rng.choice(c_keys, p=c_weights))
                is_bush = _is_bush_species(sp_key)
                min_wall = 2.2 if is_bush else 3.5
                sample = _sample_point_outside_building(poly, rng, min_wall, 28.0)
                if sample is None:
                    continue
                px, py = sample
                wall_dist = float(poly.distance(Point(px, py)))
                if wall_dist < min_wall or wall_dist > 28.0:
                    continue
                if not keepout_ctx.check_point(
                    px,
                    py,
                    road_margin_m=(_COURTYARD_BUSH_CURB_CLEARANCE_M if is_bush else _BOULEVARD_CURB_CLEARANCE_M),
                    bld_margin_m=(_URBAN_BUSH_BLD_MARGIN_M if is_bush else _URBAN_TREE_BLD_MARGIN_M),
                    woody_cells=woody_cells,
                    min_spacing_sq=(bush_court_spacing_sq if is_bush else tree_court_spacing_sq),
                    urban_exact_mode=True,
                ):
                    continue
                _emit_tree_instance(
                    px,
                    py,
                    sp_key,
                    rng,
                    elevations=elevations,
                    g_sz=g_sz,
                    g_ox=g_ox,
                    g_oy=g_oy,
                    g_cell=g_cell,
                    scale_range=((0.78, 1.18) if is_bush else (0.76, 1.08)),
                    spacing_cells=woody_cells,
                    min_spacing_m=_MIN_TREE_SPACING_M,
                    trees_by_type=trees_by_type,
                    urban_mode=not is_bush,
                )
                local_placed += 1
                placed += 1
                keepout_ctx.stats.urban_trees_placed += 1

                # Pair courtyard shrubs occasionally into lush eye-level hedge clusters
                if is_bush and local_placed < n_target and placed < budget and float(rng.random()) < 0.35:
                    ang2 = float(rng.uniform(0.0, 2.0 * math.pi))
                    d2 = float(rng.uniform(2.6, 4.0))
                    bx = px + d2 * math.cos(ang2)
                    by = py + d2 * math.sin(ang2)
                    if keepout_ctx.check_point(
                        bx,
                        by,
                        road_margin_m=_COURTYARD_BUSH_CURB_CLEARANCE_M,
                        bld_margin_m=_URBAN_BUSH_BLD_MARGIN_M,
                        woody_cells=woody_cells,
                        min_spacing_sq=bush_court_spacing_sq,
                        urban_exact_mode=True,
                    ):
                        sh_key = (
                            str(rng.choice(shrub_keys, p=shrub_weights))
                            if shrub_keys
                            else sp_key
                        )
                        _emit_tree_instance(
                            bx,
                            by,
                            sh_key,
                            rng,
                            elevations=elevations,
                            g_sz=g_sz,
                            g_ox=g_ox,
                            g_oy=g_oy,
                            g_cell=g_cell,
                            scale_range=(0.76, 1.16),
                            spacing_cells=woody_cells,
                            min_spacing_m=_MIN_TREE_SPACING_M,
                            trees_by_type=trees_by_type,
                        )
                        local_placed += 1
                        placed += 1
                        keepout_ctx.stats.urban_trees_placed += 1

            if visited_courtyards is not None and local_placed >= n_target:
                visited_courtyards.add(idx)

    # Leftover spillover back to unvisited boulevard roads if courtyards left unused budget
    if urban_roads and placed < budget:
        _run_boulevard_roads(budget, record_budget_skip=True)

    return placed


def _place_urban_sightline_infill(
    buildings: Sequence[BuildingFootprint] | None,
    *,
    budget: int,
    active_species: dict[str, dict[str, Any]],
    keepout_ctx: _KeepoutContext,
    elevations: Any,
    g_sz: int,
    g_ox: float,
    g_oy: float,
    g_cell: float,
    woody_cells: dict[tuple[int, int], list[tuple[float, float]]],
    trees_by_type: dict[str, list[dict[str, Any]]],
    excl_poly_tree: STRtree | None = None,
    visited_infill_cells: set[tuple[int, int]] | None = None,
    urban_core_grid: dict[tuple[int, int], int] | None = None,
) -> int:
    """Layer 4c: Natural groves & shrub clusters across open urban blocks (35-55 stems/ha)."""
    if not buildings or budget <= 0:
        return 0

    tree_dist = [(k, w) for k, w in COURTYARD_SPECIES_DISTRIBUTION if not _is_bush_species(k)]
    t_keys, t_weights = _normalize_distribution(tree_dist, active_species)
    s_keys, s_weights = _normalize_distribution(URBAN_SHRUB_SPECIES_DISTRIBUTION, active_species)
    if not t_keys and not s_keys:
        return 0

    cell_m = _URBAN_INFILL_CELL_M
    bld_cell_counts: dict[tuple[int, int], int] = {}
    for bld in buildings:
        ring = getattr(bld, "ring", None)
        if ring is None and isinstance(bld, np.ndarray):
            ring = bld
        if ring is None or len(ring) < 3:
            continue
        arr = np.asarray(ring, dtype=np.float64)
        cx = float(arr[:, 0].mean())
        cy = float(arr[:, 1].mean())
        key = (math.floor(cx / cell_m), math.floor(cy / cell_m))
        bld_cell_counts[key] = bld_cell_counts.get(key, 0) + 1

    if not bld_cell_counts:
        return 0

    # Include:
    # 1. Direct building blocks (cell_tier=2);
    # 2. Immediate urban gaps with >= 2 built 3x3 (+/-100m) neighbors (cell_tier=1);
    # 3. Interior vacant/commercial/untagged urban gaps inside the building bounding envelope
    #    with >= 4 built 5x5 (+/-200m) neighbors spanning >= 2 quadrants (cell_tier=0, ~22-34/ha).
    neighbor_hits: dict[tuple[int, int], int] = {}
    wide_hits: dict[tuple[int, int], int] = {}
    wide_quads: dict[tuple[int, int], int] = {}
    min_gx = min(k[0] for k in bld_cell_counts)
    max_gx = max(k[0] for k in bld_cell_counts)
    min_gy = min(k[1] for k in bld_cell_counts)
    max_gy = max(k[1] for k in bld_cell_counts)

    for gx, gy in bld_cell_counts:
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                if dx == 0 and dy == 0:
                    continue
                nk = (gx + dx, gy + dy)
                if abs(dx) <= 1 and abs(dy) <= 1:
                    neighbor_hits[nk] = neighbor_hits.get(nk, 0) + 1
                wide_hits[nk] = wide_hits.get(nk, 0) + 1
                # Relative direction from nk -> built cell (gx, gy) is (-dx, -dy)
                q_bit = (1 if dx > 0 else (2 if dx < 0 else 0)) | (4 if dy > 0 else (8 if dy < 0 else 0))
                wide_quads[nk] = wide_quads.get(nk, 0) | q_bit

    # Tuple: (score, cell_tier, b_cnt, gx, gy)
    candidate_cells: list[tuple[int, int, int, int, int]] = []
    seen_cand: set[tuple[int, int]] = set()
    for key, b_cnt in bld_cell_counts.items():
        if visited_infill_cells is not None and key in visited_infill_cells:
            continue
        seen_cand.add(key)
        cx = (key[0] + 0.5) * cell_m
        cy = (key[1] + 0.5) * cell_m
        if not keepout_ctx.is_in_bounds(cx, cy):
            continue
        score = _urban_core_score(cx, cy, urban_core_grid)
        candidate_cells.append((score, 2, b_cnt, key[0], key[1]))

    for key, n_cnt in neighbor_hits.items():
        if n_cnt < 2 or key in seen_cand:
            continue
        if visited_infill_cells is not None and key in visited_infill_cells:
            continue
        seen_cand.add(key)
        cx = (key[0] + 0.5) * cell_m
        cy = (key[1] + 0.5) * cell_m
        if not keepout_ctx.is_in_bounds(cx, cy):
            continue
        score = _urban_core_score(cx, cy, urban_core_grid)
        candidate_cells.append((score, 1, 0, key[0], key[1]))

    for key, w_cnt in wide_hits.items():
        if w_cnt < 4 or key in seen_cand:
            continue
        if not (min_gx <= key[0] <= max_gx and min_gy <= key[1] <= max_gy):
            continue
        # Require buildings on at least 2 distinct cardinal sides (interior urban gap, never rural edge)
        if bin(wide_quads.get(key, 0)).count("1") < 2:
            continue
        if visited_infill_cells is not None and key in visited_infill_cells:
            continue
        seen_cand.add(key)
        cx = (key[0] + 0.5) * cell_m
        cy = (key[1] + 0.5) * cell_m
        if not keepout_ctx.is_in_bounds(cx, cy):
            continue
        score = _urban_core_score(cx, cy, urban_core_grid)
        candidate_cells.append((score, 0, 0, key[0], key[1]))

    if not candidate_cells:
        return 0

    # Count already placed woody stems per 100m (1 ha) cell and per 50m sub-quadrant in O(N)
    half_cell = cell_m * 0.5
    existing_per_ha: dict[tuple[int, int], int] = {}
    existing_per_quad: dict[tuple[int, int], int] = {}
    for pts_list in woody_cells.values():
        for px, py in pts_list:
            hk = (math.floor(px / cell_m), math.floor(py / cell_m))
            existing_per_ha[hk] = existing_per_ha.get(hk, 0) + 1
            qk = (math.floor(px / half_cell), math.floor(py / half_cell))
            existing_per_quad[qk] = existing_per_quad.get(qk, 0) + 1

    candidate_cells.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3], item[4]))

    placed = 0
    tree_sp_sq = 3.8 * 3.8
    bush_sp_sq = _MIN_TREE_SPACING_M * _MIN_TREE_SPACING_M

    for score, cell_tier, b_cnt, gx, gy in candidate_cells:
        if placed >= budget:
            keepout_ctx.stats.skipped_budget += 1
            break

        seed = ((gx * 73856093) ^ (gy * 19349663) ^ 0x4C1F) & 0xFFFFFFFF
        rng = np.random.Generator(np.random.PCG64(seed))
        if cell_tier == 0:
            lo, hi = _URBAN_INFILL_GAP_TARGET_RANGE
        elif score >= 12 or b_cnt >= 3:
            lo, hi = _URBAN_INFILL_CORE_TARGET_RANGE
        else:
            lo, hi = _URBAN_INFILL_BLOCK_TARGET_RANGE
        target_stems = int(rng.integers(lo, hi))
        already = existing_per_ha.get((gx, gy), 0)
        deficit = min(max(0, target_stems - already), budget - placed)
        if deficit <= 0:
            if visited_infill_cells is not None:
                visited_infill_cells.add((gx, gy))
            continue

        x0 = gx * cell_m
        y0 = gy * cell_m
        q_base_x = gx * 2
        q_base_y = gy * 2
        cell_placed = 0
        max_anchors = max(deficit * 3, 20)

        for anchor_i in range(max_anchors):
            if cell_placed >= deficit or placed >= budget:
                break
            # Bias anchors toward the sparsest 50m sub-quadrants so bare courtyard/lot halves fill cleanly
            if anchor_i < max_anchors // 2:
                quad_opts = [
                    (existing_per_quad.get((q_base_x + qx, q_base_y + qy), 0), qx, qy)
                    for qx in (0, 1)
                    for qy in (0, 1)
                ]
                quad_opts.sort(key=lambda item: (item[0], (item[1] + item[2] + anchor_i) & 1))
                _, pick_qx, pick_qy = quad_opts[0]
                ax = x0 + pick_qx * half_cell + float(rng.uniform(2.0, half_cell - 2.0))
                ay = y0 + pick_qy * half_cell + float(rng.uniform(2.0, half_cell - 2.0))
            else:
                ax = x0 + float(rng.uniform(2.0, cell_m - 2.0))
                ay = y0 + float(rng.uniform(2.0, cell_m - 2.0))
            if excl_poly_tree is not None and len(excl_poly_tree.query(Point(ax, ay), predicate="intersects")) > 0:
                continue

            # Place a natural grove cluster (1-3 broad trees + 1-3 eye-level shrubs) around anchor
            n_trees = int(rng.integers(1, 4)) if t_keys else 0
            n_bushes = int(rng.integers(1, 4)) if s_keys else 0
            grove_members: list[tuple[bool, float]] = [(False, 0.0)] * n_trees + [(True, 0.0)] * n_bushes
            for idx_m, (is_bush, _) in enumerate(grove_members):
                if cell_placed >= deficit or placed >= budget:
                    break
                if idx_m == 0:
                    px, py = ax, ay
                else:
                    r_max = 8.0 if is_bush else 10.5
                    ang = float(rng.uniform(0.0, 2.0 * math.pi))
                    rad = float(rng.uniform(2.6, r_max))
                    px = ax + rad * math.cos(ang)
                    py = ay + rad * math.sin(ang)
                    if not (x0 <= px < x0 + cell_m and y0 <= py < y0 + cell_m):
                        continue
                    if excl_poly_tree is not None and len(excl_poly_tree.query(Point(px, py), predicate="intersects")) > 0:
                        continue

                if not keepout_ctx.check_point(
                    px,
                    py,
                    road_margin_m=(_COURTYARD_BUSH_CURB_CLEARANCE_M if is_bush else _BOULEVARD_CURB_CLEARANCE_M),
                    bld_margin_m=(_URBAN_BUSH_BLD_MARGIN_M if is_bush else _URBAN_TREE_BLD_MARGIN_M),
                    woody_cells=woody_cells,
                    min_spacing_sq=(bush_sp_sq if is_bush else tree_sp_sq),
                    urban_exact_mode=True,
                ):
                    continue

                if is_bush:
                    sp_key = str(rng.choice(s_keys, p=s_weights))
                    sc_range = (0.78, 1.18)
                else:
                    sp_key = str(rng.choice(t_keys, p=t_weights))
                    sc_range = (0.76, 1.08)

                _emit_tree_instance(
                    px,
                    py,
                    sp_key,
                    rng,
                    elevations=elevations,
                    g_sz=g_sz,
                    g_ox=g_ox,
                    g_oy=g_oy,
                    g_cell=g_cell,
                    scale_range=sc_range,
                    spacing_cells=woody_cells,
                    min_spacing_m=_MIN_TREE_SPACING_M,
                    trees_by_type=trees_by_type,
                    urban_mode=not is_bush,
                )
                cell_placed += 1
                placed += 1
                existing_per_ha[(gx, gy)] = existing_per_ha.get((gx, gy), 0) + 1
                qk_p = (math.floor(px / half_cell), math.floor(py / half_cell))
                existing_per_quad[qk_p] = existing_per_quad.get(qk_p, 0) + 1
                keepout_ctx.stats.urban_infill_trees_placed += 1
                keepout_ctx.stats.urban_trees_placed += 1

        if visited_infill_cells is not None and (cell_placed >= deficit or placed < budget):
            visited_infill_cells.add((gx, gy))

    return placed


def _place_highway_shelterbelts(
    roads: Sequence[Any] | None,
    railways: Sequence[Any] | None,
    buildings: Sequence[BuildingFootprint] | None,
    *,
    budget: int,
    active_species: dict[str, dict[str, Any]],
    keepout_ctx: _KeepoutContext,
    elevations: Any,
    g_sz: int,
    g_ox: float,
    g_oy: float,
    g_cell: float,
    woody_cells: dict[tuple[int, int], list[tuple[float, float]]],
    trees_by_type: dict[str, list[dict[str, Any]]],
    excl_poly_tree: STRtree | None = None,
    visited_corridors: set[tuple[str, int]] | None = None,
) -> int:
    """Layer 4d: Authentic Russian multi-row highway/railway shelterbelts (лесополосы).

    Plants natural multi-row strips of birch, oak, beech, pine + roadside shrubs at
    9..26 m from carriageway edge along non-urban trunk/primary/secondary highways
    and railways, with organic 80-160 m scenic clearings every 250-450 m.
    """
    if budget <= 0:
        return 0

    c_keys, c_weights = _normalize_distribution(SHELTERBELT_CANOPY_SPECIES_DISTRIBUTION, active_species)
    s_keys, s_weights = _normalize_distribution(SHELTERBELT_SHRUB_SPECIES_DISTRIBUTION, active_species)
    if not c_keys and not s_keys:
        return 0

    bld_tree = keepout_ctx.bld_tree
    if bld_tree is None and buildings:
        bld_tree, _ = _build_building_centroid_tree(buildings)

    hw_prio = {"trunk": 0, "primary": 1, "secondary": 2}
    corridors: list[tuple[int, float, int, str, int, LineString, float]] = []

    if roads:
        for idx, road in enumerate(roads):
            if visited_corridors is not None and ("road", idx) in visited_corridors:
                continue
            if getattr(road, "tunnel", False) or getattr(road, "bridge", False):
                continue
            hw = str(getattr(road, "highway", "") or "").strip().lower()
            if hw not in _SHELTERBELT_ROAD_CLASSES:
                continue
            pts = getattr(road, "points", None)
            if pts is None and isinstance(road, (list, tuple)):
                pts = road
            if pts is None or len(pts) < 2:
                continue
            line = LineString([(float(p[0]), float(p[1])) for p in pts])
            if line.is_empty or line.length < 40.0:
                continue
            width_m = float(getattr(road, "width_m", 8.0) or 8.0)
            half_w = float(getattr(road, "half_width_m", None) or (width_m * 0.5))
            osm_id = abs(int(getattr(road, "osm_id", idx) or idx))
            corridors.append((hw_prio[hw], -float(line.length), osm_id, "road", idx, line, half_w))

    if railways:
        for idx, rail in enumerate(railways):
            if visited_corridors is not None and ("rail", idx) in visited_corridors:
                continue
            pts = getattr(rail, "points", None)
            if pts is None and isinstance(rail, (list, tuple)):
                pts = rail
            if pts is None or len(pts) < 2:
                continue
            line = LineString([(float(p[0]), float(p[1])) for p in pts])
            if line.is_empty or line.length < 40.0:
                continue
            osm_id = abs(int(getattr(rail, "osm_id", idx) or idx))
            corridors.append((3, -float(line.length), osm_id, "rail", idx, line, 3.0))

    if not corridors:
        return 0

    corridors.sort(key=lambda item: (item[0], item[1], item[2], item[4]))

    placed = 0
    canopy_sp_sq = 3.2 * 3.2
    shrub_sp_sq = _MIN_TREE_SPACING_M * _MIN_TREE_SPACING_M

    for _prio, _neg_len, osm_id, kind_tag, idx, line, half_w in corridors:
        if placed >= budget:
            keepout_ctx.stats.skipped_budget += 1
            break
        rng = np.random.Generator(np.random.PCG64(osm_id ^ 0x5E17 ^ idx))
        total_len = float(line.length)
        completed = True

        for side_idx, sign in enumerate((1.0, -1.0)):
            if placed >= budget:
                keepout_ctx.stats.skipped_budget += 1
                completed = False
                break

            # Organic alternating belt runs (250..450 m) and scenic clearings (80..160 m)
            s_run = float(rng.uniform(8.0, 20.0)) + (float(rng.uniform(35.0, 110.0)) if side_idx == 1 and total_len > 280.0 else 0.0)
            while s_run < total_len - 12.0:
                if placed >= budget:
                    keepout_ctx.stats.skipped_budget += 1
                    completed = False
                    break

                run_len = float(rng.uniform(250.0, 450.0))
                run_end = min(total_len - 8.0, s_run + run_len)
                s = s_run
                while s < run_end:
                    if placed >= budget:
                        keepout_ctx.stats.skipped_budget += 1
                        completed = False
                        break

                    mid = line.interpolate(s)
                    mx, my = float(mid.x), float(mid.y)
                    # Only plant shelterbelts on rural stretches (>=65m from buildings)
                    if bld_tree is not None and len(bld_tree.query(Point(mx, my), predicate="dwithin", distance=65.0)) > 0:
                        s += 14.0
                        continue

                    p0 = line.interpolate(max(0.0, s - 1.5))
                    p1 = line.interpolate(min(total_len, s + 1.5))
                    dx = float(p1.x - p0.x)
                    dy = float(p1.y - p0.y)
                    seg_len = math.hypot(dx, dy)
                    if seg_len > 1e-6:
                        nx = -dy / seg_len
                        ny = dx / seg_len
                        in_taper = (s - s_run < 18.0) or (run_end - s < 18.0)
                        edge_tip = (s - s_run < 8.0) or (run_end - s < 8.0)

                        # Multi-row strip at 9..26 m from carriageway edge:
                        # Row 0 (9..13.5 m): roadside shrubs & saplings
                        # Row 1 (13.5..19.5 m): primary birch/oak/beech/pine canopy
                        # Row 2 (19.5..26.0 m): deeper canopy + understory backing
                        row_specs: list[tuple[float, float, float, bool]] = [
                            (9.2, 13.5, 0.78 if in_taper else 0.62, True),
                        ]
                        if not edge_tip:
                            row_specs.append((13.5, 19.5, 0.55 if in_taper else 0.86, False))
                        if not in_taper:
                            row_specs.append((19.5, 26.0, 0.74, float(rng.random()) < 0.22))

                        for d_lo, d_hi, prob, use_shrub in row_specs:
                            if placed >= budget:
                                break
                            if float(rng.random()) > prob:
                                continue
                            off_m = half_w + float(rng.uniform(d_lo, d_hi))
                            along_j = float(rng.uniform(-2.2, 2.2))
                            tx, ty = dx / seg_len, dy / seg_len
                            px = mx + sign * nx * off_m + tx * along_j
                            py = my + sign * ny * off_m + ty * along_j
                            if excl_poly_tree is not None and len(excl_poly_tree.query(Point(px, py), predicate="intersects")) > 0:
                                continue
                            if not keepout_ctx.check_point(
                                px,
                                py,
                                road_margin_m=_SHELTERBELT_MIN_ROAD_CLEARANCE_M,
                                bld_margin_m=6.0,
                                woody_cells=woody_cells,
                                min_spacing_sq=(shrub_sp_sq if use_shrub else canopy_sp_sq),
                                check_sightline=True,
                                urban_exact_mode=False,
                            ):
                                continue
                            if use_shrub and s_keys:
                                sp_key = str(rng.choice(s_keys, p=s_weights))
                                sc_range = (0.76, 1.16)
                            elif c_keys:
                                sp_key = str(rng.choice(c_keys, p=c_weights))
                                sc_range = (0.86, 1.30)
                            else:
                                continue
                            _emit_tree_instance(
                                px,
                                py,
                                sp_key,
                                rng,
                                elevations=elevations,
                                g_sz=g_sz,
                                g_ox=g_ox,
                                g_oy=g_oy,
                                g_cell=g_cell,
                                scale_range=sc_range,
                                spacing_cells=woody_cells,
                                min_spacing_m=_MIN_TREE_SPACING_M,
                                trees_by_type=trees_by_type,
                            )
                            placed += 1
                            keepout_ctx.stats.shelterbelt_trees_placed += 1

                    s += float(rng.uniform(7.5, 11.5))

                # Organic scenic clearing of 80..160 m before next shelterbelt run
                clearing_len = float(rng.uniform(80.0, 160.0))
                s_run = run_end + clearing_len

        if visited_corridors is not None and completed:
            visited_corridors.add((kind_tag, idx))

    return placed


def export_vegetation(
    vegetation_areas: Sequence[VegetationArea],
    build: Any,
    *,
    level_id: str,
    level_dir: Path,
    roads: Sequence[Any] | None = None,
    buildings: Sequence[BuildingFootprint] | None = None,
    water: Sequence[Any] | None = None,
    railways: Sequence[Any] | None = None,
    max_trees: int = 45000,
    target_density_trees_per_ha: float = _DEFAULT_CORE_DENSITY_PER_HA,
    min_urban_share: float = _DEFAULT_MIN_URBAN_SHARE,
    tree_points: Sequence[TreePoint] | None = None,
    tree_rows: Sequence[Any] | None = None,
    crosswalks: Sequence[tuple[float, float]] | None = None,
    beamng_dir: str | Path | bool | None = None,
    include_groundcover: bool = True,
    terrain_materials: Sequence[str] | None = None,
    rivers: Sequence[Any] | None = None,
    waterbodies: Sequence[Any] | None = None,
    urban_hardscape_geoms: Sequence[Any] | None = None,
    exclusion_polygons: Sequence[Any] | None = None,
    fences: Sequence[Any] | None = None,
    poles: Sequence[Any] | None = None,
    fence_clearance_m: float = _URBAN_FENCE_CLEARANCE_M,
    pole_clearance_m: float = _URBAN_POLE_CLEARANCE_M,
    exclusion_margin_m: float = _DEFAULT_EXCLUSION_MARGIN_M,
    water_bank_margin_m: float = DEFAULT_WATER_BANK_MARGIN_M,
    flood_margin_m: float = DEFAULT_FLOOD_MARGIN_M,
    include_shelterbelts: bool = True,
    season: str = "summer",
) -> tuple[list[dict[str, Any]], VegetationExportStats]:
    """Generate BeamNG .forest4.json, managedItemData.json, materials, and scene objects.

    Reserves a dedicated urban greenery + roadside shelterbelt share
    (``min_urban_share`` of ``max_trees``) BEFORE rural forest fill, in clear
    ecological priority layers sorted by urban core proximity:
    1. Explicit OSM ``natural=tree`` nodes & ``natural=tree_row`` alleys;
    2. Urban parks, gardens, playgrounds, and town squares;
    3. Continuous two-sided urban street avenues & verge shrubs (>=2.6m/2.05m from curb);
    4a. Multi-story courtyard clusters (10-22 stems) & 4b. private-sector yards;
    4c. Urban open-block / lawn sightline screen groves (35-55 stems/ha);
    4d. Rural highway & railway shelterbelts (лесополосы, 9-26m with 80-160m clearings);
    5. Riparian riverbanks & rural forests/scrub/meadows.

    Enforces strict keepouts against roads (carriageway + shoulders + sidewalks),
    buildings, railways, standing waterbodies (``outer_ring`` + dry ``inner_rings``),
    flooded/sagging shoreline banks (``z <= local_water_z + flood_margin_m``),
    urban hardscape, and custom ``exclusion_polygons`` (AZS sites, playgrounds,
    sports pitches, parking lots, hardscape plazas).
    """
    season_palette = resolve_forest_season_palette(season)
    stats = VegetationExportStats()
    forest_dir = level_dir / "forest"
    art_forest_dir = level_dir / "art" / "forest"
    forest_dir.mkdir(parents=True, exist_ok=True)
    art_forest_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale .forest4.json files from previous builds
    for stale_forest in forest_dir.glob("*.forest4.json"):
        stale_forest.unlink()

    # 1. Link optional stock conifers/ferns (when BeamNG install is available)
    resolved_beamng = discover_beamng_dir(beamng_dir)
    linked_species, linked_files, linked_bytes = prepare_linked_species(
        level_id, level_dir, resolved_beamng
    )
    stats.files_written += linked_files
    stats.bytes_written += linked_bytes

    active_species: dict[str, dict[str, Any]] = dict(SPECIES_DATA)
    active_species.update(linked_species)

    # 2. Write managedItemData.json and main.materials.json
    mid_path = art_forest_dir / "managedItemData.json"
    mid_data = build_managed_item_data_json(linked_species)
    mid_text = json.dumps(mid_data, indent=2, ensure_ascii=False)
    mid_path.write_text(mid_text, encoding="utf-8")
    stats.files_written += 1
    stats.bytes_written += len(mid_text)

    mat_path = art_forest_dir / "main.materials.json"
    mat_data = build_forest_materials_json(season=season_palette.season)
    mat_text = json.dumps(mat_data, indent=2, ensure_ascii=False)
    mat_path.write_text(mat_text, encoding="utf-8")
    stats.files_written += 1
    stats.bytes_written += len(mat_text)

    if water or rivers or waterbodies:
        merged_water: list[Any] = []
        seen_water_ids: set[int] = set()
        for seq in (water, rivers, waterbodies):
            if not seq:
                continue
            for item in seq:
                if item is not None and id(item) not in seen_water_ids:
                    seen_water_ids.add(id(item))
                    merged_water.append(item)
        water = merged_water

    eff_tree_points = (
        list(tree_points)
        if tree_points is not None
        else list(getattr(vegetation_areas, "tree_points", ()))
    )
    eff_tree_rows = (
        list(tree_rows)
        if tree_rows is not None
        else list(getattr(vegetation_areas, "tree_rows", ()))
    )
    eff_crosswalks = (
        list(crosswalks)
        if crosswalks is not None
        else list(getattr(vegetation_areas, "crosswalks", ()))
    )

    # 3. Build keep-out mask, exact keepout context & road proximity structures
    mask, ox, oy, cell = build_keepout_mask(
        build,
        roads=roads,
        buildings=buildings,
        water=water,
        railways=railways,
        urban_hardscape_geoms=urban_hardscape_geoms,
        exclusion_polygons=exclusion_polygons,
        water_bank_margin_m=water_bank_margin_m,
        exclusion_margin_m=exclusion_margin_m,
    )
    n_mask = mask.shape[0]
    elevations = getattr(build, "elevations", None) if build is not None else None
    g_sz, g_ox, g_oy, g_cell = _resolve_grid_params(build)
    keepout_ctx = _KeepoutContext(
        build,
        mask,
        ox,
        oy,
        cell,
        roads=roads,
        buildings=buildings,
        water=water,
        railways=railways,
        crosswalks=eff_crosswalks,
        urban_hardscape_geoms=urban_hardscape_geoms,
        exclusion_polygons=exclusion_polygons,
        fences=fences,
        poles=poles,
        fence_clearance_m=fence_clearance_m,
        pole_clearance_m=pole_clearance_m,
        exclusion_margin_m=exclusion_margin_m,
        water_bank_margin_m=water_bank_margin_m,
        flood_margin_m=flood_margin_m,
        stats=stats,
    )

    # 4. Priority ecological placement: Urban Layers 1-4 (with reserved budget) -> Rural Layer 5
    trees_by_type: dict[str, list[dict[str, Any]]] = {k: [] for k in active_species}
    total_placed = 0
    woody_cells: dict[tuple[int, int], list[tuple[float, float]]] = {}
    fern_cells: dict[tuple[int, int], list[tuple[float, float]]] = {}

    corridor_pts = _collect_corridor_points(roads, railways, water=water, buildings=buildings)
    corridor_tree, corridor_arr = _build_corridor_tree(
        roads, railways, water=water, buildings=buildings
    )
    density_scale = max(0.0, float(target_density_trees_per_ha) / _DEFAULT_CORE_DENSITY_PER_HA)

    terrain_bounds = (
        g_ox,
        g_oy,
        g_ox + g_sz * g_cell,
        g_oy + g_sz * g_cell,
    )

    urban_park_areas: list[VegetationArea] = []
    rural_base_areas: list[VegetationArea] = []
    for area in vegetation_areas:
        if area.kind == "park" or getattr(area, "is_urban_green", False):
            urban_park_areas.append(area)
        else:
            rural_base_areas.append(area)

    all_rural_areas = list(rural_base_areas)
    if water:
        all_rural_areas.extend(
            _build_riparian_woodland_areas(
                water,
                vegetation_areas,
                terrain_bounds,
                water_bank_margin_m=water_bank_margin_m,
            )
        )

    # Urban-core priority grid & exclusion polygons (never double-plant forests or intrude farmland)
    urban_core_grid = _build_urban_core_grid(buildings)
    infill_excl_polys: list[Polygon] = []
    shelter_excl_polys: list[Polygon] = []
    for area in vegetation_areas:
        if area.kind in {"farmland", "forest"}:
            polys_e = _extract_valid_polygons(area)
            infill_excl_polys.extend(polys_e)
            shelter_excl_polys.extend(polys_e)
        elif area.kind == "park":
            shelter_excl_polys.extend(_extract_valid_polygons(area))
    infill_excl_tree = STRtree(infill_excl_polys) if infill_excl_polys else None
    shelter_excl_tree = STRtree(shelter_excl_polys) if shelter_excl_polys else None

    has_shelterbelt_corridors = bool(
        include_shelterbelts
        and (
            bool(railways)
            or (
                roads
                and any(
                    not getattr(r, "tunnel", False)
                    and not getattr(r, "bridge", False)
                    and str(getattr(r, "highway", "") or "").strip().lower() in _SHELTERBELT_ROAD_CLASSES
                    for r in roads
                )
            )
        )
    )

    # Urban + roadside belt budget reservation before rural forest fill
    clamped_share = min(1.0, max(0.0, float(min_urban_share)))
    has_rural_demand = any(a.kind != "farmland" for a in all_rural_areas)
    if has_rural_demand and max_trees > 0 and clamped_share > 0.0:
        reserved_urban_budget = min(max_trees, max(1, round(max_trees * clamped_share)))
    else:
        reserved_urban_budget = max_trees

    shelterbelt_reserve = (
        round(reserved_urban_budget * _SHELTERBELT_RESERVED_FRACTION)
        if (has_shelterbelt_corridors and has_rural_demand and clamped_share > 0.0)
        else 0
    )

    # Layer 1: Explicit OSM natural=tree points & natural=tree_row alleys (highest priority)
    if total_placed < max_trees:
        total_placed += _place_osm_tree_points(
            eff_tree_points,
            budget=max_trees - total_placed,
            active_species=active_species,
            keepout_ctx=keepout_ctx,
            elevations=elevations,
            g_sz=g_sz,
            g_ox=g_ox,
            g_oy=g_oy,
            g_cell=g_cell,
            woody_cells=woody_cells,
            trees_by_type=trees_by_type,
            urban_core_grid=urban_core_grid,
        )
    if total_placed < max_trees:
        total_placed += _place_osm_tree_rows(
            eff_tree_rows,
            budget=max_trees - total_placed,
            active_species=active_species,
            keepout_ctx=keepout_ctx,
            elevations=elevations,
            g_sz=g_sz,
            g_ox=g_ox,
            g_oy=g_oy,
            g_cell=g_cell,
            woody_cells=woody_cells,
            trees_by_type=trees_by_type,
            urban_core_grid=urban_core_grid,
        )

    if total_placed < max_trees:
        total_placed += _plant_street_rows(
            _street_tree_sites(roads, buildings), keepout_ctx, woody_cells,
            trees_by_type, max_trees - total_placed,
        )

    # Layers 2-4 (reserved urban + roadside shelterbelt share before rural forest fill)
    park_remaining_targets: dict[int, int] = {}
    visited_roads: set[int] = set()
    visited_courtyards: set[int] = set()
    visited_yards: set[int] = set()
    visited_infill_cells: set[tuple[int, int]] = set()
    visited_shelterbelts: set[tuple[str, int]] = set()

    def _run_urban_layers(phase_limit: int) -> None:
        nonlocal total_placed
        phase_remaining = max(0, phase_limit - total_placed)
        if phase_remaining <= 0:
            return

        def _do_parks(cap: int) -> None:
            nonlocal total_placed
            if cap > 0 and urban_park_areas and total_placed < phase_limit:
                total_placed += _place_urban_park_areas(
                    urban_park_areas,
                    budget=min(cap, phase_limit - total_placed),
                    active_species=active_species,
                    keepout_ctx=keepout_ctx,
                    density_scale=density_scale,
                    elevations=elevations,
                    g_sz=g_sz,
                    g_ox=g_ox,
                    g_oy=g_oy,
                    g_cell=g_cell,
                    woody_cells=woody_cells,
                    trees_by_type=trees_by_type,
                    remaining_targets=park_remaining_targets,
                    urban_core_grid=urban_core_grid,
                )

        def _do_boulevards_and_courtyards(cap: int) -> None:
            nonlocal total_placed
            if cap > 0 and total_placed < phase_limit:
                total_placed += _place_urban_boulevard_and_courtyard_trees(
                    roads,
                    buildings,
                    budget=min(cap, phase_limit - total_placed),
                    active_species=active_species,
                    keepout_ctx=keepout_ctx,
                    elevations=elevations,
                    g_sz=g_sz,
                    g_ox=g_ox,
                    g_oy=g_oy,
                    g_cell=g_cell,
                    woody_cells=woody_cells,
                    trees_by_type=trees_by_type,
                    visited_roads=visited_roads,
                    visited_courtyards=visited_courtyards,
                    urban_core_grid=urban_core_grid,
                )

        def _do_infill(cap: int) -> None:
            nonlocal total_placed
            if cap > 0 and total_placed < phase_limit:
                total_placed += _place_urban_sightline_infill(
                    buildings,
                    budget=min(cap, phase_limit - total_placed),
                    active_species=active_species,
                    keepout_ctx=keepout_ctx,
                    elevations=elevations,
                    g_sz=g_sz,
                    g_ox=g_ox,
                    g_oy=g_oy,
                    g_cell=g_cell,
                    woody_cells=woody_cells,
                    trees_by_type=trees_by_type,
                    excl_poly_tree=infill_excl_tree,
                    visited_infill_cells=visited_infill_cells,
                    urban_core_grid=urban_core_grid,
                )

        def _do_yards(cap: int) -> None:
            nonlocal total_placed
            if cap > 0 and total_placed < phase_limit:
                total_placed += _place_private_yard_greenery(
                    buildings,
                    budget=min(cap, phase_limit - total_placed),
                    active_species=active_species,
                    keepout_ctx=keepout_ctx,
                    elevations=elevations,
                    g_sz=g_sz,
                    g_ox=g_ox,
                    g_oy=g_oy,
                    g_cell=g_cell,
                    woody_cells=woody_cells,
                    trees_by_type=trees_by_type,
                    visited_buildings=visited_yards,
                    urban_core_grid=urban_core_grid,
                )

        # Pass 1: Proportional sub-budgets (parks 16%, boulevards+courtyards 46%,
        # sightline infill 28%, private yards 10%) so no single layer across a 32.8 km
        # map can starve downtown sightline infill, courtyards, parks, or yards.
        park_cap = max(4, round(phase_remaining * 0.16)) if urban_park_areas else 0
        bc_cap = max(1, round(phase_remaining * 0.46))
        infill_cap = max(1, round(phase_remaining * 0.28))
        yard_cap = max(1, round(phase_remaining * 0.10))
        _do_parks(park_cap)
        _do_boulevards_and_courtyards(bc_cap)
        _do_infill(infill_cap)
        _do_yards(yard_cap)

        # Pass 2: Proportional redistribution of any unused Pass-1 budget + final top-up
        leftover = max(0, phase_limit - total_placed)
        if leftover > 0:
            _do_parks(leftover)
            leftover = max(0, phase_limit - total_placed)
        if leftover > 0:
            _do_boulevards_and_courtyards(max(1, round(leftover * 0.50)))
            _do_infill(max(1, round(leftover * 0.35)))
            _do_yards(max(1, round(leftover * 0.15)))
        if total_placed < phase_limit:
            _do_boulevards_and_courtyards(phase_limit - total_placed)
            _do_infill(phase_limit - total_placed)
            _do_yards(phase_limit - total_placed)

    urban_core_cap = max(total_placed, reserved_urban_budget - shelterbelt_reserve)
    _run_urban_layers(urban_core_cap)

    # Layer 4d: Rural highway & railway shelterbelts (лесополосы)
    if has_shelterbelt_corridors and total_placed < max_trees:
        sb_budget = (
            min(shelterbelt_reserve, max(0, reserved_urban_budget - total_placed))
            if has_rural_demand
            else (max_trees - total_placed)
        )
        if sb_budget > 0:
            total_placed += _place_highway_shelterbelts(
                roads,
                railways,
                buildings,
                budget=sb_budget,
                active_species=active_species,
                keepout_ctx=keepout_ctx,
                elevations=elevations,
                g_sz=g_sz,
                g_ox=g_ox,
                g_oy=g_oy,
                g_cell=g_cell,
                woody_cells=woody_cells,
                trees_by_type=trees_by_type,
                excl_poly_tree=shelter_excl_tree,
                visited_corridors=visited_shelterbelts,
            )

    # Any unused shelterbelt reserve goes straight back into urban greenery before rural fill
    if total_placed < reserved_urban_budget:
        _run_urban_layers(reserved_urban_budget)

    # Layer 5: Riparian riverbanks & rural forests/scrub/meadows
    areas_by_tier: dict[int, list[VegetationArea]] = {}
    for area in all_rural_areas:
        if area.kind == "farmland":
            continue
        tier = _KIND_PRIORITY.get(area.kind, 2)
        areas_by_tier.setdefault(tier, []).append(area)

    def _run_job(job: _PlacementJob, cap: int) -> int:
        if cap <= 0:
            return 0
        if job.is_fern:
            return _populate_polygon(
                job.poly,
                cap,
                job.rng,
                job.species_keys,
                job.species_weights,
                mask=mask,
                ox=ox,
                oy=oy,
                cell=cell,
                elevations=elevations,
                g_sz=g_sz,
                g_ox=g_ox,
                g_oy=g_oy,
                g_cell=g_cell,
                spacing_cells=fern_cells,
                trees_by_type=trees_by_type,
                min_spacing_m=_FERN_SPACING_M,
                avoid_cells=woody_cells,
                avoid_cell_size_m=_MIN_TREE_SPACING_M,
                avoid_radius_m=_FERN_TRUNK_CLEARANCE_M,
                corridor_tree=corridor_tree,
                corridor_arr=corridor_arr,
                road_dist_range=job.road_dist_range,
                scale_range=job.scale_range,
                taper_boundary=job.taper_boundary,
                edge_taper_m=job.edge_taper_m,
                taper_mode=job.taper_mode,
                keepout_ctx=keepout_ctx,
            )
        return _populate_polygon(
            job.poly,
            cap,
            job.rng,
            job.species_keys,
            job.species_weights,
            mask=mask,
            ox=ox,
            oy=oy,
            cell=cell,
            elevations=elevations,
            g_sz=g_sz,
            g_ox=g_ox,
            g_oy=g_oy,
            g_cell=g_cell,
            spacing_cells=woody_cells,
            trees_by_type=trees_by_type,
            min_spacing_m=_MIN_TREE_SPACING_M,
            corridor_tree=corridor_tree,
            corridor_arr=corridor_arr,
            road_dist_range=job.road_dist_range,
            scale_range=job.scale_range,
            taper_boundary=job.taper_boundary,
            edge_taper_m=job.edge_taper_m,
            taper_mode=job.taper_mode,
            keepout_ctx=keepout_ctx,
        )

    def _corridor_belt(dist_m: float) -> int:
        if dist_m <= _CORRIDOR_VISIBLE_ZONE_M:
            return 0
        if dist_m <= _BACKDROP_DISTANCE_M:
            return 1
        return 2

    def _run_jobs_two_pass(
        areas_for_belt: list[VegetationArea],
        belt_idx: int,
        deferred_jobs: dict[int, list[_PlacementJob]],
        extra_jobs: list[_PlacementJob] | None = None,
    ) -> None:
        nonlocal total_placed
        if total_placed >= max_trees:
            if extra_jobs:
                stats.skipped_budget += sum(j.target for j in extra_jobs)
            if areas_for_belt:
                stats.skipped_budget += len(areas_for_belt)
            return

        pass2_queue: list[_PlacementJob] = []

        def _dispatch_poly_jobs(jobs: list[_PlacementJob], p1_limit: int) -> None:
            nonlocal total_placed
            poly_p1_remaining = p1_limit
            for job in jobs:
                if total_placed >= max_trees:
                    stats.skipped_budget += job.target
                    continue
                if job.zone_tier > belt_idx and corridor_tree is not None:
                    deferred_jobs.setdefault(job.zone_tier, []).append(job)
                    continue
                p1_cap = min(job.target, poly_p1_remaining, max_trees - total_placed)
                placed_now = _run_job(job, p1_cap) if p1_cap > 0 else 0
                total_placed += placed_now
                poly_p1_remaining -= placed_now
                leftover = job.target - placed_now
                if leftover > 0:
                    pass2_queue.append(
                        _PlacementJob(
                            job.poly,
                            leftover,
                            job.rng,
                            job.species_keys,
                            job.species_weights,
                            is_fern=job.is_fern,
                            road_dist_range=job.road_dist_range,
                            scale_range=job.scale_range,
                            taper_boundary=job.taper_boundary,
                            edge_taper_m=job.edge_taper_m,
                            taper_mode=job.taper_mode,
                            zone_tier=job.zone_tier,
                        )
                    )

        if extra_jobs:
            _dispatch_poly_jobs(extra_jobs, _PASS1_MAX_TREES_PER_POLY * max(1, len(extra_jobs)))

        for area in areas_for_belt:
            if total_placed >= max_trees:
                stats.skipped_budget += max(1, round(area.area_m2 / 100.0))
                continue

            polys = _extract_valid_polygons(area)
            if not polys:
                continue

            rng = np.random.Generator(np.random.PCG64(abs(int(area.osm_id))))

            for poly in polys:
                if total_placed >= max_trees:
                    stats.skipped_budget += max(1, round(poly.area / 100.0))
                    continue

                if area.kind == "forest":
                    jobs = _build_forest_zone_jobs(
                        poly,
                        area,
                        rng,
                        active_species,
                        density_scale,
                        corridor_tree,
                        corridor_arr,
                        season_palette=season_palette,
                    )
                else:
                    if area.kind == "scrub":
                        density = target_density_trees_per_ha * 0.48
                        min_target = 1
                    else:  # meadow / grass: sparse shrubs only if budget remains
                        density = target_density_trees_per_ha * 0.05
                        min_target = 0
                    s_keys, s_weights = _select_undergrowth_mix(active_species, prefer_ferns=False)
                    n_total = max(min_target, round((poly.area / 10000.0) * density))
                    jobs = (
                        [_PlacementJob(poly, n_total, rng, s_keys, s_weights, zone_tier=belt_idx)]
                        if n_total > 0 and s_keys
                        else []
                    )

                _dispatch_poly_jobs(jobs, _PASS1_MAX_TREES_PER_POLY)

        pass2_queue.sort(key=lambda j: j.zone_tier)
        for job in pass2_queue:
            if total_placed >= max_trees:
                stats.skipped_budget += job.target
                continue
            p2_cap = min(job.target, max_trees - total_placed)
            got_p2 = _run_job(job, p2_cap)
            total_placed += got_p2
            if total_placed >= max_trees and job.target > got_p2:
                stats.skipped_budget += job.target - got_p2

    # Group rural forest (tier 0) and scrub (tier 1) by corridor belt (0..250m, 250..500m, >500m)
    belt_areas: dict[tuple[int, int], list[VegetationArea]] = {}
    for tier, tier_list in areas_by_tier.items():
        dists = _area_corridor_distances_batch(
            tier_list, corridor_pts, corridor_tree, corridor_arr
        )
        paired = sorted(
            zip(tier_list, dists, strict=True),
            key=lambda item: (
                int(item[1] // _CORRIDOR_BUCKET_M),
                -item[0].area_m2,
            ),
        )
        for a, dist_m in paired:
            b = _corridor_belt(dist_m)
            belt_areas.setdefault((tier, b), []).append(a)

    deferred_forest_jobs: dict[int, list[_PlacementJob]] = {}
    for belt_idx in (0, 1):
        _run_jobs_two_pass(
            belt_areas.get((0, belt_idx), []),
            belt_idx,
            deferred_forest_jobs,
            extra_jobs=deferred_forest_jobs.pop(belt_idx, None),
        )
        _run_jobs_two_pass(
            belt_areas.get((1, belt_idx), []),
            belt_idx,
            {},
        )

    # Far backdrop forest & scrub (>500m) if budget remains
    _run_jobs_two_pass(
        belt_areas.get((0, 2), []),
        2,
        deferred_forest_jobs,
        extra_jobs=deferred_forest_jobs.pop(2, None),
    )
    _run_jobs_two_pass(
        belt_areas.get((1, 2), []),
        2,
        {},
    )

    # Rural meadow sparse shrubs only if budget remains after forests and scrub
    for belt_idx in (0, 1, 2):
        _run_jobs_two_pass(
            belt_areas.get((2, belt_idx), []),
            belt_idx,
            {},
        )

    # Post-rural overflow: if rural layers did not consume max_trees, finish urban & shelterbelts
    if total_placed < max_trees:
        _run_urban_layers(max_trees)
    if has_shelterbelt_corridors and total_placed < max_trees:
        total_placed += _place_highway_shelterbelts(
            roads,
            railways,
            buildings,
            budget=max_trees - total_placed,
            active_species=active_species,
            keepout_ctx=keepout_ctx,
            elevations=elevations,
            g_sz=g_sz,
            g_ox=g_ox,
            g_oy=g_oy,
            g_cell=g_cell,
            woody_cells=woody_cells,
            trees_by_type=trees_by_type,
            excl_poly_tree=shelter_excl_tree,
            visited_corridors=visited_shelterbelts,
        )

    # 5. Write .forest4.json for each species with instances
    for sp_key, items in sorted(trees_by_type.items()):
        if not items:
            continue
        file_path = forest_dir / f"{sp_key}.forest4.json"
        lines = [json.dumps(item, separators=(",", ":"), ensure_ascii=False) for item in items]
        content = "\n".join(lines) + "\n"
        file_path.write_text(content, encoding="utf-8")
        stats.files_written += 1
        stats.bytes_written += len(content)
        stats.by_species[sp_key] = len(items)

    stats.total_trees = total_placed
    stats.species_types = sum(1 for items in trees_by_type.values() if items)

    # 6. Emit scene objects for level SceneTree
    # BeamNG 0.39+ auto-discovers levels/<level_id>/forest/*.forest4.json;
    # official levels (e.g. east_coast_usa) omit dataFile on theForest.
    center_x = round(ox + cell * (n_mask / 2.0), 4)
    center_y = round(oy + cell * (n_mask / 2.0), 4)
    center_z = round(_sample_ground(build, center_x, center_y), 4)
    scene_objects: list[dict[str, Any]] = [
        {
            "class": "Forest",
            "name": "theForest",
            "persistentId": stable_uuid(level_id, "forest", "theForest"),
            "__parent": "vegetation",
            "lodReflectScalar": 0.0,
        },
        {
            "class": "ForestWindEmitter",
            "name": "windEmitter",
            "persistentId": stable_uuid(level_id, "forest", "windEmitter"),
            "__parent": "vegetation",
            "position": [center_x, center_y, 100.0],
            "strength": 0.15,
            "gustYawFrequency": 0.1,
        },
    ]

    if include_groundcover:
        active_mats = terrain_materials
        if active_mats is None:
            active_mats = getattr(build, "materials", None) or DEFAULT_MATERIAL_ORDER
        gc_objects, gc_stats = export_groundcover(
            level_id,
            level_dir,
            center_pos=(center_x, center_y, center_z),
            terrain_materials=active_mats,
            beamng_dir=resolved_beamng,
            parent="vegetation",
            season=season_palette.groundcover_season,
        )
        scene_objects.extend(gc_objects)
        stats.groundcover_layers = gc_stats.layers
        stats.groundcover_max_elements = gc_stats.total_max_elements
        stats.files_written += gc_stats.files_written
        stats.bytes_written += gc_stats.bytes_written

    return scene_objects, stats
