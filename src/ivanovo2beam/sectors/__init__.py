"""Sector-based spatial indexing, multi-TerrainBlock, and hybrid terrain support."""

from __future__ import annotations

from ivanovo2beam.sectors.grid import SectorBounds, SectorGrid, SectorId
from ivanovo2beam.sectors.hybrid import (
    CorridorTileMesh,
    HybridBuildResult,
    HybridSpec,
    HybridSurfaceIndex,
    apply_hybrid_decal_projection,
    build_corridor_rtin_tile,
    build_hybrid_level,
    depress_base_terrain,
    rtin_errors,
    rtin_triangles,
    validate_hybrid_level,
    write_corridor_materials,
    write_corridor_tile_dae,
)
from ivanovo2beam.sectors.multiblock import (
    MultiBlockBuildResult,
    MultiBlockSpec,
    SeamReport,
    TerrainTileSlice,
    build_multiblock_level,
    plan_tile_layout,
    slice_terrain_tiles,
    split_polyline_at_seams,
    validate_multiblock_level,
    verify_tile_seams,
)

_OBLAST_EXPORTS = {
    "DEFAULT_CORRIDOR_PRESETS",
    "CorridorPreset",
    "DiskBudgetReport",
    "OblastBuildReport",
    "OblastSectorConfig",
    "build_oblast_sectors",
    "check_disk_budget",
    "load_oblast_config",
    "make_oblast_grid",
    "parse_sector_list",
    "select_corridor_sectors",
    "verify_oblast_manifest",
}


def __getattr__(name: str) -> object:
    """Lazy-import ``sectors.oblast`` to avoid a cycle with ``streaming.sector_cache``."""
    if name in _OBLAST_EXPORTS:
        from ivanovo2beam.sectors import oblast as _oblast

        return getattr(_oblast, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "CorridorPreset",
    "DEFAULT_CORRIDOR_PRESETS",
    "DiskBudgetReport",
    "HybridBuildResult",
    "HybridSpec",
    "HybridSurfaceIndex",
    "MultiBlockBuildResult",
    "MultiBlockSpec",
    "OblastBuildReport",
    "OblastSectorConfig",
    "SeamReport",
    "SectorBounds",
    "SectorGrid",
    "SectorId",
    "TerrainTileSlice",
    "apply_hybrid_decal_projection",
    "build_corridor_rtin_tile",
    "build_hybrid_level",
    "build_multiblock_level",
    "build_oblast_sectors",
    "check_disk_budget",
    "depress_base_terrain",
    "load_oblast_config",
    "make_oblast_grid",
    "parse_sector_list",
    "plan_tile_layout",
    "rtin_errors",
    "rtin_triangles",
    "select_corridor_sectors",
    "slice_terrain_tiles",
    "split_polyline_at_seams",
    "validate_hybrid_level",
    "validate_multiblock_level",
    "verify_oblast_manifest",
    "verify_tile_seams",
    "write_corridor_materials",
    "write_corridor_tile_dae",
]
