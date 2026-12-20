"""Opt-in interactive & destructible roadside prop Physics LOD prototype.

All interactive features default to ``enabled = False`` with independent
per-category toggles and strict per-frame swap caps so zero hitches occur
when the feature is disabled or opted in selectively.
"""

from ivanovo2beam.interactive.lua_gen import (
    export_interactive_extension,
    generate_interactive_lua,
    interactive_extension_stem,
    level_to_pascal_case,
)
from ivanovo2beam.interactive.physics_lod import (
    INTERACTIVE_SCHEMA_VERSION,
    PRIORITY_PROP_CATEGORIES,
    InteractiveConfig,
    InteractivePropSpec,
    PhysicsLODManager,
    PropCategoryConfig,
    PropRuntimeState,
    SpatialGrid,
    build_default_category_configs,
    export_interactive_manifest,
)

__all__ = [
    "INTERACTIVE_SCHEMA_VERSION",
    "PRIORITY_PROP_CATEGORIES",
    "InteractiveConfig",
    "InteractivePropSpec",
    "PhysicsLODManager",
    "PropCategoryConfig",
    "PropRuntimeState",
    "SpatialGrid",
    "build_default_category_configs",
    "export_interactive_extension",
    "export_interactive_manifest",
    "generate_interactive_lua",
    "interactive_extension_stem",
    "level_to_pascal_case",
]
