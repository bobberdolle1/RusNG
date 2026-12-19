"""Offline prototype for seamless world streaming and floating-origin rebasing.

This package contains pure-Python, zero-BeamNG-runtime prototypes used to design
and validate RusNG's Tier 5 seamless 1:1 Ivanovo Oblast streaming architecture
without launching the game engine:

- :mod:`ivanovo2beam.streaming.sector_cache`: deterministic sector cache index
  and manifest in the shared Transverse Mercator frame, adjacency queries,
  velocity-based prefetch planner, and memory-budget LRU unload controller.
- :mod:`ivanovo2beam.streaming.floating_origin`: float64-to-float32-safe
  floating-origin rebase calculator with threshold-based shifting, optional
  lattice snapping, and vehicle/camera state transforms.
"""

from __future__ import annotations

from ivanovo2beam.streaming.floating_origin import (
    DEFAULT_REBASE_THRESHOLD_M,
    FloatingOrigin,
    OriginAnchor,
    OriginShift,
    Quat,
    RebaseResult,
    Vec3,
    VehicleState,
    float32_ulp,
    quat_angular_error_rad,
    quat_from_axis_angle,
    quat_multiply,
    quat_normalize,
    quat_rotate_vec3,
)
from ivanovo2beam.streaming.sector_cache import (
    DEFAULT_CENTRAL_MERIDIAN,
    DEFAULT_LATITUDE_OF_ORIGIN,
    DEFAULT_ORIGIN_LON_LAT,
    IVANOVO_OBLAST_BBOX,
    CacheLoadResult,
    HandoffReport,
    LodTier,
    PrefetchConfig,
    PrefetchPlan,
    SectorAssetRecord,
    SectorLRUCache,
    SectorManifest,
    SectorState,
    build_sector_manifest,
    make_ivanovo_projection,
    plan_prefetch,
)

__all__ = [
    "DEFAULT_CENTRAL_MERIDIAN",
    "DEFAULT_LATITUDE_OF_ORIGIN",
    "DEFAULT_ORIGIN_LON_LAT",
    "DEFAULT_REBASE_THRESHOLD_M",
    "IVANOVO_OBLAST_BBOX",
    "CacheLoadResult",
    "FloatingOrigin",
    "HandoffReport",
    "LodTier",
    "OriginAnchor",
    "OriginShift",
    "PrefetchConfig",
    "PrefetchPlan",
    "Quat",
    "RebaseResult",
    "SectorAssetRecord",
    "SectorLRUCache",
    "SectorManifest",
    "SectorState",
    "Vec3",
    "VehicleState",
    "build_sector_manifest",
    "float32_ulp",
    "make_ivanovo_projection",
    "plan_prefetch",
    "quat_angular_error_rad",
    "quat_from_axis_angle",
    "quat_multiply",
    "quat_normalize",
    "quat_rotate_vec3",
]
