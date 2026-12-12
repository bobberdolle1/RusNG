"""Urban infrastructure dressing & rural roadside delineation for BeamNG.drive.

Transforms ``UrbanExportIR`` / ``RoadNetworkIR`` semantics and building
footprints into 500 m spatially-chunked COLLADA ``.dae`` meshes with LODs
(``detail60`` / ``detail18`` / ``nulldetail4``), lightweight ``Colmesh-1``,
and deterministic PBR materials under ``art/shapes/urban/``.
"""

from __future__ import annotations

from ivanovo2beam.urban.dressing import (
    DEFAULT_CHUNK_SIZE_M,
    DEFAULT_LOD_THRESHOLDS,
    DEFAULT_NULLDETAIL_PX,
    URBAN_MATERIALS,
    UrbanDressingStats,
    UrbanMaterialSpec,
    build_urban_materials_json,
    export_urban_dressing,
    write_urban_materials,
    write_urban_textures,
)

__all__ = [
    "DEFAULT_CHUNK_SIZE_M",
    "DEFAULT_LOD_THRESHOLDS",
    "DEFAULT_NULLDETAIL_PX",
    "URBAN_MATERIALS",
    "UrbanDressingStats",
    "UrbanMaterialSpec",
    "build_urban_materials_json",
    "export_urban_dressing",
    "write_urban_materials",
    "write_urban_textures",
]
