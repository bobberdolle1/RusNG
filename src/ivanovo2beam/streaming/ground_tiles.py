"""Option B/C chunked COLLADA ground sub-tiles and road collider ribbon emitter.

Emits deterministic, seam-exact ``TSStatic`` COLLADA 1.4.1 meshes for BeamNG.drive
0.41 streaming without runtime ``TerrainBlock:importMaps()`` stalls:

- A tiny buried ``256x256`` flat anchor ``TerrainBlock`` (``z = base_z - 80.0``)
  keeps BeamNG ``DecalRoad``, ``core_terrain``, and sky internals valid.
- Each sector is subdivided into ``N x N`` (default ``4 x 4 = 16``) ground
  sub-tile ``.dae`` meshes plus ``N`` road collider ribbon ``.dae`` chunks along
  the P152 corridor.
- Every ``.dae`` uses BeamNG's valid detail hierarchy matching commit ``68a510b``:
  ``base00 -> start01 -> (visible mesh + nulldetail4 + Colmesh-1)`` so
  ``SceneStaticManager::_rebuildNodes`` logs zero invalid detail errors.
- Vertex positions and analytical/central-difference normals are evaluated in
  shared world coordinates so ``max_dz == 0.0`` and normals remain continuous
  across all internal sub-tile edges and the ``sector_0_0 | sector_1_0`` seam.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

import numpy as np

from ivanovo2beam.beamng.level import stable_uuid
from ivanovo2beam.beamng.ter import TerrainFile

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable

    from numpy.typing import NDArray

#: Tiny buried flat anchor TerrainBlock dimensions (never swapped at runtime).
ANCHOR_TERRAIN_SIZE: int = 256
ANCHOR_Z_OFFSET_M: float = -80.0

#: Default chunking layout per sector (4x4 = 16 ground sub-tiles, 4 road ribbons).
DEFAULT_SUBTILES_PER_SIDE: int = 4
DEFAULT_SUBTILE_SEGMENTS: int = 20
DEFAULT_ROAD_STEP_M: float = 10.0

#: Road collider ribbon elevation offset proud of ground and outer gravel skirt.
ROAD_RIBBON_Z_OFFSET_M: float = 0.04
ROAD_SKIRT_WIDTH_M: float = 1.5
ROAD_SKIRT_DROP_M: float = 0.12

#: BeamNG material names used inside ground sub-tiles and road ribbon .dae files.
MAT_ROAD_ASPHALT: str = "road_asphalt_2lane"
MAT_GRASS: str = "Grass"
MAT_GRAVEL: str = "Gravel"

#: Level-relative path to the streaming ground/road material library.
STREAM_GROUND_MATERIALS_REL: str = "art/shapes/stream_ground/main.materials.json"

#: Level-relative path to the streaming placeholder building COLLADA mesh.
STREAM_BUILDING_DAE_REL: str = "art/shapes/stream_ground/stream_building.dae"

#: COLLADA 1.4.1 XML namespace.
_COLLADA_NS: str = "http://www.collada.org/2005/11/COLLADASchema"


@dataclass(frozen=True, slots=True)
class GroundTileMetadata:
    """Serialized descriptor for one chunked ground sub-tile ``.dae``."""

    tile_id: str
    slot: str
    col: int
    row: int
    rel_path: str
    bounds: list[float]
    origin: list[float]
    vertex_count: int
    triangle_count: int
    materials: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.tile_id,
            "slot": self.slot,
            "col": self.col,
            "row": self.row,
            "path": self.rel_path,
            "bounds": self.bounds,
            "origin": self.origin,
            "vertex_count": self.vertex_count,
            "triangle_count": self.triangle_count,
            "materials": self.materials,
        }


@dataclass(frozen=True, slots=True)
class RoadRibbonMetadata:
    """Serialized descriptor for one P152 road collider ribbon ``.dae`` chunk."""

    ribbon_id: str
    slot: str
    col: int
    rel_path: str
    bounds: list[float]
    origin: list[float]
    vertex_count: int
    triangle_count: int
    materials: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.ribbon_id,
            "slot": self.slot,
            "col": self.col,
            "path": self.rel_path,
            "bounds": self.bounds,
            "origin": self.origin,
            "vertex_count": self.vertex_count,
            "triangle_count": self.triangle_count,
            "materials": self.materials,
        }


@dataclass(frozen=True, slots=True)
class GroundTileParityReport:
    """Measured vertex, normal, road-ribbon, and hierarchy parity across tiles."""

    ground_tile_count: int
    road_ribbon_count: int
    max_internal_dz_m: float
    max_seam_dz_m: float
    max_internal_normal_err: float
    max_seam_normal_err: float
    max_road_seam_gap_m: float
    max_road_internal_gap_m: float
    invalid_detail_hierarchies: tuple[str, ...]
    ok: bool


def build_anchor_terrain_file(
    materials: tuple[str, ...],
    *,
    size: int = ANCHOR_TERRAIN_SIZE,
) -> TerrainFile:
    """Create a tiny flat buried anchor ``TerrainFile`` (never swapped at runtime)."""
    heights = np.zeros((size, size), dtype=np.uint16)
    layers = np.zeros((size, size), dtype=np.uint8)
    return TerrainFile(size=size, heights=heights, layers=layers, materials=materials)


def build_stream_ground_materials_json(level_id: str) -> dict[str, Any]:
    """Build valid BeamNG 0.41 v1.5 materials for streamed ground & road ``TSStatic`` meshes.

    References only shipped BeamNG textures by path (no copied assets). Sets
    ``groundType`` to canonical BeamNG 0.41 ground models so wheel contact reports
    ``ASPHALT`` continuously across the P152 ribbon and ``GRASS``/``GRAVEL`` on terrain.
    """
    return {
        MAT_ROAD_ASPHALT: {
            "name": MAT_ROAD_ASPHALT,
            "mapTo": MAT_ROAD_ASPHALT,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", f"stream_{MAT_ROAD_ASPHALT}"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/tileable/road/road_asphalt_light/t_road_asphalt1_ao.data.dds",
                    "baseColorFactor": [0.78, 0.78, 0.77, 1.0],
                    "baseColorMap": "/assets/materials/decalroad/asphalt/road_rubber_sticky/t_road_asphalt1_b.color.dds",
                    "detailMap": "/assets/materials/tileable/road/road_asphalt_light/asphalt1_detail.data.dds",
                    "detailNormalMap": "/assets/materials/tileable/road/road_asphalt/t_asphalt_track_nm.normal.dds",
                    "detailScale": [5, 5],
                    "metallicFactor": 0.0,
                    "normalMap": "/assets/materials/tileable/road/road_asphalt_light/t_road_asphalt1_nm.normal.dds",
                    "roughnessFactor": 0.88,
                    "roughnessMap": "/assets/materials/decalroad/asphalt/m_asphalt_02/t_asphalt1_r.data.dds",
                },
                {},
                {},
                {},
            ],
            "annotation": "ASPHALT",
            "castShadows": False,
            "groundType": "ASPHALT",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "translucent": False,
            "version": 1.5,
        },
        MAT_GRASS: {
            "name": MAT_GRASS,
            "mapTo": MAT_GRASS,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", f"stream_{MAT_GRASS}"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/terrain/grass/t_grass_01/t_grass_01_ao.png",
                    "baseColorFactor": [0.85, 0.90, 0.78, 1.0],
                    "baseColorMap": "/assets/materials/terrain/grass/t_grass_01/t_grass_01_b.png",
                    "metallicFactor": 0.0,
                    "normalMap": "/assets/materials/terrain/grass/t_grass_01/t_grass_01_nm.png",
                    "roughnessFactor": 0.95,
                    "roughnessMap": "/assets/materials/terrain/grass/t_grass_01/t_grass_01_r.png",
                },
                {},
                {},
                {},
            ],
            "annotation": "GRASS",
            "castShadows": True,
            "groundType": "GRASS",
            "materialTag0": "Terrain",
            "materialTag1": "beamng",
            "translucent": False,
            "version": 1.5,
        },
        MAT_GRAVEL: {
            "name": MAT_GRAVEL,
            "mapTo": MAT_GRAVEL,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", f"stream_{MAT_GRAVEL}"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/terrain/soil/t_gravel/t_gravel_ao.png",
                    "baseColorFactor": [0.88, 0.85, 0.80, 1.0],
                    "baseColorMap": "/assets/materials/terrain/soil/t_gravel/t_gravel_b.png",
                    "metallicFactor": 0.0,
                    "normalMap": "/assets/materials/terrain/soil/t_gravel/t_gravel_nm.png",
                    "roughnessFactor": 0.92,
                    "roughnessMap": "/assets/materials/terrain/soil/t_gravel/t_gravel_r.png",
                },
                {},
                {},
                {},
            ],
            "annotation": "GRAVEL",
            "castShadows": True,
            "groundType": "GRAVEL",
            "materialTag0": "Terrain",
            "materialTag1": "beamng",
            "translucent": False,
            "version": 1.5,
        },
    }


def write_stream_ground_materials(level_dir: str | Path, level_id: str) -> Path:
    """Write ``art/shapes/stream_ground/main.materials.json`` into ``level_dir``."""
    import json

    out_path = Path(level_dir) / STREAM_GROUND_MATERIALS_REL
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(build_stream_ground_materials_json(level_id), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return out_path


def write_stream_building_dae(level_dir: str | Path) -> Path:
    """Write deterministic ``art/shapes/stream_ground/stream_building.dae``.

    Emits a unit ``[-0.5, 0.5]^3`` box using the ``Gravel`` material with
    BeamNG ``68a510b`` hierarchy ``base00 -> start01 -> (bldg_vis200 + nulldetail4 + Colmesh-1)``,
    replacing missing ``/core/art/shapes/cube.dae`` references in BeamNG 0.41.
    """
    faces: tuple[tuple[tuple[tuple[float, float, float], ...], tuple[float, float, float]], ...] = (
        # +Z (top)
        (((-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)), (0.0, 0.0, 1.0)),
        # -Z (bottom)
        (((-0.5, 0.5, -0.5), (0.5, 0.5, -0.5), (0.5, -0.5, -0.5), (-0.5, -0.5, -0.5)), (0.0, 0.0, -1.0)),
        # +X (east)
        (((0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5), (0.5, -0.5, 0.5)), (1.0, 0.0, 0.0)),
        # -X (west)
        (((-0.5, 0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5)), (-1.0, 0.0, 0.0)),
        # +Y (north)
        (((0.5, 0.5, -0.5), (-0.5, 0.5, -0.5), (-0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), (0.0, 1.0, 0.0)),
        # -Y (south)
        (((-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)), (0.0, -1.0, 0.0)),
    )
    positions_list: list[tuple[float, float, float]] = []
    normals_list: list[tuple[float, float, float]] = []
    uvs_list: list[tuple[float, float]] = []
    tris: list[tuple[int, int, int]] = []
    face_uvs = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))

    for quad, nrm in faces:
        base = len(positions_list)
        positions_list.extend(quad)
        normals_list.extend((nrm, nrm, nrm, nrm))
        uvs_list.extend(face_uvs)
        tris.append((base, base + 1, base + 2))
        tris.append((base, base + 2, base + 3))

    out_path = Path(level_dir) / STREAM_BUILDING_DAE_REL
    _write_collada_mesh_with_detail_hierarchy(
        out_path,
        shape_name="bldg",
        positions=np.asarray(positions_list, dtype=np.float64),
        normals=np.asarray(normals_list, dtype=np.float64),
        uvs=np.asarray(uvs_list, dtype=np.float64),
        material_triangles={MAT_GRAVEL: tris},
        detail_size_px=200,
        nulldetail_px=4,
    )
    return out_path


def _sample_world_normals(
    sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
    wx: NDArray[np.float64],
    wy: NDArray[np.float64],
    eps: float = 0.5,
) -> NDArray[np.float64]:
    """Compute continuous unit normals via symmetric world-space central differences."""
    dz_dx = (
        np.asarray(sampler(wx + eps, wy), dtype=np.float64)
        - np.asarray(sampler(wx - eps, wy), dtype=np.float64)
    ) / (2.0 * eps)
    dz_dy = (
        np.asarray(sampler(wx, wy + eps), dtype=np.float64)
        - np.asarray(sampler(wx, wy - eps), dtype=np.float64)
    ) / (2.0 * eps)
    nx = -dz_dx
    ny = -dz_dy
    nz = np.ones_like(nx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    norm = np.where(norm > 1e-12, norm, 1.0)
    return np.stack([nx / norm, ny / norm, nz / norm], axis=-1)


def _format_floats(arr: NDArray[np.float64], decimals: int = 5) -> str:
    fmt = f"{{:.{decimals}f}}"
    return " ".join(fmt.format(float(v)) for v in arr.reshape(-1))


def _write_collada_mesh_with_detail_hierarchy(
    path: Path,
    *,
    shape_name: str,
    positions: NDArray[np.float64],
    normals: NDArray[np.float64],
    uvs: NDArray[np.float64],
    material_triangles: dict[str, list[tuple[int, int, int]]],
    detail_size_px: int = 200,
    nulldetail_px: int = 4,
) -> int:
    """Write a deterministic COLLADA 1.4.1 ``.dae`` with BeamNG ``68a510b`` hierarchy.

    Visual scene hierarchy::

        base00 -> start01 -> (
            <shape_name>_vis<detail_size_px>,
            nulldetail<nulldetail_px>,
            Colmesh-1
        )
    """
    safe = escape(shape_name)
    active_mats = [(m, tris) for m, tris in material_triangles.items() if tris]
    if not active_mats:
        raise ValueError(f"COLLADA mesh {shape_name!r} has no triangles")

    diffuse_map = {
        MAT_ROAD_ASPHALT: "0.22 0.22 0.23 1",
        MAT_GRASS: "0.28 0.42 0.20 1",
        MAT_GRAVEL: "0.52 0.50 0.46 1",
    }

    effects_xml: list[str] = []
    materials_xml: list[str] = []
    triangles_xml: list[str] = []
    bind_xml: list[str] = []

    for mat_name, tris in active_mats:
        mid = escape(mat_name)
        color = diffuse_map.get(mat_name, "0.5 0.5 0.5 1")
        effects_xml.append(
            f'    <effect id="{safe}-{mid}-effect">\n'
            f'      <profile_COMMON><technique sid="common"><lambert>\n'
            f'        <diffuse><color>{color}</color></diffuse>\n'
            f'      </lambert></technique></profile_COMMON>\n'
            f'    </effect>'
        )
        materials_xml.append(
            f'    <material id="{mid}" name="{mid}">\n'
            f'      <instance_effect url="#{safe}-{mid}-effect"/>\n'
            f'    </material>'
        )
        idx_tokens: list[str] = []
        for a, b, c in tris:
            idx_tokens.extend((str(a), str(a), str(a), str(b), str(b), str(b), str(c), str(c), str(c)))
        triangles_xml.append(
            f'        <triangles material="{mid}" count="{len(tris)}">\n'
            f'          <input semantic="VERTEX" source="#{safe}-vertices" offset="0"/>\n'
            f'          <input semantic="NORMAL" source="#{safe}-normals" offset="1"/>\n'
            f'          <input semantic="TEXCOORD" source="#{safe}-uvs" offset="2" set="0"/>\n'
            f'          <p>{" ".join(idx_tokens)}</p>\n'
            f'        </triangles>'
        )
        bind_xml.append(f'                  <instance_material symbol="{mid}" target="#{mid}"/>')

    pos_str = _format_floats(positions, 5)
    nrm_str = _format_floats(normals, 6)
    uv_str = _format_floats(uvs, 5)
    n_verts = len(positions)
    vis_node = f"{safe}_vis{int(detail_size_px)}"
    null_node = f"nulldetail{int(nulldetail_px)}"
    bind_block = "\n".join(bind_xml)

    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="{_COLLADA_NS}" version="1.4.1">
  <asset>
    <contributor><authoring_tool>RusNG OptionB/C ground_tiles</authoring_tool></contributor>
    <created>2026-01-01T00:00:00Z</created>
    <modified>2026-01-01T00:00:00Z</modified>
    <unit name="meter" meter="1"/>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_effects>
{chr(10).join(effects_xml)}
  </library_effects>
  <library_materials>
{chr(10).join(materials_xml)}
  </library_materials>
  <library_geometries>
    <geometry id="{safe}-mesh" name="{safe}">
      <mesh>
        <source id="{safe}-positions">
          <float_array id="{safe}-positions-array" count="{n_verts * 3}">{pos_str}</float_array>
          <technique_common>
            <accessor source="#{safe}-positions-array" count="{n_verts}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{safe}-normals">
          <float_array id="{safe}-normals-array" count="{n_verts * 3}">{nrm_str}</float_array>
          <technique_common>
            <accessor source="#{safe}-normals-array" count="{n_verts}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{safe}-uvs">
          <float_array id="{safe}-uvs-array" count="{n_verts * 2}">{uv_str}</float_array>
          <technique_common>
            <accessor source="#{safe}-uvs-array" count="{n_verts}" stride="2">
              <param name="S" type="float"/><param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="{safe}-vertices">
          <input semantic="POSITION" source="#{safe}-positions"/>
        </vertices>
{chr(10).join(triangles_xml)}
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="base00" name="base00" type="NODE">
        <node id="start01" name="start01" type="NODE">
          <node id="{vis_node}" name="{vis_node}" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{safe}-mesh" name="{safe}">
              <bind_material>
                <technique_common>
{bind_block}
                </technique_common>
              </bind_material>
            </instance_geometry>
          </node>
          <node id="{null_node}" name="{null_node}" type="NODE"/>
          <node id="Colmesh-1" name="Colmesh-1" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{safe}-mesh" name="{safe}_col">
              <bind_material>
                <technique_common>
{bind_block}
                </technique_common>
              </bind_material>
            </instance_geometry>
          </node>
        </node>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene>
    <instance_visual_scene url="#Scene"/>
  </scene>
</COLLADA>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = xml.encode("utf-8")
    path.write_bytes(data)
    return len(data)


def generate_sector_ground_and_road_tiles(
    *,
    slot: str,
    sector_dir: Path,
    cache_root: Path,
    bounds: list[float],
    base_z: float,
    size_m: float,
    origin_y: float,
    road_half_width_m: float,
    elevation_sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
    centerline_fn: Callable[[NDArray[np.float64] | float, float, float], Any],
    subtiles_per_side: int = DEFAULT_SUBTILES_PER_SIDE,
    subtile_segments: int = DEFAULT_SUBTILE_SEGMENTS,
    road_step_m: float = DEFAULT_ROAD_STEP_M,
    road_z_offset_m: float = ROAD_RIBBON_Z_OFFSET_M,
    skirt_width_m: float = ROAD_SKIRT_WIDTH_M,
    skirt_drop_m: float = ROAD_SKIRT_DROP_M,
) -> tuple[list[GroundTileMetadata], list[RoadRibbonMetadata]]:
    """Emit chunked ground sub-tile and road collider ribbon ``.dae`` files for one sector."""
    if subtiles_per_side < 1:
        raise ValueError(f"subtiles_per_side must be >= 1, got {subtiles_per_side}")
    if subtile_segments < 2:
        raise ValueError(f"subtile_segments must be >= 2, got {subtile_segments}")

    x0, y0, x1, y1 = (float(v) for v in bounds)
    tile_w = (x1 - x0) / float(subtiles_per_side)
    tile_h = (y1 - y0) / float(subtiles_per_side)
    ground_dir = sector_dir / "ground_tiles"
    ribbon_dir = sector_dir / "road_ribbons"
    ground_dir.mkdir(parents=True, exist_ok=True)
    ribbon_dir.mkdir(parents=True, exist_ok=True)

    n = subtile_segments + 1
    ground_meta: list[GroundTileMetadata] = []

    for col in range(subtiles_per_side):
        tx0 = x0 + col * tile_w
        tx1 = x0 + (col + 1) * tile_w
        for row in range(subtiles_per_side):
            ty0 = y0 + row * tile_h
            ty1 = y0 + (row + 1) * tile_h

            xs = np.linspace(tx0, tx1, n, dtype=np.float64)
            ys = np.linspace(ty0, ty1, n, dtype=np.float64)
            wx, wy = np.meshgrid(xs, ys)
            wz = np.asarray(elevation_sampler(wx, wy), dtype=np.float64)
            normals = _sample_world_normals(elevation_sampler, wx, wy, eps=0.5)

            local_pos = np.stack([wx - tx0, wy - ty0, wz - float(base_z)], axis=-1).reshape(-1, 3)
            flat_nrm = normals.reshape(-1, 3)
            uvs = np.stack([wx / 16.0, wy / 16.0], axis=-1).reshape(-1, 2)

            road_y = np.asarray(centerline_fn(wx, size_m, origin_y), dtype=np.float64)
            dist_road = np.abs(wy - road_y)

            mat_tris: dict[str, list[tuple[int, int, int]]] = {MAT_GRASS: [], MAT_GRAVEL: []}
            for r in range(subtile_segments):
                for c in range(subtile_segments):
                    i00 = r * n + c
                    i10 = i00 + 1
                    i01 = (r + 1) * n + c
                    i11 = i01 + 1
                    d_min = min(
                        float(dist_road[r, c]),
                        float(dist_road[r, c + 1]),
                        float(dist_road[r + 1, c]),
                        float(dist_road[r + 1, c + 1]),
                    )
                    mat = MAT_GRAVEL if d_min < (road_half_width_m + 14.0) else MAT_GRASS
                    mat_tris[mat].append((i00, i10, i11))
                    mat_tris[mat].append((i00, i11, i01))

            tile_id = f"{slot}_g_c{col}_r{row}"
            dae_path = ground_dir / f"ground_c{col}_r{row}.dae"
            _write_collada_mesh_with_detail_hierarchy(
                dae_path,
                shape_name=tile_id,
                positions=local_pos,
                normals=flat_nrm,
                uvs=uvs,
                material_triangles=mat_tris,
                detail_size_px=200,
                nulldetail_px=4,
            )
            used_mats = [m for m, ts in mat_tris.items() if ts]
            tri_count = sum(len(ts) for ts in mat_tris.values())
            ground_meta.append(
                GroundTileMetadata(
                    tile_id=tile_id,
                    slot=slot,
                    col=col,
                    row=row,
                    rel_path=dae_path.relative_to(cache_root).as_posix(),
                    bounds=[round(tx0, 4), round(ty0, 4), round(tx1, 4), round(ty1, 4)],
                    origin=[round(tx0, 4), round(ty0, 4), round(float(base_z), 4)],
                    vertex_count=len(local_pos),
                    triangle_count=tri_count,
                    materials=used_mats,
                )
            )

    # Road collider ribbons: 1 chunk per sub-tile column across the P152 corridor.
    road_meta: list[RoadRibbonMetadata] = []
    hw = float(road_half_width_m)
    sk = max(0.25, float(skirt_width_m))

    for col in range(subtiles_per_side):
        rx0 = x0 + col * tile_w
        rx1 = x0 + (col + 1) * tile_w
        n_seg = max(4, round((rx1 - rx0) / max(1.0, road_step_m)))
        rxs = np.linspace(rx0, rx1, n_seg + 1, dtype=np.float64)
        rys = np.asarray(centerline_fn(rxs, size_m, origin_y), dtype=np.float64)

        # Tangent and unit perpendicular normal in XY (evaluated identically across chunk edges).
        dx_eps = 0.5
        dy_dx = (
            np.asarray(centerline_fn(rxs + dx_eps, size_m, origin_y), dtype=np.float64)
            - np.asarray(centerline_fn(rxs - dx_eps, size_m, origin_y), dtype=np.float64)
        ) / (2.0 * dx_eps)
        t_len = np.sqrt(1.0 + dy_dx * dy_dx)
        nx_perp = -dy_dx / t_len
        ny_perp = 1.0 / t_len

        # 6 vertices per cross-section:
        # [0] left skirt outer (drop), [1] left asphalt edge (+0.04), [2] center (+0.04),
        # [3] right asphalt edge (+0.04), [4] right skirt outer (drop)
        # (5 stations gives 4 quads/step: gravel skirt | asphalt L | asphalt R | gravel skirt)
        offsets = np.array([-(hw + sk), -hw, 0.0, hw, hw + sk], dtype=np.float64)
        z_deltas = np.array([-skirt_drop_m, road_z_offset_m, road_z_offset_m, road_z_offset_m, -skirt_drop_m], dtype=np.float64)
        u_vals = np.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float64)

        wx_grid = rxs[:, None] + nx_perp[:, None] * offsets[None, :]
        wy_grid = rys[:, None] + ny_perp[:, None] * offsets[None, :]
        wz_base = np.asarray(elevation_sampler(wx_grid, wy_grid), dtype=np.float64)
        wz_grid = wz_base + z_deltas[None, :]

        # World-space normals sampled directly from terrain surface (continuous across chunks).
        nrm_grid = _sample_world_normals(elevation_sampler, wx_grid, wy_grid, eps=0.5)

        origin_y_ref = float(rys[0])
        local_pos = np.stack([wx_grid - rx0, wy_grid - origin_y_ref, wz_grid - float(base_z)], axis=-1).reshape(-1, 3)
        flat_nrm = nrm_grid.reshape(-1, 3)
        v_grid = np.broadcast_to((rxs / 12.0)[:, None], wx_grid.shape)
        u_grid = np.broadcast_to(u_vals[None, :], wx_grid.shape)
        uvs = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 2)

        mat_tris = {MAT_ROAD_ASPHALT: [], MAT_GRAVEL: []}
        stride = len(offsets)
        for i in range(n_seg):
            base_i = i * stride
            next_i = (i + 1) * stride
            for j in range(stride - 1):
                a = base_i + j
                b = next_i + j
                c = next_i + j + 1
                d = base_i + j + 1
                mat = MAT_ROAD_ASPHALT if (j in (1, 2)) else MAT_GRAVEL
                mat_tris[mat].append((a, b, c))
                mat_tris[mat].append((a, c, d))

        ribbon_id = f"{slot}_road_c{col}"
        dae_path = ribbon_dir / f"road_c{col}.dae"
        _write_collada_mesh_with_detail_hierarchy(
            dae_path,
            shape_name=ribbon_id,
            positions=local_pos,
            normals=flat_nrm,
            uvs=uvs,
            material_triangles=mat_tris,
            detail_size_px=200,
            nulldetail_px=4,
        )
        min_y = float(np.min(wy_grid))
        max_y = float(np.max(wy_grid))
        tri_count = sum(len(ts) for ts in mat_tris.values())
        road_meta.append(
            RoadRibbonMetadata(
                ribbon_id=ribbon_id,
                slot=slot,
                col=col,
                rel_path=dae_path.relative_to(cache_root).as_posix(),
                bounds=[round(rx0, 4), round(min_y, 4), round(rx1, 4), round(max_y, 4)],
                origin=[round(rx0, 4), round(origin_y_ref, 4), round(float(base_z), 4)],
                vertex_count=len(local_pos),
                triangle_count=tri_count,
                materials=[MAT_ROAD_ASPHALT, MAT_GRAVEL],
            )
        )

    return ground_meta, road_meta


def parse_dae_mesh_world(
    dae_path: str | Path,
    origin: list[float] | tuple[float, float, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str]]:
    """Parse world-space vertices, normals, and visual_scene node IDs from a ``.dae``."""
    ns = {"c": _COLLADA_NS}
    root = ET.parse(dae_path).getroot()
    node_ids = [el.attrib["id"] for el in root.findall(".//c:visual_scene//c:node", ns)]

    pos_arr = None
    nrm_arr = None
    for src in root.findall(".//c:source", ns):
        sid = src.attrib.get("id", "")
        if sid.endswith("-positions"):
            pos_arr = src.find("c:float_array", ns)
        elif sid.endswith("-normals"):
            nrm_arr = src.find("c:float_array", ns)
    if pos_arr is None or pos_arr.text is None or nrm_arr is None or nrm_arr.text is None:
        raise ValueError(f"Missing positions/normals in COLLADA file: {dae_path}")

    local_pos = np.fromstring(pos_arr.text, sep=" ", dtype=np.float64).reshape(-1, 3)
    normals = np.fromstring(nrm_arr.text, sep=" ", dtype=np.float64).reshape(-1, 3)
    world_pos = local_pos + np.asarray(origin, dtype=np.float64)[None, :]
    return world_pos, normals, node_ids


def has_valid_detail_hierarchy(node_ids: list[str]) -> bool:
    """Check ``base00 -> start01 -> (visible mesh + nulldetail4 + Colmesh-1)``."""
    if len(node_ids) != 5:
        return False
    return (
        node_ids[0] == "base00"
        and node_ids[1] == "start01"
        and "nulldetail4" in node_ids[2:]
        and "Colmesh-1" in node_ids[2:]
        and any(nid not in ("nulldetail4", "Colmesh-1") for nid in node_ids[2:])
    )


def _compare_shared_edge(
    pts_a: NDArray[np.float64],
    nrm_a: NDArray[np.float64],
    pts_b: NDArray[np.float64],
    nrm_b: NDArray[np.float64],
    axis: int,
    coord: float,
    tol: float = 1e-3,
) -> tuple[float, float]:
    """Compare Z and normal continuity along a shared planar edge ``pos[:, axis] == coord``."""
    mask_a = np.abs(pts_a[:, axis] - coord) <= tol
    mask_b = np.abs(pts_b[:, axis] - coord) <= tol
    other = 1 - axis
    ea = pts_a[mask_a]
    na = nrm_a[mask_a]
    eb = pts_b[mask_b]
    nb = nrm_b[mask_b]
    if len(ea) == 0 or len(ea) != len(eb):
        return (float("inf"), float("inf"))
    oa = np.argsort(ea[:, other])
    ob = np.argsort(eb[:, other])
    max_dz = float(np.max(np.abs(ea[oa, 2] - eb[ob, 2])))
    max_nrm_err = float(np.max(np.abs(na[oa] - nb[ob])))
    return (max_dz, max_nrm_err)


def verify_ground_and_road_parity(
    cache_dir: str | Path,
    meta_a: dict[str, Any],
    meta_b: dict[str, Any],
) -> GroundTileParityReport:
    """Verify exact vertex/normal parity and ``68a510b`` hierarchy across all emitted ``.dae`` files."""
    root = Path(cache_dir)
    ground_a = meta_a.get("ground_tiles", [])
    ground_b = meta_b.get("ground_tiles", [])
    roads_a = meta_a.get("road_ribbons", [])
    roads_b = meta_b.get("road_ribbons", [])

    invalid_hier: list[str] = []
    parsed_ground: dict[tuple[str, int, int], tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]] = {}
    parsed_roads: dict[tuple[str, int], tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]] = {}

    for slot, g_list, r_list in (("sector_0_0", ground_a, roads_a), ("sector_1_0", ground_b, roads_b)):
        for gt in g_list:
            pts, nrms, nodes = parse_dae_mesh_world(root / gt["path"], gt["origin"])
            if not has_valid_detail_hierarchy(nodes):
                invalid_hier.append(gt["path"])
            parsed_ground[(slot, int(gt["col"]), int(gt["row"]))] = (pts, nrms, gt)
        for rr in r_list:
            pts, nrms, nodes = parse_dae_mesh_world(root / rr["path"], rr["origin"])
            if not has_valid_detail_hierarchy(nodes):
                invalid_hier.append(rr["path"])
            parsed_roads[(slot, int(rr["col"]))] = (pts, nrms, rr)

    cols = sorted({c for _, c, _ in parsed_ground})
    rows = sorted({r for _, _, r in parsed_ground})
    max_int_dz = 0.0
    max_int_nrm = 0.0
    max_seam_dz = 0.0
    max_seam_nrm = 0.0

    for slot in ("sector_0_0", "sector_1_0"):
        for c in cols:
            for r in rows:
                p_cur, n_cur, m_cur = parsed_ground[(slot, c, r)]
                if (slot, c + 1, r) in parsed_ground:
                    p_e, n_e, _ = parsed_ground[(slot, c + 1, r)]
                    dz, ne = _compare_shared_edge(p_cur, n_cur, p_e, n_e, axis=0, coord=float(m_cur["bounds"][2]))
                    max_int_dz = max(max_int_dz, dz)
                    max_int_nrm = max(max_int_nrm, ne)
                if (slot, c, r + 1) in parsed_ground:
                    p_n, n_n, _ = parsed_ground[(slot, c, r + 1)]
                    dz, ne = _compare_shared_edge(p_cur, n_cur, p_n, n_n, axis=1, coord=float(m_cur["bounds"][3]))
                    max_int_dz = max(max_int_dz, dz)
                    max_int_nrm = max(max_int_nrm, ne)

    if cols and rows:
        east_col = cols[-1]
        for r in rows:
            p_a, n_a, m_a = parsed_ground[("sector_0_0", east_col, r)]
            p_b, n_b, _ = parsed_ground[("sector_1_0", 0, r)]
            dz, ne = _compare_shared_edge(p_a, n_a, p_b, n_b, axis=0, coord=float(m_a["bounds"][2]))
            max_seam_dz = max(max_seam_dz, dz)
            max_seam_nrm = max(max_seam_nrm, ne)

    max_road_int_gap = 0.0
    max_road_seam_gap = 0.0
    r_cols = sorted({c for _, c in parsed_roads})
    for slot in ("sector_0_0", "sector_1_0"):
        for c in r_cols[:-1]:
            pa, _, _ = parsed_roads[(slot, c)]
            pb, _, _ = parsed_roads[(slot, c + 1)]
            # Cross-section stations are emitted in order (5 verts per station);
            # perpendicular edge offsets deviate from x == seam_x on curved roads,
            # so compare the trailing 5-vert cross-section of chunk c against leading 5 of c+1.
            if len(pa) < 5 or len(pb) < 5:
                max_road_int_gap = float("inf")
            else:
                ea = pa[-5:]
                eb = pb[:5]
                max_road_int_gap = max(max_road_int_gap, float(np.max(np.linalg.norm(ea - eb, axis=1))))

    if r_cols:
        pa, _, _ = parsed_roads[("sector_0_0", r_cols[-1])]
        pb, _, _ = parsed_roads[("sector_1_0", 0)]
        if len(pa) < 5 or len(pb) < 5:
            max_road_seam_gap = float("inf")
        else:
            ea = pa[-5:]
            eb = pb[:5]
            max_road_seam_gap = float(np.max(np.linalg.norm(ea - eb, axis=1)))

    ok = (
        len(parsed_ground) > 0
        and len(parsed_roads) > 0
        and not invalid_hier
        and max_int_dz == 0.0
        and max_seam_dz == 0.0
        and max_int_nrm <= 1e-5
        and max_seam_nrm <= 1e-5
        and max_road_int_gap <= 1e-4
        and max_road_seam_gap <= 1e-4
    )
    return GroundTileParityReport(
        ground_tile_count=len(parsed_ground),
        road_ribbon_count=len(parsed_roads),
        max_internal_dz_m=max_int_dz,
        max_seam_dz_m=max_seam_dz,
        max_internal_normal_err=max_int_nrm,
        max_seam_normal_err=max_seam_nrm,
        max_road_seam_gap_m=max_road_seam_gap,
        max_road_internal_gap_m=max_road_int_gap,
        invalid_detail_hierarchies=tuple(invalid_hier),
        ok=ok,
    )
