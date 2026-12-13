"""Procedural urban dressing & rural highway delineators for BeamNG.drive.

Generates 750 m spatially-chunked COLLADA 1.4.1 ``.dae`` meshes with
``detail60`` / ``detail18`` / ``nulldetail3`` LODs and lightweight
``Colmesh-1`` physics geometry under ``levels/<id>/art/shapes/urban/``:

1. **Beveled concrete curbs, gutter aprons & sidewalks** flanking urban arterial,
   collector, urban street, and residential paved carriageways (hugging
   ``edge.curb_offset_m`` with a 0.25 m concrete gutter apron extending -0.20 m
   inward beneath the feathered DecalRoad edge, smoothly tapering curb heights
   0.15 m -> 0.02 m at crosswalks, driveways, and junctions, snapped smoothly
   to ``terrain_sampler``).
2. **Bus stop landing pads & sidewalk connectors** (concrete boarding apron +
   yellow tactile warning strip + continuous pedestrian connector to sidewalks).
3. **District-aware aprons, entry walkways, private driveways & АЗС**
   (1.8 m building-to-street entry walkways, 3.6 m private-sector yard gate
   driveways, apartment/commercial/industrial ground differentiation, and
   non-branded OSM ``amenity=fuel`` gas station canopies + dispenser islands).
4. **Rural roadside delineator posts (сигнальные столбики С1/С2)** spaced
   along primary/trunk highway curves and bridge approaches (``R152`` style).
"""

from __future__ import annotations

import inspect
import json
import math
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box as shp_box
from shapely.ops import nearest_points, unary_union
from shapely.prepared import prep as shp_prep

from ivanovo2beam.beamng.level import stable_uuid
from ivanovo2beam.buildings.materials import (
    _clamp_u8,
    _encode_png,
    _height_to_normal,
    _periodic_fbm,
    _seeded_rng,
)
from ivanovo2beam.buildings.mesh import MeshBuilder, write_dae
from ivanovo2beam.roads.semantics import (
    CarriagewayEdgeIR,
    ReservationKind,
    RoadNetworkIR,
    RoadRole,
    SpatialReservationIndex,
    UrbanExportIR,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from ivanovo2beam.buildings.footprints import BuildingFootprint

#: Fixed UUID namespace for urban dressing materials.
_URBAN_MATERIAL_NS = uuid.UUID("c4287f1a-3915-4a92-b071-8e4c1d9a5b32")

#: Default 750 m spatial chunk grid size (matches buildings/ chunks).
DEFAULT_CHUNK_SIZE_M: float = 750.0

#: Default Torque3D LOD pixel thresholds (LOD0=detail60, LOD1=detail18).
DEFAULT_LOD_THRESHOLDS: tuple[int, int] = (60, 18)

#: Default nulldetail culling threshold in pixels.
DEFAULT_NULLDETAIL_PX: int = 3

#: Highway classes eligible for rural С1/С2 delineator posts.
_RURAL_DELINEATOR_HIGHWAYS = frozenset(
    {
        "motorway",
        "motorway_link",
        "trunk",
        "trunk_link",
        "primary",
        "primary_link",
        "secondary",
    }
)

_HIGH_SPEED_DELINEATOR_HIGHWAYS = frozenset({"motorway", "trunk", "primary"})


@dataclass(frozen=True, slots=True)
class UrbanMaterialSpec:
    """BeamNG Material v1.5 specification for urban dressing & delineators."""

    key: str
    title: str
    ground_type: str
    texture_stem: str
    tile_width_m: float
    tile_height_m: float
    normal_strength: float = 0.50
    roughness_factor: float = 1.0
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)

    def persistent_id(self) -> str:
        """Deterministic UUIDv5 for this material key."""
        return str(uuid.uuid5(_URBAN_MATERIAL_NS, self.key))

    def texture_paths(self, level_id: str) -> dict[str, str]:
        """Return BeamNG VFS texture paths under ``/levels/<id>/art/shapes/urban/``."""
        root = f"/levels/{level_id}/art/shapes/urban"
        return {
            "baseColorMap": f"{root}/{self.texture_stem}_b.color.png",
            "normalMap": f"{root}/{self.texture_stem}_nm.normal.png",
            "roughnessMap": f"{root}/{self.texture_stem}_r.data.png",
        }


_URBAN_SPECS: tuple[UrbanMaterialSpec, ...] = (
    UrbanMaterialSpec(
        key="urb_curb_concrete",
        title="Precast Russian concrete curbstone (БР 100.30.15)",
        ground_type="CONCRETE",
        texture_stem="t_urb_curb_concrete",
        tile_width_m=2.0,
        tile_height_m=0.5,
        normal_strength=0.52,
    ),
    UrbanMaterialSpec(
        key="urb_sidewalk_paving",
        title="Urban concrete sidewalk paving tiles (тротуарная плитка)",
        ground_type="CONCRETE",
        texture_stem="t_urb_sidewalk_paving",
        tile_width_m=2.5,
        tile_height_m=2.5,
        normal_strength=0.50,
    ),
    UrbanMaterialSpec(
        key="urb_tactile_pad",
        title="Yellow tactile paving warning strip (тактильная плитка)",
        ground_type="CONCRETE",
        texture_stem="t_urb_tactile_pad",
        tile_width_m=1.0,
        tile_height_m=0.5,
        normal_strength=0.58,
    ),
    UrbanMaterialSpec(
        key="urb_courtyard_asphalt",
        title="Weathered urban courtyard asphalt-concrete apron",
        ground_type="ASPHALT",
        texture_stem="t_urb_courtyard_asphalt",
        tile_width_m=4.0,
        tile_height_m=4.0,
        normal_strength=0.45,
    ),
    UrbanMaterialSpec(
        key="urb_delineator_c1",
        title="GOST R 50970 roadside delineator post (сигнальный столбик С1/С2)",
        ground_type="PLASTIC",
        texture_stem="t_urb_delineator_c1",
        tile_width_m=1.0,
        tile_height_m=1.0,
        normal_strength=0.35,
    ),
    UrbanMaterialSpec(
        key="urb_ped_guardrail",
        title="Russian municipal steel & bench timber (пешеходные ограждения, урны, скамейки)",
        ground_type="METAL",
        texture_stem="t_urb_ped_guardrail",
        tile_width_m=1.0,
        tile_height_m=1.0,
        normal_strength=0.35,
        roughness_factor=0.62,
    ),
)

#: Urban dressing material catalog keyed by BeamNG material name.
URBAN_MATERIALS: dict[str, UrbanMaterialSpec] = {m.key: m for m in _URBAN_SPECS}


@dataclass(slots=True)
class UrbanDressingStats:
    """Diagnostics returned by :func:`export_urban_dressing`."""

    chunks: int = 0
    sidewalk_segments: int = 0
    corner_fillets: int = 0
    curb_segments: int = 0
    bus_stop_pads: int = 0
    bus_shelters: int = 0
    courtyard_aprons: int = 0
    courtyard_drives: int = 0
    parking_bays: int = 0
    entry_walkways: int = 0
    driveways: int = 0
    bus_connectors: int = 0
    fuel_stations: int = 0
    overrides_applied: int = 0
    delineator_posts: int = 0
    ped_guardrail_bays: int = 0
    benches: int = 0
    trash_bins: int = 0
    yard_bollards: int = 0
    lod0_triangles: int = 0
    lod1_triangles: int = 0
    colmesh_triangles: int = 0
    bytes_written: int = 0
    max_batches_per_chunk: int = 0
    hardscape_concrete_polys: list[Any] = field(default_factory=list)
    hardscape_asphalt_polys: list[Any] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary."""
        return {
            "chunks": self.chunks,
            "sidewalk_segments": self.sidewalk_segments,
            "corner_fillets": self.corner_fillets,
            "curb_segments": self.curb_segments,
            "bus_stop_pads": self.bus_stop_pads,
            "bus_shelters": self.bus_shelters,
            "courtyard_aprons": self.courtyard_aprons,
            "courtyard_drives": self.courtyard_drives,
            "parking_bays": self.parking_bays,
            "entry_walkways": self.entry_walkways,
            "driveways": self.driveways,
            "bus_connectors": self.bus_connectors,
            "fuel_stations": self.fuel_stations,
            "overrides_applied": self.overrides_applied,
            "delineator_posts": self.delineator_posts,
            "ped_guardrail_bays": self.ped_guardrail_bays,
            "benches": self.benches,
            "trash_bins": self.trash_bins,
            "yard_bollards": self.yard_bollards,
            "lod0_triangles": self.lod0_triangles,
            "lod1_triangles": self.lod1_triangles,
            "colmesh_triangles": self.colmesh_triangles,
            "mesh_bytes": self.bytes_written,
            "max_batches_per_chunk": self.max_batches_per_chunk,
        }


# --------------------------------------------------------------------------- #
# Deterministic PBR Texture Synthesis & Material JSON
# --------------------------------------------------------------------------- #


def _synth_curb_concrete(size: int) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng("urb_curb_concrete")
    coarse = _periodic_fbm(size, size, ((3, 3, 0.55), (8, 8, 0.30), (16, 16, 0.15)), rng)
    grit = _periodic_fbm(size, size, ((28, 28, 0.55), (64, 64, 0.45)), rng)
    xx = np.linspace(0.0, 2.0, size, endpoint=False, dtype=np.float32)[None, :]
    fx = xx - np.floor(xx)
    joint = np.clip(np.minimum(fx, 1.0 - fx) / 0.025, 0.0, 1.0)
    val = (156.0 + coarse * 10.0 + grit * 8.0) * (0.68 + 0.32 * joint)
    albedo = np.stack((val + 2.0, val + 1.0, val - 2.0), axis=-1)
    height = joint * 0.72 + grit * 0.18 + coarse * 0.08
    normal = _height_to_normal(height, strength=2.2)
    rough = 0.86 + grit * 0.05
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.65, 0.98) * 255.0)


def _synth_sidewalk_paving(size: int) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng("urb_sidewalk_paving")
    grid_n = 8
    yy = np.linspace(0.0, float(grid_n), size, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, float(grid_n), size, endpoint=False, dtype=np.float32)[None, :]
    py = np.floor(yy).astype(np.int32)
    px = np.floor(xx).astype(np.int32)
    fy = yy - py
    fx = xx - px
    stagger = 0.5 * (py % 2)
    fx_s = (xx + stagger) - np.floor(xx + stagger)
    seam = np.minimum(np.minimum(fy, 1.0 - fy), np.minimum(fx_s, 1.0 - fx_s))
    bevel = np.clip(seam / 0.06, 0.0, 1.0)

    tile_var = rng.uniform(-7.0, 7.0, size=(grid_n, grid_n)).astype(np.float32)[py % grid_n, px % grid_n]
    coarse = _periodic_fbm(size, size, ((3, 3, 0.55), (9, 9, 0.45)), rng)
    grit = _periodic_fbm(size, size, ((32, 32, 0.5), (72, 72, 0.5)), rng)

    tile_col = 148.0 + tile_var + coarse * 9.0 + grit * 6.5
    joint_col = 108.0 + grit * 6.0
    val = tile_col * bevel + joint_col * (1.0 - bevel)
    albedo = np.stack((val + 3.0, val + 1.5, val - 3.0), axis=-1)
    height = bevel * 0.78 + grit * 0.14
    normal = _height_to_normal(height, strength=2.3)
    rough = np.where(bevel > 0.5, 0.84 + grit * 0.05, 0.94)
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.65, 0.98) * 255.0)


def _synth_tactile_pad(size: int) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng("urb_tactile_pad")
    dots = 10
    yy = np.linspace(0.0, float(dots), size, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, float(dots), size, endpoint=False, dtype=np.float32)[None, :]
    fx = (xx - np.floor(xx)) - 0.5
    fy = (yy - np.floor(yy)) - 0.5
    dist = np.sqrt(fx * fx + fy * fy)
    cone = np.clip(1.0 - np.maximum(0.0, dist - 0.16) / 0.14, 0.0, 1.0)
    grit = _periodic_fbm(size, size, ((16, 16, 0.5), (48, 48, 0.5)), rng)

    r = 182.0 + cone * 10.0 + grit * 6.0
    g = 152.0 + cone * 9.0 + grit * 5.0
    b = 104.0 + cone * 6.0 + grit * 4.0
    albedo = np.stack((r, g, b), axis=-1)
    height = cone * 0.85 + grit * 0.10
    normal = _height_to_normal(height, strength=2.8)
    rough = 0.82 + grit * 0.06
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.60, 0.96) * 255.0)


def _synth_courtyard_asphalt(size: int) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng("urb_courtyard_asphalt")
    coarse = _periodic_fbm(size, size, ((3, 3, 0.55), (9, 9, 0.30), (20, 20, 0.15)), rng)
    agg = _periodic_fbm(size, size, ((40, 40, 0.55), (96, 96, 0.45)), rng)
    val = 88.0 + coarse * 10.0 + agg * 8.0
    albedo = np.stack((val + 1.0, val + 1.0, val), axis=-1)
    height = coarse * 0.18 + agg * 0.22
    normal = _height_to_normal(height, strength=2.0)
    rough = 0.86 + agg * 0.06 - coarse * 0.04
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.62, 0.98) * 255.0)


def _synth_delineator_c1(size: int) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """GOST R 50970 С1/С2 white plastic delineator post with black band & reflector."""
    rng = _seeded_rng("urb_delineator_c1")
    grit = _periodic_fbm(size, size, ((16, 16, 0.5), (48, 48, 0.5)), rng)
    yy = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]

    # Top of texture (yy small) = top of post (v near 1.0)
    # Angled black GOST stripe around yy in [0.14..0.34]
    band_center = 0.22 + (xx - 0.5) * 0.10
    is_black_band = np.abs(yy - band_center) < 0.085
    # Retroreflective red/white rectangle inside upper-mid post
    is_refl = (yy >= 0.17) & (yy <= 0.27) & (xx >= 0.28) & (xx <= 0.72)
    # Subtle ground mud splash at bottom of post
    splash = np.clip((yy - 0.82) / 0.18, 0.0, 1.0) * 0.35

    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[..., 0] = 214.0 + grit * 4.0
    alb[..., 1] = 214.0 + grit * 4.0
    alb[..., 2] = 210.0 + grit * 4.0

    alb[np.broadcast_to(is_black_band, (size, size))] = (38.0, 38.0, 40.0)
    alb[np.broadcast_to(is_refl, (size, size))] = (196.0, 62.0, 56.0)

    alb[..., 0] = alb[..., 0] * (1.0 - splash) + 96.0 * splash
    alb[..., 1] = alb[..., 1] * (1.0 - splash) + 88.0 * splash
    alb[..., 2] = alb[..., 2] * (1.0 - splash) + 74.0 * splash

    height = np.full((size, size), 0.70, dtype=np.float32) + grit * 0.05
    height[np.broadcast_to(is_refl, (size, size))] = 0.88
    normal = _height_to_normal(height, strength=1.5, wrap_x=True, wrap_y=False)
    rough = np.full((size, size), 0.45, dtype=np.float32) + splash * 0.35
    rough[np.broadcast_to(is_refl, (size, size))] = 0.18
    return _clamp_u8(alb), normal, _clamp_u8(np.clip(rough, 0.12, 0.96) * 255.0)


def _synth_ped_guardrail(size: int) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Three-band municipal atlas: steel (v<=0.44), tempered glass/display (0.44..0.56), bench timber (v>0.56)."""
    rng = _seeded_rng("urb_ped_guardrail")
    grit = _periodic_fbm(size, size, ((8, 8, 0.5), (24, 24, 0.5)), rng)
    grain = _periodic_fbm(size, size, ((4, 32, 0.6), (8, 64, 0.4)), rng)
    yy = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    is_wood = yy < 0.44
    is_glass = (yy >= 0.44) & (yy < 0.56)

    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[..., 0] = 84.0 + grit * 14.0
    alb[..., 1] = 88.0 + grit * 14.0
    alb[..., 2] = 94.0 + grit * 15.0

    wood_r = 128.0 + grain * 24.0
    wood_g = 90.0 + grain * 18.0
    wood_b = 56.0 + grain * 14.0
    mask_wood = np.broadcast_to(is_wood, (size, size))
    mask_glass = np.broadcast_to(is_glass, (size, size))
    alb[..., 0] = np.where(mask_wood, wood_r, np.where(mask_glass, 98.0 + grit * 6.0, alb[..., 0]))
    alb[..., 1] = np.where(mask_wood, wood_g, np.where(mask_glass, 126.0 + grit * 7.0, alb[..., 1]))
    alb[..., 2] = np.where(mask_wood, wood_b, np.where(mask_glass, 142.0 + grit * 8.0, alb[..., 2]))

    height = np.where(mask_wood, 0.50 + grain * 0.20, np.where(mask_glass, 0.52, 0.50 + grit * 0.12))
    normal = _height_to_normal(height, strength=1.4, wrap_x=True, wrap_y=False)
    rough = np.where(
        mask_wood,
        np.clip(0.74 + grain * 0.14, 0.50, 0.94),
        np.where(mask_glass, 0.14, np.clip(0.56 + grit * 0.14, 0.35, 0.85)),
    ) * 255.0
    return _clamp_u8(alb), normal, _clamp_u8(rough)


def write_urban_textures(shapes_dir: Path, *, tex_size: int = 256) -> list[Path]:
    """Generate deterministic PBR textures for all urban dressing materials."""
    shapes_dir = Path(shapes_dir)
    shapes_dir.mkdir(parents=True, exist_ok=True)
    synths = {
        "urb_curb_concrete": _synth_curb_concrete,
        "urb_sidewalk_paving": _synth_sidewalk_paving,
        "urb_tactile_pad": _synth_tactile_pad,
        "urb_courtyard_asphalt": _synth_courtyard_asphalt,
        "urb_delineator_c1": _synth_delineator_c1,
        "urb_ped_guardrail": _synth_ped_guardrail,
    }
    written: list[Path] = []
    for key, spec in URBAN_MATERIALS.items():
        alb, nm, rgh = synths[key](tex_size)
        for suffix, arr in (("_b.color.png", alb), ("_nm.normal.png", nm), ("_r.data.png", rgh)):
            out = shapes_dir / f"{spec.texture_stem}{suffix}"
            out.write_bytes(_encode_png(arr))
            written.append(out)
    return written


def build_urban_materials_json(level_id: str) -> dict[str, Any]:
    """Build BeamNG Material v1.5 definitions for ``art/shapes/urban/main.materials.json``."""
    materials_dict: dict[str, Any] = {}
    for key, spec in URBAN_MATERIALS.items():
        paths = spec.texture_paths(level_id)
        stage = {
            "baseColorMap": paths["baseColorMap"],
            "normalMap": paths["normalMap"],
            "normalMapStrength": spec.normal_strength,
            "roughnessMap": paths["roughnessMap"],
            "roughnessFactor": spec.roughness_factor,
            "baseColorFactor": list(spec.base_color_factor),
        }
        materials_dict[key] = {
            "name": key,
            "mapTo": key,
            "class": "Material",
            "persistentId": spec.persistent_id(),
            "Stages": [stage, {}, {}, {}],
            "annotation": "URBAN",
            "groundType": spec.ground_type,
            "materialTag0": "beamng",
            "materialTag1": "urban",
            "materialTag2": "ivanovo2beam",
            "translucentBlendOp": "None",
            "version": 1.5,
        }
    return materials_dict


def write_urban_materials(
    path: Path,
    level_id: str,
    *,
    generate_textures: bool = True,
    tex_size: int = 256,
) -> int:
    """Write ``levels/<id>/art/shapes/urban/main.materials.json`` and PBR textures."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if generate_textures:
        write_urban_textures(path.parent, tex_size=tex_size)
    data = build_urban_materials_json(level_id)
    text = json.dumps(data, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    return len(text)


# --------------------------------------------------------------------------- #
# Terrain Elevation & Spatial Helpers
# --------------------------------------------------------------------------- #


def _make_ground_sampler(
    terrain_sampler: Callable[..., Any] | None,
    terrain_build: Any | None,
) -> Callable[[float, float], float]:
    """Return a fast ``(x, y) -> z`` ground elevation sampler."""
    if terrain_build is not None and hasattr(terrain_build, "elevations"):
        elev = terrain_build.elevations
        ox = float(terrain_build.origin_x)
        oy = float(terrain_build.origin_y)
        cell = float(terrain_build.cell_size_m)
        rows, cols = elev.shape[:2]

        def _from_build(x: float, y: float) -> float:
            if rows < 2 or cols < 2:
                return float(elev[0, 0]) if elev.size else 0.0
            gx = (x - ox) / cell
            gy = (y - oy) / cell
            c0 = max(0, min(cols - 2, int(math.floor(gx))))
            r0 = max(0, min(rows - 2, int(math.floor(gy))))
            tx = max(0.0, min(1.0, gx - c0))
            ty = max(0.0, min(1.0, gy - r0))
            z0 = float(elev[r0, c0]) * (1.0 - tx) + float(elev[r0, c0 + 1]) * tx
            z1 = float(elev[r0 + 1, c0]) * (1.0 - tx) + float(elev[r0 + 1, c0 + 1]) * tx
            return z0 * (1.0 - ty) + z1 * ty

        return _from_build

    if terrain_sampler is None:
        return lambda _x, _y: 0.0

    # Support both scalar sampler(x, y) -> float and vectorized sampler(xy_Nx2) -> ndarray
    try:
        sig = inspect.signature(terrain_sampler)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        is_array_sampler = len(pos_params) == 1
    except (TypeError, ValueError):
        is_array_sampler = False

    if is_array_sampler:
        def _arr_wrap(x: float, y: float) -> float:
            res = terrain_sampler(np.array([[x, y]], dtype=np.float64))
            return float(res[0])

        return _arr_wrap

    def _scalar_wrap(x: float, y: float) -> float:
        val = float(terrain_sampler(x, y))
        return val if math.isfinite(val) else 0.0

    return _scalar_wrap


def _in_bounds(x: float, y: float, bounds: tuple[float, float, float, float] | None, margin: float = 0.5) -> bool:
    if bounds is None:
        return True
    x0, y0, x1, y1 = bounds
    return (x0 + margin) <= x <= (x1 - margin) and (y0 + margin) <= y <= (y1 - margin)


def _resample_polyline(pts: NDArray[np.float64], max_step_m: float = 5.0) -> NDArray[np.float64]:
    """Densify long straight segments so curbs & sidewalks hug terrain grading."""
    if pts.shape[0] < 2:
        return pts
    out: list[tuple[float, float]] = [(float(pts[0, 0]), float(pts[0, 1]))]
    for i in range(pts.shape[0] - 1):
        ax, ay = float(pts[i, 0]), float(pts[i, 1])
        bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
        elen = math.hypot(bx - ax, by - ay)
        if elen < 1e-4:
            continue
        steps = max(1, int(math.ceil(elen / max_step_m)))
        for s in range(1, steps + 1):
            t = s / steps
            out.append((ax + t * (bx - ax), ay + t * (by - ay)))
    return np.asarray(out, dtype=np.float64)


def _vertex_normals_for_side(pts: NDArray[np.float64], side: str) -> NDArray[np.float64]:
    """Return outward unit 2D normal at each vertex (away from carriageway)."""
    n = pts.shape[0]
    sign = 1.0 if side == "left" else -1.0
    norms = np.zeros((n, 2), dtype=np.float64)
    if n < 2:
        return norms
    diffs = np.diff(pts[:, :2], axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    safe_lens = np.where(lens < 1e-8, 1.0, lens)
    tans = diffs / safe_lens[:, None]
    left_seg = np.column_stack((-tans[:, 1], tans[:, 0])) * sign
    norms[0] = left_seg[0]
    norms[-1] = left_seg[-1]
    for i in range(1, n - 1):
        avg = left_seg[i - 1] + left_seg[i]
        alen = math.hypot(float(avg[0]), float(avg[1]))
        if alen < 1e-6:
            norms[i] = left_seg[i]
        else:
            # Clamp miter stretch on sharp bends to <= 1.6x
            dot = max(0.35, float(avg[0] * left_seg[i, 0] + avg[1] * left_seg[i, 1]) / alen)
            scale = min(1.6, 1.0 / dot)
            norms[i] = (avg / alen) * scale
    return norms


def _clip_line_against_geoms(
    line: LineString,
    tree: STRtree | None,
    geoms: Sequence[Polygon],
    *,
    min_len_m: float = 2.0,
) -> list[NDArray[np.float64]]:
    if line.is_empty or line.length < min_len_m:
        return []
    geom: Any = line
    if tree is not None and geoms:
        hits = tree.query(line)
        if len(hits) > 0:
            try:
                geom = line.difference(unary_union([geoms[int(i)] for i in hits]))
            except Exception:
                return []
    if geom.is_empty:
        return []
    out: list[NDArray[np.float64]] = []
    for part in getattr(geom, "geoms", [geom]):
        if part.geom_type == "LineString" and part.length >= min_len_m:
            coords = np.asarray(part.coords, dtype=np.float64)
            if coords.shape[0] >= 2:
                out.append(coords)
    return out


def _collect_keepouts_for_line(
    line: LineString,
    *,
    own_segment_id: str,
    cw_tree: STRtree | None,
    all_cw_geoms: Sequence[Polygon],
    cw_seg_ids: Sequence[str],
    extra_trees: Sequence[tuple[STRtree | None, Sequence[Polygon]]],
) -> list[Polygon]:
    """Query pre-built spatial trees once instead of rebuilding per edge."""
    keepouts: list[Polygon] = []
    if cw_tree is not None and all_cw_geoms:
        for i in cw_tree.query(line):
            idx = int(i)
            if cw_seg_ids[idx] != own_segment_id:
                keepouts.append(all_cw_geoms[idx])
    for tree, geoms in extra_trees:
        if tree is not None and geoms:
            for i in tree.query(line):
                keepouts.append(geoms[int(i)])
    return keepouts


def _clip_line_against_keepouts(
    line: LineString,
    keepouts: Sequence[Polygon],
    *,
    min_len_m: float = 2.0,
) -> list[NDArray[np.float64]]:
    if line.is_empty or line.length < min_len_m:
        return []
    geom: Any = line
    if keepouts:
        try:
            geom = line.difference(unary_union(list(keepouts)))
        except Exception:
            return []
    if geom.is_empty:
        return []
    out: list[NDArray[np.float64]] = []
    for part in getattr(geom, "geoms", [geom]):
        if part.geom_type == "LineString" and part.length >= min_len_m:
            coords = np.asarray(part.coords, dtype=np.float64)
            if coords.shape[0] >= 2:
                out.append(coords)
    return out


# --------------------------------------------------------------------------- #
# Chunk Collector
# --------------------------------------------------------------------------- #


class _ChunkBuilders:
    """Manages 500 m spatial chunk ``MeshBuilder`` triplets (LOD0, LOD1, Colmesh-1)."""

    def __init__(self, chunk_size_m: float) -> None:
        self.chunk_size_m = float(chunk_size_m)
        self.chunks: dict[tuple[int, int], tuple[MeshBuilder, MeshBuilder, MeshBuilder]] = {}

    def key_for(self, x: float, y: float) -> tuple[int, int]:
        return (math.floor(x / self.chunk_size_m), math.floor(y / self.chunk_size_m))

    def offset_for(self, key: tuple[int, int]) -> tuple[float, float]:
        return ((key[0] + 0.5) * self.chunk_size_m, (key[1] + 0.5) * self.chunk_size_m)

    def get(self, key: tuple[int, int]) -> tuple[MeshBuilder, MeshBuilder, MeshBuilder]:
        pair = self.chunks.get(key)
        if pair is None:
            pair = (MeshBuilder(), MeshBuilder(), MeshBuilder())
            self.chunks[key] = pair
        return pair


# --------------------------------------------------------------------------- #
# Geometry Emitters
# --------------------------------------------------------------------------- #


def _densify_curb_with_ramps(
    pts: NDArray[np.float64],
    *,
    max_step_m: float = 15.0,
    taper_start: bool = False,
    taper_end: bool = False,
    ramp_len_m: float = 1.25,
) -> tuple[NDArray[np.float64], list[float]]:
    """Resample curb polyline and insert ramp vertices for 0.15 m -> 0.02 m curb drops."""
    dense = _resample_polyline(pts, max_step_m=max_step_m)
    if dense.shape[0] < 2:
        return dense, [0.15] * dense.shape[0]

    deltas = np.diff(dense[:, :2], axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])
    eff_ramp = min(ramp_len_m, 0.30 * total_len) if total_len >= 2.6 else 0.0

    extra_s: list[float] = []
    if eff_ramp > 0.2:
        if taper_start and not any(abs(float(c) - eff_ramp) < 0.15 for c in cum):
            extra_s.append(eff_ramp)
        if taper_end and not any(abs(float(c) - (total_len - eff_ramp)) < 0.15 for c in cum):
            extra_s.append(total_len - eff_ramp)

    if extra_s:
        all_s = sorted({float(c) for c in cum}.union(extra_s))
        interp_pts = [
            (
                float(np.interp(s_val, cum, dense[:, 0])),
                float(np.interp(s_val, cum, dense[:, 1])),
            )
            for s_val in all_s
        ]
        dense = np.asarray(interp_pts, dtype=np.float64)
        s_vals = all_s
    else:
        s_vals = [float(c) for c in cum]

    h_full = 0.15
    h_drop = 0.02
    heights: list[float] = []
    for s_val in s_vals:
        hs = (
            h_drop + (h_full - h_drop) * min(1.0, s_val / eff_ramp)
            if (taper_start and eff_ramp > 0.2)
            else h_full
        )
        he = (
            h_drop + (h_full - h_drop) * min(1.0, max(0.0, total_len - s_val) / eff_ramp)
            if (taper_end and eff_ramp > 0.2)
            else h_full
        )
        heights.append(min(hs, he))
    return dense, heights


def _emit_curb_run(
    builders: _ChunkBuilders,
    pts: NDArray[np.float64],
    side: str,
    ground_z: Callable[[float, float], float],
    *,
    curb_offset_m: float = 0.20,
    taper_start: bool = False,
    taper_end: bool = False,
) -> int:
    """Emit a beveled precast concrete curb + 0.25 m concrete gutter apron (detail60, detail18, Colmesh-1)."""
    dense, h_curbs = _densify_curb_with_ramps(
        pts, max_step_m=15.0, taper_start=taper_start, taper_end=taper_end
    )
    if dense.shape[0] < 2:
        return 0
    norms = _vertex_normals_for_side(dense, side)

    # Hug curb tight to edge.curb_offset_m while extending a 0.25 m gutter apron
    # -0.20 m inward beneath the feathered DecalRoad edge (eliminating grass strips).
    off_out = max(0.18, min(0.40, float(curb_offset_m))) if curb_offset_m > 0.01 else 0.20
    off_bev = max(0.05, off_out - 0.12)
    off_in = max(0.0, off_bev - 0.06)
    off_gut_in = off_in - 0.22  # ~ -0.20 m inward under DecalRoad edge
    off_gut_out = off_in + 0.03  # 0.25 m total concrete gutter width
    skirt = 0.24

    mid_idx = dense.shape[0] // 2
    ckey = builders.key_for(float(dense[mid_idx, 0]), float(dense[mid_idx, 1]))
    ox, oy = builders.offset_for(ckey)
    lod0, lod1, col = builders.get(ckey)

    n = dense.shape[0]
    gzs = [ground_z(float(dense[i, 0]), float(dense[i, 1])) for i in range(n)]

    s_acc = 0.0
    tw, th = 2.0, 0.5
    is_left = side == "left"

    def _pt(i: int, off: float, dz: float) -> tuple[float, float, float]:
        wx = float(dense[i, 0] + norms[i, 0] * off)
        wy = float(dense[i, 1] + norms[i, 1] * off)
        return (wx - ox, wy - oy, gzs[i] + dz)

    # End caps so curb ends are watertight
    for cap_i, flip in ((0, True), (n - 1, False)):
        h_c = h_curbs[cap_i]
        a = _pt(cap_i, off_in, -skirt)
        b = _pt(cap_i, off_out, -skirt)
        c = _pt(cap_i, off_out, h_c)
        d = _pt(cap_i, off_bev, h_c)
        e = _pt(cap_i, off_in, -0.02)
        use_rev = flip if is_left else (not flip)
        if use_rev:
            lod0.add_quad(b, a, e, c, material="urb_curb_concrete")
            lod0.mesh.add_triangle(e, d, c, material="urb_curb_concrete")
        else:
            lod0.add_quad(a, b, c, e, material="urb_curb_concrete")
            lod0.mesh.add_triangle(e, c, d, material="urb_curb_concrete")

    for i in range(n - 1):
        elen = math.hypot(float(dense[i + 1, 0] - dense[i, 0]), float(dense[i + 1, 1] - dense[i, 1]))
        if elen < 0.05:
            continue
        u0 = s_acc / tw
        u1 = (s_acc + elen) / tw
        s_acc += elen

        h0, h1 = h_curbs[i], h_curbs[i + 1]
        gut_in0, gut_in1 = _pt(i, off_gut_in, -0.008), _pt(i + 1, off_gut_in, -0.008)
        gut_ou0, gut_ou1 = _pt(i, off_gut_out, 0.006), _pt(i + 1, off_gut_out, 0.006)
        in_f0, in_f1 = _pt(i, off_in, -0.01), _pt(i + 1, off_in, -0.01)
        bv_t0, bv_t1 = _pt(i, off_bev, h0), _pt(i + 1, off_bev, h1)
        ou_t0, ou_t1 = _pt(i, off_out, h0), _pt(i + 1, off_out, h1)
        ou_b0, ou_b1 = _pt(i, off_out, -skirt), _pt(i + 1, off_out, -skirt)

        def _strip(p0: tuple[float, float, float], p1: tuple[float, float, float], q1: tuple[float, float, float], q0: tuple[float, float, float], v0: float, v1: float, target: MeshBuilder, mat: str) -> None:
            if is_left:
                target.add_quad(p1, p0, q0, q1, uvs=((u1, v0), (u0, v0), (u0, v1), (u1, v1)), material=mat)
            else:
                target.add_quad(p0, p1, q1, q0, uvs=((u0, v0), (u1, v0), (u1, v1), (u0, v1)), material=mat)

        # Concrete gutter apron (-0.20 m inward beneath DecalRoad edge -> curb inner face)
        _strip(gut_in0, gut_in1, gut_ou1, gut_ou0, 0.25 / th, 0.50 / th, lod0, "urb_curb_concrete")
        _strip(gut_in0, gut_in1, gut_ou1, gut_ou0, 0.25 / th, 0.50 / th, lod1, "urb_curb_concrete")

        # LOD0: beveled road face + flat top + outer skirt
        _strip(in_f0, in_f1, bv_t1, bv_t0, 0.0, 0.25 / th, lod0, "urb_curb_concrete")
        _strip(bv_t0, bv_t1, ou_t1, ou_t0, 0.25 / th, 0.50 / th, lod0, "urb_curb_concrete")
        _strip(ou_t0, ou_t1, ou_b1, ou_b0, 0.50 / th, 1.0, lod0, "urb_curb_concrete")

        # LOD1: simplified road face + top
        _strip(in_f0, in_f1, bv_t1, bv_t0, 0.0, 0.25 / th, lod1, "urb_curb_concrete")
        _strip(bv_t0, bv_t1, ou_t1, ou_t0, 0.25 / th, 0.50 / th, lod1, "urb_curb_concrete")

        # Colmesh-1: single beveled curb ramp collider (halves curb colmesh tris)
        _strip(in_f0, in_f1, bv_t1, bv_t0, 0.0, 1.0, col, "colmesh")

    return 1


def _record_hardscape(stats: UrbanDressingStats | None, geom: Any, material: str) -> None:
    """Record emitted concrete or asphalt hardscape polygons on ``stats``."""
    if stats is None or geom is None or getattr(geom, "is_empty", True):
        return
    if material in {"urb_sidewalk_paving", "urb_curb_concrete", "urb_tactile_pad"}:
        target = stats.hardscape_concrete_polys
    elif material == "urb_courtyard_asphalt":
        target = stats.hardscape_asphalt_polys
    else:
        return
    for part in getattr(geom, "geoms", [geom]):
        if isinstance(part, Polygon) and not part.is_empty and part.area >= 0.25:
            target.append(part)


@dataclass(slots=True)
class _PreparedSidewalkSubrun:
    """Contiguous sidewalk sub-run prepared for corner-fillet matching before emission."""

    run_id: int
    segment_id: str
    side: str
    in_xy: NDArray[np.float64]
    out_xy: NDArray[np.float64]
    widths: NDArray[np.float64]
    start_connected: bool = False
    end_connected: bool = False

    @property
    def start_mid(self) -> tuple[float, float]:
        return (
            0.5 * float(self.in_xy[0, 0] + self.out_xy[0, 0]),
            0.5 * float(self.in_xy[0, 1] + self.out_xy[0, 1]),
        )

    @property
    def end_mid(self) -> tuple[float, float]:
        return (
            0.5 * float(self.in_xy[-1, 0] + self.out_xy[-1, 0]),
            0.5 * float(self.in_xy[-1, 1] + self.out_xy[-1, 1]),
        )

    @property
    def start_out_dir(self) -> tuple[float, float]:
        dx = float(self.in_xy[0, 0] - self.in_xy[1, 0])
        dy = float(self.in_xy[0, 1] - self.in_xy[1, 1])
        d = max(1e-6, math.hypot(dx, dy))
        return (dx / d, dy / d)

    @property
    def end_out_dir(self) -> tuple[float, float]:
        dx = float(self.in_xy[-1, 0] - self.in_xy[-2, 0])
        dy = float(self.in_xy[-1, 1] - self.in_xy[-2, 1])
        d = max(1e-6, math.hypot(dx, dy))
        return (dx / d, dy / d)


def _prepare_sidewalk_subruns(
    pts: NDArray[np.float64],
    side: str,
    *,
    segment_id: str = "",
    next_run_id: int = 0,
    blocker_tree: STRtree | None = None,
    blocker_geoms: Sequence[Polygon] = (),
    blocker_trees: Sequence[tuple[STRtree | None, Sequence[Polygon], Sequence[str] | None, str | None]] | None = None,
    building_tree: STRtree | None = None,
    building_geoms: Sequence[Polygon] = (),
    default_width_m: float = 1.90,
    curb_outer_offset_m: float = 0.20,
    max_step_m: float = 10.0,
    terrain_bounds: tuple[float, float, float, float] | None = None,
) -> list[_PreparedSidewalkSubrun]:
    """Compute width-clamped contiguous sidewalk sub-runs without yet emitting meshes."""
    dense = _resample_polyline(pts, max_step_m=max_step_m)
    if dense.shape[0] < 2:
        return []
    norms = _vertex_normals_for_side(dense, side)
    n = dense.shape[0]

    off_in = max(0.18, min(0.40, float(curb_outer_offset_m))) if curb_outer_offset_m > 0.01 else 0.20
    widths = np.full(n, default_width_m, dtype=np.float64)

    # Clamp local sidewalk width so it never encroaches into buildings or adjacent roads
    for i in range(n):
        ix = float(dense[i, 0] + norms[i, 0] * off_in)
        iy = float(dense[i, 1] + norms[i, 1] * off_in)
        nx, ny = float(norms[i, 0]), float(norms[i, 1])
        probe_line = LineString([(ix, iy), (ix + nx * default_width_m, iy + ny * default_width_m)])
        origin_pt = Point(ix, iy)
        mid_pt = Point(ix + nx * 0.5, iy + ny * 0.5)

        w_lim = default_width_m
        if building_tree is not None and building_geoms:
            for b_idx in building_tree.query(probe_line.buffer(0.25)):
                bp = building_geoms[int(b_idx)]
                d = float(bp.distance(origin_pt))
                if d < w_lim + 0.25:
                    w_lim = min(w_lim, max(0.0, d - 0.25))
        if blocker_trees is not None:
            blocked = False
            for b_tree, b_geoms, b_ids, own_sid in blocker_trees:
                if b_tree is None or not b_geoms:
                    continue
                for r_idx in b_tree.query(probe_line):
                    idx_r = int(r_idx)
                    if b_ids is not None and own_sid is not None and b_ids[idx_r] == own_sid:
                        continue
                    rp = b_geoms[idx_r]
                    if rp.intersects(mid_pt):
                        w_lim = 0.0
                        blocked = True
                        break
                    d = float(rp.distance(origin_pt))
                    if d < w_lim:
                        w_lim = min(w_lim, max(0.0, d - 0.10))
                if blocked:
                    break
        elif blocker_tree is not None and blocker_geoms:
            for r_idx in blocker_tree.query(probe_line):
                rp = blocker_geoms[int(r_idx)]
                if rp.intersects(mid_pt):
                    w_lim = 0.0
                    break
                d = float(rp.distance(origin_pt))
                if d < w_lim:
                    w_lim = min(w_lim, max(0.0, d - 0.10))
        widths[i] = w_lim

    in_xy = np.column_stack((dense[:, 0] + norms[:, 0] * off_in, dense[:, 1] + norms[:, 1] * off_in))
    out_xy = np.column_stack((in_xy[:, 0] + norms[:, 0] * widths, in_xy[:, 1] + norms[:, 1] * widths))

    subruns: list[_PreparedSidewalkSubrun] = []
    span_start: int | None = None
    rid = next_run_id
    for i in range(n - 1):
        elen = math.hypot(float(dense[i + 1, 0] - dense[i, 0]), float(dense[i + 1, 1] - dense[i, 1]))
        ok = min(widths[i], widths[i + 1]) >= 0.55 and elen >= 0.1
        if ok and span_start is None:
            span_start = i
        elif not ok and span_start is not None:
            if i > span_start:
                sub_in = in_xy[span_start : i + 1]
                sub_out = out_xy[span_start : i + 1]
                sub_w = widths[span_start : i + 1]
                if terrain_bounds is None or _in_bounds(
                    float(sub_in[:, 0].mean()), float(sub_in[:, 1].mean()), terrain_bounds, margin=1.5
                ):
                    subruns.append(_PreparedSidewalkSubrun(rid, segment_id, side, sub_in, sub_out, sub_w))
                    rid += 1
            span_start = None
    if span_start is not None and (n - 1) > span_start:
        sub_in = in_xy[span_start:n]
        sub_out = out_xy[span_start:n]
        sub_w = widths[span_start:n]
        if terrain_bounds is None or _in_bounds(
            float(sub_in[:, 0].mean()), float(sub_in[:, 1].mean()), terrain_bounds, margin=1.5
        ):
            subruns.append(_PreparedSidewalkSubrun(rid, segment_id, side, sub_in, sub_out, sub_w))
    return subruns


def _densify_sidewalk_with_ramps(
    subrun: _PreparedSidewalkSubrun,
    *,
    taper_start: bool,
    taper_end: bool,
    tactile_start: bool,
    tactile_end: bool,
    ramp_len_m: float = 1.50,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Insert arc-length stations for 1.5 m dropped-curb ramps and 0.5 m tactile warning strips."""
    in_xy = subrun.in_xy
    out_xy = subrun.out_xy
    widths = subrun.widths
    center_xy = 0.5 * (in_xy + out_xy)
    deltas = np.diff(center_xy, axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])
    if total_len < 0.2:
        return in_xy, out_xy, widths, cum

    eff_ramp = min(ramp_len_m, 0.35 * total_len) if total_len >= 1.2 else 0.0
    extra_s: list[float] = []
    if eff_ramp > 0.2:
        if taper_start:
            extra_s.append(eff_ramp)
        if taper_end:
            extra_s.append(total_len - eff_ramp)
    if total_len >= 1.5:
        if tactile_start:
            extra_s.extend((0.15, 0.65))
        if tactile_end:
            extra_s.extend((total_len - 0.65, total_len - 0.15))

    filtered = [s for s in extra_s if 0.02 < s < total_len - 0.02 and not any(abs(float(c) - s) < 0.04 for c in cum)]
    if not filtered:
        return in_xy, out_xy, widths, cum

    all_s = sorted({float(c) for c in cum}.union(filtered))
    new_in = np.column_stack((np.interp(all_s, cum, in_xy[:, 0]), np.interp(all_s, cum, in_xy[:, 1])))
    new_out = np.column_stack((np.interp(all_s, cum, out_xy[:, 0]), np.interp(all_s, cum, out_xy[:, 1])))
    new_w = np.interp(all_s, cum, widths)
    return new_in, new_out, new_w, np.asarray(all_s, dtype=np.float64)


def _emit_prepared_sidewalk_subrun(
    builders: _ChunkBuilders,
    subrun: _PreparedSidewalkSubrun,
    ground_z: Callable[[float, float], float],
    *,
    tactile_start: bool = False,
    tactile_end: bool = False,
    stats: UrbanDressingStats | None = None,
) -> int:
    """Emit one prepared sidewalk sub-run with smooth 1.5 m dropped-curb end ramps & tactile strips."""
    taper_start = not subrun.start_connected
    taper_end = not subrun.end_connected
    in_xy, out_xy, widths, s_arr = _densify_sidewalk_with_ramps(
        subrun,
        taper_start=taper_start,
        taper_end=taper_end,
        tactile_start=tactile_start,
        tactile_end=tactile_end,
    )
    n = in_xy.shape[0]
    if n < 2:
        return 0
    total_len = float(s_arr[-1])
    if total_len < 0.2:
        return 0
    eff_ramp = min(1.50, 0.35 * total_len) if total_len >= 1.2 else 0.0

    mid_idx = n // 2
    ckey = builders.key_for(float(in_xy[mid_idx, 0]), float(in_xy[mid_idx, 1]))
    ox, oy = builders.offset_for(ckey)
    lod0, lod1, _ = builders.get(ckey)

    in_pts: list[tuple[float, float, float]] = []
    out_pts: list[tuple[float, float, float]] = []
    in_skirts: list[tuple[float, float, float]] = []
    out_skirts: list[tuple[float, float, float]] = []
    for i in range(n):
        ix, iy = float(in_xy[i, 0]), float(in_xy[i, 1])
        ox_w, oy_w = float(out_xy[i, 0]), float(out_xy[i, 1])
        gz_in = ground_z(ix, iy)
        gz_out = ground_z(ox_w, oy_w)
        gz_mid = ground_z(0.5 * (ix + ox_w), 0.5 * (iy + oy_w))

        z_in_full = max(gz_in, gz_mid - 0.03) + 0.155
        z_out_full = max(gz_in - 0.22, min(gz_in + 0.22, max(gz_out, gz_mid - 0.03))) + 0.140
        z_drop_in = gz_in + 0.015
        z_drop_out = gz_out + 0.015

        t_ramp = 1.0
        s_val = float(s_arr[i])
        if eff_ramp > 0.2:
            if taper_start:
                t_ramp = min(t_ramp, min(1.0, s_val / eff_ramp))
            if taper_end:
                t_ramp = min(t_ramp, min(1.0, max(0.0, total_len - s_val) / eff_ramp))

        z_in = z_drop_in + (z_in_full - z_drop_in) * t_ramp
        z_out = z_drop_out + (z_out_full - z_drop_out) * t_ramp
        in_pts.append((ix - ox, iy - oy, z_in))
        out_pts.append((ox_w - ox, oy_w - oy, z_out))
        in_skirts.append((ix - ox, iy - oy, gz_in - 0.26))
        out_skirts.append((ox_w - ox, oy_w - oy, min(gz_out, z_out) - 0.28))

    tw = 2.5
    is_left = subrun.side == "left"
    s_acc = 0.0
    emitted = 0

    for i in range(n - 1):
        elen = math.hypot(
            float(0.5 * (in_xy[i + 1, 0] + out_xy[i + 1, 0]) - 0.5 * (in_xy[i, 0] + out_xy[i, 0])),
            float(0.5 * (in_xy[i + 1, 1] + out_xy[i + 1, 1]) - 0.5 * (in_xy[i, 1] + out_xy[i, 1])),
        )
        if elen < 0.05:
            continue
        u0 = s_acc / tw
        u1 = (s_acc + elen) / tw
        s_acc += elen
        v_w = 0.5 * float(widths[i] + widths[i + 1]) / tw

        a0, a1 = in_pts[i], in_pts[i + 1]
        b0, b1 = out_pts[i], out_pts[i + 1]
        as0, as1 = in_skirts[i], in_skirts[i + 1]
        bs0, bs1 = out_skirts[i], out_skirts[i + 1]

        if is_left:
            lod0.add_quad(a0, a1, b1, b0, uvs=((u0, 0.0), (u1, 0.0), (u1, v_w), (u0, v_w)), material="urb_sidewalk_paving")
            lod1.add_quad(a0, a1, b1, b0, uvs=((u0, 0.0), (u1, 0.0), (u1, v_w), (u0, v_w)), material="urb_sidewalk_paving")
            lod0.add_quad(bs0, bs1, b1, b0, uvs=((u0, 0.0), (u1, 0.0), (u1, 0.2), (u0, 0.2)), material="urb_sidewalk_paving")
            lod0.add_quad(a0, a1, as1, as0, uvs=((u0, 0.0), (u1, 0.0), (u1, 0.2), (u0, 0.2)), material="urb_sidewalk_paving")
        else:
            lod0.add_quad(a1, a0, b0, b1, uvs=((u1, 0.0), (u0, 0.0), (u0, v_w), (u1, v_w)), material="urb_sidewalk_paving")
            lod1.add_quad(a1, a0, b0, b1, uvs=((u1, 0.0), (u0, 0.0), (u0, v_w), (u1, v_w)), material="urb_sidewalk_paving")
            lod0.add_quad(bs1, bs0, b0, b1, uvs=((u1, 0.0), (u0, 0.0), (u0, 0.2), (u1, 0.2)), material="urb_sidewalk_paving")
            lod0.add_quad(a1, a0, as0, as1, uvs=((u1, 0.0), (u0, 0.0), (u0, 0.2), (u1, 0.2)), material="urb_sidewalk_paving")

        # Emit 0.5 m yellow tactile warning strip on tapered sidewalk ends near crosswalks
        s_mid = 0.5 * float(s_arr[i] + s_arr[i + 1])
        in_tac = (
            (tactile_start and total_len >= 1.5 and 0.14 <= s_mid <= 0.66)
            or (tactile_end and total_len >= 1.5 and (total_len - 0.66) <= s_mid <= (total_len - 0.14))
        )
        if in_tac:
            ta0 = (a0[0], a0[1], a0[2] + 0.008)
            ta1 = (a1[0], a1[1], a1[2] + 0.008)
            tb0 = (b0[0], b0[1], b0[2] + 0.008)
            tb1 = (b1[0], b1[1], b1[2] + 0.008)
            t_uv = ((0.0, 0.0), (elen, 0.0), (elen, float(widths[i])), (0.0, float(widths[i])))
            if is_left:
                lod0.add_quad(ta0, ta1, tb1, tb0, uvs=t_uv, material="urb_tactile_pad")
            else:
                lod0.add_quad(ta1, ta0, tb0, tb1, uvs=t_uv, material="urb_tactile_pad")
        emitted += 1

    if emitted > 0 and stats is not None:
        try:
            ring_xy = np.vstack((in_xy, out_xy[::-1]))
            sw_poly = Polygon(ring_xy)
            if not sw_poly.is_valid:
                sw_poly = sw_poly.buffer(0)
            _record_hardscape(stats, sw_poly, "urb_sidewalk_paving")
        except Exception:
            pass
    return 1 if emitted > 0 else 0


def _emit_sidewalk_run(
    builders: _ChunkBuilders,
    pts: NDArray[np.float64],
    side: str,
    ground_z: Callable[[float, float], float],
    *,
    blocker_tree: STRtree | None = None,
    blocker_geoms: Sequence[Polygon] = (),
    blocker_trees: Sequence[tuple[STRtree | None, Sequence[Polygon], Sequence[str] | None, str | None]] | None = None,
    building_tree: STRtree | None = None,
    building_geoms: Sequence[Polygon] = (),
    default_width_m: float = 1.90,
    curb_outer_offset_m: float = 0.20,
    max_step_m: float = 10.0,
) -> int:
    """Emit a terrain-hugging concrete sidewalk strip with downward skirt."""
    subruns = _prepare_sidewalk_subruns(
        pts,
        side,
        blocker_tree=blocker_tree,
        blocker_geoms=blocker_geoms,
        blocker_trees=blocker_trees,
        building_tree=building_tree,
        building_geoms=building_geoms,
        default_width_m=default_width_m,
        curb_outer_offset_m=curb_outer_offset_m,
        max_step_m=max_step_m,
    )
    emitted = 0
    for sr in subruns:
        emitted += _emit_prepared_sidewalk_subrun(builders, sr, ground_z)
    return 1 if emitted > 0 else 0


def _emit_sidewalk_corner_fillets(
    builders: _ChunkBuilders,
    subruns: list[_PreparedSidewalkSubrun],
    ground_z: Callable[[float, float], float],
    *,
    cw_tree: STRtree | None,
    all_cw_geoms: Sequence[Polygon],
    bridge_tree: STRtree | None,
    bridge_geoms: Sequence[Polygon],
    building_tree: STRtree | None,
    building_geoms: Sequence[Polygon],
    sidewalk_points: list[tuple[float, float]],
    stats: UrbanDressingStats,
    terrain_bounds: tuple[float, float, float, float] | None = None,
) -> int:
    """Connect nearby sidewalk run endpoints (1.0..18.0 m) around corners with smooth paving."""
    if len(subruns) < 2:
        return 0

    endpoints: list[tuple[int, bool, tuple[float, float], tuple[float, float], float]] = []
    for idx, sr in enumerate(subruns):
        endpoints.append((idx, False, sr.start_mid, sr.start_out_dir, float(sr.widths[0])))
        endpoints.append((idx, True, sr.end_mid, sr.end_out_dir, float(sr.widths[-1])))

    def _is_conn(ep_idx: int) -> bool:
        sr_idx, is_end, _, _, _ = endpoints[ep_idx]
        return subruns[sr_idx].end_connected if is_end else subruns[sr_idx].start_connected

    def _mark_conn(ep_idx: int) -> None:
        sr_idx, is_end, _, _, _ = endpoints[ep_idx]
        if is_end:
            subruns[sr_idx].end_connected = True
        else:
            subruns[sr_idx].start_connected = True

    # 1. Mark flush junctions (< 1.0 m) where adjacent segments meet seamlessly
    n_ep = len(endpoints)
    for i in range(n_ep):
        sr_i, _, mid_i, dir_i, _ = endpoints[i]
        for j in range(i + 1, n_ep):
            sr_j, _, mid_j, dir_j, _ = endpoints[j]
            if sr_i == sr_j:
                continue
            d = math.hypot(mid_j[0] - mid_i[0], mid_j[1] - mid_i[1])
            if d < 1.0:
                dot_dirs = dir_i[0] * dir_j[0] + dir_i[1] * dir_j[1]
                if dot_dirs < -0.25 or d < 0.45:
                    _mark_conn(i)
                    _mark_conn(j)

    # 2. Candidate corner connectors 1.0..18.0 m apart
    candidates: list[tuple[float, int, int]] = []
    for i in range(n_ep):
        if _is_conn(i):
            continue
        sr_i, _, mid_i, dir_i, _ = endpoints[i]
        for j in range(i + 1, n_ep):
            if _is_conn(j):
                continue
            sr_j, _, mid_j, dir_j, _ = endpoints[j]
            if sr_i == sr_j:
                continue
            if subruns[sr_i].segment_id == subruns[sr_j].segment_id and subruns[sr_i].side != subruns[sr_j].side:
                continue
            dx, dy = mid_j[0] - mid_i[0], mid_j[1] - mid_i[1]
            d = math.hypot(dx, dy)
            if not (1.0 <= d <= 18.0):
                continue
            ux, uy = dx / d, dy / d
            # Outward tangents must advance toward the corner rather than U-turning around a dead end
            if (dir_i[0] * ux + dir_i[1] * uy) < 0.20:
                continue
            if (dir_j[0] * (-ux) + dir_j[1] * (-uy)) < 0.20:
                continue
            candidates.append((d, i, j))

    candidates.sort(key=lambda item: item[0])
    blk_geoms = list(all_cw_geoms) + list(bridge_geoms)
    blk_tree = STRtree(blk_geoms) if blk_geoms else None
    emitted = 0

    for d, i, j in candidates:
        if _is_conn(i) or _is_conn(j):
            continue
        _, _, mid_a, dir_a, w_a = endpoints[i]
        _, _, mid_b, dir_b, w_b = endpoints[j]
        if not _in_bounds(0.5 * (mid_a[0] + mid_b[0]), 0.5 * (mid_a[1] + mid_b[1]), terrain_bounds, margin=1.5):
            continue

        h = min(6.5, 0.45 * d)
        p0 = np.array(mid_a, dtype=np.float64)
        p1 = p0 + np.array(dir_a, dtype=np.float64) * h
        p3 = np.array(mid_b, dtype=np.float64)
        p2 = p3 + np.array(dir_b, dtype=np.float64) * h
        ts = np.linspace(0.0, 1.0, 7)[:, None]
        omt = 1.0 - ts
        arc_pts = (omt ** 3) * p0 + 3.0 * (omt ** 2) * ts * p1 + 3.0 * omt * (ts ** 2) * p2 + (ts ** 3) * p3
        arc_line = LineString(arc_pts)

        if cw_tree is not None and any(all_cw_geoms[int(k)].intersects(arc_line) for k in cw_tree.query(arc_line)):
            continue
        if bridge_tree is not None and any(bridge_geoms[int(k)].intersects(arc_line) for k in bridge_tree.query(arc_line)):
            continue
        if building_tree is not None and any(building_geoms[int(k)].intersects(arc_line) for k in building_tree.query(arc_line)):
            continue

        ext_pts = np.vstack((p0 - np.array(dir_a) * 0.15, arc_pts, p3 - np.array(dir_b) * 0.15))
        nrms = _vertex_normals_for_side(ext_pts, "left")
        hws = 0.5 * np.linspace(w_a, w_b, ext_pts.shape[0])[:, None]
        left_e = ext_pts + nrms * hws
        right_e = ext_pts - nrms * hws
        fillet_poly: Any = Polygon(np.vstack((left_e, right_e[::-1])))
        if not fillet_poly.is_valid:
            fillet_poly = fillet_poly.buffer(0)
        fillet_poly = _clip_apron_against(
            fillet_poly,
            building_tree=building_tree,
            building_geoms=building_geoms,
            blocker_tree=blk_tree,
            blockers=blk_geoms,
            building_margin_m=0.08,
            blocker_margin_m=0.08,
        )

        pt_a, pt_b = Point(mid_a), Point(mid_b)
        connected_here = False
        for part in getattr(fillet_poly, "geoms", [fillet_poly]):
            if (
                isinstance(part, Polygon)
                and part.area >= 1.0
                and part.distance(pt_a) <= 0.85
                and part.distance(pt_b) <= 0.85
            ):
                if _emit_polygon_apron(
                    builders,
                    part,
                    "urb_sidewalk_paving",
                    ground_z,
                    lift_m=0.145,
                    skirt_m=0.28,
                    tile_size_m=2.5,
                    include_lod1=True,
                    stats=stats,
                ):
                    connected_here = True
        if connected_here:
            for ap in arc_pts:
                sidewalk_points.append((float(ap[0]), float(ap[1])))
            _mark_conn(i)
            _mark_conn(j)
            emitted += 1
    return emitted


def _emit_bus_stop_pad(
    builders: _ChunkBuilders,
    *,
    cx: float,
    cy: float,
    tangent_xy: tuple[float, float],
    side: str,
    length_m: float,
    depth_m: float,
    ground_z: Callable[[float, float], float],
    carriageway_tree: STRtree | None,
    carriageway_geoms: Sequence[Polygon],
    out_pads: list[tuple[Polygon, float, float]] | None = None,
    stats: UrbanDressingStats | None = None,
) -> int:
    """Emit a concrete bus stop boarding pad + tactile strip."""
    tx, ty = tangent_xy
    tlen = math.hypot(tx, ty)
    if tlen < 1e-6:
        return 0
    tx, ty = tx / tlen, ty / tlen
    ox_n, oy_n = (-ty, tx) if side == "left" else (ty, -tx)

    pad_cx = cx + ox_n * 0.05
    pad_cy = cy + oy_n * 0.05
    hl = 0.5 * length_m
    hd = 0.5 * max(2.8, depth_m)

    corners_xy = [
        (pad_cx - tx * hl - ox_n * hd, pad_cy - ty * hl - oy_n * hd),
        (pad_cx + tx * hl - ox_n * hd, pad_cy + ty * hl - oy_n * hd),
        (pad_cx + tx * hl + ox_n * hd, pad_cy + ty * hl + oy_n * hd),
        (pad_cx - tx * hl + ox_n * hd, pad_cy - ty * hl + oy_n * hd),
    ]
    pad_poly = Polygon(corners_xy)
    if carriageway_tree is not None and carriageway_geoms:
        hits = carriageway_tree.query(pad_poly)
        if any(carriageway_geoms[int(i)].intersects(pad_poly) for i in hits):
            pad_cx += ox_n * 0.55
            pad_cy += oy_n * 0.55
            corners_xy = [
                (pad_cx - tx * hl - ox_n * hd, pad_cy - ty * hl - oy_n * hd),
                (pad_cx + tx * hl - ox_n * hd, pad_cy + ty * hl - oy_n * hd),
                (pad_cx + tx * hl + ox_n * hd, pad_cy + ty * hl + oy_n * hd),
                (pad_cx - tx * hl + ox_n * hd, pad_cy - ty * hl + oy_n * hd),
            ]
            pad_poly = Polygon(corners_xy)
            hits2 = carriageway_tree.query(pad_poly)
            if any(carriageway_geoms[int(i)].intersects(pad_poly) for i in hits2):
                pad_cx += ox_n * 0.65
                pad_cy += oy_n * 0.65
                corners_xy = [
                    (pad_cx - tx * hl - ox_n * hd, pad_cy - ty * hl - oy_n * hd),
                    (pad_cx + tx * hl - ox_n * hd, pad_cy + ty * hl - oy_n * hd),
                    (pad_cx + tx * hl + ox_n * hd, pad_cy + ty * hl + oy_n * hd),
                    (pad_cx - tx * hl + ox_n * hd, pad_cy - ty * hl + oy_n * hd),
                ]
                pad_poly = Polygon(corners_xy)
                hits3 = carriageway_tree.query(pad_poly)
                if any(carriageway_geoms[int(i)].intersects(pad_poly) for i in hits3):
                    return 0

    ckey = builders.key_for(pad_cx, pad_cy)
    ox, oy = builders.offset_for(ckey)
    lod0, lod1, _ = builders.get(ckey)

    gzs = [ground_z(px, py) for px, py in corners_xy]
    z_top = [gz + 0.148 for gz in gzs]
    z_bot = [gz - 0.28 for gz in gzs]

    area2 = (
        (corners_xy[1][0] - corners_xy[0][0]) * (corners_xy[2][1] - corners_xy[0][1])
        - (corners_xy[2][0] - corners_xy[0][0]) * (corners_xy[1][1] - corners_xy[0][1])
    )
    if area2 < 0:
        corners_xy = corners_xy[::-1]
        z_top = z_top[::-1]
        z_bot = z_bot[::-1]

    top_pts = [(px - ox, py - oy, zt) for (px, py), zt in zip(corners_xy, z_top, strict=True)]
    bot_pts = [(px - ox, py - oy, zb) for (px, py), zb in zip(corners_xy, z_bot, strict=True)]
    uv_pad = ((0.0, 0.0), (length_m / 2.5, 0.0), (length_m / 2.5, depth_m / 2.5), (0.0, depth_m / 2.5))

    lod0.add_quad(top_pts[0], top_pts[1], top_pts[2], top_pts[3], uvs=uv_pad, material="urb_sidewalk_paving")
    lod1.add_quad(top_pts[0], top_pts[1], top_pts[2], top_pts[3], uvs=uv_pad, material="urb_sidewalk_paving")

    for k in range(4):
        kn = (k + 1) % 4
        lod0.add_quad(bot_pts[k], bot_pts[kn], top_pts[kn], top_pts[k], material="urb_sidewalk_paving")

    tac_d = 0.42
    tac_cx = pad_cx - ox_n * (hd - 0.12 - tac_d * 0.5)
    tac_cy = pad_cy - oy_n * (hd - 0.12 - tac_d * 0.5)
    tac_l = max(2.0, length_m - 0.4) * 0.5
    tac_hd = tac_d * 0.5
    t_xy = [
        (tac_cx - tx * tac_l - ox_n * tac_hd, tac_cy - ty * tac_l - oy_n * tac_hd),
        (tac_cx + tx * tac_l - ox_n * tac_hd, tac_cy + ty * tac_l - oy_n * tac_hd),
        (tac_cx + tx * tac_l + ox_n * tac_hd, tac_cy + ty * tac_l + oy_n * tac_hd),
        (tac_cx - tx * tac_l + ox_n * tac_hd, tac_cy - ty * tac_l + oy_n * tac_hd),
    ]
    t_area2 = (t_xy[1][0] - t_xy[0][0]) * (t_xy[2][1] - t_xy[0][1]) - (t_xy[2][0] - t_xy[0][0]) * (t_xy[1][1] - t_xy[0][1])
    if t_area2 < 0:
        t_xy = t_xy[::-1]
    t_pts = [(px - ox, py - oy, ground_z(px, py) + 0.160) for px, py in t_xy]
    lod0.add_quad(t_pts[0], t_pts[1], t_pts[2], t_pts[3], uvs=((0.0, 0.0), (tac_l * 2.0, 0.0), (tac_l * 2.0, 1.0), (0.0, 1.0)), material="urb_tactile_pad")
    _record_hardscape(stats, pad_poly, "urb_sidewalk_paving")
    if out_pads is not None:
        out_pads.append((pad_poly, pad_cx, pad_cy))
    return 1


def _emit_bus_shelter(
    builders: _ChunkBuilders,
    *,
    pad_cx: float,
    pad_cy: float,
    pad_depth_m: float,
    tx: float,
    ty: float,
    side: str,
    ground_z: Callable[[float, float], float],
    building_tree: STRtree | None,
    building_geoms: Sequence[Polygon],
    cw_tree: STRtree | None,
    all_cw_geoms: Sequence[Polygon],
    bridge_tree: STRtree | None,
    bridge_geoms: Sequence[Polygon],
    crosswalk_tree: STRtree | None,
    crosswalk_geoms: Sequence[Polygon],
    furniture_pts: list[tuple[float, float]],
    stats: UrbanDressingStats,
) -> bool:
    """Emit a lightweight procedural Russian steel-and-glass bus shelter on a clear bus pad."""
    tlen = math.hypot(tx, ty)
    if tlen < 1e-6:
        return False
    utx, uty = tx / tlen, ty / tlen
    # Orient local frame so +normal (-sh_ty, sh_tx) always points AWAY from road
    sh_tx, sh_ty = (utx, uty) if side == "left" else (-utx, -uty)
    ox_n, oy_n = -sh_ty, sh_tx

    hd = 0.5 * max(2.8, pad_depth_m)
    sh_cx = pad_cx + ox_n * max(0.32, hd - 0.80)
    sh_cy = pad_cy + oy_n * max(0.32, hd - 0.80)
    sh_poly = _oriented_rect_poly(sh_cx, sh_cy, sh_tx, sh_ty, hl=1.88, hw=0.76)

    if building_tree is not None and any(building_geoms[int(i)].buffer(0.25).intersects(sh_poly) for i in building_tree.query(sh_poly.buffer(0.30))):
        return False
    if cw_tree is not None and any(all_cw_geoms[int(i)].buffer(0.30).intersects(sh_poly) for i in cw_tree.query(sh_poly.buffer(0.35))):
        return False
    if bridge_tree is not None and any(bridge_geoms[int(i)].intersects(sh_poly) for i in bridge_tree.query(sh_poly)):
        return False
    if crosswalk_tree is not None and any(crosswalk_geoms[int(i)].buffer(0.40).intersects(sh_poly) for i in crosswalk_tree.query(sh_poly.buffer(0.45))):
        return False

    ckey = builders.key_for(sh_cx, sh_cy)
    ox, oy = builders.offset_for(ckey)
    lod0, lod1, col = builders.get(ckey)
    gz = ground_z(sh_cx, sh_cy) + 0.145
    lx, ly = sh_cx - ox, sh_cy - oy

    steel_uv = (0.0, 0.0, 1.0, 0.44)
    glass_uv = (0.0, 0.465, 1.0, 0.535)

    # 4 steel columns with Colmesh-1 on columns only
    for sx in (-1.70, 1.70):
        for sy in (-0.56, 0.60):
            cx_c = lx + sx * sh_tx + sy * ox_n
            cy_c = ly + sx * sh_ty + sy * oy_n
            _append_oriented_box(lod0, cx=cx_c, cy=cy_c, z0=gz - 0.18, z1=gz + 2.24, hl=0.04, hw=0.04, tx=sh_tx, ty=sh_ty, material="urb_ped_guardrail", uv_rect=steel_uv)
            _append_oriented_box(col, cx=cx_c, cy=cy_c, z0=gz - 0.18, z1=gz + 2.24, hl=0.04, hw=0.04, tx=sh_tx, ty=sh_ty, material="colmesh")

    # Steel canopy roof (LOD0 + LOD1, no Colmesh)
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz + 2.24, z1=gz + 2.35, hl=1.88, hw=0.76, tx=sh_tx, ty=sh_ty, material="urb_ped_guardrail", uv_rect=steel_uv, include_bottom=True)
    _append_oriented_box(lod1, cx=lx, cy=ly, z0=gz + 2.22, z1=gz + 2.36, hl=1.88, hw=0.76, tx=sh_tx, ty=sh_ty, material="urb_curb_concrete", include_bottom=True)

    # Tempered glass rear & side windbreak panels (LOD0 only, no Colmesh)
    _append_oriented_box(lod0, cx=lx + 0.60 * ox_n, cy=ly + 0.60 * oy_n, z0=gz + 0.24, z1=gz + 2.18, hl=1.64, hw=0.015, tx=sh_tx, ty=sh_ty, material="urb_ped_guardrail", uv_rect=glass_uv)
    for sx in (-1.70, 1.70):
        _append_oriented_box(lod0, cx=lx + sx * sh_tx + 0.02 * ox_n, cy=ly + sx * sh_ty + 0.02 * oy_n, z0=gz + 0.24, z1=gz + 2.18, hl=0.015, hw=0.54, tx=sh_tx, ty=sh_ty, material="urb_ped_guardrail", uv_rect=glass_uv)

    # Bench inside shelter (backrest toward +ox_n rear glass, facing road) + trash urn beside shelter
    bx = sh_cx - ox_n * 0.08
    by = sh_cy - oy_n * 0.08
    _emit_urban_bench(builders, x=bx, y=by, tx=sh_tx, ty=sh_ty, ground_z=lambda px, py: ground_z(px, py) + 0.14)
    furniture_pts.append((bx, by))
    stats.benches += 1

    ux = sh_cx + sh_tx * 2.15 - ox_n * 0.12
    uy = sh_cy + sh_ty * 2.15 - oy_n * 0.12
    if cw_tree is None or not any(all_cw_geoms[int(i)].distance(Point(ux, uy)) < 0.6 for i in cw_tree.query(Point(ux, uy).buffer(0.7))):
        _emit_trash_bin(builders, x=ux, y=uy, tx=sh_tx, ty=sh_ty, ground_z=lambda px, py: ground_z(px, py) + 0.14)
        furniture_pts.append((ux, uy))
        stats.trash_bins += 1

    stats.bus_shelters += 1
    return True


def _emit_polygon_apron(
    builders: _ChunkBuilders,
    poly: Polygon,
    material: str,
    ground_z: Callable[[float, float], float],
    *,
    lift_m: float = 0.045,
    skirt_m: float = 0.28,
    tile_size_m: float = 4.0,
    include_lod1: bool = True,
    stats: UrbanDressingStats | None = None,
) -> bool:
    """Emit a ground-hugging paved apron or entry walkway polygon."""
    if poly.is_empty or poly.area < 1.2:
        return False
    rep = poly.representative_point()
    ckey = builders.key_for(float(rep.x), float(rep.y))
    ox, oy = builders.offset_for(ckey)
    lod0, lod1, _ = builders.get(ckey)

    offset_arr = np.array([ox, oy], dtype=np.float64)
    ext = np.asarray(poly.exterior.coords, dtype=np.float64) - offset_arr
    holes = [np.asarray(h.coords, dtype=np.float64) - offset_arr for h in poly.interiors]
    local_poly = Polygon(ext, holes)
    if not local_poly.is_valid:
        local_poly = local_poly.buffer(0)
    if local_poly.is_empty or local_poly.area < 1.2:
        return False

    eff_lift = max(float(lift_m), 0.065)

    def _lift_top(lx: float, ly: float) -> float:
        return ground_z(lx + ox, ly + oy) + eff_lift

    def _emit_grid_cell_quad(x0: float, y0: float, x1: float, y1: float, target: MeshBuilder) -> None:
        q0 = (x0, y0, _lift_top(x0, y0))
        q1 = (x1, y0, _lift_top(x1, y0))
        q2 = (x1, y1, _lift_top(x1, y1))
        q3 = (x0, y1, _lift_top(x0, y1))
        uvs = (
            (x0 / tile_size_m, y0 / tile_size_m),
            (x1 / tile_size_m, y0 / tile_size_m),
            (x1 / tile_size_m, y1 / tile_size_m),
            (x0 / tile_size_m, y1 / tile_size_m),
        )
        target.add_quad(q0, q1, q2, q3, uvs=uvs, material=material)

    emitted_any = False
    grid_step_m = 2.5
    for sub in getattr(local_poly, "geoms", [local_poly]):
        if not isinstance(sub, Polygon) or sub.is_empty or sub.area < 1.0:
            continue
        minx, miny, maxx, maxy = sub.bounds
        if (maxx - minx) > 3.2 or (maxy - miny) > 3.2:
            prep_sub = shp_prep(sub)
            nx_cells = max(1, min(64, math.ceil((maxx - minx) / grid_step_m)))
            ny_cells = max(1, min(64, math.ceil((maxy - miny) / grid_step_m)))
            dx_c = (maxx - minx) / nx_cells
            dy_c = (maxy - miny) / ny_cells
            for ix_c in range(nx_cells):
                cx0 = minx + ix_c * dx_c
                cx1 = minx + (ix_c + 1) * dx_c
                for iy_c in range(ny_cells):
                    cy0 = miny + iy_c * dy_c
                    cy1 = miny + (iy_c + 1) * dy_c
                    cell = shp_box(cx0, cy0, cx1, cy1)
                    if not prep_sub.intersects(cell):
                        continue
                    if prep_sub.contains_properly(cell):
                        _emit_grid_cell_quad(cx0, cy0, cx1, cy1, lod0)
                        if include_lod1:
                            _emit_grid_cell_quad(cx0, cy0, cx1, cy1, lod1)
                    else:
                        clipped = cell.intersection(sub)
                        for cpart in getattr(clipped, "geoms", [clipped]):
                            if isinstance(cpart, Polygon) and not cpart.is_empty and cpart.area >= 0.02:
                                lod0.add_roof_triangles(cpart, _lift_top, material=material, up=True, tile_size_m=tile_size_m)
                                if include_lod1:
                                    lod1.add_roof_triangles(cpart, _lift_top, material=material, up=True, tile_size_m=tile_size_m)
        else:
            lod0.add_roof_triangles(sub, _lift_top, material=material, up=True, tile_size_m=tile_size_m)
            if include_lod1:
                lod1.add_roof_triangles(sub, _lift_top, material=material, up=True, tile_size_m=tile_size_m)

        ring = np.asarray(sub.exterior.coords, dtype=np.float64)
        sa = float(0.5 * np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1]))
        if sa < 0:
            ring = ring[::-1].copy()
        n = ring.shape[0]
        base_zs = [ground_z(float(ring[i, 0] + ox), float(ring[i, 1] + oy)) - skirt_m for i in range(n)]
        top_zs = [ground_z(float(ring[i, 0] + ox), float(ring[i, 1] + oy)) + eff_lift for i in range(n)]
        lod0.add_wall_strip(ring, base_zs, top_zs, material=material, is_inner=False, tile_width_m=tile_size_m, tile_height_m=1.0)
        emitted_any = True
    if emitted_any:
        _record_hardscape(stats, poly, material)
    return emitted_any


def _emit_delineator_post(
    builders: _ChunkBuilders,
    *,
    x: float,
    y: float,
    tx: float,
    ty: float,
    ground_z: Callable[[float, float], float],
) -> None:
    """Emit one GOST R 50970 С1/С2 roadside delineator post (0.12 x 0.06 x 0.85 m)."""
    ckey = builders.key_for(x, y)
    ox, oy = builders.offset_for(ckey)
    lod0, lod1, col = builders.get(ckey)

    gz = ground_z(x, y)
    lx, ly = x - ox, y - oy
    z0 = gz - 0.22
    z1 = gz + 0.85

    nx, ny = -ty, tx
    hw_across = 0.06
    ht_along = 0.03

    def _c(sx: float, sy: float, z: float) -> tuple[float, float, float]:
        return (lx + sx * tx + sy * nx, ly + sx * ty + sy * ny, z)

    b00 = _c(-ht_along, -hw_across, z0)
    b10 = _c(ht_along, -hw_across, z0)
    b11 = _c(ht_along, hw_across, z0)
    b01 = _c(-ht_along, hw_across, z0)
    t00 = _c(-ht_along, -hw_across, z1)
    t10 = _c(ht_along, -hw_across, z1)
    t11 = _c(ht_along, hw_across, z1)
    t01 = _c(-ht_along, hw_across, z1)

    uv_side = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    uv_cap = ((0.0, 0.9), (0.1, 0.9), (0.1, 1.0), (0.0, 1.0))

    for v0, v1, v2, v3, uv, target in (
        (b00, b10, t10, t00, uv_side, lod0),
        (b10, b11, t11, t10, uv_side, lod0),
        (b11, b01, t01, t11, uv_side, lod0),
        (b01, b00, t00, t01, uv_side, lod0),
        (t00, t10, t11, t01, uv_cap, lod0),
        (b00, b10, t10, t00, uv_side, lod1),
        (b10, b11, t11, t10, uv_side, lod1),
        (b11, b01, t01, t11, uv_side, lod1),
        (b01, b00, t00, t01, uv_side, lod1),
    ):
        target.add_quad(v0, v1, v2, v3, uvs=uv, material="urb_delineator_c1")

    for v0, v1, v2, v3 in (
        (b00, b10, t10, t00),
        (b10, b11, t11, t10),
        (b11, b01, t01, t11),
        (b01, b00, t00, t01),
    ):
        col.add_quad(v0, v1, v2, v3, material="colmesh")


def _append_oriented_box(
    target: MeshBuilder,
    *,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    hl: float,
    hw: float,
    tx: float,
    ty: float,
    material: str,
    uv_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.45),
    include_bottom: bool = False,
) -> None:
    """Append an oriented rectangular prism along ``(tx, ty)`` to ``target``."""
    nx, ny = -ty, tx

    def _p(sx: float, sy: float, z: float) -> tuple[float, float, float]:
        return (cx + sx * tx + sy * nx, cy + sx * ty + sy * ny, z)

    b00, b10, b11, b01 = _p(-hl, -hw, z0), _p(hl, -hw, z0), _p(hl, hw, z0), _p(-hl, hw, z0)
    t00, t10, t11, t01 = _p(-hl, -hw, z1), _p(hl, -hw, z1), _p(hl, hw, z1), _p(-hl, hw, z1)
    u0, v0, u1, v1 = uv_rect
    uv = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
    for p0, p1, p2, p3 in (
        (b00, b10, t10, t00),
        (b10, b11, t11, t10),
        (b11, b01, t01, t11),
        (b01, b00, t00, t01),
        (t00, t10, t11, t01),
    ):
        target.add_quad(p0, p1, p2, p3, uvs=uv, material=material)
    if include_bottom:
        target.add_quad(b01, b11, b10, b00, uvs=uv, material=material)


def _append_strut_beam(
    target: MeshBuilder,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    nx: float,
    ny: float,
    *,
    half_thick_xy: float = 0.016,
    half_h_z: float = 0.018,
    material: str,
) -> None:
    """Append a 4-sided rectangular bar between ``p0`` and ``p1`` (horizontal or diagonal)."""
    ox, oy = nx * half_thick_xy, ny * half_thick_xy
    a0 = (p0[0] - ox, p0[1] - oy, p0[2] - half_h_z)
    a1 = (p0[0] + ox, p0[1] + oy, p0[2] - half_h_z)
    a2 = (p0[0] + ox, p0[1] + oy, p0[2] + half_h_z)
    a3 = (p0[0] - ox, p0[1] - oy, p0[2] + half_h_z)
    b0 = (p1[0] - ox, p1[1] - oy, p1[2] - half_h_z)
    b1 = (p1[0] + ox, p1[1] + oy, p1[2] - half_h_z)
    b2 = (p1[0] + ox, p1[1] + oy, p1[2] + half_h_z)
    b3 = (p1[0] - ox, p1[1] - oy, p1[2] + half_h_z)
    uv = ((0.0, 0.0), (1.0, 0.0), (1.0, 0.25), (0.0, 0.25))
    target.add_quad(a0, b0, b3, a3, uvs=uv, material=material)
    target.add_quad(b1, a1, a2, b2, uvs=uv, material=material)
    target.add_quad(a3, b3, b2, a2, uvs=uv, material=material)
    target.add_quad(a1, b1, b0, a0, uvs=uv, material=material)


def _append_bar_quad(
    target: _MeshBuilder,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    nx: float,
    ny: float,
    *,
    half_h_z: float = 0.020,
    material: str,
) -> None:
    """Emit a lightweight double-sided quad bar (~4 tris instead of a 12-tri 3D box)."""
    a_dn = (p0[0] + nx * 0.005, p0[1] + ny * 0.005, p0[2] - half_h_z)
    a_up = (p0[0] + nx * 0.005, p0[1] + ny * 0.005, p0[2] + half_h_z)
    b_dn = (p1[0] + nx * 0.005, p1[1] + ny * 0.005, p1[2] - half_h_z)
    b_up = (p1[0] + nx * 0.005, p1[1] + ny * 0.005, p1[2] + half_h_z)
    uv = ((0.0, 0.0), (1.0, 0.0), (1.0, 0.25), (0.0, 0.25))
    target.add_quad(a_dn, b_dn, b_up, a_up, uvs=uv, material=material)
    target.add_quad(b_dn, a_dn, a_up, b_up, uvs=uv, material=material)


def _emit_ped_guardrail_run(
    builders: _ChunkBuilders,
    pts_xy: NDArray[np.float64],
    side: str,
    ground_z: Callable[[float, float], float],
    *,
    curb_offset_m: float = 0.28,
    bay_pitch_m: float = 3.0,
    height_m: float = 0.95,
) -> int:
    """Emit Russian metallic cross-framed pedestrian guardrail (пешеходное ограждение, no Colmesh)."""
    if pts_xy.shape[0] < 2:
        return 0
    deltas = np.diff(pts_xy[:, :2], axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    total_len = float(np.sum(seg_lens))
    if total_len < 1.8:
        return 0

    n_bays = max(1, int(round(total_len / bay_pitch_m)))
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    norms = _vertex_normals_for_side(pts_xy, side)

    stations: list[tuple[float, float, float, float, float]] = []
    for k in range(n_bays + 1):
        s = min(total_len, total_len * (k / n_bays))
        idx = max(0, min(pts_xy.shape[0] - 2, int(np.searchsorted(cum, s, side="right") - 1)))
        slen = float(seg_lens[idx])
        t = 0.0 if slen < 1e-6 else (s - float(cum[idx])) / slen
        bx = float(pts_xy[idx, 0] + t * (pts_xy[idx + 1, 0] - pts_xy[idx, 0]))
        by = float(pts_xy[idx, 1] + t * (pts_xy[idx + 1, 1] - pts_xy[idx, 1]))
        nx = float(norms[idx, 0] + t * (norms[idx + 1, 0] - norms[idx, 0]))
        ny = float(norms[idx, 1] + t * (norms[idx + 1, 1] - norms[idx, 1]))
        nlen = math.hypot(nx, ny)
        if nlen > 1e-6:
            nx, ny = nx / nlen, ny / nlen
        px = bx + nx * curb_offset_m
        py = by + ny * curb_offset_m
        gz = ground_z(px, py)
        tx = float(deltas[idx, 0] / max(1e-6, slen))
        ty = float(deltas[idx, 1] / max(1e-6, slen))
        stations.append((px, py, gz, tx, ty))

    for k, (px, py, gz, tx, ty) in enumerate(stations):
        ckey = builders.key_for(px, py)
        ox, oy = builders.offset_for(ckey)
        lod0, _, _ = builders.get(ckey)
        _append_oriented_box(
            lod0,
            cx=px - ox,
            cy=py - oy,
            z0=gz - 0.14,
            z1=gz + height_m,
            hl=0.025,
            hw=0.025,
            tx=tx,
            ty=ty,
            material="urb_ped_guardrail",
        )
        if k == 0:
            continue
        p_px, p_py, p_gz, _p_tx, _p_ty = stations[k - 1]
        mx, my = 0.5 * (p_px + px), 0.5 * (p_py + py)
        ck_b = builders.key_for(mx, my)
        bx_o, by_o = builders.offset_for(ck_b)
        b_lod0, _, _ = builders.get(ck_b)
        dx, dy = px - p_px, py - p_py
        blen = math.hypot(dx, dy)
        if blen < 0.25:
            continue
        btx, bty = dx / blen, dy / blen
        bnx, bny = -bty, btx
        a_xy = (p_px - bx_o, p_py - by_o)
        b_xy = (px - bx_o, py - by_o)
        z_bot_a, z_top_a = p_gz + 0.16, p_gz + height_m - 0.05
        z_bot_b, z_top_b = gz + 0.16, gz + height_m - 0.05
        _append_bar_quad(b_lod0, (a_xy[0], a_xy[1], z_top_a), (b_xy[0], b_xy[1], z_top_b), bnx, bny, material="urb_ped_guardrail")
        _append_bar_quad(b_lod0, (a_xy[0], a_xy[1], z_bot_a), (b_xy[0], b_xy[1], z_bot_b), bnx, bny, material="urb_ped_guardrail")
        _append_bar_quad(b_lod0, (a_xy[0], a_xy[1], z_bot_a), (b_xy[0], b_xy[1], z_top_b), bnx, bny, half_h_z=0.014, material="urb_ped_guardrail")
        _append_bar_quad(b_lod0, (a_xy[0], a_xy[1], z_top_a), (b_xy[0], b_xy[1], z_bot_b), bnx, bny, half_h_z=0.014, material="urb_ped_guardrail")
    return n_bays


def _emit_urban_bench(
    builders: _ChunkBuilders,
    *,
    x: float,
    y: float,
    tx: float,
    ty: float,
    ground_z: Callable[[float, float], float],
) -> None:
    """Emit a Russian wooden/metal bench (1.6 m x 0.48 m x 0.82 m, no Colmesh)."""
    ckey = builders.key_for(x, y)
    ox, oy = builders.offset_for(ckey)
    lod0, _, _ = builders.get(ckey)
    gz = ground_z(x, y)
    lx, ly = x - ox, y - oy
    nx, ny = -ty, tx
    for s_off in (-0.64, 0.64):
        _append_oriented_box(
            lod0,
            cx=lx + s_off * tx,
            cy=ly + s_off * ty,
            z0=gz - 0.04,
            z1=gz + 0.43,
            hl=0.035,
            hw=0.22,
            tx=tx,
            ty=ty,
            material="urb_ped_guardrail",
        )
        _append_oriented_box(
            lod0,
            cx=lx + s_off * tx + 0.20 * nx,
            cy=ly + s_off * ty + 0.20 * ny,
            z0=gz + 0.43,
            z1=gz + 0.82,
            hl=0.03,
            hw=0.03,
            tx=tx,
            ty=ty,
            material="urb_ped_guardrail",
        )
    wood_uv = (0.0, 0.55, 1.0, 0.95)
    for w_off in (-0.13, 0.0, 0.13):
        _append_oriented_box(
            lod0,
            cx=lx + w_off * nx,
            cy=ly + w_off * ny,
            z0=gz + 0.43,
            z1=gz + 0.47,
            hl=0.80,
            hw=0.055,
            tx=tx,
            ty=ty,
            material="urb_ped_guardrail",
            uv_rect=wood_uv,
            include_bottom=True,
        )
    for bz0, bz1 in ((0.56, 0.65), (0.70, 0.80)):
        _append_oriented_box(
            lod0,
            cx=lx + 0.17 * nx,
            cy=ly + 0.17 * ny,
            z0=gz + bz0,
            z1=gz + bz1,
            hl=0.80,
            hw=0.025,
            tx=tx,
            ty=ty,
            material="urb_ped_guardrail",
            uv_rect=wood_uv,
        )


def _emit_trash_bin(
    builders: _ChunkBuilders,
    *,
    x: float,
    y: float,
    tx: float,
    ty: float,
    ground_z: Callable[[float, float], float],
) -> None:
    """Emit a compact Russian municipal sidewalk trash urn (0.36 x 0.36 x 0.72 m, no Colmesh)."""
    ckey = builders.key_for(x, y)
    ox, oy = builders.offset_for(ckey)
    lod0, _, _ = builders.get(ckey)
    gz = ground_z(x, y)
    lx, ly = x - ox, y - oy
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz - 0.05, z1=gz + 0.14, hl=0.11, hw=0.11, tx=tx, ty=ty, material="urb_ped_guardrail")
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz + 0.14, z1=gz + 0.68, hl=0.17, hw=0.17, tx=tx, ty=ty, material="urb_ped_guardrail")
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz + 0.68, z1=gz + 0.73, hl=0.19, hw=0.19, tx=tx, ty=ty, material="urb_ped_guardrail")


def _emit_yard_bollard(
    builders: _ChunkBuilders,
    *,
    x: float,
    y: float,
    ground_z: Callable[[float, float], float],
) -> None:
    """Emit a low concrete apartment yard bollard (0.24 x 0.24 x 0.55 m, no Colmesh)."""
    ckey = builders.key_for(x, y)
    ox, oy = builders.offset_for(ckey)
    lod0, _, _ = builders.get(ckey)
    gz = ground_z(x, y)
    lx, ly = x - ox, y - oy
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz - 0.14, z1=gz + 0.48, hl=0.12, hw=0.12, tx=1.0, ty=0.0, material="urb_curb_concrete", uv_rect=(0.0, 0.0, 1.0, 1.0))
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz + 0.48, z1=gz + 0.55, hl=0.09, hw=0.09, tx=1.0, ty=0.0, material="urb_curb_concrete", uv_rect=(0.0, 0.0, 1.0, 1.0))


def _oriented_rect_poly(cx: float, cy: float, tx: float, ty: float, hl: float, hw: float) -> Polygon:
    """Return an oriented rectangular Shapely polygon centered at ``(cx, cy)``."""
    nx, ny = -ty, tx
    return Polygon(
        [
            (cx - hl * tx - hw * nx, cy - hl * ty - hw * ny),
            (cx + hl * tx - hw * nx, cy + hl * ty - hw * ny),
            (cx + hl * tx + hw * nx, cy + hl * ty + hw * ny),
            (cx - hl * tx + hw * nx, cy - hl * ty + hw * ny),
        ]
    )


def _clip_apron_against(
    geom: Any,
    *,
    building_tree: STRtree | None = None,
    building_geoms: Sequence[Polygon] = (),
    skip_b_idx: int | None = None,
    blocker_tree: STRtree | None = None,
    blockers: Sequence[Polygon] = (),
    building_margin_m: float = 0.08,
    blocker_margin_m: float = 0.12,
) -> Any:
    """Subtract buildings and road/bridge/junction keepouts cleanly from an apron polygon."""
    if geom is None or geom.is_empty:
        return geom
    try:
        if building_tree is not None and building_geoms:
            b_hits = [int(i) for i in building_tree.query(geom) if int(i) != skip_b_idx]
            if b_hits:
                geom = geom.difference(unary_union([building_geoms[i].buffer(building_margin_m) for i in b_hits]))
        if blocker_tree is not None and blockers and not geom.is_empty:
            r_hits = blocker_tree.query(geom)
            if len(r_hits) > 0:
                geom = geom.difference(unary_union([blockers[int(i)].buffer(blocker_margin_m) for i in r_hits]))
    except Exception:
        return Polygon()
    return geom


def _extract_osm_fuel_stations(
    osm_data: Any | None,
    projection: Any | None,
    *,
    excluded_ids: set[int],
    extra_stations: Sequence[dict[str, Any]] = (),
) -> list[tuple[int, float, float, Polygon | None]]:
    """Locate real OSM ``amenity=fuel`` ways/nodes (plus explicit overrides) deduplicated within 25 m."""
    candidates: list[tuple[int, float, float, Polygon | None]] = []
    if osm_data is not None and projection is not None:
        # 1. Ways first (often mapped as fuel station canopy or plot area)
        for way in getattr(osm_data, "ways", ()) or ():
            tags = getattr(way, "tags", {}) or {}
            if (tags.get("amenity") or "").strip().lower() != "fuel":
                continue
            oid = int(getattr(way, "id", 0))
            if oid in excluded_ids:
                continue
            coords = osm_data.way_coords(way)
            if len(coords) < 2:
                continue
            lons = np.asarray([c[0] for c in coords], dtype=np.float64)
            lats = np.asarray([c[1] for c in coords], dtype=np.float64)
            xs, ys = projection.geo_to_world_array(lons, lats)
            pts = np.column_stack((xs, ys))
            poly: Polygon | None = None
            if len(coords) >= 4 and way.is_closed:
                p = Polygon(pts)
                if not p.is_valid:
                    p = p.buffer(0)
                if isinstance(p, Polygon) and not p.is_empty and p.area >= 12.0:
                    poly = p
            cx = float(poly.centroid.x) if poly is not None else float(pts[:, 0].mean())
            cy = float(poly.centroid.y) if poly is not None else float(pts[:, 1].mean())
            candidates.append((oid, cx, cy, poly))

        # 2. Point nodes
        node_tags = getattr(osm_data, "node_tags", {}) or {}
        nodes_xy = getattr(osm_data, "nodes", {}) or {}
        for nid, tags in node_tags.items():
            if (tags.get("amenity") or "").strip().lower() != "fuel":
                continue
            oid = int(nid)
            if oid in excluded_ids:
                continue
            lon_lat = nodes_xy.get(nid)
            if lon_lat is None:
                continue
            wx, wy = projection.geo_to_world(float(lon_lat[0]), float(lon_lat[1]))
            candidates.append((oid, float(wx), float(wy), None))

    for item in extra_stations:
        xy = item.get("xy")
        if xy and len(xy) >= 2:
            oid = int(item.get("osm_id", -99000))
            if oid not in excluded_ids:
                candidates.append((oid, float(xy[0]), float(xy[1]), None))

    deduped: list[tuple[int, float, float, Polygon | None]] = []
    for oid, cx, cy, poly in candidates:
        if any((cx - ux) ** 2 + (cy - uy) ** 2 < 25.0 * 25.0 for _, ux, uy, _ in deduped):
            continue
        deduped.append((oid, cx, cy, poly))
    return deduped


def _emit_low_curb_line(
    builders: _ChunkBuilders,
    line: LineString,
    ground_z: Callable[[float, float], float],
    *,
    half_width_m: float = 0.08,
    height_m: float = 0.11,
    skirt_m: float = 0.18,
    include_lod1: bool = True,
    include_colmesh: bool = False,
) -> bool:
    """Emit a compact concrete curb ribbon along ``line`` (for AZS forecourt or parking bays)."""
    if line.is_empty or line.length < 0.8:
        return False
    pts = _resample_polyline(np.asarray(line.coords, dtype=np.float64), max_step_m=4.0)
    if pts.shape[0] < 2:
        return False
    norms = _vertex_normals_for_side(pts, "left")
    mid_idx = pts.shape[0] // 2
    ckey = builders.key_for(float(pts[mid_idx, 0]), float(pts[mid_idx, 1]))
    ox, oy = builders.offset_for(ckey)
    lod0, lod1, col = builders.get(ckey)
    n = pts.shape[0]
    gzs = [ground_z(float(pts[i, 0]), float(pts[i, 1])) for i in range(n)]

    def _p(i: int, off: float, dz: float) -> tuple[float, float, float]:
        return (
            float(pts[i, 0] + norms[i, 0] * off) - ox,
            float(pts[i, 1] + norms[i, 1] * off) - oy,
            gzs[i] + dz,
        )

    s_acc = 0.0
    for i in range(n - 1):
        elen = math.hypot(float(pts[i + 1, 0] - pts[i, 0]), float(pts[i + 1, 1] - pts[i, 1]))
        if elen < 0.05:
            continue
        u0, u1 = s_acc * 0.5, (s_acc + elen) * 0.5
        s_acc += elen
        l_b0, l_b1 = _p(i, half_width_m, -skirt_m), _p(i + 1, half_width_m, -skirt_m)
        l_t0, l_t1 = _p(i, half_width_m, height_m), _p(i + 1, half_width_m, height_m)
        r_t0, r_t1 = _p(i, -half_width_m, height_m), _p(i + 1, -half_width_m, height_m)
        r_b0, r_b1 = _p(i, -half_width_m, -skirt_m), _p(i + 1, -half_width_m, -skirt_m)
        uv_top = ((u0, 0.2), (u1, 0.2), (u1, 0.5), (u0, 0.5))
        uv_side = ((u0, 0.0), (u1, 0.0), (u1, 0.5), (u0, 0.5))
        lod0.add_quad(l_t0, r_t0, r_t1, l_t1, uvs=uv_top, material="urb_curb_concrete")
        lod0.add_quad(l_b0, l_b1, l_t1, l_t0, uvs=uv_side, material="urb_curb_concrete")
        lod0.add_quad(r_t0, r_t1, r_b1, r_b0, uvs=uv_side, material="urb_curb_concrete")
        if include_lod1:
            lod1.add_quad(l_t0, r_t0, r_t1, l_t1, uvs=uv_top, material="urb_curb_concrete")
        if include_colmesh:
            col.add_quad(l_t0, r_t0, r_t1, l_t1, material="colmesh")
    return True


def _emit_azs_station(
    builders: _ChunkBuilders,
    *,
    cx: float,
    cy: float,
    tx: float,
    ty: float,
    footprint_poly: Polygon | None,
    nearest_road_pt: tuple[float, float] | None,
    driveway_road_pts: Sequence[tuple[float, float]] = (),
    ground_z: Callable[[float, float], float],
    building_tree: STRtree | None,
    building_geoms: Sequence[Polygon],
    blocker_tree: STRtree | None,
    blockers: Sequence[Polygon],
    terrain_bounds: tuple[float, float, float, float] | None = None,
    stats: UrbanDressingStats | None = None,
) -> bool:
    """Emit a clean non-branded Russian АЗС (forecourt, dual driveways, curbs, canopy, pumps, kiosk & totem)."""
    nx, ny = -ty, tx
    away_sign = 1.0
    if nearest_road_pt is not None:
        rx0, ry0 = nearest_road_pt
        if ((cx - rx0) * nx + (cy - ry0) * ny) < 0.0:
            away_sign = -1.0
    ax_nx, ax_ny = nx * away_sign, ny * away_sign

    forecourt = (
        footprint_poly.buffer(3.0, join_style="mitre")
        if footprint_poly is not None and footprint_poly.area <= 1600.0
        else _oriented_rect_poly(cx, cy, tx, ty, hl=10.0, hw=7.5)
    )
    forecourt = _clip_apron_against(
        forecourt,
        building_tree=building_tree,
        building_geoms=building_geoms,
        blocker_tree=blocker_tree,
        blockers=blockers,
        building_margin_m=0.15,
        blocker_margin_m=0.20,
    )
    forecourt_parts: list[Polygon] = []
    for part in getattr(forecourt, "geoms", [forecourt]):
        if isinstance(part, Polygon) and part.area >= 16.0:
            if _emit_polygon_apron(
                builders, part, "urb_courtyard_asphalt", ground_z,
                lift_m=0.04, skirt_m=0.28, tile_size_m=4.0, include_lod1=True, stats=stats,
            ):
                forecourt_parts.append(part)

    if not forecourt_parts:
        return False

    # Concrete fueling pad directly under the canopy
    inner_pad = _clip_apron_against(
        _oriented_rect_poly(cx, cy, tx, ty, hl=6.0, hw=3.4),
        building_tree=building_tree,
        building_geoms=building_geoms,
        blocker_tree=blocker_tree,
        blockers=blockers,
    )
    for part in getattr(inner_pad, "geoms", [inner_pad]):
        if isinstance(part, Polygon) and part.area >= 8.0:
            _emit_polygon_apron(
                builders, part, "urb_sidewalk_paving", ground_z,
                lift_m=0.055, skirt_m=0.22, tile_size_m=2.5, include_lod1=True, stats=stats,
            )

    # Dual splayed entry + exit driveways (4.8 m wide, offset +/- 7 m along nearest road)
    road_pts_list = list(driveway_road_pts)
    if not road_pts_list and nearest_road_pt is not None:
        road_pts_list = [nearest_road_pt]
    drv_polys: list[Polygon] = []
    if len(road_pts_list) >= 2:
        ordered_r = sorted(road_pts_list[:2], key=lambda p: (p[0] - cx) * tx + (p[1] - cy) * ty)
        anchors = [
            (cx - 4.2 * tx - ax_nx * 3.5, cy - 4.2 * ty - ax_ny * 3.5),
            (cx + 4.2 * tx - ax_nx * 3.5, cy + 4.2 * ty - ax_ny * 3.5),
        ]
        pairs = list(zip(anchors, ordered_r, strict=True))
    elif len(road_pts_list) == 1:
        pairs = [((cx - ax_nx * 3.0, cy - ax_ny * 3.0), road_pts_list[0])]
    else:
        pairs = []

    for (ax_f, ay_f), (rx, ry) in pairs:
        d_road = math.hypot(rx - ax_f, ry - ay_f)
        if 1.5 <= d_road <= 34.0:
            acc = _clip_apron_against(
                LineString([(ax_f, ay_f), (rx, ry)]).buffer(2.40, cap_style="flat", join_style="mitre"),
                building_tree=building_tree,
                building_geoms=building_geoms,
                blocker_tree=blocker_tree,
                blockers=blockers,
                building_margin_m=0.10,
                blocker_margin_m=0.04,
            )
            for part in getattr(acc, "geoms", [acc]):
                if isinstance(part, Polygon) and part.area >= 4.0:
                    if _emit_polygon_apron(
                        builders, part, "urb_courtyard_asphalt", ground_z,
                        lift_m=0.042, skirt_m=0.24, tile_size_m=4.0, include_lod1=True, stats=stats,
                    ):
                        drv_polys.append(part)

    # Forecourt perimeter concrete curbing along non-driveway edges
    curb_excl_list: list[Any] = [p.buffer(0.65) for p in drv_polys]
    azs_pt = Point(cx, cy)
    azs_search_box = azs_pt.buffer(28.0)
    if building_tree is not None:
        for bi in building_tree.query(azs_search_box):
            bp = building_geoms[int(bi)]
            if bp.distance(azs_pt) <= 28.0:
                curb_excl_list.append(bp.buffer(0.45))
    elif building_geoms:
        curb_excl_list.extend(p.buffer(0.45) for p in building_geoms if p.distance(azs_pt) <= 28.0)
    if blocker_tree is not None and blockers:
        for ki in blocker_tree.query(azs_search_box):
            kp = blockers[int(ki)]
            if kp.distance(azs_pt) <= 28.0:
                curb_excl_list.append(kp.buffer(0.45))
    elif blockers:
        curb_excl_list.extend(p.buffer(0.45) for p in blockers if p.distance(azs_pt) <= 28.0)
    curb_excl = unary_union(curb_excl_list) if curb_excl_list else None
    for f_part in forecourt_parts:
        bnd: Any = f_part.exterior
        if curb_excl is not None:
            try:
                bnd = bnd.difference(curb_excl)
            except Exception:
                bnd = LineString()
        for seg_l in getattr(bnd, "geoms", [bnd]):
            if isinstance(seg_l, LineString) and seg_l.length >= 1.5:
                _emit_low_curb_line(builders, seg_l, ground_z, half_width_m=0.08, height_m=0.12, include_lod1=False)

    # Canopy roof, 4 columns, and 2 detailed fuel dispenser islands (zero brand logos)
    ckey = builders.key_for(cx, cy)
    ox, oy = builders.offset_for(ckey)
    lod0, lod1, col = builders.get(ckey)
    gz = ground_z(cx, cy)
    lx, ly = cx - ox, cy - oy
    steel_uv = (0.0, 0.0, 1.0, 0.44)
    display_uv = (0.0, 0.465, 1.0, 0.535)

    # Canopy roof (10.8 m x 6.0 m) + neutral fascia edge (detail60 & detail18)
    _append_oriented_box(
        lod0, cx=lx, cy=ly, z0=gz + 4.55, z1=gz + 5.05, hl=5.4, hw=3.0, tx=tx, ty=ty,
        material="urb_curb_concrete", uv_rect=(0.0, 0.0, 5.4, 3.0), include_bottom=True,
    )
    _append_oriented_box(
        lod0, cx=lx, cy=ly, z0=gz + 4.92, z1=gz + 5.14, hl=5.45, hw=3.05, tx=tx, ty=ty,
        material="urb_ped_guardrail", uv_rect=steel_uv,
    )
    _append_oriented_box(
        lod1, cx=lx, cy=ly, z0=gz + 4.60, z1=gz + 5.02, hl=5.30, hw=2.92, tx=tx, ty=ty,
        material="urb_curb_concrete", uv_rect=(0.0, 0.0, 5.3, 2.9), include_bottom=True,
    )

    # 4 structural columns supporting canopy
    for sx in (-3.6, 3.6):
        for sy in (-2.1, 2.1):
            px_w = cx + sx * tx + sy * nx
            py_w = cy + sx * ty + sy * ny
            p_gz = ground_z(px_w, py_w)
            _append_oriented_box(
                lod0, cx=px_w - ox, cy=py_w - oy, z0=p_gz - 0.25, z1=gz + 4.55,
                hl=0.18, hw=0.18, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=steel_uv,
            )
            _append_oriented_box(
                col, cx=px_w - ox, cy=py_w - oy, z0=p_gz - 0.25, z1=gz + 4.55,
                hl=0.18, hw=0.18, tx=tx, ty=ty, material="colmesh",
            )

    # 2 detailed fuel dispenser islands (curb base + housing + dark display face + crash bollards)
    for ix_off in (-2.1, 2.1):
        ix_w = cx + ix_off * tx
        iy_w = cy + ix_off * ty
        i_gz = ground_z(ix_w, iy_w)
        _append_oriented_box(
            lod0, cx=ix_w - ox, cy=iy_w - oy, z0=i_gz - 0.15, z1=i_gz + 0.18,
            hl=0.55, hw=1.65, tx=tx, ty=ty, material="urb_curb_concrete", uv_rect=(0.0, 0.0, 1.5, 1.0),
        )
        _append_oriented_box(
            col, cx=ix_w - ox, cy=iy_w - oy, z0=i_gz - 0.15, z1=i_gz + 0.18,
            hl=0.55, hw=1.65, tx=tx, ty=ty, material="colmesh",
        )
        _append_oriented_box(
            lod0, cx=ix_w - ox, cy=iy_w - oy, z0=i_gz + 0.18, z1=i_gz + 1.58,
            hl=0.24, hw=0.46, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=steel_uv,
        )
        _append_oriented_box(
            lod0, cx=ix_w - ox, cy=iy_w - oy, z0=i_gz + 0.92, z1=i_gz + 1.38,
            hl=0.255, hw=0.34, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=display_uv,
        )
        _append_oriented_box(
            col, cx=ix_w - ox, cy=iy_w - oy, z0=i_gz + 0.18, z1=i_gz + 1.58,
            hl=0.24, hw=0.46, tx=tx, ty=ty, material="colmesh",
        )
        for b_sy in (-1.42, 1.42):
            bx_w = ix_w + b_sy * nx
            by_w = iy_w + b_sy * ny
            _append_oriented_box(
                lod0, cx=bx_w - ox, cy=by_w - oy, z0=i_gz + 0.14, z1=i_gz + 0.92,
                hl=0.075, hw=0.075, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=steel_uv,
            )
            _append_oriented_box(
                col, cx=bx_w - ox, cy=by_w - oy, z0=i_gz + 0.14, z1=i_gz + 0.92,
                hl=0.075, hw=0.075, tx=tx, ty=ty, material="colmesh",
            )

    # Compact neutral operator kiosk (6.5 x 4.5 x 3.2 m + concrete pad) if no existing OSM building <= 12 m
    kiosk_cx = cx + ax_nx * 8.4
    kiosk_cy = cy + ax_ny * 8.4
    has_osm_bldg_near = False
    if building_tree is not None and building_geoms:
        pt_canopy = Point(cx, cy)
        pt_kiosk = Point(kiosk_cx, kiosk_cy)
        for bi in building_tree.query(pt_kiosk.buffer(12.2)):
            if building_geoms[int(bi)].distance(pt_kiosk) <= 12.0:
                has_osm_bldg_near = True
                break
        if not has_osm_bldg_near:
            for bi in building_tree.query(pt_canopy.buffer(12.2)):
                if building_geoms[int(bi)].distance(pt_canopy) <= 12.0:
                    has_osm_bldg_near = True
                    break

    kiosk_poly = _oriented_rect_poly(kiosk_cx, kiosk_cy, tx, ty, hl=3.25, hw=2.25)
    kiosk_blocked = (
        has_osm_bldg_near
        or not _in_bounds(kiosk_cx, kiosk_cy, terrain_bounds, margin=4.0)
        or (blocker_tree is not None and any(blockers[int(i)].buffer(0.4).intersects(kiosk_poly) for i in blocker_tree.query(kiosk_poly.buffer(0.5))))
    )
    if not kiosk_blocked:
        k_gz = ground_z(kiosk_cx, kiosk_cy)
        klx, kly = kiosk_cx - ox, kiosk_cy - oy
        _append_oriented_box(
            lod0, cx=klx, cy=kly, z0=k_gz - 0.25, z1=k_gz + 3.20, hl=3.25, hw=2.25, tx=tx, ty=ty,
            material="urb_curb_concrete", uv_rect=(0.0, 0.0, 1.0, 1.0),
        )
        _append_oriented_box(
            lod0, cx=klx, cy=kly, z0=k_gz + 2.95, z1=k_gz + 3.24, hl=3.32, hw=2.32, tx=tx, ty=ty,
            material="urb_ped_guardrail", uv_rect=steel_uv,
        )
        _append_oriented_box(
            lod0, cx=klx - ax_nx * 2.26, cy=kly - ax_ny * 2.26, z0=k_gz + 0.90, z1=k_gz + 2.45,
            hl=2.50, hw=0.04, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=display_uv,
        )
        _append_oriented_box(
            lod1, cx=klx, cy=kly, z0=k_gz - 0.25, z1=k_gz + 3.16, hl=3.20, hw=2.20, tx=tx, ty=ty,
            material="urb_curb_concrete", uv_rect=(0.0, 0.0, 1.0, 1.0),
        )
        _append_oriented_box(
            col, cx=klx, cy=kly, z0=k_gz - 0.25, z1=k_gz + 3.20, hl=3.25, hw=2.25, tx=tx, ty=ty,
            material="colmesh",
        )
        k_pad = _clip_apron_against(
            _oriented_rect_poly(kiosk_cx - ax_nx * 3.25, kiosk_cy - ax_ny * 3.25, tx, ty, hl=3.25, hw=1.0),
            building_tree=building_tree,
            building_geoms=building_geoms,
            blocker_tree=blocker_tree,
            blockers=blockers,
        )
        for part in getattr(k_pad, "geoms", [k_pad]):
            if isinstance(part, Polygon) and part.area >= 2.0:
                _emit_polygon_apron(
                    builders, part, "urb_sidewalk_paving", ground_z,
                    lift_m=0.055, skirt_m=0.22, tile_size_m=2.5, include_lod1=False, stats=stats,
                )

    # Neutral price totem pylon near the road entry (zero brand logos)
    entry_anchor = road_pts_list[0] if road_pts_list else (cx - ax_nx * 7.0, cy - ax_ny * 7.0)
    for shift_tx in (-3.6, -4.8, 3.6):
        tot_x = entry_anchor[0] + ax_nx * 2.2 + tx * shift_tx
        tot_y = entry_anchor[1] + ax_ny * 2.2 + ty * shift_tx
        tot_poly = _oriented_rect_poly(tot_x, tot_y, tx, ty, hl=0.50, hw=0.35)
        if not _in_bounds(tot_x, tot_y, terrain_bounds, margin=2.0):
            continue
        if building_tree is not None and any(building_geoms[int(i)].buffer(0.3).intersects(tot_poly) for i in building_tree.query(tot_poly.buffer(0.4))):
            continue
        if blocker_tree is not None and any(blockers[int(i)].buffer(0.3).intersects(tot_poly) for i in blocker_tree.query(tot_poly.buffer(0.4))):
            continue
        if any(dp.buffer(0.3).intersects(tot_poly) for dp in drv_polys):
            continue
        t_gz = ground_z(tot_x, tot_y)
        tlx, tly = tot_x - ox, tot_y - oy
        _append_oriented_box(lod0, cx=tlx, cy=tly, z0=t_gz - 0.20, z1=t_gz + 0.35, hl=0.40, hw=0.24, tx=tx, ty=ty, material="urb_curb_concrete")
        _append_oriented_box(lod0, cx=tlx, cy=tly, z0=t_gz + 0.35, z1=t_gz + 4.60, hl=0.34, hw=0.16, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=steel_uv)
        _append_oriented_box(lod0, cx=tlx, cy=tly, z0=t_gz + 1.60, z1=t_gz + 4.10, hl=0.28, hw=0.175, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=display_uv)
        _append_oriented_box(lod1, cx=tlx, cy=tly, z0=t_gz - 0.20, z1=t_gz + 4.60, hl=0.36, hw=0.18, tx=tx, ty=ty, material="urb_curb_concrete")
        _append_oriented_box(col, cx=tlx, cy=tly, z0=t_gz - 0.20, z1=t_gz + 4.60, hl=0.36, hw=0.18, tx=tx, ty=ty, material="colmesh")
        break

    return True


# --------------------------------------------------------------------------- #
# Main Public Entrypoint
# --------------------------------------------------------------------------- #


def export_urban_dressing(
    urban_ir: UrbanExportIR | RoadNetworkIR | None = None,
    *,
    network_ir: RoadNetworkIR | None = None,
    buildings: Sequence[BuildingFootprint] = (),
    roads: Sequence[Any] = (),
    terrain_sampler: Callable[..., Any] | None = None,
    terrain_build: Any | None = None,
    level_id: str = "level",
    level_dir: Path | None = None,
    chunk_size_m: float = DEFAULT_CHUNK_SIZE_M,
    terrain_bounds: tuple[float, float, float, float] | None = None,
    parent: str = "urban_dressing",
    lod_thresholds: tuple[int, int] = DEFAULT_LOD_THRESHOLDS,
    nulldetail_px: int = DEFAULT_NULLDETAIL_PX,
    generate_textures: bool = True,
    tex_size: int = 256,
    osm_data: Any | None = None,
    projection: Any | None = None,
    private_yards: Sequence[Any] = (),
    local_overrides: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], UrbanDressingStats]:
    """Generate 750 m spatially-chunked urban dressing, АЗС, driveways & rural delineators.

    Produces:
    - Concrete sidewalks, beveled curbs (tapered at cuts), and 0.25 m gutter aprons
    - Concrete/tactile bus stop landing pads connected to nearby sidewalks
    - Landuse-aware district aprons, 1.8 m building-to-street entry walkways,
      and 3.6 m private-sector yard driveways from ``PrivateYard.gate_anchor``
    - Non-branded Russian АЗС (fuel stations) from real OSM ``amenity=fuel``
    - Rural roadside delineator posts (С1/С2) along highway curves & bridge approaches
    """
    stats = UrbanDressingStats()
    if level_dir is None:
        raise ValueError("level_dir must be provided")

    net: RoadNetworkIR | None = network_ir
    urban: UrbanExportIR | None = None
    if isinstance(urban_ir, RoadNetworkIR):
        net = urban_ir
        urban = urban_ir.urban
    elif urban_ir is not None:
        urban = urban_ir
    elif net is not None:
        urban = net.urban

    shapes_dir = Path(level_dir) / "art" / "shapes" / "urban"
    if shapes_dir.exists():
        shutil.rmtree(shapes_dir)

    if urban is None and not buildings and not roads and osm_data is None and not private_yards:
        return ([], stats)

    overrides = local_overrides or {}
    excluded_building_ids: set[int] = {
        int(x) for x in (overrides.get("excluded_building_ids") or overrides.get("suppressed_osm_ids") or ())
    }
    excluded_yard_ids: set[int] = {int(x) for x in (overrides.get("excluded_yard_ids") or ())}
    excluded_fuel_ids: set[int] = {int(x) for x in (overrides.get("excluded_fuel_ids") or ())}
    building_overrides: dict[str, dict[str, Any]] = {
        str(k): dict(v) for k, v in (overrides.get("building_overrides") or {}).items() if isinstance(v, dict)
    }

    ground_z = _make_ground_sampler(terrain_sampler, terrain_build)
    cell_size_m = float(getattr(terrain_build, "cell_size_m", 4.0) or 4.0)
    sw_step_m = 5.0 if cell_size_m <= 1.5 else 12.0
    builders = _ChunkBuilders(chunk_size_m=chunk_size_m)

    # 1. Build spatial keepout/intersection indices
    cw_geoms_by_seg: list[tuple[str, Polygon]] = []
    bridge_geoms: list[Polygon] = []
    bridge_portals: list[tuple[float, float]] = []
    junction_geoms: list[Polygon] = []
    crosswalk_geoms: list[Polygon] = []
    driveway_cuts: list[Polygon] = []
    building_geoms: list[Polygon] = []
    paved_road_lines: list[tuple[LineString, float]] = []
    paved_edge_points: list[tuple[float, float]] = []

    def _collect_road_edge_samples(pts_arr: NDArray[np.float64], half_w: float) -> None:
        dense = _resample_polyline(pts_arr, max_step_m=6.0)
        if dense.shape[0] < 2:
            return
        for side_s in ("left", "right"):
            nrms = _vertex_normals_for_side(dense, side_s)
            for k_pt in range(dense.shape[0]):
                paved_edge_points.append(
                    (
                        float(dense[k_pt, 0] + nrms[k_pt, 0] * (half_w + 0.15)),
                        float(dense[k_pt, 1] + nrms[k_pt, 1] * (half_w + 0.15)),
                    )
                )

    if net is not None:
        for seg in net.segments:
            if not seg.drivable or seg.tunnel or seg.points_xy.shape[0] < 2:
                continue
            line = LineString(seg.points_xy)
            if line.length < 0.5:
                continue
            if seg.bridge:
                bp = line.buffer(seg.half_width_m + 1.2, cap_style="round", join_style="mitre")
                if not bp.is_empty:
                    bridge_geoms.append(bp)
                bridge_portals.append((float(seg.points_xy[0, 0]), float(seg.points_xy[0, 1])))
                bridge_portals.append((float(seg.points_xy[-1, 0]), float(seg.points_xy[-1, 1])))
            elif seg.paved:
                paved_road_lines.append((line, seg.half_width_m))
                _collect_road_edge_samples(seg.points_xy, seg.half_width_m)
            cw_p = line.buffer(max(0.5, seg.half_width_m + 0.05), cap_style="flat", join_style="mitre")
            if isinstance(cw_p, Polygon) and not cw_p.is_empty:
                cw_geoms_by_seg.append((seg.segment_id, cw_p))
    elif roads:
        for r in roads:
            if not getattr(r, "drivable", True) or getattr(r, "tunnel", False):
                continue
            pts = getattr(r, "points", None)
            if pts is None or len(pts) < 2:
                continue
            pts_arr = np.asarray(pts, dtype=np.float64)
            line = LineString(pts_arr)
            hw = float(getattr(r, "width_m", 6.0) or 6.0) * 0.5
            sid = f"way{getattr(r, 'osm_id', 0)}"
            if getattr(r, "bridge", False):
                bp = line.buffer(hw + 1.2, cap_style="round", join_style="mitre")
                if not bp.is_empty:
                    bridge_geoms.append(bp)
                bridge_portals.append((float(pts_arr[0, 0]), float(pts_arr[0, 1])))
                bridge_portals.append((float(pts_arr[-1, 0]), float(pts_arr[-1, 1])))
            else:
                paved_road_lines.append((line, hw))
                _collect_road_edge_samples(pts_arr, hw)
            cw_p = line.buffer(max(0.5, hw + 0.05), cap_style="flat", join_style="mitre")
            if isinstance(cw_p, Polygon) and not cw_p.is_empty:
                cw_geoms_by_seg.append((sid, cw_p))

    if urban is not None:
        for jp in urban.junction_polys:
            if len(jp) >= 3:
                poly = Polygon(jp)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if isinstance(poly, Polygon) and not poly.is_empty:
                    junction_geoms.append(poly.buffer(0.25))
        for cp in urban.crosswalk_polys:
            if len(cp) >= 3:
                poly = Polygon(cp)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if isinstance(poly, Polygon) and not poly.is_empty:
                    crosswalk_geoms.append(poly.buffer(0.35))
        for da in urban.driveway_anchors:
            cut = Point(da.xy[0], da.xy[1]).buffer(max(1.5, da.curb_cut_width_m * 0.5))
            driveway_cuts.append(cut)

    # Add private-yard gate driveway curb-cuts before emitting curbs so curbs taper smoothly
    if private_yards and paved_edge_points:
        from scipy.spatial import cKDTree

        _pre_road_tree = cKDTree(np.asarray(paved_edge_points, dtype=np.float64))
        for yard in private_yards:
            owner_id = getattr(yard, "owner_osm_id", None)
            if owner_id is not None and int(owner_id) in excluded_yard_ids:
                continue
            gate = getattr(yard, "gate_anchor", None)
            if gate is None:
                continue
            d_g, idx_g = _pre_road_tree.query([float(gate[0]), float(gate[1])])
            if float(d_g) <= 28.0:
                sx, sy = paved_edge_points[int(idx_g)]
                driveway_cuts.append(Point(sx, sy).buffer(2.1))

    # Pre-extract OSM fuel stations so dual AZS entry/exit curb-cuts taper street curbs cleanly
    fuel_stations = _extract_osm_fuel_stations(
        osm_data,
        projection,
        excluded_ids=excluded_fuel_ids,
        extra_stations=overrides.get("extra_fuel_stations") or (),
    )
    prepared_fuel_stations: list[
        tuple[float, float, float, float, Polygon | None, tuple[float, float] | None, list[tuple[float, float]]]
    ] = []
    for _f_oid, fx, fy, f_poly in fuel_stations:
        if not _in_bounds(fx, fy, terrain_bounds, margin=12.0):
            continue
        tx_f, ty_f = 1.0, 0.0
        nearest_r_pt: tuple[float, float] | None = None
        drv_road_pts: list[tuple[float, float]] = []
        best_r_d = 60.0
        pt_f = Point(fx, fy)
        best_line: LineString | None = None
        best_hw = 3.5
        best_proj_s = 0.0
        for r_line, r_hw in paved_road_lines:
            d = float(r_line.distance(pt_f))
            if d < best_r_d:
                best_r_d = d
                best_line = r_line
                best_hw = r_hw
                best_proj_s = r_line.project(pt_f)
        if best_line is not None:
            p_on = best_line.interpolate(best_proj_s)
            p_a = best_line.interpolate(max(0.0, best_proj_s - 2.0))
            p_b = best_line.interpolate(min(best_line.length, best_proj_s + 2.0))
            rdx, rdy = float(p_b.x - p_a.x), float(p_b.y - p_a.y)
            rlen = math.hypot(rdx, rdy)
            if rlen > 1e-4:
                tx_f, ty_f = rdx / rlen, rdy / rlen
            vx_r, vy_r = fx - float(p_on.x), fy - float(p_on.y)
            vlen = math.hypot(vx_r, vy_r)
            out_ux, out_uy = (vx_r / vlen, vy_r / vlen) if vlen > 1e-4 else (-ty_f, tx_f)
            if vlen > 1e-4 and best_r_d <= best_hw + 2.5:
                fx = float(p_on.x) + out_ux * (best_hw + 6.5)
                fy = float(p_on.y) + out_uy * (best_hw + 6.5)
            nearest_r_pt = (
                float(p_on.x) + out_ux * (best_hw + 0.15),
                float(p_on.y) + out_uy * (best_hw + 0.15),
            )
            if best_line.length >= 6.0:
                s_off = min(7.0, 0.42 * best_line.length)
                for s_pt in (max(0.0, best_proj_s - s_off), min(best_line.length, best_proj_s + s_off)):
                    p_d = best_line.interpolate(s_pt)
                    rx_d = float(p_d.x) + out_ux * (best_hw + 0.15)
                    ry_d = float(p_d.y) + out_uy * (best_hw + 0.15)
                    drv_road_pts.append((rx_d, ry_d))
                    driveway_cuts.append(Point(rx_d, ry_d).buffer(2.8))
            else:
                drv_road_pts.append(nearest_r_pt)
                driveway_cuts.append(Point(nearest_r_pt[0], nearest_r_pt[1]).buffer(2.6))
        prepared_fuel_stations.append((fx, fy, tx_f, ty_f, f_poly, nearest_r_pt, drv_road_pts))

    # Also include road/bridge polygons from reservation_index if no RoadNetworkIR was supplied
    if net is None and not roads and urban is not None:
        for res in urban.reservation_index.reservations:
            if res.kind in {ReservationKind.CARRIAGEWAY.value, ReservationKind.BRIDGE.value} and res.segment_xy is not None:
                (ax, ay), (bx, by) = res.segment_xy
                line = LineString([(ax, ay), (bx, by)])
                if line.length > 0.2:
                    p = line.buffer(max(0.5, res.radius_m + 0.05), cap_style="round")
                    if isinstance(p, Polygon) and not p.is_empty:
                        if res.kind == ReservationKind.BRIDGE.value:
                            bridge_geoms.append(p.buffer(1.0))
                        else:
                            cw_geoms_by_seg.append((res.owner_id, p))

    fuel_way_ids = {int(f_oid) for f_oid, _, _, f_poly in fuel_stations if f_poly is not None}
    for b in buildings:
        b_oid = getattr(b, "osm_id", None)
        if b_oid is not None and int(b_oid) in fuel_way_ids:
            continue
        p = Polygon(b.ring, b.holes)
        if not p.is_valid:
            p = p.buffer(0)
        if isinstance(p, Polygon) and not p.is_empty and p.area > 0:
            building_geoms.append(p)

    all_cw_geoms = [p for _, p in cw_geoms_by_seg]
    cw_seg_ids = [sid for sid, _ in cw_geoms_by_seg]
    cw_tree = STRtree(all_cw_geoms) if all_cw_geoms else None
    bridge_tree = STRtree(bridge_geoms) if bridge_geoms else None
    junction_tree = STRtree(junction_geoms) if junction_geoms else None
    building_tree = STRtree(building_geoms) if building_geoms else None
    crosswalk_tree = STRtree(crosswalk_geoms) if crosswalk_geoms else None
    driveway_tree = STRtree(driveway_cuts) if driveway_cuts else None

    sw_extra_trees = (
        (bridge_tree, bridge_geoms),
        (building_tree, building_geoms),
    )
    cut_extra_trees = (
        (crosswalk_tree, crosswalk_geoms),
        (driveway_tree, driveway_cuts),
    )
    ramp_trigger_geoms = junction_geoms + crosswalk_geoms + driveway_cuts
    ramp_trigger_tree = STRtree(ramp_trigger_geoms) if ramp_trigger_geoms else None

    # 2. Urban Sidewalks & Beveled Curbs (with 0.25 m gutter apron, corner fillets & tapered end ramps)
    seg_by_id = {s.segment_id: s for s in net.segments} if net is not None else {}
    valid_edge_points: list[tuple[float, float]] = []
    sidewalk_points: list[tuple[float, float]] = []
    corridor_points: list[tuple[float, float]] = []
    prepared_sw_subruns: list[_PreparedSidewalkSubrun] = []
    if urban is not None:
        for sw_c in urban.sidewalk_corridors:
            if sw_c.centerline_xy.shape[0] >= 2:
                dense_sw = _resample_polyline(sw_c.centerline_xy, max_step_m=6.0)
                for pt in dense_sw:
                    px_sw, py_sw = float(pt[0]), float(pt[1])
                    sidewalk_points.append((px_sw, py_sw))
                    corridor_points.append((px_sw, py_sw))

        for edge in urban.carriageway_edges:
            if not edge.has_curb or edge.bridge or edge.points_xy.shape[0] < 2:
                continue
            seg_info = seg_by_id.get(edge.segment_id)
            if seg_info is not None and (not seg_info.paved or (seg_info.role == RoadRole.RESIDENTIAL.value and seg_info.half_width_m < 2.8)):
                continue
            line = LineString(edge.points_xy)
            if line.length < 3.0:
                continue

            sw_keepouts = _collect_keepouts_for_line(
                line,
                own_segment_id=edge.segment_id,
                cw_tree=cw_tree,
                all_cw_geoms=all_cw_geoms,
                cw_seg_ids=cw_seg_ids,
                extra_trees=sw_extra_trees,
            )
            sw_runs = _clip_line_against_keepouts(line, sw_keepouts, min_len_m=3.0)

            curb_cuts = _collect_keepouts_for_line(
                line,
                own_segment_id=edge.segment_id,
                cw_tree=None,
                all_cw_geoms=(),
                cw_seg_ids=(),
                extra_trees=cut_extra_trees,
            )
            curb_runs = _clip_line_against_keepouts(line, sw_keepouts + curb_cuts, min_len_m=2.5)
            eff_curb_off = max(0.18, min(0.40, float(edge.curb_offset_m))) if edge.curb_offset_m > 0.01 else 0.20

            for run in curb_runs:
                if terrain_bounds is not None:
                    mx, my = float(run[:, 0].mean()), float(run[:, 1].mean())
                    if not _in_bounds(mx, my, terrain_bounds, margin=1.5):
                        continue
                taper_start = False
                taper_end = False
                if ramp_trigger_tree is not None:
                    p0 = Point(float(run[0, 0]), float(run[0, 1]))
                    p1 = Point(float(run[-1, 0]), float(run[-1, 1]))
                    taper_start = any(
                        ramp_trigger_geoms[int(i)].distance(p0) <= 1.8
                        for i in ramp_trigger_tree.query(p0.buffer(1.8))
                    )
                    taper_end = any(
                        ramp_trigger_geoms[int(i)].distance(p1) <= 1.8
                        for i in ramp_trigger_tree.query(p1.buffer(1.8))
                    )
                stats.curb_segments += _emit_curb_run(
                    builders,
                    run,
                    edge.side,
                    ground_z,
                    curb_offset_m=eff_curb_off,
                    taper_start=taper_start,
                    taper_end=taper_end,
                )

            blocker_trees = (
                (cw_tree, all_cw_geoms, cw_seg_ids, edge.segment_id),
                (bridge_tree, bridge_geoms, None, None),
            )
            for run in sw_runs:
                if terrain_bounds is not None:
                    mx, my = float(run[:, 0].mean()), float(run[:, 1].mean())
                    if not _in_bounds(mx, my, terrain_bounds, margin=1.5):
                        continue
                subruns = _prepare_sidewalk_subruns(
                    run,
                    edge.side,
                    segment_id=edge.segment_id,
                    next_run_id=len(prepared_sw_subruns),
                    blocker_trees=blocker_trees,
                    building_tree=building_tree,
                    building_geoms=building_geoms,
                    curb_outer_offset_m=eff_curb_off,
                    max_step_m=sw_step_m,
                    terrain_bounds=terrain_bounds,
                )
                for sr in subruns:
                    prepared_sw_subruns.append(sr)
                    for k_pt in range(sr.in_xy.shape[0]):
                        vx = float(sr.in_xy[k_pt, 0])
                        vy = float(sr.in_xy[k_pt, 1])
                        valid_edge_points.append((vx, vy))
                        sidewalk_points.append((vx, vy))

        stats.corner_fillets += _emit_sidewalk_corner_fillets(
            builders,
            prepared_sw_subruns,
            ground_z,
            cw_tree=cw_tree,
            all_cw_geoms=all_cw_geoms,
            bridge_tree=bridge_tree,
            bridge_geoms=bridge_geoms,
            building_tree=building_tree,
            building_geoms=building_geoms,
            sidewalk_points=sidewalk_points,
            stats=stats,
            terrain_bounds=terrain_bounds,
        )

        def _near_cw(xy: tuple[float, float]) -> bool:
            if crosswalk_tree is None or not crosswalk_geoms:
                return False
            pt = Point(xy[0], xy[1])
            return any(crosswalk_geoms[int(i)].distance(pt) <= 4.0 for i in crosswalk_tree.query(pt.buffer(4.1)))

        for sr in prepared_sw_subruns:
            stats.sidewalk_segments += _emit_prepared_sidewalk_subrun(
                builders,
                sr,
                ground_z,
                tactile_start=(not sr.start_connected) and _near_cw(sr.start_mid),
                tactile_end=(not sr.end_connected) and _near_cw(sr.end_mid),
                stats=stats,
            )

    # 2b. Cross-Framed Pedestrian Guardrails (пешеходные ограждения) flanking marked arterial crosswalks
    ped_rail_centers: list[tuple[float, float]] = []
    if urban is not None and crosswalk_geoms:
        for edge in urban.carriageway_edges:
            if not edge.has_curb or edge.bridge or edge.points_xy.shape[0] < 2:
                continue
            seg_info = seg_by_id.get(edge.segment_id)
            if seg_info is not None and (
                not seg_info.paved
                or seg_info.role not in {RoadRole.HIGHWAY.value, RoadRole.ARTERIAL.value, RoadRole.COLLECTOR.value}
            ):
                continue
            line = LineString(edge.points_xy)
            if line.length < 6.0:
                continue
            near_cw = [crosswalk_geoms[int(i)] for i in crosswalk_tree.query(line.buffer(2.6))] if crosswalk_tree is not None else []
            if not near_cw:
                continue
            rail_keepouts = _collect_keepouts_for_line(
                line,
                own_segment_id=edge.segment_id,
                cw_tree=cw_tree,
                all_cw_geoms=all_cw_geoms,
                cw_seg_ids=cw_seg_ids,
                extra_trees=sw_extra_trees + cut_extra_trees,
            )
            valid_runs = _clip_line_against_keepouts(line, rail_keepouts, min_len_m=4.0)
            if not valid_runs:
                continue
            for cw_poly in near_cw:
                if cw_poly.distance(line) > 2.6:
                    continue
                for run in valid_runs:
                    r_line = LineString(run)
                    d_cw = r_line.distance(cw_poly)
                    if d_cw > 6.0:
                        continue
                    # Trim run to 8-12 m flanking the crosswalk opening, preserving the dropped-curb gap
                    r_len = r_line.length
                    target_len = min(12.0, r_len)
                    if target_len < 4.0:
                        continue
                    p_start = r_line.interpolate(0.0)
                    p_end = r_line.interpolate(r_len)
                    if p_start.distance(cw_poly) <= p_end.distance(cw_poly):
                        sub_coords = _resample_polyline(
                            np.asarray([r_line.interpolate(s).coords[0] for s in np.linspace(0.0, target_len, max(2, int(target_len / 2.0) + 1))], dtype=np.float64),
                            max_step_m=2.0,
                        )
                    else:
                        sub_coords = _resample_polyline(
                            np.asarray([r_line.interpolate(s).coords[0] for s in np.linspace(r_len - target_len, r_len, max(2, int(target_len / 2.0) + 1))], dtype=np.float64),
                            max_step_m=2.0,
                        )
                    rmx, rmy = float(sub_coords[:, 0].mean()), float(sub_coords[:, 1].mean())
                    if not _in_bounds(rmx, rmy, terrain_bounds, margin=1.5):
                        continue
                    if any((rmx - px) ** 2 + (rmy - py) ** 2 < 16.0 for px, py in ped_rail_centers):
                        continue
                    bays = _emit_ped_guardrail_run(builders, sub_coords, edge.side, ground_z)
                    if bays > 0:
                        ped_rail_centers.append((rmx, rmy))
                        stats.ped_guardrail_bays += bays

    # 3. Bus Stop Landing Pads, Extended Connectors (<=22 m), Crosswalk Links & Shelters
    from scipy.spatial import cKDTree

    sw_pt_arr = np.asarray(sidewalk_points, dtype=np.float64) if sidewalk_points else None
    sw_kd_tree = cKDTree(sw_pt_arr) if sw_pt_arr is not None and sw_pt_arr.shape[0] > 0 else None
    corr_pt_arr = np.asarray(corridor_points, dtype=np.float64) if corridor_points else None
    corr_kd_tree = cKDTree(corr_pt_arr) if corr_pt_arr is not None and corr_pt_arr.shape[0] > 0 else None
    sw_poly_list = list(stats.hardscape_concrete_polys)
    sw_poly_tree = STRtree(sw_poly_list) if sw_poly_list else None
    apron_blockers = all_cw_geoms + bridge_geoms + junction_geoms
    apron_blk_tree = STRtree(apron_blockers) if apron_blockers else None

    placed_stops: list[tuple[float, float]] = []
    furniture_pts: list[tuple[float, float]] = []

    def _furniture_clear(fx: float, fy: float, min_sep_m: float = 1.4) -> bool:
        if not _in_bounds(fx, fy, terrain_bounds, margin=2.0):
            return False
        if any((fx - ox_f) ** 2 + (fy - oy_f) ** 2 < min_sep_m * min_sep_m for ox_f, oy_f in furniture_pts):
            return False
        pt = Point(fx, fy)
        if cw_tree is not None and any(all_cw_geoms[int(i)].distance(pt) < 0.8 for i in cw_tree.query(pt.buffer(0.9))):
            return False
        if building_tree is not None and any(building_geoms[int(i)].distance(pt) < 0.6 for i in building_tree.query(pt.buffer(0.7))):
            return False
        if crosswalk_tree is not None and any(crosswalk_geoms[int(i)].distance(pt) < 1.2 for i in crosswalk_tree.query(pt.buffer(1.3))):
            return False
        return True

    def _emit_pad_connector(pad_poly: Polygon, target_xy: tuple[float, float]) -> bool:
        tx_p, ty_p = target_xy
        p_near, _ = nearest_points(pad_poly.exterior, Point(tx_p, ty_p))
        conn_len = math.hypot(tx_p - float(p_near.x), ty_p - float(p_near.y))
        if not (0.30 <= conn_len <= 22.0):
            return False
        conn_geom = LineString([(float(p_near.x), float(p_near.y)), (tx_p, ty_p)]).buffer(
            1.0, cap_style="flat", join_style="mitre"
        )
        conn_geom = _clip_apron_against(
            conn_geom,
            building_tree=building_tree,
            building_geoms=building_geoms,
            blocker_tree=apron_blk_tree,
            blockers=apron_blockers,
        )
        try:
            conn_geom = conn_geom.difference(pad_poly.buffer(-0.08))
        except Exception:
            pass
        for part in getattr(conn_geom, "geoms", [conn_geom]):
            if isinstance(part, Polygon) and part.area >= 1.2:
                if _emit_polygon_apron(
                    builders,
                    part,
                    "urb_sidewalk_paving",
                    ground_z,
                    lift_m=0.135,
                    skirt_m=0.28,
                    tile_size_m=2.5,
                    include_lod1=True,
                    stats=stats,
                ):
                    stats.bus_connectors += 1
                    return True
        return False

    def _try_bus_pad(
        cx: float,
        cy: float,
        tx: float,
        ty: float,
        side: str,
        length_m: float,
        depth_m: float,
        *,
        has_shelter: bool = True,
    ) -> None:
        if not _in_bounds(cx, cy, terrain_bounds, margin=3.0):
            return
        if any((cx - sx) ** 2 + (cy - sy) ** 2 < 25.0 for sx, sy in placed_stops):
            return
        if bridge_tree is not None and any(bridge_geoms[int(i)].contains(Point(cx, cy)) for i in bridge_tree.query(Point(cx, cy))):
            return
        emitted_pads: list[tuple[Polygon, float, float]] = []
        n = _emit_bus_stop_pad(
            builders,
            cx=cx,
            cy=cy,
            tangent_xy=(tx, ty),
            side=side,
            length_m=length_m,
            depth_m=depth_m,
            ground_z=ground_z,
            carriageway_tree=cw_tree,
            carriageway_geoms=all_cw_geoms,
            out_pads=emitted_pads,
            stats=stats,
        )
        if n > 0:
            placed_stops.append((cx, cy))
            stats.bus_stop_pads += n
            pad_poly, pad_cx, pad_cy = emitted_pads[0]
            # Connect bus stop boarding pad to nearest sidewalk / setback corridor (<= 22 m)
            sw_target_dir: tuple[float, float] | None = None
            pad_excl = pad_poly.buffer(0.25)
            cand_pts: list[tuple[float, float]] = []
            for kd_t, kd_a in ((corr_kd_tree, corr_pt_arr), (sw_kd_tree, sw_pt_arr)):
                if kd_t is None or kd_a is None:
                    continue
                k_q = min(12, int(kd_a.shape[0]))
                dists_s, idxs_s = kd_t.query([pad_cx, pad_cy], k=k_q)
                if k_q == 1:
                    dists_s, idxs_s = [float(dists_s)], [int(idxs_s)]
                for ds_val, is_val in zip(dists_s, idxs_s, strict=True):
                    if float(ds_val) > 22.0:
                        break
                    px_s, py_s = float(kd_a[int(is_val), 0]), float(kd_a[int(is_val), 1])
                    if not pad_excl.contains(Point(px_s, py_s)):
                        cand_pts.append((px_s, py_s))
                        break
            if cand_pts:
                best_pt = min(cand_pts, key=lambda pt_c: pad_poly.distance(Point(pt_c[0], pt_c[1])))
                if _emit_pad_connector(pad_poly, best_pt):
                    sw_target_dir = (best_pt[0] - pad_cx, best_pt[1] - pad_cy)

            # Also link nearby crosswalk landing within <= 22 m so zero grass gap separates pad and crossing
            if crosswalk_tree is not None and crosswalk_geoms:
                for cw_i in crosswalk_tree.query(pad_poly.buffer(22.0)):
                    cw_p = crosswalk_geoms[int(cw_i)]
                    if cw_p.distance(pad_poly) > 22.0:
                        continue
                    p_pad, p_cw = nearest_points(pad_poly.exterior, cw_p.exterior)
                    dx_c, dy_c = float(p_cw.x - p_pad.x), float(p_cw.y - p_pad.y)
                    d_c = math.hypot(dx_c, dy_c)
                    if d_c < 0.35 or d_c > 22.0:
                        continue
                    if sw_target_dir is not None:
                        s_len = max(1e-6, math.hypot(sw_target_dir[0], sw_target_dir[1]))
                        if (dx_c / d_c) * (sw_target_dir[0] / s_len) + (dy_c / d_c) * (sw_target_dir[1] / s_len) > 0.85:
                            continue
                    # Step 0.35 m outside crosswalk edge toward bus pad so connector doesn't enter carriageway
                    tx_c = float(p_cw.x) - (dx_c / d_c) * 0.35
                    ty_c = float(p_cw.y) - (dy_c / d_c) * 0.35
                    _emit_pad_connector(pad_poly, (tx_c, ty_c))

            shelter_emitted = False
            if has_shelter:
                shelter_emitted = _emit_bus_shelter(
                    builders,
                    pad_cx=pad_cx,
                    pad_cy=pad_cy,
                    pad_depth_m=depth_m,
                    tx=tx,
                    ty=ty,
                    side=side,
                    ground_z=ground_z,
                    building_tree=building_tree,
                    building_geoms=building_geoms,
                    cw_tree=cw_tree,
                    all_cw_geoms=all_cw_geoms,
                    bridge_tree=bridge_tree,
                    bridge_geoms=bridge_geoms,
                    crosswalk_tree=crosswalk_tree,
                    crosswalk_geoms=crosswalk_geoms,
                    furniture_pts=furniture_pts,
                    stats=stats,
                )

            if not shelter_emitted:
                tlen = max(1e-6, math.hypot(tx, ty))
                utx, uty = tx / tlen, ty / tlen
                ox_n, oy_n = (-uty, utx) if side == "left" else (uty, -utx)
                bx = cx + ox_n * 0.85 - utx * 1.8
                by = cy + oy_n * 0.85 - uty * 1.8
                if _furniture_clear(bx, by):
                    _emit_urban_bench(builders, x=bx, y=by, tx=utx, ty=uty, ground_z=ground_z)
                    furniture_pts.append((bx, by))
                    stats.benches += 1
                ux = cx + ox_n * 0.65 + utx * 2.1
                uy = cy + oy_n * 0.65 + uty * 2.1
                if _furniture_clear(ux, uy):
                    _emit_trash_bin(builders, x=ux, y=uy, tx=utx, ty=uty, ground_z=ground_z)
                    furniture_pts.append((ux, uy))
                    stats.trash_bins += 1

    stop_shelter_by_id: dict[str, bool] = {}
    if net is not None:
        for bs in net.bus_stops:
            stop_shelter_by_id[bs.stop_id] = bool(getattr(bs, "has_shelter", True))
            seg = net.get_segment(bs.segment_id)
            if seg is not None and seg.bridge:
                continue
            _try_bus_pad(
                bs.xy[0], bs.xy[1], bs.tangent_xy[0], bs.tangent_xy[1], bs.side,
                14.0 if bs.has_bay else 10.0, 2.5, has_shelter=bool(getattr(bs, "has_shelter", True)),
            )
    if urban is not None:
        for bb in urban.bus_bay_anchors:
            _try_bus_pad(
                bb.xy[0], bb.xy[1], bb.tangent_xy[0], bb.tangent_xy[1], bb.side,
                bb.bay_length_m, max(2.4, bb.bay_depth_m),
                has_shelter=stop_shelter_by_id.get(bb.stop_id, True),
            )

    # 4. Landuse-Aware District Aprons, Courtyard Drives, Pocket Parking & Multi-Entrance Walkways
    walkway_targets = list(sidewalk_points) if sidewalk_points else list(valid_edge_points)
    if not walkway_targets:
        walkway_targets = list(paved_edge_points)
    edge_pt_arr = np.asarray(walkway_targets, dtype=np.float64) if walkway_targets else None
    edge_kd_tree = cKDTree(edge_pt_arr) if edge_pt_arr is not None and edge_pt_arr.shape[0] > 0 else None

    road_edge_arr = np.asarray(paved_edge_points or valid_edge_points, dtype=np.float64) if (paved_edge_points or valid_edge_points) else None
    road_edge_kd_tree = cKDTree(road_edge_arr) if road_edge_arr is not None and road_edge_arr.shape[0] > 0 else None

    yard_owner_ids: set[int] = set()
    for yard in private_yards:
        oid_y = getattr(yard, "owner_osm_id", None)
        if oid_y is not None:
            yard_owner_ids.add(int(oid_y))

    placed_parking_polys: list[Polygon] = []
    placed_parking_grid: dict[tuple[int, int], list[Polygon]] = {}
    courtyard_drive_polys: list[Polygon] = []
    cw_bridge_blockers = all_cw_geoms + bridge_geoms
    cw_bridge_tree = STRtree(cw_bridge_blockers) if cw_bridge_blockers else None

    building_contexts: list[tuple[int, BuildingFootprint, Polygon, bool, bool, dict[str, Any], list[tuple[float, float]]]] = []

    for b_idx, fp in enumerate(buildings):
        if fp.part or fp.min_height_m > 0.5:
            continue
        if fp.osm_id in excluded_building_ids:
            stats.overrides_applied += 1
            continue
        b_ovr = building_overrides.get(str(fp.osm_id), {})
        if b_ovr:
            stats.overrides_applied += 1
        if b_ovr.get("skip_apron") and b_ovr.get("skip_walkway"):
            continue

        lu_zone = (getattr(fp, "landuse_zone", "") or "").strip().lower()
        is_commercial = fp.klass == "commercial" or bool(getattr(fp, "shop", "")) or lu_zone in {"commercial", "retail"}
        is_civic = fp.klass in {"school", "hospital", "civic", "public"}
        is_industrial = fp.klass == "industrial" or lu_zone == "industrial"
        is_apartment = fp.klass == "apartments" or (
            fp.levels >= 2.5 and not is_commercial and not is_civic and not is_industrial
        )
        qualifies_apron = (
            is_apartment
            or is_commercial
            or is_civic
            or is_industrial
            or (fp.klass == "yes" and fp.area_m2 >= 220.0)
        )
        qualifies_walkway = qualifies_apron or (
            fp.klass in {"house", "yes"}
            and fp.area_m2 >= 25.0
            and fp.osm_id not in yard_owner_ids
            and sw_kd_tree is not None
        )
        if (not qualifies_apron and not qualifies_walkway) or fp.area_m2 < 25.0:
            continue

        cx, cy = fp.centroid
        if not _in_bounds(cx, cy, terrain_bounds, margin=3.0):
            continue

        b_poly = Polygon(fp.ring, fp.holes)
        if not b_poly.is_valid:
            b_poly = b_poly.buffer(0)
        if not isinstance(b_poly, Polygon) or b_poly.is_empty:
            continue

        local_courtyard_pts: list[tuple[float, float]] = []
        apron_geom_parts: list[Polygon] = []

        if qualifies_apron and not b_ovr.get("skip_apron"):
            if is_commercial:
                apron_buf = 2.8
                apron_mat = "urb_sidewalk_paving"
            elif is_civic:
                apron_buf = 2.4
                apron_mat = "urb_sidewalk_paving"
            elif is_industrial:
                apron_buf = 3.4
                apron_mat = "urb_courtyard_asphalt"
            else:
                apron_buf = 2.2
                apron_mat = "urb_courtyard_asphalt"
            if isinstance(b_ovr.get("apron_material"), str):
                apron_mat = b_ovr["apron_material"]

            try:
                apron: Any = b_poly.buffer(apron_buf, join_style="mitre", mitre_limit=2.0).difference(
                    b_poly.buffer(-0.20)
                )
                apron = _clip_apron_against(
                    apron,
                    building_tree=building_tree,
                    building_geoms=building_geoms,
                    skip_b_idx=b_idx,
                    blocker_tree=apron_blk_tree,
                    blockers=apron_blockers,
                )
                emitted_apron = False
                for part in getattr(apron, "geoms", [apron]):
                    if isinstance(part, Polygon) and _emit_polygon_apron(
                        builders,
                        part,
                        apron_mat,
                        ground_z,
                        lift_m=0.045,
                        skirt_m=0.28,
                        tile_size_m=3.5,
                        include_lod1=True,
                        stats=stats,
                    ):
                        emitted_apron = True
                        apron_geom_parts.append(part)
                if emitted_apron:
                    stats.courtyard_aprons += 1
            except Exception:
                pass

        # Apartment procedural courtyard access drive (3.6 m asphalt <= 38 m), pocket parking bays & courtyard furniture
        if is_apartment and not b_ovr.get("skip_apron"):
            # 1) Courtyard access drive linking apartment apron to nearest non-crosswalk paved road edge <= 38 m
            if road_edge_arr is not None and road_edge_kd_tree is not None:
                k_near = min(12, int(road_edge_arr.shape[0]))
                dists_r, idxs_r = road_edge_kd_tree.query([cx, cy], k=k_near)
                if k_near == 1:
                    dists_r = [float(dists_r)]
                    idxs_r = [int(idxs_r)]
                for _dr, ir in zip(dists_r, idxs_r, strict=True):
                    rx, ry = float(road_edge_arr[int(ir), 0]), float(road_edge_arr[int(ir), 1])
                    rpt = Point(rx, ry)
                    if crosswalk_tree is not None and any(crosswalk_geoms[int(ci)].buffer(1.0).contains(rpt) for ci in crosswalk_tree.query(rpt.buffer(1.1))):
                        continue
                    ap_pt, _ = nearest_points(b_poly.exterior, rpt)
                    ax_p, ay_p = float(ap_pt.x), float(ap_pt.y)
                    d_edge = math.hypot(rx - ax_p, ry - ay_p)
                    if not (2.0 <= d_edge <= 38.0):
                        continue
                    ux_c, uy_c = (rx - ax_p) / d_edge, (ry - ay_p) / d_edge
                    start_x, start_y = ax_p + ux_c * 1.4, ay_p + uy_c * 1.4
                    if math.hypot(rx - start_x, ry - start_y) < 1.2:
                        continue
                    cdrv_poly = LineString([(start_x, start_y), (rx, ry)]).buffer(
                        1.80, cap_style="flat", join_style="mitre"
                    )
                    cdrv_poly = _clip_apron_against(
                        cdrv_poly,
                        building_tree=building_tree,
                        building_geoms=building_geoms,
                        skip_b_idx=None,
                        blocker_tree=cw_bridge_tree,
                        blockers=cw_bridge_blockers,
                        building_margin_m=0.12,
                        blocker_margin_m=0.04,
                    )
                    emitted_cdrv = False
                    for part in getattr(cdrv_poly, "geoms", [cdrv_poly]):
                        if isinstance(part, Polygon) and part.area >= 4.0:
                            if _emit_polygon_apron(
                                builders,
                                part,
                                "urb_courtyard_asphalt",
                                ground_z,
                                lift_m=0.042,
                                skirt_m=0.26,
                                tile_size_m=3.5,
                                include_lod1=True,
                                stats=stats,
                            ):
                                courtyard_drive_polys.append(part)
                                emitted_cdrv = True
                                for frac in (0.35, 0.65, 0.90):
                                    cpx = start_x + (rx - start_x) * frac
                                    cpy = start_y + (ry - start_y) * frac
                                    if b_poly.distance(Point(cpx, cpy)) >= 2.0:
                                        local_courtyard_pts.append((cpx, cpy))
                    if emitted_cdrv:
                        stats.courtyard_drives += 1
                    break

            # 2) Procedural pocket parking bay (5.0 m x 10.0 m asphalt pad + low concrete curb edge)
            try:
                mrr = b_poly.minimum_rotated_rectangle
                mcoords = list(mrr.exterior.coords)
                if len(mcoords) >= 5:
                    edges_c: list[tuple[float, tuple[float, float], tuple[float, float], tuple[float, float]]] = []
                    # Ensure CCW exterior
                    ma = sum(mcoords[k][0] * mcoords[k + 1][1] - mcoords[k + 1][0] * mcoords[k][1] for k in range(4))
                    if ma < 0:
                        mcoords = mcoords[::-1]
                    for k in range(4):
                        x0_m, y0_m = float(mcoords[k][0]), float(mcoords[k][1])
                        x1_m, y1_m = float(mcoords[k + 1][0]), float(mcoords[k + 1][1])
                        elen = math.hypot(x1_m - x0_m, y1_m - y0_m)
                        if elen < 6.0:
                            continue
                        etx, ety = (x1_m - x0_m) / elen, (y1_m - y0_m) / elen
                        enx, eny = ety, -etx  # outward normal of CCW polygon
                        edges_c.append((elen, (0.5 * (x0_m + x1_m), 0.5 * (y0_m + y1_m)), (etx, ety), (enx, eny)))
                    # Prefer courtyard side (away from nearest road) & longer edges first
                    away_vec = (0.0, 0.0)
                    if road_edge_arr is not None and road_edge_kd_tree is not None:
                        _dr_p, ir_p = road_edge_kd_tree.query([cx, cy])
                        away_vec = (cx - float(road_edge_arr[int(ir_p), 0]), cy - float(road_edge_arr[int(ir_p), 1]))
                    edges_c.sort(
                        key=lambda e: (
                            e[3][0] * away_vec[0] + e[3][1] * away_vec[1] > 0.0,
                            e[0],
                        ),
                        reverse=True,
                    )
                    for _elen, (emx, emy), (etx, ety), (enx, eny) in edges_c:
                        pcx = emx + enx * 4.8
                        pcy = emy + eny * 4.8
                        if not _in_bounds(pcx, pcy, terrain_bounds, margin=4.0):
                            continue
                        # 10.0 m long (hl=5.0) x 5.0 m deep (hw=2.5)
                        p_bay = _oriented_rect_poly(pcx, pcy, etx, ety, hl=5.0, hw=2.5)
                        if building_tree is not None and any(building_geoms[int(bi)].buffer(0.35).intersects(p_bay) for bi in building_tree.query(p_bay.buffer(0.4))):
                            continue
                        if apron_blk_tree is not None and any(apron_blockers[int(ai)].buffer(0.6).intersects(p_bay) for ai in apron_blk_tree.query(p_bay.buffer(0.7))):
                            continue
                        if sw_poly_tree is not None and any(sw_poly_list[int(si)].buffer(0.2).intersects(p_bay) for si in sw_poly_tree.query(p_bay.buffer(0.3))):
                            continue
                        gx_bay = int(math.floor(pcx / 16.0))
                        gy_bay = int(math.floor(pcy / 16.0))
                        nearby_bays = [
                            pp
                            for ddx in (-1, 0, 1)
                            for ddy in (-1, 0, 1)
                            for pp in placed_parking_grid.get((gx_bay + ddx, gy_bay + ddy), ())
                        ]
                        if any(pp.distance(p_bay) <= 0.5 for pp in nearby_bays):
                            continue
                        if _emit_polygon_apron(
                            builders,
                            p_bay,
                            "urb_courtyard_asphalt",
                            ground_z,
                            lift_m=0.042,
                            skirt_m=0.26,
                            tile_size_m=3.5,
                            include_lod1=True,
                            stats=stats,
                        ):
                            placed_parking_polys.append(p_bay)
                            placed_parking_grid.setdefault((gx_bay, gy_bay), []).append(p_bay)
                            local_courtyard_pts.append((pcx, pcy))
                            stats.parking_bays += 1
                            # Low concrete curb edge around the 3 inner/end edges of the parking pocket
                            c_pts = [
                                (pcx - 5.0 * etx - 2.5 * enx, pcy - 5.0 * ety - 2.5 * eny),
                                (pcx - 5.0 * etx + 2.5 * enx, pcy - 5.0 * ety + 2.5 * eny),
                                (pcx + 5.0 * etx + 2.5 * enx, pcy + 5.0 * ety + 2.5 * eny),
                                (pcx + 5.0 * etx - 2.5 * enx, pcy + 5.0 * ety - 2.5 * eny),
                            ]
                            _emit_low_curb_line(builders, LineString(c_pts), ground_z, half_width_m=0.075, height_m=0.10, include_lod1=False)
                            break
            except Exception:
                pass

            # 3) Courtyard benches & trash urns on apartment apron edges
            if apron_geom_parts:
                ap_ref = max(apron_geom_parts, key=lambda p: p.area)
                rp_f = ap_ref.representative_point()
                fx_c, fy_c = float(rp_f.x), float(rp_f.y)
                b_dir_x, b_dir_y = cx - fx_c, cy - fy_c
                bl = max(1e-6, math.hypot(b_dir_x, b_dir_y))
                # Bench tangent orthogonal to building normal so backrest faces building
                ftx, fty = -b_dir_y / bl, b_dir_x / bl
                gx_fc, gy_fc = int(math.floor(fx_c / 16.0)), int(math.floor(fy_c / 16.0))
                pt_fc = Point(fx_c, fy_c)
                in_parking = any(
                    pp.contains(pt_fc)
                    for ddx in (-1, 0, 1)
                    for ddy in (-1, 0, 1)
                    for pp in placed_parking_grid.get((gx_fc + ddx, gy_fc + ddy), ())
                )
                if _furniture_clear(fx_c, fy_c, min_sep_m=2.0) and not in_parking:
                    _emit_urban_bench(builders, x=fx_c, y=fy_c, tx=ftx, ty=fty, ground_z=ground_z)
                    furniture_pts.append((fx_c, fy_c))
                    stats.benches += 1
                    ux_c, uy_c = fx_c + ftx * 1.4, fy_c + fty * 1.4
                    if _furniture_clear(ux_c, uy_c, min_sep_m=1.0):
                        _emit_trash_bin(builders, x=ux_c, y=uy_c, tx=ftx, ty=fty, ground_z=ground_z)
                        furniture_pts.append((ux_c, uy_c))
                        stats.trash_bins += 1

        if qualifies_walkway and not b_ovr.get("skip_walkway"):
            building_contexts.append((b_idx, fp, b_poly, is_apartment, qualifies_apron, b_ovr, local_courtyard_pts))

    # 4a-walkways: Up to 3 building entrance walkways (up to 35 m) to nearest sidewalk or courtyard drive/apron
    for b_idx, fp, b_poly, is_apartment, qualifies_apron, _b_ovr, local_courtyard_pts in building_contexts:
        if edge_pt_arr is None and not local_courtyard_pts:
            continue
        cx, cy = fp.centroid
        # Build up to 3 candidate doorway anchors on building perimeter
        anchors: list[tuple[float, float]] = []
        for ent in fp.entrances:
            ex_e, ey_e = float(ent[0]), float(ent[1])
            if not any((ex_e - ax) ** 2 + (ey_e - ay) ** 2 < 9.0 for ax, ay in anchors):
                anchors.append((ex_e, ey_e))
            if len(anchors) >= 3:
                break
        if not anchors:
            if edge_pt_arr is not None and edge_kd_tree is not None:
                _, idx_c = edge_kd_tree.query([cx, cy])
                sx0, sy0 = float(edge_pt_arr[int(idx_c), 0]), float(edge_pt_arr[int(idx_c), 1])
                front_pt, _ = nearest_points(b_poly.exterior, Point(sx0, sy0))
                anchors.append((float(front_pt.x), float(front_pt.y)))
                # Add opposite courtyard-side anchor for apartments or large commercial/civic buildings
                if (is_apartment or (qualifies_apron and fp.area_m2 >= 180.0)) and local_courtyard_pts:
                    opp_x = 2.0 * cx - float(front_pt.x)
                    opp_y = 2.0 * cy - float(front_pt.y)
                    back_pt, _ = nearest_points(b_poly.exterior, Point(opp_x, opp_y))
                    bx_p, by_p = float(back_pt.x), float(back_pt.y)
                    if (bx_p - anchors[0][0]) ** 2 + (by_p - anchors[0][1]) ** 2 >= 16.0:
                        anchors.append((bx_p, by_p))

        if edge_kd_tree is None and not local_courtyard_pts:
            continue

        for ex, ey in anchors[:3]:
            dist = float("inf")
            sx, sy = 0.0, 0.0
            if edge_kd_tree is not None and edge_pt_arr is not None:
                d_edge_w, nearest_i = edge_kd_tree.query([ex, ey])
                dist = float(d_edge_w)
                sx = float(edge_pt_arr[int(nearest_i), 0])
                sy = float(edge_pt_arr[int(nearest_i), 1])
            for cpx_w, cpy_w in local_courtyard_pts:
                d_cw = math.hypot(cpx_w - ex, cpy_w - ey)
                if d_cw < dist:
                    dist = d_cw
                    sx, sy = cpx_w, cpy_w
            if not (1.8 <= dist <= 35.0):
                continue
            w_line = LineString([(ex, ey), (sx, sy)])
            try:
                w_poly: Any = w_line.buffer(0.90, cap_style="flat", join_style="mitre")  # 1.8 m wide walkway
                w_poly = w_poly.difference(b_poly.buffer(0.08))
                w_poly = _clip_apron_against(
                    w_poly,
                    building_tree=building_tree,
                    building_geoms=building_geoms,
                    skip_b_idx=b_idx,
                    blocker_tree=apron_blk_tree,
                    blockers=apron_blockers,
                    building_margin_m=0.0,
                    blocker_margin_m=0.0,
                )
                for part in getattr(w_poly, "geoms", [w_poly]):
                    if isinstance(part, Polygon) and part.area >= 2.8:
                        if _emit_polygon_apron(
                            builders,
                            part,
                            "urb_sidewalk_paving",
                            ground_z,
                            lift_m=0.055,
                            skirt_m=0.24,
                            tile_size_m=2.5,
                            include_lod1=False,
                            stats=stats,
                        ):
                            stats.entry_walkways += 1
                            if is_apartment:
                                w_dx, w_dy = sx - ex, sy - ey
                                w_len = max(1e-6, math.hypot(w_dx, w_dy))
                                w_tx, w_ty = w_dx / w_len, w_dy / w_len
                                w_nx, w_ny = -w_ty, w_tx
                                back_dist = min(w_len * 0.5, 1.8)
                                if w_len >= 2.4:
                                    mx_b = sx - w_tx * back_dist
                                    my_b = sy - w_ty * back_dist
                                    for side_b in (-1.35, 1.35):
                                        bx_p = mx_b + w_nx * side_b
                                        by_p = my_b + w_ny * side_b
                                        if _furniture_clear(bx_p, by_p, min_sep_m=1.2):
                                            _emit_yard_bollard(builders, x=bx_p, y=by_p, ground_z=ground_z)
                                            furniture_pts.append((bx_p, by_p))
                                            stats.yard_bollards += 1
                            break
            except Exception:
                pass

    # 4b. Private-sector driveways (3.6 m compacted/worn-asphalt aprons from PrivateYard.gate_anchor to street)
    driveway_requests: list[tuple[tuple[float, float], tuple[float, float] | None]] = []
    for yard in private_yards:
        owner_id = getattr(yard, "owner_osm_id", None)
        if owner_id is not None and (int(owner_id) in excluded_yard_ids or int(owner_id) in excluded_building_ids):
            stats.overrides_applied += 1
            continue
        gate = getattr(yard, "gate_anchor", None)
        if gate is not None:
            driveway_requests.append(((float(gate[0]), float(gate[1])), None))
    for ex_drv in overrides.get("extra_driveways") or ():
        if isinstance(ex_drv, dict) and ex_drv.get("xy"):
            xy = ex_drv["xy"]
            tgt = ex_drv.get("target_xy")
            driveway_requests.append(
                ((float(xy[0]), float(xy[1])), (float(tgt[0]), float(tgt[1])) if tgt else None)
            )
            stats.overrides_applied += 1

    if driveway_requests and road_edge_arr is not None and road_edge_kd_tree is not None:
        for (gx, gy), explicit_tgt in driveway_requests:
            if not _in_bounds(gx, gy, terrain_bounds, margin=2.0):
                continue
            if explicit_tgt is not None:
                sx, sy = explicit_tgt
                dist_d = math.hypot(sx - gx, sy - gy)
            else:
                dist_raw, idx_r = road_edge_kd_tree.query([gx, gy])
                dist_d = float(dist_raw)
                sx, sy = float(road_edge_arr[int(idx_r), 0]), float(road_edge_arr[int(idx_r), 1])
            if not (1.5 <= dist_d <= 28.0):
                continue
            dx_d, dy_d = sx - gx, sy - gy
            d_len = max(1e-6, math.hypot(dx_d, dy_d))
            ux_d, uy_d = dx_d / d_len, dy_d / d_len
            gx_in = gx - ux_d * 0.5
            gy_in = gy - uy_d * 0.5
            drv_poly = LineString([(gx_in, gy_in), (sx, sy)]).buffer(
                1.80, cap_style="flat", join_style="mitre"
            )
            drv_poly = _clip_apron_against(
                drv_poly,
                building_tree=building_tree,
                building_geoms=building_geoms,
                blocker_tree=apron_blk_tree,
                blockers=apron_blockers,
                building_margin_m=0.10,
                blocker_margin_m=0.05,
            )
            for part in getattr(drv_poly, "geoms", [drv_poly]):
                if isinstance(part, Polygon) and part.area >= 3.5:
                    if _emit_polygon_apron(
                        builders,
                        part,
                        "urb_courtyard_asphalt",
                        ground_z,
                        lift_m=0.042,
                        skirt_m=0.26,
                        tile_size_m=3.5,
                        include_lod1=True,
                        stats=stats,
                    ):
                        stats.driveways += 1
                        break

    # 4c. Non-branded Russian АЗС (fuel stations) from real OSM amenity=fuel
    for fx, fy, tx_f, ty_f, f_poly, nearest_r_pt, drv_road_pts in prepared_fuel_stations:
        if cw_tree is not None and any(all_cw_geoms[int(i)].contains(Point(fx, fy)) for i in cw_tree.query(Point(fx, fy))):
            continue
        if _emit_azs_station(
            builders,
            cx=fx,
            cy=fy,
            tx=tx_f,
            ty=ty_f,
            footprint_poly=f_poly,
            nearest_road_pt=nearest_r_pt,
            driveway_road_pts=drv_road_pts,
            ground_z=ground_z,
            building_tree=building_tree,
            building_geoms=building_geoms,
            blocker_tree=cw_bridge_tree,
            blockers=cw_bridge_blockers,
            terrain_bounds=terrain_bounds,
            stats=stats,
        ):
            stats.fuel_stations += 1

    # 5. Rural Roadside Delineator Posts (сигнальные столбики С1/С2)
    delineator_candidates: list[tuple[NDArray[np.float64], float, str]] = []
    if net is not None:
        for seg in net.segments:
            if (
                seg.drivable
                and not seg.tunnel
                and not seg.bridge
                and not seg.in_settlement
                and seg.highway in _RURAL_DELINEATOR_HIGHWAYS
                and seg.points_xy.shape[0] >= 2
            ):
                delineator_candidates.append((seg.points_xy, seg.half_width_m, seg.highway))
    elif roads:
        for r in roads:
            hw_tag = str(getattr(r, "highway", "") or "")
            if (
                getattr(r, "drivable", True)
                and not getattr(r, "tunnel", False)
                and not getattr(r, "bridge", False)
                and hw_tag in _RURAL_DELINEATOR_HIGHWAYS
            ):
                pts_r = np.asarray(getattr(r, "points", ()), dtype=np.float64)
                if pts_r.ndim == 2 and pts_r.shape[0] >= 2:
                    hw_m = float(getattr(r, "width_m", 7.5) or 7.5) * 0.5
                    delineator_candidates.append((pts_r, hw_m, hw_tag))

    res_idx: SpatialReservationIndex | None = urban.reservation_index if urban is not None else None
    post_blocked_kinds = (
        ReservationKind.CARRIAGEWAY.value,
        ReservationKind.BRIDGE.value,
        ReservationKind.GUARDRAIL.value,
        ReservationKind.SIGN.value,
        ReservationKind.POLE.value,
        ReservationKind.SIGNAL.value,
        ReservationKind.GANTRY.value,
        ReservationKind.BUILDING.value,
        ReservationKind.FENCE.value,
        ReservationKind.CROSSWALK.value,
        ReservationKind.ISLAND.value,
        ReservationKind.BUS_STOP.value,
    )
    post_grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    post_seq = 0

    def _post_clear(px: float, py: float) -> bool:
        if not _in_bounds(px, py, terrain_bounds, margin=2.0):
            return False
        gx, gy = math.floor(px / 10.0), math.floor(py / 10.0)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ox_p, oy_p in post_grid.get((gx + dx, gy + dy), ()):
                    if (ox_p - px) ** 2 + (oy_p - py) ** 2 < 64.0:
                        return False
        pt = Point(px, py)
        if cw_tree is not None and any(all_cw_geoms[int(i)].distance(pt) < 0.70 for i in cw_tree.query(pt.buffer(0.75))):
            return False
        if bridge_tree is not None and any(bridge_geoms[int(i)].distance(pt) < 1.0 for i in bridge_tree.query(pt.buffer(1.0))):
            return False
        if res_idx is not None and not res_idx.is_clear(px, py, 0.65, kinds=post_blocked_kinds):
            return False
        return True

    for pts_xy, half_w, hw_tag in delineator_candidates:
        deltas = np.diff(pts_xy[:, :2], axis=0)
        seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum[-1])
        if total_len < 24.0:
            continue
        shoulder_off = half_w + 1.15
        s = 8.0
        while s <= total_len - 8.0:
            idx = max(0, min(pts_xy.shape[0] - 2, int(np.searchsorted(cum, s, side="right") - 1)))
            slen = float(seg_lens[idx])
            t = 0.0 if slen < 1e-6 else (s - float(cum[idx])) / slen
            cx = float(pts_xy[idx, 0] + t * (pts_xy[idx + 1, 0] - pts_xy[idx, 0]))
            cy = float(pts_xy[idx, 1] + t * (pts_xy[idx + 1, 1] - pts_xy[idx, 1]))
            tx = float(deltas[idx, 0] / max(1e-6, slen))
            ty = float(deltas[idx, 1] / max(1e-6, slen))

            # Determine local bend angle across +/-14 m window
            s_prev = max(0.0, s - 14.0)
            s_next = min(total_len, s + 14.0)
            i0 = max(0, min(pts_xy.shape[0] - 2, int(np.searchsorted(cum, s_prev, side="right") - 1)))
            i1 = max(0, min(pts_xy.shape[0] - 2, int(np.searchsorted(cum, s_next, side="right") - 1)))
            d0x, d0y = float(deltas[i0, 0]), float(deltas[i0, 1])
            d1x, d1y = float(deltas[i1, 0]), float(deltas[i1, 1])
            l0, l1 = math.hypot(d0x, d0y), math.hypot(d1x, d1y)
            bend_deg = 0.0
            if l0 > 1e-4 and l1 > 1e-4:
                dot = max(-1.0, min(1.0, (d0x * d1x + d0y * d1y) / (l0 * l1)))
                bend_deg = math.degrees(math.acos(dot))

            near_bridge = bool(
                bridge_portals
                and any((cx - bx) ** 2 + (cy - by) ** 2 <= 45.0 * 45.0 for bx, by in bridge_portals)
            )
            if near_bridge:
                step = 12.0
                emit_here = True
            elif bend_deg >= 6.0:
                step = 16.0
                emit_here = True
            elif hw_tag in _HIGH_SPEED_DELINEATOR_HIGHWAYS and total_len >= 120.0:
                step = 45.0
                emit_here = True
            else:
                step = 30.0
                emit_here = False

            if emit_here:
                for side_sign in (1.0, -1.0):
                    px = cx + side_sign * (-ty) * shoulder_off
                    py = cy + side_sign * tx * shoulder_off
                    if _post_clear(px, py):
                        _emit_delineator_post(builders, x=px, y=py, tx=tx, ty=ty, ground_z=ground_z)
                        post_grid.setdefault((math.floor(px / 10.0), math.floor(py / 10.0)), []).append((px, py))
                        post_seq += 1
                        stats.delineator_posts += 1
            s += step

    # 6. Write chunked COLLADA .dae files, main.materials.json & TSStatic descriptors
    objects: list[dict[str, Any]] = []
    lod0_px, lod1_px = lod_thresholds
    asset_prefix = f"/levels/{level_id}/art/shapes/urban"

    for (ix, iy), (lod0_b, lod1_b, col_b) in sorted(builders.chunks.items()):
        lod0_mesh = lod0_b.build()
        if lod0_mesh.triangle_count == 0:
            continue
        lod1_mesh = lod1_b.build()
        col_mesh = col_b.build()

        lod_list: list[tuple[int, Any]] = [(lod0_px, lod0_mesh)]
        if lod1_mesh.triangle_count > 0:
            lod_list.append((lod1_px, lod1_mesh))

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

        chunk_name = f"urban_chunk_{ix}_{iy}"
        dae_filename = f"{chunk_name}.dae"
        dae_path = shapes_dir / dae_filename
        written = write_dae(
            dae_path,
            lod0_mesh,
            name=f"{level_id}_{chunk_name}",
            materials=chunk_mats,
            collision_mesh=col_mesh if col_mesh.triangle_count > 0 else None,
            nulldetail_px=nulldetail_px,
            lod_meshes=lod_list,
        )

        chunk_cx, chunk_cy = builders.offset_for((ix, iy))
        stats.bytes_written += written
        stats.chunks += 1
        stats.lod0_triangles += lod0_mesh.triangle_count
        stats.lod1_triangles += lod1_mesh.triangle_count
        stats.colmesh_triangles += col_mesh.triangle_count

        objects.append(
            {
                "name": chunk_name,
                "class": "TSStatic",
                "persistentId": stable_uuid(level_id, "urban_chunk", f"{ix}_{iy}"),
                "__parent": parent,
                "position": [round(chunk_cx, 4), round(chunk_cy, 4), 0.0],
                "shapeName": f"{asset_prefix}/{dae_filename}",
                "scale": [1.0, 1.0, 1.0],
                "collisionType": "Collision Mesh" if col_mesh.triangle_count > 0 else "None",
                "decalType": "None",
                "meshCulling": True,
                "useInstanceRenderData": True,
            }
        )

    if stats.chunks > 0:
        mat_path = shapes_dir / "main.materials.json"
        stats.bytes_written += write_urban_materials(
            mat_path,
            level_id,
            generate_textures=generate_textures,
            tex_size=tex_size,
        )

    return (objects, stats)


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
