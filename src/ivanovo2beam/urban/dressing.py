"""Procedural urban dressing & rural highway delineators for BeamNG.drive.

Generates 500 m spatially-chunked COLLADA 1.4.1 ``.dae`` meshes with
``detail60`` / ``detail18`` / ``nulldetail4`` LODs and lightweight
``Colmesh-1`` physics geometry under ``levels/<id>/art/shapes/urban/``:

1. **Beveled concrete curbs & sidewalks** flanking urban arterial, collector,
   urban street, and residential paved carriageways (skipping bridges,
   crosswalk curb cuts, driveway cuts, intersecting streets/junctions, and
   building footprints, snapped smoothly to ``terrain_sampler``).
2. **Bus stop landing pads** (concrete boarding apron + yellow tactile warning
   strip at ``BusStopIR`` / ``BusBayAnchorIR`` anchors).
3. **Urban courtyard paved aprons & entry walkways** grounding multi-story
   apartments, civic schools/hospitals, and commercial buildings.
4. **Rural roadside delineator posts (сигнальные столбики С1/С2)** spaced
   along primary/trunk highway curves and bridge approaches (``R152`` style).
"""

from __future__ import annotations

import inspect
import json
import math
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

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
DEFAULT_NULLDETAIL_PX: int = 4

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
    curb_segments: int = 0
    bus_stop_pads: int = 0
    courtyard_aprons: int = 0
    entry_walkways: int = 0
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

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary."""
        return {
            "chunks": self.chunks,
            "sidewalk_segments": self.sidewalk_segments,
            "curb_segments": self.curb_segments,
            "bus_stop_pads": self.bus_stop_pads,
            "courtyard_aprons": self.courtyard_aprons,
            "entry_walkways": self.entry_walkways,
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
    """Two-band municipal atlas: bottom half dark-grey steel, top half weathered bench timber."""
    rng = _seeded_rng("urb_ped_guardrail")
    grit = _periodic_fbm(size, size, ((8, 8, 0.5), (24, 24, 0.5)), rng)
    grain = _periodic_fbm(size, size, ((4, 32, 0.6), (8, 64, 0.4)), rng)
    yy = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    is_wood = yy < 0.50

    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[..., 0] = 84.0 + grit * 14.0
    alb[..., 1] = 88.0 + grit * 14.0
    alb[..., 2] = 94.0 + grit * 15.0

    wood_r = 128.0 + grain * 24.0
    wood_g = 90.0 + grain * 18.0
    wood_b = 56.0 + grain * 14.0
    mask = np.broadcast_to(is_wood, (size, size))
    alb[..., 0] = np.where(mask, wood_r, alb[..., 0])
    alb[..., 1] = np.where(mask, wood_g, alb[..., 1])
    alb[..., 2] = np.where(mask, wood_b, alb[..., 2])

    height = np.where(mask, 0.50 + grain * 0.20, 0.50 + grit * 0.12)
    normal = _height_to_normal(height, strength=1.4, wrap_x=True, wrap_y=False)
    rough = np.where(mask, np.clip(0.74 + grain * 0.14, 0.50, 0.94), np.clip(0.56 + grit * 0.14, 0.35, 0.85)) * 255.0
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


def _emit_curb_run(
    builders: _ChunkBuilders,
    pts: NDArray[np.float64],
    side: str,
    ground_z: Callable[[float, float], float],
) -> int:
    """Emit a beveled precast concrete curb run (detail60, detail18, Colmesh-1)."""
    dense = _resample_polyline(pts, max_step_m=15.0)
    if dense.shape[0] < 2:
        return 0
    norms = _vertex_normals_for_side(dense, side)

    # Cross-section offsets outward from carriageway edge
    off_in = 0.08
    off_bev = 0.14
    off_out = 0.28
    h_curb = 0.14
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
        a = _pt(cap_i, off_in, -skirt)
        b = _pt(cap_i, off_out, -skirt)
        c = _pt(cap_i, off_out, h_curb)
        d = _pt(cap_i, off_bev, h_curb)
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

        in_b0, in_b1 = _pt(i, off_in, -skirt), _pt(i + 1, off_in, -skirt)
        in_f0, in_f1 = _pt(i, off_in, -0.01), _pt(i + 1, off_in, -0.01)
        bv_t0, bv_t1 = _pt(i, off_bev, h_curb), _pt(i + 1, off_bev, h_curb)
        ou_t0, ou_t1 = _pt(i, off_out, h_curb), _pt(i + 1, off_out, h_curb)
        ou_b0, ou_b1 = _pt(i, off_out, -skirt), _pt(i + 1, off_out, -skirt)

        def _strip(p0: tuple[float, float, float], p1: tuple[float, float, float], q1: tuple[float, float, float], q0: tuple[float, float, float], v0: float, v1: float, target: MeshBuilder, mat: str) -> None:
            if is_left:
                target.add_quad(p1, p0, q0, q1, uvs=((u1, v0), (u0, v0), (u0, v1), (u1, v1)), material=mat)
            else:
                target.add_quad(p0, p1, q1, q0, uvs=((u0, v0), (u1, v0), (u1, v1), (u0, v1)), material=mat)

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
) -> int:
    """Emit a terrain-hugging concrete sidewalk strip with downward skirt."""
    dense = _resample_polyline(pts, max_step_m=15.0)
    if dense.shape[0] < 2:
        return 0
    norms = _vertex_normals_for_side(dense, side)
    n = dense.shape[0]

    off_in = 0.28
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

    mid_idx = n // 2
    ckey = builders.key_for(float(dense[mid_idx, 0]), float(dense[mid_idx, 1]))
    ox, oy = builders.offset_for(ckey)
    lod0, lod1, col = builders.get(ckey)

    in_pts: list[tuple[float, float, float]] = []
    out_pts: list[tuple[float, float, float]] = []
    in_skirts: list[tuple[float, float, float]] = []
    out_skirts: list[tuple[float, float, float]] = []
    for i in range(n):
        ix = float(dense[i, 0] + norms[i, 0] * off_in)
        iy = float(dense[i, 1] + norms[i, 1] * off_in)
        w_i = float(widths[i])
        ox_w = ix + float(norms[i, 0]) * w_i
        oy_w = iy + float(norms[i, 1]) * w_i
        gz_in = ground_z(ix, iy)
        gz_out = ground_z(ox_w, oy_w)
        # Keep sidewalk slab smoothly tilted relative to curb height
        z_in = gz_in + 0.135
        z_out = max(gz_in - 0.22, min(gz_in + 0.22, gz_out)) + 0.105
        in_pts.append((ix - ox, iy - oy, z_in))
        out_pts.append((ox_w - ox, oy_w - oy, z_out))
        in_skirts.append((ix - ox, iy - oy, gz_in - 0.26))
        out_skirts.append((ox_w - ox, oy_w - oy, min(gz_out, z_out) - 0.28))

    tw = 2.5
    is_left = side == "left"
    s_acc = 0.0
    emitted = 0

    for i in range(n - 1):
        if min(widths[i], widths[i + 1]) < 0.55:
            continue
        elen = math.hypot(float(dense[i + 1, 0] - dense[i, 0]), float(dense[i + 1, 1] - dense[i, 1]))
        if elen < 0.1:
            continue
        u0 = s_acc / tw
        u1 = (s_acc + elen) / tw
        s_acc += elen
        v_w = 0.5 * (widths[i] + widths[i + 1]) / tw

        a0, a1 = in_pts[i], in_pts[i + 1]
        b0, b1 = out_pts[i], out_pts[i + 1]
        as0, as1 = in_skirts[i], in_skirts[i + 1]
        bs0, bs1 = out_skirts[i], out_skirts[i + 1]

        # Top deck (upward normal) + outer skirt + inner skirt (ground terrain handles flat collision)
        if is_left:
            # Moving along tangent from i->i+1, out is LEFT: (a0, a1, b1, b0) -> (tangent x out) = +Z!
            lod0.add_quad(a0, a1, b1, b0, uvs=((u0, 0.0), (u1, 0.0), (u1, v_w), (u0, v_w)), material="urb_sidewalk_paving")
            lod1.add_quad(a0, a1, b1, b0, uvs=((u0, 0.0), (u1, 0.0), (u1, v_w), (u0, v_w)), material="urb_sidewalk_paving")
            lod0.add_quad(bs0, bs1, b1, b0, uvs=((u0, 0.0), (u1, 0.0), (u1, 0.2), (u0, 0.2)), material="urb_sidewalk_paving")
            lod0.add_quad(a0, a1, as1, as0, uvs=((u0, 0.0), (u1, 0.0), (u1, 0.2), (u0, 0.2)), material="urb_sidewalk_paving")
        else:
            # Out is RIGHT: (a1, a0, b0, b1) -> (-tangent x out) = +Z!
            lod0.add_quad(a1, a0, b0, b1, uvs=((u1, 0.0), (u0, 0.0), (u0, v_w), (u1, v_w)), material="urb_sidewalk_paving")
            lod1.add_quad(a1, a0, b0, b1, uvs=((u1, 0.0), (u0, 0.0), (u0, v_w), (u1, v_w)), material="urb_sidewalk_paving")
            lod0.add_quad(bs1, bs0, b0, b1, uvs=((u1, 0.0), (u0, 0.0), (u0, 0.2), (u1, 0.2)), material="urb_sidewalk_paving")
            lod0.add_quad(a1, a0, as0, as1, uvs=((u1, 0.0), (u0, 0.0), (u0, 0.2), (u1, 0.2)), material="urb_sidewalk_paving")
        emitted += 1

    return 1 if emitted > 0 else 0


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
) -> int:
    """Emit a concrete bus stop boarding pad + tactile strip."""
    tx, ty = tangent_xy
    tlen = math.hypot(tx, ty)
    if tlen < 1e-6:
        return 0
    tx, ty = tx / tlen, ty / tlen
    # Outward normal away from road
    ox_n, oy_n = (-ty, tx) if side == "left" else (ty, -tx)

    # BusStopIR.xy is anchored at half_width_m + 1.8 m outward from road center.
    # Center the landing pad near bs.xy (spanning from carriageway edge out past shelter).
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
            # Shift outward so inner edge clears carriageway cleanly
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
    lod0, lod1, col = builders.get(ckey)

    gzs = [ground_z(px, py) for px, py in corners_xy]
    z_top = [gz + 0.148 for gz in gzs]
    z_bot = [gz - 0.28 for gz in gzs]

    # Ensure CCW winding in XY for upward normal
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

    # Yellow tactile warning strip along road-facing edge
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
    return 1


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
) -> bool:
    """Emit a ground-hugging paved apron or entry walkway polygon."""
    if poly.is_empty or poly.area < 2.5:
        return False
    rep = poly.representative_point()
    ckey = builders.key_for(float(rep.x), float(rep.y))
    ox, oy = builders.offset_for(ckey)
    lod0, lod1, col = builders.get(ckey)

    offset_arr = np.array([ox, oy], dtype=np.float64)
    ext = np.asarray(poly.exterior.coords, dtype=np.float64) - offset_arr
    holes = [np.asarray(h.coords, dtype=np.float64) - offset_arr for h in poly.interiors]
    local_poly = Polygon(ext, holes)
    if not local_poly.is_valid:
        local_poly = local_poly.buffer(0)
    if local_poly.is_empty or local_poly.area < 2.5:
        return False

    def _lift_top(lx: float, ly: float) -> float:
        return ground_z(lx + ox, ly + oy) + lift_m

    for sub in getattr(local_poly, "geoms", [local_poly]):
        if not isinstance(sub, Polygon) or sub.is_empty or sub.area < 2.0:
            continue
        lod0.add_roof_triangles(sub, _lift_top, material=material, up=True, tile_size_m=tile_size_m)
        if include_lod1:
            lod1.add_roof_triangles(sub, _lift_top, material=material, up=True, tile_size_m=tile_size_m)

        ring = np.asarray(sub.exterior.coords, dtype=np.float64)
        # Ensure CCW for outward skirt
        sa = float(0.5 * np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1]))
        if sa < 0:
            ring = ring[::-1].copy()
        n = ring.shape[0]
        base_zs = [ground_z(float(ring[i, 0] + ox), float(ring[i, 1] + oy)) - skirt_m for i in range(n)]
        top_zs = [ground_z(float(ring[i, 0] + ox), float(ring[i, 1] + oy)) + lift_m for i in range(n)]
        lod0.add_wall_strip(ring, base_zs, top_zs, material=material, is_inner=False, tile_width_m=tile_size_m, tile_height_m=1.0)
    return True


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

    # Normal across road = (-ty, tx); thickness along road tangent (tx, ty) so wide face faces oncoming drivers
    nx, ny = -ty, tx
    hw_across = 0.06  # 12 cm wide facing oncoming traffic
    ht_along = 0.03   # 6 cm thick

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

    # Front/back faces (facing oncoming & departing traffic) + sides + top cap
    for v0, v1, v2, v3, uv, target in (
        (b00, b10, t10, t00, uv_side, lod0),
        (b10, b11, t11, t10, uv_side, lod0),
        (b11, b01, t01, t11, uv_side, lod0),
        (b01, b00, t00, t01, uv_side, lod0),
        (t00, t10, t11, t01, uv_cap, lod0),
        # LOD1: 4-side prism without cap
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
    for v0, v1, v2, v3 in (
        (b00, b10, t10, t00),
        (b10, b11, t11, t10),
        (b11, b01, t01, t11),
        (b01, b00, t00, t01),
        (t00, t10, t11, t01),
    ):
        target.add_quad(v0, v1, v2, v3, uvs=uv, material=material)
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


def _emit_ped_guardrail_run(
    builders: _ChunkBuilders,
    pts_xy: NDArray[np.float64],
    side: str,
    ground_z: Callable[[float, float], float],
    *,
    curb_offset_m: float = 0.28,
    bay_pitch_m: float = 2.0,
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

    # Sample bay post positions along the curb edge offset outward onto sidewalk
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
        p_px, p_py, p_gz, p_tx, p_ty = stations[k - 1]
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
        # Top & bottom horizontal rails + diagonal X-cross frame inside each bay (LOD0)
        _append_strut_beam(b_lod0, (a_xy[0], a_xy[1], z_top_a), (b_xy[0], b_xy[1], z_top_b), bnx, bny, material="urb_ped_guardrail")
        _append_strut_beam(b_lod0, (a_xy[0], a_xy[1], z_bot_a), (b_xy[0], b_xy[1], z_bot_b), bnx, bny, material="urb_ped_guardrail")
        _append_strut_beam(b_lod0, (a_xy[0], a_xy[1], z_bot_a), (b_xy[0], b_xy[1], z_top_b), bnx, bny, half_thick_xy=0.013, half_h_z=0.014, material="urb_ped_guardrail")
        _append_strut_beam(b_lod0, (a_xy[0], a_xy[1], z_top_a), (b_xy[0], b_xy[1], z_bot_b), bnx, bny, half_thick_xy=0.013, half_h_z=0.014, material="urb_ped_guardrail")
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
    lod0, lod1, _ = builders.get(ckey)
    gz = ground_z(x, y)
    lx, ly = x - ox, y - oy
    nx, ny = -ty, tx
    # Two dark-grey metal leg frames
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
        # Backrest upright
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
    # Wooden seat planks & backrest planks (top half of urb_ped_guardrail atlas: v in [0.55, 0.95])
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
) -> tuple[list[dict[str, Any]], UrbanDressingStats]:
    """Generate 500 m spatially-chunked urban dressing & rural delineator meshes.

    Produces:
    - Concrete sidewalks & beveled curbs along urban carriageway edges
    - Concrete/tactile bus stop landing pads
    - Urban courtyard paved aprons & entry walkways around multi-story buildings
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

    if urban is None and not buildings and not roads:
        return ([], stats)

    ground_z = _make_ground_sampler(terrain_sampler, terrain_build)
    builders = _ChunkBuilders(chunk_size_m=chunk_size_m)

    # 1. Build spatial keepout/intersection indices
    cw_geoms_by_seg: list[tuple[str, Polygon]] = []
    bridge_geoms: list[Polygon] = []
    bridge_portals: list[tuple[float, float]] = []
    junction_geoms: list[Polygon] = []
    crosswalk_geoms: list[Polygon] = []
    driveway_cuts: list[Polygon] = []
    building_geoms: list[Polygon] = []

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
            cw_p = line.buffer(max(0.5, seg.half_width_m + 0.05), cap_style="round", join_style="mitre")
            if isinstance(cw_p, Polygon) and not cw_p.is_empty:
                cw_geoms_by_seg.append((seg.segment_id, cw_p))
    elif roads:
        for r in roads:
            if not getattr(r, "drivable", True) or getattr(r, "tunnel", False):
                continue
            pts = getattr(r, "points", None)
            if pts is None or len(pts) < 2:
                continue
            line = LineString(pts)
            hw = float(getattr(r, "width_m", 6.0) or 6.0) * 0.5
            sid = f"way{getattr(r, 'osm_id', 0)}"
            if getattr(r, "bridge", False):
                bp = line.buffer(hw + 1.2, cap_style="round", join_style="mitre")
                if not bp.is_empty:
                    bridge_geoms.append(bp)
                bridge_portals.append((float(pts[0][0]), float(pts[0][1])))
                bridge_portals.append((float(pts[-1][0]), float(pts[-1][1])))
            cw_p = line.buffer(max(0.5, hw + 0.05), cap_style="round", join_style="mitre")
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

    for b in buildings:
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
        (junction_tree, junction_geoms),
        (building_tree, building_geoms),
    )
    cut_extra_trees = (
        (crosswalk_tree, crosswalk_geoms),
        (driveway_tree, driveway_cuts),
    )

    # 2. Urban Sidewalks & Beveled Curbs
    seg_by_id = {s.segment_id: s for s in net.segments} if net is not None else {}
    valid_edge_points: list[tuple[float, float]] = []
    if urban is not None:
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

            for run in curb_runs:
                if terrain_bounds is not None:
                    mx, my = float(run[:, 0].mean()), float(run[:, 1].mean())
                    if not _in_bounds(mx, my, terrain_bounds, margin=1.5):
                        continue
                stats.curb_segments += _emit_curb_run(builders, run, edge.side, ground_z)

            blocker_trees = (
                (cw_tree, all_cw_geoms, cw_seg_ids, edge.segment_id),
                (bridge_tree, bridge_geoms, None, None),
                (junction_tree, junction_geoms, None, None),
            )
            for run in sw_runs:
                if terrain_bounds is not None:
                    mx, my = float(run[:, 0].mean()), float(run[:, 1].mean())
                    if not _in_bounds(mx, my, terrain_bounds, margin=1.5):
                        continue
                dense_run = _resample_polyline(run, max_step_m=6.0)
                norms_run = _vertex_normals_for_side(dense_run, edge.side)
                for k_pt in range(dense_run.shape[0]):
                    valid_edge_points.append(
                        (
                            float(dense_run[k_pt, 0] + norms_run[k_pt, 0] * 0.35),
                            float(dense_run[k_pt, 1] + norms_run[k_pt, 1] * 0.35),
                        )
                    )
                stats.sidewalk_segments += _emit_sidewalk_run(
                    builders,
                    run,
                    edge.side,
                    ground_z,
                    blocker_trees=blocker_trees,
                    building_tree=building_tree,
                    building_geoms=building_geoms,
                )

    # 2b. Cross-Framed Pedestrian Guardrails (пешеходные ограждения) flanking marked urban crosswalks
    ped_rail_centers: list[tuple[float, float]] = []
    if urban is not None and crosswalk_geoms:
        for edge in urban.carriageway_edges:
            if not edge.has_curb or edge.bridge or edge.points_xy.shape[0] < 2:
                continue
            seg_info = seg_by_id.get(edge.segment_id)
            if seg_info is not None and (not seg_info.paved or (seg_info.role == RoadRole.RESIDENTIAL.value and seg_info.half_width_m < 2.8)):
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
                cw_proj = line.project(cw_poly.centroid)
                for run in valid_runs:
                    r_line = LineString(run)
                    d_cw = r_line.distance(cw_poly)
                    if d_cw > 6.0:
                        continue
                    # Trim run to 8-14 m flanking the crosswalk opening, preserving the dropped-curb gap
                    r_len = r_line.length
                    target_len = min(14.0, r_len)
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

    # 3. Bus Stop Landing Pads & Street Furniture (benches + trash bins)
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

    def _try_bus_pad(cx: float, cy: float, tx: float, ty: float, side: str, length_m: float, depth_m: float) -> None:
        if not _in_bounds(cx, cy, terrain_bounds, margin=3.0):
            return
        if any((cx - sx) ** 2 + (cy - sy) ** 2 < 25.0 for sx, sy in placed_stops):
            return
        if bridge_tree is not None and any(bridge_geoms[int(i)].contains(Point(cx, cy)) for i in bridge_tree.query(Point(cx, cy))):
            return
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
        )
        if n > 0:
            placed_stops.append((cx, cy))
            stats.bus_stop_pads += n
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

    if net is not None:
        for bs in net.bus_stops:
            seg = net.get_segment(bs.segment_id)
            if seg is not None and seg.bridge:
                continue
            _try_bus_pad(bs.xy[0], bs.xy[1], bs.tangent_xy[0], bs.tangent_xy[1], bs.side, 14.0 if bs.has_bay else 10.0, 2.5)
    if urban is not None:
        for bb in urban.bus_bay_anchors:
            _try_bus_pad(bb.xy[0], bb.xy[1], bb.tangent_xy[0], bb.tangent_xy[1], bb.side, bb.bay_length_m, max(2.4, bb.bay_depth_m))

    # 4. Urban Courtyard Paved Aprons & Entry Walkways around multi-story / civic / commercial buildings
    edge_pt_arr = np.asarray(valid_edge_points, dtype=np.float64) if valid_edge_points else None
    edge_kd_tree = None
    if edge_pt_arr is not None and edge_pt_arr.shape[0] > 0:
        from scipy.spatial import cKDTree

        edge_kd_tree = cKDTree(edge_pt_arr)
    apron_blockers = all_cw_geoms + bridge_geoms + junction_geoms
    apron_blk_tree = STRtree(apron_blockers) if apron_blockers else None

    for b_idx, fp in enumerate(buildings):
        if fp.part or fp.min_height_m > 0.5:
            continue
        qualifies = (
            fp.klass in {"apartments", "commercial", "school", "hospital"}
            or fp.levels >= 2.5
            or (fp.klass == "yes" and fp.area_m2 >= 220.0)
        )
        if not qualifies or fp.area_m2 < 25.0:
            continue
        cx, cy = fp.centroid
        if not _in_bounds(cx, cy, terrain_bounds, margin=3.0):
            continue

        b_poly = Polygon(fp.ring, fp.holes)
        if not b_poly.is_valid:
            b_poly = b_poly.buffer(0)
        if not isinstance(b_poly, Polygon) or b_poly.is_empty:
            continue

        try:
            apron: Any = b_poly.buffer(2.2, join_style="mitre", mitre_limit=2.0).difference(b_poly.buffer(-0.20))
            if building_tree is not None:
                n_hits = [int(i) for i in building_tree.query(apron) if int(i) != b_idx]
                if n_hits:
                    apron = apron.difference(unary_union([building_geoms[i].buffer(0.08) for i in n_hits]))
            if apron_blk_tree is not None:
                r_hits = apron_blk_tree.query(apron)
                if len(r_hits) > 0:
                    apron = apron.difference(unary_union([apron_blockers[int(i)].buffer(0.15) for i in r_hits]))
        except Exception:
            continue

        apron_mat = "urb_sidewalk_paving" if fp.klass in {"commercial", "school", "hospital"} else "urb_courtyard_asphalt"
        emitted_apron = False
        for part in getattr(apron, "geoms", [apron]):
            if isinstance(part, Polygon) and _emit_polygon_apron(builders, part, apron_mat, ground_z, lift_m=0.045, skirt_m=0.28, tile_size_m=3.5, include_lod1=True):
                emitted_apron = True
        if emitted_apron:
            stats.courtyard_aprons += 1

        # Entry walkway from entrance or nearest building perimeter to urban street edge
        if edge_pt_arr is not None and edge_kd_tree is not None:
            if fp.entrances:
                ex, ey, _ = fp.entrances[0]
            else:
                ex, ey = cx, cy
            dist, nearest_i = edge_kd_tree.query([ex, ey])
            sx, sy = float(edge_pt_arr[int(nearest_i), 0]), float(edge_pt_arr[int(nearest_i), 1])
            dist = float(dist)
            if 3.0 <= dist <= 26.0:
                # Start walkway from building boundary towards street edge
                w_line = LineString([(ex, ey), (sx, sy)])
                try:
                    w_poly: Any = w_line.buffer(0.85, cap_style="flat", join_style="mitre")
                    w_poly = w_poly.difference(b_poly.buffer(0.1))
                    if building_tree is not None:
                        nh = [int(i) for i in building_tree.query(w_poly) if int(i) != b_idx]
                        if nh:
                            w_poly = w_poly.difference(unary_union([building_geoms[i] for i in nh]))
                    if apron_blk_tree is not None:
                        rh = apron_blk_tree.query(w_poly)
                        if len(rh) > 0:
                            w_poly = w_poly.difference(unary_union([apron_blockers[int(i)] for i in rh]))
                    for part in getattr(w_poly, "geoms", [w_poly]):
                        if isinstance(part, Polygon) and part.area >= 3.0:
                            if _emit_polygon_apron(builders, part, "urb_sidewalk_paving", ground_z, lift_m=0.055, skirt_m=0.24, tile_size_m=2.5, include_lod1=False):
                                stats.entry_walkways += 1
                                # Place low concrete yard bollards flanking apartment entry aprons near the street-side apron edge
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
