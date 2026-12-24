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
from ivanovo2beam.urban.courtyards import (
    CourtyardZone,
    export_parking_sites,
    generate_curbside_parking_spots,
    plan_courtyard_blocks,
)
from ivanovo2beam.urban.fuel_facilities import (
    FuelStationSite,
    build_azs_night_objects,
    compute_azs_suppression_zones,
    emit_fuel_station_facilities,
    extract_fuel_station_sites,
    site_has_exterior_shop,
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
        base_color_factor=(0.86, 0.85, 0.83, 1.0),
    ),
    UrbanMaterialSpec(
        key="urb_sidewalk_paving",
        title="Urban concrete sidewalk paving tiles (тротуарная плитка)",
        ground_type="CONCRETE",
        texture_stem="t_urb_sidewalk_paving",
        tile_width_m=2.5,
        tile_height_m=2.5,
        normal_strength=0.50,
        base_color_factor=(0.82, 0.81, 0.79, 1.0),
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
        title="Shared urban street-life, AZS, shelter & markings atlas (steel, glass, timber, AZS palettes, totems, signs)",
        ground_type="METAL",
        texture_stem="t_urb_ped_guardrail",
        tile_width_m=1.0,
        tile_height_m=1.0,
        normal_strength=0.38,
        roughness_factor=1.0,
    ),
    UrbanMaterialSpec(
        key="urb_courtyard_atlas",
        title="Shared Russian courtyard atlas (EPDM rubber pads, playground steel, sand, flowers, hedges, lamps)",
        ground_type="CONCRETE",
        texture_stem="t_urb_courtyard_atlas",
        tile_width_m=2.0,
        tile_height_m=2.0,
        normal_strength=0.52,
        roughness_factor=1.0,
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
    fuel_pump_lanes: int = 0
    courtyard_blocks: int = 0
    playgrounds: int = 0
    sports_pitches: int = 0
    osm_parking_lots: int = 0
    night_lights_emitted: int = 0
    overrides_applied: int = 0
    delineator_posts: int = 0
    ped_guardrail_bays: int = 0
    benches: int = 0
    trash_bins: int = 0
    yard_bollards: int = 0
    parking_stall_lines: int = 0
    waste_enclosures: int = 0
    citylight_frames: int = 0
    street_frontages: int = 0
    lod0_triangles: int = 0
    lod1_triangles: int = 0
    colmesh_triangles: int = 0
    bytes_written: int = 0
    max_batches_per_chunk: int = 0
    hardscape_concrete_polys: list[Any] = field(default_factory=list)
    hardscape_asphalt_polys: list[Any] = field(default_factory=list)
    parking_spots: list[dict[str, Any]] = field(default_factory=list)
    fuel_scene_nodes: list[dict[str, Any]] = field(default_factory=list)
    night_light_objects: list[dict[str, Any]] = field(default_factory=list)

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
            "fuel_pump_lanes": self.fuel_pump_lanes,
            "courtyard_blocks": self.courtyard_blocks,
            "playgrounds": self.playgrounds,
            "sports_pitches": self.sports_pitches,
            "osm_parking_lots": self.osm_parking_lots,
            "night_lights_emitted": self.night_lights_emitted,
            "parking_spot_count": len(self.parking_spots),
            "overrides_applied": self.overrides_applied,
            "delineator_posts": self.delineator_posts,
            "ped_guardrail_bays": self.ped_guardrail_bays,
            "benches": self.benches,
            "trash_bins": self.trash_bins,
            "yard_bollards": self.yard_bollards,
            "parking_stall_lines": self.parking_stall_lines,
            "waste_enclosures": self.waste_enclosures,
            "citylight_frames": self.citylight_frames,
            "street_frontages": self.street_frontages,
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
    yy = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]
    fx = xx - np.floor(xx)
    joint = np.clip(np.minimum(fx, 1.0 - fx) / 0.032, 0.0, 1.0)
    # Subtle lower curb splash-back dirt & top weathering stain
    dirt_band = np.clip(1.0 - yy / 0.28, 0.0, 1.0) * 0.24 + np.clip((yy - 0.80) / 0.20, 0.0, 1.0) * 0.18
    val = (112.0 + coarse * 12.0 + grit * 9.0) * (0.58 + 0.42 * joint) * (1.0 - dirt_band)
    albedo = np.stack((val + 2.0, val + 1.0, val - 3.0), axis=-1)
    height = joint * 0.78 + grit * 0.22 + coarse * 0.10
    normal = _height_to_normal(height, strength=3.0)
    rough = 0.88 + grit * 0.06 + dirt_band * 0.12
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.65, 0.98) * 255.0)


def _synth_sidewalk_paving(size: int) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    rng = _seeded_rng("urb_sidewalk_paving")
    grid_n = 8
    yy = np.linspace(0.0, float(grid_n), size, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, float(grid_n), size, endpoint=False, dtype=np.float32)[None, :]
    py = np.floor(yy).astype(np.int32)
    px = np.floor(xx).astype(np.int32)
    fy = yy - py
    stagger = 0.5 * (py % 2)
    fx_s = (xx + stagger) - np.floor(xx + stagger)
    seam = np.minimum(np.minimum(fy, 1.0 - fy), np.minimum(fx_s, 1.0 - fx_s))
    bevel = np.clip(seam / 0.075, 0.0, 1.0)

    # Richer per-tile concrete tone & warm/cool tint variation + crisp dark mortar joints
    tile_var = rng.uniform(-13.0, 12.0, size=(grid_n, grid_n)).astype(np.float32)[py % grid_n, px % grid_n]
    tile_warm = rng.uniform(-4.0, 5.0, size=(grid_n, grid_n)).astype(np.float32)[py % grid_n, px % grid_n]
    coarse = _periodic_fbm(size, size, ((3, 3, 0.55), (9, 9, 0.45)), rng)
    grit = _periodic_fbm(size, size, ((32, 32, 0.5), (72, 72, 0.5)), rng)
    edge_grime = np.clip(1.0 - seam / 0.16, 0.0, 1.0) * 14.0

    tile_col = 104.0 + tile_var * 0.75 + coarse * 10.0 + grit * 8.0 - edge_grime
    joint_col = 62.0 + grit * 6.0
    val = tile_col * bevel + joint_col * (1.0 - bevel)
    albedo = np.stack((val + 2.0 + tile_warm * 0.8, val + 1.0 + tile_warm * 0.3, val - 3.0 - tile_warm * 0.4), axis=-1)
    height = bevel * 0.84 + grit * 0.16 + coarse * 0.06
    normal = _height_to_normal(height, strength=3.1)
    rough = np.where(bevel > 0.45, 0.88 + grit * 0.06 + edge_grime * 0.004, 0.96)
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
    # Subtle sealed tar-crack ridge lines across aged courtyard asphalt
    yy = np.linspace(0.0, 2.0 * math.pi, size, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 2.0 * math.pi, size, endpoint=False, dtype=np.float32)[None, :]
    crack_field = np.abs(np.sin(xx + 0.55 * np.sin(yy * 2.0) + coarse * 1.1))
    crack = np.clip(1.0 - crack_field / 0.045, 0.0, 1.0)
    patch = np.clip((coarse - 0.15) * 2.2, 0.0, 1.0)
    val = 84.0 + coarse * 14.0 + agg * 11.0 - patch * 10.0 - crack * 24.0
    albedo = np.stack((val + 1.5, val + 1.0, val), axis=-1)
    height = coarse * 0.22 + agg * 0.26 - crack * 0.18
    normal = _height_to_normal(height, strength=2.6)
    rough = 0.85 + agg * 0.07 - coarse * 0.06 - crack * 0.22
    return _clamp_u8(albedo), normal, _clamp_u8(np.clip(rough, 0.52, 0.98) * 255.0)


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


#: Four vivid, clean, non-trademarked Russian АЗС color palettes.
#: Each tuple: ``(primary_rgb, accent_rgb, stripe_rgb, bollard_key)``.
_AZS_PALETTES: tuple[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], str], ...] = (
    # 0: Red-White
    ((188.0, 44.0, 42.0), (236.0, 234.0, 228.0), (146.0, 32.0, 32.0), "bollard_red"),
    # 1: Blue-Cyan-White
    ((38.0, 86.0, 162.0), (48.0, 158.0, 194.0), (236.0, 238.0, 240.0), "bollard_yellow"),
    # 2: Green-Yellow-White
    ((40.0, 126.0, 68.0), (218.0, 178.0, 48.0), (236.0, 236.0, 228.0), "bollard_yellow"),
    # 3: Orange-White
    ((208.0, 102.0, 36.0), (236.0, 234.0, 228.0), (62.0, 68.0, 74.0), "bollard_red"),
)


def _build_urban_atlas_regions() -> dict[str, tuple[float, float, float, float]]:
    """OpenGL bottom-origin V UV rectangles ``(u0, v0, u1, v1)`` inside ``urb_ped_guardrail``."""
    pad = 4.0 / 1024.0
    pad_band = 3.0 / 1024.0
    regs: dict[str, tuple[float, float, float, float]] = {}

    # Row 0 (top 0..256, v 0.75..1.0): 4 AZS Cyrillic price totem boards
    for idx in range(4):
        regs[f"azs_totem_{idx}"] = (idx * 0.25 + pad, 0.75 + pad, (idx + 1) * 0.25 - pad, 1.0 - pad)

    # Row 1 (256..512, v 0.50..0.75): Bus schedule, AZS lit soffit, 2 city-light civic posters
    for idx, key in enumerate(("bus_schedule", "azs_soffit", "citylight_a", "citylight_b")):
        regs[key] = (idx * 0.25 + pad, 0.50 + pad, (idx + 1) * 0.25 - pad, 0.75 - pad)

    # Row 2 (512..768, v 0.25..0.50): 4 full-width vivid AZS fascia/trim bands (64 px each at 1024)
    for idx in range(4):
        v1 = 0.50 - idx * 0.0625 - pad_band
        v0 = 0.50 - (idx + 1) * 0.0625 + pad_band
        regs[f"azs_band_{idx}"] = (pad, v0, 1.0 - pad, v1)

    # Row 3a (768..896, v 0.125..0.250): steel, glass, wood, white_stripe
    for idx, key in enumerate(("steel", "glass", "wood", "white_stripe")):
        extra_pad = 0.015 if key == "white_stripe" else pad
        regs[key] = (idx * 0.25 + extra_pad, 0.125 + extra_pad, (idx + 1) * 0.25 - extra_pad, 0.250 - extra_pad)

    # Row 3b (896..1024, v 0.000..0.125): bollard_red, bollard_yellow, shelter_accent, waste_metal
    for idx, key in enumerate(("bollard_red", "bollard_yellow", "shelter_accent", "waste_metal")):
        regs[key] = (idx * 0.25 + pad, 0.000 + pad, (idx + 1) * 0.25 - pad, 0.125 - pad)

    return regs


_URBAN_ATLAS_REGIONS: dict[str, tuple[float, float, float, float]] = _build_urban_atlas_regions()


def _urban_atlas_uv(region_key: str) -> tuple[float, float, float, float]:
    """Return OpenGL UV rect ``(u0, v0, u1, v1)`` inside the shared ``urb_ped_guardrail`` atlas."""
    return _URBAN_ATLAS_REGIONS[region_key]


def _load_urban_cyrillic_font(size_px: int, *, bold: bool = True) -> Any:
    """Load a crisp Cyrillic TrueType font for AZS price totems, bus schedules & posters."""
    from ivanovo2beam.roads._raster import ImageFont

    candidates = (
        (
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\tahomabd.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        )
        if bold
        else (
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\tahoma.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        )
    )
    for fpath in candidates:
        if Path(fpath).is_file():
            try:
                return ImageFont.truetype(fpath, size=max(9, int(size_px)))
            except OSError:
                continue
    return ImageFont.load_default()


def _paste_clamped(dst: NDArray[Any], src: NDArray[Any], x0: int, y0: int, w: int, h: int, gutter: int) -> None:
    """Copy ``src`` (sized ``(h-2g, w-2g)``) into ``dst[y0:y0+h, x0:x0+w]`` with gutter clamping."""
    ih = max(1, h - 2 * gutter)
    iw = max(1, w - 2 * gutter)
    if src.shape[0] != ih or src.shape[1] != iw:
        from ivanovo2beam.buildings.materials import _resize_bilinear

        src = _resize_bilinear(src, ih, iw)
    dst[y0 + gutter : y0 + gutter + ih, x0 + gutter : x0 + gutter + iw] = src
    for g in range(gutter):
        dst[y0 + g, x0 + gutter : x0 + gutter + iw] = src[0]
        dst[y0 + h - 1 - g, x0 + gutter : x0 + gutter + iw] = src[-1]
    for g in range(gutter):
        dst[y0 : y0 + h, x0 + g] = dst[y0 : y0 + h, x0 + gutter]
        dst[y0 : y0 + h, x0 + w - 1 - g] = dst[y0 : y0 + h, x0 + gutter + iw - 1]


def _synth_ped_guardrail(size: int) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Shared compact urban atlas: AZS palettes & Cyrillic price totems, lit soffit, bus schedule, city-lights, white stripes, steel/glass/timber."""
    from ivanovo2beam.roads._raster import Image, ImageDraw

    atlas_sz = max(256, min(1024, int(size) * 4))
    cell = atlas_sz // 4
    gutter = max(1, (4 * atlas_sz) // 1024)
    inner = cell - 2 * gutter

    alb = np.full((atlas_sz, atlas_sz, 3), 86, dtype=np.uint8)
    height = np.full((atlas_sz, atlas_sz), 0.55, dtype=np.float32)
    rough = np.full((atlas_sz, atlas_sz), 0.55, dtype=np.float32)

    rng = _seeded_rng("urb_ped_guardrail_atlas")

    # Helper to draw crisp text centered or left/right aligned on PIL RGB canvas
    def _draw_text_center(draw: Any, cx_t: float, cy_t: float, txt: str, font: Any, fill: tuple[int, int, int]) -> None:
        bb = draw.textbbox((0, 0), txt, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.text((cx_t - tw * 0.5 - bb[0], cy_t - th * 0.5 - bb[1]), txt, font=font, fill=fill)

    # --- Row 0: 4 AZS Cyrillic Price Totem Boards (АЗС + АИ-92 54.90 / АИ-95 59.80 / АИ-98 72.50 / ДТ 66.40) ---
    work_c = max(inner, 192)
    price_rows = (
        ("АИ-92", "54.90", (110, 224, 134)),
        ("АИ-95", "59.80", (110, 224, 134)),
        ("АИ-98", "72.50", (236, 196, 92)),
        ("ДТ", "66.40", (236, 196, 92)),
    )
    f_hdr = _load_urban_cyrillic_font(max(14, int(work_c * 0.16)), bold=True)
    f_lbl = _load_urban_cyrillic_font(max(11, int(work_c * 0.095)), bold=True)
    f_prc = _load_urban_cyrillic_font(max(11, int(work_c * 0.105)), bold=True)

    for idx, (pri_rgb, acc_rgb, str_rgb, _bkey) in enumerate(_AZS_PALETTES):
        img = Image.new("RGB", (work_c, work_c), (int(pri_rgb[0]), int(pri_rgb[1]), int(pri_rgb[2])))
        dr = ImageDraw.Draw(img)
        # Side trim + header stripe
        pad_x = max(6, work_c // 18)
        hdr_h = int(work_c * 0.25)
        dr.rectangle((0, hdr_h, work_c, hdr_h + max(4, work_c // 28)), fill=(int(acc_rgb[0]), int(acc_rgb[1]), int(acc_rgb[2])))
        dr.rectangle((0, int(work_c * 0.90), work_c, work_c), fill=(int(str_rgb[0]), int(str_rgb[1]), int(str_rgb[2])))
        _draw_text_center(dr, work_c * 0.5, hdr_h * 0.48, "АЗС", f_hdr, (242, 242, 236))

        # Dark charcoal LED price panel
        py0 = hdr_h + max(8, work_c // 18)
        py1 = int(work_c * 0.87)
        dr.rectangle((pad_x, py0, work_c - pad_x, py1), fill=(26, 30, 34), outline=(170, 174, 178), width=2)

        row_h = (py1 - py0 - 8) / 4.0
        for r_i, (fuel_lbl, price_str, led_rgb) in enumerate(price_rows):
            ry = py0 + 4 + r_i * row_h
            # Subtle separator line between fuel rows
            if r_i > 0:
                dr.line(((pad_x + 6, int(ry)), (work_c - pad_x - 6, int(ry))), fill=(56, 60, 66), width=1)
            # Fuel grade badge on left + crisp glowing price digits on right
            dr.text((pad_x + 8, int(ry + row_h * 0.20)), fuel_lbl, font=f_lbl, fill=(228, 228, 222))
            bb = dr.textbbox((0, 0), price_str, font=f_prc)
            pw = bb[2] - bb[0]
            dr.text((work_c - pad_x - 8 - pw - bb[0], int(ry + row_h * 0.16)), price_str, font=f_prc, fill=led_rgb)

        t_alb = np.asarray(img, dtype=np.uint8)
        t_h = np.full((work_c, work_c), 0.72, dtype=np.float32)
        t_h[py0:py1, pad_x : work_c - pad_x] = 0.52
        t_r = np.full((work_c, work_c), 0.34, dtype=np.float32)
        t_r[py0:py1, pad_x : work_c - pad_x] = 0.18
        _paste_clamped(alb, t_alb, idx * cell, 0, cell, cell, gutter)
        _paste_clamped(height, t_h, idx * cell, 0, cell, cell, gutter)
        _paste_clamped(rough, t_r, idx * cell, 0, cell, cell, gutter)

    # --- Row 1, Col 0: Bus stop route schedule board (АВТОБУС / РАСПИСАНИЕ) ---
    bs_img = Image.new("RGB", (work_c, work_c), (226, 228, 224))
    bs_dr = ImageDraw.Draw(bs_img)
    bs_hdr = int(work_c * 0.24)
    bs_dr.rectangle((0, 0, work_c, bs_hdr), fill=(36, 86, 148))
    bs_dr.rectangle((0, bs_hdr, work_c, bs_hdr + 5), fill=(216, 174, 52))
    f_bs_h = _load_urban_cyrillic_font(max(12, int(work_c * 0.115)), bold=True)
    f_bs_s = _load_urban_cyrillic_font(max(10, int(work_c * 0.082)), bold=True)
    f_bs_n = _load_urban_cyrillic_font(max(10, int(work_c * 0.092)), bold=True)
    _draw_text_center(bs_dr, work_c * 0.5, bs_hdr * 0.5, "АВТОБУС", f_bs_h, (242, 244, 246))
    _draw_text_center(bs_dr, work_c * 0.5, bs_hdr + int(work_c * 0.095), "РАСПИСАНИЕ", f_bs_s, (42, 48, 56))
    # Route badges + timetable grid lines
    routes = ("7", "14", "29", "35")
    for r_i, r_num in enumerate(routes):
        rx0 = 10 + r_i * ((work_c - 20) // 4)
        rx1 = rx0 + ((work_c - 28) // 4)
        ry0 = int(work_c * 0.42)
        ry1 = int(work_c * 0.56)
        bs_dr.rectangle((rx0, ry0, rx1, ry1), fill=(42, 96, 158))
        _draw_text_center(bs_dr, 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1), r_num, f_bs_n, (242, 244, 246))
    for k_ln in range(5):
        ly = int(work_c * (0.62 + k_ln * 0.072))
        bs_dr.line(((12, ly), (work_c - 12, ly)), fill=(128, 134, 140), width=2)
    bs_dr.rectangle((2, 2, work_c - 3, work_c - 3), outline=(56, 62, 68), width=3)
    _paste_clamped(alb, np.asarray(bs_img, dtype=np.uint8), 0 * cell, cell, cell, cell, gutter)
    _paste_clamped(height, np.full((work_c, work_c), 0.72, dtype=np.float32), 0 * cell, cell, cell, cell, gutter)
    _paste_clamped(rough, np.full((work_c, work_c), 0.28, dtype=np.float32), 0 * cell, cell, cell, cell, gutter)

    # --- Row 1, Col 1: Warm Illuminated AZS Canopy Soffit Panel ---
    sof_alb = np.full((work_c, work_c, 3), (206.0, 208.0, 208.0), dtype=np.float32)
    sof_h = np.full((work_c, work_c), 0.65, dtype=np.float32)
    sof_r = np.full((work_c, work_c), 0.48, dtype=np.float32)
    # Crisp ceiling panel ribs
    xx_s = np.linspace(0.0, 12.0, work_c, endpoint=False, dtype=np.float32)[None, :]
    rib_s = np.where((xx_s - np.floor(xx_s)) < 0.12, -16.0, 0.0)
    sof_alb += rib_s[..., None]
    sof_h += np.where((xx_s - np.floor(xx_s)) < 0.12, -0.15, 0.0)
    # 2x2 warm-white recessed LED canopy luminaire fixtures
    for lx_f in (0.26, 0.74):
        for ly_f in (0.28, 0.72):
            x0l, x1l = int(work_c * (lx_f - 0.13)), int(work_c * (lx_f + 0.13))
            y0l, y1l = int(work_c * (ly_f - 0.10)), int(work_c * (ly_f + 0.10))
            sof_alb[y0l:y1l, x0l:x1l] = (248.0, 242.0, 220.0)
            sof_h[y0l:y1l, x0l:x1l] = 0.85
            sof_r[y0l:y1l, x0l:x1l] = 0.18
    _paste_clamped(alb, _clamp_u8(sof_alb), 1 * cell, cell, cell, cell, gutter)
    _paste_clamped(height, sof_h, 1 * cell, cell, cell, cell, gutter)
    _paste_clamped(rough, sof_r, 1 * cell, cell, cell, cell, gutter)

    # --- Row 1, Col 2 & 3: Clean Civic Russian City-Light Posters (Non-Trademarked) ---
    poster_specs = (
        (2, (46, 74, 114), (228, 224, 212), (196, 154, 78), "ИВАНОВО", "ГОРОД", "ТЕКСТИЛЯ"),
        (3, (64, 96, 92), (234, 226, 206), (194, 116, 68), "АФИША", "ТЕАТР И", "КУЛЬТУРА"),
    )
    f_p1 = _load_urban_cyrillic_font(max(12, int(work_c * 0.125)), bold=True)
    f_p2 = _load_urban_cyrillic_font(max(10, int(work_c * 0.092)), bold=True)
    for col_p, bg_c, fg_c, acc_c, l1, l2, l3 in poster_specs:
        p_img = Image.new("RGB", (work_c, work_c), bg_c)
        p_dr = ImageDraw.Draw(p_img)
        p_dr.rectangle((10, 10, work_c - 10, work_c - 10), outline=fg_c, width=3)
        p_dr.rectangle((18, int(work_c * 0.36), work_c - 18, int(work_c * 0.44)), fill=acc_c)
        p_dr.rectangle((18, int(work_c * 0.78), work_c - 18, int(work_c * 0.86)), fill=acc_c)
        _draw_text_center(p_dr, work_c * 0.5, work_c * 0.22, l1, f_p1, fg_c)
        _draw_text_center(p_dr, work_c * 0.5, work_c * 0.56, l2, f_p2, fg_c)
        _draw_text_center(p_dr, work_c * 0.5, work_c * 0.69, l3, f_p2, fg_c)
        _paste_clamped(alb, np.asarray(p_img, dtype=np.uint8), col_p * cell, cell, cell, cell, gutter)
        _paste_clamped(height, np.full((work_c, work_c), 0.70, dtype=np.float32), col_p * cell, cell, cell, cell, gutter)
        _paste_clamped(rough, np.full((work_c, work_c), 0.22, dtype=np.float32), col_p * cell, cell, cell, cell, gutter)

    # --- Row 2: 4 Vivid AZS Horizontal Fascia / Trim Bands (each cell // 4 tall) ---
    band_h = cell // 4
    band_g = max(1, (3 * atlas_sz) // 1024)
    row2_y = 2 * cell
    bh_in = max(8, band_h - 2 * band_g)
    bw_in = max(16, atlas_sz - 2 * gutter)
    b_grit = _periodic_fbm(bh_in, bw_in, ((4, 16, 0.5), (12, 48, 0.5)), rng)
    yy_b = np.linspace(0.0, 1.0, bh_in, dtype=np.float32)[:, None]
    for idx, (pri_rgb, acc_rgb, str_rgb, _bkey) in enumerate(_AZS_PALETTES):
        b_alb = np.zeros((bh_in, bw_in, 3), dtype=np.float32)
        b_alb[..., 0] = pri_rgb[0] + b_grit * 5.0
        b_alb[..., 1] = pri_rgb[1] + b_grit * 5.0
        b_alb[..., 2] = pri_rgb[2] + b_grit * 5.0
        # Crisp white/accent mid-lower fascia band + top silver cap
        m_acc = np.broadcast_to((yy_b >= 0.58) & (yy_b <= 0.84), (bh_in, bw_in))
        m_str = np.broadcast_to(yy_b > 0.84, (bh_in, bw_in))
        m_top = np.broadcast_to(yy_b < 0.12, (bh_in, bw_in))
        b_alb[m_acc] = acc_rgb
        b_alb[m_str] = str_rgb
        b_alb[m_top] = (214.0, 216.0, 218.0)
        b_h = np.where(m_acc | m_top, 0.78, 0.68).astype(np.float32)
        b_r = np.full((bh_in, bw_in), 0.34, dtype=np.float32) + b_grit * 0.04
        _paste_clamped(alb, _clamp_u8(b_alb), 0, row2_y + idx * band_h, atlas_sz, band_h, band_g)
        _paste_clamped(height, b_h, 0, row2_y + idx * band_h, atlas_sz, band_h, band_g)
        _paste_clamped(rough, b_r, 0, row2_y + idx * band_h, atlas_sz, band_h, band_g)

    # --- Row 3a & 3b: 8 Compact Material & Accent Swatches (cell x cell//2 each) ---
    sw_h = cell // 2
    sw_ih = max(8, sw_h - 2 * gutter)
    sw_iw = max(8, cell - 2 * gutter)
    grit_sw = _periodic_fbm(sw_ih, sw_iw, ((6, 12, 0.5), (18, 36, 0.5)), rng)
    grain_sw = _periodic_fbm(sw_ih, sw_iw, ((4, 32, 0.6), (8, 64, 0.4)), rng)
    yy_sw = np.linspace(0.0, 1.0, sw_ih, dtype=np.float32)[:, None]

    # 3a.0 steel
    st_alb = np.stack((82.0 + grit_sw * 12.0, 86.0 + grit_sw * 12.0, 92.0 + grit_sw * 13.0), axis=-1)
    _paste_clamped(alb, _clamp_u8(st_alb), 0 * cell, 3 * cell, cell, sw_h, gutter)
    _paste_clamped(height, 0.55 + grit_sw * 0.12, 0 * cell, 3 * cell, cell, sw_h, gutter)
    _paste_clamped(rough, np.clip(0.50 + grit_sw * 0.10, 0.34, 0.78), 0 * cell, 3 * cell, cell, sw_h, gutter)

    # 3a.1 glass
    gl_grad = 1.08 - 0.22 * yy_sw
    gl_alb = np.stack((92.0 * gl_grad + grit_sw * 5.0, 124.0 * gl_grad + grit_sw * 6.0, 144.0 * gl_grad + grit_sw * 7.0), axis=-1)
    _paste_clamped(alb, _clamp_u8(gl_alb), 1 * cell, 3 * cell, cell, sw_h, gutter)
    _paste_clamped(height, np.full((sw_ih, sw_iw), 0.52, dtype=np.float32), 1 * cell, 3 * cell, cell, sw_h, gutter)
    _paste_clamped(rough, np.full((sw_ih, sw_iw), 0.12, dtype=np.float32), 1 * cell, 3 * cell, cell, sw_h, gutter)

    # 3a.2 wood (bench timber)
    wd_alb = np.stack((132.0 + grain_sw * 22.0, 92.0 + grain_sw * 16.0, 56.0 + grain_sw * 12.0), axis=-1)
    _paste_clamped(alb, _clamp_u8(wd_alb), 2 * cell, 3 * cell, cell, sw_h, gutter)
    _paste_clamped(height, 0.52 + grain_sw * 0.20, 2 * cell, 3 * cell, cell, sw_h, gutter)
    _paste_clamped(rough, np.clip(0.74 + grain_sw * 0.10, 0.55, 0.92), 2 * cell, 3 * cell, cell, sw_h, gutter)

    # 3a.3 white_stripe (thermoplastic road/parking marking white)
    ws_alb = np.stack((230.0 + grit_sw * 7.0, 228.0 + grit_sw * 7.0, 222.0 + grit_sw * 6.0), axis=-1)
    _paste_clamped(alb, _clamp_u8(ws_alb), 3 * cell, 3 * cell, cell, sw_h, gutter)
    _paste_clamped(height, 0.62 + grit_sw * 0.10, 3 * cell, 3 * cell, cell, sw_h, gutter)
    _paste_clamped(rough, np.clip(0.78 + grit_sw * 0.06, 0.65, 0.92), 3 * cell, 3 * cell, cell, sw_h, gutter)

    # 3b.0 bollard_red (vivid safety red steel with reflective white collar near top)
    br_alb = np.stack((192.0 + grit_sw * 7.0, 46.0 + grit_sw * 5.0, 42.0 + grit_sw * 5.0), axis=-1)
    collar = np.broadcast_to((yy_sw >= 0.16) & (yy_sw <= 0.32), (sw_ih, sw_iw))
    br_alb[collar] = (232.0, 232.0, 228.0)
    _paste_clamped(alb, _clamp_u8(br_alb), 0 * cell, 3 * cell + sw_h, cell, sw_h, gutter)
    _paste_clamped(height, np.where(collar, 0.72, 0.64).astype(np.float32), 0 * cell, 3 * cell + sw_h, cell, sw_h, gutter)
    _paste_clamped(rough, np.where(collar, 0.22, 0.42).astype(np.float32), 0 * cell, 3 * cell + sw_h, cell, sw_h, gutter)

    # 3b.1 bollard_yellow (vivid safety yellow steel with dark/white hazard collar)
    by_alb = np.stack((216.0 + grit_sw * 7.0, 174.0 + grit_sw * 6.0, 42.0 + grit_sw * 5.0), axis=-1)
    by_alb[collar] = (42.0, 44.0, 48.0)
    _paste_clamped(alb, _clamp_u8(by_alb), 1 * cell, 3 * cell + sw_h, cell, sw_h, gutter)
    _paste_clamped(height, np.where(collar, 0.72, 0.64).astype(np.float32), 1 * cell, 3 * cell + sw_h, cell, sw_h, gutter)
    _paste_clamped(rough, np.where(collar, 0.34, 0.42).astype(np.float32), 1 * cell, 3 * cell + sw_h, cell, sw_h, gutter)

    # 3b.2 shelter_accent (municipal Russian transit blue-cyan fascia trim with crisp white highlight)
    sa_alb = np.stack((38.0 + grit_sw * 6.0, 114.0 + grit_sw * 7.0, 168.0 + grit_sw * 8.0), axis=-1)
    sa_stripe = np.broadcast_to((yy_sw >= 0.68) & (yy_sw <= 0.84), (sw_ih, sw_iw))
    sa_alb[sa_stripe] = (232.0, 234.0, 236.0)
    _paste_clamped(alb, _clamp_u8(sa_alb), 2 * cell, 3 * cell + sw_h, cell, sw_h, gutter)
    _paste_clamped(height, np.full((sw_ih, sw_iw), 0.70, dtype=np.float32), 2 * cell, 3 * cell + sw_h, cell, sw_h, gutter)
    _paste_clamped(rough, np.full((sw_ih, sw_iw), 0.36, dtype=np.float32), 2 * cell, 3 * cell + sw_h, cell, sw_h, gutter)

    # 3b.3 waste_metal (muted dark-green corrugated municipal enclosure steel)
    xx_w = np.linspace(0.0, 10.0, sw_iw, endpoint=False, dtype=np.float32)[None, :]
    rib_w = (0.5 + 0.5 * np.sin(xx_w * 2.0 * math.pi)) * 14.0
    wm_alb = np.stack((58.0 + rib_w + grit_sw * 6.0, 86.0 + rib_w + grit_sw * 7.0, 64.0 + rib_w + grit_sw * 6.0), axis=-1)
    _paste_clamped(alb, _clamp_u8(wm_alb), 3 * cell, 3 * cell + sw_h, cell, sw_h, gutter)
    _paste_clamped(height, 0.50 + np.broadcast_to(rib_w / 28.0, (sw_ih, sw_iw)), 3 * cell, 3 * cell + sw_h, cell, sw_h, gutter)
    _paste_clamped(rough, np.full((sw_ih, sw_iw), 0.54, dtype=np.float32), 3 * cell, 3 * cell + sw_h, cell, sw_h, gutter)

    normal = _height_to_normal(height, strength=1.5, wrap_x=False, wrap_y=False)
    return alb, normal, _clamp_u8(np.clip(rough, 0.10, 0.96) * 255.0)


def _build_courtyard_atlas_regions() -> dict[str, tuple[float, float, float, float]]:
    """OpenGL bottom-origin V UV rects ``(u0, v0, u1, v1)`` inside ``urb_courtyard_atlas`` (4x4 grid)."""
    pad = 4.0 / 512.0
    keys_grid = (
        ("pad_terracotta", "pad_green", "pad_blue", "sandbox_sand"),
        ("play_red", "play_yellow", "play_blue", "play_green"),
        ("soil_flowers_a", "soil_flowers_b", "hedge_foliage", "timber_warm"),
        ("lamp_pole", "lamp_globe", "rubber_border", "bin_lid_green"),
    )
    regs: dict[str, tuple[float, float, float, float]] = {}
    for row_idx, row_keys in enumerate(keys_grid):
        v1 = 1.0 - row_idx * 0.25 - pad
        v0 = 1.0 - (row_idx + 1) * 0.25 + pad
        for col_idx, key in enumerate(row_keys):
            regs[key] = (col_idx * 0.25 + pad, v0, (col_idx + 1) * 0.25 - pad, v1)
    return regs


_COURTYARD_ATLAS_REGIONS: dict[str, tuple[float, float, float, float]] = _build_courtyard_atlas_regions()


def _courtyard_atlas_uv(region_key: str) -> tuple[float, float, float, float]:
    """Return OpenGL UV rect ``(u0, v0, u1, v1)`` inside ``urb_courtyard_atlas``."""
    return _COURTYARD_ATLAS_REGIONS[region_key]


def _synth_courtyard_atlas(size: int) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Synthesize vibrant yet authentic Russian courtyard materials (EPDM pads, playground steel, sand, flowers, hedges, lamps)."""
    atlas_sz = max(256, min(512, int(size) * 2))
    cell = atlas_sz // 4
    gutter = max(1, (4 * atlas_sz) // 512)
    ih = max(8, cell - 2 * gutter)
    iw = max(8, cell - 2 * gutter)
    rng = _seeded_rng("urb_courtyard_atlas")

    alb = np.full((atlas_sz, atlas_sz, 3), 120, dtype=np.uint8)
    height = np.full((atlas_sz, atlas_sz), 0.55, dtype=np.float32)
    rough = np.full((atlas_sz, atlas_sz), 0.72, dtype=np.float32)

    def _put(col: int, row: int, c_alb: NDArray[Any], c_h: NDArray[Any], c_r: NDArray[Any]) -> None:
        _paste_clamped(alb, _clamp_u8(c_alb), col * cell, row * cell, cell, cell, gutter)
        _paste_clamped(height, c_h.astype(np.float32), col * cell, row * cell, cell, cell, gutter)
        _paste_clamped(rough, c_r.astype(np.float32), col * cell, row * cell, cell, cell, gutter)

    grit = _periodic_fbm(ih, iw, ((10, 10, 0.5), (28, 28, 0.5)), rng)
    speck = rng.normal(0.0, 1.0, size=(ih, iw)).astype(np.float32)
    grain = _periodic_fbm(ih, iw, ((4, 24, 0.6), (8, 56, 0.4)), rng)

    # Row 0: EPDM rubberized playground/sports surfacing & golden sandbox sand
    epdm_specs = (
        (0, (158.0, 82.0, 62.0), (192.0, 128.0, 96.0)),   # Terracotta EPDM pad
        (1, (64.0, 118.0, 74.0), (96.0, 152.0, 98.0)),    # Sage/park green EPDM pad
        (2, (58.0, 96.0, 138.0), (88.0, 132.0, 174.0)),   # Muted sky-blue sports pad
    )
    for col_e, base_c, fleck_c in epdm_specs:
        c_alb = np.zeros((ih, iw, 3), dtype=np.float32)
        is_fleck = speck > 1.15
        for ch in range(3):
            c_alb[..., ch] = base_c[ch] + grit * 9.0 + speck * 4.0
        c_alb[is_fleck] = fleck_c
        _put(col_e, 0, c_alb, 0.52 + grit * 0.14 + speck * 0.04, np.clip(0.86 + grit * 0.06, 0.72, 0.96))

    # Sandbox sand (warm golden-beige granulated sand)
    sand_alb = np.stack((194.0 + grit * 14.0 + speck * 9.0, 168.0 + grit * 12.0 + speck * 8.0, 120.0 + grit * 9.0 + speck * 6.0), axis=-1)
    _put(3, 0, sand_alb, 0.48 + grit * 0.22 + speck * 0.05, np.full((ih, iw), 0.96, dtype=np.float32))

    # Row 1: Painted playground tubular steel (red, yellow, blue, green)
    steel_specs = (
        (0, (186.0, 52.0, 44.0)),
        (1, (214.0, 166.0, 44.0)),
        (2, (46.0, 102.0, 168.0)),
        (3, (56.0, 138.0, 68.0)),
    )
    for col_s, sc in steel_specs:
        s_alb = np.stack((sc[0] + grit * 6.0, sc[1] + grit * 6.0, sc[2] + grit * 6.0), axis=-1)
        _put(col_s, 1, s_alb, 0.62 + grit * 0.05, np.clip(0.36 + grit * 0.06, 0.22, 0.55))

    # Row 2: Flowerbeds (dark soil + colorful blooms), trimmed hedge foliage, warm timber
    for col_f, blossom_cols in (
        (0, ((218.0, 138.0, 44.0), (212.0, 68.0, 74.0), (232.0, 212.0, 96.0))),
        (1, ((148.0, 92.0, 178.0), (228.0, 196.0, 82.0), (230.0, 224.0, 218.0))),
    ):
        f_alb = np.stack((58.0 + grit * 14.0, 72.0 + grit * 16.0, 42.0 + grit * 10.0), axis=-1)
        # Soil base + leafy green patches
        leaf_m = (grit + 0.2) > 0.08
        f_alb[leaf_m] = (58.0, 98.0, 46.0)
        # Scatter crisp blossom dots across the flowerbed
        for _ in range(42):
            bx_f = int(rng.integers(2, max(3, iw - 3)))
            by_f = int(rng.integers(2, max(3, ih - 3)))
            br_f = int(rng.integers(2, max(3, iw // 18)))
            bc = blossom_cols[int(rng.integers(0, len(blossom_cols)))]
            yy_d, xx_d = np.ogrid[:ih, :iw]
            mask_d = (xx_d - bx_f) ** 2 + (yy_d - by_f) ** 2 <= br_f * br_f
            f_alb[mask_d] = bc
        _put(col_f, 2, f_alb, 0.48 + grit * 0.26, np.full((ih, iw), 0.90, dtype=np.float32))

    # Trimmed courtyard hedge foliage (deep varied boxwood green)
    hd_leaf = _periodic_fbm(ih, iw, ((14, 14, 0.55), (36, 36, 0.45)), rng)
    hd_alb = np.stack(
        (46.0 + hd_leaf * 22.0 + grit * 10.0, 86.0 + hd_leaf * 32.0 + grit * 14.0, 40.0 + hd_leaf * 16.0 + grit * 8.0),
        axis=-1,
    )
    _put(2, 2, hd_alb, 0.50 + hd_leaf * 0.34, np.full((ih, iw), 0.92, dtype=np.float32))

    # Warm treated timber (sandbox frame / playground decking)
    tm_alb = np.stack((142.0 + grain * 22.0, 98.0 + grain * 16.0, 58.0 + grain * 11.0), axis=-1)
    _put(3, 2, tm_alb, 0.52 + grain * 0.18, np.clip(0.76 + grain * 0.08, 0.58, 0.92))

    # Row 3: Lamp pole dark green-charcoal steel, frosted warm lamp globe, dark rubber border, bin lid green
    _put(0, 3, np.stack((44.0 + grit * 6.0, 54.0 + grit * 7.0, 48.0 + grit * 6.0), axis=-1), 0.58 + grit * 0.05, np.full((ih, iw), 0.42, dtype=np.float32))
    _put(1, 3, np.stack((242.0 + grit * 4.0, 228.0 + grit * 4.0, 188.0 + grit * 4.0), axis=-1), np.full((ih, iw), 0.72, dtype=np.float32), np.full((ih, iw), 0.18, dtype=np.float32))
    _put(2, 3, np.stack((68.0 + grit * 8.0, 70.0 + grit * 8.0, 72.0 + grit * 8.0), axis=-1), 0.56 + grit * 0.10, np.full((ih, iw), 0.88, dtype=np.float32))
    _put(3, 3, np.stack((46.0 + grit * 6.0, 108.0 + grit * 8.0, 62.0 + grit * 6.0), axis=-1), 0.60 + grit * 0.06, np.full((ih, iw), 0.48, dtype=np.float32))

    normal = _height_to_normal(height, strength=1.8, wrap_x=False, wrap_y=False)
    return alb, normal, _clamp_u8(np.clip(rough, 0.12, 0.98) * 255.0)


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
        "urb_courtyard_atlas": _synth_courtyard_atlas,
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
    # Verified BeamNG 0.41 shared PBR materials for realistic Russian courtyards
    # (zero solid-color untextured Roblox cubes; all paths exist in content/assets/materials/*.zip)
    shared_pbr_defs: tuple[tuple[str, str, dict[str, Any]], ...] = (
        (
            "urb_courtyard_epdm_red",
            "RUBBER",
            {
                "ambientOcclusionMap": "/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_ao.data.dds",
                "baseColorMap": "/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_b.color.dds",
                "normalMap": "/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_r.data.dds",
                "baseColorFactor": [0.54, 0.27, 0.24, 1.0],
                "roughnessFactor": 0.90,
                "normalMapStrength": 0.55,
            },
        ),
        (
            "urb_courtyard_epdm_slate",
            "RUBBER",
            {
                "ambientOcclusionMap": "/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_ao.data.dds",
                "baseColorMap": "/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_b.color.dds",
                "normalMap": "/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/concrete/concrete_plain/t_concrete_plain_r.data.dds",
                "baseColorFactor": [0.28, 0.31, 0.34, 1.0],
                "roughnessFactor": 0.90,
                "normalMapStrength": 0.55,
            },
        ),
        (
            "urb_courtyard_sand",
            "SAND",
            {
                "ambientOcclusionMap": "/assets/materials/terrain/soil/t_dirt_sandy/t_dirt_sandy_ao.png",
                "baseColorMap": "/assets/materials/terrain/soil/t_dirt_sandy/t_dirt_sandy_b.png",
                "normalMap": "/assets/materials/terrain/soil/t_dirt_sandy/t_dirt_sandy_nm.png",
                "roughnessMap": "/assets/materials/terrain/soil/t_dirt_sandy/t_dirt_sandy_r.png",
                "baseColorFactor": [0.92, 0.86, 0.72, 1.0],
                "roughnessFactor": 0.96,
                "normalMapStrength": 0.60,
            },
        ),
        (
            "urb_courtyard_timber",
            "WOOD",
            {
                "ambientOcclusionMap": "/assets/materials/tileable/wood/oldwood/t_old_wood_ao.data.dds",
                "baseColorMap": "/assets/materials/tileable/wood/oldwood/t_old_wood_b.color.dds",
                "normalMap": "/assets/materials/tileable/wood/oldwood/t_old_wood_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/wood/oldwood/t_old_wood_r.data.dds",
                "baseColorFactor": [0.78, 0.62, 0.46, 1.0],
                "roughnessFactor": 0.82,
                "normalMapStrength": 0.55,
            },
        ),
        (
            "urb_courtyard_metal_dark",
            "METAL",
            {
                "baseColorMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_b.color.dds",
                "metallicMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_m.data.dds",
                "normalMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_r.data.dds",
                "baseColorFactor": [0.22, 0.25, 0.27, 1.0],
                "metallicFactor": 0.55,
                "roughnessFactor": 0.48,
                "normalMapStrength": 0.40,
            },
        ),
        (
            "urb_courtyard_metal_painted",
            "METAL",
            {
                "baseColorMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_b.color.dds",
                "metallicMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_m.data.dds",
                "normalMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_r.data.dds",
                "baseColorFactor": [0.34, 0.45, 0.39, 1.0],
                "metallicFactor": 0.25,
                "roughnessFactor": 0.42,
                "normalMapStrength": 0.38,
            },
        ),
    )
    for key, ground_type, stage in shared_pbr_defs:
        materials_dict[key] = {
            "name": key,
            "mapTo": key,
            "class": "Material",
            "persistentId": str(uuid.uuid5(_URBAN_MATERIAL_NS, key)),
            "Stages": [stage, {}, {}, {}],
            "annotation": "URBAN",
            "groundType": ground_type,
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
    strict_cw_tree: STRtree | None = None,
    strict_cw_geoms: Sequence[Polygon] = (),
) -> int:
    """Emit a beveled precast concrete curb + 0.25 m concrete gutter apron (detail60, detail18, Colmesh-1)."""
    dense, h_curbs = _densify_curb_with_ramps(
        pts, max_step_m=8.0, taper_start=taper_start, taper_end=taper_end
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

    def _in_strict_cw(wx: float, wy: float) -> bool:
        if strict_cw_tree is None or not strict_cw_geoms:
            return False
        pt_w = Point(wx, wy)
        return any(strict_cw_geoms[int(ci)].contains(pt_w) for ci in strict_cw_tree.query(pt_w))

    # End caps so curb ends are watertight (skip cap if endpoint falls inside a crossing carriageway)
    for cap_i, flip in ((0, True), (n - 1, False)):
        cx_c = float(dense[cap_i, 0] + norms[cap_i, 0] * off_bev)
        cy_c = float(dense[cap_i, 1] + norms[cap_i, 1] * off_bev)
        in_x = float(dense[cap_i, 0] + norms[cap_i, 0] * off_in)
        in_y = float(dense[cap_i, 1] + norms[cap_i, 1] * off_in)
        if _in_strict_cw(cx_c, cy_c) or _in_strict_cw(in_x, in_y):
            continue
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

    emitted_any = False
    for i in range(n - 1):
        elen = math.hypot(float(dense[i + 1, 0] - dense[i, 0]), float(dense[i + 1, 1] - dense[i, 1]))
        if elen < 0.05:
            continue
        # Guard against dual-carriageway / angled-crossing curb & Colmesh-1 carriageway intrusion
        if strict_cw_tree is not None and strict_cw_geoms:
            w_in0 = (float(dense[i, 0] + norms[i, 0] * off_in), float(dense[i, 1] + norms[i, 1] * off_in))
            w_in1 = (float(dense[i + 1, 0] + norms[i + 1, 0] * off_in), float(dense[i + 1, 1] + norms[i + 1, 1] * off_in))
            w_bv0 = (float(dense[i, 0] + norms[i, 0] * off_bev), float(dense[i, 1] + norms[i, 1] * off_bev))
            w_bv1 = (float(dense[i + 1, 0] + norms[i + 1, 0] * off_bev), float(dense[i + 1, 1] + norms[i + 1, 1] * off_bev))
            seg_line = LineString([w_bv0, w_bv1])
            seg_in_line = LineString([w_in0, w_in1])
            if any(
                strict_cw_geoms[int(ci)].intersects(seg_line) or strict_cw_geoms[int(ci)].intersects(seg_in_line)
                for ci in strict_cw_tree.query(seg_line.buffer(0.20))
            ):
                s_acc += elen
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

        # LOD0: beveled road face + flat top + outer skirt
        _strip(in_f0, in_f1, bv_t1, bv_t0, 0.0, 0.25 / th, lod0, "urb_curb_concrete")
        _strip(bv_t0, bv_t1, ou_t1, ou_t0, 0.25 / th, 0.50 / th, lod0, "urb_curb_concrete")
        _strip(ou_t0, ou_t1, ou_b1, ou_b0, 0.50 / th, 1.0, lod0, "urb_curb_concrete")

        # LOD1: lean single top strip (gutter/face invisible at detail18)
        _strip(bv_t0, bv_t1, ou_t1, ou_t0, 0.25 / th, 0.50 / th, lod1, "urb_curb_concrete")

        # Colmesh-1: single beveled curb ramp collider (halves curb colmesh tris)
        _strip(in_f0, in_f1, bv_t1, bv_t0, 0.0, 1.0, col, "colmesh")
        emitted_any = True

    return 1 if emitted_any else 0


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
        bs0, bs1 = out_skirts[i], out_skirts[i + 1]

        if is_left:
            lod0.add_quad(a0, a1, b1, b0, uvs=((u0, 0.0), (u1, 0.0), (u1, v_w), (u0, v_w)), material="urb_sidewalk_paving")
            lod1.add_quad(a0, a1, b1, b0, uvs=((u0, 0.0), (u1, 0.0), (u1, v_w), (u0, v_w)), material="urb_sidewalk_paving")
            lod0.add_quad(bs0, bs1, b1, b0, uvs=((u0, 0.0), (u1, 0.0), (u1, 0.2), (u0, 0.2)), material="urb_sidewalk_paving")
        else:
            lod0.add_quad(a1, a0, b0, b1, uvs=((u1, 0.0), (u0, 0.0), (u0, v_w), (u1, v_w)), material="urb_sidewalk_paving")
            lod1.add_quad(a1, a0, b0, b1, uvs=((u1, 0.0), (u0, 0.0), (u0, v_w), (u1, v_w)), material="urb_sidewalk_paving")
            lod0.add_quad(bs1, bs0, b0, b1, uvs=((u1, 0.0), (u0, 0.0), (u0, 0.2), (u1, 0.2)), material="urb_sidewalk_paving")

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

    steel_uv = _urban_atlas_uv("steel")
    glass_uv = _urban_atlas_uv("glass")
    accent_uv = _urban_atlas_uv("shelter_accent")
    sched_uv = _urban_atlas_uv("bus_schedule")

    # 4 steel columns with Colmesh-1 on columns only
    for sx in (-1.70, 1.70):
        for sy in (-0.56, 0.60):
            cx_c = lx + sx * sh_tx + sy * ox_n
            cy_c = ly + sx * sh_ty + sy * oy_n
            _append_oriented_box(lod0, cx=cx_c, cy=cy_c, z0=gz - 0.18, z1=gz + 2.24, hl=0.04, hw=0.04, tx=sh_tx, ty=sh_ty, material="urb_ped_guardrail", uv_rect=steel_uv)
            _append_oriented_box(col, cx=cx_c, cy=cy_c, z0=gz - 0.18, z1=gz + 2.24, hl=0.04, hw=0.04, tx=sh_tx, ty=sh_ty, material="colmesh")

    # Steel canopy roof + municipal Russian transit blue-cyan accent fascia trim (LOD0 + LOD1, no Colmesh)
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz + 2.24, z1=gz + 2.34, hl=1.88, hw=0.76, tx=sh_tx, ty=sh_ty, material="urb_ped_guardrail", uv_rect=steel_uv, include_bottom=True)
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz + 2.27, z1=gz + 2.36, hl=1.90, hw=0.78, tx=sh_tx, ty=sh_ty, material="urb_ped_guardrail", uv_rect=accent_uv)
    _append_oriented_box(lod1, cx=lx, cy=ly, z0=gz + 2.22, z1=gz + 2.36, hl=1.88, hw=0.76, tx=sh_tx, ty=sh_ty, material="urb_curb_concrete", include_bottom=True)

    # Tempered glass rear & side windbreak panels (LOD0 only, no Colmesh)
    _append_oriented_box(lod0, cx=lx + 0.60 * ox_n, cy=ly + 0.60 * oy_n, z0=gz + 0.24, z1=gz + 2.18, hl=1.64, hw=0.015, tx=sh_tx, ty=sh_ty, material="urb_ped_guardrail", uv_rect=glass_uv)
    for sx in (-1.70, 1.70):
        _append_oriented_box(lod0, cx=lx + sx * sh_tx + 0.02 * ox_n, cy=ly + sx * sh_ty + 0.02 * oy_n, z0=gz + 0.24, z1=gz + 2.18, hl=0.015, hw=0.54, tx=sh_tx, ty=sh_ty, material="urb_ped_guardrail", uv_rect=glass_uv)

    # Cyrillic route schedule board mounted cleanly inside rear glass facing waiting passengers (LOD0 only, no Colmesh)
    sb_cx = lx - 0.92 * sh_tx + 0.56 * ox_n
    sb_cy = ly - 0.92 * sh_ty + 0.56 * oy_n
    _append_oriented_box(lod0, cx=sb_cx, cy=sb_cy, z0=gz + 1.02, z1=gz + 1.96, hl=0.35, hw=0.02, tx=sh_tx, ty=sh_ty, material="urb_ped_guardrail", uv_rect=steel_uv)
    _append_double_sided_panel(
        lod0,
        cx=sb_cx - 0.025 * ox_n,
        cy=sb_cy - 0.025 * oy_n,
        z0=gz + 1.05,
        z1=gz + 1.93,
        hl=0.32,
        tx=sh_tx,
        ty=sh_ty,
        material="urb_ped_guardrail",
        uv_rect=sched_uv,
    )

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

    eff_lift = max(float(lift_m), 0.080)
    eff_skirt = max(float(skirt_m), 0.24)

    def _lift_top(lx: float, ly: float) -> float:
        return ground_z(lx + ox, ly + oy) + eff_lift

    def _emit_grid_cell_quad(x0: float, y0: float, x1: float, y1: float, target: MeshBuilder) -> None:
        z00 = _lift_top(x0, y0)
        z10 = _lift_top(x1, y0)
        z11 = _lift_top(x1, y1)
        z01 = _lift_top(x0, y1)
        q0 = (x0, y0, z00)
        q1 = (x1, y0, z10)
        q2 = (x1, y1, z11)
        q3 = (x0, y1, z01)
        u0, v0 = x0 / tile_size_m, y0 / tile_size_m
        u1, v1 = x1 / tile_size_m, y1 / tile_size_m
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        zm = _lift_top(xm, ym)
        if zm > 0.25 * (z00 + z10 + z11 + z01) + 0.010:
            # Conform over convex 1 m terrain ridges with a 4-triangle fan so grass never pokes through
            qm = (xm, ym, zm)
            um, vm = xm / tile_size_m, ym / tile_size_m
            target.mesh.add_triangle(q0, q1, qm, uv0=(u0, v0), uv1=(u1, v0), uv2=(um, vm), material=material)
            target.mesh.add_triangle(q1, q2, qm, uv0=(u1, v0), uv1=(u1, v1), uv2=(um, vm), material=material)
            target.mesh.add_triangle(q2, q3, qm, uv0=(u1, v1), uv1=(u0, v1), uv2=(um, vm), material=material)
            target.mesh.add_triangle(q3, q0, qm, uv0=(u0, v1), uv1=(u0, v0), uv2=(um, vm), material=material)
        else:
            uvs = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
            target.add_quad(q0, q1, q2, q3, uvs=uvs, material=material)

    emitted_any = False
    grid_step_m = 10.0
    for sub in getattr(local_poly, "geoms", [local_poly]):
        if not isinstance(sub, Polygon) or sub.is_empty or sub.area < 1.0:
            continue
        minx, miny, maxx, maxy = sub.bounds
        if (maxx - minx) > grid_step_m or (maxy - miny) > grid_step_m:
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
                    else:
                        clipped = cell.intersection(sub)
                        for cpart in getattr(clipped, "geoms", [clipped]):
                            if isinstance(cpart, Polygon) and not cpart.is_empty and cpart.area >= 0.002:
                                lod0.add_roof_triangles(cpart, _lift_top, material=material, up=True, tile_size_m=tile_size_m)
            # LOD1: emit coarse unsubdivided polygon instead of duplicating the full grid
            if include_lod1:
                lod1.add_roof_triangles(sub, _lift_top, material=material, up=True, tile_size_m=tile_size_m)
        else:
            lod0.add_roof_triangles(sub, _lift_top, material=material, up=True, tile_size_m=tile_size_m)
            if include_lod1:
                lod1.add_roof_triangles(sub, _lift_top, material=material, up=True, tile_size_m=tile_size_m)

        # Densify perimeter skirt at <= 1.8 m so vertical curb/skirt edges track curved hillsides seamlessly
        # (eliminating long chord skirts that stick above concave ramps or detach on convex slopes!)
        raw_ring = np.asarray(sub.exterior.coords, dtype=np.float64)
        sa = float(0.5 * np.sum(raw_ring[:-1, 0] * raw_ring[1:, 1] - raw_ring[1:, 0] * raw_ring[:-1, 1]))
        if sa < 0:
            raw_ring = raw_ring[::-1].copy()
        ring = _resample_polyline(raw_ring, max_step_m=grid_step_m)
        n = ring.shape[0]
        base_zs = [ground_z(float(ring[i, 0] + ox), float(ring[i, 1] + oy)) - eff_skirt for i in range(n)]
        top_zs = [ground_z(float(ring[i, 0] + ox), float(ring[i, 1] + oy)) + eff_lift for i in range(n)]
        lod0.add_wall_strip(ring, base_zs, top_zs, material=material, is_inner=False, tile_width_m=tile_size_m, tile_height_m=1.0)
        for hole_ring in sub.interiors:
            hr = np.asarray(hole_ring.coords, dtype=np.float64)
            hsa = float(0.5 * np.sum(hr[:-1, 0] * hr[1:, 1] - hr[1:, 0] * hr[:-1, 1]))
            if hsa < 0:
                hr = hr[::-1].copy()
            h_dense = _resample_polyline(hr, max_step_m=grid_step_m)
            hn = h_dense.shape[0]
            h_base = [ground_z(float(h_dense[i, 0] + ox), float(h_dense[i, 1] + oy)) - eff_skirt for i in range(hn)]
            h_top = [ground_z(float(h_dense[i, 0] + ox), float(h_dense[i, 1] + oy)) + eff_lift for i in range(hn)]
            lod0.add_wall_strip(h_dense, h_base, h_top, material=material, is_inner=True, tile_width_m=tile_size_m, tile_height_m=1.0)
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
    uv_rect: tuple[float, float, float, float] | None = None,
    include_bottom: bool = False,
) -> None:
    """Append an oriented rectangular prism along ``(tx, ty)`` to ``target``."""
    nx, ny = -ty, tx
    if uv_rect is None:
        uv_rect = _urban_atlas_uv("steel") if material == "urb_ped_guardrail" else (0.0, 0.0, 1.0, 1.0)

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


def _append_double_sided_panel(
    target: MeshBuilder,
    *,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    hl: float,
    tx: float,
    ty: float,
    material: str,
    uv_rect: tuple[float, float, float, float],
) -> None:
    """Emit a crisp upright double-sided signage/poster quad along ``(tx, ty)``."""
    b0 = (cx - hl * tx, cy - hl * ty, z0)
    b1 = (cx + hl * tx, cy + hl * ty, z0)
    t1 = (cx + hl * tx, cy + hl * ty, z1)
    t0 = (cx - hl * tx, cy - hl * ty, z1)
    u0, v0, u1, v1 = uv_rect
    uv_f = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
    target.add_quad(b0, b1, t1, t0, uvs=uv_f, material=material)
    target.add_quad(b1, b0, t0, t1, uvs=uv_f, material=material)


# Street-facing vestibules only. The university wings, readers' entrance and clinic
# on Sheremetevsky are public buildings, not generic ground-floor retail.
_PROSPEKT_ENTRANCES = {
    107709597: "ИГХТУ", 99186032: "ИГХТУ", 119084095: "ИГМА", 119084088: "ИГМА",
    88707860: "БИБЛИОТЕКА", 107709579: "ПОЛИКЛИНИКА", 107709591: "ТЕПЛОСЕТИ",
}
_SHOP_LABELS = {
    "bakery": "ПЕКАРНЯ", "supermarket": "ПРОДУКТЫ", "convenience": "ПРОДУКТЫ",
    "grocery": "ПРОДУКТЫ", "pharmacy": "АПТЕКА", "florist": "ЦВЕТЫ",
    "hairdresser": "ПАРИКМАХЕРСКАЯ", "clothes": "ОДЕЖДА", "books": "КНИГИ",
    "cafe": "КАФЕ", "fast_food": "КАФЕ", "restaurant": "РЕСТОРАН", "bank": "БАНК",
}
_FRONTAGE_MAT = "urb_street_frontage"
_FRONTAGE_SIGNS = (
    ("ИГХТУ", (34, 65, 98)), ("ИГМА", (27, 85, 103)),
    ("БИБЛИОТЕКА", (107, 50, 45)), ("ПОЛИКЛИНИКА", (30, 101, 135)),
    ("ТЕПЛОСЕТИ", (54, 75, 96)), ("АПТЕКА", (14, 122, 76)),
    ("ПРОДУКТЫ", (165, 41, 37)), ("ПЕКАРНЯ", (133, 71, 34)),
    ("КАФЕ", (127, 48, 47)), ("РЕСТОРАН", (60, 53, 56)),
    ("ПАРИКМАХЕРСКАЯ", (83, 54, 84)), ("ЦВЕТЫ", (146, 56, 88)),
    ("БАНК", (24, 92, 116)), ("КНИГИ", (31, 78, 91)),
    ("ОДЕЖДА", (61, 58, 64)), ("МАГАЗИН", (55, 84, 76)),
)


def _frontage_uv(x: int, y: int, w: int, h: int) -> tuple[float, float, float, float]:
    return ((x + 3) / 512, 1 - (y + h - 3) / 512, (x + w - 3) / 512, 1 - (y + 3) / 512)


_FRONTAGE_UVS = {
    text: _frontage_uv(i % 2 * 256, i // 2 * 48, 256, 48)
    for i, (text, _) in enumerate(_FRONTAGE_SIGNS)
}
_FRONTAGE_UVS.update({
    "door": _frontage_uv(0, 384, 128, 128),
    "window": _frontage_uv(128, 384, 128, 128),
    "display": _frontage_uv(256, 384, 128, 128),
    "books": _frontage_uv(384, 384, 128, 128),
    "metal": _frontage_uv(0, 384, 12, 128),
})


def _write_frontage_material(folder: Path, level_id: str, generate_textures: bool) -> int:
    """One small shared atlas; light only lettering, lamps and interiors, never the entire slab."""
    from ivanovo2beam.roads._raster import Image, ImageDraw

    root = f"/levels/{level_id}/art/shapes/urban/frontages"
    key = _FRONTAGE_MAT
    base_name, light_name = f"t_{key}_b.color.png", f"t_{key}_e.color.png"
    stage = {
        "baseColorMap": f"{root}/{base_name}", "roughnessFactor": 0.39,
        "emissiveMap": f"{root}/{light_name}", "emissiveFactor": [0.48, 0.40, 0.31],
    }
    material = {
        "name": key, "mapTo": key, "class": "Material", "version": 1.5,
        "persistentId": str(uuid.uuid5(_URBAN_MATERIAL_NS, key)),
        "groundType": "METAL", "annotation": "URBAN", "Stages": [stage, {}, {}, {}],
        "materialTag0": "beamng", "materialTag1": "urban", "translucentBlendOp": "None",
    }
    data = json.dumps({key: material}, indent=2, ensure_ascii=False).encode("utf-8")
    (folder / "main.materials.json").write_bytes(data)
    if not generate_textures:
        return len(data)

    metal, ivory = (47, 53, 58), (252, 240, 209)
    img = Image.new("RGB", (512, 512), metal)
    dr = ImageDraw.Draw(img)
    for i, (text, colour) in enumerate(_FRONTAGE_SIGNS):
        x, y = i % 2 * 256, i // 2 * 48
        dr.rectangle((x, y, x + 255, y + 47), fill=colour)
        f = _load_urban_cyrillic_font(36)
        bb = dr.textbbox((0, 0), text, font=f)
        if bb[2] - bb[0] > 232:
            f = _load_urban_cyrillic_font(int(36 * 232 / (bb[2] - bb[0])))
            bb = dr.textbbox((0, 0), text, font=f)
        dr.text((x + 128 - (bb[2] + bb[0]) / 2, y + 24 - (bb[3] + bb[1]) / 2), text, font=f, fill=ivory)
        dr.line(((x + 6, y + 42), (x + 249, y + 42)), fill=(202, 172, 115), width=1)

    # Transoms, warm ceiling strips, shelving, door pull bars and an entrance card.
    rng = _seeded_rng("street_shop_windows")
    for bay in range(4):
        x = bay * 128
        for y in range(393, 502):
            k = (502 - y) / 109
            glass = (int(32 + k * 65), int(46 + k * 72), int(54 + k * 80))
            dr.line(((x + 12, y), (x + 118, y)), fill=glass)
        for u in (23, 80):
            dr.rectangle((x + u, 417, x + u + 25, 419), fill=ivory)
        if bay >= 2:
            for shelf in (464, 485):
                for u in range(15, 111, 6):
                    h = int(rng.integers(6, 14)) if bay == 2 else int(rng.integers(12, 19))
                    colour = ((172, 90, 62), (161, 133, 82), (108, 139, 128), (184, 171, 144))[int(rng.integers(4))]
                    dr.rectangle((x + u, shelf - h, x + u + 4, shelf), fill=colour)
                dr.rectangle((x + 12, shelf, x + 118, shelf + 3), fill=(109, 94, 77))
        dr.line(((x + 26, 396), (x + 62, 493)), fill=(109, 132, 145), width=3)
        dr.rectangle((x + 10, 410, x + 119, 413), fill=metal)
        dr.rectangle((x + 62, 393, x + 66, 502), fill=metal)
        if bay == 0:
            for u in (55, 72):
                dr.rectangle((x + u, 446, x + u + 2, 469), fill=(211, 210, 192))
            dr.rectangle((x + 19, 431, x + 49, 446), fill=(213, 216, 207))
            dr.text((x + 21, 432), "ВХОД", font=_load_urban_cyrillic_font(9), fill=metal)
            dr.rectangle((x + 10, 488, x + 118, 501), fill=(94, 101, 100))

    base = np.asarray(img, dtype=np.uint8)
    light = np.zeros_like(base)
    lit = base[..., 0] > 228
    light[lit] = base[lit]
    light[446:488, 268:500] = base[446:488, 268:500] // 2
    total = len(data)
    for name, pixels in ((base_name, base), (light_name, light)):
        total += (folder / name).write_bytes(_encode_png(pixels))
    return total


def _emit_frontage(
    builders: _ChunkBuilders, x: float, y: float, tx: float, ty: float, half: float,
    label: str, ground_z: Callable[[float, float], float], *, compact: bool,
) -> bool:
    """Glazed entrance bay with a grounded plinth, dark metal returns and projecting sign hood."""
    nx, ny = ty, -tx
    # Short shop walls already have a central porch; enclose it rather than crossing its side piers.
    depth = 1.12 if compact else 0.64
    zs = [ground_z(x + s * tx + depth * nx, y + s * ty + depth * ny) for s in (-half, 0.0, half)]
    zs.extend(ground_z(x + s * tx, y + s * ty) for s in (-half, 0.0, half))
    if max(zs) - min(zs) > 0.50:
        return False
    key = builders.key_for(x, y)
    ox, oy = builders.offset_for(key)
    target = builders.get(key)[0]
    x, y = x - ox, y - oy
    z = zs[1] + 0.15

    def casing(w: float, d: float, bottom: float, top: float) -> None:
        _append_oriented_box(
            target, cx=x + nx * d * 0.5, cy=y + ny * d * 0.5, tx=tx, ty=ty,
            hl=w, hw=d * 0.5, z0=bottom, z1=top, material=_FRONTAGE_MAT,
            uv_rect=_FRONTAGE_UVS["metal"], include_bottom=bottom > z,
        )

    def panel(left: float, right: float, d: float, bottom: float, top: float, region: str) -> None:
        u0, v0, u1, v1 = _FRONTAGE_UVS[region]
        lx, ly = x + d * nx + left * tx, y + d * ny + left * ty
        rx, ry = x + d * nx + right * tx, y + d * ny + right * ty
        target.add_quad(
            (lx, ly, bottom), (rx, ry, bottom), (rx, ry, top), (lx, ly, top),
            uvs=((u0, v0), (u1, v0), (u1, v1), (u0, v1)), material=_FRONTAGE_MAT,
        )

    casing(half, depth, min(zs) - 0.22, z + 2.98)
    casing(half + 0.06, depth + 0.27, z + 2.22, z + 2.31)
    casing(1.0, depth + 0.32, min(zs) - 0.18, z + 0.015)
    panel(-0.88, 0.88, depth + 0.025, z, z + 2.22, "door")
    display = "window" if label in _PROSPEKT_ENTRANCES.values() else "display"
    if label in {"БИБЛИОТЕКА", "КНИГИ"}:
        display = "books"
    panel(-half + 0.06, -0.91, depth + 0.04, z + 0.25, z + 2.22, display)
    panel(0.91, half - 0.06, depth + 0.04, z + 0.25, z + 2.22, display)
    sign_half = min(half - 0.14, 1.52 + len(label) * 0.075)
    panel(-sign_half, sign_half, depth + 0.035, z + 2.32, z + 2.94, label)
    return True


def _frontage_label(fp: BuildingFootprint) -> str | None:
    if fp.part or fp.min_height_m > 0.0 or fp.height_m < 3.4 or fp.area_m2 < 40:
        return None
    if fp.osm_id in _PROSPEKT_ENTRANCES:
        return _PROSPEKT_ENTRANCES[fp.osm_id]
    if fp.klass in {"church", "school", "hospital", "industrial", "garage", "shed"} or fp.osm_id == 88559633:
        return None
    if fp.amenity:
        return _SHOP_LABELS.get(fp.amenity)
    if fp.shop in {"no", "vacant", "car", "car_repair", "gas", "fuel"}:
        return None
    if fp.shop or (fp.building_tag == "retail" and "нефть" not in fp.name.lower()):
        return _SHOP_LABELS.get(fp.shop, "МАГАЗИН")
    return None


def _dress_street_frontages(
    builders: _ChunkBuilders,
    buildings: Sequence[BuildingFootprint],
    streets: list[tuple[LineString, float, str]],
    building_tree: STRtree | None,
    blockers: Sequence[STRtree | None],
    excluded: set[int],
    bounds: tuple[float, float, float, float] | None,
    ground_z: Callable[[float, float], float],
) -> int:
    if not streets or not buildings:
        return 0
    candidates = [
        (fp, label) for fp in buildings
        if fp.osm_id not in excluded and (label := _frontage_label(fp))
    ]
    if not candidates:
        return 0
    candidates.sort(key=lambda pair: (
        pair[0].osm_id not in _PROSPEKT_ENTRANCES,
        pair[0].tags.get("addr:street") not in {"Шереметевский проспект", "проспект Ленина", "улица 10 Августа", "Васильевская улица"},
        pair[1] == "МАГАЗИН", pair[0].osm_id,
    ))
    road_tree = STRtree([line for line, _, _ in streets])
    count = 0
    for fp, label in candidates:
        if count >= 96:
            break
        # The building exporter drops footprints that cross the terrain edge.
        if bounds and not all(_in_bounds(x, y, bounds, margin=0.0) for x, y in fp.ring):
            continue
        poly = Polygon(fp.ring, fp.holes)
        if not poly.is_valid:
            continue
        indices = road_tree.query(poly, predicate="dwithin", distance=36.0)
        if not len(indices):
            continue
        # Keep the tangent screen-right as seen from outside, even on reversed OSM rings.
        points = fp.ring if poly.exterior.is_ccw else fp.ring[::-1]
        bays = []
        for a, b in zip(points[:-1], points[1:], strict=True):
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy)
            if length < 7.0:
                continue
            tx, ty = dx / length, dy / length
            compact = length < 18.0
            half = min(3.65, (length - 1.5) * 0.5) if compact else min(3.65, length * 0.15)
            for ratio in ((0.5,) if compact else (0.28, 0.72)):
                x, y = a[0] + tx * length * ratio, a[1] + ty * length * ratio
                mid = Point(x, y)
                for idx in indices:
                    line, road_half, name = streets[int(idx)]
                    near = line.interpolate(line.project(mid))
                    dx, dy = near.x - x, near.y - y
                    dist = math.hypot(dx, dy)
                    gap = dist - road_half
                    if not (2.9 <= gap <= 26.0) or dx * ty - dy * tx < 0.86 * dist:
                        continue
                    preferred = bool(name) and name == fp.tags.get("addr:street")
                    score = (not preferred, gap - min(length, 28.0) * 0.22, x, y)
                    bays.append((score, x, y, tx, ty, half, compact, near))
        for _, x, y, tx, ty, half, compact, near in sorted(bays, key=lambda bay: bay[0]):
            footprint = _oriented_rect_poly(x + 0.86 * ty, y - 0.86 * tx, tx, ty, half + 0.22, 0.84)
            if any(tree is not None and len(tree.query(footprint, predicate="intersects")) for tree in blockers):
                continue
            if building_tree is not None:
                sight = LineString([(x + ty * 0.05, y - tx * 0.05), (near.x, near.y)])
                if len(building_tree.query(footprint, predicate="intersects")) or len(building_tree.query(sight, predicate="intersects")):
                    continue
            if _emit_frontage(builders, x, y, tx, ty, half, label, ground_z, compact=compact):
                count += 1
                break
    return count


def export_street_frontages(
    buildings: Sequence[BuildingFootprint], roads: Sequence[Any], *, terrain_build: Any,
    level_id: str, level_dir: Path, terrain_bounds: tuple[float, float, float, float] | None = None,
    local_overrides: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Refresh only entrance meshes in an existing level without rebuilding roads and courtyards."""
    folder = Path(level_dir) / "art" / "shapes" / "urban" / "frontages"
    if folder.exists():
        shutil.rmtree(folder)
    overrides = local_overrides or {}
    excluded = {int(x) for x in (overrides.get("excluded_building_ids") or overrides.get("suppressed_osm_ids") or ())}
    if terrain_bounds is None and hasattr(terrain_build, "elevations"):
        h, w = terrain_build.elevations.shape[:2]
        ox, oy, cell = terrain_build.origin_x, terrain_build.origin_y, terrain_build.cell_size_m
        terrain_bounds = (ox + 2.0, oy + 2.0, ox + (w - 1) * cell - 2.0, oy + (h - 1) * cell - 2.0)
    builders = _ChunkBuilders(DEFAULT_CHUNK_SIZE_M)
    streets = []
    blockers = []
    for road in roads:
        if not road.drivable or road.tunnel or len(road.points) < 2:
            continue
        line = LineString(road.points)
        half = road.width_m * 0.5
        blockers.append(line.buffer(half + 0.35))
        if not road.bridge and road.highway in _FRONTAGE_ROADS:
            streets.append((line, half, road.name))
    count = _dress_street_frontages(
        builders, buildings, streets, STRtree([Polygon(fp.ring, fp.holes) for fp in buildings]),
        (STRtree(blockers),), excluded, terrain_bounds, _make_ground_sampler(None, terrain_build),
    )
    objects = []
    if count:
        folder.mkdir(parents=True, exist_ok=True)
        _write_frontage_material(folder, level_id, True)
        for key, (builder, _, _) in sorted(builders.chunks.items()):
            name = f"street_frontage_{key[0]}_{key[1]}"
            mesh = builder.build()
            write_dae(
                folder / f"{name}.dae", mesh, name=f"{level_id}_{name}", materials=[_FRONTAGE_MAT],
                lod_meshes=[(DEFAULT_LOD_THRESHOLDS[0], mesh)], nulldetail_px=DEFAULT_NULLDETAIL_PX,
            )
            objects.append({
                "name": name, "class": "TSStatic", "persistentId": stable_uuid(level_id, "street_frontage", name),
                "__parent": "urban_dressing", "position": [*builders.offset_for(key), 0.0],
                "shapeName": f"/levels/{level_id}/art/shapes/urban/frontages/{name}.dae",
                "scale": [1.0, 1.0, 1.0], "collisionType": "None", "decalType": "None",
                "meshCulling": True, "useInstanceRenderData": True,
            })
    return objects, count


_FRONTAGE_ROADS = frozenset({"trunk", "primary", "secondary", "tertiary", "residential", "unclassified"})


def _emit_ground_stripe(
    builders: _ChunkBuilders,
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    width_m: float,
    ground_z: Callable[[float, float], float],
    lift_m: float = 0.105,
) -> None:
    """Emit a crisp flat white thermoplastic marking stripe hugging sloped local ground."""
    dx, dy = x1 - x0, y1 - y0
    slen = math.hypot(dx, dy)
    if slen < 0.25:
        return
    nx, ny = (-dy / slen) * (0.5 * width_m), (dx / slen) * (0.5 * width_m)
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    ckey = builders.key_for(mx, my)
    ox, oy = builders.offset_for(ckey)
    lod0, _, _ = builders.get(ckey)

    n_seg = max(1, math.ceil(slen / 1.8))
    u0, v0, u1, v1 = _urban_atlas_uv("white_stripe")
    uv_s = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
    for k in range(n_seg):
        t0, t1 = k / n_seg, (k + 1) / n_seg
        ax, ay = x0 + dx * t0, y0 + dy * t0
        bx, by = x0 + dx * t1, y0 + dy * t1
        gza = ground_z(ax, ay) + lift_m
        gzb = ground_z(bx, by) + lift_m
        p0 = (ax - nx - ox, ay - ny - oy, gza)
        p1 = (bx - nx - ox, by - ny - oy, gzb)
        p2 = (bx + nx - ox, by + ny - oy, gzb)
        p3 = (ax + nx - ox, ay + ny - oy, gza)
        lod0.add_quad(p0, p1, p2, p3, uvs=uv_s, material="urb_ped_guardrail")


def _emit_parking_bay(
    builders: _ChunkBuilders,
    *,
    pcx: float,
    pcy: float,
    etx: float,
    ety: float,
    enx: float,
    eny: float,
    p_bay: Polygon,
    ground_z: Callable[[float, float], float],
    stats: UrbanDressingStats,
) -> bool:
    """Emit a 5.0 x 10.0 m courtyard parking bay with asphalt pad, low curb & crisp white stall lines."""
    if not _emit_polygon_apron(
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
        return False

    # Low concrete curb around the 3 closed inner/end edges of the parking pocket
    c_pts = [
        (pcx - 5.0 * etx - 2.5 * enx, pcy - 5.0 * ety - 2.5 * eny),
        (pcx - 5.0 * etx + 2.5 * enx, pcy - 5.0 * ety + 2.5 * eny),
        (pcx + 5.0 * etx + 2.5 * enx, pcy + 5.0 * ety + 2.5 * eny),
        (pcx + 5.0 * etx - 2.5 * enx, pcy + 5.0 * ety - 2.5 * eny),
    ]
    _emit_low_curb_line(builders, LineString(c_pts), ground_z, half_width_m=0.075, height_m=0.10, include_lod1=False)

    # Crisp white thermoplastic parking stall lines (4 perpendicular stalls x 2.5 m wide x 4.4 m deep)
    for s_off in (-4.82, -2.41, 0.0, 2.41, 4.82):
        sx0 = pcx + s_off * etx - 2.15 * enx
        sy0 = pcy + s_off * ety - 2.15 * eny
        sx1 = pcx + s_off * etx + 2.25 * enx
        sy1 = pcy + s_off * ety + 2.25 * eny
        _emit_ground_stripe(builders, x0=sx0, y0=sy0, x1=sx1, y1=sy1, width_m=0.12, ground_z=ground_z, lift_m=0.105)
        stats.parking_stall_lines += 1
    return True


def _emit_waste_enclosure(
    builders: _ChunkBuilders,
    *,
    x: float,
    y: float,
    tx: float,
    ty: float,
    ground_z: Callable[[float, float], float],
) -> None:
    """Emit a neat 3-sided Russian courtyard waste enclosure (контейнерная площадка, LOD0 only)."""
    ckey = builders.key_for(x, y)
    ox, oy = builders.offset_for(ckey)
    lod0, _, _ = builders.get(ckey)
    gz = ground_z(x, y)
    lx, ly = x - ox, y - oy
    nx, ny = -ty, tx
    wm_uv = _urban_atlas_uv("waste_metal")
    st_uv = _urban_atlas_uv("steel")

    # Compact concrete pad
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz - 0.16, z1=gz + 0.07, hl=1.45, hw=0.85, tx=tx, ty=ty, material="urb_curb_concrete", uv_rect=(0.0, 0.0, 1.5, 1.0))
    # Rear & 2 side corrugated green municipal enclosure walls (open on -nx access front)
    _append_oriented_box(lod0, cx=lx + 0.80 * nx, cy=ly + 0.80 * ny, z0=gz + 0.05, z1=gz + 1.42, hl=1.42, hw=0.03, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=wm_uv)
    for s_off in (-1.40, 1.40):
        _append_oriented_box(lod0, cx=lx + s_off * tx, cy=ly + s_off * ty, z0=gz + 0.05, z1=gz + 1.42, hl=0.03, hw=0.82, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=wm_uv)
    # 2 compact dark municipal waste containers with green lids inside enclosure
    lid_uv = _courtyard_atlas_uv("bin_lid_green")
    for b_off in (-0.58, 0.58):
        _append_oriented_box(lod0, cx=lx + b_off * tx + 0.15 * nx, cy=ly + b_off * ty + 0.15 * ny, z0=gz + 0.07, z1=gz + 1.00, hl=0.40, hw=0.36, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=st_uv)
        _append_oriented_box(lod0, cx=lx + b_off * tx + 0.15 * nx, cy=ly + b_off * ty + 0.15 * ny, z0=gz + 1.00, z1=gz + 1.12, hl=0.42, hw=0.38, tx=tx, ty=ty, material="urb_courtyard_atlas", uv_rect=lid_uv)


def _emit_courtyard_lamp_post(
    builders: _ChunkBuilders,
    *,
    x: float,
    y: float,
    ground_z: Callable[[float, float], float],
) -> None:
    """Emit a physical 3D Russian courtyard lamp post (dark green steel pole + frosted lantern globe)."""
    ckey = builders.key_for(x, y)
    ox, oy = builders.offset_for(ckey)
    lod0, lod1, col = builders.get(ckey)
    gz = ground_z(x, y)
    lx, ly = x - ox, y - oy
    pole_uv = _courtyard_atlas_uv("lamp_pole")
    globe_uv = _courtyard_atlas_uv("lamp_globe")

    # Stepped concrete plinth + tapered steel shaft + frosted luminaire cap
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz - 0.18, z1=gz + 0.24, hl=0.14, hw=0.14, tx=1.0, ty=0.0, material="urb_curb_concrete", uv_rect=(0.0, 0.0, 1.0, 1.0))
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz + 0.24, z1=gz + 3.65, hl=0.055, hw=0.055, tx=1.0, ty=0.0, material="urb_courtyard_atlas", uv_rect=pole_uv)
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz + 3.65, z1=gz + 4.02, hl=0.18, hw=0.18, tx=1.0, ty=0.0, material="urb_courtyard_atlas", uv_rect=globe_uv, include_bottom=True)
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz + 4.02, z1=gz + 4.14, hl=0.25, hw=0.25, tx=1.0, ty=0.0, material="urb_courtyard_atlas", uv_rect=pole_uv)
    # Lightweight LOD1 (reuse urb_curb_concrete to stay <= 10 batches/chunk) & Colmesh
    _append_oriented_box(lod1, cx=lx, cy=ly, z0=gz - 0.15, z1=gz + 3.95, hl=0.08, hw=0.08, tx=1.0, ty=0.0, material="urb_curb_concrete", uv_rect=(0.0, 0.0, 1.0, 1.0))
    _append_oriented_box(col, cx=lx, cy=ly, z0=gz - 0.15, z1=gz + 3.95, hl=0.08, hw=0.08, tx=1.0, ty=0.0, material="colmesh")


def _emit_citylight_frame(
    builders: _ChunkBuilders,
    *,
    x: float,
    y: float,
    tx: float,
    ty: float,
    ground_z: Callable[[float, float], float],
    variant: int = 0,
) -> None:
    """Emit a rare arterial Russian city-format backlit poster frame (2.32 m tall, LOD0 only, no Colmesh)."""
    ckey = builders.key_for(x, y)
    ox, oy = builders.offset_for(ckey)
    lod0, _, _ = builders.get(ckey)
    gz = ground_z(x, y)
    lx, ly = x - ox, y - oy
    nx, ny = -ty, tx
    st_uv = _urban_atlas_uv("steel")
    poster_uv = _urban_atlas_uv("citylight_a" if (variant % 2 == 0) else "citylight_b")

    # Compact steel pedestal & outer frame housing (total height 2.32 m <= 2.60 m)
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz - 0.18, z1=gz + 0.52, hl=0.22, hw=0.12, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=st_uv)
    _append_oriented_box(lod0, cx=lx, cy=ly, z0=gz + 0.52, z1=gz + 2.32, hl=0.64, hw=0.10, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=st_uv)
    # Crisp double-sided backlit civic poster faces
    for side_s in (-0.11, 0.11):
        _append_double_sided_panel(
            lod0,
            cx=lx + side_s * nx,
            cy=ly + side_s * ny,
            z0=gz + 0.60,
            z1=gz + 2.24,
            hl=0.56,
            tx=tx,
            ty=ty,
            material="urb_ped_guardrail",
            uv_rect=poster_uv,
        )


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
    u0, v0, u1, v1 = _urban_atlas_uv("steel") if material == "urb_ped_guardrail" else (0.0, 0.0, 1.0, 0.25)
    uv = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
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
    u0, v0, u1, v1 = _urban_atlas_uv("steel") if material == "urb_ped_guardrail" else (0.0, 0.0, 1.0, 0.25)
    uv = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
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
    wood_uv = _urban_atlas_uv("wood")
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
    sites = extract_fuel_station_sites(
        osm_data,
        projection,
        excluded_ids=excluded_ids,
        extra_stations=extra_stations,
    )
    return [(s.osm_id, s.x, s.y, s.footprint_poly) for s in sites]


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
    pts = _resample_polyline(np.asarray(line.coords, dtype=np.float64), max_step_m=2.0)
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
    osm_id: int = 0,
    site: FuelStationSite | None = None,
    buildings_raw: Sequence[Any] = (),
) -> bool:
    """Emit a vivid non-branded Russian АЗС (4 palettes, Cyrillic price totem, lit soffit, bollards, bay stripes, clean driveways)."""
    nx, ny = -ty, tx
    away_sign = 1.0
    if nearest_road_pt is not None:
        rx0, ry0 = nearest_road_pt
        if ((cx - rx0) * nx + (cy - ry0) * ny) < 0.0:
            away_sign = -1.0
    ax_nx, ax_ny = nx * away_sign, ny * away_sign

    island_offsets = site.island_offsets_m if site is not None else (-2.1, 2.1)
    canopy_hl = site.canopy_half_len_m if site is not None else 5.4
    canopy_hw = site.canopy_half_wid_m if site is not None else 3.0

    # Guarantee canopy columns & dispenser islands stay strictly outside carriageways/junctions/bridges
    if blocker_tree is not None and blockers:
        canopy_clear = False
        for _step in range(4):
            canopy_core = _oriented_rect_poly(cx, cy, tx, ty, hl=max(4.1, canopy_hl - 1.3), hw=2.5)
            if not any(blockers[int(bi)].intersects(canopy_core) for bi in blocker_tree.query(canopy_core)):
                canopy_clear = True
                break
            cx += ax_nx * 2.0
            cy += ax_ny * 2.0
        if not canopy_clear:
            return False

    palette_idx = abs(int(osm_id) if osm_id else round(cx * 13.0 + cy * 7.0)) % len(_AZS_PALETTES)
    _, _, _, bollard_key = _AZS_PALETTES[palette_idx]
    band_uv = _urban_atlas_uv(f"azs_band_{palette_idx}")
    totem_uv = _urban_atlas_uv(f"azs_totem_{palette_idx}")
    soffit_uv = _urban_atlas_uv("azs_soffit")
    bollard_uv = _urban_atlas_uv(bollard_key)
    steel_uv = _urban_atlas_uv("steel")
    glass_uv = _urban_atlas_uv("glass")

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
        blocker_margin_m=0.22,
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

    forecourt_union = unary_union(forecourt_parts)

    # Concrete fueling pad directly under the canopy
    inner_pad = _clip_apron_against(
        _oriented_rect_poly(cx, cy, tx, ty, hl=6.0, hw=3.4),
        building_tree=building_tree,
        building_geoms=building_geoms,
        blocker_tree=blocker_tree,
        blockers=blockers,
        blocker_margin_m=0.20,
    )
    for part in getattr(inner_pad, "geoms", [inner_pad]):
        if isinstance(part, Polygon) and part.area >= 8.0:
            _emit_polygon_apron(
                builders, part, "urb_sidewalk_paving", ground_z,
                lift_m=0.095, skirt_m=0.24, tile_size_m=2.5, include_lod1=True, stats=stats,
            )

    # Dual splayed entry + exit driveways cleanly trimmed at road curb (NEVER crossing carriageway or z-fighting forecourt!)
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
                building_margin_m=0.12,
                blocker_margin_m=0.14,
            )
            try:
                acc_clean = acc.difference(forecourt_union.buffer(-0.04))
                if not acc_clean.is_empty:
                    acc = acc_clean
            except Exception:
                pass
            for part in getattr(acc, "geoms", [acc]):
                if isinstance(part, Polygon) and part.area >= 3.5:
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

    # Canopy roof, vivid colored fascia band, lit soffit ceiling, 4 columns & 2 fuel dispenser islands
    ckey = builders.key_for(cx, cy)
    ox, oy = builders.offset_for(ckey)
    lod0, lod1, col = builders.get(ckey)
    gz = ground_z(cx, cy)
    lx, ly = cx - ox, cy - oy

    # Structural canopy deck (urb_curb_concrete at z = gz+4.55..5.05) + vivid colored fascia wrap
    _append_oriented_box(
        lod0, cx=lx, cy=ly, z0=gz + 4.55, z1=gz + 5.05, hl=canopy_hl, hw=canopy_hw, tx=tx, ty=ty,
        material="urb_curb_concrete", uv_rect=(0.0, 0.0, canopy_hl, canopy_hw), include_bottom=False,
    )
    _append_oriented_box(
        lod0, cx=lx, cy=ly, z0=gz + 4.58, z1=gz + 5.18, hl=canopy_hl + 0.08, hw=canopy_hw + 0.08, tx=tx, ty=ty,
        material="urb_ped_guardrail", uv_rect=band_uv,
    )
    # Warm illuminated recessed-LED soffit ceiling panel facing downward (-Z) beneath canopy
    sf_hl, sf_hw = canopy_hl - 0.08, canopy_hw - 0.06
    sf_z = gz + 4.54
    s00 = (lx - sf_hl * tx - sf_hw * nx, ly - sf_hl * ty - sf_hw * ny, sf_z)
    s10 = (lx + sf_hl * tx - sf_hw * nx, ly + sf_hl * ty - sf_hw * ny, sf_z)
    s11 = (lx + sf_hl * tx + sf_hw * nx, ly + sf_hl * ty + sf_hw * ny, sf_z)
    s01 = (lx - sf_hl * tx + sf_hw * nx, ly - sf_hl * ty + sf_hw * ny, sf_z)
    su0, sv0, su1, sv1 = soffit_uv
    lod0.add_quad(s01, s11, s10, s00, uvs=((su0, sv0), (su1, sv0), (su1, sv1), (su0, sv1)), material="urb_ped_guardrail")

    _append_oriented_box(
        lod1, cx=lx, cy=ly, z0=gz + 4.60, z1=gz + 5.02, hl=canopy_hl - 0.10, hw=canopy_hw - 0.08, tx=tx, ty=ty,
        material="urb_curb_concrete", uv_rect=(0.0, 0.0, canopy_hl - 0.10, canopy_hw - 0.08), include_bottom=True,
    )

    # 4 structural columns with colored lower bumper sleeves
    col_sx = max(3.6, canopy_hl - 1.8)
    for sx in (-col_sx, col_sx):
        for sy in (-2.1, 2.1):
            px_w = cx + sx * tx + sy * nx
            py_w = cy + sx * ty + sy * ny
            p_gz = ground_z(px_w, py_w)
            _append_oriented_box(
                lod0, cx=px_w - ox, cy=py_w - oy, z0=p_gz - 0.25, z1=gz + 4.55,
                hl=0.18, hw=0.18, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=steel_uv,
            )
            _append_oriented_box(
                lod0, cx=px_w - ox, cy=py_w - oy, z0=p_gz + 0.02, z1=p_gz + 1.22,
                hl=0.20, hw=0.20, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=band_uv,
            )
            _append_oriented_box(
                col, cx=px_w - ox, cy=py_w - oy, z0=p_gz - 0.25, z1=gz + 4.55,
                hl=0.18, hw=0.18, tx=tx, ty=ty, material="colmesh",
            )

    # 2-4 detailed fuel dispenser islands (curb + colored pump housings + display + hoses + bollards)
    for ix_off in island_offsets:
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
        # Pump housing clad in matching AZS brand palette + steel base + dark meter display
        _append_oriented_box(
            lod0, cx=ix_w - ox, cy=iy_w - oy, z0=i_gz + 0.18, z1=i_gz + 0.72,
            hl=0.24, hw=0.46, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=steel_uv,
        )
        _append_oriented_box(
            lod0, cx=ix_w - ox, cy=iy_w - oy, z0=i_gz + 0.72, z1=i_gz + 1.62,
            hl=0.25, hw=0.47, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=band_uv,
        )
        _append_oriented_box(
            lod0, cx=ix_w - ox, cy=iy_w - oy, z0=i_gz + 0.94, z1=i_gz + 1.38,
            hl=0.265, hw=0.34, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=glass_uv,
        )
        # Hose / nozzle holsters on both dispenser sides
        for h_side in (-0.50, 0.50):
            hx_w = ix_w + h_side * nx
            hy_w = iy_w + h_side * ny
            _append_oriented_box(
                lod0, cx=hx_w - ox, cy=hy_w - oy, z0=i_gz + 0.58, z1=i_gz + 1.32,
                hl=0.05, hw=0.05, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=steel_uv,
            )
        _append_oriented_box(
            col, cx=ix_w - ox, cy=iy_w - oy, z0=i_gz + 0.18, z1=i_gz + 1.62,
            hl=0.25, hw=0.47, tx=tx, ty=ty, material="colmesh",
        )
        # Vivid red/yellow protective steel crash bollards at both island ends
        for b_sy in (-1.42, 1.42):
            bx_w = ix_w + b_sy * nx
            by_w = iy_w + b_sy * ny
            _append_oriented_box(
                lod0, cx=bx_w - ox, cy=by_w - oy, z0=i_gz + 0.14, z1=i_gz + 0.96,
                hl=0.085, hw=0.085, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=bollard_uv,
            )
            _append_oriented_box(
                col, cx=bx_w - ox, cy=by_w - oy, z0=i_gz + 0.14, z1=i_gz + 0.96,
                hl=0.085, hw=0.085, tx=tx, ty=ty, material="colmesh",
            )

    # White thermoplastic fueling bay lines flanking the dispenser lanes on the forecourt
    for lane_off in (-5.2, 0.0, 5.2):
        sx0 = cx + lane_off * tx - 2.9 * nx
        sy0 = cy + lane_off * ty - 2.9 * ny
        sx1 = cx + lane_off * tx + 2.9 * nx
        sy1 = cy + lane_off * ty + 2.9 * ny
        if forecourt_union.contains(Point(0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1))):
            _emit_ground_stripe(builders, x0=sx0, y0=sy0, x1=sx1, y1=sy1, width_m=0.14, ground_z=ground_z, lift_m=0.105)

    # Compact operator kiosk (6.5 x 4.5 x 3.2 m + vivid colored fascia trim + glazing) if no exterior OSM shop exists
    kiosk_cx = cx + ax_nx * 8.4
    kiosk_cy = cy + ax_ny * 8.4
    has_osm_bldg_near = bool(site is not None and buildings_raw and site_has_exterior_shop(site, buildings_raw))
    if not has_osm_bldg_near and building_tree is not None and building_geoms:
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
        # Vivid matching AZS palette roof fascia band around kiosk
        _append_oriented_box(
            lod0, cx=klx, cy=kly, z0=k_gz + 2.82, z1=k_gz + 3.28, hl=3.34, hw=2.34, tx=tx, ty=ty,
            material="urb_ped_guardrail", uv_rect=band_uv,
        )
        # Panoramic storefront glazing facing the fueling canopy
        _append_oriented_box(
            lod0, cx=klx - ax_nx * 2.27, cy=kly - ax_ny * 2.27, z0=k_gz + 0.86, z1=k_gz + 2.52,
            hl=2.55, hw=0.04, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=glass_uv,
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
                    lift_m=0.095, skirt_m=0.24, tile_size_m=2.5, include_lod1=False, stats=stats,
                )
        # 2 white forecourt parking stall stripes beside the kiosk walkway
        for pk_s in (-2.5, 0.0, 2.5):
            psx0 = kiosk_cx - ax_nx * 4.4 + pk_s * tx
            psy0 = kiosk_cy - ax_ny * 4.4 + pk_s * ty
            psx1 = kiosk_cx - ax_nx * 6.4 + pk_s * tx
            psy1 = kiosk_cy - ax_ny * 6.4 + pk_s * ty
            if forecourt_union.contains(Point(0.5 * (psx0 + psx1), 0.5 * (psy0 + psy1))):
                _emit_ground_stripe(builders, x0=psx0, y0=psy0, x1=psx1, y1=psy1, width_m=0.12, ground_z=ground_z, lift_m=0.105)

    # Vivid Cyrillic price totem pylon near the road entry (АЗС / АИ-92 54.90 / АИ-95 59.80 / АИ-98 72.50 / ДТ 66.40)
    entry_anchor = road_pts_list[0] if road_pts_list else (cx - ax_nx * 7.0, cy - ax_ny * 7.0)
    for shift_tx in (-3.6, -4.8, 3.6):
        tot_x = entry_anchor[0] + ax_nx * 2.2 + tx * shift_tx
        tot_y = entry_anchor[1] + ax_ny * 2.2 + ty * shift_tx
        tot_poly = _oriented_rect_poly(tot_x, tot_y, tx, ty, hl=0.50, hw=0.35)
        if not _in_bounds(tot_x, tot_y, terrain_bounds, margin=2.0):
            continue
        if building_tree is not None and any(building_geoms[int(i)].buffer(0.3).intersects(tot_poly) for i in building_tree.query(tot_poly.buffer(0.4))):
            continue
        if blocker_tree is not None and any(blockers[int(i)].buffer(0.35).intersects(tot_poly) for i in blocker_tree.query(tot_poly.buffer(0.45))):
            continue
        if any(dp.buffer(0.3).intersects(tot_poly) for dp in drv_polys):
            continue
        t_gz = ground_z(tot_x, tot_y)
        tlx, tly = tot_x - ox, tot_y - oy
        # Concrete plinth + vivid colored totem column reaching z = t_gz + 4.60
        _append_oriented_box(lod0, cx=tlx, cy=tly, z0=t_gz - 0.20, z1=t_gz + 0.35, hl=0.42, hw=0.26, tx=tx, ty=ty, material="urb_curb_concrete")
        _append_oriented_box(lod0, cx=tlx, cy=tly, z0=t_gz + 0.35, z1=t_gz + 4.60, hl=0.18, hw=0.52, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=band_uv)
        # Double-sided crisp Cyrillic price display boards facing approaching drivers along the road (+/- tx)
        for face_off in (-0.195, 0.195):
            _append_double_sided_panel(
                lod0,
                cx=tlx + face_off * tx,
                cy=tly + face_off * ty,
                z0=t_gz + 1.35,
                z1=t_gz + 4.45,
                hl=0.48,
                tx=ax_nx,
                ty=ax_ny,
                material="urb_ped_guardrail",
                uv_rect=totem_uv,
            )
        _append_oriented_box(lod1, cx=tlx, cy=tly, z0=t_gz - 0.20, z1=t_gz + 4.60, hl=0.20, hw=0.52, tx=tx, ty=ty, material="urb_curb_concrete")
        _append_oriented_box(col, cx=tlx, cy=tly, z0=t_gz - 0.20, z1=t_gz + 4.60, hl=0.20, hw=0.52, tx=tx, ty=ty, material="colmesh")
        break

    return True


def _polygon_relief_m(
    poly: Polygon,
    ground_z: Callable[[float, float], float],
) -> float:
    """Return vertical terrain relief (max_z - min_z) across a polygon's perimeter and interior."""
    coords = list(poly.exterior.coords)[:-1]
    if len(coords) > 24:
        step = max(1, len(coords) // 24)
        sample_pts = coords[::step]
    else:
        sample_pts = coords
    zs = [float(ground_z(float(px), float(py))) for px, py in sample_pts]
    rep = poly.representative_point()
    zs.append(float(ground_z(float(rep.x), float(rep.y))))
    if not zs:
        return 0.0
    return max(zs) - min(zs)


def _is_valid_epdm_pad_polygon(
    poly: Polygon,
    ground_z: Callable[[float, float], float],
    *,
    max_area_m2: float = 1800.0,
    max_dim_m: float = 60.0,
    max_aspect_ratio: float = 3.5,
    max_relief_m: float = 1.8,
    compact_max_area_m2: float = 420.0,
    compact_max_dim_m: float = 30.0,
    compact_max_relief_m: float = 3.5,
) -> bool:
    """Return True only when a polygon is a compact, reasonably flat courtyard pad (not a riverbank strip).

    Compact residential playgrounds (``area <= 420 m²``, ``max_dim <= 30 m``,
    ``aspect <= 3.5``) are allowed up to ``3.5 m`` terrain relief so sloped
    courtyards keep their play pads (grounded by a dynamically scaled concrete
    perimeter skirt), while oversized/elongated polygons keep the strict
    ``1.8 m`` limit so riverbank strips remain rejected.
    """
    if poly is None or poly.is_empty:
        return False
    area_m2 = float(poly.area)
    if area_m2 <= 0.0 or area_m2 > max_area_m2:
        return False
    minx, miny, maxx, maxy = poly.bounds
    try:
        mrr = poly.minimum_rotated_rectangle
        mcoords = list(mrr.exterior.coords)[:-1]
        if len(mcoords) == 4:
            e0 = math.hypot(mcoords[1][0] - mcoords[0][0], mcoords[1][1] - mcoords[0][1])
            e1 = math.hypot(mcoords[2][0] - mcoords[1][0], mcoords[2][1] - mcoords[1][1])
            max_dim = max(e0, e1)
            min_dim = min(e0, e1)
        else:
            max_dim = max(maxx - minx, maxy - miny)
            min_dim = min(maxx - minx, maxy - miny)
    except Exception:
        max_dim = max(maxx - minx, maxy - miny)
        min_dim = min(maxx - minx, maxy - miny)
    if max_dim > max_dim_m:
        return False
    if min_dim <= 1e-3 or (max_dim / min_dim) > max_aspect_ratio:
        return False
    is_compact = (area_m2 <= compact_max_area_m2) and (max_dim <= compact_max_dim_m)
    effective_max_relief = max(max_relief_m, compact_max_relief_m) if is_compact else max_relief_m
    if _polygon_relief_m(poly, ground_z) > effective_max_relief:
        return False
    return True


def _emit_slab_perimeter_skirt(
    target: MeshBuilder,
    *,
    cx: float,
    cy: float,
    z_top: float,
    skirt_depth_m: float = 0.65,
    hl: float,
    hw: float,
    tx: float,
    ty: float,
    material: str = "urb_curb_concrete",
    thickness_m: float = 0.14,
) -> None:
    """Emit a downward concrete perimeter skirt around all 4 edges of an oriented courtyard slab."""
    nx, ny = -ty, tx
    z_bot = z_top - max(0.2, float(skirt_depth_m))
    half_t = 0.5 * max(0.06, float(thickness_m))
    for s_n in (-1.0, 1.0):
        _append_oriented_box(
            target,
            cx=cx + s_n * (hw - half_t) * nx,
            cy=cy + s_n * (hw - half_t) * ny,
            z0=z_bot,
            z1=z_top,
            hl=hl,
            hw=half_t,
            tx=tx,
            ty=ty,
            material=material,
            uv_rect=(0.0, 0.0, max(1.0, hl / 1.5), 1.0),
        )
    for s_t in (-1.0, 1.0):
        _append_oriented_box(
            target,
            cx=cx + s_t * (hl - half_t) * tx,
            cy=cy + s_t * (hl - half_t) * ty,
            z0=z_bot,
            z1=z_top,
            hl=half_t,
            hw=hw,
            tx=tx,
            ty=ty,
            material=material,
            uv_rect=(0.0, 0.0, max(1.0, hw / 1.5), 1.0),
        )


def _emit_courtyard_zone_geometry(
    builders: _ChunkBuilders,
    zone: CourtyardZone,
    ground_z: Callable[[float, float], float],
    *,
    stats: UrbanDressingStats | None = None,
) -> bool:
    """Emit rich 3D geometry for Russian courtyard zones (playgrounds, pitches, parking, dumpsters, flowerbeds, hedges, seating)."""
    poly = zone.polygon
    if poly is None or poly.is_empty or poly.area < 2.0:
        return False
    cx, cy = zone.center_xy
    tx, ty = zone.tangent_xy
    nx, ny = -ty, tx
    ckey = builders.key_for(cx, cy)
    ox, oy = builders.offset_for(ckey)
    lod0, lod1, col = builders.get(ckey)
    lx, ly = cx - ox, cy - oy
    gz = zone.ground_z

    if zone.kind == "playground":
        # Guard against oversized, elongated, or steep riverbank polygons getting giant EPDM pads.
        if not _is_valid_epdm_pad_polygon(poly, ground_z):
            return False
        pad_relief = _polygon_relief_m(poly, ground_z)
        # Compact low-profile curb skirt so sloped yards never show giant raw retaining walls.
        pad_skirt_m = min(0.45, max(0.18, pad_relief * 0.25 + 0.14))
        pad_mat = "urb_courtyard_epdm_red" if (abs(hash(zone.zone_id)) % 2 == 0) else "urb_courtyard_epdm_slate"

        # Subtle flush-draped concrete border pad with compact skirt
        minx_p, miny_p, maxx_p, maxy_p = poly.bounds
        _emit_polygon_apron(
            builders, poly, "urb_curb_concrete", ground_z,
            lift_m=0.032, skirt_m=pad_skirt_m, tile_size_m=2.5, include_lod1=True, stats=stats,
        )
        try:
            mrr = poly.minimum_rotated_rectangle
            mcoords = list(mrr.exterior.coords)[:-1]
            if len(mcoords) == 4:
                e0 = math.hypot(mcoords[1][0] - mcoords[0][0], mcoords[1][1] - mcoords[0][1])
                e1 = math.hypot(mcoords[2][0] - mcoords[1][0], mcoords[2][1] - mcoords[1][1])
                hl_p = max(1.8, 0.5 * max(e0, e1) - 0.16)
                hw_p = max(1.5, 0.5 * min(e0, e1) - 0.16)
            else:
                hl_p = max(1.8, 0.5 * (maxx_p - minx_p) - 0.16)
                hw_p = max(1.5, 0.5 * (maxy_p - miny_p) - 0.16)
        except Exception:
            hl_p, hw_p = 4.6, 3.3
        # Weathered EPDM rubber safety surfacing pad (verified BeamNG PBR)
        _append_oriented_box(
            lod0, cx=lx, cy=ly, z0=gz - 0.02, z1=gz + 0.068, hl=hl_p, hw=hw_p, tx=tx, ty=ty,
            material=pad_mat, uv_rect=(0.0, 0.0, max(1.0, hl_p / 2.0), max(1.0, hw_p / 2.0)),
        )
        _append_oriented_box(
            lod1, cx=lx, cy=ly, z0=gz - 0.02, z1=gz + 0.068, hl=hl_p, hw=hw_p, tx=tx, ty=ty,
            material="urb_sidewalk_paving", uv_rect=(0.0, 0.0, 2.0, 2.0),
        )

        # Low muted Russian yard border fence (dark painted metal posts + rails)
        _emit_low_curb_line(builders, LineString(poly.exterior.coords), ground_z, half_width_m=0.08, height_m=0.11, include_lod1=False)
        corners = list(poly.exterior.coords)[:-1]
        for ci_f, corner in enumerate(corners):
            fx, fy = float(corner[0]), float(corner[1])
            fgz = ground_z(fx, fy)
            _append_oriented_box(
                lod0, cx=fx - ox, cy=fy - oy, z0=fgz, z1=fgz + 0.72,
                hl=0.032, hw=0.032, tx=tx, ty=ty, material="urb_courtyard_metal_dark",
            )
            _append_oriented_box(
                col, cx=fx - ox, cy=fy - oy, z0=fgz, z1=fgz + 0.72,
                hl=0.032, hw=0.032, tx=tx, ty=ty, material="colmesh",
            )
            if ci_f != 0 and len(corners) >= 3:
                nxt_c = corners[(ci_f + 1) % len(corners)]
                ex_c, ey_c = float(nxt_c[0]), float(nxt_c[1])
                d_edge = math.hypot(ex_c - fx, ey_c - fy)
                if d_edge >= 1.0:
                    etx_f, ety_f = (ex_c - fx) / d_edge, (ey_c - fy) / d_edge
                    mx_f, my_f = 0.5 * (fx + ex_c) - ox, 0.5 * (fy + ey_c) - oy
                    mgz = 0.5 * (fgz + ground_z(ex_c, ey_c))
                    for rz in (0.32, 0.62):
                        _append_oriented_box(
                            lod0, cx=mx_f, cy=my_f, z0=mgz + rz, z1=mgz + rz + 0.035,
                            hl=d_edge * 0.49, hw=0.022, tx=etx_f, ty=ety_f,
                            material="urb_courtyard_metal_dark",
                        )

        # 1) Slim tubular painted-metal A-frame double swing set + wooden/dark-rubber seats
        sw_x, sw_y = lx - min(2.4, hl_p * 0.52) * tx, ly - min(2.4, hl_p * 0.52) * ty
        _append_oriented_box(lod0, cx=sw_x, cy=sw_y, z0=gz + 2.24, z1=gz + 2.31, hl=1.56, hw=0.036, tx=tx, ty=ty, material="urb_courtyard_metal_painted")
        for s_off in (-1.46, 1.46):
            for leg_n in (-0.48, 0.48):
                lx_leg = sw_x + s_off * tx + leg_n * nx * 0.65
                ly_leg = sw_y + s_off * ty + leg_n * ny * 0.65
                _append_oriented_box(lod0, cx=lx_leg, cy=ly_leg, z0=gz + 0.06, z1=gz + 2.28, hl=0.03, hw=0.03, tx=tx, ty=ty, material="urb_courtyard_metal_dark")
        for seat_off in (-0.62, 0.62):
            sx_s, sy_s = sw_x + seat_off * tx, sw_y + seat_off * ty
            _append_oriented_box(lod0, cx=sx_s, cy=sy_s, z0=gz + 0.56, z1=gz + 0.61, hl=0.23, hw=0.13, tx=tx, ty=ty, material="urb_courtyard_timber", include_bottom=True)
            for ch_off in (-0.17, 0.17):
                _append_oriented_box(lod0, cx=sx_s + ch_off * tx, cy=sy_s + ch_off * ty, z0=gz + 0.61, z1=gz + 2.26, hl=0.01, hw=0.01, tx=tx, ty=ty, material="urb_courtyard_metal_dark")
        _append_oriented_box(col, cx=sw_x, cy=sw_y, z0=gz + 0.06, z1=gz + 2.31, hl=1.52, hw=0.50, tx=tx, ty=ty, material="colmesh")

        # 2) Wooden 4-sided sandbox frame filled with PBR sand (t_dirt_sandy)
        sb_x = lx + min(2.0, hl_p * 0.45) * tx - min(1.3, hw_p * 0.42) * nx
        sb_y = ly + min(2.0, hl_p * 0.45) * ty - min(1.3, hw_p * 0.42) * ny
        for side_s in (-1.06, 1.06):
            _append_oriented_box(lod0, cx=sb_x + side_s * nx, cy=sb_y + side_s * ny, z0=gz + 0.06, z1=gz + 0.30, hl=1.14, hw=0.09, tx=tx, ty=ty, material="urb_courtyard_timber")
            _append_oriented_box(lod0, cx=sb_x + side_s * tx, cy=sb_y + side_s * ty, z0=gz + 0.06, z1=gz + 0.30, hl=0.09, hw=1.02, tx=tx, ty=ty, material="urb_courtyard_timber")
        _append_oriented_box(lod0, cx=sb_x, cy=sb_y, z0=gz + 0.08, z1=gz + 0.24, hl=1.02, hw=1.02, tx=tx, ty=ty, material="urb_courtyard_sand", uv_rect=(0.0, 0.0, 1.5, 1.5))
        _append_oriented_box(col, cx=sb_x, cy=sb_y, z0=gz + 0.06, z1=gz + 0.30, hl=1.14, hw=1.14, tx=tx, ty=ty, material="colmesh")

        # 3) Slim metal-and-timber climbing tower + pitched gabled canopy + smooth sloped slide ramp
        cl_x = lx + min(1.9, hl_p * 0.42) * tx + min(1.5, hw_p * 0.46) * nx
        cl_y = ly + min(1.9, hl_p * 0.42) * ty + min(1.5, hw_p * 0.46) * ny
        for px_o in (-0.68, 0.68):
            for py_o in (-0.68, 0.68):
                _append_oriented_box(
                    lod0, cx=cl_x + px_o * tx + py_o * nx, cy=cl_y + px_o * ty + py_o * ny,
                    z0=gz + 0.06, z1=gz + 2.68, hl=0.038, hw=0.038, tx=tx, ty=ty,
                    material="urb_courtyard_metal_dark",
                )
        # Wooden platform deck + slim safety railings
        _append_oriented_box(lod0, cx=cl_x, cy=cl_y, z0=gz + 1.24, z1=gz + 1.36, hl=0.74, hw=0.74, tx=tx, ty=ty, material="urb_courtyard_timber", include_bottom=True)
        for ry_off in (-0.70, 0.70):
            _append_oriented_box(lod0, cx=cl_x + ry_off * nx, cy=cl_y + ry_off * ny, z0=gz + 1.36, z1=gz + 1.98, hl=0.72, hw=0.03, tx=tx, ty=ty, material="urb_courtyard_timber")
        # Pitched gable roof (2 sloped metal planes instead of stacked cubes)
        rz_eave = gz + 2.64
        rz_ridge = gz + 3.04
        for side_r in (-1.0, 1.0):
            v0 = (cl_x - 0.86 * tx, cl_y - 0.86 * ty, rz_ridge)
            v1 = (cl_x + 0.86 * tx, cl_y + 0.86 * ty, rz_ridge)
            v2 = (cl_x + 0.86 * tx + side_r * 0.88 * nx, cl_y + 0.86 * ty + side_r * 0.88 * ny, rz_eave)
            v3 = (cl_x - 0.86 * tx + side_r * 0.88 * nx, cl_y - 0.86 * ty + side_r * 0.88 * ny, rz_eave)
            if side_r < 0:
                lod0.add_quad(v3, v2, v1, v0, material="urb_courtyard_metal_painted", uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
                lod0.add_quad(v0, v1, v2, v3, material="urb_courtyard_metal_painted", uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
            else:
                lod0.add_quad(v0, v1, v2, v3, material="urb_courtyard_metal_painted", uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
                lod0.add_quad(v3, v2, v1, v0, material="urb_courtyard_metal_painted", uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
        # Smooth sloped slide ramp descending toward -tx (with raised side rails)
        s_top_x, s_top_y, s_top_z = cl_x - 0.74 * tx, cl_y - 0.74 * ty, gz + 1.24
        s_bot_x, s_bot_y, s_bot_z = cl_x - 2.62 * tx, cl_y - 2.62 * ty, gz + 0.14
        hw_sl = 0.28
        p0 = (s_top_x - hw_sl * nx, s_top_y - hw_sl * ny, s_top_z)
        p1 = (s_top_x + hw_sl * nx, s_top_y + hw_sl * ny, s_top_z)
        p2 = (s_bot_x + hw_sl * nx, s_bot_y + hw_sl * ny, s_bot_z)
        p3 = (s_bot_x - hw_sl * nx, s_bot_y - hw_sl * ny, s_bot_z)
        lod0.add_quad(p0, p1, p2, p3, material="urb_courtyard_metal_painted", uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
        lod0.add_quad(p3, p2, p1, p0, material="urb_courtyard_metal_painted", uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
        for sgn_rail in (-1.0, 1.0):
            r_off = sgn_rail * hw_sl
            r0 = (s_top_x + r_off * nx, s_top_y + r_off * ny, s_top_z)
            r1 = (s_bot_x + r_off * nx, s_bot_y + r_off * ny, s_bot_z)
            r2 = (s_bot_x + r_off * nx, s_bot_y + r_off * ny, s_bot_z + 0.12)
            r3 = (s_top_x + r_off * nx, s_top_y + r_off * ny, s_top_z + 0.12)
            lod0.add_quad(r0, r1, r2, r3, material="urb_courtyard_metal_dark", uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 0.2), (0.0, 0.2)))
            lod0.add_quad(r3, r2, r1, r0, material="urb_courtyard_metal_dark", uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 0.2), (0.0, 0.2)))
        # Access ladder rungs toward +tx
        for rz_l in (0.38, 0.68, 0.98):
            _append_oriented_box(lod0, cx=cl_x + 0.86 * tx, cy=cl_y + 0.86 * ty, z0=gz + rz_l, z1=gz + rz_l + 0.04, hl=0.028, hw=0.30, tx=tx, ty=ty, material="urb_courtyard_metal_dark")
        _append_oriented_box(lod1, cx=cl_x, cy=cl_y, z0=gz + 0.06, z1=gz + 2.95, hl=0.78, hw=0.78, tx=tx, ty=ty, material="urb_curb_concrete", uv_rect=(0.0, 0.0, 1.0, 1.0))
        _append_oriented_box(col, cx=cl_x, cy=cl_y, z0=gz + 0.06, z1=gz + 2.68, hl=0.74, hw=0.74, tx=tx, ty=ty, material="colmesh")

        # 4) Slatted wood-and-iron benches + dark metal yard bin flanking the entry
        _emit_urban_bench(builders, x=cx - nx * min(3.1, hw_p + 0.4), y=cy - ny * min(3.1, hw_p + 0.4), tx=tx, ty=ty, ground_z=ground_z)
        _emit_urban_bench(builders, x=cx + 2.6 * tx - nx * min(3.1, hw_p + 0.4), y=cy + 2.6 * ty - ny * min(3.1, hw_p + 0.4), tx=tx, ty=ty, ground_z=ground_z)
        _emit_trash_bin(builders, x=cx - 1.7 * tx - nx * min(3.1, hw_p + 0.4), y=cy - 1.7 * ty - ny * min(3.1, hw_p + 0.4), tx=tx, ty=ty, ground_z=ground_z)
        if stats is not None:
            stats.playgrounds += 1
            stats.benches += 2
            stats.trash_bins += 1
        return True

    if zone.kind == "pitch":
        if not _is_valid_epdm_pad_polygon(poly, ground_z):
            return False
        pitch_relief = _polygon_relief_m(poly, ground_z)
        pitch_skirt_m = max(0.65, pitch_relief + 0.35)
        _emit_polygon_apron(
            builders, poly, "urb_courtyard_asphalt", ground_z,
            lift_m=0.05, skirt_m=pitch_skirt_m, tile_size_m=4.0, include_lod1=True, stats=stats,
        )
        # Grounded concrete perimeter skirt beneath EPDM court slab
        _emit_slab_perimeter_skirt(
            lod0, cx=lx, cy=ly, z_top=gz + 0.02, skirt_depth_m=pitch_skirt_m,
            hl=8.4, hw=5.0, tx=tx, ty=ty, material="urb_curb_concrete",
        )
        # Green/blue rubberized court inlay inside curb
        _append_oriented_box(
            lod0, cx=lx, cy=ly, z0=gz + 0.02, z1=gz + 0.072, hl=8.4, hw=5.0, tx=tx, ty=ty,
            material="urb_courtyard_atlas", uv_rect=_courtyard_atlas_uv("pad_green"),
        )
        _emit_low_curb_line(builders, LineString(poly.exterior.coords), ground_z, half_width_m=0.08, height_m=0.12, include_lod1=False)
        # Center court & perimeter white marking stripes
        _emit_ground_stripe(
            builders,
            x0=cx - 4.6 * nx, y0=cy - 4.6 * ny,
            x1=cx + 4.6 * nx, y1=cy + 4.6 * ny,
            width_m=0.12, ground_z=ground_z, lift_m=0.082,
        )
        # Mini-football goal frames at both ends of pitch
        for end_s in (-7.6, 7.6):
            gx_p, gy_p = lx + end_s * tx, ly + end_s * ty
            _append_oriented_box(lod0, cx=gx_p, cy=gy_p, z0=gz + 1.85, z1=gz + 1.94, hl=0.05, hw=1.55, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=_urban_atlas_uv("white_stripe"))
            for gp in (-1.50, 1.50):
                _append_oriented_box(lod0, cx=gx_p + gp * nx, cy=gy_p + gp * ny, z0=gz + 0.06, z1=gz + 1.90, hl=0.05, hw=0.05, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=_urban_atlas_uv("white_stripe"))
        # Tall mesh cage corner posts + top rails
        corners_p = list(poly.exterior.coords)[:-1]
        for ci_p, corner in enumerate(corners_p):
            fx, fy = float(corner[0]), float(corner[1])
            fgz = ground_z(fx, fy)
            _append_oriented_box(
                lod0, cx=fx - ox, cy=fy - oy, z0=fgz, z1=fgz + 2.8,
                hl=0.07, hw=0.07, tx=tx, ty=ty, material="urb_ped_guardrail", uv_rect=_urban_atlas_uv("steel"),
            )
            _append_oriented_box(
                col, cx=fx - ox, cy=fy - oy, z0=fgz, z1=fgz + 2.8,
                hl=0.07, hw=0.07, tx=tx, ty=ty, material="colmesh",
            )
            nxt_p = corners_p[(ci_p + 1) % len(corners_p)]
            d_p = math.hypot(float(nxt_p[0]) - fx, float(nxt_p[1]) - fy)
            if d_p >= 1.5:
                ptx, pty = (float(nxt_p[0]) - fx) / d_p, (float(nxt_p[1]) - fy) / d_p
                _append_oriented_box(
                    lod0, cx=0.5 * (fx + float(nxt_p[0])) - ox, cy=0.5 * (fy + float(nxt_p[1])) - oy,
                    z0=fgz + 2.72, z1=fgz + 2.82, hl=d_p * 0.5, hw=0.045, tx=ptx, ty=pty,
                    material="urb_ped_guardrail", uv_rect=_urban_atlas_uv("steel"),
                )
        if stats is not None:
            stats.sports_pitches += 1
        return True

    if zone.kind == "parking":
        _emit_polygon_apron(
            builders, poly, "urb_courtyard_asphalt", ground_z,
            lift_m=0.045, skirt_m=0.26, tile_size_m=4.0, include_lod1=True, stats=stats,
        )
        _emit_low_curb_line(builders, LineString(poly.exterior.coords), ground_z, half_width_m=0.08, height_m=0.11, include_lod1=False)
        # White stall lines aligned to parking spots
        for sp in zone.parking_spots:
            s_nx, s_ny = -sp.ty, sp.tx
            x0 = sp.x + s_nx * (sp.width_m * 0.5) - sp.tx * (sp.length_m * 0.45)
            y0 = sp.y + s_ny * (sp.width_m * 0.5) - sp.ty * (sp.length_m * 0.45)
            x1 = sp.x + s_nx * (sp.width_m * 0.5) + sp.tx * (sp.length_m * 0.45)
            y1 = sp.y + s_ny * (sp.width_m * 0.5) + sp.ty * (sp.length_m * 0.45)
            _emit_ground_stripe(builders, x0=x0, y0=y0, x1=x1, y1=y1, width_m=0.12, ground_z=ground_z, lift_m=0.062)
            if stats is not None:
                stats.parking_stall_lines += 1
        if stats is not None:
            if zone.source == "osm":
                stats.osm_parking_lots += 1
            else:
                stats.parking_bays += 1
        return True

    if zone.kind == "dumpster":
        _emit_waste_enclosure(builders, x=cx, y=cy, tx=tx, ty=ty, ground_z=ground_z)
        if stats is not None:
            stats.waste_enclosures += 1
        return True

    if zone.kind == "flowerbed":
        fl_key = "soil_flowers_a" if (abs(hash(zone.zone_id)) % 2 == 0) else "soil_flowers_b"
        fl_uv = _courtyard_atlas_uv(fl_key)
        hd_uv = _courtyard_atlas_uv("hedge_foliage")
        # Concrete raised planter rim + lush floral planting surface + sculpted shrub mounds inside
        _append_oriented_box(
            lod0, cx=lx, cy=ly, z0=gz - 0.12, z1=gz + 0.30,
            hl=2.2, hw=1.0, tx=tx, ty=ty, material="urb_curb_concrete",
        )
        _append_oriented_box(
            lod0, cx=lx, cy=ly, z0=gz + 0.24, z1=gz + 0.36,
            hl=2.02, hw=0.84, tx=tx, ty=ty, material="urb_courtyard_atlas", uv_rect=fl_uv,
        )
        for m_off in (-1.2, 0.0, 1.2):
            _append_oriented_box(
                lod0, cx=lx + m_off * tx, cy=ly + m_off * ty, z0=gz + 0.34, z1=gz + 0.62,
                hl=0.46, hw=0.44, tx=tx, ty=ty, material="urb_courtyard_atlas", uv_rect=(hd_uv if m_off == 0.0 else fl_uv),
            )
        _append_oriented_box(
            col, cx=lx, cy=ly, z0=gz - 0.12, z1=gz + 0.32,
            hl=2.2, hw=1.0, tx=tx, ty=ty, material="colmesh",
        )
        return True

    if zone.kind == "hedge":
        hd_uv = _courtyard_atlas_uv("hedge_foliage")
        _append_oriented_box(
            lod0, cx=lx, cy=ly, z0=gz - 0.08, z1=gz + 0.12,
            hl=3.0, hw=0.48, tx=tx, ty=ty, material="urb_curb_concrete",
        )
        _append_oriented_box(
            lod0, cx=lx, cy=ly, z0=gz + 0.10, z1=gz + 1.05,
            hl=2.95, hw=0.44, tx=tx, ty=ty, material="urb_courtyard_atlas", uv_rect=hd_uv,
        )
        _append_oriented_box(
            lod1, cx=lx, cy=ly, z0=gz - 0.06, z1=gz + 1.02,
            hl=2.95, hw=0.44, tx=tx, ty=ty, material="urb_curb_concrete", uv_rect=(0.0, 0.0, 1.0, 1.0),
        )
        _append_oriented_box(
            col, cx=lx, cy=ly, z0=gz - 0.06, z1=gz + 1.02,
            hl=2.95, hw=0.44, tx=tx, ty=ty, material="colmesh",
        )
        return True

    if zone.kind == "seating":
        _emit_polygon_apron(
            builders, poly, "urb_sidewalk_paving", ground_z,
            lift_m=0.05, skirt_m=0.22, tile_size_m=2.0, include_lod1=False, stats=stats,
        )
        _emit_low_curb_line(builders, LineString(poly.exterior.coords), ground_z, half_width_m=0.07, height_m=0.10, include_lod1=False)
        _emit_urban_bench(builders, x=cx - 1.1 * tx - 0.45 * nx, y=cy - 1.1 * ty - 0.45 * ny, tx=tx, ty=ty, ground_z=ground_z)
        _emit_urban_bench(builders, x=cx + 1.1 * tx - 0.45 * nx, y=cy + 1.1 * ty - 0.45 * ny, tx=tx, ty=ty, ground_z=ground_z)
        _emit_trash_bin(builders, x=cx, y=cy + 0.72 * ny, tx=tx, ty=ty, ground_z=ground_z)
        if stats is not None:
            stats.benches += 2
            stats.trash_bins += 1
        return True

    return False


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
    water: Sequence[Any] = (),
    railways: Sequence[Any] = (),
    sightlines: Sequence[Any] = (),
    emit_fuel_facilities: bool = True,
    mod_root: Path | None = None,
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
    sw_step_m = 2.5 if cell_size_m <= 1.5 else 10.0
    builders = _ChunkBuilders(chunk_size_m=chunk_size_m)

    # 1. Build spatial keepout/intersection indices
    cw_geoms_by_seg: list[tuple[str, Polygon]] = []
    cw_strict_interior_by_seg: list[tuple[str, Polygon]] = []
    bridge_geoms: list[Polygon] = []
    bridge_portals: list[tuple[float, float]] = []
    junction_geoms: list[Polygon] = []
    crosswalk_geoms: list[Polygon] = []
    driveway_cuts: list[Polygon] = []
    building_geoms: list[Polygon] = []
    paved_road_lines: list[tuple[LineString, float]] = []
    frontage_streets: list[tuple[LineString, float, str]] = []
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
                if seg.highway in _FRONTAGE_ROADS:
                    frontage_streets.append((line, seg.half_width_m, seg.street_name))
                _collect_road_edge_samples(seg.points_xy, seg.half_width_m)
            cw_p = line.buffer(max(0.5, seg.half_width_m + 0.05), cap_style="flat", join_style="mitre")
            if isinstance(cw_p, Polygon) and not cw_p.is_empty:
                cw_geoms_by_seg.append((seg.segment_id, cw_p))
            cw_int = line.buffer(max(0.30, seg.half_width_m - 0.12), cap_style="round", quad_segs=6)
            if isinstance(cw_int, Polygon) and not cw_int.is_empty:
                cw_strict_interior_by_seg.append((seg.segment_id, cw_int))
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
                if getattr(r, "highway", "") in _FRONTAGE_ROADS:
                    frontage_streets.append((line, hw, getattr(r, "name", "")))
                _collect_road_edge_samples(pts_arr, hw)
            cw_p = line.buffer(max(0.5, hw + 0.05), cap_style="flat", join_style="mitre")
            if isinstance(cw_p, Polygon) and not cw_p.is_empty:
                cw_geoms_by_seg.append((sid, cw_p))
            cw_int = line.buffer(max(0.30, hw - 0.12), cap_style="round", quad_segs=6)
            if isinstance(cw_int, Polygon) and not cw_int.is_empty:
                cw_strict_interior_by_seg.append((sid, cw_int))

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
    fuel_sites_raw = extract_fuel_station_sites(
        osm_data,
        projection,
        excluded_ids=excluded_fuel_ids,
        extra_stations=overrides.get("extra_fuel_stations") or (),
        roads=paved_road_lines,
        terrain_bounds=terrain_bounds,
    )
    fuel_stations = [(s.osm_id, s.x, s.y, s.footprint_poly) for s in fuel_sites_raw]
    prepared_fuel_stations: list[
        tuple[int, float, float, float, float, Polygon | None, tuple[float, float] | None, list[tuple[float, float]], FuelStationSite]
    ] = []
    for s_obj in fuel_sites_raw:
        if s_obj.driveway_road_pts:
            for rx_d, ry_d in s_obj.driveway_road_pts:
                driveway_cuts.append(Point(rx_d, ry_d).buffer(2.8))
        elif s_obj.nearest_road_pt is not None:
            driveway_cuts.append(Point(s_obj.nearest_road_pt[0], s_obj.nearest_road_pt[1]).buffer(2.6))
        prepared_fuel_stations.append(
            (
                s_obj.osm_id,
                s_obj.x,
                s_obj.y,
                s_obj.tx,
                s_obj.ty,
                s_obj.footprint_poly,
                s_obj.nearest_road_pt,
                list(s_obj.driveway_road_pts),
                s_obj,
            )
        )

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
    cw_strict_interior_geoms = [p for _, p in cw_strict_interior_by_seg]
    cw_strict_interior_seg_ids = [sid for sid, _ in cw_strict_interior_by_seg]
    cw_strict_interior_tree = STRtree(cw_strict_interior_geoms) if cw_strict_interior_geoms else None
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
                cw_tree=cw_strict_interior_tree,
                all_cw_geoms=cw_strict_interior_geoms,
                cw_seg_ids=cw_strict_interior_seg_ids,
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
                    strict_cw_tree=cw_strict_interior_tree,
                    strict_cw_geoms=cw_strict_interior_geoms,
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
    furniture_grid: dict[tuple[int, int], list[tuple[float, float]]] = {}

    def _register_furniture_pt(fx: float, fy: float) -> None:
        furniture_pts.append((fx, fy))
        furniture_grid.setdefault((math.floor(fx / 16.0), math.floor(fy / 16.0)), []).append((fx, fy))

    def _furniture_clear(fx: float, fy: float, min_sep_m: float = 1.4) -> bool:
        if not _in_bounds(fx, fy, terrain_bounds, margin=2.0):
            return False
        gx_f, gy_f = math.floor(fx / 16.0), math.floor(fy / 16.0)
        r_cells = max(1, int(math.ceil(min_sep_m / 16.0)))
        min_sep2 = min_sep_m * min_sep_m
        for ddx in range(-r_cells, r_cells + 1):
            for ddy in range(-r_cells, r_cells + 1):
                for ox_f, oy_f in furniture_grid.get((gx_f + ddx, gy_f + ddy), ()):
                    if (fx - ox_f) ** 2 + (fy - oy_f) ** 2 < min_sep2:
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
            n_furn_before = len(furniture_pts)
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

            if shelter_emitted:
                for sx_f, sy_f in furniture_pts[n_furn_before:]:
                    furniture_grid.setdefault((math.floor(sx_f / 16.0), math.floor(sy_f / 16.0)), []).append((sx_f, sy_f))
            else:
                tlen = max(1e-6, math.hypot(tx, ty))
                utx, uty = tx / tlen, ty / tlen
                ox_n, oy_n = (-uty, utx) if side == "left" else (uty, -utx)
                bx = cx + ox_n * 0.85 - utx * 1.8
                by = cy + oy_n * 0.85 - uty * 1.8
                if _furniture_clear(bx, by):
                    _emit_urban_bench(builders, x=bx, y=by, tx=utx, ty=uty, ground_z=ground_z)
                    _register_furniture_pt(bx, by)
                    stats.benches += 1
                ux = cx + ox_n * 0.65 + utx * 2.1
                uy = cy + oy_n * 0.65 + uty * 2.1
                if _furniture_clear(ux, uy):
                    _emit_trash_bin(builders, x=ux, y=uy, tx=utx, ty=uty, ground_z=ground_z)
                    _register_furniture_pt(ux, uy)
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
                        if _emit_parking_bay(
                            builders,
                            pcx=pcx,
                            pcy=pcy,
                            etx=etx,
                            ety=ety,
                            enx=enx,
                            eny=eny,
                            p_bay=p_bay,
                            ground_z=ground_z,
                            stats=stats,
                        ):
                            placed_parking_polys.append(p_bay)
                            placed_parking_grid.setdefault((gx_bay, gy_bay), []).append(p_bay)
                            local_courtyard_pts.append((pcx, pcy))
                            stats.parking_bays += 1
                            # Occasional neat courtyard waste enclosure beside parking bay (clear of buildings/roads/sidewalks)
                            if abs(int(fp.osm_id)) % 3 == 0:
                                wx_e = pcx + etx * 7.4
                                wy_e = pcy + ety * 7.4
                                w_poly = _oriented_rect_poly(wx_e, wy_e, etx, ety, hl=1.6, hw=1.0)
                                w_gx, w_gy = math.floor(wx_e / 16.0), math.floor(wy_e / 16.0)
                                w_near_pk = any(
                                    pp.buffer(0.4).intersects(w_poly)
                                    for ddx in (-1, 0, 1)
                                    for ddy in (-1, 0, 1)
                                    for pp in placed_parking_grid.get((w_gx + ddx, w_gy + ddy), ())
                                )
                                if (
                                    _furniture_clear(wx_e, wy_e, min_sep_m=4.0)
                                    and not w_near_pk
                                    and (building_tree is None or not any(building_geoms[int(bi)].buffer(1.2).intersects(w_poly) for bi in building_tree.query(w_poly.buffer(1.3))))
                                    and (apron_blk_tree is None or not any(apron_blockers[int(ai)].buffer(1.2).intersects(w_poly) for ai in apron_blk_tree.query(w_poly.buffer(1.3))))
                                    and (sw_poly_tree is None or not any(sw_poly_list[int(si)].buffer(0.6).intersects(w_poly) for si in sw_poly_tree.query(w_poly.buffer(0.7))))
                                ):
                                    _emit_waste_enclosure(builders, x=wx_e, y=wy_e, tx=etx, ty=ety, ground_z=ground_z)
                                    _register_furniture_pt(wx_e, wy_e)
                                    stats.waste_enclosures += 1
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
                    _register_furniture_pt(fx_c, fy_c)
                    stats.benches += 1
                    ux_c, uy_c = fx_c + ftx * 1.4, fy_c + fty * 1.4
                    if _furniture_clear(ux_c, uy_c, min_sep_m=1.0):
                        _emit_trash_bin(builders, x=ux_c, y=uy_c, tx=ftx, ty=fty, ground_z=ground_z)
                        _register_furniture_pt(ux_c, uy_c)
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
                                            _register_furniture_pt(bx_p, by_p)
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

    # 4c. Vivid Non-Branded Russian АЗС (fuel stations) from real OSM amenity=fuel
    emitted_fuel_sites: list[FuelStationSite] = []
    extra_scene_objects: list[dict[str, Any]] = []
    for f_oid, fx, fy, tx_f, ty_f, f_poly, nearest_r_pt, drv_road_pts, f_site in prepared_fuel_stations:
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
            blocker_tree=apron_blk_tree,
            blockers=apron_blockers,
            terrain_bounds=terrain_bounds,
            stats=stats,
            osm_id=f_oid,
            site=f_site,
            buildings_raw=buildings,
        ):
            stats.fuel_stations += 1
            emitted_fuel_sites.append(f_site)
            azs_night_objs = build_azs_night_objects(level_id, f_site, ground_z, parent=parent)
            extra_scene_objects.extend(azs_night_objs)
            stats.night_lights_emitted += sum(1 for o in azs_night_objs if o.get("class") in ("SpotLight", "PointLight"))

    if emit_fuel_facilities and emitted_fuel_sites:
        fac_result = emit_fuel_station_facilities(
            Path(level_dir),
            level_id,
            emitted_fuel_sites,
            ground_z=ground_z,
            mod_root=mod_root,
        )
        stats.fuel_pump_lanes += fac_result.pump_lane_count
        extra_scene_objects.extend(fac_result.scene_nodes)

    # 4c-bis. Block/Quarter-Level Russian Courtyard System (OSM-FIRST + SpatialKeepoutIndex gap-fill)
    if osm_data is not None or any(getattr(b, "klass", "") == "apartments" or float(getattr(b, "levels", 1.0) or 1.0) >= 2.5 for b in buildings):
        azs_zones = compute_azs_suppression_zones(emitted_fuel_sites) if emitted_fuel_sites else []
        from types import SimpleNamespace

        cy_roads = roads if roads else [
            SimpleNamespace(points=list(ln.coords), width_m=hw * 2.0, drivable=True, bridge=False, tunnel=False)
            for ln, hw in paved_road_lines
        ]
        cy_plan = plan_courtyard_blocks(
            buildings=buildings,
            roads=cy_roads,
            osm_data=osm_data,
            projection=projection,
            azs_sites=[z.forecourt_clear_poly for z in azs_zones],
            water=water,
            railways=railways,
            sidewalks=sw_poly_list,
            sightlines=sightlines,
            ground_z=ground_z,
            terrain_bounds=terrain_bounds,
            level_id=level_id,
            light_parent=parent,
        )
        stats.courtyard_blocks += len(cy_plan.blocks)
        emitted_lamp_pts: list[tuple[float, float]] = []

        def _maybe_emit_lamp_and_walkway(zone_obj: CourtyardZone) -> None:
            for lpx, lpy, _lpz in zone_obj.lamp_positions:
                if any((lpx - ox_l) ** 2 + (lpy - oy_l) ** 2 < 25.0 for ox_l, oy_l in emitted_lamp_pts):
                    continue
                if _furniture_clear(lpx, lpy, min_sep_m=1.2):
                    _emit_courtyard_lamp_post(builders, x=lpx, y=lpy, ground_z=ground_z)
                    _register_furniture_pt(lpx, lpy)
                    emitted_lamp_pts.append((lpx, lpy))
            # Connect interactive courtyard zones to nearest sidewalk/road edge via 1.5 m paved walkway
            if zone_obj.kind in {"playground", "pitch", "seating", "parking", "dumpster"} and zone_obj.polygon is not None:
                tgt_xy: tuple[float, float] | None = None
                if edge_kd_tree is not None and edge_pt_arr is not None:
                    d_w, idx_w = edge_kd_tree.query([zone_obj.center_xy[0], zone_obj.center_xy[1]])
                    if 2.2 <= float(d_w) <= 32.0:
                        tgt_xy = (float(edge_pt_arr[int(idx_w), 0]), float(edge_pt_arr[int(idx_w), 1]))
                elif zone_obj.linked_road_pt is not None:
                    d_w = math.hypot(zone_obj.linked_road_pt[0] - zone_obj.center_xy[0], zone_obj.linked_road_pt[1] - zone_obj.center_xy[1])
                    if 2.2 <= d_w <= 32.0:
                        tgt_xy = zone_obj.linked_road_pt
                if tgt_xy is not None:
                    p_near_z, _ = nearest_points(zone_obj.polygon.exterior, Point(tgt_xy[0], tgt_xy[1]))
                    w_len_z = math.hypot(tgt_xy[0] - float(p_near_z.x), tgt_xy[1] - float(p_near_z.y))
                    if 1.0 <= w_len_z <= 28.0:
                        w_geom: Any = LineString([(float(p_near_z.x), float(p_near_z.y)), tgt_xy]).buffer(
                            0.75, cap_style="flat", join_style="mitre"
                        )
                        w_geom = _clip_apron_against(
                            w_geom,
                            building_tree=building_tree,
                            building_geoms=building_geoms,
                            blocker_tree=apron_blk_tree,
                            blockers=apron_blockers,
                            building_margin_m=0.05,
                            blocker_margin_m=0.05,
                        )
                        for part_w in getattr(w_geom, "geoms", [w_geom]):
                            if isinstance(part_w, Polygon) and part_w.area >= 1.8:
                                if _emit_polygon_apron(
                                    builders, part_w, "urb_sidewalk_paving", ground_z,
                                    lift_m=0.048, skirt_m=0.22, tile_size_m=2.5,
                                    include_lod1=False, stats=stats,
                                ):
                                    stats.entry_walkways += 1
                                    break

        for z_osm in cy_plan.osm_zones:
            _emit_courtyard_zone_geometry(builders, z_osm, ground_z, stats=stats)
            _maybe_emit_lamp_and_walkway(z_osm)
            if z_osm.kind in {"parking", "playground", "pitch"} and z_osm.polygon is not None:
                _record_hardscape(
                    stats,
                    z_osm.polygon.buffer(0.5),
                    "urb_courtyard_asphalt" if z_osm.kind == "parking" else "urb_sidewalk_paving",
                )
        for blk in cy_plan.blocks:
            for z_blk in blk.zones:
                _emit_courtyard_zone_geometry(builders, z_blk, ground_z, stats=stats)
                _maybe_emit_lamp_and_walkway(z_blk)
                if z_blk.kind in {"parking", "playground", "pitch", "dumpster", "seating"} and z_blk.polygon is not None:
                    buf_m = 0.5 if z_blk.kind in {"parking", "playground", "pitch"} else 0.25
                    _record_hardscape(
                        stats,
                        z_blk.polygon.buffer(buf_m),
                        "urb_courtyard_asphalt" if z_blk.kind == "parking" else "urb_sidewalk_paving",
                    )
        stats.parking_spots.extend(sp.as_dict() for sp in cy_plan.parking_spots)
        extra_scene_objects.extend(cy_plan.light_objects)
        stats.night_lights_emitted += len(cy_plan.light_objects)

    # 4c2. Urban avenue/street parallel curbside parking bays -> native BeamNG parking.sites.json
    if roads:
        curb_spots = generate_curbside_parking_spots(
            roads,
            ground_z=ground_z,
            terrain_bounds=terrain_bounds,
            max_spots=160,
        )
        if curb_spots:
            stats.parking_spots.extend(sp.as_dict() for sp in curb_spots)
    if (
        stats.parking_spots
        and shapes_dir.name == "urban"
        and shapes_dir.parent.name == "shapes"
        and shapes_dir.parent.parent.name == "art"
    ):
        export_parking_sites(stats.parking_spots, shapes_dir.parents[2])

    # 4d. Rare Arterial Advertising City-Light Frames (>= 140 m spacing, strictly clear of sidewalks & sightlines)
    if prepared_sw_subruns:
        citylight_grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
        cl_spacing_m = 140.0
        cl_spacing2 = cl_spacing_m * cl_spacing_m
        cl_variant = 0
        for sr in prepared_sw_subruns:
            seg_info = seg_by_id.get(sr.segment_id)
            if seg_info is not None and seg_info.role not in {RoadRole.ARTERIAL.value, RoadRole.COLLECTOR.value}:
                continue
            n_sr = sr.out_xy.shape[0]
            if n_sr < 2:
                continue
            # Sample candidate offsets along the sidewalk subrun (avoiding only checking midpoint near a stop/crosswalk)
            cand_indices: list[int] = [n_sr // 2]
            step_k = max(1, n_sr // 5)
            for k_idx in range(1, n_sr - 1, step_k):
                if k_idx != cand_indices[0]:
                    cand_indices.append(k_idx)
            for mid_k in cand_indices:
                ix_m, iy_m = float(sr.in_xy[mid_k, 0]), float(sr.in_xy[mid_k, 1])
                ox_m, oy_m = float(sr.out_xy[mid_k, 0]), float(sr.out_xy[mid_k, 1])
                nx_m, ny_m = ox_m - ix_m, oy_m - iy_m
                nlen_m = math.hypot(nx_m, ny_m)
                if nlen_m < 0.8:
                    continue
                nx_u, ny_u = nx_m / nlen_m, ny_m / nlen_m
                # Place cleanly 0.60 m behind the outer sidewalk edge (strictly clear of sidewalk walkway!)
                cl_x = ox_m + nx_u * 0.60
                cl_y = oy_m + ny_u * 0.60
                if not _in_bounds(cl_x, cl_y, terrain_bounds, margin=4.0):
                    continue
                cgx, cgy = math.floor(cl_x / cl_spacing_m), math.floor(cl_y / cl_spacing_m)
                if any(
                    (cl_x - px) ** 2 + (cl_y - py) ** 2 < cl_spacing2
                    for ddx in (-1, 0, 1)
                    for ddy in (-1, 0, 1)
                    for px, py in citylight_grid.get((cgx + ddx, cgy + ddy), ())
                ):
                    continue
                # Strictly clear of junctions (>= 22 m), crosswalks (>= 18 m), bus stops (>= 18 m), driveways, buildings & carriageways
                if any((cl_x - sx) ** 2 + (cl_y - sy) ** 2 < 18.0 * 18.0 for sx, sy in placed_stops):
                    continue
                pt_cl = Point(cl_x, cl_y)
                if junction_tree is not None and any(junction_geoms[int(i)].distance(pt_cl) < 22.0 for i in junction_tree.query(pt_cl.buffer(22.2))):
                    continue
                if crosswalk_tree is not None and any(crosswalk_geoms[int(i)].distance(pt_cl) < 18.0 for i in crosswalk_tree.query(pt_cl.buffer(18.2))):
                    continue
                if driveway_tree is not None and any(driveway_cuts[int(i)].distance(pt_cl) < 4.5 for i in driveway_tree.query(pt_cl.buffer(4.7))):
                    continue
                if cw_tree is not None and any(all_cw_geoms[int(i)].distance(pt_cl) < 2.2 for i in cw_tree.query(pt_cl.buffer(2.4))):
                    continue
                if building_tree is not None and any(building_geoms[int(i)].distance(pt_cl) < 1.2 for i in building_tree.query(pt_cl.buffer(1.4))):
                    continue
                if sw_poly_tree is not None and any(sw_poly_list[int(i)].distance(pt_cl) < 0.25 for i in sw_poly_tree.query(pt_cl.buffer(0.35))):
                    continue
                if not _furniture_clear(cl_x, cl_y, min_sep_m=2.5):
                    continue
                # Orient poster faces perpendicular to road so approaching drivers & pedestrians see them cleanly
                _emit_citylight_frame(
                    builders,
                    x=cl_x,
                    y=cl_y,
                    tx=nx_u,
                    ty=ny_u,
                    ground_z=ground_z,
                    variant=cl_variant,
                )
                citylight_grid.setdefault((cgx, cgy), []).append((cl_x, cl_y))
                _register_furniture_pt(cl_x, cl_y)
                cl_variant += 1
                stats.citylight_frames += 1
                break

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

    stats.street_frontages = _dress_street_frontages(
        builders, buildings, frontage_streets, building_tree,
        (cw_tree, bridge_tree, junction_tree, driveway_tree, crosswalk_tree),
        excluded_building_ids | fuel_way_ids, terrain_bounds, ground_z,
    )
    if stats.street_frontages:
        frontage_dir = shapes_dir / "frontages"
        frontage_dir.mkdir(parents=True, exist_ok=True)
        stats.bytes_written += _write_frontage_material(frontage_dir, level_id, generate_textures)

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

    if extra_scene_objects:
        for extra_obj in extra_scene_objects:
            if extra_obj.get("class") in ("BeamNGGameplayArea", "BeamNGPointOfInterest"):
                stats.fuel_scene_nodes.append(extra_obj)
            else:
                stats.night_light_objects.append(extra_obj)

    return (objects, stats)


__all__ = [
    "DEFAULT_CHUNK_SIZE_M",
    "DEFAULT_LOD_THRESHOLDS",
    "DEFAULT_NULLDETAIL_PX",
    "URBAN_MATERIALS",
    "UrbanDressingStats",
    "UrbanMaterialSpec",
    "build_urban_materials_json",
    "export_street_frontages",
    "export_urban_dressing",
    "write_urban_materials",
    "write_urban_textures",
]
