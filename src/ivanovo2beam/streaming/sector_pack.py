"""Deterministic 2-sector streaming pack builder, SHA-256 validator, and proto level writer.

Packs two adjacent metric sectors (``sector_0_0`` / ``sector_x0000_y0000`` and
``sector_1_0`` / ``sector_x0001_y0000``) aligned to the shared Transverse Mercator
frame with bit-for-bit shared-edge terrain parity (``max_dz == 0.0`` and zero
layer mismatches). Emits:

- Per-sector local SSD cache packs containing valid BeamNG v9 ``.ter`` files,
  16-bit PNG heightmaps for runtime ``TerrainBlock:importMaps(...)`` swaps,
  ``u8`` layer maps, continuous road descriptors, dynamic building/prop records,
  and rolling ``navgraph`` fragments formatted for ``map.reset(customMapNodes)``.
- A deterministic ``manifest.json`` with SHA-256 integrity hashes for every
  file and a :func:`validate_sector_cache` verifier detecting any tamper or
  missing file.
- An optional runnable BeamNG 0.41 level directory (``rusng_stream_proto``)
  ready for live testing via ``scripts/qa_stream_2sector_proto.py``.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ivanovo2beam.beamng.level import (
    SceneTree,
    TerrainPlacement,
    add_spawn_point,
    build_info_json,
    build_road_object,
    build_sun_and_sky,
    write_level_files,
)
from ivanovo2beam.beamng.materials import (
    DEFAULT_BASE_TEX_SIZE,
    build_materials_json,
    write_terrain_base_textures,
)
from ivanovo2beam.beamng.ter import (
    MAX_SIZE,
    MIN_SIZE,
    TerrainFile,
    read_ter,
    write_ter,
)
from ivanovo2beam.roads.materials import write_road_materials
from ivanovo2beam.sectors.grid import SectorGrid, SectorId
from ivanovo2beam.streaming.ground_tiles import (
    ANCHOR_TERRAIN_SIZE,
    ANCHOR_Z_OFFSET_M,
    DEFAULT_ROAD_STEP_M,
    DEFAULT_SUBTILE_SEGMENTS,
    DEFAULT_SUBTILES_PER_SIDE,
    MAT_ROAD_ASPHALT,
    ROAD_RIBBON_Z_OFFSET_M,
    STREAM_BUILDING_DAE_REL,
    STREAM_GROUND_MATERIALS_REL,
    GroundTileParityReport,
    build_anchor_terrain_file,
    generate_sector_ground_and_road_tiles,
    has_valid_detail_hierarchy,
    parse_dae_mesh_world,
    verify_ground_and_road_parity,
    write_stream_building_dae,
    write_stream_ground_materials,
)
from ivanovo2beam.streaming.sector_cache import (
    DEFAULT_ORIGIN_LON_LAT,
    SectorAssetRecord,
    SectorManifest,
    make_ivanovo_projection,
)

#: BeamNG .ter v9 height divisor (65536, not 65535).
HEIGHT_DIVISOR_F64: float = 65536.0

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable

    from numpy.typing import NDArray

#: Default terrain material order for the lightweight 2-sector streaming prototype.
PROTO_MATERIALS: tuple[str, ...] = (
    "Grass",
    "Meadow",
    "ForestFloor",
    "Dirt",
    "Gravel",
    "Asphalt",
    "RoadVerge",
)

#: Allowed default sector edge sizes (metres) for the 2-sector prototype.
SUPPORTED_SECTOR_SIZES_M: tuple[float, ...] = (2_000.0, 4_000.0)

#: Cache manifest schema version.
PACK_SCHEMA_VERSION: int = 1

#: Canonical slot names mapped to grid SectorIds.
TWO_SECTOR_SLOTS: tuple[tuple[str, SectorId], ...] = (
    ("sector_0_0", SectorId(0, 0)),
    ("sector_1_0", SectorId(1, 0)),
)


@dataclass(frozen=True, slots=True)
class SectorPackConfig:
    """Configuration for packing two adjacent streaming prototype sectors."""

    size_m: float = 4_000.0
    grid_size: int = 512
    base_z: float = 100.0
    max_height: float = 64.0
    road_half_width_m: float = 4.5
    materials: tuple[str, ...] = PROTO_MATERIALS
    region_id: str = "rusng_stream_proto"
    origin_x: float = 0.0
    origin_y: float = 0.0
    buildings_per_sector: int = 12
    forest_pivots_per_sector: int = 24
    nav_step_m: float = 100.0
    subtiles_per_side: int = DEFAULT_SUBTILES_PER_SIDE
    subtile_segments: int = DEFAULT_SUBTILE_SEGMENTS
    road_step_m: float = DEFAULT_ROAD_STEP_M
    road_z_offset_m: float = ROAD_RIBBON_Z_OFFSET_M
    stream_mode: str = "chunked_mesh"

    def __post_init__(self) -> None:
        if not math.isfinite(self.size_m) or self.size_m <= 0.0:
            raise ValueError(f"size_m must be positive and finite, got {self.size_m!r}")
        if not isinstance(self.grid_size, int) or not (MIN_SIZE <= self.grid_size <= MAX_SIZE):
            raise ValueError(f"grid_size must be an int in [{MIN_SIZE}, {MAX_SIZE}], got {self.grid_size!r}")
        if self.grid_size & (self.grid_size - 1):
            raise ValueError(f"grid_size must be a power of two, got {self.grid_size!r}")
        if not math.isfinite(self.max_height) or self.max_height <= 0.0:
            raise ValueError(f"max_height must be positive and finite, got {self.max_height!r}")
        if self.road_half_width_m <= 0.0:
            raise ValueError("road_half_width_m must be positive")
        if self.nav_step_m <= 0.0:
            raise ValueError("nav_step_m must be positive")
        if len(self.materials) == 0:
            raise ValueError("materials must not be empty")

    @property
    def square_size_m(self) -> float:
        """Ground spacing between adjacent vertices so sector spans exactly ``size_m``."""
        return self.size_m / float(self.grid_size - 1)


@dataclass(frozen=True, slots=True)
class SeamParityReport:
    """Measured edge-parity report between ``sector_0_0`` (east) and ``sector_1_0`` (west)."""

    max_dz_m: float
    max_du16: int
    layer_mismatches: int
    road_endpoint_gap_m: float
    nav_seam_node_id: str | None
    nav_connected: bool
    ok: bool


@dataclass(frozen=True, slots=True)
class PackedSectorResult:
    """Result summary after packing both adjacent sectors to a local SSD cache."""

    cache_dir: Path
    manifest_path: Path
    sector_manifest_path: Path
    slots: tuple[str, ...]
    seam: SeamParityReport
    total_bytes: int


@dataclass(frozen=True, slots=True)
class CacheValidationReport:
    """Integrity verification outcome produced by :func:`validate_sector_cache`."""

    ok: bool
    checked_files: int
    missing_files: tuple[str, ...]
    mismatched_files: tuple[str, ...]
    seam: SeamParityReport | None
    errors: tuple[str, ...]
    ground_parity: GroundTileParityReport | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_png_u16_gray(path: Path, array_u16: NDArray[np.uint16]) -> int:
    """Write a 16-bit big-endian grayscale PNG using stdlib ``zlib`` (no Pillow dep)."""
    if array_u16.ndim != 2 or array_u16.dtype != np.uint16:
        raise ValueError(f"Expected 2D uint16 array, got shape={array_u16.shape} dtype={array_u16.dtype}")
    height, width = array_u16.shape
    # BeamNG heightmaps read top-to-bottom; flip Y so row 0 is north edge.
    flipped = np.ascontiguousarray(np.flipud(array_u16).astype(">u2"))
    raw = b"".join(b"\x00" + flipped[row].tobytes() for row in range(height))
    compressed = zlib.compress(raw, level=6)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 16, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return len(png)


def _write_png_u8_gray(path: Path, array_u8: NDArray[np.uint8]) -> int:
    """Write an 8-bit grayscale PNG mask (used by ``importMaps`` texture layers)."""
    if array_u8.ndim != 2 or array_u8.dtype != np.uint8:
        raise ValueError(f"Expected 2D uint8 array, got shape={array_u8.shape} dtype={array_u8.dtype}")
    height, width = array_u8.shape
    flipped = np.ascontiguousarray(np.flipud(array_u8))
    raw = b"".join(b"\x00" + flipped[row].tobytes() for row in range(height))
    compressed = zlib.compress(raw, level=6)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return len(png)


def r152_centerline_y(world_x: float | NDArray[np.float64], size_m: float, origin_y: float = 0.0) -> Any:
    """Deterministic smooth S-curve centerline simulating the P152 corridor.

    Guarantees C1 continuity across the shared seam at ``world_x == size_m``.
    """
    mid_y = origin_y + 0.5 * size_m
    amp = 0.08 * size_m
    # Two full wavelengths across 2*size_m keep slope continuous and gentle.
    phase = 2.0 * math.pi * (world_x / (2.0 * size_m))
    return mid_y + amp * np.sin(phase)


def r152_elevation_m(
    world_x: NDArray[np.float64] | float,
    world_y: NDArray[np.float64] | float,
    *,
    base_z: float = 100.0,
    size_m: float = 4_000.0,
) -> Any:
    """Deterministic Central Russian rolling plain elevation profile (Ivanovo-Shuya).

    Smoothly grades terrain along the P152 corridor so road cross-slope is flat
    and the shared seam edge at ``x = size_m`` is mathematically continuous.
    """
    mid_y = 0.5 * size_m
    road_y = r152_centerline_y(world_x, size_m)
    dist_road = np.abs(world_y - road_y)

    # Gentle regional relief (~12-26 m above base_z).
    rolling = (
        base_z
        + 14.0
        + 5.5 * np.sin(2.0 * math.pi * world_x / (1.8 * size_m) + 0.3)
        + 4.0 * np.cos(2.0 * math.pi * world_y / (1.4 * size_m) - 0.2)
        + 2.0 * np.sin(2.0 * math.pi * (world_x + world_y) / (0.9 * size_m))
    )
    # Slight valley/corridor flattening near the P152 embankment for clean driving.
    road_grade_z = (
        base_z
        + 14.5
        + 3.5 * np.sin(2.0 * math.pi * world_x / (2.0 * size_m))
        + 1.0 * np.cos(2.0 * math.pi * mid_y / (1.4 * size_m))
    )
    blend = np.clip((dist_road - 8.0) / 42.0, 0.0, 1.0)
    blend = blend * blend * (3.0 - 2.0 * blend)  # smoothstep
    return road_grade_z * (1.0 - blend) + rolling * blend


def _quantize_heights(elev_m: NDArray[np.float64], base_z: float, max_height: float) -> NDArray[np.uint16]:
    # Match BeamNG .ter v9 encoding: stored = round((z - base_z) * 65536 / max_height)
    scaled = np.round((elev_m - base_z) * (HEIGHT_DIVISOR_F64 / max_height))
    return np.clip(scaled, 0, 65535).astype(np.uint16)


def _dequantize_heights(heights_u16: NDArray[np.uint16], base_z: float, max_height: float) -> NDArray[np.float64]:
    return base_z + heights_u16.astype(np.float64) * (max_height / HEIGHT_DIVISOR_F64)


def _compute_layer_map(
    wx: NDArray[np.float64],
    wy: NDArray[np.float64],
    size_m: float,
    materials: tuple[str, ...],
    road_half_width_m: float,
) -> NDArray[np.uint8]:
    """Assign deterministic terrain material indices across one sector."""
    mat_idx = {name: i for i, name in enumerate(materials)}
    grass_i = mat_idx.get("Grass", 0)
    meadow_i = mat_idx.get("Meadow", grass_i)
    forest_i = mat_idx.get("ForestFloor", grass_i)
    dirt_i = mat_idx.get("Dirt", grass_i)
    gravel_i = mat_idx.get("Gravel", grass_i)
    asphalt_i = mat_idx.get("Asphalt", grass_i)
    verge_i = mat_idx.get("RoadVerge", gravel_i)

    layers = np.full(wx.shape, grass_i, dtype=np.uint8)
    # Deterministic meadow & forest floor patches continuous across the seam.
    patch = np.sin(wx * 0.0021) * np.cos(wy * 0.0024)
    layers[patch > 0.25] = meadow_i
    layers[patch < -0.35] = forest_i
    # Occasional dirt/gravel track shoulder patch north of highway.
    road_y = r152_centerline_y(wx, size_m)
    dist = np.abs(wy - road_y)
    layers[(dist >= road_half_width_m + 3.0) & (dist < road_half_width_m + 8.0)] = dirt_i
    layers[(dist >= road_half_width_m + 1.0) & (dist < road_half_width_m + 3.0)] = gravel_i
    layers[(dist >= road_half_width_m) & (dist < road_half_width_m + 1.0)] = verge_i
    layers[dist < road_half_width_m] = asphalt_i
    return layers


def build_r152_two_sector_data(
    cfg: SectorPackConfig,
    *,
    height_sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Generate in-memory terrain, roads, buildings, forest, and navgraph for 2 adjacent sectors.

    The shared seam column (east edge of ``sector_0_0``, west edge of ``sector_1_0``)
    is sampled at the exact identical world coordinate ``x = origin_x + size_m`` and
    copied directly so quantized ``u16`` heights and ``u8`` materials have
    ``max_dz == 0.0`` and ``layer_mismatches == 0`` by construction.
    """
    n = cfg.grid_size
    sq = cfg.square_size_m
    sampler = height_sampler or (
        lambda wx, wy: np.asarray(
            r152_elevation_m(wx, wy, base_z=cfg.base_z, size_m=cfg.size_m),
            dtype=np.float64,
        )
    )

    out: dict[str, dict[str, Any]] = {}
    prev_east_h: NDArray[np.uint16] | None = None
    prev_east_l: NDArray[np.uint8] | None = None

    for idx, (slot, sid) in enumerate(TWO_SECTOR_SLOTS):
        x0 = cfg.origin_x + idx * cfg.size_m
        y0 = cfg.origin_y
        x1 = x0 + cfg.size_m
        y1 = y0 + cfg.size_m

        xs = np.linspace(x0, x1, n, dtype=np.float64)
        ys = np.linspace(y0, y1, n, dtype=np.float64)
        wx, wy = np.meshgrid(xs, ys)

        elev = np.asarray(sampler(wx, wy), dtype=np.float64)
        heights_u16 = _quantize_heights(elev, cfg.base_z, cfg.max_height)
        layers_u8 = _compute_layer_map(wx, wy, cfg.size_m, cfg.materials, cfg.road_half_width_m)

        # Enforce exact bit-for-bit seam parity on the shared border column.
        if prev_east_h is not None and prev_east_l is not None:
            heights_u16[:, 0] = prev_east_h
            layers_u8[:, 0] = prev_east_l
        prev_east_h = heights_u16[:, -1].copy()
        prev_east_l = layers_u8[:, -1].copy()

        # Continuous P152 road polyline across this sector (shared seam vertex at x = x1 / x0).
        step_m = max(20.0, min(50.0, cfg.size_m / 80.0))
        num_pts = max(3, round(cfg.size_m / step_m) + 1)
        rxs = np.linspace(x0, x1, num_pts, dtype=np.float64)
        rys = np.asarray(r152_centerline_y(rxs, cfg.size_m, cfg.origin_y), dtype=np.float64)
        rzs = _dequantize_heights(_quantize_heights(sampler(rxs, rys), cfg.base_z, cfg.max_height), cfg.base_z, cfg.max_height)
        road_nodes = [
            [round(float(rx), 4), round(float(ry), 4), round(float(rz) + 0.05, 4), round(cfg.road_half_width_m * 2.0, 2)]
            for rx, ry, rz in zip(rxs, rys, rzs, strict=True)
        ]

        # Sector-local buildings/props along P152 (offset safely clear of carriageway).
        buildings: list[dict[str, Any]] = []
        b_count = max(0, cfg.buildings_per_sector)
        for bi in range(b_count):
            frac = (bi + 0.5) / max(1, b_count)
            bx = x0 + 0.08 * cfg.size_m + frac * 0.84 * cfg.size_m
            side = -1.0 if (bi % 2 == 0) else 1.0
            road_y_b = float(r152_centerline_y(bx, cfg.size_m, cfg.origin_y))
            by = road_y_b + side * (cfg.road_half_width_m + 18.0 + (bi % 3) * 6.0)
            bz = float(
                _dequantize_heights(
                    _quantize_heights(np.asarray([sampler(np.array([bx]), np.array([by]))[0]]), cfg.base_z, cfg.max_height),
                    cfg.base_z,
                    cfg.max_height,
                )[0]
            )
            buildings.append(
                {
                    "id": f"{slot}_bldg_{bi:02d}",
                    "sector": slot,
                    "shape": f"/levels/{cfg.region_id}/{STREAM_BUILDING_DAE_REL}",
                    "position": [round(bx, 3), round(by, 3), round(bz + 2.5, 3)],
                    "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "scale": [8.0, 6.0, 5.0],
                    "collisionType": "Visible Mesh Final",
                }
            )

        # Sector-local forest emitter pivot offsets (survive floating-origin rebases cleanly).
        forest_pivots: list[dict[str, Any]] = []
        f_count = max(0, cfg.forest_pivots_per_sector)
        for fi in range(f_count):
            frac = (fi + 0.5) / max(1, f_count)
            fx = x0 + 0.05 * cfg.size_m + frac * 0.90 * cfg.size_m
            side = 1.0 if (fi % 2 == 0) else -1.0
            fy = float(r152_centerline_y(fx, cfg.size_m, cfg.origin_y)) + side * (36.0 + (fi % 5) * 14.0)
            fz = float(sampler(np.array([fx]), np.array([fy]))[0])
            forest_pivots.append(
                {
                    "id": f"{slot}_tree_{fi:02d}",
                    "local_offset": [round(fx - (x0 + 0.5 * cfg.size_m), 3), round(fy - (y0 + 0.5 * cfg.size_m), 3), round(fz, 3)],
                    "world_pos": [round(fx, 3), round(fy, 3), round(fz, 3)],
                }
            )

        # Rolling navgraph tile matching BeamNG map.reset(customMapNodes) schema.
        # Global node index ensures the shared seam node has the exact same ID in both sectors.
        nav_step_count = max(2, round(cfg.size_m / cfg.nav_step_m))
        nxs = np.linspace(x0, x1, nav_step_count + 1, dtype=np.float64)
        nys = np.asarray(r152_centerline_y(nxs, cfg.size_m, cfg.origin_y), dtype=np.float64)
        nzs = _dequantize_heights(_quantize_heights(sampler(nxs, nys), cfg.base_z, cfg.max_height), cfg.base_z, cfg.max_height)

        global_start = idx * nav_step_count
        nav_nodes: dict[str, dict[str, Any]] = {}
        for k in range(nav_step_count + 1):
            gid = global_start + k
            nid = f"p152_{gid:04d}"
            links: dict[str, dict[str, Any]] = {}
            if k > 0:
                prev_id = f"p152_{gid - 1:04d}"
                links[prev_id] = {
                    "drivability": 1.0,
                    "speedLimit": 25.0,
                    "oneWay": False,
                    "inNode": prev_id,
                    "outNode": nid,
                    "type": "public",
                }
            if k < nav_step_count:
                next_id = f"p152_{gid + 1:04d}"
                links[next_id] = {
                    "drivability": 1.0,
                    "speedLimit": 25.0,
                    "oneWay": False,
                    "inNode": next_id,
                    "outNode": nid,
                    "type": "public",
                }
            nav_nodes[nid] = {
                "pos": [round(float(nxs[k]), 4), round(float(nys[k]), 4), round(float(nzs[k]) + 0.05, 4)],
                "radius": round(cfg.road_half_width_m, 2),
                "normal": [0.0, 0.0, 1.0],
                "links": links,
            }

        out[slot] = {
            "slot": slot,
            "sector_id": sid,
            "bounds": [x0, y0, x1, y1],
            "grid_size": n,
            "square_size_m": sq,
            "base_z": cfg.base_z,
            "max_height": cfg.max_height,
            "materials": cfg.materials,
            "heights_u16": heights_u16,
            "layers_u8": layers_u8,
            "road_nodes": road_nodes,
            "buildings": buildings,
            "forest_pivots": forest_pivots,
            "nav_nodes": nav_nodes,
        }

    return out


def verify_two_sector_seam(
    sec_a: dict[str, Any],
    sec_b: dict[str, Any],
) -> SeamParityReport:
    """Measure exact terrain, layer, road, and navgraph parity across the shared seam."""
    h_a = sec_a["heights_u16"][:, -1]
    h_b = sec_b["heights_u16"][:, 0]
    du16 = int(np.max(np.abs(h_a.astype(np.int32) - h_b.astype(np.int32))))
    max_dz_m = float(du16) * (float(sec_a["max_height"]) / HEIGHT_DIVISOR_F64)

    l_a = sec_a["layers_u8"][:, -1]
    l_b = sec_b["layers_u8"][:, 0]
    layer_mismatches = int(np.sum(l_a != l_b))

    end_a = sec_a["road_nodes"][-1]
    start_b = sec_b["road_nodes"][0]
    road_gap = math.sqrt(
        (end_a[0] - start_b[0]) ** 2 + (end_a[1] - start_b[1]) ** 2 + (end_a[2] - start_b[2]) ** 2
    )

    shared_nav = sorted(set(sec_a["nav_nodes"].keys()) & set(sec_b["nav_nodes"].keys()))
    seam_node = shared_nav[0] if shared_nav else None
    nav_connected = False
    if seam_node is not None:
        in_a = any(seam_node in n["links"] for nid, n in sec_a["nav_nodes"].items() if nid != seam_node)
        in_b = any(seam_node in n["links"] for nid, n in sec_b["nav_nodes"].items() if nid != seam_node)
        nav_connected = in_a and in_b

    ok = du16 == 0 and max_dz_m == 0.0 and layer_mismatches == 0 and road_gap <= 1e-3 and nav_connected
    return SeamParityReport(
        max_dz_m=max_dz_m,
        max_du16=du16,
        layer_mismatches=layer_mismatches,
        road_endpoint_gap_m=road_gap,
        nav_seam_node_id=seam_node,
        nav_connected=nav_connected,
        ok=ok,
    )


def pack_two_sectors(
    cache_dir: str | Path,
    cfg: SectorPackConfig | None = None,
    *,
    height_sampler: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]] | None = None,
) -> PackedSectorResult:
    """Pack ``sector_0_0`` and ``sector_1_0`` into a local SSD cache with SHA-256 manifest."""
    config = cfg if cfg is not None else SectorPackConfig()
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)

    sectors = build_r152_two_sector_data(config, height_sampler=height_sampler)
    seam = verify_two_sector_seam(sectors["sector_0_0"], sectors["sector_1_0"])

    elev_sampler = height_sampler or (
        lambda wx, wy: np.asarray(
            r152_elevation_m(wx, wy, base_z=config.base_z, size_m=config.size_m),
            dtype=np.float64,
        )
    )

    proj = make_ivanovo_projection()
    grid = SectorGrid(size_m=config.size_m, origin_x=config.origin_x, origin_y=config.origin_y)
    sec_manifest = SectorManifest(
        region_id=config.region_id,
        grid=grid,
        proj_string=proj.proj_string,
        origin_lon=proj.origin_lon,
        origin_lat=proj.origin_lat,
    )

    files_index: dict[str, dict[str, Any]] = {}
    sector_entries: dict[str, Any] = {}
    total_bytes = 0

    for slot, sid in TWO_SECTOR_SLOTS:
        data = sectors[slot]
        sdir = root / slot
        sdir.mkdir(parents=True, exist_ok=True)

        ter_path = sdir / "terrain.ter"
        ter_obj = TerrainFile(
            size=data["grid_size"],
            heights=data["heights_u16"],
            layers=data["layers_u8"],
            materials=data["materials"],
        )
        terrain_bytes = write_ter(ter_path, ter_obj)

        hmap_path = sdir / "heightmap.png"
        _write_png_u16_gray(hmap_path, data["heights_u16"])

        layer_bin_path = sdir / "layers.bin"
        layer_bin_path.write_bytes(data["layers_u8"].tobytes())

        # Per-material mask PNGs for BeamNG TerrainBlock:importMaps(...)
        layer_png_paths: list[str] = []
        for mat_i, mat_name in enumerate(data["materials"]):
            mask = np.where(data["layers_u8"] == mat_i, 255, 0).astype(np.uint8)
            mp = sdir / f"layer_{mat_i}_{mat_name}.png"
            _write_png_u8_gray(mp, mask)
            layer_png_paths.append(mp.relative_to(root).as_posix())

        roads_path = sdir / "roads.json"
        roads_path.write_text(
            json.dumps({"slot": slot, "roads": [{"id": f"p152_{slot}", "material": "road_asphalt_2lane", "nodes": data["road_nodes"]}]}, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )

        bld_path = sdir / "buildings.json"
        bld_path.write_text(
            json.dumps({"slot": slot, "buildings": data["buildings"]}, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )

        forest_path = sdir / "forest_pivots.json"
        forest_path.write_text(
            json.dumps({"slot": slot, "pivots": data["forest_pivots"]}, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )

        nav_path = sdir / "navgraph.json"
        nav_path.write_text(
            json.dumps({"slot": slot, "nodes": data["nav_nodes"]}, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )

        # Option B/C chunked COLLADA ground sub-tiles + road collider ribbons.
        ground_tiles_meta, road_ribbons_meta = generate_sector_ground_and_road_tiles(
            slot=slot,
            sector_dir=sdir,
            cache_root=root,
            bounds=data["bounds"],
            base_z=data["base_z"],
            size_m=config.size_m,
            origin_y=config.origin_y,
            road_half_width_m=config.road_half_width_m,
            elevation_sampler=elev_sampler,
            centerline_fn=r152_centerline_y,
            subtiles_per_side=config.subtiles_per_side,
            subtile_segments=config.subtile_segments,
            road_step_m=config.road_step_m,
            road_z_offset_m=config.road_z_offset_m,
        )

        meta_path = sdir / "sector_meta.json"
        meta_payload = {
            "bounds": data["bounds"],
            "base_z": data["base_z"],
            "max_height": data["max_height"],
            "grid_size": data["grid_size"],
            "square_size_m": data["square_size_m"],
            "materials": list(data["materials"]),
            "sector_id": str(sid),
            "slot": slot,
            "stream_mode": config.stream_mode,
            "subtiles_per_side": config.subtiles_per_side,
            "road_z_offset_m": config.road_z_offset_m,
            "heightmap_png": hmap_path.relative_to(root).as_posix(),
            "layer_pngs": layer_png_paths,
            "ground_tiles": [gt.to_dict() for gt in ground_tiles_meta],
            "road_ribbons": [rr.to_dict() for rr in road_ribbons_meta],
        }
        meta_path.write_text(json.dumps(meta_payload, sort_keys=True, indent=2), encoding="utf-8")

        slot_files = sorted(p for p in sdir.rglob("*") if p.is_file())
        slot_hasher = hashlib.sha256()
        slot_bytes = 0
        slot_file_list: list[str] = []
        for fp in slot_files:
            rel = fp.relative_to(root).as_posix()
            digest = _sha256_file(fp)
            sz = fp.stat().st_size
            files_index[rel] = {"sha256": digest, "bytes": sz, "slot": slot}
            slot_hasher.update(f"{rel}:{digest}\n".encode())
            slot_bytes += sz
            slot_file_list.append(rel)
        total_bytes += slot_bytes

        bounds = grid.bounds_of(sid)
        cx, cy = bounds.center
        lon, lat = proj.world_to_geo(cx, cy)
        sec_manifest.add(
            SectorAssetRecord(
                sector_id=sid,
                bounds=bounds,
                center_lon_lat=(round(lon, 7), round(lat, 7)),
                disk_path=f"{slot}/terrain.ter",
                sha256=slot_hasher.hexdigest(),
                terrain_bytes=terrain_bytes,
                geometry_bytes=bld_path.stat().st_size + roads_path.stat().st_size,
                vegetation_bytes=forest_path.stat().st_size,
                navgraph_bytes=nav_path.stat().st_size,
                estimated_ram_bytes=max(1, slot_bytes * 4),
                has_roads=True,
                has_buildings=len(data["buildings"]) > 0,
            )
        )
        sector_entries[slot] = {
            "sector_id": str(sid),
            "bounds": data["bounds"],
            "sha256": slot_hasher.hexdigest(),
            "bytes": slot_bytes,
            "files": slot_file_list,
        }

    stream_bldg_path = write_stream_building_dae(root)
    bldg_rel = stream_bldg_path.relative_to(root).as_posix()
    bldg_sz = stream_bldg_path.stat().st_size
    files_index[bldg_rel] = {
        "sha256": _sha256_file(stream_bldg_path),
        "bytes": bldg_sz,
        "slot": "shared",
    }
    total_bytes += bldg_sz

    sector_manifest_path = root / "sector_manifest.json"
    sec_manifest.write_json(sector_manifest_path)

    meta_a_disk = json.loads((root / "sector_0_0" / "sector_meta.json").read_text(encoding="utf-8"))
    meta_b_disk = json.loads((root / "sector_1_0" / "sector_meta.json").read_text(encoding="utf-8"))
    ground_parity = verify_ground_and_road_parity(root, meta_a_disk, meta_b_disk)

    manifest_payload = {
        "schema_version": PACK_SCHEMA_VERSION,
        "region_id": config.region_id,
        "stream_mode": config.stream_mode,
        "stream_building_dae": STREAM_BUILDING_DAE_REL,
        "size_m": config.size_m,
        "grid_size": config.grid_size,
        "square_size_m": config.square_size_m,
        "base_z": config.base_z,
        "max_height": config.max_height,
        "materials": list(config.materials),
        "origin_lon_lat": list(DEFAULT_ORIGIN_LON_LAT),
        "subtiles_per_side": config.subtiles_per_side,
        "seam_parity": {
            "max_dz_m": seam.max_dz_m,
            "max_du16": seam.max_du16,
            "layer_mismatches": seam.layer_mismatches,
            "road_endpoint_gap_m": seam.road_endpoint_gap_m,
            "nav_seam_node_id": seam.nav_seam_node_id,
            "nav_connected": seam.nav_connected,
            "ok": seam.ok,
        },
        "ground_tile_parity": {
            "ground_tile_count": ground_parity.ground_tile_count,
            "road_ribbon_count": ground_parity.road_ribbon_count,
            "max_internal_dz_m": ground_parity.max_internal_dz_m,
            "max_seam_dz_m": ground_parity.max_seam_dz_m,
            "max_internal_normal_err": ground_parity.max_internal_normal_err,
            "max_seam_normal_err": ground_parity.max_seam_normal_err,
            "max_road_internal_gap_m": ground_parity.max_road_internal_gap_m,
            "max_road_seam_gap_m": ground_parity.max_road_seam_gap_m,
            "invalid_detail_hierarchies": list(ground_parity.invalid_detail_hierarchies),
            "ok": ground_parity.ok,
        },
        "sectors": sector_entries,
        "files": dict(sorted(files_index.items())),
        "total_bytes": total_bytes,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest_payload, sort_keys=True, indent=2),
        encoding="utf-8",
    )

    return PackedSectorResult(
        cache_dir=root,
        manifest_path=manifest_path,
        sector_manifest_path=sector_manifest_path,
        slots=("sector_0_0", "sector_1_0"),
        seam=seam,
        total_bytes=total_bytes,
    )


def validate_sector_cache(cache_dir: str | Path) -> CacheValidationReport:
    """Validate SHA-256 checksums, required files, and shared-edge seam parity."""
    root = Path(cache_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return CacheValidationReport(
            ok=False,
            checked_files=0,
            missing_files=("manifest.json",),
            mismatched_files=(),
            seam=None,
            errors=("missing manifest.json",),
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_files: dict[str, dict[str, Any]] = manifest.get("files", {})
    missing: list[str] = []
    mismatched: list[str] = []
    errors: list[str] = []
    checked = 0

    for rel, meta in sorted(expected_files.items()):
        fp = root / rel
        if not fp.is_file():
            missing.append(rel)
            errors.append(f"missing file: {rel}")
            continue
        checked += 1
        actual_hash = _sha256_file(fp)
        if actual_hash != meta.get("sha256"):
            mismatched.append(rel)
            errors.append(f"sha256 mismatch: {rel} expected={meta.get('sha256')} actual={actual_hash}")

    seam: SeamParityReport | None = None
    ter_a_path = root / "sector_0_0" / "terrain.ter"
    ter_b_path = root / "sector_1_0" / "terrain.ter"
    roads_a_path = root / "sector_0_0" / "roads.json"
    roads_b_path = root / "sector_1_0" / "roads.json"
    nav_a_path = root / "sector_0_0" / "navgraph.json"
    nav_b_path = root / "sector_1_0" / "navgraph.json"

    if all(p.is_file() for p in (ter_a_path, ter_b_path, roads_a_path, roads_b_path, nav_a_path, nav_b_path)):
        ter_a = read_ter(ter_a_path)
        ter_b = read_ter(ter_b_path)
        roads_a = json.loads(roads_a_path.read_text(encoding="utf-8"))["roads"][0]["nodes"]
        roads_b = json.loads(roads_b_path.read_text(encoding="utf-8"))["roads"][0]["nodes"]
        nav_a = json.loads(nav_a_path.read_text(encoding="utf-8"))["nodes"]
        nav_b = json.loads(nav_b_path.read_text(encoding="utf-8"))["nodes"]
        max_h = float(manifest.get("max_height", 64.0))
        seam = verify_two_sector_seam(
            {"heights_u16": ter_a.heights, "layers_u8": ter_a.layers, "max_height": max_h, "road_nodes": roads_a, "nav_nodes": nav_a},
            {"heights_u16": ter_b.heights, "layers_u8": ter_b.layers, "max_height": max_h, "road_nodes": roads_b, "nav_nodes": nav_b},
        )
        if not seam.ok:
            errors.append(
                f"seam parity failed: max_dz_m={seam.max_dz_m} layer_mismatches={seam.layer_mismatches} "
                f"road_gap_m={seam.road_endpoint_gap_m} nav_connected={seam.nav_connected}"
            )
    else:
        errors.append("cannot verify seam parity: required sector files missing")

    ground_parity: GroundTileParityReport | None = None
    meta_a_path = root / "sector_0_0" / "sector_meta.json"
    meta_b_path = root / "sector_1_0" / "sector_meta.json"
    if meta_a_path.is_file() and meta_b_path.is_file():
        meta_a = json.loads(meta_a_path.read_text(encoding="utf-8"))
        meta_b = json.loads(meta_b_path.read_text(encoding="utf-8"))
        has_tiles = bool(meta_a.get("ground_tiles")) and bool(meta_b.get("ground_tiles"))
        if has_tiles:
            tile_paths = [
                entry["path"]
                for m in (meta_a, meta_b)
                for key in ("ground_tiles", "road_ribbons")
                for entry in m.get(key, [])
            ]
            untracked = [p for p in tile_paths if p not in expected_files]
            if untracked:
                errors.append(f"ground/road tile paths missing from manifest: {untracked[:5]}")
            missing_tiles = [p for p in tile_paths if not (root / p).is_file()]
            if missing_tiles:
                for p in missing_tiles:
                    if p not in missing:
                        missing.append(p)
                errors.append(f"missing ground/road tile files: {missing_tiles[:5]}")
            else:
                ground_parity = verify_ground_and_road_parity(root, meta_a, meta_b)
                if not ground_parity.ok:
                    errors.append(
                        f"ground/road tile parity failed: seam_dz={ground_parity.max_seam_dz_m} "
                        f"int_dz={ground_parity.max_internal_dz_m} "
                        f"seam_nrm={ground_parity.max_seam_normal_err} "
                        f"road_seam_gap={ground_parity.max_road_seam_gap_m} "
                        f"invalid_hier={list(ground_parity.invalid_detail_hierarchies)}"
                    )

    bldg_dae_rel = manifest.get("stream_building_dae")
    if bldg_dae_rel:
        if bldg_dae_rel not in expected_files:
            errors.append(f"stream_building_dae missing from manifest files: {bldg_dae_rel}")
        bldg_dae_path = root / bldg_dae_rel
        if not bldg_dae_path.is_file():
            if bldg_dae_rel not in missing:
                missing.append(bldg_dae_rel)
            errors.append(f"missing stream_building_dae: {bldg_dae_rel}")
        else:
            _, _, bldg_nodes = parse_dae_mesh_world(bldg_dae_path, (0.0, 0.0, 0.0))
            if not has_valid_detail_hierarchy(bldg_nodes):
                errors.append(f"stream_building_dae has invalid detail hierarchy: {bldg_nodes}")

    for slot, _ in TWO_SECTOR_SLOTS:
        bjson = root / slot / "buildings.json"
        if bjson.is_file() and "cube.dae" in bjson.read_text(encoding="utf-8"):
            errors.append(f"{slot}/buildings.json references missing cube.dae")

    ground_ok = ground_parity is None or ground_parity.ok
    ok = not missing and not mismatched and seam is not None and seam.ok and ground_ok and not errors
    return CacheValidationReport(
        ok=ok,
        checked_files=checked,
        missing_files=tuple(missing),
        mismatched_files=tuple(mismatched),
        seam=seam,
        errors=tuple(errors),
        ground_parity=ground_parity,
    )


def _build_terrain_descriptor(level_id: str, terrain_name: str, size: int, materials: tuple[str, ...]) -> dict[str, Any]:
    base = f"/levels/{level_id}/{terrain_name}"
    cells = size * size
    return {
        "binaryFormat": "version(char), size(unsigned int), heightMap(heightMapSize * heightMapItemSize), layerMap(layerMapSize * layerMapItemSize), layerTextureMap(layerMapSize * layerMapItemSize), materialNames",
        "datafile": f"{base}.ter",
        "heightMapItemSize": 2,
        "heightMapSize": cells,
        "heightmapImage": f"{base}.terrainheightmap.png",
        "layerMapItemSize": 1,
        "layerMapSize": cells,
        "materials": list(materials),
        "name": terrain_name,
        "size": size,
        "version": 9,
    }


def build_proto_level(
    output_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
    lua_extension_source: str,
    level_id: str = "rusng_stream_proto",
    pack_config: SectorPackConfig | None = None,
) -> dict[str, Any]:
    """Build a complete runnable BeamNG 0.41 2-sector streaming prototype level.

    Starts with ``sector_0_0`` mounted on the single active ``TerrainBlock``
    (``theTerrain``), embeds both packed sectors under ``streamCache/`` for
    instant local SSD streaming via ``rusngStreamProto.lua``, and places a
    continuous ``DecalRoad`` across the P152 corridor plus a spawn point
    approaching the seam.
    """
    cfg = pack_config if pack_config is not None else SectorPackConfig(region_id=level_id)
    level_dir = Path(output_dir)
    if level_dir.exists():
        shutil.rmtree(level_dir)
    level_dir.mkdir(parents=True, exist_ok=True)

    staged_cache = Path(cache_dir) if cache_dir is not None else (level_dir / "streamCache")
    pack_res = pack_two_sectors(staged_cache, cfg)
    if Path(cache_dir).resolve() != (level_dir / "streamCache").resolve() if cache_dir is not None else False:
        shutil.copytree(staged_cache, level_dir / "streamCache", dirs_exist_ok=True)

    # Option B/C: keep ONE tiny buried 256x256 flat anchor TerrainBlock (never swapped).
    anchor_size = ANCHOR_TERRAIN_SIZE
    anchor_z = cfg.base_z + ANCHOR_Z_OFFSET_M
    anchor_span_m = cfg.size_m * 2.0
    anchor_square_size = anchor_span_m / float(anchor_size - 1)
    anchor_ter = build_anchor_terrain_file(cfg.materials, size=anchor_size)
    write_ter(level_dir / "theTerrain.ter", anchor_ter)
    ter_json = _build_terrain_descriptor(level_id, "theTerrain", anchor_size, cfg.materials)
    (level_dir / "theTerrain.terrain.json").write_text(json.dumps(ter_json, indent=2), encoding="utf-8")

    # Terrain materials & base textures (strictly valid native groundmodels).
    mats_dir = level_dir / "art" / "terrains"
    mats_dir.mkdir(parents=True, exist_ok=True)
    tex_set_name = f"{level_id}TerrainMaterialTextureSet"
    mats_json = build_materials_json(level_id, cfg.materials, base_tex_size=DEFAULT_BASE_TEX_SIZE)
    (mats_dir / "main.materials.json").write_text(json.dumps(mats_json, indent=2), encoding="utf-8")
    write_terrain_base_textures(level_dir, cfg.materials, size=DEFAULT_BASE_TEX_SIZE)
    write_road_materials(level_dir, level_id)
    write_stream_ground_materials(level_dir, level_id)
    stream_building_dae_path = write_stream_building_dae(level_dir)
    # Remove duplicate road_asphalt_2lane key from art/road/main.materials.json so the
    # solid opaque ASPHALT definition in art/shapes/stream_ground/main.materials.json wins cleanly.
    road_mats_path = level_dir / "art" / "road" / "main.materials.json"
    if cfg.stream_mode == "chunked_mesh" and road_mats_path.is_file():
        road_mats_doc = json.loads(road_mats_path.read_text(encoding="utf-8"))
        if MAT_ROAD_ASPHALT in road_mats_doc:
            del road_mats_doc[MAT_ROAD_ASPHALT]
            road_mats_path.write_text(json.dumps(road_mats_doc, indent=2), encoding="utf-8")

    # Build SceneTree with ONE tiny buried anchor TerrainBlock, sky, spawn, and initial sector_0_0 ground/road meshes.
    tree = SceneTree(level_id=level_id)
    level_obj_grp = ("level_objects",)
    terrain_grp = ("level_objects", "terrain")
    roads_grp = ("level_objects", "roads")
    ground_grp = ("level_objects", "stream_ground")
    spawns_grp = ("level_objects", "spawns")
    for grp in (level_obj_grp, terrain_grp, roads_grp, ground_grp, spawns_grp):
        tree.add_group(grp)

    placement = TerrainPlacement(
        name="theTerrain",
        origin_x=cfg.origin_x,
        origin_y=cfg.origin_y,
        base_z=anchor_z,
        max_height=1.0,
        square_size=anchor_square_size,
        grid_size=anchor_size,
        terrain_file=f"/levels/{level_id}/theTerrain.ter",
        base_tex_size=DEFAULT_BASE_TEX_SIZE,
        material_texture_set=tex_set_name,
    )
    tree.add_object(terrain_grp, placement.to_object(level_id))

    build_sun_and_sky(
        tree,
        level_obj_grp,
        latitude=DEFAULT_ORIGIN_LON_LAT[1],
        longitude=DEFAULT_ORIGIN_LON_LAT[0],
        elevation_m=cfg.base_z + 15.0,
        time_of_day=0.35,
    )

    from ivanovo2beam.beamng.level import stable_uuid

    if cfg.stream_mode == "chunked_mesh":
        # Mount sector_0_0 ground sub-tiles and road ribbons statically so the vehicle
        # has solid ASPHALT collision immediately on frame 0; rusngStreamProto adopts
        # them by name and streams sector_1_0 sub-tiles via its frame-budgeted queue.
        sec0_meta = json.loads(
            (level_dir / "streamCache" / "sector_0_0" / "sector_meta.json").read_text(encoding="utf-8")
        )
        for gt in sec0_meta.get("ground_tiles", []):
            obj_name = f"rusngGround_sector_0_0_c{gt['col']}_r{gt['row']}"
            tree.add_object(
                ground_grp,
                {
                    "class": "TSStatic",
                    "name": obj_name,
                    "persistentId": stable_uuid(level_id, "TSStatic", obj_name),
                    "__parent": ground_grp[-1],
                    "position": list(gt["origin"]),
                    "shapeName": f"/levels/{level_id}/streamCache/{gt['path']}",
                    "scale": [1.0, 1.0, 1.0],
                    "collisionType": "Collision Mesh",
                    "decalType": "None",
                },
            )
        for rr in sec0_meta.get("road_ribbons", []):
            obj_name = f"rusngRoad_sector_0_0_c{rr['col']}"
            tree.add_object(
                ground_grp,
                {
                    "class": "TSStatic",
                    "name": obj_name,
                    "persistentId": stable_uuid(level_id, "TSStatic", obj_name),
                    "__parent": ground_grp[-1],
                    "position": list(rr["origin"]),
                    "shapeName": f"/levels/{level_id}/streamCache/{rr['path']}",
                    "scale": [1.0, 1.0, 1.0],
                    "collisionType": "Collision Mesh",
                    "decalType": "None",
                },
            )
    else:
        # Legacy DecalRoad mode.
        roads_a = json.loads((level_dir / "streamCache" / "sector_0_0" / "roads.json").read_text(encoding="utf-8"))["roads"][0]["nodes"]
        roads_b = json.loads((level_dir / "streamCache" / "sector_1_0" / "roads.json").read_text(encoding="utf-8"))["roads"][0]["nodes"]
        stitched_nodes = list(roads_a) + list(roads_b[1:])
        tree.add_object(
            roads_grp,
            build_road_object(
                level_id,
                key="p152_proto_continuous",
                nodes=stitched_nodes,
                material="road_asphalt_2lane",
                parent=roads_grp[-1],
                over_objects=True,
            ),
        )

    # Spawn 300 m west of the seam on the P152 asphalt ribbon facing east (+X).
    spawn_x = cfg.origin_x + cfg.size_m - 300.0
    spawn_y = float(r152_centerline_y(spawn_x, cfg.size_m, cfg.origin_y))
    spawn_z = float(r152_elevation_m(spawn_x, spawn_y, base_z=cfg.base_z, size_m=cfg.size_m)) + cfg.road_z_offset_m + 0.35
    # Approximate road tangent heading east.
    dy_dx = (
        float(r152_centerline_y(spawn_x + 5.0, cfg.size_m, cfg.origin_y))
        - float(r152_centerline_y(spawn_x - 5.0, cfg.size_m, cfg.origin_y))
    ) / 10.0
    # BeamNG vehicle default forward is -Y; yaw rotates -Y toward (+X, dy_dx).
    heading_rad = math.atan2(dy_dx, 1.0) + 0.5 * math.pi
    add_spawn_point(
        tree,
        spawns_grp,
        key="spawn_default",
        name="spawn_default",
        x=spawn_x,
        y=spawn_y,
        z=spawn_z,
        heading_rad=heading_rad,
    )

    write_level_files(level_dir, tree.render())

    info = build_info_json(
        level_id,
        "RusNG 2-Sector Seamless Streaming Prototype",
        "Tier 5 live BeamNG 0.41 streaming probe: single rolling TerrainBlock, Floating Origin rebase, navgraph window, dynamic TSStatic/PrefabV2 swap.",
        extent_m=cfg.size_m * 2.0,
        features="2-sector seamless Р152 prototype, zero loading screen, SHA-256 sector cache",
    )
    (level_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    # Install camelCase underscore-free streaming Lua extension inside level dir.
    ext_dir = level_dir / "lua" / "ge" / "extensions"
    ext_dir.mkdir(parents=True, exist_ok=True)
    ext_path = ext_dir / "rusngStreamProto.lua"
    ext_path.write_text(lua_extension_source, encoding="utf-8")

    # Minimal level bootstrap inside the generated prototype level only.
    main_level = level_dir / "mainLevel.lua"
    main_level.write_text(
        "-- Generated bootstrap for rusng_stream_proto only.\n"
        "local function onWorldReadyState(state)\n"
        "  if state == 2 then\n"
        "    extensions.load('rusngStreamProto')\n"
        "  end\n"
        "end\n"
        "return { onWorldReadyState = onWorldReadyState }\n",
        encoding="utf-8",
    )

    manifest_doc = json.loads((level_dir / "streamCache" / "manifest.json").read_text(encoding="utf-8"))
    return {
        "level_id": level_id,
        "level_dir": str(level_dir),
        "cache_dir": str(level_dir / "streamCache"),
        "extension_path": str(ext_path),
        "stream_mode": cfg.stream_mode,
        "base_z": cfg.base_z,
        "anchor_terrain_size": anchor_size,
        "anchor_terrain_z": anchor_z,
        "stream_ground_materials_path": str(level_dir / STREAM_GROUND_MATERIALS_REL),
        "stream_building_dae_path": str(stream_building_dae_path),
        "seam_parity": {
            "max_dz_m": pack_res.seam.max_dz_m,
            "layer_mismatches": pack_res.seam.layer_mismatches,
            "road_endpoint_gap_m": pack_res.seam.road_endpoint_gap_m,
            "nav_connected": pack_res.seam.nav_connected,
            "ok": pack_res.seam.ok,
        },
        "ground_tile_parity": manifest_doc.get("ground_tile_parity"),
        "total_cache_bytes": pack_res.total_bytes,
    }
