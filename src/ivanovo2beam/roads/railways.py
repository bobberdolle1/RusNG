"""RusNG Railway System V2 for BeamNG.drive (1520mm Russian broad gauge).

Handles OSM extraction, chain-connected terrain embankment grading, realistic
1520mm 3D track/bridge/crossing/infrastructure generation, Torque3D multi-LOD +
``Colmesh-1`` COLLADA export, BeamNG 0.41 PBR materials, and ``railways_map.json``:

1. **Extraction**:
   - Tracks (``railway=rail|light_rail|tram``) with parsed gauge (default 1.520 m),
     electrification, bridges, tunnels, service classes, and speeds.
   - Extended OSM railway infrastructure: ``railway=level_crossing`` nodes,
     ``railway=platform`` / ``public_transport=platform`` near rail,
     ``railway=station|halt``, ``railway=signal``, and ``railway=switch`` nodes.
2. **Elevation & Embankment Grading**:
   - Chain-connects contiguous OSM railway ways before longitudinal grade
     smoothing (preferred <= 2.5% on long runs, hard cap 3.5% mainline) and
     locks shared switch/junction seam Z so adjacent ways never form vertical steps.
   - Emits an explicit warning if ``ground_sampler`` / ``z_profile`` / ``build``
     is omitted (unless ``allow_zero_z=True``) so silent underground Z=0 exports
     (Issue #7) can never regress.
   - Detects parallel double tracks (4.1–4.5 m Russian spacing) and trims inner
     ballast skirts to eliminate z-fighting and overlap.
3. **Realistic 1520mm 3D Geometry + Torque3D LODs + Lightweight ``Colmesh-1``**:
   - R65 steel rail cross-section (rusted web/foot + bright polished running top),
     concrete/wooden sleepers (шпалы, 2.70 m wide, 0.60 m spacing in LOD0),
     trapezoidal crushed-granite ballast prism, and 800 m spatial chunks.
   - ``base00/start01`` hierarchy with ``detail_lod0_200``, ``detail_lod1_40``
     (sleeper-free far LOD), ``Colmesh-1`` + ``collision-1`` lightweight physics
     mesh, and ``nulldetail4``.
4. **Railway Bridges & Drivable Level Crossings**:
   - Proper ballast-free concrete/steel girder railway bridges with inner guard
     rails (контррельсы), abutments, and piers when ``bridge=True``.
   - Flush rubberized level crossing decks (переездной настил) with recessed
     flangeways and flat ``Colmesh-1`` surface (zero rail protrusion; drivable at
     40–60 km/h with ``damage = 0``), plus GOST 1.3.1/1.3.2 St. Andrew's Cross
     signs, crossing signal masts, raised open shlagbaum barriers, and bollards
     strictly outside road lanes.
   - Overhead catenary poles, cantilevers, and contact/messenger wires emitted
     ONLY on confirmed ``electrified=True`` ways.
5. **Map Layer Export**:
   - Writes lightweight ``railways_map.json`` into the level directory for RusNG
     Maps and World Inspector.
"""

from __future__ import annotations

import json
import logging
import math
import re
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

import numpy as np
from numpy.typing import NDArray
from shapely import LineString, STRtree
from shapely import box as shapely_box

from ivanovo2beam.beamng.level import stable_uuid
from ivanovo2beam.roads.network import _clip_points, is_truthy

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ivanovo2beam.gis.projection import RegionProjection
    from ivanovo2beam.osm.types import OsmData
    from ivanovo2beam.roads.network import Road
    from ivanovo2beam.terrain.builder import RoadCorridor

logger = logging.getLogger(__name__)

#: Fixed timestamp for byte-identical deterministic COLLADA outputs.
_FIXED_TIMESTAMP = "2026-01-01T00:00:00Z"

#: BeamNG Torque3D texcoord binding semantic.
_BEAMNG_TEXCOORD_CHANNEL = "CHANNEL1"

#: Standard Russian railway gauge (1520 mm)
RUSSIAN_GAUGE_M = 1.520

#: Maximum longitudinal gradient on railways (3.5% mainline hard cap, 2.5% preferred)
DEFAULT_MAX_RAIL_GRADE = 0.035
PREFERRED_MAINLINE_RAIL_GRADE = 0.025

#: Material keys (all textures verified inside BeamNG.drive 0.41 /assets/materials)
MATERIAL_RAIL_STEEL = "ivanovo_rail_steel"
MATERIAL_RAIL_STEEL_RUST = "ivanovo_rail_steel_rust"
MATERIAL_RAIL_BALLAST = "ivanovo_rail_ballast"
MATERIAL_RAIL_SLEEPER_CONCRETE = "ivanovo_rail_sleeper_concrete"
MATERIAL_RAIL_SLEEPER_WOOD = "ivanovo_rail_sleeper_wood"
MATERIAL_RAIL_CONCRETE = "ivanovo_rail_concrete"
MATERIAL_RAIL_CROSSING_DECK = "ivanovo_rail_crossing_deck"
MATERIAL_RAIL_SIGN_RED = "ivanovo_rail_sign_red"
MATERIAL_RAIL_SIGN_WHITE = "ivanovo_rail_sign_white"
MATERIAL_RAIL_SIGNAL_DARK = "ivanovo_rail_signal_dark"
MATERIAL_RAIL_SIGNAL_LAMP = "ivanovo_rail_signal_lamp"

#: Rail cross-section dimensions (standard Russian R65 rail in metres)
RAIL_HEIGHT_M = 0.180
RAIL_HEAD_WIDTH_M = 0.075
RAIL_HEAD_HEIGHT_M = 0.045
RAIL_FOOT_WIDTH_M = 0.130

#: Sleeper (шпала) dimensions in metres (Russian concrete Ш1-1 / wooden standard)
SLEEPER_WIDTH_M = 2.70
SLEEPER_LENGTH_M = 0.25
SLEEPER_HEIGHT_M = 0.10
SLEEPER_PROTRUSION_M = 0.045
SLEEPER_SPACING_M = 0.60

#: Ballast prism cross-section dimensions (in metres)
BALLAST_TOP_HALF_WIDTH_M = 1.85
BALLAST_BOTTOM_HALF_WIDTH_M = 2.65
BALLAST_DEPTH_M = 0.42

#: Level crossing deck dimensions (in metres)
CROSSING_DECK_HALF_WIDTH_M = 1.35
CROSSING_DECK_THICKNESS_M = 0.08
CROSSING_DECK_RAISE_M = 0.015
CROSSING_RAIL_HEAD_PROTRUSION_M = 0.008
CROSSING_FLANGEWAY_WIDTH_M = 0.065
CROSSING_FLANGEWAY_DEPTH_M = 0.012
CROSSING_APRON_WIDTH_M = 0.45

#: Railway bridge dimensions (in metres)
RAIL_BRIDGE_DECK_THICKNESS_M = 0.85
RAIL_BRIDGE_PIER_SPACING_M = 22.0
RAIL_BRIDGE_GUARD_OFFSET_M = 0.22
RAIL_BRIDGE_MIN_ROAD_CLEAR_M = 5.2

#: Overhead catenary dimensions (in metres)
CATENARY_MAST_SPACING_M = 48.0
CATENARY_MAST_OFFSET_M = 3.10
CATENARY_MAST_HEIGHT_M = 8.20
CATENARY_CONTACT_WIRE_Z_M = 6.00
CATENARY_MESSENGER_WIRE_Z_M = 6.80

#: Default spatial sector size for batched railway DAE chunks, in metres.
DEFAULT_RAIL_CHUNK_SIZE_M = 800.0

#: Maximum segment length before resampling when terrain elevation sampling is active.
MAX_RAIL_RESAMPLE_STEP_M = 15.0

#: Torque3D LOD pixel sizes
RAIL_LOD0_DETAIL_PX = 200
RAIL_LOD1_DETAIL_PX = 40
RAIL_NULLDETAIL_PX = 4

_INT_RE = re.compile(r"-?\d+")
_FLOAT_RE = re.compile(r"-?\d+(?:[.,]\d+)?")

_Triangle = tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]

#: Default preview diffuse colors for COLLADA <library_effects>
_MATERIAL_DIFFUSE_RGBA: dict[str, tuple[float, float, float, float]] = {
    MATERIAL_RAIL_BALLAST: (0.48, 0.46, 0.44, 1.0),
    MATERIAL_RAIL_STEEL: (0.82, 0.84, 0.88, 1.0),
    MATERIAL_RAIL_STEEL_RUST: (0.42, 0.27, 0.19, 1.0),
    MATERIAL_RAIL_SLEEPER_CONCRETE: (0.64, 0.63, 0.60, 1.0),
    MATERIAL_RAIL_SLEEPER_WOOD: (0.32, 0.24, 0.18, 1.0),
    MATERIAL_RAIL_CONCRETE: (0.62, 0.62, 0.60, 1.0),
    MATERIAL_RAIL_CROSSING_DECK: (0.58, 0.59, 0.60, 1.0),
    MATERIAL_RAIL_SIGN_RED: (0.82, 0.11, 0.10, 1.0),
    MATERIAL_RAIL_SIGN_WHITE: (0.93, 0.93, 0.90, 1.0),
    MATERIAL_RAIL_SIGNAL_DARK: (0.15, 0.16, 0.17, 1.0),
    MATERIAL_RAIL_SIGNAL_LAMP: (0.95, 0.20, 0.12, 1.0),
}


# --------------------------------------------------------------------------- #
# Data Models
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Railway:
    """One OSM way interpreted as a railway or tram line, in world metres.

    Attributes:
        osm_id: The OSM way id.
        railway: Railway class (``rail``, ``light_rail``, ``tram``).
        points: (n, 2) centreline vertices in world metres.
        gauge_m: Track gauge in metres (defaults to 1.520m Russian gauge).
        electrified: Whether the track has overhead contact lines.
        bridge: Whether the way is on a bridge structure.
        tunnel: Whether the way is in a tunnel.
        layer: OSM layer integer.
        name: Name of the railway or line.
        service: Service tag (e.g. ``siding``, ``spur``, ``yard``).
        maxspeed_kph: Speed limit in km/h.
        priority: Priority for terrain grading corridors.
    """

    osm_id: int
    railway: str
    points: NDArray[np.float64]
    gauge_m: float = RUSSIAN_GAUGE_M
    electrified: bool = False
    bridge: bool = False
    tunnel: bool = False
    layer: int = 0
    name: str = ""
    service: str = ""
    maxspeed_kph: float = 80.0
    priority: int = 65

    @property
    def length_m(self) -> float:
        """Centreline length in metres."""
        if self.points.shape[0] < 2:
            return 0.0
        deltas = np.diff(self.points, axis=0)
        return float(np.hypot(deltas[:, 0], deltas[:, 1]).sum())


@dataclass(frozen=True, slots=True)
class RailwayPlatform:
    """Passenger railway platform extracted from OSM."""

    osm_id: int
    points: NDArray[np.float64]
    is_area: bool = False
    name: str = ""
    height_m: float = 0.55
    width_m: float = 3.2


@dataclass(frozen=True, slots=True)
class RailwayStation:
    """Railway station or halt POI extracted from OSM."""

    osm_id: int
    name: str
    kind: str  # "station" or "halt"
    position_xy: tuple[float, float]
    lon: float = 0.0
    lat: float = 0.0


@dataclass(frozen=True, slots=True)
class RailwaySignal:
    """Trackside railway signal extracted from OSM ``railway=signal``."""

    osm_id: int
    position_xy: tuple[float, float]
    tangent_xy: tuple[float, float] = (1.0, 0.0)
    kind: str = "main"


@dataclass(frozen=True, slots=True)
class LevelCrossingNode:
    """Road-railway grade crossing descriptor (OSM node or geometric intersection)."""

    position_xy: tuple[float, float]
    rail_tangent_xy: tuple[float, float] = (1.0, 0.0)
    road_tangent_xy: tuple[float, float] = (0.0, 1.0)
    road_half_width_m: float = 4.0
    track_count: int = 1
    has_barrier: bool = False
    has_lights: bool = True
    osm_id: int = 0
    road_highway: str = ""


@dataclass(frozen=True, slots=True)
class RailwaySwitch:
    """Detected railway switch / turnout junction."""

    position_xy: tuple[float, float]
    degree: int = 3
    osm_id: int = 0


@dataclass(slots=True)
class RailwayInfrastructure:
    """Extended railway infrastructure extracted from OSM alongside tracks."""

    platforms: list[RailwayPlatform] = field(default_factory=list)
    stations: list[RailwayStation] = field(default_factory=list)
    signals: list[RailwaySignal] = field(default_factory=list)
    level_crossings: list[LevelCrossingNode] = field(default_factory=list)
    switches: list[RailwaySwitch] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Parsing & Extraction
# --------------------------------------------------------------------------- #


def parse_gauge(value: str | None) -> float:
    """Parse track gauge tag into metres, defaulting to 1.520m (Russian standard)."""
    if not value:
        return RUSSIAN_GAUGE_M
    text = value.strip().lower()
    match = _FLOAT_RE.search(text)
    if not match:
        return RUSSIAN_GAUGE_M
    val = float(match.group().replace(",", "."))
    # Millimetres (e.g. 1520, 1524, 1435, 1000)
    if val > 100.0:
        return round(val / 1000.0, 3)
    # Metres (e.g. 1.52)
    if 0.5 <= val <= 3.0:
        return round(val, 3)
    return RUSSIAN_GAUGE_M


def _parse_electrified_tag(value: str | None) -> bool:
    """Return True ONLY when OSM explicitly confirms overhead electrification."""
    if not value:
        return False
    low = value.strip().lower()
    if low in {"no", "false", "0", "none", "diesel", "non-electrified"}:
        return False
    return is_truthy(low) or low in {"contact_line", "overhead", "rail", "yes"}


def extract_railways(
    osm: OsmData,
    projection: RegionProjection,
    *,
    clip_bounds: tuple[float, float, float, float] | None = None,
    min_length_m: float = 1.0,
) -> list[Railway]:
    """Extract railways and tram lines from parsed OSM data."""
    railways: list[Railway] = []
    valid_classes = {"rail", "light_rail", "tram"}

    for way in osm.ways:
        rw_class = way.tags.get("railway")
        if not rw_class or rw_class not in valid_classes:
            continue

        coords = osm.way_coords(way)
        if len(coords) < 2:
            continue

        lons = np.asarray([c[0] for c in coords], dtype=np.float64)
        lats = np.asarray([c[1] for c in coords], dtype=np.float64)
        xs, ys = projection.geo_to_world_array(lons, lats)
        points = np.column_stack((xs, ys))

        clipped = _clip_points(points, clip_bounds)
        if clipped is None:
            continue

        keep = np.ones(clipped.shape[0], dtype=bool)
        if clipped.shape[0] > 2:
            deltas = np.diff(clipped, axis=0)
            keep[1:] = np.hypot(deltas[:, 0], deltas[:, 1]) > 1e-6
        clipped = clipped[keep]
        if clipped.shape[0] < 2:
            continue

        gauge = parse_gauge(way.tags.get("gauge"))
        electrified = _parse_electrified_tag(way.tags.get("electrified"))
        layer_text = way.tags.get("layer") or "0"
        layer_match = _INT_RE.search(layer_text)

        speed_text = way.tags.get("maxspeed")
        maxspeed = 80.0
        if speed_text:
            match = _FLOAT_RE.search(speed_text)
            if match:
                maxspeed = float(match.group().replace(",", "."))

        rw = Railway(
            osm_id=way.id,
            railway=rw_class,
            points=clipped,
            gauge_m=gauge,
            electrified=electrified,
            bridge=is_truthy(way.tags.get("bridge")),
            tunnel=is_truthy(way.tags.get("tunnel")),
            layer=int(layer_match.group()) if layer_match else 0,
            name=way.tags.get("name", ""),
            service=way.tags.get("service", ""),
            maxspeed_kph=maxspeed,
            priority=65,
        )

        if rw.length_m >= min_length_m:
            railways.append(rw)

    return railways


def _point_in_bounds(
    px: float, py: float, clip_bounds: tuple[float, float, float, float] | None
) -> bool:
    if clip_bounds is None:
        return True
    x0, y0, x1, y1 = clip_bounds
    return x0 <= px <= x1 and y0 <= py <= y1


def _nearest_track_info(
    px: float,
    py: float,
    railways: Sequence[Railway],
    rail_tree: STRtree | None,
    max_dist_m: float,
) -> tuple[float, tuple[float, float], int]:
    """Return ``(distance_m, unit_tangent_xy, nearest_idx)`` to the closest railway."""
    if rail_tree is None or not railways:
        return float("inf"), (1.0, 0.0), -1
    hits = rail_tree.query(
        shapely_box(px - max_dist_m, py - max_dist_m, px + max_dist_m, py + max_dist_m)
    )
    best_dist = float("inf")
    best_tan = (1.0, 0.0)
    best_idx = -1
    for idx in hits:
        ri = int(idx)
        pts = railways[ri].points
        for k in range(pts.shape[0] - 1):
            ax, ay = float(pts[k, 0]), float(pts[k, 1])
            bx, by = float(pts[k + 1, 0]), float(pts[k + 1, 1])
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 <= 1e-9:
                dist = math.hypot(px - ax, py - ay)
                tan = (1.0, 0.0)
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
                dist = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
                inv = 1.0 / math.sqrt(l2)
                tan = (dx * inv, dy * inv)
            if dist < best_dist:
                best_dist = dist
                best_tan = tan
                best_idx = ri
    return best_dist, best_tan, best_idx


def detect_railway_switches(
    railways: Sequence[Railway],
    *,
    snap_tol_m: float = 0.8,
) -> list[RailwaySwitch]:
    """Detect topological switch / turnout junctions where >= 3 rail branches meet."""
    if not railways:
        return []

    inv_tol = 1.0 / max(0.1, snap_tol_m)
    buckets: dict[tuple[int, int], list[tuple[float, float, int]]] = {}

    for rw in railways:
        if rw.points.shape[0] < 2:
            continue
        for idx in (0, rw.points.shape[0] - 1):
            px, py = float(rw.points[idx, 0]), float(rw.points[idx, 1])
            key = (round(px * inv_tol), round(py * inv_tol))
            buckets.setdefault(key, []).append((px, py, rw.osm_id))

    # Also detect T-junctions where one way's endpoint hits another way's interior vertex
    for rw in railways:
        pts = rw.points
        if pts.shape[0] < 3:
            continue
        for i in range(1, pts.shape[0] - 1):
            px, py = float(pts[i, 0]), float(pts[i, 1])
            key = (round(px * inv_tol), round(py * inv_tol))
            if key in buckets:
                # Interior vertex contributes two incident segments on this way
                buckets[key].append((px, py, rw.osm_id))
                buckets[key].append((px, py, rw.osm_id))

    switches: list[RailwaySwitch] = []
    for entries in buckets.values():
        distinct_ways = {e[2] for e in entries}
        if len(entries) >= 3 and len(distinct_ways) >= 2:
            mx = sum(e[0] for e in entries) / len(entries)
            my = sum(e[1] for e in entries) / len(entries)
            switches.append(RailwaySwitch(position_xy=(mx, my), degree=len(entries)))

    return switches


def extract_railway_infrastructure(
    osm: OsmData,
    projection: RegionProjection,
    railways: Sequence[Railway],
    *,
    clip_bounds: tuple[float, float, float, float] | None = None,
) -> RailwayInfrastructure:
    """Extract platforms, stations, signals, level crossings, and switches from OSM."""
    infra = RailwayInfrastructure()
    valid_rws = [rw for rw in railways if rw.points.shape[0] >= 2]
    rail_tree = STRtree([LineString(rw.points) for rw in valid_rws]) if valid_rws else None

    # 1. Tagged nodes: level crossings, signals, stations/halts, switches
    for nid, tags in osm.node_tags.items():
        rw_tag = tags.get("railway", "")
        if rw_tag not in {"level_crossing", "signal", "station", "halt", "switch"}:
            continue
        coord = osm.nodes.get(nid)
        if coord is None:
            continue
        lon, lat = coord
        px, py = projection.geo_to_world(lon, lat)
        if not _point_in_bounds(px, py, clip_bounds):
            continue

        if rw_tag in {"station", "halt"}:
            infra.stations.append(
                RailwayStation(
                    osm_id=nid,
                    name=tags.get("name", ""),
                    kind=rw_tag,
                    position_xy=(px, py),
                    lon=lon,
                    lat=lat,
                )
            )
        elif rw_tag == "signal":
            dist, tan, _ = _nearest_track_info(px, py, valid_rws, rail_tree, max_dist_m=25.0)
            if dist <= 25.0 or not valid_rws:
                infra.signals.append(
                    RailwaySignal(
                        osm_id=nid,
                        position_xy=(px, py),
                        tangent_xy=tan,
                        kind=tags.get("railway:signal:main", "main"),
                    )
                )
        elif rw_tag == "level_crossing":
            _, tan, _ = _nearest_track_info(px, py, valid_rws, rail_tree, max_dist_m=20.0)
            barrier_val = (tags.get("crossing:barrier") or "").strip().lower()
            has_barrier = barrier_val in {"yes", "full", "half", "double_half", "gate"} or is_truthy(
                tags.get("supervised")
            )
            light_val = (tags.get("crossing:light") or "").strip().lower()
            has_lights = light_val != "no"
            infra.level_crossings.append(
                LevelCrossingNode(
                    position_xy=(px, py),
                    rail_tangent_xy=tan,
                    road_tangent_xy=(-tan[1], tan[0]),
                    road_half_width_m=4.0,
                    track_count=1,
                    has_barrier=has_barrier,
                    has_lights=has_lights,
                    osm_id=nid,
                )
            )
        elif rw_tag == "switch":
            infra.switches.append(RailwaySwitch(position_xy=(px, py), degree=3, osm_id=nid))

    # 2. Ways: railway platforms (railway=platform or public_transport=platform near rail)
    for way in osm.ways:
        rw_tag = way.tags.get("railway", "")
        pt_tag = way.tags.get("public_transport", "")
        is_rail_plat = rw_tag == "platform"
        is_pt_plat = pt_tag == "platform" and (
            is_truthy(way.tags.get("train"))
            or is_truthy(way.tags.get("railway"))
            or way.tags.get("network", "").lower() in {"ржд", "rzd"}
            or not is_truthy(way.tags.get("bus"))
        )
        if not (is_rail_plat or is_pt_plat):
            continue

        coords = osm.way_coords(way)
        if len(coords) < 2:
            continue
        lons = np.asarray([c[0] for c in coords], dtype=np.float64)
        lats = np.asarray([c[1] for c in coords], dtype=np.float64)
        xs, ys = projection.geo_to_world_array(lons, lats)
        pts = np.column_stack((xs, ys))

        mx = float(pts[:, 0].mean())
        my = float(pts[:, 1].mean())
        if not _point_in_bounds(mx, my, clip_bounds):
            continue

        # For generic public_transport=platform, require proximity to a railway track
        if not is_rail_plat and valid_rws:
            dist, _, _ = _nearest_track_info(mx, my, valid_rws, rail_tree, max_dist_m=35.0)
            if dist > 35.0:
                continue

        is_area = way.is_closed and pts.shape[0] >= 4
        if is_area:
            pts_clean = pts[:-1] if np.allclose(pts[0], pts[-1]) else pts
            if pts_clean.shape[0] < 3:
                continue
        else:
            clipped = _clip_points(pts, clip_bounds)
            if clipped is None or clipped.shape[0] < 2:
                continue
            pts_clean = clipped

        h_m = 0.55
        h_raw = way.tags.get("height")
        if h_raw:
            m = _FLOAT_RE.search(h_raw)
            if m:
                h_m = max(0.25, min(1.30, float(m.group().replace(",", "."))))

        w_m = 3.2
        w_raw = way.tags.get("width")
        if w_raw:
            m = _FLOAT_RE.search(w_raw)
            if m:
                w_m = max(1.5, min(12.0, float(m.group().replace(",", "."))))

        infra.platforms.append(
            RailwayPlatform(
                osm_id=way.id,
                points=pts_clean,
                is_area=is_area,
                name=way.tags.get("name", ""),
                height_m=h_m,
                width_m=w_m,
            )
        )

    # 3. Topological switches merged with OSM switch nodes
    topo_switches = detect_railway_switches(valid_rws)
    for sw in topo_switches:
        if not any(
            math.hypot(sw.position_xy[0] - ex.position_xy[0], sw.position_xy[1] - ex.position_xy[1]) < 3.0
            for ex in infra.switches
        ):
            infra.switches.append(sw)

    return infra


# --------------------------------------------------------------------------- #
# Elevation Smoothing, Chain-Connection & Parallel Track Detection
# --------------------------------------------------------------------------- #


def smooth_rail_grades(
    points: NDArray[np.float64],
    raw_z: NDArray[np.float64],
    max_grade: float = DEFAULT_MAX_RAIL_GRADE,
) -> NDArray[np.float64]:
    """Smooth longitudinal elevations along track to enforce maximum railway grade."""
    n = points.shape[0]
    smoothed = np.asarray(raw_z, dtype=np.float64).copy()
    if n == 0:
        return smoothed

    # Replace any non-finite samples before min/max sweeps so NaNs do not propagate
    finite_mask = np.isfinite(smoothed)
    if not np.all(finite_mask):
        if np.any(finite_mask):
            idx_all = np.arange(n, dtype=np.float64)
            smoothed = np.interp(idx_all, idx_all[finite_mask], smoothed[finite_mask])
        else:
            smoothed.fill(0.0)

    if n < 2:
        return smoothed

    deltas = np.diff(points[:, :2], axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])

    # Forward pass
    for i in range(1, n):
        ds = float(seg_lens[i - 1])
        max_dz = max_grade * ds
        smoothed[i] = min(smoothed[i], smoothed[i - 1] + max_dz)
        smoothed[i] = max(smoothed[i], smoothed[i - 1] - max_dz)

    # Backward pass
    for i in range(n - 2, -1, -1):
        ds = float(seg_lens[i])
        max_dz = max_grade * ds
        smoothed[i] = min(smoothed[i], smoothed[i + 1] + max_dz)
        smoothed[i] = max(smoothed[i], smoothed[i + 1] - max_dz)

    return smoothed


def _resample_polyline(
    pts: NDArray[np.float64], max_step_m: float = MAX_RAIL_RESAMPLE_STEP_M
) -> NDArray[np.float64]:
    """Subdivide long segments so terrain sampling follows undulations smoothly."""
    if pts.shape[0] < 2 or max_step_m <= 0.0:
        return pts
    out: list[tuple[float, float]] = [(float(pts[0, 0]), float(pts[0, 1]))]
    for i in range(pts.shape[0] - 1):
        x0, y0 = float(pts[i, 0]), float(pts[i, 1])
        x1, y1 = float(pts[i + 1, 0]), float(pts[i + 1, 1])
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len > max_step_m:
            steps = max(2, math.ceil(seg_len / max_step_m))
            for k in range(1, steps):
                t = k / steps
                out.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
        out.append((x1, y1))
    return np.asarray(out, dtype=np.float64)


def _make_ground_sampler_from_build(build: object | None) -> Callable[[float, float], float] | None:
    """Create a scalar ``(x, y) -> z`` ground sampler from a TerrainBuild object."""
    if build is None:
        return None
    from ivanovo2beam.roads.build import sample_points_z

    def _sampler(x: float, y: float) -> float:
        return float(sample_points_z(np.array([[x, y]], dtype=np.float64), build)[0])

    return _sampler


def _sample_points_batch(
    pts: NDArray[np.float64],
    ground_sampler: Callable[[float, float], float] | None,
    build: object | None,
) -> NDArray[np.float64]:
    """Sample terrain elevations for ``(n, 2)`` points, preferring vectorized build sampling."""
    if build is not None:
        from ivanovo2beam.roads.build import sample_points_z

        return np.asarray(sample_points_z(pts, build), dtype=np.float64)
    if ground_sampler is not None:
        return np.array([float(ground_sampler(float(p[0]), float(p[1]))) for p in pts], dtype=np.float64)
    return np.zeros(pts.shape[0], dtype=np.float64)


def chain_railways(
    railways: Sequence[Railway],
    *,
    snap_tol_m: float = 0.5,
) -> list[list[tuple[int, bool]]]:
    """Chain contiguous non-bridge, non-tunnel OSM railway ways at degree-2 seams.

    Returns a list of chains, where each chain is a sequence of ``(index, reversed)``
    tuples referencing ``railways``. Adjacent ways in a chain share exact endpoints
    and compatible class/layer so grade smoothing produces seamless Z continuity.
    """
    n = len(railways)
    if n == 0:
        return []

    inv_tol = 1.0 / max(0.05, snap_tol_m)
    # node_key -> list of (rw_idx, end_flag: 0=start, 1=end)
    endpoint_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    eligible = [
        i
        for i, rw in enumerate(railways)
        if rw.points.shape[0] >= 2 and not rw.bridge and not rw.tunnel
    ]

    for i in eligible:
        pts = railways[i].points
        k0 = (round(float(pts[0, 0]) * inv_tol), round(float(pts[0, 1]) * inv_tol))
        k1 = (round(float(pts[-1, 0]) * inv_tol), round(float(pts[-1, 1]) * inv_tol))
        endpoint_map.setdefault(k0, []).append((i, 0))
        endpoint_map.setdefault(k1, []).append((i, 1))

    # Build adjacency only across true degree-2 compatible seams (cos >= 0.5, i.e. <= 60 deg turn)
    adj: dict[tuple[int, int], tuple[int, int]] = {}
    for entries in endpoint_map.values():
        if len(entries) != 2:
            continue
        (i_a, end_a), (i_b, end_b) = entries
        if i_a == i_b:
            continue
        rw_a, rw_b = railways[i_a], railways[i_b]
        if rw_a.railway != rw_b.railway or rw_a.layer != rw_b.layer:
            continue
        # Outward unit vectors leaving the seam
        pa = rw_a.points
        pb = rw_b.points
        va = (pa[1] - pa[0]) if end_a == 0 else (pa[-2] - pa[-1])
        vb = (pb[1] - pb[0]) if end_b == 0 else (pb[-2] - pb[-1])
        la = float(math.hypot(va[0], va[1]))
        lb = float(math.hypot(vb[0], vb[1]))
        if la < 1e-6 or lb < 1e-6:
            continue
        # Opposite outward vectors mean straight-through continuation (dot <= -0.5)
        dot = float((va[0] * vb[0] + va[1] * vb[1]) / (la * lb))
        if dot > -0.5:
            continue
        adj[(i_a, end_a)] = (i_b, end_b)
        adj[(i_b, end_b)] = (i_a, end_a)

    visited: set[int] = set()
    chains: list[list[tuple[int, bool]]] = []

    def _walk(start_idx: int, start_rev: bool) -> list[tuple[int, bool]]:
        chain: list[tuple[int, bool]] = []
        curr_idx = start_idx
        curr_rev = start_rev
        while curr_idx not in visited:
            visited.add(curr_idx)
            chain.append((curr_idx, curr_rev))
            exit_end = 0 if curr_rev else 1
            nxt = adj.get((curr_idx, exit_end))
            if nxt is None:
                break
            nxt_idx, nxt_entry_end = nxt
            if nxt_idx in visited:
                break
            curr_idx = nxt_idx
            curr_rev = nxt_entry_end == 1
        return chain

    # Start from open chain ends first
    for i in eligible:
        if i in visited:
            continue
        has_start = (i, 0) in adj
        has_end = (i, 1) in adj
        if has_start and has_end:
            continue
        if has_start and not has_end:
            chains.append(_walk(i, True))
        else:
            chains.append(_walk(i, False))

    # Remaining closed loops
    for i in eligible:
        if i not in visited:
            chains.append(_walk(i, False))

    # Bridges and tunnels remain singleton chains
    for i in range(n):
        if i not in visited and railways[i].points.shape[0] >= 2:
            chains.append([(i, False)])

    return chains


def solve_railway_bridge_profile(
    railway: Railway,
    *,
    ground_sampler: Callable[[float, float], float] | None = None,
    build: object | None = None,
    water_network: Any | None = None,
    roads: Sequence[Road] | None = None,
    road_index: RoadCrossingIndex | None = None,
    end_z_hints: tuple[float | None, float | None] = (None, None),
    max_grade: float = DEFAULT_MAX_RAIL_GRADE,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute a smooth, water- and road-clearing 3D profile for a railway bridge."""
    from ivanovo2beam.roads.bridges import (
        _no_sag,
        _water_requirements_along,
        fit_theil_sen_approach,
    )

    pts = _resample_polyline(np.asarray(railway.points, dtype=np.float64), max_step_m=4.0)
    n = pts.shape[0]
    if n < 2:
        return pts, np.zeros(n, dtype=np.float64)

    sampler = ground_sampler if ground_sampler is not None else _make_ground_sampler_from_build(build)
    ground_z = _sample_points_batch(pts, sampler, build)

    deltas = np.diff(pts, axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])
    if total_len <= 1e-3:
        return pts, ground_z

    # Abutment heights from adjacent track seam hints or Theil-Sen behind bridgeheads
    if end_z_hints[0] is not None:
        z0 = float(end_z_hints[0])
    elif sampler is not None:
        t0 = (float(pts[0, 0] - pts[1, 0]), float(pts[0, 1] - pts[1, 1]))
        z0 = max(float(ground_z[0]), fit_theil_sen_approach((float(pts[0, 0]), float(pts[0, 1])), t0, sampler))
    else:
        z0 = float(ground_z[0])

    if end_z_hints[1] is not None:
        z1 = float(end_z_hints[1])
    elif sampler is not None:
        t1 = (float(pts[-1, 0] - pts[-2, 0]), float(pts[-1, 1] - pts[-2, 1]))
        z1 = max(float(ground_z[-1]), fit_theil_sen_approach((float(pts[-1, 0]), float(pts[-1, 1])), t1, sampler))
    else:
        z1 = float(ground_z[-1])

    # Clearance over rivers / water bodies
    water_req = _water_requirements_along(pts, water_network)

    # Clearance over underpassing at-grade roads
    road_req = np.full(n, -np.inf, dtype=np.float64)
    idx = road_index if road_index is not None else _get_road_crossing_index(roads)
    if idx is not None and idx.tree is not None:
        for k in range(n):
            if is_crossing_road((float(pts[k, 0]), float(pts[k, 1])), None, road_index=idx):
                road_req[k] = float(ground_z[k]) + RAIL_BRIDGE_MIN_ROAD_CLEAR_M

    req = np.maximum(water_req, road_req)
    # Also ensure interior span sits above terrain valley floor by at least 1.5 m tapered
    taper_len = max(min(total_len * 0.25, 12.0), 1.0)
    chord = z0 + (cum / total_len) * (z1 - z0)
    deck_z = chord.copy()

    for k in range(1, n - 1):
        d_end = float(min(cum[k], total_len - cum[k]))
        s = min(1.0, d_end / taper_len)
        smooth_s = s * s * (3.0 - 2.0 * s)
        min_clear = float(ground_z[k]) + 1.5 * smooth_s
        if np.isfinite(req[k]):
            min_clear = max(min_clear, float(req[k]))
        max_allowed = float(chord[k]) + max_grade * d_end + 1.5
        deck_z[k] = max(float(chord[k]), min(min_clear, max_allowed))

    # If water/road clearance requires lifting abutments slightly when uncoupled
    if np.any(np.isfinite(req)):
        for k in range(n):
            if np.isfinite(req[k]):
                if end_z_hints[0] is None:
                    z0 = max(z0, float(req[k]) - max_grade * float(cum[k]))
                if end_z_hints[1] is None:
                    z1 = max(z1, float(req[k]) - max_grade * float(total_len - cum[k]))
        chord = z0 + (cum / total_len) * (z1 - z0)
        deck_z = np.maximum(deck_z, chord)
        deck_z[0] = z0
        deck_z[-1] = z1

    if n > 3:
        deck_z = np.maximum(_no_sag(cum, deck_z), deck_z)
        deck_z[0] = z0
        deck_z[-1] = z1
        deck_z = smooth_rail_grades(pts, deck_z, max_grade=max(max_grade, abs(z1 - z0) / total_len + 0.005))
        deck_z[0] = z0
        deck_z[-1] = z1

    return pts, deck_z


def compute_network_rail_profiles(
    railways: Sequence[Railway],
    *,
    ground_sampler: Callable[[float, float], float] | None = None,
    build: object | None = None,
    water_network: Any | None = None,
    roads: Sequence[Road] | None = None,
    road_index: RoadCrossingIndex | None = None,
    max_grade: float = DEFAULT_MAX_RAIL_GRADE,
    resample_step_m: float = MAX_RAIL_RESAMPLE_STEP_M,
) -> dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Compute chain-smoothed, seam-locked ``(pts, z)`` profiles for all railways.

    Contiguous OSM railway ways are chained before grade smoothing so adjacent
    segments share exact seam Z with zero vertical steps. Degree >= 3 switches
    are locked to their mean junction elevation, and bridges are solved with
    connected abutment elevations plus river/road clearance.
    """
    profiles: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    if not railways:
        return profiles

    has_elev = ground_sampler is not None or build is not None
    chains = chain_railways(railways)

    # First pass: smooth all non-bridge chains
    bridge_indices: list[int] = []
    endpoint_z_buckets: dict[tuple[int, int], list[float]] = {}
    inv_tol = 2.0  # 0.5 m snap

    for chain in chains:
        if len(chain) == 1 and railways[chain[0][0]].bridge:
            bridge_indices.append(chain[0][0])
            continue

        # Assemble combined chain polyline (optionally resampled when elevation data exists)
        seg_arrays: list[NDArray[np.float64]] = []
        slices: list[tuple[int, bool, int, int]] = []
        cursor = 0
        for pos_in_chain, (rw_idx, rev) in enumerate(chain):
            rw = railways[rw_idx]
            p = rw.points[::-1].copy() if rev else rw.points.copy()
            if has_elev and resample_step_m > 0.0:
                p = _resample_polyline(p, max_step_m=resample_step_m)
            if pos_in_chain > 0 and seg_arrays:
                # Share seam vertex with previous segment
                start_i = cursor - 1
                seg_arrays.append(p[1:])
                cursor += p.shape[0] - 1
                slices.append((rw_idx, rev, start_i, cursor))
            else:
                start_i = cursor
                seg_arrays.append(p)
                cursor += p.shape[0]
                slices.append((rw_idx, rev, start_i, cursor))

        if not seg_arrays:
            continue
        chain_pts = np.vstack(seg_arrays)
        if has_elev:
            raw_z = _sample_points_batch(chain_pts, ground_sampler, build)
            total_len = float(np.hypot(*np.diff(chain_pts, axis=0).T).sum()) if chain_pts.shape[0] >= 2 else 0.0
            eff_grade = (
                min(max_grade, PREFERRED_MAINLINE_RAIL_GRADE)
                if total_len >= 400.0
                else max_grade
            )
            chain_z = smooth_rail_grades(chain_pts, raw_z, max_grade=eff_grade)
            # Enforce hard cap if needed
            chain_z = smooth_rail_grades(chain_pts, chain_z, max_grade=max_grade)
        else:
            chain_z = np.zeros(chain_pts.shape[0], dtype=np.float64)

        for rw_idx, rev, s_i, e_i in slices:
            sub_pts = chain_pts[s_i:e_i].copy()
            sub_z = chain_z[s_i:e_i].copy()
            if rev:
                sub_pts = sub_pts[::-1].copy()
                sub_z = sub_z[::-1].copy()
            profiles[railways[rw_idx].osm_id] = (sub_pts, sub_z)
            # Record endpoints for junction locking & bridge abutments
            for end_idx in (0, -1):
                k = (round(float(sub_pts[end_idx, 0]) * inv_tol), round(float(sub_pts[end_idx, 1]) * inv_tol))
                endpoint_z_buckets.setdefault(k, []).append(float(sub_z[end_idx]))

    # Lock shared switch / junction endpoints to exact consensus Z (tapered over 12m)
    junction_z: dict[tuple[int, int], float] = {
        k: sum(zs) / len(zs) for k, zs in endpoint_z_buckets.items() if len(zs) >= 2
    }
    if junction_z:
        for rw_id, (sub_pts, sub_z) in list(profiles.items()):
            if sub_pts.shape[0] < 2:
                continue
            modified = False
            deltas = np.diff(sub_pts, axis=0)
            cum = np.concatenate(([0.0], np.cumsum(np.hypot(deltas[:, 0], deltas[:, 1]))))
            total_l = float(cum[-1])
            for end_idx, is_start in ((0, True), (-1, False)):
                k = (round(float(sub_pts[end_idx, 0]) * inv_tol), round(float(sub_pts[end_idx, 1]) * inv_tol))
                target = junction_z.get(k)
                if target is None:
                    continue
                dz = target - float(sub_z[end_idx])
                if abs(dz) <= 1e-4:
                    continue
                modified = True
                blend_len = min(15.0, max(total_l * 0.45, 1.0))
                for i in range(sub_pts.shape[0]):
                    d = float(cum[i]) if is_start else float(total_l - cum[i])
                    if d < blend_len:
                        w = 1.0 - d / blend_len
                        sub_z[i] += dz * (w * w * (3.0 - 2.0 * w))
            if modified:
                profiles[rw_id] = (sub_pts, sub_z)

    # Second pass: solve railway bridges using connected embankment Z hints
    for b_idx in bridge_indices:
        rw = railways[b_idx]
        p0, p1 = rw.points[0], rw.points[-1]
        k0 = (round(float(p0[0]) * inv_tol), round(float(p0[1]) * inv_tol))
        k1 = (round(float(p1[0]) * inv_tol), round(float(p1[1]) * inv_tol))
        h0 = (sum(endpoint_z_buckets[k0]) / len(endpoint_z_buckets[k0])) if k0 in endpoint_z_buckets else None
        h1 = (sum(endpoint_z_buckets[k1]) / len(endpoint_z_buckets[k1])) if k1 in endpoint_z_buckets else None
        b_pts, b_z = solve_railway_bridge_profile(
            rw,
            ground_sampler=ground_sampler,
            build=build,
            water_network=water_network,
            roads=roads,
            road_index=road_index,
            end_z_hints=(h0, h1),
            max_grade=max_grade,
        )
        profiles[rw.osm_id] = (b_pts, b_z)

    return profiles


def compute_parallel_ballast_widths(
    railway: Railway,
    pts: NDArray[np.float64],
    normals: NDArray[np.float64],
    all_railways: Sequence[Railway] | None,
    *,
    rail_tree: STRtree | None = None,
    switch_points: Sequence[tuple[float, float]] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Compute per-vertex clamped ballast half-widths ``(l_top, r_top, l_bot, r_bot, near_switch)``.

    Prevents overlapping ballast skirts and z-fighting on Russian parallel double
    tracks (4.1–4.5 m track centers) and suppresses conflicting ballast slopes
    around railway switches/turnouts.
    """
    n = pts.shape[0]
    l_top = np.full(n, BALLAST_TOP_HALF_WIDTH_M, dtype=np.float64)
    r_top = np.full(n, BALLAST_TOP_HALF_WIDTH_M, dtype=np.float64)
    l_bot = np.full(n, BALLAST_BOTTOM_HALF_WIDTH_M, dtype=np.float64)
    r_bot = np.full(n, BALLAST_BOTTOM_HALF_WIDTH_M, dtype=np.float64)
    near_switch = np.zeros(n, dtype=np.bool_)

    if switch_points:
        sw_arr = np.asarray(switch_points, dtype=np.float64)
        for i in range(n):
            d = np.hypot(sw_arr[:, 0] - pts[i, 0], sw_arr[:, 1] - pts[i, 1])
            if float(d.min()) <= 6.0:
                near_switch[i] = True

    if not all_railways or len(all_railways) < 2:
        return l_top, r_top, l_bot, r_bot, near_switch

    tree = rail_tree if rail_tree is not None else STRtree([LineString(r.points) for r in all_railways if r.points.shape[0] >= 2])
    min_x, max_x = float(pts[:, 0].min()) - 6.0, float(pts[:, 0].max()) + 6.0
    min_y, max_y = float(pts[:, 1].min()) - 6.0, float(pts[:, 1].max()) + 6.0
    cand_indices = [int(idx) for idx in tree.query(shapely_box(min_x, min_y, max_x, max_y))]

    neighbors = [
        all_railways[ci]
        for ci in cand_indices
        if ci < len(all_railways)
        and all_railways[ci].osm_id != railway.osm_id
        and all_railways[ci].points.shape[0] >= 2
        and not all_railways[ci].tunnel
    ]
    if not neighbors:
        return l_top, r_top, l_bot, r_bot, near_switch

    for i in range(n):
        px, py = float(pts[i, 0]), float(pts[i, 1])
        nx, ny = float(normals[i, 0]), float(normals[i, 1])
        tx, ty = ny, -nx  # unit tangent along track (since N = (-ty, tx))

        for nb in neighbors:
            npts = nb.points
            if (
                px < float(npts[:, 0].min()) - 5.5
                or px > float(npts[:, 0].max()) + 5.5
                or py < float(npts[:, 1].min()) - 5.5
                or py > float(npts[:, 1].max()) + 5.5
            ):
                continue
            for k in range(npts.shape[0] - 1):
                ax, ay = float(npts[k, 0]), float(npts[k, 1])
                bx, by = float(npts[k + 1, 0]), float(npts[k + 1, 1])
                dx, dy = bx - ax, by - ay
                l2 = dx * dx + dy * dy
                if l2 <= 1e-9:
                    continue
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
                qx, qy = ax + t * dx, ay + t * dy
                vx, vy = qx - px, qy - py
                dist = math.hypot(vx, vy)
                if dist < 0.3 or dist > 5.2:
                    continue
                inv_l = 1.0 / math.sqrt(l2)
                cos_ang = abs((dx * inv_l) * tx + (dy * inv_l) * ty)
                if cos_ang < 0.70:
                    if dist < 3.5:
                        near_switch[i] = True
                    continue
                # Signed lateral offset along +N (r side is +N, l side is -N)
                lat = vx * nx + vy * ny
                half_d = 0.5 * dist
                clamped_bot = max(railway.gauge_m * 0.5 + 0.15, min(BALLAST_BOTTOM_HALF_WIDTH_M, half_d - 0.03))
                clamped_top = max(railway.gauge_m * 0.5 + 0.12, min(BALLAST_TOP_HALF_WIDTH_M, half_d - 0.10))
                if lat > 0.0:
                    r_bot[i] = min(r_bot[i], clamped_bot)
                    r_top[i] = min(r_top[i], clamped_top)
                else:
                    l_bot[i] = min(l_bot[i], clamped_bot)
                    l_top[i] = min(l_top[i], clamped_top)

    return l_top, r_top, l_bot, r_bot, near_switch


def railways_to_corridors(
    railways: Sequence[Railway],
    *,
    build: object | None = None,
    ground_sampler: Callable[[float, float], float] | None = None,
    ballast_half_width_m: float = 2.5,
    corridor_half_width_m: float = 7.0,
    corridor_priority: int = 40,
    max_grade: float = DEFAULT_MAX_RAIL_GRADE,
) -> list[RoadCorridor]:
    """Build terrain corridors for railways with gravel ballast and chain-smoothed grades.

    Street-running tramways (``railway == "tram"``) are skipped so they do not
    overwrite paved city streets with gravel embankments.
    Parallel double tracks (4.1–4.5 m spacing) have trimmed embankment half-widths
    so adjacent corridors grade smoothly without double-track overlap ridges.
    """
    from ivanovo2beam.terrain.builder import RoadCorridor

    non_tram = [rw for rw in railways if rw.railway != "tram" and rw.points.shape[0] >= 2]
    if not non_tram:
        return []

    profiles: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    if build is not None or ground_sampler is not None:
        try:
            profiles = compute_network_rail_profiles(
                non_tram,
                ground_sampler=ground_sampler,
                build=build,
                max_grade=max_grade,
                resample_step_m=0.0,  # preserve corridor vertex density unless terrain needs smoothing
            )
        except (AttributeError, IndexError, TypeError, ValueError):  # pragma: no cover
            profiles = {}

    rail_tree = STRtree([LineString(rw.points) for rw in non_tram]) if len(non_tram) >= 2 else None
    corridors: list[RoadCorridor] = []

    for rw in non_tram:
        pts = rw.points
        surface_z: NDArray[np.float64] | None = None
        if not (rw.bridge or rw.tunnel) and rw.osm_id in profiles:
            p_pts, p_z = profiles[rw.osm_id]
            pts = p_pts
            surface_z = p_z

        # Trim corridor half-width slightly when closely flanked by a parallel double track
        eff_ballast_hw = ballast_half_width_m
        if rail_tree is not None and not (rw.bridge or rw.tunnel):
            mid = pts[pts.shape[0] // 2]
            hits = rail_tree.query(shapely_box(mid[0] - 5.5, mid[1] - 5.5, mid[0] + 5.5, mid[1] + 5.5))
            for h in hits:
                other = non_tram[int(h)]
                if other.osm_id == rw.osm_id:
                    continue
                d_min = float(LineString(other.points).distance(LineString(pts)))
                if 2.2 <= d_min <= 5.0:
                    eff_ballast_hw = min(eff_ballast_hw, max(1.6, 0.5 * d_min - 0.05))
                    break

        corridors.append(
            RoadCorridor(
                points=pts,
                half_width_m=eff_ballast_hw,
                corridor_half_width_m=corridor_half_width_m,
                priority=min(rw.priority, corridor_priority),
                surface_z=surface_z,
                grade_terrain=not (rw.bridge or rw.tunnel),
                material_key="Gravel",
                shoulder_material_key="Dirt",
                key=f"railway_way{rw.osm_id}",
            )
        )
    return corridors


# --------------------------------------------------------------------------- #
# 3D Mesh Container
# --------------------------------------------------------------------------- #


def _quad_face_normal(
    v0: tuple[float, float, float],
    v1: tuple[float, float, float],
    v2: tuple[float, float, float],
    fallback: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> tuple[float, float, float]:
    """Compute unit outward normal for a CCW quad ``(v0, v1, v2, v3)``."""
    ax, ay, az = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
    bx, by, bz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
    nx = ay * bz - az * by
    ny = az * bx - ax * bz
    nz = ax * by - ay * bx
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length < 1e-9 or not math.isfinite(length):
        return fallback
    return (nx / length, ny / length, nz / length)


def _is_valid_vec3(v: tuple[float, float, float]) -> bool:
    return math.isfinite(v[0]) and math.isfinite(v[1]) and math.isfinite(v[2])


@dataclass(slots=True)
class RailwayMesh:
    """Multi-material 3D mesh container for procedural railway tracks & structures."""

    positions: list[tuple[float, float, float]] = field(default_factory=list)
    normals: list[tuple[float, float, float]] = field(default_factory=list)
    uvs: list[tuple[float, float]] = field(default_factory=list)
    # Primary legacy material lists kept directly for full backward compatibility
    ballast_triangles: list[_Triangle] = field(default_factory=list)
    steel_triangles: list[_Triangle] = field(default_factory=list)
    # Additional PBR materials (sleepers, rusted web, concrete bridges, crossing deck, signs, signals)
    material_triangles: dict[str, list[_Triangle]] = field(default_factory=dict)

    def _bucket(self, material: str) -> list[_Triangle]:
        if material == MATERIAL_RAIL_BALLAST:
            return self.ballast_triangles
        if material == MATERIAL_RAIL_STEEL:
            return self.steel_triangles
        return self.material_triangles.setdefault(material, [])

    @property
    def triangle_count(self) -> int:
        """Total triangle count across all material slots."""
        return (
            len(self.ballast_triangles)
            + len(self.steel_triangles)
            + sum(len(tris) for tris in self.material_triangles.values())
        )

    def all_material_groups(self) -> dict[str, list[_Triangle]]:
        """Return mapping of material_name -> triangle list for all populated materials."""
        groups: dict[str, list[_Triangle]] = {}
        if self.ballast_triangles:
            groups[MATERIAL_RAIL_BALLAST] = self.ballast_triangles
        if self.steel_triangles:
            groups[MATERIAL_RAIL_STEEL] = self.steel_triangles
        for mat, tris in self.material_triangles.items():
            if tris:
                groups[mat] = tris
        return groups

    def add_triangle(
        self,
        v0: tuple[float, float, float],
        v1: tuple[float, float, float],
        v2: tuple[float, float, float],
        n: tuple[float, float, float],
        material: str,
        uv0: tuple[float, float] = (0.0, 0.0),
        uv1: tuple[float, float] = (1.0, 0.0),
        uv2: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        """Add a single non-degenerate triangle with specified material."""
        if not (_is_valid_vec3(v0) and _is_valid_vec3(v1) and _is_valid_vec3(v2) and _is_valid_vec3(n)):
            return
        ax, ay, az = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        bx, by, bz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        cx = ay * bz - az * by
        cy = az * bx - ax * bz
        cz = ax * by - ay * bx
        if cx * cx + cy * cy + cz * cz < 1e-12:
            return
        idx = len(self.positions)
        self.positions.extend([v0, v1, v2])
        self.normals.extend([n, n, n])
        self.uvs.extend([uv0, uv1, uv2])
        tri: _Triangle = ((idx, idx, idx), (idx + 1, idx + 1, idx + 1), (idx + 2, idx + 2, idx + 2))
        self._bucket(material).append(tri)

    def add_quad(
        self,
        v0: tuple[float, float, float],
        v1: tuple[float, float, float],
        v2: tuple[float, float, float],
        v3: tuple[float, float, float],
        n: tuple[float, float, float],
        material: str,
        uv0: tuple[float, float] = (0.0, 0.0),
        uv1: tuple[float, float] = (1.0, 0.0),
        uv2: tuple[float, float] = (1.0, 1.0),
        uv3: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        """Add a quad split into 2 CCW triangles with specified material."""
        if not (
            _is_valid_vec3(v0)
            and _is_valid_vec3(v1)
            and _is_valid_vec3(v2)
            and _is_valid_vec3(v3)
            and _is_valid_vec3(n)
        ):
            return
        # Check non-degeneracy
        ax, ay, az = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        bx, by, bz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        cx1 = ay * bz - az * by
        cy1 = az * bx - ax * bz
        cz1 = ax * by - ay * bx
        dx, dy, dz = v3[0] - v0[0], v3[1] - v0[1], v3[2] - v0[2]
        cx2 = by * dz - bz * dy
        cy2 = bz * dx - bx * dz
        cz2 = bx * dy - by * dx
        ok1 = cx1 * cx1 + cy1 * cy1 + cz1 * cz1 >= 1e-12
        ok2 = cx2 * cx2 + cy2 * cy2 + cz2 * cz2 >= 1e-12
        if not (ok1 or ok2):
            return
        idx = len(self.positions)
        self.positions.extend([v0, v1, v2, v3])
        self.normals.extend([n, n, n, n])
        self.uvs.extend([uv0, uv1, uv2, uv3])
        bucket = self._bucket(material)
        if ok1:
            bucket.append(((idx, idx, idx), (idx + 1, idx + 1, idx + 1), (idx + 2, idx + 2, idx + 2)))
        if ok2:
            bucket.append(((idx, idx, idx), (idx + 2, idx + 2, idx + 2), (idx + 3, idx + 3, idx + 3)))

    def add_box(
        self,
        c000: tuple[float, float, float],
        c100: tuple[float, float, float],
        c110: tuple[float, float, float],
        c010: tuple[float, float, float],
        c001: tuple[float, float, float],
        c101: tuple[float, float, float],
        c111: tuple[float, float, float],
        c011: tuple[float, float, float],
        material: str,
        *,
        skip_bottom: bool = False,
        skip_v_ends: bool = False,
        uv_scale: float = 0.5,
    ) -> None:
        """Add a 6-sided (or leaner with ``skip_bottom``/``skip_v_ends``) solid box with metric UVs."""
        faces = [
            (c001, c101, c111, c011, (0.0, 0.0, 1.0)),
        ]
        if not skip_v_ends:
            faces.append((c000, c100, c101, c001, (0.0, -1.0, 0.0)))
            faces.append((c110, c010, c011, c111, (0.0, 1.0, 0.0)))
        faces.append((c010, c000, c001, c011, (-1.0, 0.0, 0.0)))
        faces.append((c100, c110, c111, c101, (1.0, 0.0, 0.0)))
        if not skip_bottom:
            faces.append((c000, c010, c110, c100, (0.0, 0.0, -1.0)))
        for v0, v1, v2, v3, fallback in faces:
            u_len = math.hypot(v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]) * uv_scale
            v_len = math.hypot(v3[0] - v0[0], v3[1] - v0[1], v3[2] - v0[2]) * uv_scale
            self.add_quad(
                v0,
                v1,
                v2,
                v3,
                _quad_face_normal(v0, v1, v2, fallback),
                material,
                (0.0, 0.0),
                (u_len, 0.0),
                (u_len, v_len),
                (0.0, v_len),
            )

    def add_oriented_box(
        self,
        center: tuple[float, float, float],
        u_dir: tuple[float, float, float],
        v_dir: tuple[float, float, float],
        w_dir: tuple[float, float, float],
        half_u: float,
        half_v: float,
        half_w: float,
        material: str,
        *,
        skip_bottom: bool = False,
        skip_v_ends: bool = False,
        uv_scale: float = 0.5,
    ) -> None:
        """Add an oriented box from a right-handed basis ``(u_dir, v_dir, w_dir)``."""
        ux, uy, uz = u_dir
        vx, vy, vz = v_dir
        wx, wy, wz = w_dir
        # Ensure strictly right-handed frame so all 6 faces have outward normals
        det = (uy * vz - uz * vy) * wx + (uz * vx - ux * vz) * wy + (ux * vy - uy * vx) * wz
        if det < 0.0:
            vx, vy, vz = -vx, -vy, -vz
        cx, cy, cz = center

        def _pt(su: float, sv: float, sw: float) -> tuple[float, float, float]:
            return (
                cx + su * half_u * ux + sv * half_v * vx + sw * half_w * wx,
                cy + su * half_u * uy + sv * half_v * vy + sw * half_w * wy,
                cz + su * half_u * uz + sv * half_v * vz + sw * half_w * wz,
            )

        self.add_box(
            _pt(-1, -1, -1),
            _pt(1, -1, -1),
            _pt(1, 1, -1),
            _pt(-1, 1, -1),
            _pt(-1, -1, 1),
            _pt(1, -1, 1),
            _pt(1, 1, 1),
            _pt(-1, 1, 1),
            material,
            skip_bottom=skip_bottom,
            skip_v_ends=skip_v_ends,
            uv_scale=uv_scale,
        )

    def merge(self, other: RailwayMesh, *, offset_xy: tuple[float, float] = (0.0, 0.0)) -> None:
        """Append another ``RailwayMesh`` into this mesh, subtracting ``offset_xy``."""
        if not other.positions:
            return
        base = len(self.positions)
        ox, oy = float(offset_xy[0]), float(offset_xy[1])
        if ox == 0.0 and oy == 0.0:
            self.positions.extend(other.positions)
        else:
            self.positions.extend((p[0] - ox, p[1] - oy, p[2]) for p in other.positions)
        self.normals.extend(other.normals)
        self.uvs.extend(other.uvs)

        def _shift(tris: list[_Triangle]) -> list[_Triangle]:
            return [
                (
                    (v0 + base, n0 + base, uv0 + base),
                    (v1 + base, n1 + base, uv1 + base),
                    (v2 + base, n2 + base, uv2 + base),
                )
                for (v0, n0, uv0), (v1, n1, uv1), (v2, n2, uv2) in tris
            ]

        if other.ballast_triangles:
            self.ballast_triangles.extend(_shift(other.ballast_triangles))
        if other.steel_triangles:
            self.steel_triangles.extend(_shift(other.steel_triangles))
        for mat, tris in other.material_triangles.items():
            if tris:
                self.material_triangles.setdefault(mat, []).extend(_shift(tris))


# --------------------------------------------------------------------------- #
# Road Crossing Spatial Index & Detection
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class RoadCrossingIndex:
    """Spatial index over active at-grade roads for fast crossing queries."""

    roads: tuple[Road, ...]
    bboxes: NDArray[np.float64]
    max_pad_m: float
    tree: STRtree | None

    @classmethod
    def from_roads(cls, roads: Sequence[Road] | None) -> RoadCrossingIndex:
        """Precompute bounding boxes and an ``STRtree`` for at-grade roads."""
        if not roads:
            return cls(roads=(), bboxes=np.empty((0, 4), dtype=np.float64), max_pad_m=0.0, tree=None)

        active: list[Road] = []
        geoms: list[LineString] = []
        bbox_rows: list[tuple[float, float, float, float]] = []
        max_pad = 0.0

        for road in roads:
            if not road.drivable or road.tunnel or road.bridge or road.points.shape[0] < 2:
                continue
            pts = road.points
            min_x = float(pts[:, 0].min())
            max_x = float(pts[:, 0].max())
            min_y = float(pts[:, 1].min())
            max_y = float(pts[:, 1].max())
            active.append(road)
            geoms.append(LineString(pts))
            bbox_rows.append((min_x, min_y, max_x, max_y))
            pad = float(road.half_width_m + 1.5)
            if pad > max_pad:
                max_pad = pad

        if not active:
            return cls(roads=(), bboxes=np.empty((0, 4), dtype=np.float64), max_pad_m=0.0, tree=None)

        return cls(
            roads=tuple(active),
            bboxes=np.asarray(bbox_rows, dtype=np.float64),
            max_pad_m=max_pad,
            tree=STRtree(geoms),
        )

    def query_point(self, px: float, py: float, extra_pad_m: float = 0.0) -> list[int]:
        """Return candidate road indices whose buffered bounds contain ``(px, py)``."""
        if self.tree is None:
            return []
        pad = self.max_pad_m + extra_pad_m
        hits = self.tree.query(shapely_box(px - pad, py - pad, px + pad, py + pad))
        return [int(idx) for idx in hits]

    def query_box(self, min_x: float, min_y: float, max_x: float, max_y: float) -> list[int]:
        """Return candidate road indices intersecting a query bounding box."""
        if self.tree is None:
            return []
        pad = self.max_pad_m
        hits = self.tree.query(shapely_box(min_x - pad, min_y - pad, max_x + pad, max_y + pad))
        return [int(idx) for idx in hits]

    def min_clearance_to_carriageway(self, px: float, py: float) -> float:
        """Return signed clearance from ``(px, py)`` to nearest road carriageway edge.

        Negative values lie inside a drivable lane; positive values are outside.
        """
        if self.tree is None:
            return float("inf")
        best = float("inf")
        for road_i in self.query_point(px, py, extra_pad_m=4.0):
            road = self.roads[road_i]
            r_pts = road.points
            min_d = float("inf")
            for k in range(r_pts.shape[0] - 1):
                ax, ay = float(r_pts[k, 0]), float(r_pts[k, 1])
                bx, by = float(r_pts[k + 1, 0]), float(r_pts[k + 1, 1])
                dx, dy = bx - ax, by - ay
                l2 = dx * dx + dy * dy
                if l2 <= 1e-8:
                    dist = math.hypot(px - ax, py - ay)
                else:
                    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
                    dist = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
                if dist < min_d:
                    min_d = dist
            clearance = min_d - float(road.half_width_m)
            if clearance < best:
                best = clearance
        return best


_CROSSING_INDEX_CACHE: dict[int, tuple[tuple[int, ...], RoadCrossingIndex]] = {}


def _get_road_crossing_index(roads: Sequence[Road] | None) -> RoadCrossingIndex | None:
    """Return a cached :class:`RoadCrossingIndex` for ``roads`` when possible."""
    if not roads:
        return None
    sig = tuple(id(r) for r in roads)
    key = id(roads)
    cached = _CROSSING_INDEX_CACHE.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1]
    index = RoadCrossingIndex.from_roads(roads)
    if len(_CROSSING_INDEX_CACHE) >= 4:
        _CROSSING_INDEX_CACHE.clear()
    _CROSSING_INDEX_CACHE[key] = (sig, index)
    return index


def is_crossing_road(
    point: tuple[float, float],
    roads: Sequence[Road] | None,
    *,
    road_index: RoadCrossingIndex | None = None,
) -> bool:
    """Check whether a 2D point lies within an at-grade intersecting road carriageway."""
    idx = road_index if road_index is not None else _get_road_crossing_index(roads)
    if idx is None or idx.tree is None:
        return False
    px, py = point
    for road_i in idx.query_point(px, py):
        road = idx.roads[road_i]
        pad = road.half_width_m + 0.5
        min_x, min_y, max_x, max_y = idx.bboxes[road_i]
        if px < min_x - pad or px > max_x + pad or py < min_y - pad or py > max_y + pad:
            continue
        r_pts = road.points
        min_dist = float("inf")
        for k in range(r_pts.shape[0] - 1):
            ax, ay = float(r_pts[k, 0]), float(r_pts[k, 1])
            bx, by = float(r_pts[k + 1, 0]), float(r_pts[k + 1, 1])
            dx, dy = bx - ax, by - ay
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq <= 1e-8:
                dist = math.hypot(px - ax, py - ay)
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
                dist = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
            if dist < min_dist:
                min_dist = dist
        if min_dist <= pad + 1e-3:
            return True
    return False


def _segment_road_crossing_ts(
    p0: tuple[float, float],
    p1: tuple[float, float],
    roads: Sequence[Road] | None,
    *,
    road_index: RoadCrossingIndex | None = None,
) -> list[float]:
    """Find parameter values ``t in (0, 1)`` where segment ``p0->p1`` enters/exits road corridors."""
    idx = road_index if road_index is not None else _get_road_crossing_index(roads)
    if idx is None or idx.tree is None:
        return []

    ax, ay = p0
    bx, by = p1
    sx, sy = bx - ax, by - ay
    seg_len = math.hypot(sx, sy)
    if seg_len < 1e-6:
        return []

    min_x, max_x = min(ax, bx), max(ax, bx)
    min_y, max_y = min(ay, by), max(ay, by)

    ts: list[float] = []
    for road_i in idx.query_box(min_x, min_y, max_x, max_y):
        road = idx.roads[road_i]
        pad = road.half_width_m + 0.5
        r_min_x, r_min_y, r_max_x, r_max_y = idx.bboxes[road_i]
        if r_max_x < min_x - pad or r_min_x > max_x + pad:
            continue
        if r_max_y < min_y - pad or r_min_y > max_y + pad:
            continue

        r_pts = road.points
        pad_t = pad / seg_len
        for k in range(r_pts.shape[0] - 1):
            cx, cy = float(r_pts[k, 0]), float(r_pts[k, 1])
            dx, dy = float(r_pts[k + 1, 0]), float(r_pts[k + 1, 1])
            rx, ry = dx - cx, dy - cy
            denom = sx * ry - sy * rx
            if abs(denom) < 1e-9:
                continue
            qpx, qpy = cx - ax, cy - ay
            t = (qpx * ry - qpy * rx) / denom
            u = (qpx * sy - qpy * sx) / denom
            if -0.05 <= u <= 1.05 and -pad_t <= t <= 1.0 + pad_t:
                for cand in (t - pad_t, t, t + pad_t):
                    if 1e-3 < cand < 1.0 - 1e-3:
                        ts.append(cand)
    return sorted(ts)


def _subdivide_at_road_crossings(
    pts: NDArray[np.float64],
    base_z: NDArray[np.float64],
    roads: Sequence[Road] | None,
    *,
    road_index: RoadCrossingIndex | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Insert intermediate vertices around road intersections so crossings sit flush."""
    idx = road_index if road_index is not None else _get_road_crossing_index(roads)
    if idx is None or idx.tree is None or pts.shape[0] < 2:
        return pts, base_z

    out_pts: list[tuple[float, float]] = [(float(pts[0, 0]), float(pts[0, 1]))]
    out_z: list[float] = [float(base_z[0])]
    for i in range(pts.shape[0] - 1):
        p0 = (float(pts[i, 0]), float(pts[i, 1]))
        p1 = (float(pts[i + 1, 0]), float(pts[i + 1, 1]))
        z0, z1 = float(base_z[i]), float(base_z[i + 1])
        ts = _segment_road_crossing_ts(p0, p1, roads, road_index=idx)
        last_t = 0.0
        for t in ts:
            if t - last_t > 1e-3 and 1.0 - t > 1e-3:
                out_pts.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
                out_z.append(z0 + t * (z1 - z0))
                last_t = t
        out_pts.append(p1)
        out_z.append(z1)
    return np.asarray(out_pts, dtype=np.float64), np.asarray(out_z, dtype=np.float64)


def detect_level_crossings(
    railways: Sequence[Railway],
    roads: Sequence[Road] | None,
    *,
    road_index: RoadCrossingIndex | None = None,
    osm_crossings: Sequence[LevelCrossingNode] | None = None,
    merge_radius_m: float = 9.0,
) -> list[LevelCrossingNode]:
    """Detect and deduplicate all road-railway grade crossings (geometric + OSM)."""
    idx = road_index if road_index is not None else _get_road_crossing_index(roads)
    raw: list[LevelCrossingNode] = []

    if idx is not None and idx.tree is not None:
        for rw in railways:
            if rw.bridge or rw.tunnel or rw.railway == "tram" or rw.points.shape[0] < 2:
                continue
            pts = rw.points
            for i in range(pts.shape[0] - 1):
                ax, ay = float(pts[i, 0]), float(pts[i, 1])
                bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
                sx, sy = bx - ax, by - ay
                seg_len = math.hypot(sx, sy)
                if seg_len < 1e-6:
                    continue
                r_tx, r_ty = sx / seg_len, sy / seg_len
                min_x, max_x = min(ax, bx), max(ax, bx)
                min_y, max_y = min(ay, by), max(ay, by)
                for road_i in idx.query_box(min_x, min_y, max_x, max_y):
                    road = idx.roads[road_i]
                    r_pts = road.points
                    for k in range(r_pts.shape[0] - 1):
                        cx, cy = float(r_pts[k, 0]), float(r_pts[k, 1])
                        dx, dy = float(r_pts[k + 1, 0]), float(r_pts[k + 1, 1])
                        rx, ry = dx - cx, dy - cy
                        denom = sx * ry - sy * rx
                        if abs(denom) < 1e-9:
                            continue
                        qpx, qpy = cx - ax, cy - ay
                        t = (qpx * ry - qpy * rx) / denom
                        u = (qpx * sy - qpy * sx) / denom
                        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
                            ix = ax + t * sx
                            iy = ay + t * sy
                            rlen = math.hypot(rx, ry)
                            rd_tan = (rx / rlen, ry / rlen) if rlen > 1e-6 else (-r_ty, r_tx)
                            has_bar = road.highway in {
                                "trunk",
                                "primary",
                                "secondary",
                                "tertiary",
                                "trunk_link",
                                "primary_link",
                                "secondary_link",
                                "tertiary_link",
                            }
                            raw.append(
                                LevelCrossingNode(
                                    position_xy=(ix, iy),
                                    rail_tangent_xy=(r_tx, r_ty),
                                    road_tangent_xy=rd_tan,
                                    road_half_width_m=float(road.half_width_m),
                                    track_count=1,
                                    has_barrier=has_bar,
                                    has_lights=True,
                                    road_highway=road.highway,
                                )
                            )

    if osm_crossings:
        raw.extend(osm_crossings)

    # Cluster multi-track crossings within merge_radius_m
    merged: list[LevelCrossingNode] = []
    used = [False] * len(raw)
    for i, item in enumerate(raw):
        if used[i]:
            continue
        cluster = [item]
        used[i] = True
        for j in range(i + 1, len(raw)):
            if used[j]:
                continue
            d = math.hypot(
                raw[j].position_xy[0] - item.position_xy[0],
                raw[j].position_xy[1] - item.position_xy[1],
            )
            if d <= merge_radius_m:
                cluster.append(raw[j])
                used[j] = True
        mx = sum(c.position_xy[0] for c in cluster) / len(cluster)
        my = sum(c.position_xy[1] for c in cluster) / len(cluster)
        # Prefer road-derived tangent & half-width if present
        best_road = max(cluster, key=lambda c: (1 if c.road_highway else 0, c.road_half_width_m))
        osm_id = next((c.osm_id for c in cluster if c.osm_id != 0), 0)
        # Estimate distinct parallel tracks by checking spacing > 1.5m along road direction
        distinct_tracks = 1
        if len(cluster) >= 2:
            rdx, rdy = best_road.road_tangent_xy
            projs = sorted((c.position_xy[0] - mx) * rdx + (c.position_xy[1] - my) * rdy for c in cluster)
            distinct_tracks = 1 + sum(1 for a, b in zip(projs, projs[1:]) if b - a >= 2.0)
        merged.append(
            LevelCrossingNode(
                position_xy=(mx, my),
                rail_tangent_xy=best_road.rail_tangent_xy,
                road_tangent_xy=best_road.road_tangent_xy,
                road_half_width_m=best_road.road_half_width_m,
                track_count=distinct_tracks,
                has_barrier=any(c.has_barrier for c in cluster),
                has_lights=any(c.has_lights for c in cluster),
                osm_id=osm_id,
                road_highway=best_road.road_highway,
            )
        )
    return merged


# --------------------------------------------------------------------------- #
# Core 3D Geometry Builders
# --------------------------------------------------------------------------- #


def _compute_polyline_frame(
    pts: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute segment lengths, unit segment tangents, and smooth vertex normals ``(+N = left)``."""
    n = pts.shape[0]
    diffs = np.diff(pts, axis=0)
    raw_seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    safe_seg_lens = np.where(raw_seg_lens < 1e-6, 1.0, raw_seg_lens)
    seg_tangents = diffs / safe_seg_lens[:, None]

    normals = np.zeros((n, 2), dtype=np.float64)
    normals[0] = [-seg_tangents[0, 1], seg_tangents[0, 0]]
    normals[-1] = [-seg_tangents[-1, 1], seg_tangents[-1, 0]]
    if n > 2:
        mid_tangents = (seg_tangents[:-1] + seg_tangents[1:]) * 0.5
        mid_lens = np.hypot(mid_tangents[:, 0], mid_tangents[:, 1])
        degenerate = mid_lens < 1e-6
        if np.any(degenerate):
            mid_tangents[degenerate] = seg_tangents[:-1][degenerate]
            mid_lens = np.hypot(mid_tangents[:, 0], mid_tangents[:, 1])
            mid_lens = np.where(mid_lens < 1e-6, 1.0, mid_lens)
        mid_tangents /= mid_lens[:, None]
        normals[1:-1] = np.column_stack((-mid_tangents[:, 1], mid_tangents[:, 0]))
    return raw_seg_lens, seg_tangents, normals


def _emit_r65_rails(
    mesh: RailwayMesh,
    pts: NDArray[np.float64],
    base_z: NDArray[np.float64],
    raw_seg_lens: NDArray[np.float64],
    normals: NDArray[np.float64],
    crossing_flags: list[bool],
    *,
    gauge_m: float,
    lod_level: int = 0,
    include_guard_rails: bool = False,
) -> None:
    """Emit R65 steel rails (LOD0: foot/web rust + polished head; LOD1: bold far-visible rail)."""
    n = pts.shape[0]
    rail_offset = gauge_m * 0.5
    half_head = (RAIL_HEAD_WIDTH_M * 0.5) if lod_level == 0 else (RAIL_HEAD_WIDTH_M * 0.85)
    half_foot = RAIL_FOOT_WIDTH_M * 0.5
    head_bot_h = RAIL_HEIGHT_M - RAIL_HEAD_HEIGHT_M

    offsets = [-rail_offset, rail_offset]
    if include_guard_rails and lod_level == 0:
        # Russian inner bridge guard rails (контррельсы)
        inner_off = max(0.20, rail_offset - RAIL_BRIDGE_GUARD_OFFSET_M)
        offsets.extend([-inner_off, inner_off])

    cum_s = 0.0
    for i in range(n - 1):
        ds = float(raw_seg_lens[i])
        s0, s1 = cum_s * 0.25, (cum_s + ds) * 0.25
        cum_s += ds
        if ds < 1e-6:
            continue

        p0x, p0y = float(pts[i, 0]), float(pts[i, 1])
        p1x, p1y = float(pts[i + 1, 0]), float(pts[i + 1, 1])
        n0x, n0y = float(normals[i, 0]), float(normals[i, 1])
        n1x, n1y = float(normals[i + 1, 0]), float(normals[i + 1, 1])

        z0_base = float(base_z[i])
        z1_base = float(base_z[i + 1])

        crossing_rail_h = CROSSING_DECK_RAISE_M + CROSSING_RAIL_HEAD_PROTRUSION_M
        h0 = crossing_rail_h if crossing_flags[i] else RAIL_HEIGHT_M
        h1 = crossing_rail_h if crossing_flags[i + 1] else RAIL_HEIGHT_M
        is_crossing_seg = crossing_flags[i] or crossing_flags[i + 1]

        for off_idx, offset in enumerate(offsets):
            is_guard = off_idx >= 2
            top_mat = MATERIAL_RAIL_STEEL_RUST if is_guard else MATERIAL_RAIL_STEEL
            scale_h = 0.85 if is_guard else 1.0
            rh0, rh1 = h0 * scale_h, h1 * scale_h

            c_top_l0 = (p0x + (offset - half_head) * n0x, p0y + (offset - half_head) * n0y, z0_base + rh0)
            c_top_r0 = (p0x + (offset + half_head) * n0x, p0y + (offset + half_head) * n0y, z0_base + rh0)
            c_top_r1 = (p1x + (offset + half_head) * n1x, p1y + (offset + half_head) * n1y, z1_base + rh1)
            c_top_l1 = (p1x + (offset - half_head) * n1x, p1y + (offset - half_head) * n1y, z1_base + rh1)

            # Top running surface (+Z, polished steel on running rails)
            mesh.add_quad(
                c_top_l0,
                c_top_l1,
                c_top_r1,
                c_top_r0,
                _quad_face_normal(c_top_l0, c_top_l1, c_top_r1, (0.0, 0.0, 1.0)),
                top_mat,
                (0.0, s0),
                (0.0, s1),
                (1.0, s1),
                (1.0, s0),
            )

            if lod_level == 0 and not is_crossing_seg and rh0 > 1e-6 and rh1 > 1e-6:
                # Two-tier R65 profile: upper head vertical cheeks + lower sloped rusted web/foot
                hb0 = z0_base + head_bot_h * scale_h
                hb1 = z1_base + head_bot_h * scale_h
                c_mid_l0 = (p0x + (offset - half_head) * n0x, p0y + (offset - half_head) * n0y, hb0)
                c_mid_r0 = (p0x + (offset + half_head) * n0x, p0y + (offset + half_head) * n0y, hb0)
                c_mid_r1 = (p1x + (offset + half_head) * n1x, p1y + (offset + half_head) * n1y, hb1)
                c_mid_l1 = (p1x + (offset - half_head) * n1x, p1y + (offset - half_head) * n1y, hb1)

                c_bot_l0 = (p0x + (offset - half_foot) * n0x, p0y + (offset - half_foot) * n0y, z0_base)
                c_bot_r0 = (p0x + (offset + half_foot) * n0x, p0y + (offset + half_foot) * n0y, z0_base)
                c_bot_r1 = (p1x + (offset + half_foot) * n1x, p1y + (offset + half_foot) * n1y, z1_base)
                c_bot_l1 = (p1x + (offset - half_foot) * n1x, p1y + (offset - half_foot) * n1y, z1_base)

                # Head cheeks
                mesh.add_quad(
                    c_mid_l0, c_mid_l1, c_top_l1, c_top_l0,
                    _quad_face_normal(c_mid_l0, c_mid_l1, c_top_l1, (-n0x, -n0y, 0.0)),
                    MATERIAL_RAIL_STEEL_RUST, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
                )
                mesh.add_quad(
                    c_top_r0, c_top_r1, c_mid_r1, c_mid_r0,
                    _quad_face_normal(c_top_r0, c_top_r1, c_mid_r1, (n0x, n0y, 0.0)),
                    MATERIAL_RAIL_STEEL_RUST, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
                )
                # Sloped web/foot sides
                mesh.add_quad(
                    c_bot_l0, c_bot_l1, c_mid_l1, c_mid_l0,
                    _quad_face_normal(c_bot_l0, c_bot_l1, c_mid_l1, (-n0x, -n0y, 0.0)),
                    MATERIAL_RAIL_STEEL_RUST, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
                )
                mesh.add_quad(
                    c_mid_r0, c_mid_r1, c_bot_r1, c_bot_r0,
                    _quad_face_normal(c_mid_r0, c_mid_r1, c_bot_r1, (n0x, n0y, 0.0)),
                    MATERIAL_RAIL_STEEL_RUST, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
                )
            elif rh0 > 1e-6 and rh1 > 1e-6:
                c_bot_l0 = (p0x + (offset - half_head) * n0x, p0y + (offset - half_head) * n0y, z0_base)
                c_bot_r0 = (p0x + (offset + half_head) * n0x, p0y + (offset + half_head) * n0y, z0_base)
                c_bot_r1 = (p1x + (offset + half_head) * n1x, p1y + (offset + half_head) * n1y, z1_base)
                c_bot_l1 = (p1x + (offset - half_head) * n1x, p1y + (offset - half_head) * n1y, z1_base)
                mesh.add_quad(
                    c_bot_l0, c_bot_l1, c_top_l1, c_top_l0,
                    _quad_face_normal(c_bot_l0, c_bot_l1, c_top_l1, (-n0x, -n0y, 0.0)),
                    MATERIAL_RAIL_STEEL_RUST, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
                )
                mesh.add_quad(
                    c_top_r0, c_top_r1, c_bot_r1, c_bot_r0,
                    _quad_face_normal(c_top_r0, c_top_r1, c_bot_r1, (n0x, n0y, 0.0)),
                    MATERIAL_RAIL_STEEL_RUST, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
                )
            elif rh0 > 1e-6:
                c_bot_l0 = (p0x + (offset - half_head) * n0x, p0y + (offset - half_head) * n0y, z0_base)
                c_bot_r0 = (p0x + (offset + half_head) * n0x, p0y + (offset + half_head) * n0y, z0_base)
                c_bot_l1 = (p1x + (offset - half_head) * n1x, p1y + (offset - half_head) * n1y, z1_base)
                c_bot_r1 = (p1x + (offset + half_head) * n1x, p1y + (offset + half_head) * n1y, z1_base)
                mesh.add_triangle(
                    c_bot_l0, c_bot_l1, c_top_l0,
                    _quad_face_normal(c_bot_l0, c_bot_l1, c_top_l0, (-n0x, -n0y, 0.0)),
                    MATERIAL_RAIL_STEEL_RUST, (0.0, s0), (0.0, s1), (1.0, s0),
                )
                mesh.add_triangle(
                    c_top_r0, c_top_r1, c_bot_r0,
                    _quad_face_normal(c_top_r0, c_top_r1, c_bot_r0, (n0x, n0y, 0.0)),
                    MATERIAL_RAIL_STEEL_RUST, (0.0, s0), (0.0, s1), (1.0, s0),
                )
            elif rh1 > 1e-6:
                c_bot_l0 = (p0x + (offset - half_head) * n0x, p0y + (offset - half_head) * n0y, z0_base)
                c_bot_r0 = (p0x + (offset + half_head) * n0x, p0y + (offset + half_head) * n0y, z0_base)
                c_bot_l1 = (p1x + (offset - half_head) * n1x, p1y + (offset - half_head) * n1y, z1_base)
                c_bot_r1 = (p1x + (offset + half_head) * n1x, p1y + (offset + half_head) * n1y, z1_base)
                mesh.add_triangle(
                    c_bot_l0, c_bot_l1, c_top_l1,
                    _quad_face_normal(c_bot_l0, c_bot_l1, c_top_l1, (-n0x, -n0y, 0.0)),
                    MATERIAL_RAIL_STEEL_RUST, (0.0, s0), (0.0, s1), (1.0, s1),
                )
                mesh.add_triangle(
                    c_top_r0, c_top_r1, c_bot_r1,
                    _quad_face_normal(c_top_r0, c_top_r1, c_bot_r1, (n0x, n0y, 0.0)),
                    MATERIAL_RAIL_STEEL_RUST, (0.0, s0), (0.0, s1), (1.0, s1),
                )


def _emit_sleepers(
    mesh: RailwayMesh,
    pts: NDArray[np.float64],
    base_z: NDArray[np.float64],
    raw_seg_lens: NDArray[np.float64],
    seg_tangents: NDArray[np.float64],
    crossing_flags: list[bool],
    *,
    sleeper_material: str,
    spacing_m: float = SLEEPER_SPACING_M,
) -> None:
    """Emit 3D concrete or wooden sleepers (шпалы) along the track top (LOD0 only)."""
    if spacing_m <= 0.05 or pts.shape[0] < 2:
        return

    half_l = SLEEPER_LENGTH_M * 0.5
    half_w = SLEEPER_WIDTH_M * 0.5
    half_h = SLEEPER_HEIGHT_M * 0.5
    # Center of sleeper so top protrudes SLEEPER_PROTRUSION_M above ballast/deck top
    z_offset = SLEEPER_PROTRUSION_M - half_h

    carry = spacing_m * 0.5
    for i in range(pts.shape[0] - 1):
        ds = float(raw_seg_lens[i])
        if ds < 1e-4:
            continue
        if crossing_flags[i] or crossing_flags[i + 1]:
            carry = spacing_m * 0.5
            continue

        tx, ty = float(seg_tangents[i, 0]), float(seg_tangents[i, 1])
        nx, ny = -ty, tx
        p0x, p0y, z0 = float(pts[i, 0]), float(pts[i, 1]), float(base_z[i])
        p1x, p1y, z1 = float(pts[i + 1, 0]), float(pts[i + 1, 1]), float(base_z[i + 1])
        slope = (z1 - z0) / ds
        t_len = math.hypot(1.0, slope)
        u_dir = (tx / t_len, ty / t_len, slope / t_len)
        v_dir = (nx, ny, 0.0)
        # w_dir = u × v
        w_dir = (
            u_dir[1] * v_dir[2] - u_dir[2] * v_dir[1],
            u_dir[2] * v_dir[0] - u_dir[0] * v_dir[2],
            u_dir[0] * v_dir[1] - u_dir[1] * v_dir[0],
        )

        s = carry
        while s < ds:
            frac = s / ds
            cx = p0x + frac * (p1x - p0x)
            cy = p0y + frac * (p1y - p0y)
            cz = z0 + frac * (z1 - z0) + z_offset
            mesh.add_oriented_box(
                (cx, cy, cz),
                u_dir,
                v_dir,
                w_dir,
                half_l,
                half_w,
                half_h,
                sleeper_material,
                skip_bottom=True,
                skip_v_ends=True,
                uv_scale=0.6,
            )
            s += spacing_m
        carry = s - ds


def _emit_crossing_deck_panels(
    mesh: RailwayMesh,
    colmesh: RailwayMesh | None,
    pts: NDArray[np.float64],
    base_z: NDArray[np.float64],
    raw_seg_lens: NDArray[np.float64],
    normals: NDArray[np.float64],
    crossing_flags: list[bool],
    *,
    gauge_m: float,
) -> None:
    """Emit raised rubberized level crossing deck panels (переездной настил) + flangeways.

    Top deck surfaces sit cleanly above road ``DecalRoad`` overlays
    (``base_z + CROSSING_DECK_RAISE_M``) with smooth beveled approach lips so
    crossing slabs, dark flangeways, and silver rail heads stay unmistakable
    at driver eye level while driving smoothly at 40–60 km/h (``damage = 0``).
    """
    n = pts.shape[0]
    rail_off = gauge_m * 0.5
    half_head = RAIL_HEAD_WIDTH_M * 0.5
    center_hw = max(0.25, rail_off - half_head - CROSSING_FLANGEWAY_WIDTH_M)
    outer_in = rail_off + half_head + 0.015
    outer_out = max(outer_in + 0.55, CROSSING_DECK_HALF_WIDTH_M)
    apron_out = outer_out + CROSSING_APRON_WIDTH_M
    deck_dz = CROSSING_DECK_RAISE_M
    flange_dz = max(0.008, deck_dz - CROSSING_FLANGEWAY_DEPTH_M)

    cum_s = 0.0
    for i in range(n - 1):
        ds = float(raw_seg_lens[i])
        s0, s1 = cum_s * 0.5, (cum_s + ds) * 0.5
        cum_s += ds
        if ds < 1e-6 or not (crossing_flags[i] and crossing_flags[i + 1]):
            continue

        p0x, p0y = float(pts[i, 0]), float(pts[i, 1])
        p1x, p1y = float(pts[i + 1, 0]), float(pts[i + 1, 1])
        n0x, n0y = float(normals[i, 0]), float(normals[i, 1])
        n1x, n1y = float(normals[i + 1, 0]), float(normals[i + 1, 1])
        z0, z1 = float(base_z[i]), float(base_z[i + 1])

        def _strip(off_a: float, off_b: float, dz_a: float, dz_b: float, mat: str, target: RailwayMesh) -> None:
            va0 = (p0x + off_a * n0x, p0y + off_a * n0y, z0 + dz_a)
            va1 = (p1x + off_a * n1x, p1y + off_a * n1y, z1 + dz_a)
            vb1 = (p1x + off_b * n1x, p1y + off_b * n1y, z1 + dz_b)
            vb0 = (p0x + off_b * n0x, p0y + off_b * n0y, z0 + dz_b)
            target.add_quad(
                va0, va1, vb1, vb0,
                _quad_face_normal(va0, va1, vb1, (0.0, 0.0, 1.0)),
                mat,
                (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
            )

        # Center inter-rail dark rubber/concrete deck panel raised cleanly above DecalRoad
        _strip(-center_hw, center_hw, deck_dz, deck_dz, MATERIAL_RAIL_CROSSING_DECK, mesh)

        # Recessed dark flangeway grooves inside and directly outside each rail head
        _strip(-(rail_off - half_head), -center_hw, flange_dz, flange_dz, MATERIAL_RAIL_SIGNAL_DARK, mesh)
        _strip(center_hw, rail_off - half_head, flange_dz, flange_dz, MATERIAL_RAIL_SIGNAL_DARK, mesh)
        _strip(-outer_in, -(rail_off + half_head), flange_dz, flange_dz, MATERIAL_RAIL_SIGNAL_DARK, mesh)
        _strip(rail_off + half_head, outer_in, flange_dz, flange_dz, MATERIAL_RAIL_SIGNAL_DARK, mesh)

        # Outer dark rubberized crossing panels + smooth beveled approach aprons
        _strip(-outer_out, -outer_in, deck_dz, deck_dz, MATERIAL_RAIL_CROSSING_DECK, mesh)
        _strip(outer_in, outer_out, deck_dz, deck_dz, MATERIAL_RAIL_CROSSING_DECK, mesh)
        _strip(-apron_out, -outer_out, 0.0, deck_dz, MATERIAL_RAIL_CROSSING_DECK, mesh)
        _strip(outer_out, apron_out, deck_dz, 0.0, MATERIAL_RAIL_CROSSING_DECK, mesh)

        # Smooth beveled collision deck in Colmesh-1 (bridges across flangeways with gentle ramps)
        if colmesh is not None:
            _strip(-outer_out, outer_out, deck_dz, deck_dz, MATERIAL_RAIL_CROSSING_DECK, colmesh)
            _strip(-apron_out, -outer_out, 0.0, deck_dz, MATERIAL_RAIL_CROSSING_DECK, colmesh)
            _strip(outer_out, apron_out, deck_dz, 0.0, MATERIAL_RAIL_CROSSING_DECK, colmesh)


def _emit_railway_bridge_structure(
    mesh: RailwayMesh,
    lod1_mesh: RailwayMesh | None,
    colmesh: RailwayMesh | None,
    pts: NDArray[np.float64],
    deck_z: NDArray[np.float64],
    raw_seg_lens: NDArray[np.float64],
    seg_tangents: NDArray[np.float64],
    normals: NDArray[np.float64],
    *,
    gauge_m: float,
    ground_sampler: Callable[[float, float], float] | None,
) -> None:
    """Emit concrete box deck, steel side girders, abutments, and piers for a railway bridge."""
    n = pts.shape[0]
    if n < 2:
        return

    deck_hw = max(2.15, gauge_m * 0.5 + 1.35)
    thickness = RAIL_BRIDGE_DECK_THICKNESS_M
    total_len = float(raw_seg_lens.sum())
    girder_h = 1.15 if total_len >= 15.0 else 0.55
    girder_w = 0.28

    targets = [t for t in (mesh, lod1_mesh, colmesh) if t is not None]

    # 1. Concrete deck slab
    cum_s = 0.0
    for i in range(n - 1):
        ds = float(raw_seg_lens[i])
        if ds < 1e-6:
            continue
        s0, s1 = cum_s * 0.25, (cum_s + ds) * 0.25
        cum_s += ds

        p0x, p0y, z0 = float(pts[i, 0]), float(pts[i, 1]), float(deck_z[i])
        p1x, p1y, z1 = float(pts[i + 1, 0]), float(pts[i + 1, 1]), float(deck_z[i + 1])
        n0x, n0y = float(normals[i, 0]), float(normals[i, 1])
        n1x, n1y = float(normals[i + 1, 0]), float(normals[i + 1, 1])

        tl0 = (p0x - deck_hw * n0x, p0y - deck_hw * n0y, z0)
        tr0 = (p0x + deck_hw * n0x, p0y + deck_hw * n0y, z0)
        tr1 = (p1x + deck_hw * n1x, p1y + deck_hw * n1y, z1)
        tl1 = (p1x - deck_hw * n1x, p1y - deck_hw * n1y, z1)

        bl0 = (p0x - deck_hw * n0x, p0y - deck_hw * n0y, z0 - thickness)
        br0 = (p0x + deck_hw * n0x, p0y + deck_hw * n0y, z0 - thickness)
        br1 = (p1x + deck_hw * n1x, p1y + deck_hw * n1y, z1 - thickness)
        bl1 = (p1x - deck_hw * n1x, p1y - deck_hw * n1y, z1 - thickness)

        for tgt in targets:
            # Top face (+Z)
            tgt.add_quad(tl0, tl1, tr1, tr0, _quad_face_normal(tl0, tl1, tr1, (0.0, 0.0, 1.0)), MATERIAL_RAIL_CONCRETE, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0))
            # Bottom face (-Z)
            tgt.add_quad(bl0, br0, br1, bl1, _quad_face_normal(bl0, br0, br1, (0.0, 0.0, -1.0)), MATERIAL_RAIL_CONCRETE, (0.0, s0), (1.0, s0), (1.0, s1), (0.0, s1))
            # Left (-N) and Right (+N) sides
            tgt.add_quad(bl0, bl1, tl1, tl0, _quad_face_normal(bl0, bl1, tl1, (-n0x, -n0y, 0.0)), MATERIAL_RAIL_CONCRETE, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0))
            tgt.add_quad(tr0, tr1, br1, br0, _quad_face_normal(tr0, tr1, br1, (n0x, n0y, 0.0)), MATERIAL_RAIL_CONCRETE, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0))

        # 2. Flanking steel plate girders
        for side in (-1.0, 1.0):
            in_off = side * (deck_hw - girder_w)
            out_off = side * deck_hw
            lo_off, hi_off = (out_off, in_off) if side < 0.0 else (in_off, out_off)
            gt_l0 = (p0x + lo_off * n0x, p0y + lo_off * n0y, z0 + girder_h)
            gt_r0 = (p0x + hi_off * n0x, p0y + hi_off * n0y, z0 + girder_h)
            gt_r1 = (p1x + hi_off * n1x, p1y + hi_off * n1y, z1 + girder_h)
            gt_l1 = (p1x + lo_off * n1x, p1y + lo_off * n1y, z1 + girder_h)

            gb_l0 = (p0x + lo_off * n0x, p0y + lo_off * n0y, z0)
            gb_r0 = (p0x + hi_off * n0x, p0y + hi_off * n0y, z0)
            gb_r1 = (p1x + hi_off * n1x, p1y + hi_off * n1y, z1)
            gb_l1 = (p1x + lo_off * n1x, p1y + lo_off * n1y, z1)

            for tgt in targets:
                tgt.add_quad(gt_l0, gt_l1, gt_r1, gt_r0, _quad_face_normal(gt_l0, gt_l1, gt_r1, (0.0, 0.0, 1.0)), MATERIAL_RAIL_STEEL_RUST, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0))
                tgt.add_quad(gb_l0, gb_l1, gt_l1, gt_l0, _quad_face_normal(gb_l0, gb_l1, gt_l1, (-n0x, -n0y, 0.0)), MATERIAL_RAIL_STEEL_RUST, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0))
                tgt.add_quad(gt_r0, gt_r1, gb_r1, gb_r0, _quad_face_normal(gt_r0, gt_r1, gb_r1, (n0x, n0y, 0.0)), MATERIAL_RAIL_STEEL_RUST, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0))

    # 3. Concrete abutments at endpoints + intermediate piers every RAIL_BRIDGE_PIER_SPACING_M
    cum_lens = np.concatenate(([0.0], np.cumsum(raw_seg_lens)))

    def _emit_pier_at(s_pos: float, is_abutment: bool) -> None:
        idx = int(np.searchsorted(cum_lens, s_pos, side="right")) - 1
        idx = max(0, min(n - 2, idx))
        ds = float(raw_seg_lens[idx])
        frac = (s_pos - float(cum_lens[idx])) / ds if ds > 1e-6 else 0.0
        frac = max(0.0, min(1.0, frac))
        px = float(pts[idx, 0] + frac * (pts[idx + 1, 0] - pts[idx, 0]))
        py = float(pts[idx, 1] + frac * (pts[idx + 1, 1] - pts[idx, 1]))
        z_top = float(deck_z[idx] + frac * (deck_z[idx + 1] - deck_z[idx])) - thickness
        g_z = float(ground_sampler(px, py)) if ground_sampler is not None else (z_top - 4.0)
        z_bot = min(g_z - 2.0, z_top - 1.5)
        pier_h = z_top - z_bot
        if pier_h < 0.3:
            return
        tx, ty = float(seg_tangents[idx, 0]), float(seg_tangents[idx, 1])
        nx, ny = -ty, tx
        half_u = 1.4 if is_abutment else 0.75
        half_v = deck_hw + 0.15 if is_abutment else max(1.6, deck_hw - 0.25)
        for tgt in targets:
            tgt.add_oriented_box(
                (px, py, 0.5 * (z_top + z_bot)),
                (tx, ty, 0.0),
                (nx, ny, 0.0),
                (0.0, 0.0, 1.0),
                half_u,
                half_v,
                0.5 * pier_h,
                MATERIAL_RAIL_CONCRETE,
                skip_bottom=True,
                uv_scale=0.25,
            )

    _emit_pier_at(0.5, is_abutment=True)
    _emit_pier_at(max(0.5, total_len - 0.5), is_abutment=True)
    if total_len > 20.0:
        n_piers = max(1, int(total_len // RAIL_BRIDGE_PIER_SPACING_M))
        for k in range(1, n_piers + 1):
            s_p = total_len * (k / (n_piers + 1))
            _emit_pier_at(s_p, is_abutment=False)


def _emit_catenary(
    mesh: RailwayMesh,
    lod1_mesh: RailwayMesh | None,
    colmesh: RailwayMesh | None,
    pts: NDArray[np.float64],
    base_z: NDArray[np.float64],
    raw_seg_lens: NDArray[np.float64],
    seg_tangents: NDArray[np.float64],
    crossing_flags: list[bool],
    *,
    mast_side: float = 1.0,
) -> None:
    """Emit Russian overhead railway catenary (masts, cantilevers, contact & messenger wires).

    Called ONLY for confirmed ``electrified=True`` and non-tunnel railway ways.
    """
    n = pts.shape[0]
    if n < 2:
        return

    cum_lens = np.concatenate(([0.0], np.cumsum(raw_seg_lens)))
    total_len = float(cum_lens[-1])
    if total_len < 12.0:
        return

    # Sample mast stations along track
    mast_stations: list[tuple[float, float, float, float, float]] = []  # (x, y, z, tx, ty)
    s = min(15.0, total_len * 0.25)
    while s <= total_len - 5.0:
        idx = int(np.searchsorted(cum_lens, s, side="right")) - 1
        idx = max(0, min(n - 2, idx))
        if not (crossing_flags[idx] or crossing_flags[idx + 1]):
            ds = float(raw_seg_lens[idx])
            frac = (s - float(cum_lens[idx])) / ds if ds > 1e-6 else 0.0
            px = float(pts[idx, 0] + frac * (pts[idx + 1, 0] - pts[idx, 0]))
            py = float(pts[idx, 1] + frac * (pts[idx + 1, 1] - pts[idx, 1]))
            pz = float(base_z[idx] + frac * (base_z[idx + 1] - base_z[idx]))
            tx, ty = float(seg_tangents[idx, 0]), float(seg_tangents[idx, 1])
            mast_stations.append((px, py, pz, tx, ty))
        s += CATENARY_MAST_SPACING_M

    if not mast_stations and total_len >= 12.0:
        mid_i = n // 2
        tx, ty = float(seg_tangents[min(mid_i, n - 2), 0]), float(seg_tangents[min(mid_i, n - 2), 1])
        mast_stations.append((float(pts[mid_i, 0]), float(pts[mid_i, 1]), float(base_z[mid_i]), tx, ty))

    # 1. Concrete H-profile catenary masts + steel cantilevers
    for px, py, pz, tx, ty in mast_stations:
        nx, ny = -ty, tx
        mx = px + mast_side * CATENARY_MAST_OFFSET_M * nx
        my = py + mast_side * CATENARY_MAST_OFFSET_M * ny

        # Concrete mast pole (embedded 0.6 m into ground/embankment)
        pole_center = (mx, my, pz + 0.5 * CATENARY_MAST_HEIGHT_M - 0.3)
        pole_half_h = 0.5 * (CATENARY_MAST_HEIGHT_M + 0.6)
        for tgt in (mesh, lod1_mesh, colmesh):
            if tgt is not None:
                tgt.add_oriented_box(
                    pole_center, (tx, ty, 0.0), (nx, ny, 0.0), (0.0, 0.0, 1.0),
                    0.18, 0.18, pole_half_h, MATERIAL_RAIL_CONCRETE, skip_bottom=True, uv_scale=0.5,
                )

        # Horizontal cantilever arm reaching from mast over track centerline at 6.35 m
        arm_span = CATENARY_MAST_OFFSET_M + 0.45
        arm_cx = px + mast_side * (0.5 * CATENARY_MAST_OFFSET_M - 0.15) * nx
        arm_cy = py + mast_side * (0.5 * CATENARY_MAST_OFFSET_M - 0.15) * ny
        for tgt in (mesh, lod1_mesh):
            if tgt is not None:
                # Upper diagonal brace arm
                tgt.add_oriented_box(
                    (arm_cx, arm_cy, pz + CATENARY_MESSENGER_WIRE_Z_M),
                    (tx, ty, 0.0), (nx, ny, 0.0), (0.0, 0.0, 1.0),
                    0.06, 0.5 * arm_span, 0.06, MATERIAL_RAIL_STEEL_RUST, uv_scale=1.0,
                )
                # Lower steady/registration arm
                tgt.add_oriented_box(
                    (arm_cx, arm_cy, pz + CATENARY_CONTACT_WIRE_Z_M + 0.18),
                    (tx, ty, 0.0), (nx, ny, 0.0), (0.0, 0.0, 1.0),
                    0.05, 0.5 * arm_span, 0.04, MATERIAL_RAIL_STEEL_RUST, uv_scale=1.0,
                )

    # 2. Contact wire (6.0 m) + messenger wire (6.8 m) ribbon along track centerline (LOD0)
    wire_r = 0.022
    for i in range(n - 1):
        ds = float(raw_seg_lens[i])
        if ds < 1e-4:
            continue
        p0x, p0y, z0 = float(pts[i, 0]), float(pts[i, 1]), float(base_z[i])
        p1x, p1y, z1 = float(pts[i + 1, 0]), float(pts[i + 1, 1]), float(base_z[i + 1])
        tx, ty = float(seg_tangents[i, 0]), float(seg_tangents[i, 1])
        nx, ny = -ty, tx

        for wz_off in (CATENARY_CONTACT_WIRE_Z_M, CATENARY_MESSENGER_WIRE_Z_M):
            w0_l = (p0x - wire_r * nx, p0y - wire_r * ny, z0 + wz_off)
            w0_r = (p0x + wire_r * nx, p0y + wire_r * ny, z0 + wz_off)
            w1_r = (p1x + wire_r * nx, p1y + wire_r * ny, z1 + wz_off)
            w1_l = (p1x - wire_r * nx, p1y - wire_r * ny, z1 + wz_off)
            # Horizontal ribbon (top + bottom for visibility from below and above)
            mesh.add_quad(w0_l, w1_l, w1_r, w0_r, (0.0, 0.0, 1.0), MATERIAL_RAIL_SIGNAL_DARK)
            mesh.add_quad(w0_l, w0_r, w1_r, w1_l, (0.0, 0.0, -1.0), MATERIAL_RAIL_SIGNAL_DARK)


def build_level_crossing_props_geometry(
    crossings: Sequence[LevelCrossingNode],
    *,
    ground_sampler: Callable[[float, float], float] | None = None,
    road_index: RoadCrossingIndex | None = None,
) -> tuple[RailwayMesh, RailwayMesh, RailwayMesh]:
    """Build Russian GOST level crossing props (St. Andrew's cross, signals, barriers, bollards).

    Returns ``(lod0_mesh, lod1_mesh, colmesh)``. Every prop is placed strictly
    outside drivable road lanes (verified against ``road_index``).
    """
    lod0 = RailwayMesh()
    lod1 = RailwayMesh()
    col = RailwayMesh()

    for cr in crossings:
        cx, cy = cr.position_xy
        rdx, rdy = cr.road_tangent_xy
        rlen = math.hypot(rdx, rdy)
        if rlen < 1e-6:
            rdx, rdy = 0.0, 1.0
        else:
            rdx, rdy = rdx / rlen, rdy / rlen
        # Right-hand shoulder direction facing along road (+rdx, +rdy) -> right is (rdy, -rdx)
        right_x, right_y = rdy, -rdx

        track_clear = 3.6 + max(0, cr.track_count - 1) * 2.1
        lat_off = float(cr.road_half_width_m) + 1.45

        # Place crossing infrastructure on BOTH road approaches (right shoulder for oncoming traffic)
        for approach_sign in (-1.0, 1.0):
            # Approach direction towards crossing is -approach_sign * road_tangent;
            # right-hand side for approaching driver is -approach_sign * right
            ax = cx + approach_sign * track_clear * rdx - approach_sign * lat_off * right_x
            ay = cy + approach_sign * track_clear * rdy - approach_sign * lat_off * right_y

            if road_index is not None and road_index.min_clearance_to_carriageway(ax, ay) < 0.8:
                # Radial/stepped shoulder search so arterial crossings never silently drop masts/barriers
                best_xy = (ax, ay)
                best_clr = road_index.min_clearance_to_carriageway(ax, ay)
                found_clear = False
                for extra_clear in (0.0, 0.75, 1.5, 2.25, 3.0):
                    for extra_lat in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5):
                        cand_x = cx + approach_sign * (track_clear + extra_clear) * rdx - approach_sign * (lat_off + extra_lat) * right_x
                        cand_y = cy + approach_sign * (track_clear + extra_clear) * rdy - approach_sign * (lat_off + extra_lat) * right_y
                        clr = road_index.min_clearance_to_carriageway(cand_x, cand_y)
                        if clr > best_clr:
                            best_clr = clr
                            best_xy = (cand_x, cand_y)
                        if clr >= 0.8:
                            ax, ay = cand_x, cand_y
                            found_clear = True
                            break
                    if found_clear:
                        break
                if not found_clear:
                    if best_clr >= 0.25 or cr.has_barrier or cr.has_lights:
                        ax, ay = best_xy
                    else:
                        continue

            gz = float(ground_sampler(ax, ay)) if ground_sampler is not None else 0.0
            face_u = (approach_sign * rdx, approach_sign * rdy, 0.0)
            face_v = (-approach_sign * right_x, -approach_sign * right_y, 0.0)
            up_w = (0.0, 0.0, 1.0)

            # 1. Concrete footing + Crossing Signal Mast (alternating red-white striped post, 3.5 m tall)
            lod0.add_oriented_box((ax, ay, gz + 0.08), face_u, face_v, up_w, 0.22, 0.22, 0.14, MATERIAL_RAIL_CONCRETE, skip_bottom=True)
            stripe_h = 0.48
            for s_idx in range(7):
                mat = MATERIAL_RAIL_SIGN_RED if s_idx % 2 == 0 else MATERIAL_RAIL_SIGN_WHITE
                zc = gz + 0.14 + (s_idx + 0.5) * stripe_h
                lod0.add_oriented_box((ax, ay, zc), face_u, face_v, up_w, 0.10, 0.10, 0.5 * stripe_h, mat)
            lod1.add_oriented_box((ax, ay, gz + 1.75), face_u, face_v, up_w, 0.12, 0.12, 1.75, MATERIAL_RAIL_SIGN_RED, skip_bottom=True)
            col.add_oriented_box((ax, ay, gz + 1.75), face_u, face_v, up_w, 0.13, 0.13, 1.75, MATERIAL_RAIL_SIGN_RED, skip_bottom=True)

            # 2. GOST 1.3.1 / 1.3.2 St. Andrew's Cross (Андреевский крест) at z = 2.18 m
            # Real GOST R 52290-2004 1.3.1 proportions: ~1.20 m wide x 0.66 m tall (+/-24 deg arms).
            cross_z = gz + 2.18
            cross_x = ax + 0.15 * face_u[0]
            cross_y = ay + 0.15 * face_u[1]
            for arm_idx, ang_deg in enumerate((24.0, -24.0)):
                rad = math.radians(ang_deg)
                ca, sa = math.cos(rad), math.sin(rad)
                arm_v = (face_v[0] * ca, face_v[1] * ca, sa)
                arm_w = (-face_v[0] * sa, -face_v[1] * sa, ca)
                depth_off = arm_idx * 0.004
                cx_a = cross_x + depth_off * face_u[0]
                cy_a = cross_y + depth_off * face_u[1]
                # White central beam (0.88 m span, 0.176 m blade height)
                lod0.add_oriented_box((cx_a, cy_a, cross_z), face_u, arm_v, arm_w, 0.030, 0.44, 0.088, MATERIAL_RAIL_SIGN_WHITE)
                lod1.add_oriented_box((cx_a, cy_a, cross_z), face_u, arm_v, arm_w, 0.030, 0.44, 0.088, MATERIAL_RAIL_SIGN_WHITE)
                # Red outer tips (0.20 m each -> total 1.24 m blade -> ~1.20 m x 0.66 m cross)
                for tip in (-0.52, 0.52):
                    tx_c = cx_a + tip * arm_v[0]
                    ty_c = cy_a + tip * arm_v[1]
                    tz_c = cross_z + tip * arm_v[2]
                    lod0.add_oriented_box((tx_c, ty_c, tz_c), face_u, arm_v, arm_w, 0.034, 0.10, 0.092, MATERIAL_RAIL_SIGN_RED)
            # Multi-track GOST 1.3.2 lower V-chevron
            if cr.track_count >= 2:
                chev_z = gz + 1.56
                for ang_deg, shift in ((32.0, -0.26), (-32.0, 0.26)):
                    rad = math.radians(ang_deg)
                    ca, sa = math.cos(rad), math.sin(rad)
                    arm_v = (face_v[0] * ca, face_v[1] * ca, sa)
                    arm_w = (-face_v[0] * sa, -face_v[1] * sa, ca)
                    lod0.add_oriented_box(
                        (cross_x + shift * face_v[0], cross_y + shift * face_v[1], chev_z),
                        face_u, arm_v, arm_w, 0.030, 0.34, 0.082, MATERIAL_RAIL_SIGN_RED,
                    )

            # 3. Crossing Signal Head (dark backboard + twin red + upper lunar-white lenses + sun visors)
            if cr.has_lights:
                head_z = gz + 3.05
                hx = ax + 0.17 * face_u[0]
                hy = ay + 0.17 * face_u[1]
                for tgt in (lod0, lod1):
                    tgt.add_oriented_box((hx, hy, head_z), face_u, face_v, up_w, 0.09, 0.48, 0.28, MATERIAL_RAIL_SIGNAL_DARK)
                # Twin horizontal red lenses + upper lunar-white lens with top hoods
                for lv_off, lz_off in ((-0.24, -0.05), (0.24, -0.05), (0.0, 0.16)):
                    lx = hx + 0.10 * face_u[0] + lv_off * face_v[0]
                    ly = hy + 0.10 * face_u[1] + lv_off * face_v[1]
                    lz = head_z + lz_off
                    lod0.add_oriented_box((lx, ly, lz), face_u, face_v, up_w, 0.045, 0.105, 0.105, MATERIAL_RAIL_SIGNAL_LAMP)
                    lod0.add_oriented_box(
                        (lx + 0.06 * face_u[0], ly + 0.06 * face_u[1], lz + 0.11),
                        face_u, face_v, up_w, 0.09, 0.11, 0.02, MATERIAL_RAIL_SIGNAL_DARK,
                    )

            # 4. Automatic Shlagbaum Barrier (concrete plinth + pedestal + raised open 82 deg striped arm!)
            if cr.has_barrier:
                bx = ax + 0.95 * face_u[0]
                by = ay + 0.95 * face_u[1]
                if road_index is not None and road_index.min_clearance_to_carriageway(bx, by) < 0.7:
                    # Step barrier pedestal slightly outward onto the shoulder if needed
                    for extra_out in (0.6, 1.2, 1.8, 2.4):
                        cand_bx = bx + extra_out * face_v[0]
                        cand_by = by + extra_out * face_v[1]
                        if road_index.min_clearance_to_carriageway(cand_bx, cand_by) >= 0.7:
                            bx, by = cand_bx, cand_by
                            break
                bz = float(ground_sampler(bx, by)) if ground_sampler is not None else gz
                if True:
                    # Concrete plinth + pedestal housing box
                    lod0.add_oriented_box((bx, by, bz + 0.08), face_u, face_v, up_w, 0.34, 0.34, 0.12, MATERIAL_RAIL_CONCRETE, skip_bottom=True)
                    for tgt in (lod0, lod1, col):
                        tgt.add_oriented_box((bx, by, bz + 0.62), face_u, face_v, up_w, 0.26, 0.26, 0.56, MATERIAL_RAIL_SIGNAL_DARK, skip_bottom=True)
                    # Raised red-white striped barrier arm at 82 deg (open/ready, clear of traffic!)
                    arm_ang = math.radians(82.0)
                    ca, sa = math.cos(arm_ang), math.sin(arm_ang)
                    arm_axis = (-face_v[0] * ca, -face_v[1] * ca, sa)
                    arm_perp = (face_v[0] * sa, face_v[1] * sa, ca)
                    arm_len = min(4.5, float(cr.road_half_width_m) + 0.4)
                    n_segs = 8
                    seg_l = arm_len / n_segs
                    pivot_x, pivot_y, pivot_z = bx, by, bz + 1.12
                    for k in range(n_segs):
                        d_mid = (k + 0.5) * seg_l
                        sx = pivot_x + d_mid * arm_axis[0]
                        sy = pivot_y + d_mid * arm_axis[1]
                        sz = pivot_z + d_mid * arm_axis[2]
                        mat = MATERIAL_RAIL_SIGN_RED if k % 2 == 0 else MATERIAL_RAIL_SIGN_WHITE
                        lod0.add_oriented_box((sx, sy, sz), face_u, arm_perp, arm_axis, 0.068, 0.082, 0.5 * seg_l, mat)
                    lod1.add_oriented_box(
                        (pivot_x + 0.5 * arm_len * arm_axis[0], pivot_y + 0.5 * arm_len * arm_axis[1], pivot_z + 0.5 * arm_len * arm_axis[2]),
                        face_u, arm_perp, arm_axis, 0.072, 0.086, 0.5 * arm_len, MATERIAL_RAIL_SIGN_RED,
                    )

            # 5. Protective red-white guard bollards flanking the crossing mast
            for b_off in (-1.3, 1.8):
                px = ax + b_off * face_u[0] + 0.35 * face_v[0]
                py = ay + b_off * face_u[1] + 0.35 * face_v[1]
                if road_index is not None and road_index.min_clearance_to_carriageway(px, py) < 0.7:
                    continue
                pz = float(ground_sampler(px, py)) if ground_sampler is not None else gz
                lod0.add_oriented_box((px, py, pz + 0.25), face_u, face_v, up_w, 0.075, 0.075, 0.25, MATERIAL_RAIL_SIGN_WHITE, skip_bottom=True)
                lod0.add_oriented_box((px, py, pz + 0.65), face_u, face_v, up_w, 0.075, 0.075, 0.15, MATERIAL_RAIL_SIGN_RED, skip_bottom=True)
                col.add_oriented_box((px, py, pz + 0.40), face_u, face_v, up_w, 0.08, 0.08, 0.40, MATERIAL_RAIL_SIGN_WHITE, skip_bottom=True)

    return lod0, lod1, col


def build_platform_geometry(
    platform: RailwayPlatform,
    *,
    ground_sampler: Callable[[float, float], float] | None = None,
) -> tuple[RailwayMesh, RailwayMesh, RailwayMesh]:
    """Build 3D raised concrete passenger platform with tactile edge strip."""
    lod0 = RailwayMesh()
    lod1 = RailwayMesh()
    col = RailwayMesh()
    pts = platform.points
    if pts.shape[0] < 2:
        return lod0, lod1, col

    h = platform.height_m
    embed = 0.60

    if platform.is_area and pts.shape[0] >= 3:
        # Closed polygon footprint: compute centroid fan + vertical perimeter walls
        # Ensure CCW orientation in XY
        xs = pts[:, 0]
        ys = pts[:, 1]
        area2 = float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))
        poly = pts[::-1] if area2 < 0.0 else pts
        cx = float(poly[:, 0].mean())
        cy = float(poly[:, 1].mean())
        gz = float(ground_sampler(cx, cy)) if ground_sampler is not None else 0.0
        z_top = gz + h
        z_bot = gz - embed
        n = poly.shape[0]

        for tgt in (lod0, lod1, col):
            c_top = (cx, cy, z_top)
            for i in range(n):
                j = (i + 1) % n
                p0 = (float(poly[i, 0]), float(poly[i, 1]), z_top)
                p1 = (float(poly[j, 0]), float(poly[j, 1]), z_top)
                b0 = (float(poly[i, 0]), float(poly[i, 1]), z_bot)
                b1 = (float(poly[j, 0]), float(poly[j, 1]), z_bot)
                tgt.add_triangle(c_top, p0, p1, (0.0, 0.0, 1.0), MATERIAL_RAIL_CONCRETE, (0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
                tgt.add_quad(
                    b0, b1, p1, p0,
                    _quad_face_normal(b0, b1, p1, (0.0, -1.0, 0.0)),
                    MATERIAL_RAIL_CONCRETE,
                )
        return lod0, lod1, col

    # Linear platform extruded to platform.width_m
    raw_seg_lens, _, normals = _compute_polyline_frame(pts)
    hw = platform.width_m * 0.5
    base_z = (
        np.array([float(ground_sampler(float(p[0]), float(p[1]))) for p in pts], dtype=np.float64)
        if ground_sampler is not None
        else np.zeros(pts.shape[0], dtype=np.float64)
    )
    cum_s = 0.0
    for i in range(pts.shape[0] - 1):
        ds = float(raw_seg_lens[i])
        if ds < 1e-4:
            continue
        s0, s1 = cum_s * 0.25, (cum_s + ds) * 0.25
        cum_s += ds
        p0x, p0y, z0 = float(pts[i, 0]), float(pts[i, 1]), float(base_z[i])
        p1x, p1y, z1 = float(pts[i + 1, 0]), float(pts[i + 1, 1]), float(base_z[i + 1])
        n0x, n0y = float(normals[i, 0]), float(normals[i, 1])
        n1x, n1y = float(normals[i + 1, 0]), float(normals[i + 1, 1])

        tl0 = (p0x - hw * n0x, p0y - hw * n0y, z0 + h)
        tr0 = (p0x + hw * n0x, p0y + hw * n0y, z0 + h)
        tr1 = (p1x + hw * n1x, p1y + hw * n1y, z1 + h)
        tl1 = (p1x - hw * n1x, p1y - hw * n1y, z1 + h)
        bl0 = (p0x - hw * n0x, p0y - hw * n0y, z0 - embed)
        br0 = (p0x + hw * n0x, p0y + hw * n0y, z0 - embed)
        br1 = (p1x + hw * n1x, p1y + hw * n1y, z1 - embed)
        bl1 = (p1x - hw * n1x, p1y - hw * n1y, z1 - embed)

        for tgt in (lod0, lod1, col):
            tgt.add_quad(tl0, tl1, tr1, tr0, _quad_face_normal(tl0, tl1, tr1, (0.0, 0.0, 1.0)), MATERIAL_RAIL_CONCRETE, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0))
            tgt.add_quad(bl0, bl1, tl1, tl0, _quad_face_normal(bl0, bl1, tl1, (-n0x, -n0y, 0.0)), MATERIAL_RAIL_CONCRETE, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0))
            tgt.add_quad(tr0, tr1, br1, br0, _quad_face_normal(tr0, tr1, br1, (n0x, n0y, 0.0)), MATERIAL_RAIL_CONCRETE, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0))

        # Safety tactile white line along both platform edges (LOD0)
        for side in (-1.0, 1.0):
            a_off = side * (hw - 0.35)
            b_off = side * (hw - 0.15)
            lo_o, hi_o = (b_off, a_off) if side < 0.0 else (a_off, b_off)
            sl0 = (p0x + lo_o * n0x, p0y + lo_o * n0y, z0 + h + 0.008)
            sr0 = (p0x + hi_o * n0x, p0y + hi_o * n0y, z0 + h + 0.008)
            sr1 = (p1x + hi_o * n1x, p1y + hi_o * n1y, z1 + h + 0.008)
            sl1 = (p1x + lo_o * n1x, p1y + lo_o * n1y, z1 + h + 0.008)
            lod0.add_quad(sl0, sl1, sr1, sr0, (0.0, 0.0, 1.0), MATERIAL_RAIL_SIGN_WHITE)

    return lod0, lod1, col


def build_railway_signal_geometry(
    signal: RailwaySignal,
    *,
    ground_sampler: Callable[[float, float], float] | None = None,
) -> tuple[RailwayMesh, RailwayMesh, RailwayMesh]:
    """Build Russian РЖД mast color-light railway signal (мачтовый светофор)."""
    lod0 = RailwayMesh()
    lod1 = RailwayMesh()
    col = RailwayMesh()

    tx, ty = signal.tangent_xy
    tlen = math.hypot(tx, ty)
    tx, ty = (tx / tlen, ty / tlen) if tlen > 1e-6 else (1.0, 0.0)
    nx, ny = -ty, tx
    # Offset right of track (-N) by 2.6 m so mast never enters loading gauge
    px = signal.position_xy[0] - 2.6 * nx
    py = signal.position_xy[1] - 2.6 * ny
    gz = float(ground_sampler(px, py)) if ground_sampler is not None else 0.0

    u_dir = (tx, ty, 0.0)
    v_dir = (nx, ny, 0.0)
    w_dir = (0.0, 0.0, 1.0)

    # Concrete foundation plinth + 4.8 m mast
    for tgt in (lod0, lod1, col):
        tgt.add_oriented_box((px, py, gz + 0.2), u_dir, v_dir, w_dir, 0.25, 0.25, 0.35, MATERIAL_RAIL_CONCRETE, skip_bottom=True)
        tgt.add_oriented_box((px, py, gz + 2.45), u_dir, v_dir, w_dir, 0.10, 0.10, 2.35, MATERIAL_RAIL_CONCRETE, skip_bottom=True)

    # Dark signal backboard + 3 vertically stacked lenses
    head_x = px - 0.12 * tx
    head_y = py - 0.12 * ty
    for tgt in (lod0, lod1):
        tgt.add_oriented_box((head_x, head_y, gz + 4.35), u_dir, v_dir, w_dir, 0.12, 0.24, 0.58, MATERIAL_RAIL_SIGNAL_DARK)
    for lz in (4.00, 4.35, 4.70):
        lod0.add_oriented_box((head_x - 0.10 * tx, head_y - 0.10 * ty, gz + lz), u_dir, v_dir, w_dir, 0.05, 0.09, 0.09, MATERIAL_RAIL_SIGNAL_LAMP)

    return lod0, lod1, col


def build_railway_geometry_bundle(
    railway: Railway,
    z_profile: NDArray[np.float64] | None = None,
    ground_sampler: Callable[[float, float], float] | None = None,
    roads: Sequence[Road] | None = None,
    *,
    road_index: RoadCrossingIndex | None = None,
    all_railways: Sequence[Railway] | None = None,
    rail_tree: STRtree | None = None,
    switch_points: Sequence[tuple[float, float]] | None = None,
    water_network: Any | None = None,
    include_sleepers: bool = True,
    sleeper_spacing_m: float = SLEEPER_SPACING_M,
    include_catenary: bool = True,
    allow_zero_z: bool = False,
) -> tuple[RailwayMesh, RailwayMesh, RailwayMesh]:
    """Generate ``(lod0_mesh, lod1_mesh, colmesh)`` for one railway way."""
    lod0 = RailwayMesh()
    lod1 = RailwayMesh()
    col = RailwayMesh()

    pts = railway.points
    n = pts.shape[0]
    if n < 2:
        return lod0, lod1, col

    if z_profile is not None and len(z_profile) == n:
        base_z = np.asarray(z_profile, dtype=np.float64)
    elif ground_sampler is not None:
        if railway.bridge:
            pts, base_z = solve_railway_bridge_profile(
                railway,
                ground_sampler=ground_sampler,
                water_network=water_network,
                roads=roads,
                road_index=road_index,
            )
        else:
            pts = _resample_polyline(pts, max_step_m=MAX_RAIL_RESAMPLE_STEP_M)
            raw_z = np.array([float(ground_sampler(float(p[0]), float(p[1]))) for p in pts], dtype=np.float64)
            base_z = smooth_rail_grades(pts, raw_z)
        n = pts.shape[0]
    else:
        if not allow_zero_z:
            msg = (
                f"Railway way {railway.osm_id} built without ground_sampler or z_profile; "
                "falling back to Z=0.0 (pass ground_sampler, z_profile, or allow_zero_z=True)."
            )
            logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
        base_z = np.zeros(n, dtype=np.float64)

    idx = road_index if road_index is not None else _get_road_crossing_index(roads)
    if idx is not None and idx.tree is not None and not railway.bridge:
        pts, base_z = _subdivide_at_road_crossings(pts, base_z, roads, road_index=idx)
        if z_profile is None and ground_sampler is not None:
            base_z = np.array([float(ground_sampler(float(p[0]), float(p[1]))) for p in pts], dtype=np.float64)
        n = pts.shape[0]

    raw_seg_lens, seg_tangents, normals = _compute_polyline_frame(pts)

    if railway.bridge or idx is None or idx.tree is None:
        crossing_flags = [False] * n
    else:
        crossing_flags = [
            is_crossing_road((float(p[0]), float(p[1])), None, road_index=idx) for p in pts
        ]

    # Clamp non-bridge, non-tunnel track base cleanly above terrain so ballast,
    # sleepers, and R65 steel rails are never buried underground, while keeping
    # road crossing decks flush at gz + 0.055 m (rail heads gz + 0.068 m).
    if not railway.bridge and not railway.tunnel and ground_sampler is not None:
        base_z = np.array(base_z, dtype=np.float64, copy=True)
        for i in range(n):
            gz_here = float(ground_sampler(float(pts[i, 0]), float(pts[i, 1])))
            if crossing_flags[i]:
                base_z[i] = gz_here
            elif float(base_z[i]) < gz_here + 0.06:
                base_z[i] = gz_here + 0.06

    # Parallel double-track & switch ballast clamping
    l_top_hw, r_top_hw, l_bot_hw, r_bot_hw, near_switch = compute_parallel_ballast_widths(
        railway, pts, normals, all_railways, rail_tree=rail_tree, switch_points=switch_points
    )

    if railway.bridge:
        # Ballast-free concrete box & steel girder railway bridge + guard rails
        _emit_railway_bridge_structure(
            lod0,
            lod1,
            col,
            pts,
            base_z,
            raw_seg_lens,
            seg_tangents,
            normals,
            gauge_m=railway.gauge_m,
            ground_sampler=ground_sampler,
        )
    else:
        # 1. Trapezoidal Ballast Prism (suppressed across road crossings; trimmed for parallel tracks & switches)
        cum_s = 0.0
        for i in range(n - 1):
            ds = float(raw_seg_lens[i])
            s0, s1 = cum_s * 0.25, (cum_s + ds) * 0.25
            cum_s += ds
            if ds < 1e-6 or (crossing_flags[i] and crossing_flags[i + 1]):
                continue

            p0x, p0y = float(pts[i, 0]), float(pts[i, 1])
            p1x, p1y = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            n0x, n0y = float(normals[i, 0]), float(normals[i, 1])
            n1x, n1y = float(normals[i + 1, 0]), float(normals[i + 1, 1])

            sw_drop = 0.006 if (near_switch[i] or near_switch[i + 1]) else 0.0
            z0_top = float(base_z[i]) - sw_drop
            z1_top = float(base_z[i + 1]) - sw_drop
            z0_bot = z0_top - BALLAST_DEPTH_M
            z1_bot = z1_top - BALLAST_DEPTH_M

            lt0, rt0 = float(l_top_hw[i]), float(r_top_hw[i])
            lt1, rt1 = float(l_top_hw[i + 1]), float(r_top_hw[i + 1])
            lb0, rb0 = float(l_bot_hw[i]), float(r_bot_hw[i])
            lb1, rb1 = float(l_bot_hw[i + 1]), float(r_bot_hw[i + 1])

            bt_l0 = (p0x - lt0 * n0x, p0y - lt0 * n0y, z0_top)
            bt_r0 = (p0x + rt0 * n0x, p0y + rt0 * n0y, z0_top)
            bt_r1 = (p1x + rt1 * n1x, p1y + rt1 * n1y, z1_top)
            bt_l1 = (p1x - lt1 * n1x, p1y - lt1 * n1y, z1_top)

            bb_l0 = (p0x - lb0 * n0x, p0y - lb0 * n0y, z0_bot)
            bb_r0 = (p0x + rb0 * n0x, p0y + rb0 * n0y, z0_bot)
            bb_r1 = (p1x + rb1 * n1x, p1y + rb1 * n1y, z1_bot)
            bb_l1 = (p1x - lb1 * n1x, p1y - lb1 * n1y, z1_bot)

            for tgt in (lod0, lod1, col):
                tgt.add_quad(
                    bt_l0, bt_l1, bt_r1, bt_r0,
                    _quad_face_normal(bt_l0, bt_l1, bt_r1, (0.0, 0.0, 1.0)),
                    MATERIAL_RAIL_BALLAST, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
                )
                # Suppress overlapping outer ballast skirts right inside switch frogs
                if not (near_switch[i] and near_switch[i + 1]):
                    tgt.add_quad(
                        bb_l0, bb_l1, bt_l1, bt_l0,
                        _quad_face_normal(bb_l0, bb_l1, bt_l1, (-n0x, -n0y, 0.0)),
                        MATERIAL_RAIL_BALLAST, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
                    )
                    tgt.add_quad(
                        bt_r0, bt_r1, bb_r1, bb_r0,
                        _quad_face_normal(bt_r0, bt_r1, bb_r1, (n0x, n0y, 0.0)),
                        MATERIAL_RAIL_BALLAST, (0.0, s0), (0.0, s1), (1.0, s1), (1.0, s0),
                    )

        # 2. Flush Level Crossing Deck Panels + Flangeways
        if any(crossing_flags):
            _emit_crossing_deck_panels(
                lod0, col, pts, base_z, raw_seg_lens, normals, crossing_flags, gauge_m=railway.gauge_m
            )
            _emit_crossing_deck_panels(
                lod1, None, pts, base_z, raw_seg_lens, normals, crossing_flags, gauge_m=railway.gauge_m
            )

    # 3. Sleepers (шпалы) in LOD0 ONLY (skip street-running tramways & crossings)
    if include_sleepers and railway.railway != "tram":
        sleeper_mat = (
            MATERIAL_RAIL_SLEEPER_WOOD
            if railway.service in {"siding", "spur", "yard", "crossover"}
            else MATERIAL_RAIL_SLEEPER_CONCRETE
        )
        _emit_sleepers(
            lod0,
            pts,
            base_z,
            raw_seg_lens,
            seg_tangents,
            crossing_flags,
            sleeper_material=sleeper_mat,
            spacing_m=sleeper_spacing_m,
        )

    # 4. R65 Steel Rails (LOD0 detailed foot/web/head + LOD1 bold visible rails)
    _emit_r65_rails(
        lod0,
        pts,
        base_z,
        raw_seg_lens,
        normals,
        crossing_flags,
        gauge_m=railway.gauge_m,
        lod_level=0,
        include_guard_rails=railway.bridge,
    )
    _emit_r65_rails(
        lod1,
        pts,
        base_z,
        raw_seg_lens,
        normals,
        crossing_flags,
        gauge_m=railway.gauge_m,
        lod_level=1,
        include_guard_rails=False,
    )

    # 5. Overhead Catenary (ONLY when confirmed electrified=True and not in a tunnel!)
    if include_catenary and railway.electrified and not railway.tunnel:
        # Place masts on the outer side of double tracks (whichever side was NOT clamped)
        right_clamped = float(r_bot_hw.mean()) < BALLAST_BOTTOM_HALF_WIDTH_M - 0.05
        left_clamped = float(l_bot_hw.mean()) < BALLAST_BOTTOM_HALF_WIDTH_M - 0.05
        mast_side = -1.0 if (right_clamped and not left_clamped) else 1.0
        _emit_catenary(lod0, lod1, col, pts, base_z, raw_seg_lens, seg_tangents, crossing_flags, mast_side=mast_side)

    return lod0, lod1, col


def build_railway_geometry(
    railway: Railway,
    z_profile: NDArray[np.float64] | None = None,
    ground_sampler: Callable[[float, float], float] | None = None,
    roads: Sequence[Road] | None = None,
    *,
    road_index: RoadCrossingIndex | None = None,
    all_railways: Sequence[Railway] | None = None,
    rail_tree: STRtree | None = None,
    switch_points: Sequence[tuple[float, float]] | None = None,
    water_network: Any | None = None,
    include_sleepers: bool = True,
    sleeper_spacing_m: float = SLEEPER_SPACING_M,
    include_catenary: bool = True,
    allow_zero_z: bool = False,
) -> RailwayMesh:
    """Generate LOD0 3D railway geometry (1520mm R65 rails, sleepers, ballast, bridges, crossings).

    Backward-compatible entry point returning the primary ``RailwayMesh``.
    For LOD1 and ``Colmesh-1`` as well, use :func:`build_railway_geometry_bundle`.
    """
    lod0, _, _ = build_railway_geometry_bundle(
        railway,
        z_profile=z_profile,
        ground_sampler=ground_sampler,
        roads=roads,
        road_index=road_index,
        all_railways=all_railways,
        rail_tree=rail_tree,
        switch_points=switch_points,
        water_network=water_network,
        include_sleepers=include_sleepers,
        include_catenary=include_catenary,
        allow_zero_z=allow_zero_z,
    )
    return lod0


# --------------------------------------------------------------------------- #
# COLLADA 1.4.1 Export (Torque3D LOD Hierarchy + Colmesh-1)
# --------------------------------------------------------------------------- #


def _format_floats(values: Sequence[float], decimals: int = 2) -> str:
    """Format a sequence of floats compactly."""
    fmt = f"{{:.{decimals}f}}"
    return " ".join(fmt.format(v).rstrip("0").rstrip(".") or "0" for v in values)


def _mesh_to_geometry_xml(
    geom_id: str,
    geom_name: str,
    mesh: RailwayMesh,
    *,
    include_uvs: bool = True,
) -> tuple[str, list[str]]:
    """Serialize a ``RailwayMesh`` into a compact welded COLLADA ``<geometry>`` XML block."""
    # Weld duplicate positions, normals, and UVs so sleeper-dense LOD0 chunks stay small on disk
    pos_map: dict[tuple[int, int, int], int] = {}
    w_pos: list[tuple[float, float, float]] = []
    pos_remap: list[int] = [0] * len(mesh.positions)
    for idx, p in enumerate(mesh.positions):
        key = (round(p[0] * 10000.0), round(p[1] * 10000.0), round(p[2] * 10000.0))
        mapped = pos_map.get(key)
        if mapped is None:
            mapped = len(w_pos)
            pos_map[key] = mapped
            w_pos.append(p)
        pos_remap[idx] = mapped

    norm_map: dict[tuple[int, int, int], int] = {}
    w_norm: list[tuple[float, float, float]] = []
    norm_remap: list[int] = [0] * len(mesh.normals)
    for idx, n in enumerate(mesh.normals):
        key = (round(n[0] * 1000.0), round(n[1] * 1000.0), round(n[2] * 1000.0))
        mapped = norm_map.get(key)
        if mapped is None:
            mapped = len(w_norm)
            norm_map[key] = mapped
            w_norm.append(n)
        norm_remap[idx] = mapped

    pos_flat = [c for p in w_pos for c in p]
    norm_flat = [c for n in w_norm for c in n]
    pos_str = _format_floats(pos_flat)
    norm_str = _format_floats(norm_flat)

    egid = escape(geom_id)
    egname = escape(geom_name)

    uv_source_xml = ""
    uv_remap: list[int] = []
    if include_uvs:
        uv_map: dict[tuple[int, int], int] = {}
        w_uv: list[tuple[float, float]] = []
        uv_remap = [0] * len(mesh.uvs)
        for idx, uv in enumerate(mesh.uvs):
            key = (round(uv[0] * 1000.0), round(uv[1] * 1000.0))
            mapped = uv_map.get(key)
            if mapped is None:
                mapped = len(w_uv)
                uv_map[key] = mapped
                w_uv.append(uv)
            uv_remap[idx] = mapped
        uv_flat = [c for uv in w_uv for c in uv]
        uv_str = _format_floats(uv_flat)
        uv_source_xml = f"""
        <source id="{egid}-map-0">
          <float_array id="{egid}-map-0-array" count="{len(uv_flat)}">{uv_str}</float_array>
          <technique_common>
            <accessor source="#{egid}-map-0-array" count="{len(w_uv)}" stride="2">
              <param name="S" type="float"/>
              <param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>"""

    mat_groups = mesh.all_material_groups()
    tri_blocks: list[str] = []
    used_mats: list[str] = []

    if include_uvs:
        for mat_name in sorted(mat_groups):
            tris = mat_groups[mat_name]
            if not tris:
                continue
            used_mats.append(mat_name)
            p_str = " ".join(
                f"{pos_remap[vi]} {norm_remap[ni]} {uv_remap[uvi]}"
                for tri in tris
                for vi, ni, uvi in tri
            )
            em = escape(mat_name)
            tri_blocks.append(
                f"""        <triangles material="{em}" count="{len(tris)}">
          <input semantic="VERTEX" source="#{egid}-vertices" offset="0"/>
          <input semantic="NORMAL" source="#{egid}-normals" offset="1"/>
          <input semantic="TEXCOORD" source="#{egid}-map-0" offset="2" set="0"/>
          <p>{p_str}</p>
        </triangles>"""
            )
    else:
        all_tris = [tri for tris in mat_groups.values() for tri in tris]
        p_str = " ".join(
            f"{pos_remap[vi]} {norm_remap[ni]}" for tri in all_tris for vi, ni, _ in tri
        )
        tri_blocks.append(
            f"""        <triangles count="{len(all_tris)}">
          <input semantic="VERTEX" source="#{egid}-vertices" offset="0"/>
          <input semantic="NORMAL" source="#{egid}-normals" offset="1"/>
          <p>{p_str}</p>
        </triangles>"""
        )

    xml = f"""    <geometry id="{egid}" name="{egname}">
      <mesh>
        <source id="{egid}-positions">
          <float_array id="{egid}-positions-array" count="{len(pos_flat)}">{pos_str}</float_array>
          <technique_common>
            <accessor source="#{egid}-positions-array" count="{len(w_pos)}" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{egid}-normals">
          <float_array id="{egid}-normals-array" count="{len(norm_flat)}">{norm_str}</float_array>
          <technique_common>
            <accessor source="#{egid}-normals-array" count="{len(w_norm)}" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>{uv_source_xml}
        <vertices id="{egid}-vertices">
          <input semantic="POSITION" source="#{egid}-positions"/>
        </vertices>
{chr(10).join(tri_blocks)}
      </mesh>
    </geometry>"""
    return xml, used_mats


def export_railway_dae(
    path: Path,
    mesh: RailwayMesh,
    shape_name: str,
    *,
    lod1_mesh: RailwayMesh | None = None,
    colmesh: RailwayMesh | None = None,
    lod0_px: int = RAIL_LOD0_DETAIL_PX,
    lod1_px: int = RAIL_LOD1_DETAIL_PX,
    nulldetail_px: int = RAIL_NULLDETAIL_PX,
) -> int:
    """Export RailwayMesh into a BeamNG Torque3D LOD + ``Colmesh-1`` COLLADA 1.4.1 file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_name = escape(shape_name)

    geoms_xml: list[str] = []
    start01_children: list[str] = []
    all_mats: set[str] = {MATERIAL_RAIL_BALLAST, MATERIAL_RAIL_STEEL}

    def _add_visual_lod(lod_tag: str, detail_px: int, lod_mesh: RailwayMesh) -> None:
        if lod_mesh.triangle_count == 0:
            return
        node_name = f"{shape_name}_a{int(detail_px)}"
        geom_id = f"{shape_name}-{lod_tag}-mesh"
        g_xml, mats = _mesh_to_geometry_xml(geom_id, node_name, lod_mesh, include_uvs=True)
        geoms_xml.append(g_xml)
        all_mats.update(mats)
        bind_lines = "\n".join(
            f"""                <instance_material symbol="{escape(m)}" target="#{escape(m)}">
                  <bind_vertex_input semantic="{_BEAMNG_TEXCOORD_CHANNEL}" input_semantic="TEXCOORD" input_set="0"/>
                </instance_material>"""
            for m in mats
        )
        start01_children.append(
            f"""          <node id="{escape(node_name)}" name="{escape(node_name)}" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{escape(geom_id)}" name="{escape(node_name)}">
              <bind_material>
                <technique_common>
{bind_lines}
                </technique_common>
              </bind_material>
            </instance_geometry>
          </node>"""
        )

    _add_visual_lod("lod0", lod0_px, mesh)
    if lod1_mesh is not None and lod1_mesh.triangle_count > 0:
        _add_visual_lod("lod1", lod1_px, lod1_mesh)

    collision_marker_xml = ""
    if colmesh is not None and colmesh.triangle_count > 0:
        col_geom_id = f"{shape_name}-colmesh"
        c_xml, _ = _mesh_to_geometry_xml(col_geom_id, "Colmesh-1", colmesh, include_uvs=False)
        geoms_xml.append(c_xml)
        start01_children.append(
            f"""          <node id="Colmesh-1" name="Colmesh-1" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{escape(col_geom_id)}" name="Colmesh-1"/>
          </node>"""
        )
        collision_marker_xml = """
        <node id="collision-1" name="collision-1" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>"""

    nulldetail_xml = ""
    if nulldetail_px > 0:
        nd = f"nulldetail{int(nulldetail_px)}"
        nulldetail_xml = f"""
        <node id="{nd}" name="{nd}" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>"""

    effects_xml: list[str] = []
    materials_xml: list[str] = []
    for mat_name in sorted(all_mats):
        r, g, b, a = _MATERIAL_DIFFUSE_RGBA.get(mat_name, (0.6, 0.6, 0.6, 1.0))
        em = escape(mat_name)
        effects_xml.append(
            f"""    <effect id="{safe_name}-{em}-effect">
      <profile_COMMON>
        <technique sid="common">
          <lambert><diffuse><color>{r:.3f} {g:.3f} {b:.3f} {a:.3f}</color></diffuse></lambert>
        </technique>
      </profile_COMMON>
    </effect>"""
        )
        materials_xml.append(
            f"""    <material id="{em}" name="{em}">
      <instance_effect url="#{safe_name}-{em}-effect"/>
    </material>"""
        )

    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor>
      <author>ivanovo2beam</author>
      <authoring_tool>ivanovo2beam railway system v2</authoring_tool>
    </contributor>
    <created>{_FIXED_TIMESTAMP}</created>
    <modified>{_FIXED_TIMESTAMP}</modified>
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
{chr(10).join(geoms_xml)}
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="base00" name="base00" type="NODE">
        <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        <node id="start01" name="start01" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
{chr(10).join(start01_children)}
        </node>{collision_marker_xml}{nulldetail_xml}
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene>
    <instance_visual_scene url="#Scene"/>
  </scene>
</COLLADA>
"""
    data = xml.encode("utf-8")
    path.write_bytes(data)
    return len(data)


# --------------------------------------------------------------------------- #
# BeamNG 0.41 PBR Materials
# --------------------------------------------------------------------------- #


def emit_railways_materials(level_dir: Path, level_id: str) -> Path:
    """Emit ``levels/<id>/art/shapes/railways/main.materials.json``.

    All referenced ``/assets/materials/...`` PBR textures are verified to exist
    inside BeamNG.drive 0.41 base game content archives.
    """
    materials_path = level_dir / "art" / "shapes" / "railways" / "main.materials.json"
    materials_path.parent.mkdir(parents=True, exist_ok=True)

    def _mat(name: str, stage: dict[str, Any], *, ground_type: str | None = None) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "name": name,
            "mapTo": name,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", name),
            "Stages": [stage],
            "version": 1.5,
        }
        if ground_type is not None:
            entry["groundType"] = ground_type
        return entry

    materials_doc = {
        MATERIAL_RAIL_BALLAST: _mat(
            MATERIAL_RAIL_BALLAST,
            {
                "ambientOcclusionMap": "/assets/materials/terrain/soil/t_gravel/t_gravel_ao.png",
                "baseColorMap": "/assets/materials/terrain/soil/t_gravel/t_gravel_b.png",
                "normalMap": "/assets/materials/terrain/soil/t_gravel/t_gravel_nm.png",
                "roughnessMap": "/assets/materials/terrain/soil/t_gravel/t_gravel_r.png",
                "baseColorFactor": [0.62, 0.64, 0.68, 1.0],
                "roughnessFactor": 0.90,
            },
            ground_type="GRAVEL",
        ),
        MATERIAL_RAIL_STEEL: _mat(
            MATERIAL_RAIL_STEEL,
            {
                "baseColorMap": "/assets/materials/tileable/metal/aircraft_corrugated_metal/aircraft_corrugated_metal_d.dds",
                "normalMap": "/assets/materials/tileable/metal/aircraft_corrugated_metal/aircraft_corrugated_metal_n.dds",
                "roughnessMap": "/assets/materials/tileable/metal/aircraft_corrugated_metal/aircraft_corrugated_metal_r.dds",
                "baseColorFactor": [0.98, 0.99, 1.0, 1.0],
                "metallicFactor": 0.99,
                "roughnessFactor": 0.12,
            },
            ground_type="METAL",
        ),
        MATERIAL_RAIL_STEEL_RUST: _mat(
            MATERIAL_RAIL_STEEL_RUST,
            {
                "ambientOcclusionMap": "/assets/materials/tileable/metal/ind_metal_rust/t_ind_metal_rust_ao.data.dds",
                "baseColorMap": "/assets/materials/tileable/metal/ind_metal_rust/t_ind_metal_rust_b.color.dds",
                "metallicMap": "/assets/materials/tileable/metal/ind_metal_rust/t_ind_metal_rust_m.data.dds",
                "normalMap": "/assets/materials/tileable/metal/ind_metal_rust/t_ind_metal_rust_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/metal/ind_metal_rust/t_ind_metal_rust_r.data.dds",
                "baseColorFactor": [0.58, 0.34, 0.22, 1.0],
                "metallicFactor": 0.62,
                "roughnessFactor": 0.76,
            },
            ground_type="METAL",
        ),
        MATERIAL_RAIL_SLEEPER_CONCRETE: _mat(
            MATERIAL_RAIL_SLEEPER_CONCRETE,
            {
                "ambientOcclusionMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_ao.data.dds",
                "baseColorMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_b.color.dds",
                "normalMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_r.data.dds",
                "baseColorFactor": [0.88, 0.89, 0.91, 1.0],
                "roughnessFactor": 0.84,
            },
            ground_type="CONCRETE",
        ),
        MATERIAL_RAIL_SLEEPER_WOOD: _mat(
            MATERIAL_RAIL_SLEEPER_WOOD,
            {
                "ambientOcclusionMap": "/assets/materials/tileable/wood/oldwood/t_old_wood_ao.data.dds",
                "baseColorMap": "/assets/materials/tileable/wood/oldwood/t_old_wood_b.color.dds",
                "normalMap": "/assets/materials/tileable/wood/oldwood/t_old_wood_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/wood/oldwood/t_old_wood_r.data.dds",
                "baseColorFactor": [0.28, 0.20, 0.14, 1.0],
                "roughnessFactor": 0.88,
            },
            ground_type="WOOD",
        ),
        MATERIAL_RAIL_CONCRETE: _mat(
            MATERIAL_RAIL_CONCRETE,
            {
                "ambientOcclusionMap": "/assets/materials/tileable/concrete/ind_concrete/t_ind_concrete_ao.data.dds",
                "baseColorMap": "/assets/materials/tileable/concrete/ind_concrete/t_ind_concrete_b.color.dds",
                "normalMap": "/assets/materials/tileable/concrete/ind_concrete/t_ind_concrete_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/concrete/ind_concrete/t_ind_concrete_r.data.dds",
                "roughnessFactor": 0.86,
            },
            ground_type="CONCRETE",
        ),
        MATERIAL_RAIL_CROSSING_DECK: _mat(
            MATERIAL_RAIL_CROSSING_DECK,
            {
                "ambientOcclusionMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_ao.data.dds",
                "baseColorMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_b.color.dds",
                "normalMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/concrete/concrete_precast1/t_concrete_precast1_r.data.dds",
                "baseColorFactor": [0.62, 0.63, 0.64, 1.0],
                "roughnessFactor": 0.86,
            },
            ground_type="CONCRETE",
        ),
        MATERIAL_RAIL_SIGN_RED: _mat(
            MATERIAL_RAIL_SIGN_RED,
            {
                "baseColorMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_b.color.dds",
                "metallicMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_m.data.dds",
                "normalMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_r.data.dds",
                "baseColorFactor": [0.88, 0.09, 0.08, 1.0],
                "metallicFactor": 0.16,
                "roughnessFactor": 0.32,
            },
            ground_type="METAL",
        ),
        MATERIAL_RAIL_SIGN_WHITE: _mat(
            MATERIAL_RAIL_SIGN_WHITE,
            {
                "baseColorMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_b.color.dds",
                "metallicMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_m.data.dds",
                "normalMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_r.data.dds",
                "baseColorFactor": [0.95, 0.95, 0.92, 1.0],
                "metallicFactor": 0.10,
                "roughnessFactor": 0.34,
            },
            ground_type="METAL",
        ),
        MATERIAL_RAIL_SIGNAL_DARK: _mat(
            MATERIAL_RAIL_SIGNAL_DARK,
            {
                "baseColorMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_b.color.dds",
                "metallicMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_m.data.dds",
                "normalMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_r.data.dds",
                "baseColorFactor": [0.16, 0.17, 0.18, 1.0],
                "metallicFactor": 0.55,
                "roughnessFactor": 0.52,
            },
            ground_type="METAL",
        ),
        MATERIAL_RAIL_SIGNAL_LAMP: _mat(
            MATERIAL_RAIL_SIGNAL_LAMP,
            {
                "baseColorMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_b.color.dds",
                "normalMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_nm.normal.dds",
                "roughnessMap": "/assets/materials/tileable/metal/ind_metal/t_ind_metal_r.data.dds",
                "baseColorFactor": [0.96, 0.22, 0.12, 1.0],
                "emissive": True,
                "glow": True,
                "roughnessFactor": 0.18,
            },
        ),
    }

    materials_path.write_text(json.dumps(materials_doc, indent=2), encoding="utf-8")
    return materials_path


# --------------------------------------------------------------------------- #
# Map Layer Export (railways_map.json)
# --------------------------------------------------------------------------- #


def export_railways_map_json(
    level_dir: Path,
    level_id: str,
    railways: Sequence[Railway],
    *,
    profiles: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] | None = None,
    crossings: Sequence[LevelCrossingNode] | None = None,
    infrastructure: RailwayInfrastructure | None = None,
    switches: Sequence[RailwaySwitch] | None = None,
) -> Path:
    """Export lightweight ``railways_map.json`` for RusNG Maps & World Inspector."""
    out_path = level_dir / "railways_map.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tracks_json: list[dict[str, Any]] = []
    total_len_m = 0.0
    for rw in railways:
        if rw.points.shape[0] < 2:
            continue
        total_len_m += rw.length_m
        if profiles is not None and rw.osm_id in profiles:
            p_xy, p_z = profiles[rw.osm_id]
            pts_list = [
                [round(float(p_xy[i, 0]), 2), round(float(p_xy[i, 1]), 2), round(float(p_z[i]), 2)]
                for i in range(p_xy.shape[0])
            ]
        else:
            pts_list = [[round(float(p[0]), 2), round(float(p[1]), 2), 0.0] for p in rw.points]
        tracks_json.append(
            {
                "osm_id": rw.osm_id,
                "railway": rw.railway,
                "name": rw.name,
                "service": rw.service,
                "gauge_m": rw.gauge_m,
                "electrified": rw.electrified,
                "bridge": rw.bridge,
                "tunnel": rw.tunnel,
                "layer": rw.layer,
                "maxspeed_kph": rw.maxspeed_kph,
                "length_m": round(rw.length_m, 2),
                "points": pts_list,
            }
        )

    stations_json = [
        {
            "osm_id": st.osm_id,
            "name": st.name,
            "kind": st.kind,
            "position": [round(st.position_xy[0], 2), round(st.position_xy[1], 2)],
            "lon": round(st.lon, 6),
            "lat": round(st.lat, 6),
        }
        for st in (infrastructure.stations if infrastructure else ())
    ]
    platforms_json = [
        {
            "osm_id": pl.osm_id,
            "name": pl.name,
            "is_area": pl.is_area,
            "height_m": pl.height_m,
            "points": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pl.points],
        }
        for pl in (infrastructure.platforms if infrastructure else ())
    ]
    crossings_json = [
        {
            "osm_id": cr.osm_id,
            "position": [round(cr.position_xy[0], 2), round(cr.position_xy[1], 2)],
            "track_count": cr.track_count,
            "has_barrier": cr.has_barrier,
            "has_lights": cr.has_lights,
            "road_highway": cr.road_highway,
        }
        for cr in (crossings or ())
    ]
    signals_json = [
        {
            "osm_id": sg.osm_id,
            "position": [round(sg.position_xy[0], 2), round(sg.position_xy[1], 2)],
            "kind": sg.kind,
        }
        for sg in (infrastructure.signals if infrastructure else ())
    ]
    sw_all = switches if switches is not None else (infrastructure.switches if infrastructure else ())
    switches_json = [
        {
            "osm_id": sw.osm_id,
            "position": [round(sw.position_xy[0], 2), round(sw.position_xy[1], 2)],
            "degree": sw.degree,
        }
        for sw in sw_all
    ]

    doc = {
        "version": 2,
        "level_id": level_id,
        "gauge_default_m": RUSSIAN_GAUGE_M,
        "summary": {
            "tracks": len(tracks_json),
            "total_length_km": round(total_len_m / 1000.0, 3),
            "bridges": sum(1 for rw in railways if rw.bridge),
            "electrified_tracks": sum(1 for rw in railways if rw.electrified),
            "level_crossings": len(crossings_json),
            "platforms": len(platforms_json),
            "stations": len(stations_json),
            "signals": len(signals_json),
            "switches": len(switches_json),
        },
        "tracks": tracks_json,
        "stations": stations_json,
        "platforms": platforms_json,
        "level_crossings": crossings_json,
        "signals": signals_json,
        "switches": switches_json,
    }
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


# --------------------------------------------------------------------------- #
# Scene Object & Chunked Export
# --------------------------------------------------------------------------- #


def build_railway_scene_object(
    railway: Railway,
    level_id: str,
    *,
    shape_path: str | None = None,
    parent: str = "railways",
    collision_type: str = "Visible Mesh Final",
) -> dict[str, Any]:
    """Place procedural railway track as a BeamNG ``TSStatic`` scene object."""
    key = f"railway_way{railway.osm_id}"
    if shape_path is None:
        shape_path = f"/levels/{level_id}/art/shapes/railways/{key}.dae"

    return {
        "class": "TSStatic",
        "persistentId": stable_uuid(level_id, "TSStatic", key),
        "__parent": parent,
        "position": [0.0, 0.0, 0.0],
        "shapeName": shape_path,
        "scale": [1.0, 1.0, 1.0],
        "collisionType": collision_type,
        "decalType": "None",
    }


def _split_railway_by_chunks(
    rw: Railway,
    pts: NDArray[np.float64],
    z_prof: NDArray[np.float64],
    chunk_size_m: float,
) -> list[tuple[tuple[int, int], Railway, NDArray[np.float64]]]:
    """Assign or split a railway into ``chunk_size_m`` spatial sectors while keeping exact Z."""
    if pts.shape[0] < 2 or chunk_size_m <= 0.0:
        return []
    min_sx = math.floor(float(pts[:, 0].min()) / chunk_size_m)
    max_sx = math.floor(float(pts[:, 0].max()) / chunk_size_m)
    min_sy = math.floor(float(pts[:, 1].min()) / chunk_size_m)
    max_sy = math.floor(float(pts[:, 1].max()) / chunk_size_m)

    # Fast path: fits inside a single chunk or is shorter than half a chunk
    if (min_sx == max_sx and min_sy == max_sy) or rw.length_m <= chunk_size_m * 0.5:
        mid_x = 0.5 * (float(pts[:, 0].min()) + float(pts[:, 0].max()))
        mid_y = 0.5 * (float(pts[:, 1].min()) + float(pts[:, 1].max()))
        key = (math.floor(mid_x / chunk_size_m), math.floor(mid_y / chunk_size_m))
        return [(key, Railway(
            osm_id=rw.osm_id, railway=rw.railway, points=pts, gauge_m=rw.gauge_m,
            electrified=rw.electrified, bridge=rw.bridge, tunnel=rw.tunnel, layer=rw.layer,
            name=rw.name, service=rw.service, maxspeed_kph=rw.maxspeed_kph, priority=rw.priority,
        ), z_prof)]

    # Split long ways across spatial sector runs (preserving overlap vertex for exact seam continuity)
    pieces: list[tuple[tuple[int, int], Railway, NDArray[np.float64]]] = []
    cur_key = (
        math.floor(0.5 * (float(pts[0, 0]) + float(pts[1, 0])) / chunk_size_m),
        math.floor(0.5 * (float(pts[0, 1]) + float(pts[1, 1])) / chunk_size_m),
    )
    start_i = 0
    for i in range(1, pts.shape[0] - 1):
        seg_key = (
            math.floor(0.5 * (float(pts[i, 0]) + float(pts[i + 1, 0])) / chunk_size_m),
            math.floor(0.5 * (float(pts[i, 1]) + float(pts[i + 1, 1])) / chunk_size_m),
        )
        if seg_key != cur_key:
            sub_pts = pts[start_i : i + 1]
            sub_z = z_prof[start_i : i + 1]
            pieces.append((cur_key, Railway(
                osm_id=rw.osm_id, railway=rw.railway, points=sub_pts, gauge_m=rw.gauge_m,
                electrified=rw.electrified, bridge=rw.bridge, tunnel=rw.tunnel, layer=rw.layer,
                name=rw.name, service=rw.service, maxspeed_kph=rw.maxspeed_kph, priority=rw.priority,
            ), sub_z))
            start_i = i
            cur_key = seg_key

    sub_pts = pts[start_i:]
    sub_z = z_prof[start_i:]
    pieces.append((cur_key, Railway(
        osm_id=rw.osm_id, railway=rw.railway, points=sub_pts, gauge_m=rw.gauge_m,
        electrified=rw.electrified, bridge=rw.bridge, tunnel=rw.tunnel, layer=rw.layer,
        name=rw.name, service=rw.service, maxspeed_kph=rw.maxspeed_kph, priority=rw.priority,
    ), sub_z))
    return pieces


def export_railways(
    railways: Sequence[Railway],
    level_id: str,
    level_dir: Path,
    *,
    roads: Sequence[Road] | None = None,
    ground_sampler: Callable[[float, float], float] | None = None,
    build: object | None = None,
    osm_data: OsmData | None = None,
    projection: RegionProjection | None = None,
    water_network: Any | None = None,
    infrastructure: RailwayInfrastructure | None = None,
    clip_bounds: tuple[float, float, float, float] | None = None,
    chunk_size_m: float = DEFAULT_RAIL_CHUNK_SIZE_M,
    batch_chunks: bool = True,
    parent: str = "railways",
    include_sleepers: bool = True,
    sleeper_spacing_m: float | None = None,
    include_catenary: bool = True,
    emit_map_json: bool = True,
    allow_zero_z: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Export railways, bridges, crossings, platforms, signals, and catenary to BeamNG.

    Each spatial chunk (default 800 m) is written as a Torque3D multi-LOD COLLADA
    file (``detail_lod0_200`` + ``detail_lod1_40`` + lightweight ``Colmesh-1`` +
    ``collision-1`` + ``nulldetail4``) with ``collisionType: "Collision Mesh"``.
    Also emits ``art/shapes/railways/main.materials.json`` and ``railways_map.json``.
    """
    valid_railways = [rw for rw in railways if rw.points.shape[0] >= 2]
    if not valid_railways:
        return [], {
            "exported": 0,
            "chunks": 0,
            "railways": 0,
            "triangles": 0,
            "lod1_triangles": 0,
            "colmesh_triangles": 0,
        }

    eff_sampler = ground_sampler if ground_sampler is not None else _make_ground_sampler_from_build(build)
    zero_z_warning = False
    if eff_sampler is None and build is None:
        zero_z_warning = True
        if not allow_zero_z:
            msg = (
                "export_railways() called without ground_sampler or build! "
                "Railways will be placed at Z=0.0 (underground relative to DEM terrain). "
                "Pass ground_sampler=... or build=build (or allow_zero_z=True in synthetic unit tests)."
            )
            logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

    railways_dir = level_dir / "art" / "shapes" / "railways"
    railways_dir.mkdir(parents=True, exist_ok=True)

    # Auto-relax sleeper density on large (>= 16 km) maps to stay under GPU bindless arena cap
    if sleeper_spacing_m is None:
        all_xs = [float(rw.points[:, 0].min()) for rw in valid_railways] + [float(rw.points[:, 0].max()) for rw in valid_railways]
        all_ys = [float(rw.points[:, 1].min()) for rw in valid_railways] + [float(rw.points[:, 1].max()) for rw in valid_railways]
        span_m = max(max(all_xs) - min(all_xs), max(all_ys) - min(all_ys))
        eff_sleeper_spacing = 1.00 if span_m >= 16_000.0 else SLEEPER_SPACING_M
    else:
        eff_sleeper_spacing = float(sleeper_spacing_m)

    road_index = RoadCrossingIndex.from_roads(roads) if roads else None
    rail_tree = STRtree([LineString(rw.points) for rw in valid_railways])

    # Extract OSM railway infrastructure when osm_data + projection are provided
    infra = infrastructure
    if infra is None and osm_data is not None and projection is not None:
        infra = extract_railway_infrastructure(
            osm_data, projection, valid_railways, clip_bounds=clip_bounds
        )
    switches = infra.switches if infra is not None else detect_railway_switches(valid_railways)
    switch_pts = [sw.position_xy for sw in switches]

    # Detect unified road-rail level crossings (geometric + OSM nodes)
    crossings = detect_level_crossings(
        valid_railways,
        roads,
        road_index=road_index,
        osm_crossings=(infra.level_crossings if infra is not None else None),
    )

    # Precompute chain-connected smoothed 3D elevation profiles across entire network
    profiles = compute_network_rail_profiles(
        valid_railways,
        ground_sampler=eff_sampler,
        build=build,
        water_network=water_network,
        roads=roads,
        road_index=road_index,
    )

    scene_objects: list[dict[str, Any]] = []
    total_lod0_tris = 0
    total_lod1_tris = 0
    total_col_tris = 0
    min_z = float("inf")
    max_z = float("-inf")

    for _, (_, pz) in profiles.items():
        if pz.size > 0:
            min_z = min(min_z, float(pz.min()))
            max_z = max(max_z, float(pz.max()))

    if not batch_chunks:
        for rw in valid_railways:
            p_pts, p_z = profiles.get(rw.osm_id, (rw.points, np.zeros(rw.points.shape[0], dtype=np.float64)))
            rw_prof = Railway(
                osm_id=rw.osm_id, railway=rw.railway, points=p_pts, gauge_m=rw.gauge_m,
                electrified=rw.electrified, bridge=rw.bridge, tunnel=rw.tunnel, layer=rw.layer,
                name=rw.name, service=rw.service, maxspeed_kph=rw.maxspeed_kph, priority=rw.priority,
            )
            lod0, lod1, col = build_railway_geometry_bundle(
                rw_prof,
                z_profile=p_z,
                ground_sampler=eff_sampler,
                road_index=road_index,
                all_railways=valid_railways,
                rail_tree=rail_tree,
                switch_points=switch_pts,
                water_network=water_network,
                include_sleepers=include_sleepers,
                sleeper_spacing_m=eff_sleeper_spacing,
                include_catenary=include_catenary,
                allow_zero_z=True,
            )
            if lod0.triangle_count == 0:
                continue
            dae_path = railways_dir / f"railway_way{rw.osm_id}.dae"
            export_railway_dae(dae_path, lod0, f"railway_way{rw.osm_id}", lod1_mesh=lod1, colmesh=col)
            scene_objects.append(
                build_railway_scene_object(rw, level_id, parent=parent, collision_type="Collision Mesh")
            )
            total_lod0_tris += lod0.triangle_count
            total_lod1_tris += lod1.triangle_count
            total_col_tris += col.triangle_count

        emit_railways_materials(level_dir, level_id)
        if emit_map_json:
            export_railways_map_json(
                level_dir,
                level_id,
                valid_railways,
                profiles=profiles,
                crossings=crossings,
                infrastructure=infra,
                switches=switches,
            )
        return scene_objects, {
            "exported": len(scene_objects),
            "chunks": 0,
            "railways": len(valid_railways),
            "triangles": total_lod0_tris,
            "lod1_triangles": total_lod1_tris,
            "colmesh_triangles": total_col_tris,
            "bridges": sum(1 for rw in valid_railways if rw.bridge),
            "electrified": sum(1 for rw in valid_railways if rw.electrified),
            "level_crossings": len(crossings),
            "platforms": len(infra.platforms) if infra else 0,
            "signals": len(infra.signals) if infra else 0,
            "switches": len(switches),
            "min_z": round(min_z, 2) if math.isfinite(min_z) else 0.0,
            "max_z": round(max_z, 2) if math.isfinite(max_z) else 0.0,
            "zero_z_warning": zero_z_warning,
        }

    # Spatial sector chunking (tracks + crossing props + platforms + signals all merged per chunk)
    chunk_tracks: dict[tuple[int, int], list[tuple[Railway, NDArray[np.float64]]]] = {}
    for rw in valid_railways:
        p_pts, p_z = profiles.get(rw.osm_id, (rw.points, np.zeros(rw.points.shape[0], dtype=np.float64)))
        for key, piece_rw, piece_z in _split_railway_by_chunks(rw, p_pts, p_z, chunk_size_m):
            chunk_tracks.setdefault(key, []).append((piece_rw, piece_z))

    chunk_crossings: dict[tuple[int, int], list[LevelCrossingNode]] = {}
    for cr in crossings:
        key = (
            math.floor((cr.position_xy[0] + 1e-6) / chunk_size_m),
            math.floor((cr.position_xy[1] + 1e-6) / chunk_size_m),
        )
        chunk_crossings.setdefault(key, []).append(cr)

    chunk_platforms: dict[tuple[int, int], list[RailwayPlatform]] = {}
    chunk_signals: dict[tuple[int, int], list[RailwaySignal]] = {}
    if infra is not None:
        for pl in infra.platforms:
            if pl.points.shape[0] < 2:
                continue
            mx = float(pl.points[:, 0].mean())
            my = float(pl.points[:, 1].mean())
            key = (math.floor((mx + 1e-6) / chunk_size_m), math.floor((my + 1e-6) / chunk_size_m))
            chunk_platforms.setdefault(key, []).append(pl)
        for sg in infra.signals:
            key = (
                math.floor((sg.position_xy[0] + 1e-6) / chunk_size_m),
                math.floor((sg.position_xy[1] + 1e-6) / chunk_size_m),
            )
            chunk_signals.setdefault(key, []).append(sg)

    all_chunk_keys = sorted(set(chunk_tracks) | set(chunk_crossings) | set(chunk_platforms) | set(chunk_signals))
    chunk_count = 0

    for sx, sy in all_chunk_keys:
        chunk_name = f"rail_chunk_{sx}_{sy}"
        chunk_cx = (sx + 0.5) * chunk_size_m
        chunk_cy = (sy + 0.5) * chunk_size_m

        chunk_lod0 = RailwayMesh()
        chunk_lod1 = RailwayMesh()
        chunk_col = RailwayMesh()

        for piece_rw, piece_z in chunk_tracks.get((sx, sy), ()):
            sub0, sub1, subc = build_railway_geometry_bundle(
                piece_rw,
                z_profile=piece_z,
                ground_sampler=eff_sampler,
                road_index=road_index,
                all_railways=valid_railways,
                rail_tree=rail_tree,
                switch_points=switch_pts,
                water_network=water_network,
                include_sleepers=include_sleepers,
                sleeper_spacing_m=eff_sleeper_spacing,
                include_catenary=include_catenary,
                allow_zero_z=True,
            )
            chunk_lod0.merge(sub0, offset_xy=(chunk_cx, chunk_cy))
            chunk_lod1.merge(sub1, offset_xy=(chunk_cx, chunk_cy))
            chunk_col.merge(subc, offset_xy=(chunk_cx, chunk_cy))

        if (sx, sy) in chunk_crossings:
            cr0, cr1, crc = build_level_crossing_props_geometry(
                chunk_crossings[(sx, sy)],
                ground_sampler=eff_sampler,
                road_index=road_index,
            )
            chunk_lod0.merge(cr0, offset_xy=(chunk_cx, chunk_cy))
            chunk_lod1.merge(cr1, offset_xy=(chunk_cx, chunk_cy))
            chunk_col.merge(crc, offset_xy=(chunk_cx, chunk_cy))

        for pl in chunk_platforms.get((sx, sy), ()):
            pl0, pl1, plc = build_platform_geometry(pl, ground_sampler=eff_sampler)
            chunk_lod0.merge(pl0, offset_xy=(chunk_cx, chunk_cy))
            chunk_lod1.merge(pl1, offset_xy=(chunk_cx, chunk_cy))
            chunk_col.merge(plc, offset_xy=(chunk_cx, chunk_cy))

        for sg in chunk_signals.get((sx, sy), ()):
            sg0, sg1, sgc = build_railway_signal_geometry(sg, ground_sampler=eff_sampler)
            chunk_lod0.merge(sg0, offset_xy=(chunk_cx, chunk_cy))
            chunk_lod1.merge(sg1, offset_xy=(chunk_cx, chunk_cy))
            chunk_col.merge(sgc, offset_xy=(chunk_cx, chunk_cy))

        if chunk_lod0.triangle_count == 0:
            continue

        dae_path = railways_dir / f"{chunk_name}.dae"
        export_railway_dae(
            dae_path,
            chunk_lod0,
            chunk_name,
            lod1_mesh=chunk_lod1,
            colmesh=chunk_col,
        )
        chunk_count += 1
        total_lod0_tris += chunk_lod0.triangle_count
        total_lod1_tris += chunk_lod1.triangle_count
        total_col_tris += chunk_col.triangle_count

        scene_objects.append(
            {
                "name": chunk_name,
                "class": "TSStatic",
                "persistentId": stable_uuid(level_id, "TSStatic", chunk_name),
                "__parent": parent,
                "position": [round(chunk_cx, 4), round(chunk_cy, 4), 0.0],
                "shapeName": f"/levels/{level_id}/art/shapes/railways/{chunk_name}.dae",
                "scale": [1.0, 1.0, 1.0],
                "collisionType": "Collision Mesh",
                "decalType": "None",
                "meshCulling": False,
            }
        )

    emit_railways_materials(level_dir, level_id)
    if emit_map_json:
        export_railways_map_json(
            level_dir,
            level_id,
            valid_railways,
            profiles=profiles,
            crossings=crossings,
            infrastructure=infra,
            switches=switches,
        )

    return scene_objects, {
        "exported": len(scene_objects),
        "chunks": chunk_count,
        "railways": len(valid_railways),
        "triangles": total_lod0_tris,
        "lod1_triangles": total_lod1_tris,
        "colmesh_triangles": total_col_tris,
        "bridges": sum(1 for rw in valid_railways if rw.bridge),
        "electrified": sum(1 for rw in valid_railways if rw.electrified),
        "level_crossings": len(crossings),
        "platforms": len(infra.platforms) if infra else 0,
        "signals": len(infra.signals) if infra else 0,
        "switches": len(switches),
        "min_z": round(min_z, 2) if math.isfinite(min_z) else 0.0,
        "max_z": round(max_z, 2) if math.isfinite(max_z) else 0.0,
        "zero_z_warning": zero_z_warning,
    }
