"""Procedural Russian trolleybus overhead contact catenary from real OSM data.

Generates visual-only trolleybus overhead wire infrastructure directly from
OpenStreetMap ``trolley_wire=*`` tags and ``route=trolleybus`` relations:

- Twin contact wires (+ and - polarity) spaced ``0.56 m`` apart at
  ``5.50–5.80 m`` above the road surface, following road grade smoothly with
  subtle parabolic catenary sag (``0.06–0.14 m``).
- Adaptive span spacing along horizontal curves (``~14 m`` on tight curves vs
  ``~26 m`` on straights) so twin wires track the trolleybus driving lane
  cleanly around bends with pull-off hangers.
- Transverse span wires (``поперечины``) on two-way avenues and galvanized
  cantilever brackets (``кронштейны``) on one-way / narrow streets.
- Roadside support poles placed strictly outside road carriageways, co-located
  with existing streetlight poles when within ``5.5 m`` and reserved in
  :class:`~ivanovo2beam.roads.semantics.SpatialReservationIndex` so poles never
  collide with signs, signals, buildings, or lanes.
- Clean junction frog/crossing transitions where trolleybus corridors meet,
  with zero NaN/degenerate geometry.
- Exported as spatially chunked Collada 1.4.1 ``.dae`` meshes (``LOD0``/``LOD1``/
  ``nulldetail3`` + pole-only ``Colmesh-1``) toggleable via
  ``roads.trolleybus_wires`` (default ``True``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

import numpy as np

from ivanovo2beam.beamng.level import stable_uuid
from ivanovo2beam.roads.build import CarriagewayIndex, sample_points_z
from ivanovo2beam.roads.semantics import (
    ReservationKind,
    RoadNetworkIR,
    SpatialReservationIndex,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ivanovo2beam.gis.projection import RegionProjection
    from ivanovo2beam.osm.types import OsmData

__all__ = [
    "DEFAULT_TROLLEYBUS_CHUNK_SIZE_M",
    "TROLLEY_MAT_POLE",
    "TROLLEY_MAT_WIRE",
    "TROLLEY_POLE_HEIGHT_M",
    "TROLLEY_WIRE_HEIGHT_M",
    "TROLLEY_WIRE_MAX_HEIGHT_M",
    "TROLLEY_WIRE_MIN_HEIGHT_M",
    "TROLLEY_WIRE_SPACING_M",
    "TrolleybusCorridor",
    "TrolleybusPole",
    "TrolleybusWireSpan",
    "build_trolleybus_chunk_xml",
    "emit_trolleybus_materials",
    "export_trolleybus_catenary",
    "extract_trolleybus_corridors",
    "is_trolleybus_enabled",
]

_FIXED_TIMESTAMP = "2026-01-01T00:00:00Z"

#: Standard Russian trolleybus twin contact wire separation (0.55–0.60 m).
TROLLEY_WIRE_SPACING_M = 0.56
#: Nominal contact wire attachment height above road surface (m).
TROLLEY_WIRE_HEIGHT_M = 5.68
#: Strict lower/upper contact wire clearance bounds above road surface (m).
TROLLEY_WIRE_MIN_HEIGHT_M = 5.40
TROLLEY_WIRE_MAX_HEIGHT_M = 6.00
#: Support pole height above ground (m).
TROLLEY_POLE_HEIGHT_M = 8.80
#: Spatial chunk size for Collada batching (m).
DEFAULT_TROLLEYBUS_CHUNK_SIZE_M = 500.0

TROLLEY_MAT_POLE = "rusng_trolley_pole"
TROLLEY_MAT_WIRE = "rusng_trolley_wire"

_TRUTHY_WIRE = frozenset({"yes", "1", "true", "both", "forward", "backward"})
_FALSY_WIRE = frozenset({"no", "0", "false", "disused", "abandoned"})


def is_trolleybus_enabled(*, enabled: bool | None = None, config: Any = None) -> bool:
    """Resolve whether procedural trolleybus catenary generation is enabled."""
    if enabled is not None:
        return bool(enabled)
    if config is not None:
        roads_cfg = getattr(config, "roads", config)
        return bool(getattr(roads_cfg, "trolleybus_wires", True))
    return True


@dataclass(frozen=True, slots=True)
class TrolleybusCorridor:
    """Normalized trolleybus overhead-wire road corridor."""

    corridor_id: str
    osm_way_id: int
    start_node_id: int
    end_node_id: int
    points_xy: np.ndarray
    width_m: float
    oneway: bool
    lanes_forward: int
    lanes_backward: int
    bridge: bool = False
    wire_direction: str = "both"  # "forward" | "backward" | "both"
    routes: tuple[str, ...] = ()

    @property
    def half_width_m(self) -> float:
        return self.width_m * 0.5


@dataclass(frozen=True, slots=True)
class TrolleybusPole:
    """Roadside trolleybus catenary support pole (or reused streetlight pole)."""

    pole_id: str
    x: float
    y: float
    z: float
    yaw_rad: float
    reused: bool = False


@dataclass(frozen=True, slots=True)
class TrolleybusWireSpan:
    """One 3D overhead cable span (contact wire, transverse span, or bracket)."""

    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    sag_m: float
    kind: str  # "contact" | "span" | "dropper" | "bracket"
    half_width_m: float = 0.018
    segments: int = 4


# --------------------------------------------------------------------------- #
# Extraction from RoadNetworkIR and/or OsmData
# --------------------------------------------------------------------------- #


def extract_trolleybus_corridors(
    *,
    network_ir: RoadNetworkIR | None = None,
    osm_data: OsmData | None = None,
    projection: RegionProjection | None = None,
    clip_bounds: tuple[float, float, float, float] | None = None,
) -> list[TrolleybusCorridor]:
    """Extract trolleybus catenary corridors from ``RoadNetworkIR`` and/or raw ``OsmData``.

    Checks both explicit ``trolley_wire=yes`` way tags and ``route=trolleybus``
    OSM relation membership. Skips tunnels and degenerate (< 2 m) stubs.
    """
    corridors: list[TrolleybusCorridor] = []
    seen_way_ids: set[int] = set()

    # Optional explicit wire direction override lookup from raw OSM tags
    way_dir_by_id: dict[int, str] = {}
    if osm_data is not None:
        for w in osm_data.ways:
            tw = (w.tags.get("trolley_wire") or "").strip().lower()
            if tw in {"forward", "backward", "both"}:
                way_dir_by_id[w.id] = tw

    if network_ir is not None:
        for seg in network_ir.segments:
            if not seg.trolley_wire or not seg.drivable or seg.tunnel or seg.points_xy.shape[0] < 2:
                continue
            pts = np.asarray(seg.points_xy, dtype=np.float64)
            if float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum()) < 2.0:
                continue
            if clip_bounds is not None:
                x0, y0, x1, y1 = clip_bounds
                if not np.any((pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)):
                    continue
            if seg.oneway or seg.lanes_backward <= 0:
                wdir = "forward"
            else:
                wdir = way_dir_by_id.get(seg.osm_way_id, "both")
            corridors.append(
                TrolleybusCorridor(
                    corridor_id=f"tb_{seg.segment_id}",
                    osm_way_id=seg.osm_way_id,
                    start_node_id=seg.start_node_id,
                    end_node_id=seg.end_node_id,
                    points_xy=pts,
                    width_m=float(seg.width_m),
                    oneway=bool(seg.oneway),
                    lanes_forward=max(1, int(seg.lanes_forward)),
                    lanes_backward=max(0, int(seg.lanes_backward)),
                    bridge=bool(seg.bridge),
                    wire_direction=wdir,
                    routes=tuple(seg.trolleybus_routes),
                )
            )
            seen_way_ids.add(seg.osm_way_id)

    # Supplement from raw OsmData if network_ir was omitted or missed a tagged trolleybus way
    if osm_data is not None and projection is not None:
        routes_by_way: dict[int, set[str]] = {}
        for rel in osm_data.relations:
            if (rel.tags.get("route") or "").strip().lower() == "trolleybus":
                r_lbl = (rel.tags.get("ref") or rel.tags.get("name") or f"rel{rel.id}").strip()
                for mtype, ref_id, _ in rel.members:
                    if mtype == "way":
                        routes_by_way.setdefault(ref_id, set()).add(r_lbl)

        for way in osm_data.ways:
            if way.id in seen_way_ids:
                continue
            if "highway" not in way.tags:
                continue
            if (way.tags.get("tunnel") or "").strip().lower() in {"yes", "1", "true", "culvert", "building_passage"}:
                continue
            tw = (way.tags.get("trolley_wire") or "").strip().lower()
            rel_routes = routes_by_way.get(way.id, set())
            has_wire = (tw in _TRUTHY_WIRE) or (bool(rel_routes) and tw not in _FALSY_WIRE)
            if not has_wire:
                continue
            valid_nodes = [nid for nid in way.nodes if nid in osm_data.nodes]
            if len(valid_nodes) < 2:
                continue
            ow_raw = (way.tags.get("oneway") or "").strip().lower()
            if ow_raw == "-1":
                valid_nodes = list(reversed(valid_nodes))
            oneway = ow_raw in {"yes", "1", "true", "-1"} or (way.tags.get("junction") or "").lower() in {"roundabout", "circular"}
            lons = np.asarray([osm_data.nodes[nid][0] for nid in valid_nodes], dtype=np.float64)
            lats = np.asarray([osm_data.nodes[nid][1] for nid in valid_nodes], dtype=np.float64)
            xs, ys = projection.geo_to_world_array(lons, lats)
            pts = np.column_stack((xs, ys))
            if float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum()) < 2.0:
                continue
            if clip_bounds is not None:
                x0, y0, x1, y1 = clip_bounds
                if not np.any((pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)):
                    continue
            try:
                lanes_total = max(1, int(str(way.tags.get("lanes", "2")).split(";")[0]))
            except ValueError:
                lanes_total = 2
            if oneway:
                lf, lb = lanes_total, 0
                wdir = "forward"
            else:
                lf = max(1, lanes_total - lanes_total // 2)
                lb = max(1, lanes_total // 2) if lanes_total >= 2 else 1
                wdir = tw if tw in {"forward", "backward", "both"} else "both"
            width_m = max(4.5 if oneway else 7.0, (lf + lb) * 3.5)
            is_bridge = (way.tags.get("bridge") or "").strip().lower() in {"yes", "1", "true", "viaduct"}
            corridors.append(
                TrolleybusCorridor(
                    corridor_id=f"tb_way{way.id}",
                    osm_way_id=way.id,
                    start_node_id=valid_nodes[0],
                    end_node_id=valid_nodes[-1],
                    points_xy=pts,
                    width_m=width_m,
                    oneway=oneway,
                    lanes_forward=lf,
                    lanes_backward=lb,
                    bridge=is_bridge,
                    wire_direction=wdir,
                    routes=tuple(sorted(rel_routes)),
                )
            )
            seen_way_ids.add(way.id)

    return corridors


# --------------------------------------------------------------------------- #
# Geometry Synthesis (Twin Contact Wires, Span Wires, Brackets & Poles)
# --------------------------------------------------------------------------- #


def _polyline_cum_len(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diffs = np.diff(pts[:, :2], axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(lens)))
    return lens, cum


def _sample_polyline(pts: np.ndarray, cum: np.ndarray, s_m: float) -> tuple[float, float, float, float]:
    total = float(cum[-1])
    if total <= 1e-6 or pts.shape[0] < 2:
        return (float(pts[0, 0]), float(pts[0, 1]), 1.0, 0.0)
    d = max(0.0, min(total, float(s_m)))
    idx = int(np.searchsorted(cum, d, side="right") - 1)
    idx = max(0, min(idx, pts.shape[0] - 2))
    d0, d1 = float(cum[idx]), float(cum[idx + 1])
    span = d1 - d0
    t = 0.0 if span <= 1e-9 else (d - d0) / span
    ax, ay = float(pts[idx, 0]), float(pts[idx, 1])
    bx, by = float(pts[idx + 1, 0]), float(pts[idx + 1, 1])
    dx, dy = bx - ax, by - ay
    slen = math.hypot(dx, dy)
    if slen <= 1e-9:
        return (ax, ay, 1.0, 0.0)
    return (ax + t * dx, ay + t * dy, dx / slen, dy / slen)


def _sample_z_safe(
    x: float,
    y: float,
    *,
    build: object | None = None,
    z_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
    fallback: float = 0.0,
) -> float:
    if z_sampler is not None:
        arr = np.asarray(z_sampler(np.array([[x, y]], dtype=np.float64)), dtype=np.float64)
        val = float(arr[0])
        return val if math.isfinite(val) else fallback
    if build is not None and hasattr(build, "elevations"):
        arr = sample_points_z(np.array([[x, y]], dtype=np.float64), build)
        val = float(arr[0])
        return val if math.isfinite(val) else fallback
    return fallback


def _is_clear_of_carriageways(
    x: float,
    y: float,
    *,
    carriageway_index: CarriagewayIndex | None = None,
    network_ir: RoadNetworkIR | None = None,
    corridors: Sequence[TrolleybusCorridor] = (),
    margin_m: float = 0.70,
) -> bool:
    if carriageway_index is not None:
        cell_size = carriageway_index.cell_size_m
        gx0 = math.floor(x / cell_size)
        gy0 = math.floor(y / cell_size)
        span = 1 if margin_m > 2.5 else 0
        for dx_c in range(-span, span + 1):
            for dy_c in range(-span, span + 1):
                for si in carriageway_index.grid.get((gx0 + dx_c, gy0 + dy_c), ()):
                    seg = carriageway_index.segments[si]
                    dx, dy = seg.bx - seg.ax, seg.by - seg.ay
                    l2 = dx * dx + dy * dy
                    t = max(0.0, min(1.0, ((x - seg.ax) * dx + (y - seg.ay) * dy) / l2)) if l2 > 0.0 else 0.0
                    d = math.hypot(seg.ax + t * dx - x, seg.ay + t * dy - y)
                    if d < seg.half_width + margin_m:
                        return False
    if network_ir is not None:
        for seg_ir in network_ir.segments_near(x, y, radius_m=max(12.0, margin_m + 6.0)):
            if not seg_ir.drivable or seg_ir.tunnel or seg_ir.points_xy.shape[0] < 2:
                continue
            pts = seg_ir.points_xy
            for i in range(pts.shape[0] - 1):
                ax, ay = float(pts[i, 0]), float(pts[i, 1])
                bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
                dx, dy = bx - ax, by - ay
                l2 = dx * dx + dy * dy
                t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2)) if l2 > 0.0 else 0.0
                d = math.hypot(ax + t * dx - x, ay + t * dy - y)
                if d < seg_ir.half_width_m + margin_m:
                    return False
    elif corridors:
        for cor in corridors:
            pts = cor.points_xy
            for i in range(pts.shape[0] - 1):
                ax, ay = float(pts[i, 0]), float(pts[i, 1])
                bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
                dx, dy = bx - ax, by - ay
                l2 = dx * dx + dy * dy
                t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2)) if l2 > 0.0 else 0.0
                d = math.hypot(ax + t * dx - x, ay + t * dy - y)
                if d < cor.half_width_m + margin_m:
                    return False
    return True


def _corridor_wire_lateral_offsets(cor: TrolleybusCorridor) -> list[float]:
    """Return lateral center offsets (along left-normal ``(-ty, tx)``) for each twin-wire pair.

    Trolleybuses normally run in the rightmost lane of each travel direction
    (e.g. centered ~1.75 m left of curb). On 1-lane one-way corridors, wires sit
    over the lane center (offset ``0.0``).
    """
    n_fwd = max(1, cor.lanes_forward)
    n_bwd = max(0, cor.lanes_backward)
    total = max(1, n_fwd + n_bwd)
    lane_w = cor.width_m / float(total)
    center_off = cor.half_width_m - n_bwd * lane_w

    offsets: list[float] = []
    if cor.oneway or n_bwd == 0:
        # Rightmost forward lane (or center on 1-lane street)
        off_fwd = 0.0 if n_fwd == 1 else (center_off - (n_fwd - 0.5) * lane_w)
        offsets.append(off_fwd)
        return offsets

    if cor.wire_direction in {"both", "forward"}:
        # Rightmost forward lane (towards -half_width_m along left-normal)
        off_fwd = center_off - (n_fwd - 0.5) * lane_w
        offsets.append(off_fwd)
    if cor.wire_direction in {"both", "backward"}:
        # Rightmost backward lane (towards +half_width_m along left-normal)
        off_bwd = center_off + (n_bwd - 0.5) * lane_w
        offsets.append(off_bwd)
    return offsets or [0.0]


def _adaptive_support_stations(pts: np.ndarray, cum: np.ndarray) -> list[float]:
    """Choose support stations along ``pts``: ~14 m on sharp bends, ~26 m on straights."""
    total = float(cum[-1])
    if total <= 1e-3:
        return []
    if total <= 16.0:
        return [0.0, total]

    # Sample local turning rate every 4 m to tighten spacing around horizontal curves
    stations: list[float] = [0.0]
    s = 0.0
    while s < total - 1.0:
        _, _, tx0, ty0 = _sample_polyline(pts, cum, max(0.0, s - 4.0))
        _, _, tx1, ty1 = _sample_polyline(pts, cum, min(total, s + 12.0))
        dot = max(-1.0, min(1.0, tx0 * tx1 + ty0 * ty1))
        turn_deg = math.degrees(math.acos(dot))
        step = 13.0 if turn_deg >= 14.0 else (18.0 if turn_deg >= 7.0 else 26.0)
        nxt = s + step
        if total - nxt < 9.0:
            stations.append(total)
            break
        stations.append(nxt)
        s = nxt
    if stations[-1] < total - 1e-3:
        stations.append(total)
    return stations


class _PoleRegistry:
    """Spatial index for deduplicating and co-locating trolleybus support poles."""

    def __init__(
        self,
        existing_poles_xy: Sequence[tuple[float, float]] = (),
        *,
        reuse_radius_m: float = 5.5,
        min_pole_spacing_m: float = 10.0,
    ) -> None:
        self.reuse_radius_m = float(reuse_radius_m)
        self.min_pole_spacing_m = float(min_pole_spacing_m)
        self._existing: list[tuple[float, float]] = [(float(x), float(y)) for x, y in existing_poles_xy]
        self._placed: list[TrolleybusPole] = []
        self._seq = 0

    def find_reusable(self, x: float, y: float) -> tuple[float, float] | None:
        r2 = self.reuse_radius_m * self.reuse_radius_m
        best: tuple[float, float, float] | None = None
        for px, py in self._existing:
            d2 = (px - x) ** 2 + (py - y) ** 2
            if d2 <= r2 and (best is None or d2 < best[0]):
                best = (d2, px, py)
        for pole in self._placed:
            d2 = (pole.x - x) ** 2 + (pole.y - y) ** 2
            if d2 <= r2 and (best is None or d2 < best[0]):
                best = (d2, pole.x, pole.y)
        return (best[1], best[2]) if best is not None else None

    def register_new(
        self,
        x: float,
        y: float,
        z: float,
        yaw_rad: float,
        *,
        res_idx: SpatialReservationIndex | None = None,
    ) -> TrolleybusPole | None:
        r2 = self.min_pole_spacing_m * self.min_pole_spacing_m
        for pole in self._placed:
            if (pole.x - x) ** 2 + (pole.y - y) ** 2 < r2:
                return pole
        if res_idx is not None:
            blocked = (
                ReservationKind.CARRIAGEWAY.value,
                ReservationKind.BRIDGE.value,
                ReservationKind.BUILDING.value,
                ReservationKind.CROSSWALK.value,
                ReservationKind.ISLAND.value,
                ReservationKind.RAIL_CROSSING.value,
                ReservationKind.SIGN.value,
                ReservationKind.SIGNAL.value,
                ReservationKind.GANTRY.value,
            )
            if not res_idx.try_reserve_prop(
                f"trolley_pole_{self._seq + 1}",
                ReservationKind.POLE.value,
                x,
                y,
                radius_m=0.25,
                min_clearance_m=0.35,
                blocked_kinds=blocked,
            ):
                return None
        self._seq += 1
        pole = TrolleybusPole(
            pole_id=f"tb_pole_{self._seq}",
            x=x,
            y=y,
            z=z,
            yaw_rad=yaw_rad,
            reused=False,
        )
        self._placed.append(pole)
        return pole

    @property
    def placed_poles(self) -> list[TrolleybusPole]:
        return list(self._placed)


def build_trolleybus_network_geometry(
    corridors: Sequence[TrolleybusCorridor],
    *,
    build: object | None = None,
    z_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
    carriageway_index: CarriagewayIndex | None = None,
    network_ir: RoadNetworkIR | None = None,
    reservation_index: SpatialReservationIndex | None = None,
    existing_pole_positions: Sequence[tuple[float, float]] = (),
    wire_height_m: float = TROLLEY_WIRE_HEIGHT_M,
    wire_spacing_m: float = TROLLEY_WIRE_SPACING_M,
) -> tuple[list[TrolleybusPole], list[TrolleybusWireSpan], dict[str, Any]]:
    """Synthesize all trolleybus poles, twin contact wires, span wires, and intersection frogs."""
    eff_height = max(TROLLEY_WIRE_MIN_HEIGHT_M + 0.16, min(TROLLEY_WIRE_MAX_HEIGHT_M - 0.15, float(wire_height_m)))
    half_sep = max(0.25, min(0.32, float(wire_spacing_m) * 0.5))

    # Identify shared trolleybus intersection nodes (where >= 2 corridors meet)
    node_corridors: dict[int, list[TrolleybusCorridor]] = {}
    for cor in corridors:
        node_corridors.setdefault(cor.start_node_id, []).append(cor)
        if cor.end_node_id != cor.start_node_id:
            node_corridors.setdefault(cor.end_node_id, []).append(cor)
    junc_nodes_xy: dict[int, tuple[float, float, float]] = {}
    for nid, clist in node_corridors.items():
        if len(clist) >= 2:
            c0 = clist[0]
            pt = c0.points_xy[0] if c0.start_node_id == nid else c0.points_xy[-1]
            max_hw = max(c.half_width_m for c in clist)
            junc_nodes_xy[nid] = (float(pt[0]), float(pt[1]), max_hw + 3.0)

    pole_reg = _PoleRegistry(existing_pole_positions)
    spans: list[TrolleybusWireSpan] = []
    reused_pole_count = 0

    for cor in corridors:
        pts = cor.points_xy
        if pts.shape[0] < 2:
            continue
        _, cum = _polyline_cum_len(pts)
        total_len = float(cum[-1])
        if total_len < 2.0:
            continue

        stations = _adaptive_support_stations(pts, cum)
        if len(stations) < 2:
            continue
        pair_offsets = _corridor_wire_lateral_offsets(cor)
        use_transverse_span = len(pair_offsets) >= 2 or cor.width_m >= 9.0

        # Precompute twin-wire attachment points at every support station
        # pair_pts[pair_idx][station_idx] = (p_plus, p_minus, center_road_z)
        pair_pts: list[list[tuple[tuple[float, float, float], tuple[float, float, float], float]]] = [
            [] for _ in pair_offsets
        ]

        # For bridge corridors, sample dry abutment ground heights at/beyond both ends
        # so overhead wires glide above the bridge deck instead of plunging into the riverbed.
        bridge_z_start = 0.0
        bridge_z_end = 0.0
        if cor.bridge:
            sx0, sy0, stx0, sty0 = _sample_polyline(pts, cum, 0.0)
            sx1, sy1, stx1, sty1 = _sample_polyline(pts, cum, total_len)
            z_s0 = _sample_z_safe(sx0, sy0, build=build, z_sampler=z_sampler)
            z_s1 = _sample_z_safe(sx0 - 2.0 * stx0, sy0 - 2.0 * sty0, build=build, z_sampler=z_sampler, fallback=z_s0)
            z_e0 = _sample_z_safe(sx1, sy1, build=build, z_sampler=z_sampler)
            z_e1 = _sample_z_safe(sx1 + 2.0 * stx1, sy1 + 2.0 * sty1, build=build, z_sampler=z_sampler, fallback=z_e0)
            bridge_z_start = max(z_s0, z_s1)
            bridge_z_end = max(z_e0, z_e1)

        for st_idx, s_m in enumerate(stations):
            cx, cy, tx, ty = _sample_polyline(pts, cum, s_m)
            lnx, lny = -ty, tx
            terrain_z = _sample_z_safe(cx, cy, build=build, z_sampler=z_sampler)
            if cor.bridge:
                t_frac = s_m / total_len if total_len > 1e-6 else 0.0
                bridge_deck_z = bridge_z_start + t_frac * (bridge_z_end - bridge_z_start)
                road_z = max(terrain_z, bridge_deck_z + 0.55)
            else:
                road_z = terrain_z
            wire_z = road_z + eff_height

            station_wire_centers: list[tuple[float, float, float]] = []
            for p_i, lat_off in enumerate(pair_offsets):
                wcx = cx + lat_off * lnx
                wcy = cy + lat_off * lny
                p_plus = (wcx + half_sep * lnx, wcy + half_sep * lny, wire_z)
                p_minus = (wcx - half_sep * lnx, wcy - half_sep * lny, wire_z)
                pair_pts[p_i].append((p_plus, p_minus, road_z))
                station_wire_centers.append((wcx, wcy, wire_z))

            # Skip placing roadside poles right on bridges or inside intersection conflict boxes
            in_junc_box = any(
                (cx - jx) ** 2 + (cy - jy) ** 2 < jr * jr
                for jx, jy, jr in junc_nodes_xy.values()
            )
            if cor.bridge or in_junc_box:
                continue

            verge_off = cor.half_width_m + 1.45
            # Candidate pole positions: right side (and left side for transverse span wires)
            sides = (-1.0, 1.0) if use_transverse_span else (-1.0,)
            support_tops: list[tuple[float, float, float]] = []
            for side_sgn in sides:
                px = cx + side_sgn * verge_off * lnx
                py = cy + side_sgn * verge_off * lny
                reused_xy = pole_reg.find_reusable(px, py)
                if reused_xy is not None:
                    rx, ry = reused_xy
                    if _is_clear_of_carriageways(
                        rx,
                        ry,
                        carriageway_index=carriageway_index,
                        network_ir=network_ir,
                        corridors=corridors,
                        margin_m=0.55,
                    ):
                        rz = _sample_z_safe(rx, ry, build=build, z_sampler=z_sampler, fallback=road_z)
                        support_tops.append((rx, ry, max(wire_z + 0.45, rz + 6.4)))
                        reused_pole_count += 1
                        continue
                if not _is_clear_of_carriageways(
                    px,
                    py,
                    carriageway_index=carriageway_index,
                    network_ir=network_ir,
                    corridors=corridors,
                    margin_m=0.75,
                ):
                    continue
                pz = _sample_z_safe(px, py, build=build, z_sampler=z_sampler, fallback=road_z)
                in_x, in_y = -side_sgn * lnx, -side_sgn * lny
                yaw = math.atan2(in_y, in_x)
                pole = pole_reg.register_new(px, py, pz, yaw, res_idx=reservation_index)
                if pole is not None:
                    support_tops.append((pole.x, pole.y, max(wire_z + 0.45, pole.z + 6.4)))

            # Emit transverse span wire (with droppers) or cantilever bracket arm
            if len(support_tops) >= 2:
                a_top, b_top = support_tops[0], support_tops[1]
                spans.append(TrolleybusWireSpan(a_top, b_top, sag_m=0.14, kind="span", half_width_m=0.015, segments=3))
                # Vertical insulator droppers from transverse span down to each twin contact wire
                for wcx, wcy, wz in station_wire_centers:
                    # Interpolate Z on transverse span above (wcx, wcy)
                    sdx, sdy = b_top[0] - a_top[0], b_top[1] - a_top[1]
                    sl2 = sdx * sdx + sdy * sdy
                    t_d = max(0.05, min(0.95, ((wcx - a_top[0]) * sdx + (wcy - a_top[1]) * sdy) / sl2)) if sl2 > 1e-6 else 0.5
                    span_z = a_top[2] + (b_top[2] - a_top[2]) * t_d - 4.0 * 0.14 * t_d * (1.0 - t_d)
                    if span_z > wz + 0.08:
                        spans.append(
                            TrolleybusWireSpan(
                                (wcx, wcy, span_z),
                                (wcx, wcy, wz),
                                sag_m=0.0,
                                kind="dropper",
                                half_width_m=0.014,
                                segments=1,
                            )
                        )
            elif len(support_tops) == 1 and station_wire_centers:
                p_top = support_tops[0]
                # Cantilever bracket extending from roadside pole out over the farthest twin-wire center
                target_wc = max(
                    station_wire_centers,
                    key=lambda wc: (wc[0] - p_top[0]) ** 2 + (wc[1] - p_top[1]) ** 2,
                )
                arm_z = target_wc[2] + 0.28
                arm_end = (target_wc[0], target_wc[1], arm_z)
                arm_root = (p_top[0], p_top[1], arm_z)
                tie_root = (p_top[0], p_top[1], arm_z + 0.95)
                spans.append(TrolleybusWireSpan(arm_root, arm_end, sag_m=0.0, kind="bracket", half_width_m=0.032, segments=1))
                spans.append(TrolleybusWireSpan(tie_root, arm_end, sag_m=0.0, kind="span", half_width_m=0.014, segments=1))
                spans.append(
                    TrolleybusWireSpan(
                        arm_end,
                        (target_wc[0], target_wc[1], target_wc[2]),
                        sag_m=0.0,
                        kind="dropper",
                        half_width_m=0.014,
                        segments=1,
                    )
                )

        # Emit longitudinal twin contact wire spans between consecutive support stations
        for p_i in range(len(pair_offsets)):
            st_list = pair_pts[p_i]
            for k in range(len(st_list) - 1):
                a_plus, a_minus, rz_a = st_list[k]
                b_plus, b_minus, rz_b = st_list[k + 1]
                horiz = math.hypot(b_plus[0] - a_plus[0], b_plus[1] - a_plus[1])
                if horiz < 0.20 or horiz > 45.0:
                    continue
                # Subtle parabolic catenary sag bounded so mid-span stays >= TROLLEY_WIRE_MIN_HEIGHT_M
                nom_sag = min(0.14, max(0.04, 0.0045 * horiz))
                mid_x = 0.5 * (a_plus[0] + b_plus[0])
                mid_y = 0.5 * (a_plus[1] + b_plus[1])
                mid_road_z = _sample_z_safe(mid_x, mid_y, build=build, z_sampler=z_sampler, fallback=0.5 * (rz_a + rz_b))
                mid_lin_z = 0.5 * (a_plus[2] + b_plus[2])
                max_safe_sag = max(0.0, mid_lin_z - (mid_road_z + TROLLEY_WIRE_MIN_HEIGHT_M))
                eff_sag = min(nom_sag, max_safe_sag)
                n_seg = 4 if horiz >= 15.0 else 2
                spans.append(TrolleybusWireSpan(a_plus, b_plus, sag_m=eff_sag, kind="contact", half_width_m=0.018, segments=n_seg))
                spans.append(TrolleybusWireSpan(a_minus, b_minus, sag_m=eff_sag, kind="contact", half_width_m=0.018, segments=n_seg))

    # Connect corridor endpoints cleanly across shared trolleybus intersections (overhead frog)
    for nid, clist in node_corridors.items():
        if len(clist) < 2:
            continue
        jx, jy, _ = junc_nodes_xy[nid]
        jz = _sample_z_safe(jx, jy, build=build, z_sampler=z_sampler) + eff_height
        frog_pt = (jx, jy, jz)
        for cor in clist:
            at_end = cor.end_node_id == nid
            pts = cor.points_xy
            _, cum = _polyline_cum_len(pts)
            s_end = float(cum[-1]) if at_end else 0.0
            cx, cy, tx, ty = _sample_polyline(pts, cum, s_end)
            lnx, lny = -ty, tx
            rz = _sample_z_safe(cx, cy, build=build, z_sampler=z_sampler)
            wz = rz + eff_height
            for lat_off in _corridor_wire_lateral_offsets(cor):
                wcx = cx + lat_off * lnx
                wcy = cy + lat_off * lny
                dist_frog = math.hypot(wcx - jx, wcy - jy)
                if 0.25 <= dist_frog <= 12.0:
                    spans.append(
                        TrolleybusWireSpan(
                            (wcx, wcy, wz),
                            frog_pt,
                            sag_m=0.02,
                            kind="contact",
                            half_width_m=0.018,
                            segments=2,
                        )
                    )

    stats = {
        "corridors": len(corridors),
        "poles": len(pole_reg.placed_poles),
        "reused_poles": reused_pole_count,
        "wire_spans": len(spans),
        "contact_spans": sum(1 for sp in spans if sp.kind == "contact"),
        "intersections": len(junc_nodes_xy),
        "wire_height_m": eff_height,
        "wire_spacing_m": round(2.0 * half_sep, 4),
    }
    return pole_reg.placed_poles, spans, stats


# --------------------------------------------------------------------------- #
# Collada 1.4.1 Chunk Mesh Builder & Material Emission
# --------------------------------------------------------------------------- #


def _fmt_vals(vals: Sequence[float], prec: int = 4) -> str:
    return " ".join(f"{v:.{prec}f}".rstrip("0").rstrip(".") or "0" for v in vals)


def _add_quad(
    pos: list[tuple[float, float, float]],
    nrm: list[tuple[float, float, float]],
    uv: list[tuple[float, float]],
    tri: list[tuple[int, int, int]],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
) -> None:
    ax, ay, az = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    bx, by, bz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    nx = ay * bz - az * by
    ny = az * bx - ax * bz
    nz = ax * by - ay * bx
    nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
    if nlen <= 1e-9 or not math.isfinite(nlen):
        return
    n = (nx / nlen, ny / nlen, nz / nlen)
    base = len(pos)
    pos.extend([p0, p1, p2, p3])
    nrm.extend([n, n, n, n])
    uv.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    tri.append((base, base + 1, base + 2))
    tri.append((base, base + 2, base + 3))


def _append_trolley_pole(
    pole: TrolleybusPole,
    origin: tuple[float, float, float],
    *,
    lod0_p: list[tuple[float, float, float]],
    lod0_n: list[tuple[float, float, float]],
    lod0_u: list[tuple[float, float]],
    lod0_t: list[tuple[int, int, int]],
    lod1_p: list[tuple[float, float, float]],
    lod1_n: list[tuple[float, float, float]],
    lod1_u: list[tuple[float, float]],
    lod1_t: list[tuple[int, int, int]],
    col_p: list[tuple[float, float, float]],
    col_n: list[tuple[float, float, float]],
    col_u: list[tuple[float, float]],
    col_t: list[tuple[int, int, int]],
) -> None:
    ox, oy, oz = origin
    px, py, pz = pole.x - ox, pole.y - oy, pole.z - oz
    z0, z1 = pz - 0.30, pz + TROLLEY_POLE_HEIGHT_M

    for sides, dst_p, dst_n, dst_u, dst_t in (
        (6, lod0_p, lod0_n, lod0_u, lod0_t),
        (4, lod1_p, lod1_n, lod1_u, lod1_t),
    ):
        r_bot, r_top = 0.135, 0.090
        for i in range(sides):
            a0 = 2.0 * math.pi * i / sides
            a1 = 2.0 * math.pi * (i + 1) / sides
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            _add_quad(
                dst_p,
                dst_n,
                dst_u,
                dst_t,
                (px + r_bot * c0, py + r_bot * s0, z0),
                (px + r_bot * c1, py + r_bot * s1, z0),
                (px + r_top * c1, py + r_top * s1, z1),
                (px + r_top * c0, py + r_top * s0, z1),
            )

    # Lightweight 12-tri pole box Colmesh-1
    r_c = 0.14
    x0, x1, y0, y1, cz0, cz1 = px - r_c, px + r_c, py - r_c, py + r_c, pz, pz + TROLLEY_POLE_HEIGHT_M - 0.3
    for q in (
        ((x0, y0, cz0), (x1, y0, cz0), (x1, y0, cz1), (x0, y0, cz1)),
        ((x1, y1, cz0), (x0, y1, cz0), (x0, y1, cz1), (x1, y1, cz1)),
        ((x0, y1, cz0), (x0, y0, cz0), (x0, y0, cz1), (x0, y1, cz1)),
        ((x1, y0, cz0), (x1, y1, cz0), (x1, y1, cz1), (x1, y0, cz1)),
        ((x0, y0, cz1), (x1, y0, cz1), (x1, y1, cz1), (x0, y1, cz1)),
        ((x0, y1, cz0), (x1, y1, cz0), (x1, y0, cz0), (x0, y0, cz0)),
    ):
        _add_quad(col_p, col_n, col_u, col_t, *q)


def _append_wire_span_mesh(
    span: TrolleybusWireSpan,
    origin: tuple[float, float, float],
    *,
    lod0_p: list[tuple[float, float, float]],
    lod0_n: list[tuple[float, float, float]],
    lod0_u: list[tuple[float, float]],
    lod0_t: list[tuple[int, int, int]],
    lod1_p: list[tuple[float, float, float]],
    lod1_n: list[tuple[float, float, float]],
    lod1_u: list[tuple[float, float]],
    lod1_t: list[tuple[int, int, int]],
) -> None:
    ox, oy, oz = origin
    sx, sy, sz = span.p0[0] - ox, span.p0[1] - oy, span.p0[2] - oz
    ex, ey, ez = span.p1[0] - ox, span.p1[1] - oy, span.p1[2] - oz
    dx, dy, dz = ex - sx, ey - sy, ez - sz
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 0.05 or not math.isfinite(length):
        return
    horiz = math.hypot(dx, dy)
    hw = span.half_width_m
    if horiz > 1e-4:
        lx, ly = (-dy / horiz) * hw, (dx / horiz) * hw
    else:
        lx, ly = hw, 0.0

    def _emit(
        dst_p: list[tuple[float, float, float]],
        dst_n: list[tuple[float, float, float]],
        dst_u: list[tuple[float, float]],
        dst_t: list[tuple[int, int, int]],
        n_seg: int,
    ) -> None:
        pts: list[tuple[float, float, float]] = []
        for i in range(n_seg + 1):
            t = i / n_seg
            px = sx + dx * t
            py = sy + dy * t
            pz = sz + dz * t - 4.0 * span.sag_m * t * (1.0 - t)
            pts.append((px, py, pz))
        for i in range(n_seg):
            a0, a1 = pts[i], pts[i + 1]
            # Crossed horizontal + vertical ribbon so thin contact wires remain readable from any angle
            h0 = (a0[0] - lx, a0[1] - ly, a0[2])
            h1 = (a0[0] + lx, a0[1] + ly, a0[2])
            h2 = (a1[0] + lx, a1[1] + ly, a1[2])
            h3 = (a1[0] - lx, a1[1] - ly, a1[2])
            _add_quad(dst_p, dst_n, dst_u, dst_t, h0, h1, h2, h3)
            _add_quad(dst_p, dst_n, dst_u, dst_t, h3, h2, h1, h0)
            if span.kind in {"contact", "bracket"}:
                v0 = (a0[0], a0[1], a0[2] - hw)
                v1 = (a0[0], a0[1], a0[2] + hw)
                v2 = (a1[0], a1[1], a1[2] + hw)
                v3 = (a1[0], a1[1], a1[2] - hw)
                _add_quad(dst_p, dst_n, dst_u, dst_t, v0, v1, v2, v3)
                _add_quad(dst_p, dst_n, dst_u, dst_t, v3, v2, v1, v0)

    _emit(lod0_p, lod0_n, lod0_u, lod0_t, max(1, span.segments))
    if span.kind == "contact":
        _emit(lod1_p, lod1_n, lod1_u, lod1_t, 1)


def build_trolleybus_chunk_xml(
    chunk_id: str,
    poles: Sequence[TrolleybusPole],
    wire_spans: Sequence[TrolleybusWireSpan],
    *,
    chunk_origin: tuple[float, float, float],
    nulldetail_px: int = 3,
) -> tuple[str, int]:
    """Build a COLLADA 1.4.1 ``.dae`` mesh for one spatial chunk; returns ``(xml, lod0_tri_count)``."""
    l0_p: list[tuple[float, float, float]] = []
    l0_n: list[tuple[float, float, float]] = []
    l0_u: list[tuple[float, float]] = []
    l0_pole_t: list[tuple[int, int, int]] = []
    l0_wire_t: list[tuple[int, int, int]] = []

    l1_p: list[tuple[float, float, float]] = []
    l1_n: list[tuple[float, float, float]] = []
    l1_u: list[tuple[float, float]] = []
    l1_pole_t: list[tuple[int, int, int]] = []
    l1_wire_t: list[tuple[int, int, int]] = []

    c_p: list[tuple[float, float, float]] = []
    c_n: list[tuple[float, float, float]] = []
    c_u: list[tuple[float, float]] = []
    c_t: list[tuple[int, int, int]] = []

    for pole in poles:
        if not pole.reused:
            _append_trolley_pole(
                pole,
                chunk_origin,
                lod0_p=l0_p,
                lod0_n=l0_n,
                lod0_u=l0_u,
                lod0_t=l0_pole_t,
                lod1_p=l1_p,
                lod1_n=l1_n,
                lod1_u=l1_u,
                lod1_t=l1_pole_t,
                col_p=c_p,
                col_n=c_n,
                col_u=c_u,
                col_t=c_t,
            )

    for sp in wire_spans:
        dst0_t = l0_pole_t if sp.kind == "bracket" else l0_wire_t
        dst1_t = l1_pole_t if sp.kind == "bracket" else l1_wire_t
        _append_wire_span_mesh(
            sp,
            chunk_origin,
            lod0_p=l0_p,
            lod0_n=l0_n,
            lod0_u=l0_u,
            lod0_t=dst0_t,
            lod1_p=l1_p,
            lod1_n=l1_n,
            lod1_u=l1_u,
            lod1_t=dst1_t,
        )

    total_l0_tris = len(l0_pole_t) + len(l0_wire_t)
    if total_l0_tris == 0:
        return "", 0

    def _geom(
        gid: str,
        pos: list[tuple[float, float, float]],
        nrm: list[tuple[float, float, float]],
        uv: list[tuple[float, float]],
        tri_groups: Sequence[tuple[str | None, list[tuple[int, int, int]]]],
        with_uv: bool,
    ) -> str:
        p_txt = _fmt_vals([c for p in pos for c in p])
        n_txt = _fmt_vals([c for n in nrm for c in n])
        uv_src = ""
        uv_inp = ""
        if with_uv:
            uv_txt = _fmt_vals([c for t in uv for c in t], prec=4)
            uv_src = f"""
        <source id="{gid}-map1">
          <float_array id="{gid}-map1-array" count="{len(uv) * 2}">{uv_txt}</float_array>
          <technique_common><accessor source="#{gid}-map1-array" count="{len(uv)}" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common>
        </source>"""
            uv_inp = f'\n          <input semantic="TEXCOORD" source="#{gid}-map1" offset="2" set="0"/>'
        blocks: list[str] = []
        for mat_n, tris in tri_groups:
            if not tris:
                continue
            if with_uv:
                p_str = " ".join(f"{a} {a} {a} {b} {b} {b} {c} {c} {c}" for a, b, c in tris)
                mat_attr = f' material="{escape(mat_n)}"' if mat_n else ""
            else:
                p_str = " ".join(f"{a} {a} {b} {b} {c} {c}" for a, b, c in tris)
                mat_attr = ""
            blocks.append(
                f"""        <triangles{mat_attr} count="{len(tris)}">
          <input semantic="VERTEX" source="#{gid}-vtx" offset="0"/>
          <input semantic="NORMAL" source="#{gid}-nrm" offset="1"/>{uv_inp}
          <p>{p_str}</p>
        </triangles>"""
            )
        return f"""    <geometry id="{gid}" name="{gid}">
      <mesh>
        <source id="{gid}-pos">
          <float_array id="{gid}-pos-array" count="{len(pos) * 3}">{p_txt}</float_array>
          <technique_common><accessor source="#{gid}-pos-array" count="{len(pos)}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
        </source>
        <source id="{gid}-nrm">
          <float_array id="{gid}-nrm-array" count="{len(nrm) * 3}">{n_txt}</float_array>
          <technique_common><accessor source="#{gid}-nrm-array" count="{len(nrm)}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
        </source>{uv_src}
        <vertices id="{gid}-vtx"><input semantic="POSITION" source="#{gid}-pos"/></vertices>
{chr(10).join(blocks)}
      </mesh>
    </geometry>"""

    smid = escape(chunk_id)
    g0_id = f"{smid}_a40-mesh"
    g1_id = f"{smid}_a12-mesh"
    gc_id = f"{smid}-colmesh"

    used_mats: list[str] = []
    if l0_pole_t or l1_pole_t:
        used_mats.append(TROLLEY_MAT_POLE)
    if l0_wire_t or l1_wire_t:
        used_mats.append(TROLLEY_MAT_WIRE)

    effects_xml = "\n".join(
        f"""    <effect id="{m}-effect">
      <profile_COMMON>
        <technique sid="common"><lambert><diffuse><color>{'0.72 0.74 0.76 1' if m == TROLLEY_MAT_POLE else '0.14 0.14 0.15 1'}</color></diffuse></lambert></technique>
      </profile_COMMON>
    </effect>"""
        for m in used_mats
    )
    mats_xml = "\n".join(
        f'    <material id="{m}" name="{m}"><instance_effect url="#{m}-effect"/></material>'
        for m in used_mats
    )
    bind_xml = "".join(
        f'<instance_material symbol="{m}" target="#{m}"><bind_vertex_input semantic="CHANNEL1" input_semantic="TEXCOORD" input_set="0"/></instance_material>'
        for m in used_mats
    )

    geoms_xml = [_geom(g0_id, l0_p, l0_n, l0_u, ((TROLLEY_MAT_POLE, l0_pole_t), (TROLLEY_MAT_WIRE, l0_wire_t)), True)]
    lod1_node_xml = ""
    if l1_pole_t or l1_wire_t:
        geoms_xml.append(_geom(g1_id, l1_p, l1_n, l1_u, ((TROLLEY_MAT_POLE, l1_pole_t), (TROLLEY_MAT_WIRE, l1_wire_t)), True))
        lod1_node_xml = f"""
          <node id="{smid}_a12" name="{smid}_a12" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{g1_id}" name="{smid}_a12">
              <bind_material><technique_common>{bind_xml}</technique_common></bind_material>
            </instance_geometry>
          </node>"""

    col_node_xml = ""
    if c_t:
        geoms_xml.append(_geom(gc_id, c_p, c_n, [], ((None, c_t),), False))
        col_node_xml = f"""
          <node id="Colmesh-1" name="Colmesh-1" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{gc_id}" name="Colmesh-1"/>
          </node>"""

    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor><author>ivanovo2beam</author></contributor>
    <created>{_FIXED_TIMESTAMP}</created>
    <modified>{_FIXED_TIMESTAMP}</modified>
    <unit name="meter" meter="1"/>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_effects>
{effects_xml}
  </library_effects>
  <library_materials>
{mats_xml}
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
          <node id="{smid}_a40" name="{smid}_a40" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{g0_id}" name="{smid}_a40">
              <bind_material><technique_common>{bind_xml}</technique_common></bind_material>
            </instance_geometry>
          </node>{lod1_node_xml}{col_node_xml}
        </node>
        <node id="collision-1" name="collision-1" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>
        <node id="nulldetail{int(nulldetail_px)}" name="nulldetail{int(nulldetail_px)}" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
"""
    return xml, total_l0_tris


def emit_trolleybus_materials(level_dir: Path, level_id: str) -> Path:
    """Write ``levels/<id>/art/shapes/trolleybus/main.materials.json``."""
    out_dir = level_dir / "art" / "shapes" / "trolleybus"
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = {
        TROLLEY_MAT_POLE: {
            "name": TROLLEY_MAT_POLE,
            "mapTo": TROLLEY_MAT_POLE,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", TROLLEY_MAT_POLE),
            "Stages": [
                {
                    "baseColorFactor": [0.72, 0.74, 0.76, 1.0],
                    "metallicFactor": 0.45,
                    "roughnessFactor": 0.58,
                },
                {},
                {},
                {},
            ],
            "version": 1.5,
        },
        TROLLEY_MAT_WIRE: {
            "name": TROLLEY_MAT_WIRE,
            "mapTo": TROLLEY_MAT_WIRE,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", TROLLEY_MAT_WIRE),
            "Stages": [
                {
                    "baseColorFactor": [0.14, 0.14, 0.15, 1.0],
                    "metallicFactor": 0.60,
                    "roughnessFactor": 0.45,
                },
                {},
                {},
                {},
            ],
            "castShadows": False,
            "version": 1.5,
        },
    }
    mat_path = out_dir / "main.materials.json"
    mat_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return mat_path


def export_trolleybus_catenary(
    level_id: str,
    level_dir: Path | None,
    *,
    network_ir: RoadNetworkIR | None = None,
    osm_data: OsmData | None = None,
    projection: RegionProjection | None = None,
    build: object | None = None,
    z_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
    carriageway_index: CarriagewayIndex | None = None,
    reservation_index: SpatialReservationIndex | None = None,
    existing_pole_positions: Sequence[tuple[float, float]] = (),
    clip_bounds: tuple[float, float, float, float] | None = None,
    chunk_size_m: float = DEFAULT_TROLLEYBUS_CHUNK_SIZE_M,
    parent: str = "road_props",
    enabled: bool | None = None,
    config: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate and export chunked Collada trolleybus catenary meshes & BeamNG ``TSStatic``s.

    Returns ``(tsstatic_objects, stats_dict)``. When ``trolleybus_wires`` is
    disabled via ``enabled=False`` or ``config.roads.trolleybus_wires=False``,
    returns ``([], {"enabled": False, ...})`` without writing any files.
    """
    if not is_trolleybus_enabled(enabled=enabled, config=config):
        return [], {
            "enabled": False,
            "corridors": 0,
            "chunks": 0,
            "poles": 0,
            "reused_poles": 0,
            "wire_spans": 0,
            "contact_spans": 0,
            "intersections": 0,
            "triangles": 0,
        }

    corridors = extract_trolleybus_corridors(
        network_ir=network_ir,
        osm_data=osm_data,
        projection=projection,
        clip_bounds=clip_bounds,
    )
    if not corridors:
        return [], {
            "enabled": True,
            "corridors": 0,
            "chunks": 0,
            "poles": 0,
            "reused_poles": 0,
            "wire_spans": 0,
            "contact_spans": 0,
            "intersections": 0,
            "triangles": 0,
        }

    res_idx = (
        reservation_index
        if reservation_index is not None
        else (network_ir.urban.reservation_index if network_ir is not None and network_ir.urban is not None else None)
    )
    poles, spans, geom_stats = build_trolleybus_network_geometry(
        corridors,
        build=build,
        z_sampler=z_sampler,
        carriageway_index=carriageway_index,
        network_ir=network_ir,
        reservation_index=res_idx,
        existing_pole_positions=existing_pole_positions,
    )

    # Spatial chunking by pole / span midpoint (coarsen automatically on >= 16 km maps
    # to stay well under BeamNG 0.41 bindless byte arena caps).
    eff_chunk_size_m = float(chunk_size_m)
    build_extent = float(getattr(build, "extent_m", 0.0) or 0.0) if build is not None else 0.0
    if build_extent >= 16000.0 and eff_chunk_size_m < 2500.0:
        eff_chunk_size_m = 2500.0
    c_size = max(100.0, eff_chunk_size_m)
    chunk_poles: dict[tuple[int, int], list[TrolleybusPole]] = {}
    chunk_spans: dict[tuple[int, int], list[TrolleybusWireSpan]] = {}

    for pole in poles:
        if not pole.reused:
            ck = (math.floor(pole.x / c_size), math.floor(pole.y / c_size))
            chunk_poles.setdefault(ck, []).append(pole)
    for sp in spans:
        mx = 0.5 * (sp.p0[0] + sp.p1[0])
        my = 0.5 * (sp.p0[1] + sp.p1[1])
        ck = (math.floor(mx / c_size), math.floor(my / c_size))
        chunk_spans.setdefault(ck, []).append(sp)

    all_keys = sorted(set(chunk_poles.keys()) | set(chunk_spans.keys()))
    if not all_keys:
        return [], {"enabled": True, **geom_stats, "chunks": 0, "triangles": 0}

    out_dir: Path | None = None
    if level_dir is not None:
        emit_trolleybus_materials(level_dir, level_id)
        out_dir = level_dir / "art" / "shapes" / "trolleybus"
        out_dir.mkdir(parents=True, exist_ok=True)

    objects: list[dict[str, Any]] = []
    total_tris = 0

    for ix, iy in all_keys:
        c_poles = chunk_poles.get((ix, iy), ())
        c_spans = chunk_spans.get((ix, iy), ())
        chunk_name = f"trolley_chunk_{ix}_{iy}"
        cx = (ix + 0.5) * c_size
        cy = (iy + 0.5) * c_size
        zs = [p.z for p in c_poles] + [sp.p0[2] for sp in c_spans] + [sp.p1[2] for sp in c_spans]
        cz = round(min(zs), 3) if zs else 0.0

        xml, tris = build_trolleybus_chunk_xml(
            chunk_name,
            c_poles,
            c_spans,
            chunk_origin=(cx, cy, cz),
        )
        if not xml or tris <= 0:
            continue
        if out_dir is not None:
            (out_dir / f"{chunk_name}.dae").write_text(xml, encoding="utf-8")
        total_tris += tris
        objects.append(
            {
                "name": f"rusng_{chunk_name}",
                "class": "TSStatic",
                "persistentId": stable_uuid(level_id, "TSStatic", f"rusng_{chunk_name}"),
                "__parent": parent,
                "position": [round(cx, 4), round(cy, 4), round(cz, 4)],
                "rotationMatrix": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                "shapeName": f"/levels/{level_id}/art/shapes/trolleybus/{chunk_name}.dae",
                "scale": [1.0, 1.0, 1.0],
                "collisionType": "Collision Mesh" if any(not p.reused for p in c_poles) else "None",
                "decalType": "None",
                "meshCulling": True,
            }
        )

    return objects, {
        "enabled": True,
        **geom_stats,
        "chunks": len(objects),
        "triangles": total_tris,
    }
