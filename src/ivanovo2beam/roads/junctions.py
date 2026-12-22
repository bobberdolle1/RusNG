"""P6 Russian Intersection Topology, Traffic Signal Assets & P7 Urban Serialization.

Builds on :mod:`ivanovo2beam.roads.semantics` (:class:`RoadNetworkIR`) to deliver:

1. **P6 Intersection Geometry & Topology Builder** (:func:`build_intersection_models`):
   Processes all ``RoadNetworkIR.junctions`` (``t_junction``, ``four_way``,
   ``multilane``, ``oneway_split_merge``, ``roundabout``, ``rail_crossing``,
   ``simple``) into :class:`IntersectionModelIR` records with approach priority
   hierarchies (``MAIN`` / ``YIELD`` / ``STOP`` / ``SIGNAL``), explicit vs
   inferred provenance (:class:`ConfidenceLevel`), turn pockets, splitter /
   channelizing / central islands, crosswalk clearances, ``1.12`` / ``1.13`` stop
   lines, and exhaustive maneuver conflict matrices.
2. **Russian Traffic Light Assets, Placement & Controller Pilot**:
   - Clean-room procedural COLLADA 1.4.1 ``.dae`` shapes + PNG lens textures +
     ``main.materials.json`` under ``art/shapes/signals/`` for:
     - **Т.1** (3-aspect vertical vehicle head)
     - **Т.1.л / Т.1.п / Т.1.лп** (vehicle heads with lateral green turn-arrow
       section(s) and mandatory white contrast backboard screen)
     - **П.1** (2-aspect pedestrian head with standing/walking silhouettes)
     - Post mounts (narrow 1-lane streets) vs galvanized ``Г-образная опора``
       L-cantilever mounts (``>= 2`` incoming lanes or width ``>= 7.0 m``),
       each with ``LOD0`` / ``LOD1`` / ``nulldetail`` and a lightweight
       ``Colmesh-1`` pole box collider (``12 <= tris <= 24``).
   - Conflict-free deterministic :class:`SignalControllerPlan` timelines per
     ГОСТ Р 52289-2019 (``red_yellow_s = 2.0``, ``green_s``,
     ``green_blink_s = 3.0 @ 0.5 s``, ``yellow_s = 3.0``, ``all_red_s >= 1.0``),
     verifying **zero** concurrent conflicting greens across vehicle maneuvers
     and pedestrian ``П.1`` crosswalks.
   - Reservation-safe pole placement via
     :meth:`SpatialReservationIndex.try_reserve_prop` and BeamNG ``0.40``
     ``lightsBasicEU`` / ``trafficSignals.json`` + Phase 6 ``traffic_interface.json``
     export (honestly documenting BeamNG's unused ``useCurrentLane`` limit).
3. **P7 Urban Infrastructure Interface Serializer** (:func:`export_urban_interface`):
   Serializes :class:`UrbanExportIR` (carriageway edges, crosswalks, junction &
   island polygons, sidewalk corridors, driveway anchors, bus bays, and updated
   spatial reservations) for downstream ``src/ivanovo2beam/urban/``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np

from ivanovo2beam.beamng.level import stable_uuid
from ivanovo2beam.roads._raster import Image, ImageDraw
from ivanovo2beam.roads.props import yaw_to_rot_matrix
from ivanovo2beam.roads.semantics import (
    BusBayAnchorIR,
    CarriagewayEdgeIR,
    ConfidenceLevel,
    ConflictPairIR,
    ControlType,
    DrivewayAnchorIR,
    IslandIR,
    JunctionApproachIR,
    JunctionIR,
    JunctionKind,
    LaneDirection,
    ManeuverIR,
    PedestrianCrossingIR,
    ReservationKind,
    RoadNetworkIR,
    RoadSegmentIR,
    RuleProvenance,
    SidewalkCorridorIR,
    SignalGroupIR,
    SpatialReservation,
    SpatialReservationIndex,
    compute_incoming_stop_line_geometry,
    StopLineIR,
    TurnRestrictionIR,
    UrbanExportIR,
)

__all__ = [
    "CANTILEVER_LANE_THRESHOLD",
    "CANTILEVER_WIDTH_THRESHOLD_M",
    "DEFAULT_ALL_RED_S",
    "DEFAULT_GREEN_BLINK_HALF_PERIOD_S",
    "DEFAULT_GREEN_BLINK_S",
    "DEFAULT_PLANNER_STOP_CLEARANCE_M",
    "DEFAULT_RED_YELLOW_S",
    "DEFAULT_YELLOW_S",
    "MAX_COLMESH_TRIS",
    "MIN_ALL_RED_S",
    "MIN_CROSSWALK_MARGIN_M",
    "MIN_PEDESTRIAN_POLE_SPACING_M",
    "MIN_PED_TO_VEHICLE_POLE_SPACING_M",
    "MIN_PEDESTRIAN_TRAJECTORY_CLEARANCE_M",
    "ApproachControlIR",
    "CrosswalkGeometryIR",
    "IntersectionModelIR",
    "PlacedSignalProp",
    "SignalConflictError",
    "SignalControllerPlan",
    "SignalGeometrySpec",
    "SignalMeshData",
    "SignalPhaseState",
    "SignalPlacementReport",
    "TurnPocketIR",
    "build_intersection_models",
    "build_signal_controller_plan",
    "build_signal_mesh",
    "compute_junction_apron_polygon",
    "emit_signal_assets",
    "emit_signal_materials",
    "emit_signal_textures",
    "export_beamng_traffic_signals",
    "export_signal_dae",
    "export_urban_interface",
    "infer_approach_turn_arrows",
    "infer_junction_priority_signs",
    "place_traffic_signals",
    "select_mount_style",
    "select_signal_type",
    "serialize_urban_interface",
    "verify_controller_conflict_free",
    "verify_native_signals_export",
]

# --------------------------------------------------------------------------- #
# GOST R 52289-2019 & Engine Constants
# --------------------------------------------------------------------------- #

_FIXED_TIMESTAMP = "2026-01-01T00:00:00Z"

#: Upstream AI stop clearance before physical GOST 1.12 stop line (ccd2beam lesson).
DEFAULT_PLANNER_STOP_CLEARANCE_M = 2.5
#: Minimum setback from stop line to crosswalk edge.
MIN_CROSSWALK_MARGIN_M = 1.0
#: Minimum clearance between pedestrian crossing trajectories and active turns.
MIN_PEDESTRIAN_TRAJECTORY_CLEARANCE_M = 2.0

#: GOST R 52289-2019 signal timing defaults (seconds).
DEFAULT_RED_YELLOW_S = 2.0
DEFAULT_GREEN_S = 20.0
DEFAULT_MINOR_GREEN_S = 14.0
DEFAULT_PED_GREEN_S = 14.0
DEFAULT_GREEN_BLINK_S = 3.0
DEFAULT_GREEN_BLINK_HALF_PERIOD_S = 0.5
DEFAULT_YELLOW_S = 3.0
DEFAULT_ALL_RED_S = 1.5
MIN_ALL_RED_S = 1.0

#: Cantilever trigger criteria (Г-образная опора).
CANTILEVER_LANE_THRESHOLD = 2
CANTILEVER_WIDTH_THRESHOLD_M = 7.0

#: Colmesh triangle cap for signal pole proxies (box = 12 tris).
MAX_COLMESH_TRIS = 24

SIGNAL_SHAPES_REL_DIR = "art/shapes/signals"
SIGNAL_SCENE_GROUP = "road_props"

MAT_SIGNAL_HOUSING = "rusng_signal_housing"
MAT_SIGNAL_POLE = "rusng_signal_pole_galv"
MAT_SIGNAL_BACKBOARD = "rusng_signal_backboard"
MAT_SIGNAL_LENSES = "rusng_signal_lenses"

#: Minimum center-to-center spacing (m) between placed P.1 pedestrian poles (global across level).
MIN_PEDESTRIAN_POLE_SPACING_M = 10.0
#: Minimum center-to-center spacing (m) between a P.1 pedestrian pole and any T.1 vehicle pole.
MIN_PED_TO_VEHICLE_POLE_SPACING_M = 2.5

# 4x2 palette atlas UV rects (in OpenGL/COLLADA UV space where V=1 is top of PNG).
def _lens_atlas_uv(col: int, row: int) -> tuple[float, float, float, float]:
    u0 = col / 4.0
    u1 = (col + 1) / 4.0
    v1 = 1.0 - row / 2.0
    v0 = 1.0 - (row + 1) / 2.0
    return (u0, v0, u1, v1)


_LENS_UV_RED = _lens_atlas_uv(0, 0)
_LENS_UV_YELLOW = _lens_atlas_uv(1, 0)
_LENS_UV_GREEN = _lens_atlas_uv(2, 0)
_LENS_UV_ARROW_LEFT = _lens_atlas_uv(3, 0)
_LENS_UV_ARROW_RIGHT = _lens_atlas_uv(0, 1)
_LENS_UV_PED_RED = _lens_atlas_uv(1, 1)
_LENS_UV_PED_GREEN = _lens_atlas_uv(2, 1)

_BLOCKED_PROP_KINDS: tuple[str, ...] = (
    ReservationKind.CARRIAGEWAY.value,
    ReservationKind.CROSSWALK.value,
    ReservationKind.BRIDGE.value,
    ReservationKind.GUARDRAIL.value,
    ReservationKind.BUILDING.value,
    ReservationKind.FENCE.value,
    ReservationKind.SIGN.value,
    ReservationKind.SIGNAL.value,
    ReservationKind.POLE.value,
    ReservationKind.BUS_STOP.value,
    ReservationKind.ISLAND.value,
    ReservationKind.RAIL_CROSSING.value,
    ReservationKind.GANTRY.value,
    ReservationKind.DRIVEWAY.value,
)

_DEDICATED_LEFT_TOKENS = frozenset({"left", "slight_left", "sharp_left"})
_DEDICATED_RIGHT_TOKENS = frozenset({"right", "slight_right", "sharp_right"})

_SUPPORTED_SIGNAL_ASSETS: tuple[tuple[str, str, str], ...] = (
    ("T.1", "post", "t1_post.dae"),
    ("T.1", "cantilever", "t1_cantilever.dae"),
    ("T.1.l", "post", "t1_l_post.dae"),
    ("T.1.l", "cantilever", "t1_l_cantilever.dae"),
    ("T.1.p", "post", "t1_p_post.dae"),
    ("T.1.p", "cantilever", "t1_p_cantilever.dae"),
    ("T.1.lp", "post", "t1_lp_post.dae"),
    ("T.1.lp", "cantilever", "t1_lp_cantilever.dae"),
    ("P.1", "post", "p1_post.dae"),
)


class SignalConflictError(ValueError):
    """Raised when a signal controller plan permits conflicting concurrent greens."""


# --------------------------------------------------------------------------- #
# P6 Intersection Geometry & Topology IR
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class TurnPocketIR:
    """Dedicated turn pocket or gore taper on a junction approach."""

    pocket_id: str
    segment_id: str
    lane_index: int
    turn_kind: str
    length_m: float
    lateral_offset_m: float
    confidence: ConfidenceLevel
    provenance: RuleProvenance


@dataclass(frozen=True, slots=True)
class CrosswalkGeometryIR:
    """Enriched crosswalk geometry attached to an intersection approach."""

    crossing_id: str
    segment_id: str
    xy: tuple[float, float]
    heading_xy: tuple[float, float]
    width_m: float
    polygon_xy: tuple[tuple[float, float], ...]
    gost_code: str
    has_signals: bool
    curb_cut_width_m: float
    stop_line_clearance_m: float | None = None
    approach_segment_id: str | None = None


@dataclass(frozen=True, slots=True)
class ApproachControlIR:
    """Control, lane pocket, stop-line, and mount metadata for one junction arm."""

    segment_id: str
    osm_way_id: int
    at_end: bool
    bearing_deg: float
    dir_xy: tuple[float, float]
    road_role: str
    highway: str
    lanes_in: int
    lanes_out: int
    width_m: float
    priority_rank: int
    control: str
    confidence: ConfidenceLevel
    provenance: RuleProvenance
    mount_style: str
    turn_pockets: tuple[TurnPocketIR, ...] = ()
    stop_line: StopLineIR | None = None
    ai_stop_xy: tuple[float, float] | None = None
    ai_stop_clearance_m: float = DEFAULT_PLANNER_STOP_CLEARANCE_M
    crosswalks: tuple[CrosswalkGeometryIR, ...] = ()


@dataclass(frozen=True, slots=True)
class IntersectionModelIR:
    """Complete P6 intersection geometry, priority hierarchy, and conflict model."""

    junction_id: str
    node_id: int
    xy: tuple[float, float]
    z: float
    kind: str
    signalized: bool
    priority_hierarchy: tuple[str, ...]
    priority_confidence: ConfidenceLevel
    provenance: RuleProvenance
    approaches: tuple[ApproachControlIR, ...]
    maneuvers: tuple[ManeuverIR, ...]
    turn_restrictions: tuple[TurnRestrictionIR, ...]
    conflict_pairs: tuple[ConflictPairIR, ...]
    conflict_matrix: dict[str, tuple[str, ...]]
    islands: tuple[IslandIR, ...]
    stop_lines: tuple[StopLineIR, ...]
    crosswalks: tuple[CrosswalkGeometryIR, ...]
    polygon_xy: tuple[tuple[float, float], ...] = ()


# --------------------------------------------------------------------------- #
# Signal Assets & Controller Plan IR
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class SignalSubmesh:
    """One named visual node/material group inside a traffic signal COLLADA file."""

    node_name: str
    material_name: str
    triangles: list[tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = field(
        default_factory=list
    )


@dataclass(slots=True)
class SignalMeshData:
    """Procedural COLLADA mesh container for a Russian traffic signal."""

    signal_type: str
    mount_style: str
    positions: list[tuple[float, float, float]] = field(default_factory=list)
    normals: list[tuple[float, float, float]] = field(default_factory=list)
    uvs: list[tuple[float, float]] = field(default_factory=list)
    lod0_submeshes: list[SignalSubmesh] = field(default_factory=list)
    lod1_submeshes: list[SignalSubmesh] = field(default_factory=list)
    col_positions: list[tuple[float, float, float]] = field(default_factory=list)
    col_normals: list[tuple[float, float, float]] = field(default_factory=list)
    col_triangles: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = field(
        default_factory=list
    )
    channels: tuple[str, ...] = ()
    has_backboard: bool = False
    lens_diameter_m: float = 0.20
    cantilever_reach_m: float = 0.0

    @property
    def lod0_tris(self) -> int:
        return sum(len(sm.triangles) for sm in self.lod0_submeshes)

    @property
    def lod1_tris(self) -> int:
        return sum(len(sm.triangles) for sm in self.lod1_submeshes)

    @property
    def colmesh_tris(self) -> int:
        return len(self.col_triangles)


@dataclass(frozen=True, slots=True)
class SignalGeometrySpec:
    """Descriptor for an exported shared signal COLLADA shape."""

    asset_key: str
    signal_type: str
    mount_style: str
    rel_shape_path: str
    lens_diameter_m: float
    lod0_tris: int
    lod1_tris: int
    colmesh_tris: int
    channels: tuple[str, ...]
    has_backboard: bool
    cantilever_reach_m: float = 0.0


@dataclass(frozen=True, slots=True)
class SignalPhaseState:
    """One conflict-free phase inside a GOST Р 52289-2019 signal cycle."""

    phase_index: int
    name: str
    approach_segment_ids: tuple[str, ...]
    maneuver_ids: tuple[str, ...]
    pedestrian_crossing_ids: tuple[str, ...]
    active_arrows: tuple[str, ...]
    red_yellow_s: float
    green_s: float
    green_blink_s: float
    green_blink_half_period_s: float
    yellow_s: float
    all_red_s: float
    is_pedestrian_only: bool = False
    hide_before_reveal_channels: tuple[str, ...] = ()

    @property
    def total_duration_s(self) -> float:
        if self.is_pedestrian_only:
            return self.green_s + self.green_blink_s + self.all_red_s
        return self.red_yellow_s + self.green_s + self.green_blink_s + self.yellow_s + self.all_red_s


@dataclass(frozen=True, slots=True)
class SignalControllerPlan:
    """Deterministic conflict-free controller plan for one signalized intersection."""

    controller_id: str
    junction_id: str
    node_id: int
    cycle_s: float
    phases: tuple[SignalPhaseState, ...]
    signal_groups: tuple[SignalGroupIR, ...]
    pedestrian_crossing_ids: tuple[str, ...]
    verified_conflict_free: bool
    provenance: RuleProvenance


@dataclass(frozen=True, slots=True)
class PlacedSignalProp:
    """One placed vehicle or pedestrian traffic signal TSStatic instance."""

    signal_id: str
    junction_id: str
    segment_id: str
    crossing_id: str | None
    signal_type: str
    mount_style: str
    shape_name: str
    x: float
    y: float
    z: float
    yaw_rad: float
    dir_xy: tuple[float, float]
    controller_id: str
    phase_indices: tuple[int, ...]
    stop_line_xy: tuple[float, float] | None
    ai_stop_xy: tuple[float, float] | None
    tsstatic: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SignalPlacementReport:
    """Combined output of traffic signal asset export, controller planning & placement."""

    placed_signals: tuple[PlacedSignalProp, ...]
    tsstatic_objects: tuple[dict[str, Any], ...]
    controllers: tuple[SignalControllerPlan, ...]
    skipped_reasons: tuple[str, ...]
    assets: dict[tuple[str, str], SignalGeometrySpec]
    materials_path: Path | None = None


# --------------------------------------------------------------------------- #
# Geometry Helpers
# --------------------------------------------------------------------------- #


def select_mount_style(lanes_in: int, width_m: float) -> str:
    """Select ``cantilever`` (Г-образная опора) or ``post`` mount per approach geometry."""
    if lanes_in >= CANTILEVER_LANE_THRESHOLD or width_m >= CANTILEVER_WIDTH_THRESHOLD_M:
        return "cantilever"
    return "post"


def _seg_dir_towards_junction(app: JunctionApproachIR) -> tuple[float, float]:
    """Return unit vector along incoming traffic toward the junction node."""
    return (-app.dir_xy[0], -app.dir_xy[1])


def _seg_cross_2d(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> tuple[float, float] | None:
    """Return intersection point of segments p1-p2 and q1-q2 if strictly crossing."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
    if 0.02 < t < 0.98 and 0.02 < u < 0.98:
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    return None


def _compute_circle_polygon(cx: float, cy: float, radius_m: float, n_pts: int = 12) -> tuple[tuple[float, float], ...]:
    pts = []
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        pts.append((round(cx + radius_m * math.cos(ang), 3), round(cy + radius_m * math.sin(ang), 3)))
    return tuple(pts)


def _derive_turn_pockets(
    seg: RoadSegmentIR | None,
    app: JunctionApproachIR,
) -> tuple[TurnPocketIR, ...]:
    if seg is None or app.lanes_in <= 0:
        return ()
    in_dir = LaneDirection.FORWARD.value if app.at_end else LaneDirection.BACKWARD.value
    in_lanes = [ln for ln in seg.lanes if ln.direction in {in_dir, LaneDirection.BIDIRECTIONAL.value}]
    if not in_lanes:
        return ()

    pockets: list[TurnPocketIR] = []
    for ln in in_lanes:
        turns = set(ln.turn_allowances)
        if not turns:
            continue
        t_kind: str | None = None
        if turns <= _DEDICATED_LEFT_TOKENS:
            t_kind = "left"
        elif turns <= _DEDICATED_RIGHT_TOKENS:
            t_kind = "right"
        if t_kind is not None:
            prov = ln.turn_provenance or ln.provenance
            pocket_len = min(max(20.0, seg.length_m * 0.35), 45.0)
            lat_off = (ln.direction_index + 0.5) * ln.width_m
            pockets.append(
                TurnPocketIR(
                    pocket_id=f"pkt_{seg.segment_id}_L{ln.index}",
                    segment_id=seg.segment_id,
                    lane_index=ln.index,
                    turn_kind=t_kind,
                    length_m=round(pocket_len, 2),
                    lateral_offset_m=round(lat_off, 2),
                    confidence=prov.confidence,
                    provenance=prov,
                )
            )
    return tuple(pockets)


def _ensure_islands_for_junction(
    junc: JunctionIR,
    network: RoadNetworkIR,
    approaches: Sequence[ApproachControlIR],
) -> tuple[IslandIR, ...]:
    islands = list(junc.islands)
    existing_kinds = {isl.kind for isl in islands}
    jx, jy = junc.xy

    if junc.kind == JunctionKind.ONEWAY_SPLIT_MERGE.value and len(approaches) >= 3:
        # Classify diverge (1.16.2) vs merge (1.16.3) and update/synthesize gore island.
        out_oneways = [a for a in approaches if a.lanes_out > 0 and a.lanes_in == 0]
        in_oneways = [a for a in approaches if a.lanes_in > 0 and a.lanes_out == 0]
        is_merge = len(in_oneways) >= 2 and len(out_oneways) <= 1
        gost_code = "1.16.3" if is_merge else "1.16.2"
        if not islands:
            pair = in_oneways[:2] if len(in_oneways) >= 2 else out_oneways[:2]
            if len(pair) < 2:
                sorted_a = sorted(approaches, key=lambda a: a.bearing_deg)
                best = min(
                    ((sorted_a[i], sorted_a[(i + 1) % len(sorted_a)]) for i in range(len(sorted_a))),
                    key=lambda ab: (ab[1].bearing_deg - ab[0].bearing_deg) % 360.0,
                )
                pair = [best[0], best[1]]
            aa, ab = pair[0], pair[1]
            mx = 0.5 * (aa.dir_xy[0] + ab.dir_xy[0])
            my = 0.5 * (aa.dir_xy[1] + ab.dir_xy[1])
            ml = math.hypot(mx, my) or 1.0
            mx, my = mx / ml, my / ml
            islands.append(
                IslandIR(
                    island_id=f"isl_{junc.node_id}_gore",
                    polygon_xy=(
                        (round(jx + mx * 2.5, 3), round(jy + my * 2.5, 3)),
                        (round(jx + aa.dir_xy[0] * 10.0, 3), round(jy + aa.dir_xy[1] * 10.0, 3)),
                        (round(jx + ab.dir_xy[0] * 10.0, 3), round(jy + ab.dir_xy[1] * 10.0, 3)),
                    ),
                    kind="splitter",
                    gost_code=gost_code,
                    provenance=RuleProvenance(
                        "gost_r_51256",
                        ConfidenceLevel.INFERRED,
                        f"Oneway {'merge' if is_merge else 'split'} gore island {gost_code}",
                        junc.node_id,
                    ),
                )
            )
        elif is_merge and islands[0].gost_code != "1.16.3":
            i0 = islands[0]
            islands[0] = IslandIR(
                island_id=i0.island_id,
                polygon_xy=i0.polygon_xy,
                kind=i0.kind,
                gost_code="1.16.3",
                provenance=RuleProvenance(
                    "gost_r_51256",
                    ConfidenceLevel.INFERRED,
                    "Oneway merge gore island 1.16.3",
                    junc.node_id,
                ),
            )

    elif junc.kind == JunctionKind.ROUNDABOUT.value:
        # Compute central roundabout island from connected roundabout ring segments if available.
        ring_pts: list[tuple[float, float]] = []
        for a in approaches:
            seg = network.get_segment(a.segment_id)
            if seg is not None and seg.roundabout:
                for p in seg.points_xy:
                    ring_pts.append((float(p[0]), float(p[1])))
        if "roundabout_center" not in existing_kinds:
            if len(ring_pts) >= 4:
                arr = np.asarray(ring_pts, dtype=np.float64)
                cx = float(arr[:, 0].mean())
                cy = float(arr[:, 1].mean())
                dists = np.hypot(arr[:, 0] - cx, arr[:, 1] - cy)
                rad = max(3.5, float(np.median(dists)) - 3.0)
            else:
                cx, cy, rad = jx, jy, 4.5
            islands.append(
                IslandIR(
                    island_id=f"isl_{junc.node_id}_rb_center",
                    polygon_xy=_compute_circle_polygon(cx, cy, rad, n_pts=12),
                    kind="roundabout_center",
                    gost_code="1.16.1",
                    provenance=RuleProvenance(
                        "gost_r_51256",
                        ConfidenceLevel.INFERRED,
                        "Roundabout central island",
                        junc.node_id,
                    ),
                )
            )
        # Add splitter nose at wide incoming non-roundabout approach
        if "splitter" not in existing_kinds:
            for a in approaches:
                seg = network.get_segment(a.segment_id)
                if seg is not None and not seg.roundabout and a.lanes_in >= 1 and a.width_m >= 6.0:
                    lx, ly = -a.dir_xy[1], a.dir_xy[0]
                    islands.append(
                        IslandIR(
                            island_id=f"isl_{junc.node_id}_rb_split_{a.segment_id}",
                            polygon_xy=(
                                (round(jx + a.dir_xy[0] * 3.0, 3), round(jy + a.dir_xy[1] * 3.0, 3)),
                                (round(jx + a.dir_xy[0] * 9.0 + lx * 0.8, 3), round(jy + a.dir_xy[1] * 9.0 + ly * 0.8, 3)),
                                (round(jx + a.dir_xy[0] * 9.0 - lx * 0.8, 3), round(jy + a.dir_xy[1] * 9.0 - ly * 0.8, 3)),
                            ),
                            kind="splitter",
                            gost_code="1.16.1",
                            provenance=RuleProvenance(
                                "gost_r_51256",
                                ConfidenceLevel.INFERRED,
                                "Roundabout entry splitter island 1.16.1",
                                junc.node_id,
                            ),
                        )
                    )
                    break

    elif junc.kind == JunctionKind.MULTILANE.value and "median_splitter" not in existing_kinds:
        for a in approaches:
            if a.lanes_in + a.lanes_out >= 4 and a.width_m >= 12.0:
                lx, ly = -a.dir_xy[1], a.dir_xy[0]
                islands.append(
                    IslandIR(
                        island_id=f"isl_{junc.node_id}_med_{a.segment_id}",
                        polygon_xy=(
                            (round(jx + a.dir_xy[0] * 4.5 + lx * 0.6, 3), round(jy + a.dir_xy[1] * 4.5 + ly * 0.6, 3)),
                            (round(jx + a.dir_xy[0] * 14.0 + lx * 0.6, 3), round(jy + a.dir_xy[1] * 14.0 + ly * 0.6, 3)),
                            (round(jx + a.dir_xy[0] * 14.0 - lx * 0.6, 3), round(jy + a.dir_xy[1] * 14.0 - ly * 0.6, 3)),
                            (round(jx + a.dir_xy[0] * 4.5 - lx * 0.6, 3), round(jy + a.dir_xy[1] * 4.5 - ly * 0.6, 3)),
                        ),
                        kind="median_splitter",
                        gost_code="1.16.1",
                        provenance=RuleProvenance(
                            "gost_r_51256",
                            ConfidenceLevel.INFERRED,
                            "Multilane median channelizing island 1.16.1",
                            junc.node_id,
                        ),
                    )
                )
                break

    return tuple(islands)


def _local_segment_heading_at_offset(
    seg: RoadSegmentIR | None,
    at_end: bool,
    offset_m: float,
    fallback_dir_xy: tuple[float, float],
    *,
    window_m: float = 1.5,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return ``((cx, cy), (tx, ty))`` at ``offset_m`` from junction end, pointing towards junction."""
    fx, fy = float(fallback_dir_xy[0]), float(fallback_dir_xy[1])
    fl = math.hypot(fx, fy)
    fx, fy = (fx / fl, fy / fl) if fl > 1e-9 else (1.0, 0.0)
    if seg is None:
        return (0.0, 0.0), (-fx, -fy)
    pts = np.asarray(seg.points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return (0.0, 0.0), (-fx, -fy)
    deltas = np.diff(pts, axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])
    if total_len < 1e-6:
        return (float(pts[0, 0]), float(pts[0, 1])), (-fx, -fy)

    def _sample(s_val: float) -> tuple[float, float]:
        sc = max(0.0, min(total_len, float(s_val)))
        idx = max(0, min(pts.shape[0] - 2, int(np.searchsorted(cum, sc, side="right")) - 1))
        ds = float(cum[idx + 1] - cum[idx])
        t = 0.0 if ds <= 1e-9 else (sc - float(cum[idx])) / ds
        return (
            float(pts[idx, 0] + t * (pts[idx + 1, 0] - pts[idx, 0])),
            float(pts[idx, 1] + t * (pts[idx + 1, 1] - pts[idx, 1])),
        )

    s_pos = (total_len - offset_m) if at_end else offset_m
    cx, cy = _sample(s_pos)
    w = min(float(window_m), max(0.5, total_len * 0.5))
    ax, ay = _sample(s_pos - w)
    bx, by = _sample(s_pos + w)
    tx, ty = bx - ax, by - ay
    tl = math.hypot(tx, ty)
    if tl <= 1e-6:
        return (cx, cy), (-fx, -fy)
    tx, ty = tx / tl, ty / tl
    # Point travel direction towards junction (forward if at_end, backward if at start).
    if not at_end:
        tx, ty = -tx, -ty
    return (cx, cy), (tx, ty)


def _normalize_crosswalk_heading(
    cw: PedestrianCrossingIR,
    seg: RoadSegmentIR | None,
) -> tuple[float, float]:
    """Align crosswalk heading to the local road tangent at ``cw.xy`` (preserving sign)."""
    hx, hy = float(cw.heading_xy[0]), float(cw.heading_xy[1])
    hl = math.hypot(hx, hy)
    hx, hy = (hx / hl, hy / hl) if hl > 1e-9 else (1.0, 0.0)
    if seg is None:
        return (hx, hy)
    pts = np.asarray(seg.points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return (hx, hy)
    deltas = np.diff(pts, axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])
    if total_len < 1e-6:
        return (hx, hy)

    best_d = float("inf")
    best_s = 0.0
    px, py = float(cw.xy[0]), float(cw.xy[1])
    for i in range(pts.shape[0] - 1):
        ax, ay = float(pts[i, 0]), float(pts[i, 1])
        dx, dy = float(deltas[i, 0]), float(deltas[i, 1])
        sl = float(seg_lens[i])
        if sl <= 1e-9:
            continue
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (sl * sl)))
        qx, qy = ax + t * dx, ay + t * dy
        d = math.hypot(px - qx, py - qy)
        if d < best_d:
            best_d = d
            best_s = float(cum[i]) + t * sl
    if best_d > max(float(seg.width_m) + 3.0, 12.0):
        return (hx, hy)

    def _sample(s_val: float) -> tuple[float, float]:
        sc = max(0.0, min(total_len, float(s_val)))
        idx = max(0, min(pts.shape[0] - 2, int(np.searchsorted(cum, sc, side="right")) - 1))
        ds = float(cum[idx + 1] - cum[idx])
        t = 0.0 if ds <= 1e-9 else (sc - float(cum[idx])) / ds
        return (
            float(pts[idx, 0] + t * (pts[idx + 1, 0] - pts[idx, 0])),
            float(pts[idx, 1] + t * (pts[idx + 1, 1] - pts[idx, 1])),
        )

    w = min(1.5, max(0.5, total_len * 0.5))
    ax, ay = _sample(best_s - w)
    bx, by = _sample(best_s + w)
    tx, ty = bx - ax, by - ay
    tl = math.hypot(tx, ty)
    if tl <= 1e-6:
        return (hx, hy)
    tx, ty = tx / tl, ty / tl
    if tx * hx + ty * hy < 0.0:
        tx, ty = -tx, -ty
    return (round(tx, 6), round(ty, 6))


def compute_junction_apron_polygon(
    junc: JunctionIR,
    network: RoadNetworkIR,
    approaches: Sequence[ApproachControlIR | JunctionApproachIR],
    *,
    curb_return_radius_m: float | None = None,
    arc_steps: int = 5,
) -> tuple[tuple[float, float], ...]:
    """Build a smooth filleted curb-return apron polygon for a T/4-way/multilane junction.

    Replaces abrupt 90-degree rectangular stubs at junction mouths with tangent-matched
    circular curb-return arcs between every pair of adjacent arms (clamped cleanly so
    arcs never overshoot short arm stubs).
    """
    if len(approaches) < 3:
        return ()
    jx, jy = float(junc.xy[0]), float(junc.xy[1])
    sorted_apps = sorted(approaches, key=lambda a: float(a.bearing_deg))

    arm_data: list[tuple[float, float, float, float]] = []
    for a in sorted_apps:
        ux, uy = float(a.dir_xy[0]), float(a.dir_xy[1])
        ul = math.hypot(ux, uy) or 1.0
        ux, uy = ux / ul, uy / ul
        seg = network.get_segment(a.segment_id)
        hw = max(2.0, float(a.width_m) * 0.5)
        arm_len = float(seg.length_m) if seg is not None else 20.0
        arm_data.append((ux, uy, hw, arm_len))

    n = len(arm_data)
    pts_out: list[tuple[float, float]] = []
    for i in range(n):
        ux1, uy1, hw1, len1 = arm_data[i]
        ux2, uy2, hw2, len2 = arm_data[(i + 1) % n]
        # Right edge of arm i (CW from bearing_deg), left edge of arm i+1 (CCW from bearing_deg)
        # Arm dir (ux, uy) points away from junction; CW/right normal is (uy, -ux), CCW/left is (-uy, ux).
        n1x, n1y = uy1, -ux1
        n2x, n2y = -uy2, ux2

        dot = max(-0.99, min(0.99, ux1 * ux2 + uy1 * uy2))
        interior = math.acos(dot)
        max_role_r = 6.0
        for a in (sorted_apps[i], sorted_apps[(i + 1) % n]):
            if a.road_role in {"highway", "arterial"}:
                max_role_r = max(max_role_r, 9.0)
            elif a.road_role == "collector":
                max_role_r = max(max_role_r, 7.5)
        r_req = float(curb_return_radius_m) if curb_return_radius_m is not None else max_role_r

        # Intersect the two offset edge lines: P1(t) = J + hw1*n1 + t*u1, P2(s) = J + hw2*n2 + s*u2
        denom = ux1 * (-uy2) - uy1 * (-ux2)
        if abs(denom) < 0.08 or interior < math.radians(20.0):
            # Nearly collinear (straight-through side of a T-junction) or razor-sharp fork: single midpoint transition
            d_join = max(hw1, hw2) + 0.5
            pts_out.append((round(jx + ux1 * d_join + n1x * hw1, 3), round(jy + uy1 * d_join + n1y * hw1, 3)))
            pts_out.append((round(jx + ux2 * d_join + n2x * hw2, 3), round(jy + uy2 * d_join + n2y * hw2, 3)))
            continue

        dx0 = hw2 * n2x - hw1 * n1x
        dy0 = hw2 * n2y - hw1 * n1y
        t_int = (dx0 * (-uy2) - dy0 * (-ux2)) / denom
        s_int = (ux1 * dy0 - uy1 * dx0) / denom
        cx_i = jx + hw1 * n1x + t_int * ux1
        cy_i = jy + hw1 * n1y + t_int * uy1

        # Clamp fillet tangent distance so it stays strictly inside both arms
        half_ang = max(0.15, min(math.pi * 0.49, 0.5 * interior))
        tan_len = r_req / math.tan(half_ang)
        max_t1 = max(1.0, min(len1 * 0.45, max(1.0, t_int + 12.0)))
        max_t2 = max(1.0, min(len2 * 0.45, max(1.0, s_int + 12.0)))
        tan_len = min(tan_len, max_t1, max_t2, 12.0)

        p_start = (cx_i + ux1 * tan_len, cy_i + uy1 * tan_len)
        p_end = (cx_i + ux2 * tan_len, cy_i + uy2 * tan_len)
        # Quadratic Bezier curb-return curve from p_start -> (cx_i, cy_i) -> p_end
        steps = max(2, int(arc_steps))
        for k in range(steps + 1):
            u = k / float(steps)
            om = 1.0 - u
            px = om * om * p_start[0] + 2.0 * om * u * cx_i + u * u * p_end[0]
            py = om * om * p_start[1] + 2.0 * om * u * cy_i + u * u * p_end[1]
            pts_out.append((round(px, 3), round(py, 3)))

    # Remove near-duplicate consecutive vertices
    cleaned: list[tuple[float, float]] = []
    for pt in pts_out:
        if not cleaned or math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) >= 0.25:
            cleaned.append(pt)
    if len(cleaned) >= 2 and math.hypot(cleaned[-1][0] - cleaned[0][0], cleaned[-1][1] - cleaned[0][1]) < 0.25:
        cleaned.pop()
    return tuple(cleaned) if len(cleaned) >= 3 else ()


def _refine_stop_line_for_approach(
    junc: JunctionIR,
    app: JunctionApproachIR,
    seg: RoadSegmentIR | None,
    existing_sl: StopLineIR | None,
    arm_crosswalks: Sequence[PedestrianCrossingIR],
) -> tuple[StopLineIR | None, tuple[float, float] | None]:
    """Ensure 1.12 / 1.13 stop line clears crosswalks by >= 1.0 m and crossing roads cleanly."""
    if app.lanes_in <= 0:
        return existing_sl, None
    seg_len = seg.length_m if seg is not None else 50.0
    if seg is not None:
        pts = seg.points_xy
        p0 = (float(pts[-1, 0]), float(pts[-1, 1])) if app.at_end else (float(pts[0, 0]), float(pts[0, 1]))
    else:
        p0 = junc.xy

    min_offset = existing_sl.offset_from_junction_m if existing_sl is not None else 0.0
    if junc.kind == JunctionKind.RAIL_CROSSING.value and app.control in {
        ControlType.STOP.value,
        ControlType.SIGNAL.value,
        ControlType.YIELD.value,
    }:
        # GOST R 52289-2019: >= 5.0 m from nearest rail at crossings.
        min_offset = max(min_offset, 5.5)
    elif existing_sl is None and app.control in {
        ControlType.SIGNAL.value,
        ControlType.STOP.value,
        ControlType.YIELD.value,
    }:
        min_offset = 4.5

    if min_offset <= 0.0:
        return None, None

    # Clear widest crossing arm's carriageway half-width + 0.75 m so minor-arm 1.13 yield lines
    # never land inside a main multi-lane road parallel to its lane dividers.
    other_hws = [
        float(other.width_m) * 0.5
        for other in junc.approaches
        if other.osm_way_id != app.osm_way_id
        and abs(other.dir_xy[0] * app.dir_xy[0] + other.dir_xy[1] * app.dir_xy[1]) < 0.85
    ]
    if other_hws:
        min_offset = max(min_offset, max(other_hws) + 0.75)

    # Push stop line upstream of any crosswalk on this arm by >= MIN_CROSSWALK_MARGIN_M + half crosswalk width
    for cw in arm_crosswalks:
        if cw.segment_id == app.segment_id:
            dist_cw = (seg_len - cw.s_m) if app.at_end else cw.s_m
        else:
            dist_cw = math.hypot(cw.xy[0] - p0[0], cw.xy[1] - p0[1])
        needed = dist_cw + cw.width_m * 0.5 + MIN_CROSSWALK_MARGIN_M + 0.5
        if min_offset < needed:
            min_offset = needed

    # Suppress stop/yield lines on short stubs that cannot clear the crossing carriageway / crosswalk
    # instead of clamping them back inside the intersection or on top of the zebra.
    max_usable = seg_len - 1.5
    if min_offset > max_usable:
        return None, None
    eff_offset = min_offset

    if seg is not None:
        (sx, sy), heading_xy = _local_segment_heading_at_offset(seg, app.at_end, eff_offset, app.dir_xy)
        inc_xy, inc_width = compute_incoming_stop_line_geometry(seg, (sx, sy), heading_xy)
        sl_xy = (round(inc_xy[0], 3), round(inc_xy[1], 3))
        sl_width = round(inc_width, 3)
    else:
        ux, uy = app.dir_xy
        sx = round(p0[0] + ux * eff_offset, 3)
        sy = round(p0[1] + uy * eff_offset, 3)
        heading_xy = (-ux, -uy)
        sl_xy = (sx, sy)
        sl_width = round(existing_sl.width_m if existing_sl is not None else app.width_m * 0.5, 3)
    gost_sl = "1.13" if app.control == ControlType.YIELD.value else "1.12"
    sl = StopLineIR(
        stop_line_id=(existing_sl.stop_line_id if existing_sl is not None else f"sl_{junc.node_id}_{app.segment_id}"),
        segment_id=app.segment_id,
        xy=sl_xy,
        heading_xy=(round(heading_xy[0], 6), round(heading_xy[1], 6)),
        width_m=sl_width,
        gost_code=gost_sl,
        offset_from_junction_m=round(eff_offset, 3),
        provenance=(existing_sl.provenance if existing_sl is not None else app.provenance),
    )
    ai_off = min(eff_offset + DEFAULT_PLANNER_STOP_CLEARANCE_M, max(eff_offset, seg_len * 0.65))
    if seg is not None:
        (ai_cx, ai_cy), ai_h = _local_segment_heading_at_offset(seg, app.at_end, ai_off, app.dir_xy)
        ai_inc_xy, _ = compute_incoming_stop_line_geometry(seg, (ai_cx, ai_cy), ai_h)
        ai_xy = (round(ai_inc_xy[0], 3), round(ai_inc_xy[1], 3))
    else:
        ux, uy = app.dir_xy
        ai_xy = (round(p0[0] + ux * ai_off, 3), round(p0[1] + uy * ai_off, 3))
    return sl, ai_xy


def build_intersection_models(network: RoadNetworkIR) -> tuple[IntersectionModelIR, ...]:
    """Build P6 :class:`IntersectionModelIR` records for every junction in ``network``."""
    cw_by_id = {cw.crossing_id: cw for cw in network.crosswalks}
    models: list[IntersectionModelIR] = []

    for junc in network.junctions:
        sl_by_seg = {sl.segment_id: sl for sl in junc.stop_lines}
        junc_cws_map: dict[str, PedestrianCrossingIR] = {
            cid: cw_by_id[cid] for cid in junc.crosswalks if cid in cw_by_id
        }
        # Also recover crosswalks on split sibling segments of the same OSM way within 25 m
        # (e.g. when crossing=traffic_signals splits the OSM way at the crossing node).
        app_way_to_seg = {a.osm_way_id: a.segment_id for a in junc.approaches}
        if junc.kind != JunctionKind.SIMPLE.value and len(junc.approaches) >= 3:
            jx, jy = junc.xy
            for cw in network.crosswalks:
                if cw.crossing_id in junc_cws_map:
                    continue
                cw_seg = network.get_segment(cw.segment_id)
                if cw_seg is None or cw_seg.osm_way_id not in app_way_to_seg:
                    continue
                if math.hypot(cw.xy[0] - jx, cw.xy[1] - jy) <= 25.0:
                    junc_cws_map[cw.crossing_id] = cw

        junc_cws = list(junc_cws_map.values())
        cws_by_seg: dict[str, list[PedestrianCrossingIR]] = {}
        app_seg_ids = {a.segment_id for a in junc.approaches}
        for cw in junc_cws:
            if cw.segment_id in app_seg_ids:
                cws_by_seg.setdefault(cw.segment_id, []).append(cw)
            else:
                cw_seg = network.get_segment(cw.segment_id)
                if cw_seg is not None and cw_seg.osm_way_id in app_way_to_seg:
                    cws_by_seg.setdefault(app_way_to_seg[cw_seg.osm_way_id], []).append(cw)

        approaches_ctrl: list[ApproachControlIR] = []
        refined_stop_lines: list[StopLineIR] = []
        enriched_cws: list[CrosswalkGeometryIR] = []
        seen_cw_ids: set[str] = set()

        for app in junc.approaches:
            seg = network.get_segment(app.segment_id)
            arm_cws = cws_by_seg.get(app.segment_id, [])
            sl, ai_xy = _refine_stop_line_for_approach(
                junc,
                app,
                seg,
                sl_by_seg.get(app.segment_id),
                arm_cws,
            )
            if sl is not None:
                refined_stop_lines.append(sl)

            arm_cw_irs: list[CrosswalkGeometryIR] = []
            seg_len = seg.length_m if seg is not None else 50.0
            for cw in arm_cws:
                if cw.segment_id == app.segment_id:
                    dist_cw = (seg_len - cw.s_m) if app.at_end else cw.s_m
                else:
                    dist_cw = math.hypot(cw.xy[0] - junc.xy[0], cw.xy[1] - junc.xy[1])
                clearance = None
                if sl is not None:
                    clearance = round(sl.offset_from_junction_m - (dist_cw + cw.width_m * 0.5), 3)
                cw_seg = network.get_segment(cw.segment_id) or seg
                cw_heading = _normalize_crosswalk_heading(cw, cw_seg)
                cw_ir = CrosswalkGeometryIR(
                    crossing_id=cw.crossing_id,
                    segment_id=cw.segment_id,
                    xy=cw.xy,
                    heading_xy=cw_heading,
                    width_m=cw.width_m,
                    polygon_xy=cw.polygon_xy,
                    gost_code=cw.gost_code,
                    has_signals=cw.has_signals or junc.signalized,
                    curb_cut_width_m=cw.curb_cut_width_m,
                    stop_line_clearance_m=clearance,
                    approach_segment_id=app.segment_id,
                )
                arm_cw_irs.append(cw_ir)
                if cw.crossing_id not in seen_cw_ids:
                    seen_cw_ids.add(cw.crossing_id)
                    enriched_cws.append(cw_ir)

            pockets = _derive_turn_pockets(seg, app)
            mount_style = (
                select_mount_style(app.lanes_in, app.width_m)
                if (junc.signalized and app.lanes_in > 0)
                else "none"
            )
            approaches_ctrl.append(
                ApproachControlIR(
                    segment_id=app.segment_id,
                    osm_way_id=app.osm_way_id,
                    at_end=app.at_end,
                    bearing_deg=app.bearing_deg,
                    dir_xy=app.dir_xy,
                    road_role=app.road_role,
                    highway=app.highway,
                    lanes_in=app.lanes_in,
                    lanes_out=app.lanes_out,
                    width_m=app.width_m,
                    priority_rank=app.priority_rank,
                    control=app.control,
                    confidence=app.provenance.confidence,
                    provenance=app.provenance,
                    mount_style=mount_style,
                    turn_pockets=pockets,
                    stop_line=sl,
                    ai_stop_xy=ai_xy,
                    crosswalks=tuple(arm_cw_irs),
                )
            )

        # Ensure any junction crosswalk not attached to an approach is still included.
        for cw in junc_cws:
            if cw.crossing_id not in seen_cw_ids:
                seen_cw_ids.add(cw.crossing_id)
                cw_seg = network.get_segment(cw.segment_id)
                cw_heading = _normalize_crosswalk_heading(cw, cw_seg)
                enriched_cws.append(
                    CrosswalkGeometryIR(
                        crossing_id=cw.crossing_id,
                        segment_id=cw.segment_id,
                        xy=cw.xy,
                        heading_xy=cw_heading,
                        width_m=cw.width_m,
                        polygon_xy=cw.polygon_xy,
                        gost_code=cw.gost_code,
                        has_signals=cw.has_signals or junc.signalized,
                        curb_cut_width_m=cw.curb_cut_width_m,
                        stop_line_clearance_m=None,
                    )
                )

        # Build exhaustive conflict matrix from ConflictPairIR + right-hand lane-offset 2D check.
        conflict_pairs = list(junc.conflict_pairs)
        pair_keys = {(min(cp.maneuver_a_id, cp.maneuver_b_id), max(cp.maneuver_a_id, cp.maneuver_b_id)) for cp in conflict_pairs}
        app_by_seg = {a.segment_id: a for a in approaches_ctrl}
        allowed_mans = [m for m in junc.maneuvers if m.allowed]
        jx, jy = junc.xy

        def _maneuver_chord(man: ManeuverIR) -> tuple[tuple[float, float], tuple[float, float]] | None:
            a_in = app_by_seg.get(man.from_segment_id)
            a_out = app_by_seg.get(man.to_segment_id)
            if a_in is None or a_out is None:
                return None
            # Right-hand traffic lateral offset (~half lane = 1.75 m) from arm centerline:
            # incoming travel is -a_in.dir_xy, so right side of incoming is (-a_in.dir_xy[1], a_in.dir_xy[0]).
            in_rx, in_ry = -a_in.dir_xy[1], a_in.dir_xy[0]
            # outgoing travel is +a_out.dir_xy, so right side of outgoing is (a_out.dir_xy[1], -a_out.dir_xy[0]).
            out_rx, out_ry = a_out.dir_xy[1], -a_out.dir_xy[0]
            in_lat = min(1.75, max(0.75, a_in.width_m * 0.25))
            out_lat = min(1.75, max(0.75, a_out.width_m * 0.25))
            p_start = (jx + a_in.dir_xy[0] * 8.0 + in_rx * in_lat, jy + a_in.dir_xy[1] * 8.0 + in_ry * in_lat)
            p_end = (jx + a_out.dir_xy[0] * 8.0 + out_rx * out_lat, jy + a_out.dir_xy[1] * 8.0 + out_ry * out_lat)
            return (p_start, p_end)

        for i in range(len(allowed_mans)):
            m1 = allowed_mans[i]
            ch1 = _maneuver_chord(m1)
            if ch1 is None:
                continue
            for j in range(i + 1, len(allowed_mans)):
                m2 = allowed_mans[j]
                if m1.from_segment_id == m2.from_segment_id:
                    continue
                key = (min(m1.maneuver_id, m2.maneuver_id), max(m1.maneuver_id, m2.maneuver_id))
                if key in pair_keys:
                    continue
                ch2 = _maneuver_chord(m2)
                if ch2 is None:
                    continue
                if m1.to_segment_id == m2.to_segment_id:
                    pair_keys.add(key)
                    conflict_pairs.append(ConflictPairIR(m1.maneuver_id, m2.maneuver_id, "merging", (jx, jy)))
                else:
                    hit = _seg_cross_2d(ch1[0], ch1[1], ch2[0], ch2[1])
                    if hit is not None:
                        pair_keys.add(key)
                        conflict_pairs.append(ConflictPairIR(m1.maneuver_id, m2.maneuver_id, "crossing", hit))

        c_adj: dict[str, set[str]] = {m.maneuver_id: set() for m in allowed_mans}
        for cp in conflict_pairs:
            c_adj.setdefault(cp.maneuver_a_id, set()).add(cp.maneuver_b_id)
            c_adj.setdefault(cp.maneuver_b_id, set()).add(cp.maneuver_a_id)
        conflict_matrix = {mid: tuple(sorted(peers)) for mid, peers in c_adj.items()}

        # Priority hierarchy & confidence
        ctrl_order = {
            ControlType.SIGNAL.value: 0,
            ControlType.MAIN.value: 1,
            ControlType.YIELD.value: 2,
            ControlType.STOP.value: 3,
        }
        sorted_apps = sorted(
            approaches_ctrl,
            key=lambda a: (ctrl_order.get(a.control, 9), -a.priority_rank, a.segment_id),
        )
        hierarchy = tuple(f"{a.segment_id}:{a.control.upper()}(rank={a.priority_rank})" for a in sorted_apps)

        confs = [a.confidence for a in approaches_ctrl]
        if any(c == ConfidenceLevel.MANUAL_OVERRIDE for c in confs):
            prio_conf = ConfidenceLevel.MANUAL_OVERRIDE
        elif confs and all(c == ConfidenceLevel.EXPLICIT for c in confs):
            prio_conf = ConfidenceLevel.EXPLICIT
        else:
            prio_conf = ConfidenceLevel.INFERRED

        islands = _ensure_islands_for_junction(junc, network, approaches_ctrl)
        apron_poly = (
            junc.polygon_xy
            if len(junc.polygon_xy) >= 3
            else compute_junction_apron_polygon(junc, network, approaches_ctrl)
        )

        models.append(
            IntersectionModelIR(
                junction_id=junc.junction_id,
                node_id=junc.node_id,
                xy=junc.xy,
                z=junc.z,
                kind=junc.kind,
                signalized=junc.signalized,
                priority_hierarchy=hierarchy,
                priority_confidence=prio_conf,
                provenance=RuleProvenance(
                    source=junc.provenance.source,
                    confidence=prio_conf,
                    reason=f"P6 intersection model ({junc.kind}, confidence={prio_conf.value})",
                    osm_id=junc.node_id,
                ),
                approaches=tuple(approaches_ctrl),
                maneuvers=junc.maneuvers,
                turn_restrictions=junc.turn_restrictions,
                conflict_pairs=tuple(conflict_pairs),
                conflict_matrix=conflict_matrix,
                islands=islands,
                stop_lines=tuple(refined_stop_lines),
                crosswalks=tuple(enriched_cws),
                polygon_xy=apron_poly,
            )
        )

    return tuple(models)


# --------------------------------------------------------------------------- #
# Russian Traffic Signal Mesh Synthesis (COLLADA 1.4.1 + <= 24 tri Colmesh-1)
# --------------------------------------------------------------------------- #


def _add_vertex(
    mesh: SignalMeshData,
    pos: tuple[float, float, float],
    norm: tuple[float, float, float],
    uv: tuple[float, float],
) -> tuple[int, int, int]:
    vi = len(mesh.positions)
    ni = len(mesh.normals)
    ui = len(mesh.uvs)
    mesh.positions.append(pos)
    mesh.normals.append(norm)
    mesh.uvs.append(uv)
    return (vi, ni, ui)


def _append_box(
    mesh: SignalMeshData,
    submesh: SignalSubmesh,
    cx: float,
    cy: float,
    cz: float,
    hx: float,
    hy: float,
    hz: float,
) -> None:
    """Append an axis-aligned box (12 triangles) to ``submesh``."""
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = cz - hz, cz + hz
    faces = (
        # (corners in CCW outward order), normal
        (((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)), (0.0, -1.0, 0.0)),  # -Y front
        (((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)), (0.0, 1.0, 0.0)),   # +Y back
        (((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)), (-1.0, 0.0, 0.0)),  # -X left
        (((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)), (1.0, 0.0, 0.0)),   # +X right
        (((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)), (0.0, 0.0, 1.0)),   # +Z top
        (((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)), (0.0, 0.0, -1.0)),  # -Z bottom
    )
    uvs = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    for corners, norm in faces:
        verts = [_add_vertex(mesh, c, norm, u) for c, u in zip(corners, uvs, strict=True)]
        submesh.triangles.append((verts[0], verts[1], verts[2]))
        submesh.triangles.append((verts[0], verts[2], verts[3]))


def _append_backboard_box(
    mesh: SignalMeshData,
    front_submesh: SignalSubmesh,
    back_submesh: SignalSubmesh,
    cx: float,
    cy: float,
    cz: float,
    hx: float,
    hy: float,
    hz: float,
) -> None:
    """Append a backboard slab whose front ``-Y`` face uses ``front_submesh`` and rear/sides use ``back_submesh``."""
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = cz - hz, cz + hz
    faces = (
        (((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)), (0.0, -1.0, 0.0), front_submesh),  # -Y front border
        (((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)), (0.0, 1.0, 0.0), back_submesh),   # +Y rear
        (((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)), (-1.0, 0.0, 0.0), back_submesh),  # -X left edge
        (((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)), (1.0, 0.0, 0.0), back_submesh),   # +X right edge
        (((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)), (0.0, 0.0, 1.0), back_submesh),   # +Z top edge
        (((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)), (0.0, 0.0, -1.0), back_submesh),  # -Z bottom edge
    )
    uvs = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    for corners, norm, target_sm in faces:
        verts = [_add_vertex(mesh, c, norm, u) for c, u in zip(corners, uvs, strict=True)]
        target_sm.triangles.append((verts[0], verts[1], verts[2]))
        target_sm.triangles.append((verts[0], verts[2], verts[3]))


def _append_prism_z(
    mesh: SignalMeshData,
    submesh: SignalSubmesh,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    radius: float,
    sides: int = 8,
) -> None:
    """Append a vertical n-sided cylinder along Z."""
    for i in range(sides):
        a0 = 2.0 * math.pi * i / sides
        a1 = 2.0 * math.pi * (i + 1) / sides
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        p00 = (cx + radius * c0, cy + radius * s0, z0)
        p10 = (cx + radius * c1, cy + radius * s1, z0)
        p11 = (cx + radius * c1, cy + radius * s1, z1)
        p01 = (cx + radius * c0, cy + radius * s0, z1)
        n0 = (c0, s0, 0.0)
        n1 = (c1, s1, 0.0)
        v00 = _add_vertex(mesh, p00, n0, (i / sides, 0.0))
        v10 = _add_vertex(mesh, p10, n1, ((i + 1) / sides, 0.0))
        v11 = _add_vertex(mesh, p11, n1, ((i + 1) / sides, 1.0))
        v01 = _add_vertex(mesh, p01, n0, (i / sides, 1.0))
        submesh.triangles.append((v00, v10, v11))
        submesh.triangles.append((v00, v11, v01))


def _append_prism_x(
    mesh: SignalMeshData,
    submesh: SignalSubmesh,
    x0: float,
    x1: float,
    cy: float,
    cz: float,
    radius: float,
    sides: int = 8,
) -> None:
    """Append a horizontal n-sided cantilever beam along X."""
    for i in range(sides):
        a0 = 2.0 * math.pi * i / sides
        a1 = 2.0 * math.pi * (i + 1) / sides
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        p00 = (x0, cy + radius * c0, cz + radius * s0)
        p10 = (x1, cy + radius * c0, cz + radius * s0)
        p11 = (x1, cy + radius * c1, cz + radius * s1)
        p01 = (x0, cy + radius * c1, cz + radius * s1)
        n0 = (0.0, c0, s0)
        n1 = (0.0, c1, s1)
        v00 = _add_vertex(mesh, p00, n0, (0.0, i / sides))
        v10 = _add_vertex(mesh, p10, n0, (1.0, i / sides))
        v11 = _add_vertex(mesh, p11, n1, (1.0, (i + 1) / sides))
        v01 = _add_vertex(mesh, p01, n1, (0.0, (i + 1) / sides))
        submesh.triangles.append((v00, v10, v11))
        submesh.triangles.append((v00, v11, v01))


def _append_lens_disc(
    mesh: SignalMeshData,
    submesh: SignalSubmesh,
    cx: float,
    y_front: float,
    cz: float,
    radius: float,
    sides: int = 12,
    uv_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> None:
    """Append a circular lens disc facing local ``-Y`` (toward oncoming traffic)."""
    norm = (0.0, -1.0, 0.0)
    u0, v0, u1, v1 = uv_rect
    uc = 0.5 * (u0 + u1)
    vc = 0.5 * (v0 + v1)
    ur = 0.46 * (u1 - u0)
    vr = 0.46 * (v1 - v0)
    center = _add_vertex(mesh, (cx, y_front, cz), norm, (uc, vc))
    ring: list[tuple[int, int, int]] = []
    for i in range(sides):
        ang = 2.0 * math.pi * i / sides
        ca, sa = math.cos(ang), math.sin(ang)
        px = cx + radius * ca
        pz = cz + radius * sa
        uv = (uc + ur * ca, vc + vr * sa)
        ring.append(_add_vertex(mesh, (px, y_front, pz), norm, uv))
    for i in range(sides):
        j = (i + 1) % sides
        # Winding facing -Y
        submesh.triangles.append((center, ring[i], ring[j]))


def _append_visor(
    mesh: SignalMeshData,
    submesh: SignalSubmesh,
    cx: float,
    y_front: float,
    cz: float,
    radius: float,
    depth: float = 0.18,
) -> None:
    """Append a lightweight upper semi-hood sun visor projecting along ``-Y``."""
    segs = 6
    y_tip = y_front - depth
    for i in range(segs):
        a0 = math.pi * i / segs
        a1 = math.pi * (i + 1) / segs
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        p00 = (cx + radius * c0, y_front, cz + radius * s0)
        p10 = (cx + radius * c1, y_front, cz + radius * s1)
        p11 = (cx + radius * c1, y_tip, cz + radius * s1 * 0.92)
        p01 = (cx + radius * c0, y_tip, cz + radius * s0 * 0.92)
        n0 = (c0, 0.0, s0)
        n1 = (c1, 0.0, s1)
        v00 = _add_vertex(mesh, p00, n0, (0.0, 0.0))
        v10 = _add_vertex(mesh, p10, n1, (1.0, 0.0))
        v11 = _add_vertex(mesh, p11, n1, (1.0, 1.0))
        v01 = _add_vertex(mesh, p01, n0, (0.0, 1.0))
        submesh.triangles.append((v00, v10, v11))
        submesh.triangles.append((v00, v11, v01))


def _set_box_colmesh(mesh: SignalMeshData, hx: float, hy: float, z0: float, z1: float) -> None:
    """Build a single 12-triangle ``Colmesh-1`` pole box collider (``<= 24`` tris)."""
    x0, x1 = -hx, hx
    y0, y1 = -hy, hy
    faces = (
        (((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)), (0.0, -1.0, 0.0)),
        (((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)), (0.0, 1.0, 0.0)),
        (((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)), (-1.0, 0.0, 0.0)),
        (((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)), (1.0, 0.0, 0.0)),
        (((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)), (0.0, 0.0, 1.0)),
        (((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)), (0.0, 0.0, -1.0)),
    )
    for corners, norm in faces:
        ni = len(mesh.col_normals)
        mesh.col_normals.append(norm)
        base = len(mesh.col_positions)
        mesh.col_positions.extend(corners)
        mesh.col_triangles.append(((base + 0, ni), (base + 1, ni), (base + 2, ni)))
        mesh.col_triangles.append(((base + 0, ni), (base + 2, ni), (base + 3, ni)))


def build_signal_mesh(signal_type: str, mount_style: str) -> SignalMeshData:
    """Build procedural LOD0/LOD1 + 12-tri ``Colmesh-1`` geometry for a Russian signal."""
    if signal_type == "P.1":
        mount_style = "post"
    is_cantilever = mount_style == "cantilever"
    lens_d = 0.30 if (is_cantilever and signal_type != "P.1") else 0.20
    lens_r = lens_d * 0.5
    cantilever_reach = 4.5 if is_cantilever else 0.0
    has_left = signal_type in {"T.1.l", "T.1.lp"}
    has_right = signal_type in {"T.1.p", "T.1.lp"}
    has_backboard = has_left or has_right

    channels: tuple[str, ...]
    if signal_type == "P.1":
        channels = ("ped_red", "ped_green")
    else:
        ch = ["main_red", "main_yellow", "main_green"]
        if has_left:
            ch.append("left_green")
        if has_right:
            ch.append("right_green")
        channels = tuple(ch)

    mesh = SignalMeshData(
        signal_type=signal_type,
        mount_style=mount_style,
        channels=channels,
        has_backboard=has_backboard,
        lens_diameter_m=lens_d,
        cantilever_reach_m=cantilever_reach,
    )

    pole_sm = SignalSubmesh("pole_structure", MAT_SIGNAL_POLE)
    housing_sm = SignalSubmesh("signal_housing", MAT_SIGNAL_HOUSING)
    backboard_sm = SignalSubmesh("signal_backboard", MAT_SIGNAL_BACKBOARD)
    lod1_pole_sm = SignalSubmesh("pole_lod1", MAT_SIGNAL_POLE)
    lod1_housing_sm = SignalSubmesh("housing_lod1", MAT_SIGNAL_HOUSING)

    # Pole & optional Г-образная опора cantilever arm (extending along -X over roadway)
    if is_cantilever:
        pole_h = 6.2
        pole_r = 0.11
        _append_prism_z(mesh, pole_sm, 0.0, 0.0, 0.0, pole_h, pole_r, sides=8)
        _append_prism_x(mesh, pole_sm, -cantilever_reach, 0.0, 0.0, 5.75, 0.075, sides=8)
        _append_box(mesh, lod1_pole_sm, 0.0, 0.0, pole_h * 0.5, pole_r, pole_r, pole_h * 0.5)
        _append_box(mesh, lod1_pole_sm, -cantilever_reach * 0.5, 0.0, 5.75, cantilever_reach * 0.5, 0.08, 0.08)
        head_x = -cantilever_reach * 0.65
        head_cz = 5.25
        _set_box_colmesh(mesh, 0.13, 0.13, 0.0, 4.5)
    elif signal_type == "P.1":
        pole_h = 3.1
        pole_r = 0.055
        _append_prism_z(mesh, pole_sm, 0.0, 0.0, 0.0, pole_h, pole_r, sides=8)
        _append_box(mesh, lod1_pole_sm, 0.0, 0.0, pole_h * 0.5, pole_r, pole_r, pole_h * 0.5)
        head_x = 0.0
        head_cz = 2.55
        _set_box_colmesh(mesh, 0.08, 0.08, 0.0, pole_h)
    else:
        pole_h = 3.45
        pole_r = 0.065
        _append_prism_z(mesh, pole_sm, 0.0, 0.0, 0.0, pole_h, pole_r, sides=8)
        _append_box(mesh, lod1_pole_sm, 0.0, 0.0, pole_h * 0.5, pole_r, pole_r, pole_h * 0.5)
        head_x = 0.0
        head_cz = 2.85
        _set_box_colmesh(mesh, 0.09, 0.09, 0.0, pole_h)

    head_cy = -0.18
    head_hx = lens_r + 0.06
    head_hy = 0.12
    y_front = head_cy - head_hy - 0.004

    if signal_type == "P.1":
        step_z = lens_d + 0.07
        head_hz = step_z + 0.06
        _append_box(mesh, housing_sm, head_x, head_cy, head_cz, head_hx, head_hy, head_hz)
        _append_box(mesh, lod1_housing_sm, head_x, head_cy, head_cz, head_hx, head_hy, head_hz)

        ped_red_sm = SignalSubmesh("ped_red", MAT_SIGNAL_LENSES)
        ped_green_sm = SignalSubmesh("ped_green", MAT_SIGNAL_LENSES)
        for cz_lens, sm, uv_rect in (
            (head_cz + step_z * 0.5, ped_red_sm, _LENS_UV_PED_RED),
            (head_cz - step_z * 0.5, ped_green_sm, _LENS_UV_PED_GREEN),
        ):
            _append_lens_disc(mesh, sm, head_x, y_front, cz_lens, lens_r, sides=12, uv_rect=uv_rect)
            _append_visor(mesh, housing_sm, head_x, y_front, cz_lens, lens_r + 0.015, depth=0.14)
        mesh.lod0_submeshes.extend([pole_sm, housing_sm, ped_red_sm, ped_green_sm])
        mesh.lod1_submeshes.extend([lod1_pole_sm, lod1_housing_sm])
        return mesh

    # Vehicle head (T.1 / T.1.l / T.1.p / T.1.lp)
    step_z = lens_d + 0.07
    head_hz = step_z * 1.5 + 0.04
    _append_box(mesh, housing_sm, head_x, head_cy, head_cz, head_hx, head_hy, head_hz)
    _append_box(mesh, lod1_housing_sm, head_x, head_cy, head_cz, head_hx, head_hy, head_hz)

    red_sm = SignalSubmesh("main_red", MAT_SIGNAL_LENSES)
    yel_sm = SignalSubmesh("main_yellow", MAT_SIGNAL_LENSES)
    grn_sm = SignalSubmesh("main_green", MAT_SIGNAL_LENSES)

    z_top = head_cz + step_z
    z_mid = head_cz
    z_bot = head_cz - step_z

    for cz_lens, sm, uv_rect in (
        (z_top, red_sm, _LENS_UV_RED),
        (z_mid, yel_sm, _LENS_UV_YELLOW),
        (z_bot, grn_sm, _LENS_UV_GREEN),
    ):
        _append_lens_disc(mesh, sm, head_x, y_front, cz_lens, lens_r, sides=12, uv_rect=uv_rect)
        _append_visor(mesh, housing_sm, head_x, y_front, cz_lens, lens_r + 0.02, depth=0.20)

    extra_submeshes: list[SignalSubmesh] = []
    sec_w = lens_d + 0.08
    if has_left:
        lx = head_x - (head_hx + sec_w * 0.5)
        _append_box(mesh, housing_sm, lx, head_cy, z_bot, sec_w * 0.5, head_hy, sec_w * 0.5)
        left_sm = SignalSubmesh("left_green", MAT_SIGNAL_LENSES)
        _append_lens_disc(mesh, left_sm, lx, y_front, z_bot, lens_r * 0.92, sides=12, uv_rect=_LENS_UV_ARROW_LEFT)
        _append_visor(mesh, housing_sm, lx, y_front, z_bot, lens_r + 0.015, depth=0.18)
        extra_submeshes.append(left_sm)

    if has_right:
        rx = head_x + (head_hx + sec_w * 0.5)
        _append_box(mesh, housing_sm, rx, head_cy, z_bot, sec_w * 0.5, head_hy, sec_w * 0.5)
        right_sm = SignalSubmesh("right_green", MAT_SIGNAL_LENSES)
        _append_lens_disc(mesh, right_sm, rx, y_front, z_bot, lens_r * 0.92, sides=12, uv_rect=_LENS_UV_ARROW_RIGHT)
        _append_visor(mesh, housing_sm, rx, y_front, z_bot, lens_r + 0.015, depth=0.18)
        extra_submeshes.append(right_sm)

    if has_backboard:
        # Mandatory GOST Р 52289-2019 contrast backboard screen:
        # muted light-grey border (0.06 m margin) on -Y front face ONLY; rear (+Y) and side edges use matte galvanized metal.
        bb_margin = 0.06
        min_x = head_x - head_hx - (sec_w if has_left else 0.0) - bb_margin
        max_x = head_x + head_hx + (sec_w if has_right else 0.0) + bb_margin
        bb_cx = 0.5 * (min_x + max_x)
        bb_hx = 0.5 * (max_x - min_x)
        _append_backboard_box(
            mesh,
            backboard_sm,
            pole_sm,
            bb_cx,
            head_cy + head_hy + 0.02,
            head_cz,
            bb_hx,
            0.015,
            head_hz + bb_margin,
        )

    mesh.lod0_submeshes.extend([pole_sm, housing_sm, red_sm, yel_sm, grn_sm])
    mesh.lod0_submeshes.extend(extra_submeshes)
    if backboard_sm.triangles:
        mesh.lod0_submeshes.append(backboard_sm)
    mesh.lod1_submeshes.extend([lod1_pole_sm, lod1_housing_sm])
    return mesh


def _fmt_floats(values: Sequence[float]) -> str:
    return " ".join(f"{v:.4f}".rstrip("0").rstrip(".") or "0" for v in values)


def export_signal_dae(path: Path, mesh: SignalMeshData, name: str) -> SignalGeometrySpec:
    """Write a BeamNG-compatible COLLADA 1.4.1 ``.dae`` file for a Russian signal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_name = escape(name)

    pos_str = _fmt_floats([c for p in mesh.positions for c in p])
    norm_str = _fmt_floats([c for n in mesh.normals for c in n])
    uv_str = _fmt_floats([c for uv in mesh.uvs for c in uv])

    # Collect unique materials referenced
    all_submeshes = [*mesh.lod0_submeshes, *mesh.lod1_submeshes]
    used_mats = sorted({sm.material_name for sm in all_submeshes if sm.triangles})

    effects_xml = "\n".join(
        f"""    <effect id="{escape(m)}-effect">
      <profile_COMMON>
        <technique sid="common">
          <lambert><diffuse><color>0.5 0.5 0.5 1</color></diffuse></lambert>
        </technique>
      </profile_COMMON>
    </effect>"""
        for m in used_mats
    )
    mats_xml = "\n".join(
        f"""    <material id="{escape(m)}" name="{escape(m)}">
      <instance_effect url="#{escape(m)}-effect"/>
    </material>"""
        for m in used_mats
    )

    def _geom_xml(geom_id: str, submeshes: Sequence[SignalSubmesh]) -> str:
        tri_blocks = []
        for sm in submeshes:
            if not sm.triangles:
                continue
            p_str = " ".join(f"{vi} {ni} {ui}" for tri in sm.triangles for vi, ni, ui in tri)
            tri_blocks.append(
                f"""        <triangles material="{escape(sm.material_name)}" count="{len(sm.triangles)}">
          <input semantic="VERTEX" source="#{geom_id}-vertices" offset="0"/>
          <input semantic="NORMAL" source="#{geom_id}-normals" offset="1"/>
          <input semantic="TEXCOORD" source="#{geom_id}-map-0" offset="2" set="0"/>
          <p>{p_str}</p>
        </triangles>"""
            )
        tris_joined = "\n".join(tri_blocks)
        return f"""    <geometry id="{geom_id}" name="{geom_id}">
      <mesh>
        <source id="{geom_id}-positions">
          <float_array id="{geom_id}-positions-array" count="{len(mesh.positions) * 3}">{pos_str}</float_array>
          <technique_common>
            <accessor source="#{geom_id}-positions-array" count="{len(mesh.positions)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{geom_id}-normals">
          <float_array id="{geom_id}-normals-array" count="{len(mesh.normals) * 3}">{norm_str}</float_array>
          <technique_common>
            <accessor source="#{geom_id}-normals-array" count="{len(mesh.normals)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{geom_id}-map-0">
          <float_array id="{geom_id}-map-0-array" count="{len(mesh.uvs) * 2}">{uv_str}</float_array>
          <technique_common>
            <accessor source="#{geom_id}-map-0-array" count="{len(mesh.uvs)}" stride="2">
              <param name="S" type="float"/><param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="{geom_id}-vertices">
          <input semantic="POSITION" source="#{geom_id}-positions"/>
        </vertices>
{tris_joined}
      </mesh>
    </geometry>"""

    # Emit separate geometry per LOD0 submesh so each emissive channel is an
    # addressable scene sub-node for BeamNG hide-before-reveal / state toggling.
    geoms_xml_parts: list[str] = []
    lod0_nodes_xml: list[str] = []
    for sm in mesh.lod0_submeshes:
        if not sm.triangles:
            continue
        gid = f"{safe_name}-{escape(sm.node_name)}-mesh"
        geoms_xml_parts.append(_geom_xml(gid, (sm,)))
        nname = f"{escape(sm.node_name)}_a40"
        lod0_nodes_xml.append(
            f"""          <node id="{nname}" name="{nname}" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{gid}" name="{nname}">
              <bind_material><technique_common>
                <instance_material symbol="{escape(sm.material_name)}" target="#{escape(sm.material_name)}"/>
              </technique_common></bind_material>
            </instance_geometry>
          </node>"""
        )

    lod1_gid = f"{safe_name}-lod1-mesh"
    geoms_xml_parts.append(_geom_xml(lod1_gid, mesh.lod1_submeshes))
    lod1_bind = "\n".join(
        f'                <instance_material symbol="{escape(m)}" target="#{escape(m)}"/>'
        for m in sorted({sm.material_name for sm in mesh.lod1_submeshes if sm.triangles})
    )
    lod1_node_xml = f"""          <node id="{safe_name}_a12" name="{safe_name}_a12" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{lod1_gid}" name="{safe_name}_a12">
              <bind_material><technique_common>
{lod1_bind}
              </technique_common></bind_material>
            </instance_geometry>
          </node>"""

    # Colmesh-1 node
    c_pos = _fmt_floats([c for p in mesh.col_positions for c in p])
    c_norm = _fmt_floats([c for n in mesh.col_normals for c in n])
    c_p = " ".join(f"{vi} {ni}" for tri in mesh.col_triangles for vi, ni in tri)
    col_gid = f"{safe_name}-colmesh"
    geoms_xml_parts.append(
        f"""    <geometry id="{col_gid}" name="{col_gid}">
      <mesh>
        <source id="{col_gid}-positions">
          <float_array id="{col_gid}-positions-array" count="{len(mesh.col_positions) * 3}">{c_pos}</float_array>
          <technique_common>
            <accessor source="#{col_gid}-positions-array" count="{len(mesh.col_positions)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{col_gid}-normals">
          <float_array id="{col_gid}-normals-array" count="{len(mesh.col_normals) * 3}">{c_norm}</float_array>
          <technique_common>
            <accessor source="#{col_gid}-normals-array" count="{len(mesh.col_normals)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="{col_gid}-vertices">
          <input semantic="POSITION" source="#{col_gid}-positions"/>
        </vertices>
        <triangles count="{len(mesh.col_triangles)}">
          <input semantic="VERTEX" source="#{col_gid}-vertices" offset="0"/>
          <input semantic="NORMAL" source="#{col_gid}-normals" offset="1"/>
          <p>{c_p}</p>
        </triangles>
      </mesh>
    </geometry>"""
    )
    col_node_xml = f"""          <node id="Colmesh-1" name="Colmesh-1" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{col_gid}" name="Colmesh-1"/>
          </node>"""

    geoms_joined = "\n".join(geoms_xml_parts)
    lod0_joined = "\n".join(lod0_nodes_xml)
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
{geoms_joined}
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="base00" name="base00" type="NODE">
        <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        <node id="start01" name="start01" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
{lod0_joined}
{lod1_node_xml}
{col_node_xml}
        </node>
        <node id="nulldetail6" name="nulldetail6" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
"""
    path.write_bytes(xml.encode("utf-8"))
    return SignalGeometrySpec(
        asset_key=name,
        signal_type=mesh.signal_type,
        mount_style=mesh.mount_style,
        rel_shape_path=f"/{SIGNAL_SHAPES_REL_DIR}/{path.name}",
        lens_diameter_m=mesh.lens_diameter_m,
        lod0_tris=mesh.lod0_tris,
        lod1_tris=mesh.lod1_tris,
        colmesh_tris=mesh.colmesh_tris,
        channels=mesh.channels,
        has_backboard=mesh.has_backboard,
        cantilever_reach_m=mesh.cantilever_reach_m,
    )


def emit_signal_textures(signals_dir: Path) -> dict[str, Path]:
    """Generate procedural GOST signal lens & palette-mask PNG maps under ``signals_dir``."""
    signals_dir.mkdir(parents=True, exist_ok=True)
    cell = 128
    atlas_w, atlas_h = cell * 4, cell * 2
    out: dict[str, Path] = {}

    base_img = Image.new("RGB", (atlas_w, atlas_h), (14, 14, 16))
    pal_img = Image.new("RGB", (atlas_w, atlas_h), (0, 0, 0))
    db = ImageDraw.Draw(base_img)
    dp = ImageDraw.Draw(pal_img)

    def _cell_origin(col: int, row: int) -> tuple[int, int]:
        return col * cell, row * cell

    def _solid_lens(col: int, row: int, color: tuple[int, int, int], pal_color: tuple[int, int, int]) -> None:
        ox, oy = _cell_origin(col, row)
        db.ellipse((ox + 8, oy + 8, ox + cell - 8, oy + cell - 8), fill=color)
        dp.ellipse((ox + 8, oy + 8, ox + cell - 8, oy + cell - 8), fill=pal_color)

    # Row 0: red, yellow, green, left arrow
    _solid_lens(0, 0, (235, 34, 34), (255, 0, 0))
    _solid_lens(1, 0, (248, 192, 24), (0, 255, 0))
    _solid_lens(2, 0, (26, 214, 96), (0, 0, 255))

    for col, row, direction in ((3, 0, -1), (0, 1, 1)):
        ox, oy = _cell_origin(col, row)
        acol = (26, 224, 102)
        pcol = (0, 0, 255)
        if direction < 0:
            db.rectangle((ox + 42, oy + 54, ox + 104, oy + 74), fill=acol)
            db.polygon(((ox + 20, oy + 64), (ox + 56, oy + 32), (ox + 56, oy + 96)), fill=acol)
            dp.rectangle((ox + 42, oy + 54, ox + 104, oy + 74), fill=pcol)
            dp.polygon(((ox + 20, oy + 64), (ox + 56, oy + 32), (ox + 56, oy + 96)), fill=pcol)
        else:
            db.rectangle((ox + 24, oy + 54, ox + 86, oy + 74), fill=acol)
            db.polygon(((ox + 108, oy + 64), (ox + 72, oy + 32), (ox + 72, oy + 96)), fill=acol)
            dp.rectangle((ox + 24, oy + 54, ox + 86, oy + 74), fill=pcol)
            dp.polygon(((ox + 108, oy + 64), (ox + 72, oy + 32), (ox + 72, oy + 96)), fill=pcol)

    # Row 1: col 1 = ped_red (R=255), col 2 = ped_green (B=255)
    ox, oy = _cell_origin(1, 1)
    r_col = (240, 38, 38)
    pr_pal = (255, 0, 0)
    for d, fill_c in ((db, r_col), (dp, pr_pal)):
        d.ellipse((ox + 54, oy + 18, ox + 74, oy + 38), fill=fill_c)
        d.rectangle((ox + 52, oy + 42, ox + 76, oy + 78), fill=fill_c)
        d.rectangle((ox + 54, oy + 78, ox + 62, oy + 112), fill=fill_c)
        d.rectangle((ox + 66, oy + 78, ox + 74, oy + 112), fill=fill_c)

    ox, oy = _cell_origin(2, 1)
    g_col = (26, 224, 102)
    pg_pal = (0, 0, 255)
    for d, fill_c in ((db, g_col), (dp, pg_pal)):
        d.ellipse((ox + 54, oy + 18, ox + 74, oy + 38), fill=fill_c)
        d.polygon(((ox + 52, oy + 42), (ox + 74, oy + 42), (ox + 72, oy + 76), (ox + 50, oy + 76)), fill=fill_c)
        d.polygon(((ox + 52, oy + 76), (ox + 62, oy + 76), (ox + 44, oy + 112), (ox + 34, oy + 112)), fill=fill_c)
        d.polygon(((ox + 62, oy + 76), (ox + 72, oy + 76), (ox + 92, oy + 110), (ox + 82, oy + 112)), fill=fill_c)
        d.line(((ox + 52, oy + 48), (ox + 34, oy + 68)), fill=fill_c, width=7)
        d.line(((ox + 72, oy + 48), (ox + 92, oy + 64)), fill=fill_c, width=7)

    p_base = signals_dir / "rusng_signal_lenses_b.color.png"
    p_pal = signals_dir / "rusng_signal_lenses_p.color.png"
    base_img.save(p_base, format="PNG")
    pal_img.save(p_pal, format="PNG")
    out["rusng_signal_lenses_b.color.png"] = p_base
    out["rusng_signal_lenses_p.color.png"] = p_pal
    return out


def emit_signal_materials(level_dir: Path, level_id: str) -> Path:
    """Emit ``levels/<id>/art/shapes/signals/main.materials.json`` for GOST signals."""
    signals_dir = level_dir / "art" / "shapes" / "signals"
    signals_dir.mkdir(parents=True, exist_ok=True)
    mat_path = signals_dir / "main.materials.json"

    def _pbr(
        name: str,
        *,
        base_color: list[float],
        metallic: float,
        roughness: float,
    ) -> dict[str, Any]:
        stage0: dict[str, Any] = {
            "baseColorFactor": base_color,
            "metallicFactor": metallic,
            "roughnessFactor": roughness,
        }
        return {
            "name": name,
            "mapTo": name,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", name),
            "Stages": [stage0, {}, {}, {}],
            "alphaRef": 0,
            "version": 1.5,
        }

    sig_tex_root = f"/levels/{level_id}/{SIGNAL_SHAPES_REL_DIR}"
    doc: dict[str, Any] = {
        MAT_SIGNAL_HOUSING: _pbr(
            MAT_SIGNAL_HOUSING, base_color=[0.11, 0.11, 0.12, 1.0], metallic=0.10, roughness=0.68
        ),
        MAT_SIGNAL_POLE: _pbr(
            MAT_SIGNAL_POLE, base_color=[0.48, 0.49, 0.51, 1.0], metallic=0.45, roughness=0.62
        ),
        MAT_SIGNAL_BACKBOARD: _pbr(
            MAT_SIGNAL_BACKBOARD, base_color=[0.62, 0.62, 0.62, 1.0], metallic=0.0, roughness=0.90
        ),
        MAT_SIGNAL_LENSES: {
            "name": MAT_SIGNAL_LENSES,
            "mapTo": MAT_SIGNAL_LENSES,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", MAT_SIGNAL_LENSES),
            "Stages": [
                {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorMap": f"{sig_tex_root}/rusng_signal_lenses_b.color.png",
                    "colorPaletteMap": f"{sig_tex_root}/rusng_signal_lenses_p.color.png",
                    "emissive": True,
                    "emissiveFactor": [1.0, 1.0, 1.0],
                    "emissiveMap": f"{sig_tex_root}/rusng_signal_lenses_b.color.png",
                    "emissiveIntensityNits": 5000,
                    "instanceDiffuse": True,
                    "instanceEmissive": True,
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.22,
                },
                {},
                {},
                {},
            ],
            "alphaRef": 0,
            "annotation": "TRAFFIC_SIGNALS",
            "castShadows": False,
            "version": 1.5,
        },
    }
    mat_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return mat_path


def emit_signal_assets(level_dir: Path, level_id: str) -> dict[tuple[str, str], SignalGeometrySpec]:
    """Generate shared Russian signal ``.dae`` meshes, textures, and materials."""
    signals_dir = level_dir / "art" / "shapes" / "signals"
    emit_signal_textures(signals_dir)
    emit_signal_materials(level_dir, level_id)
    specs: dict[tuple[str, str], SignalGeometrySpec] = {}
    for sig_type, mount_style, fname in _SUPPORTED_SIGNAL_ASSETS:
        mesh = build_signal_mesh(sig_type, mount_style)
        if mesh.colmesh_tris > MAX_COLMESH_TRIS:
            raise AssertionError(
                f"Colmesh-1 tri budget exceeded for {fname}: {mesh.colmesh_tris} > {MAX_COLMESH_TRIS}"
            )
        spec = export_signal_dae(signals_dir / fname, mesh, fname.removesuffix(".dae"))
        specs[(sig_type, mount_style)] = spec
    return specs


# --------------------------------------------------------------------------- #
# Signal Type Selection & Conflict-Free Controller Planning
# --------------------------------------------------------------------------- #


def select_signal_type(
    approach: ApproachControlIR | JunctionApproachIR,
    seg: RoadSegmentIR | None,
) -> tuple[str, tuple[str, ...]]:
    """Select ``T.1``, ``T.1.l``, ``T.1.p``, or ``T.1.lp`` for an incoming approach."""
    if seg is None:
        return ("T.1", ())
    in_dir = LaneDirection.FORWARD.value if approach.at_end else LaneDirection.BACKWARD.value
    arrows: list[str] = []
    for ln in seg.lanes:
        if ln.direction not in {in_dir, LaneDirection.BIDIRECTIONAL.value}:
            continue
        turns = set(ln.turn_allowances)
        if turns and turns <= _DEDICATED_LEFT_TOKENS and "left" not in arrows:
            arrows.append("left")
        elif turns and turns <= _DEDICATED_RIGHT_TOKENS and "right" not in arrows:
            arrows.append("right")
    if "left" in arrows and "right" in arrows:
        return ("T.1.lp", ("left", "right"))
    if "left" in arrows:
        return ("T.1.l", ("left",))
    if "right" in arrows:
        return ("T.1.p", ("right",))
    return ("T.1", ())


def _crosswalk_conflicts_with_maneuver(cw: CrosswalkGeometryIR, man: ManeuverIR) -> bool:
    """Return True when vehicle maneuver traverses the segment/approach containing ``cw``."""
    segs = {cw.segment_id}
    if cw.approach_segment_id:
        segs.add(cw.approach_segment_id)
    return man.from_segment_id in segs or man.to_segment_id in segs


def verify_controller_conflict_free(
    plan: SignalControllerPlan,
    model: IntersectionModelIR,
) -> None:
    """Assert zero conflicting concurrent vehicle greens or unsafe ``П.1`` pedestrian phases."""
    conflict_map = model.conflict_matrix
    man_by_id = {m.maneuver_id: m for m in model.maneuvers}
    cw_by_id = {cw.crossing_id: cw for cw in model.crosswalks}

    if not plan.phases:
        raise SignalConflictError(f"{plan.controller_id}: signal controller has no phases")

    # 1. Validate GOST R 52289-2019 phase timing invariants
    for ph in plan.phases:
        if ph.green_s <= 0.0:
            raise SignalConflictError(f"{plan.controller_id} p{ph.phase_index}: green_s <= 0")
        if abs(ph.green_blink_s - DEFAULT_GREEN_BLINK_S) > 1e-6:
            raise SignalConflictError(f"{plan.controller_id} p{ph.phase_index}: green_blink_s must be 3.0")
        if abs(ph.green_blink_half_period_s - DEFAULT_GREEN_BLINK_HALF_PERIOD_S) > 1e-6:
            raise SignalConflictError(f"{plan.controller_id} p{ph.phase_index}: blink half-period must be 0.5")
        if not ph.is_pedestrian_only:
            if abs(ph.yellow_s - DEFAULT_YELLOW_S) > 1e-6:
                raise SignalConflictError(f"{plan.controller_id} p{ph.phase_index}: yellow_s must be 3.0")
            if abs(ph.red_yellow_s - DEFAULT_RED_YELLOW_S) > 1e-6:
                raise SignalConflictError(f"{plan.controller_id} p{ph.phase_index}: red_yellow_s must be 2.0")
        if ph.all_red_s < MIN_ALL_RED_S - 1e-6:
            raise SignalConflictError(f"{plan.controller_id} p{ph.phase_index}: all_red_s < {MIN_ALL_RED_S}")

    # 2. Sample every phase window across the cycle and verify zero simultaneous conflicts
    t_cursor = 0.0
    events: list[tuple[float, float, SignalPhaseState]] = []
    for ph in plan.phases:
        if ph.is_pedestrian_only:
            g_start = t_cursor
            g_end = g_start + ph.green_s + ph.green_blink_s
        else:
            g_start = t_cursor + ph.red_yellow_s
            g_end = g_start + ph.green_s + ph.green_blink_s
        events.append((g_start, g_end, ph))
        t_cursor += ph.total_duration_s

    sample_times = sorted({0.5 * (gs + ge) for gs, ge, _ in events} | {gs + 1e-4 for gs, _, _ in events})
    for t in sample_times:
        active_mans: list[str] = []
        active_peds: list[str] = []
        for gs, ge, ph in events:
            if gs <= t < ge:
                active_mans.extend(ph.maneuver_ids)
                active_peds.extend(ph.pedestrian_crossing_ids)

        for i in range(len(active_mans)):
            m1 = active_mans[i]
            peers = conflict_map.get(m1, ())
            for j in range(i + 1, len(active_mans)):
                m2 = active_mans[j]
                if m2 in peers:
                    raise SignalConflictError(
                        f"{plan.controller_id} at t={t:.2f}s: conflicting maneuvers {m1} and {m2} concurrently green"
                    )

        for cid in active_peds:
            cw = cw_by_id.get(cid)
            if cw is None:
                continue
            for mid in active_mans:
                man = man_by_id.get(mid)
                if man is not None and _crosswalk_conflicts_with_maneuver(cw, man):
                    raise SignalConflictError(
                        f"{plan.controller_id} at t={t:.2f}s: pedestrian {cid} green conflicts with vehicle {mid}"
                    )


def _maneuver_head_channel(man: ManeuverIR, app: ApproachControlIR | None) -> str:
    """Return atomic signal head channel ('main', 'left', or 'right') for ``man``."""
    if app is None:
        return "main"
    if man.turn_kind in _DEDICATED_LEFT_TOKENS and any(pk.turn_kind == "left" for pk in app.turn_pockets):
        return "left"
    if man.turn_kind in _DEDICATED_RIGHT_TOKENS and any(pk.turn_kind == "right" for pk in app.turn_pockets):
        return "right"
    return "main"


def build_signal_controller_plan(model: IntersectionModelIR) -> SignalControllerPlan:
    """Build a verified conflict-free ГОСТ Р 52289-2019 :class:`SignalControllerPlan`."""
    allowed_mans = [m for m in model.maneuvers if m.allowed]
    conflict_map = model.conflict_matrix
    app_by_seg = {a.segment_id: a for a in model.approaches}
    mans_by_seg: dict[str, list[ManeuverIR]] = {}
    for man in allowed_mans:
        mans_by_seg.setdefault(man.from_segment_id, []).append(man)

    # Partition maneuvers into atomic signal-head units (from_segment_id, channel).
    # Un-arrowed T.1 approaches (and all non-pocketed maneuvers on arrowed approaches)
    # stay together in a single "main" atomic unit so a single T.1 head is never split
    # across conflicting phases; dedicated "left"/"right" units exist only when real
    # turn pockets are present.
    units_by_key: dict[tuple[str, str], list[ManeuverIR]] = {}
    for man in allowed_mans:
        ch = _maneuver_head_channel(man, app_by_seg.get(man.from_segment_id))
        units_by_key.setdefault((man.from_segment_id, ch), []).append(man)

    channel_order = {"main": 0, "right": 1, "left": 2}
    unassigned_units: list[tuple[str, str, list[ManeuverIR]]] = [
        (seg_id, ch, sorted(mans, key=lambda m: m.maneuver_id))
        for (seg_id, ch), mans in units_by_key.items()
    ]
    # Keep each segment's main & arrow units contiguous in phase order so BeamNG whole-approach
    # signals never split into non-contiguous double-green fragments across a cycle.
    unassigned_units.sort(
        key=lambda item: (
            round(app_by_seg[item[0]].bearing_deg, 1) if item[0] in app_by_seg else 0.0,
            item[0],
            channel_order.get(item[1], 9),
        )
    )

    def _unit_conflicts_with_group(unit_mans: Sequence[ManeuverIR], grp: Sequence[ManeuverIR]) -> bool:
        for man in unit_mans:
            peers = conflict_map.get(man.maneuver_id, ())
            if any(other.maneuver_id in peers for other in grp):
                return True
        return False

    man_groups: list[list[ManeuverIR]] = []
    while unassigned_units:
        seed_seg, seed_ch, seed_mans = unassigned_units.pop(0)
        grp = list(seed_mans)
        grp_segs = {seed_seg}
        seed_app = app_by_seg.get(seed_seg)
        seed_is_arrow = seed_ch != "main"
        remaining: list[tuple[str, str, list[ManeuverIR]]] = []

        # Fold compatible opposing (~180 deg) atomic units of matching head kind (main vs arrow)
        # only when BOTH unit maneuvers AND whole-approach maneuver sets are conflict-free so
        # native BeamNG 0.40 whole-approach signals.json exports with zero unsupportedSchemes.
        for cand_seg, cand_ch, cand_mans in unassigned_units:
            if _unit_conflicts_with_group(cand_mans, grp):
                remaining.append((cand_seg, cand_ch, cand_mans))
                continue
            if cand_seg not in grp_segs and any(
                _find_conflicting_maneuver_pair(cand_seg, g_seg, mans_by_seg, conflict_map) is not None
                for g_seg in grp_segs
            ):
                remaining.append((cand_seg, cand_ch, cand_mans))
                continue
            cand_app = app_by_seg.get(cand_seg)
            cand_is_arrow = cand_ch != "main"
            if seed_app is not None and cand_app is not None and cand_is_arrow == seed_is_arrow:
                ang_diff = abs(((cand_app.bearing_deg - seed_app.bearing_deg + 180.0) % 360.0) - 180.0)
                if abs(180.0 - ang_diff) <= 45.0:
                    grp.extend(cand_mans)
                    grp_segs.add(cand_seg)
                    continue
            remaining.append((cand_seg, cand_ch, cand_mans))

        unassigned_units = remaining
        man_groups.append(grp)

    # Fallback if intersection has signalized flag but zero modeled maneuvers (e.g., 2-arm midblock signal)
    if not man_groups:
        in_segs = tuple(a.segment_id for a in model.approaches if a.lanes_in > 0)
        phases_list: list[SignalPhaseState] = [
            SignalPhaseState(
                phase_index=0,
                name=f"phase_{model.node_id}_main",
                approach_segment_ids=in_segs,
                maneuver_ids=(),
                pedestrian_crossing_ids=(),
                active_arrows=(),
                red_yellow_s=DEFAULT_RED_YELLOW_S,
                green_s=DEFAULT_GREEN_S,
                green_blink_s=DEFAULT_GREEN_BLINK_S,
                green_blink_half_period_s=DEFAULT_GREEN_BLINK_HALF_PERIOD_S,
                yellow_s=DEFAULT_YELLOW_S,
                all_red_s=DEFAULT_ALL_RED_S,
                is_pedestrian_only=False,
                hide_before_reveal_channels=("main_red", "main_yellow", "main_green"),
            )
        ]
    else:
        phases_list = []
        covered_peds: set[str] = set()
        for idx, grp in enumerate(man_groups):
            grp_seg_ids = tuple(dict.fromkeys(m.from_segment_id for m in grp))
            grp_man_ids = tuple(m.maneuver_id for m in grp)
            arrows: list[str] = []
            for m in grp:
                if m.turn_kind in {"left", "slight_left", "sharp_left"} and "left" not in arrows:
                    # Only treat as extra arrow if approach uses T.1.l / T.1.lp
                    app = app_by_seg.get(m.from_segment_id)
                    if app is not None and any(pk.turn_kind == "left" for pk in app.turn_pockets):
                        arrows.append("left")
                if m.turn_kind in {"right", "slight_right", "sharp_right"} and "right" not in arrows:
                    app = app_by_seg.get(m.from_segment_id)
                    if app is not None and any(pk.turn_kind == "right" for pk in app.turn_pockets):
                        arrows.append("right")

            # Attach each crosswalk at most once to the first phase guaranteed whole-approach
            # conflict-free against ALL allowed maneuvers of every active approach in grp.
            safe_peds: list[str] = []
            grp_all_mans = [m for sid in grp_seg_ids for m in mans_by_seg.get(sid, ())]
            for cw in model.crosswalks:
                if cw.crossing_id in covered_peds:
                    continue
                if not any(_crosswalk_conflicts_with_maneuver(cw, m) for m in grp_all_mans):
                    safe_peds.append(cw.crossing_id)
                    covered_peds.add(cw.crossing_id)

            max_in_lanes = max((app_by_seg[s].lanes_in for s in grp_seg_ids if s in app_by_seg), default=1)
            green_dur = DEFAULT_GREEN_S if (idx == 0 or max_in_lanes >= 2) else DEFAULT_MINOR_GREEN_S
            hide_ch = ["main_red", "main_yellow", "main_green"]
            if "left" in arrows:
                hide_ch.append("left_green")
            if "right" in arrows:
                hide_ch.append("right_green")
            if safe_peds:
                hide_ch.extend(["ped_red", "ped_green"])

            phases_list.append(
                SignalPhaseState(
                    phase_index=idx,
                    name=f"phase_{model.node_id}_v{idx}",
                    approach_segment_ids=grp_seg_ids,
                    maneuver_ids=grp_man_ids,
                    pedestrian_crossing_ids=tuple(safe_peds),
                    active_arrows=tuple(arrows),
                    red_yellow_s=DEFAULT_RED_YELLOW_S,
                    green_s=green_dur,
                    green_blink_s=DEFAULT_GREEN_BLINK_S,
                    green_blink_half_period_s=DEFAULT_GREEN_BLINK_HALF_PERIOD_S,
                    yellow_s=DEFAULT_YELLOW_S,
                    all_red_s=DEFAULT_ALL_RED_S,
                    is_pedestrian_only=False,
                    hide_before_reveal_channels=tuple(hide_ch),
                )
            )

        # Dedicated all-pedestrian phase for any crosswalk not safely covered above
        uncovered_peds = tuple(cw.crossing_id for cw in model.crosswalks if cw.crossing_id not in covered_peds)
        if uncovered_peds:
            phases_list.append(
                SignalPhaseState(
                    phase_index=len(phases_list),
                    name=f"phase_{model.node_id}_ped",
                    approach_segment_ids=(),
                    maneuver_ids=(),
                    pedestrian_crossing_ids=uncovered_peds,
                    active_arrows=(),
                    red_yellow_s=0.0,
                    green_s=DEFAULT_PED_GREEN_S,
                    green_blink_s=DEFAULT_GREEN_BLINK_S,
                    green_blink_half_period_s=DEFAULT_GREEN_BLINK_HALF_PERIOD_S,
                    yellow_s=0.0,
                    all_red_s=DEFAULT_ALL_RED_S,
                    is_pedestrian_only=True,
                    hide_before_reveal_channels=("main_red", "main_yellow", "main_green", "ped_red", "ped_green"),
                )
            )

    if model.crosswalks and not any(ph.pedestrian_crossing_ids for ph in phases_list):
        all_cw_ids = tuple(cw.crossing_id for cw in model.crosswalks)
        phases_list.append(
            SignalPhaseState(
                phase_index=len(phases_list),
                name=f"phase_{model.node_id}_ped",
                approach_segment_ids=(),
                maneuver_ids=(),
                pedestrian_crossing_ids=all_cw_ids,
                active_arrows=(),
                red_yellow_s=0.0,
                green_s=DEFAULT_PED_GREEN_S,
                green_blink_s=DEFAULT_GREEN_BLINK_S,
                green_blink_half_period_s=DEFAULT_GREEN_BLINK_HALF_PERIOD_S,
                yellow_s=0.0,
                all_red_s=DEFAULT_ALL_RED_S,
                is_pedestrian_only=True,
                hide_before_reveal_channels=("main_red", "main_yellow", "main_green", "ped_red", "ped_green"),
            )
        )

    cycle_s = round(sum(ph.total_duration_s for ph in phases_list), 3)
    sig_groups: list[SignalGroupIR] = []
    for ph in phases_list:
        red_s = round(max(0.0, cycle_s - (ph.green_s + ph.green_blink_s + ph.yellow_s)), 3)
        if ph.is_pedestrian_only:
            sig_type = "P.1"
        elif "left" in ph.active_arrows and "right" in ph.active_arrows:
            sig_type = "T.1.lp"
        elif "left" in ph.active_arrows:
            sig_type = "T.1.l"
        elif "right" in ph.active_arrows:
            sig_type = "T.1.p"
        else:
            sig_type = "T.1"
        sig_groups.append(
            SignalGroupIR(
                group_id=f"ctrl_{model.node_id}_g{ph.phase_index}",
                junction_id=model.junction_id,
                phase_index=ph.phase_index,
                approach_segment_ids=ph.approach_segment_ids,
                maneuver_ids=ph.maneuver_ids,
                green_s=ph.green_s,
                yellow_s=ph.yellow_s,
                red_s=red_s,
                has_pedestrian_phase=bool(ph.pedestrian_crossing_ids),
                green_blink_s=ph.green_blink_s,
                red_yellow_s=ph.red_yellow_s,
                all_red_s=ph.all_red_s,
                signal_type=sig_type,
                extra_arrows=ph.active_arrows,
                pedestrian_crossing_ids=ph.pedestrian_crossing_ids,
                provenance=RuleProvenance(
                    "gost_r_52289",
                    ConfidenceLevel.INFERRED,
                    "Conflict-free GOST R 52289-2019 controller phase",
                    model.node_id,
                ),
            )
        )

    plan = SignalControllerPlan(
        controller_id=f"ctrl_{model.node_id}",
        junction_id=model.junction_id,
        node_id=model.node_id,
        cycle_s=cycle_s,
        phases=tuple(phases_list),
        signal_groups=tuple(sig_groups),
        pedestrian_crossing_ids=tuple(cw.crossing_id for cw in model.crosswalks),
        verified_conflict_free=True,
        provenance=RuleProvenance(
            "gost_r_52289",
            ConfidenceLevel.INFERRED,
            f"Deterministic {len(phases_list)}-phase controller plan",
            model.node_id,
        ),
    )
    verify_controller_conflict_free(plan, model)
    return plan


# --------------------------------------------------------------------------- #
# Spatial Reservation Placement & TSStatic Construction
# --------------------------------------------------------------------------- #


def _make_signal_tsstatic(
    level_id: str,
    *,
    key: str,
    shape_name: str,
    x: float,
    y: float,
    z: float,
    yaw_rad: float,
    parent: str,
    signal_instance: str,
) -> dict[str, Any]:
    return {
        "name": key,
        "class": "TSStatic",
        "persistentId": stable_uuid(level_id, "TSStatic", key),
        "__parent": parent,
        "position": [round(x, 4), round(y, 4), round(z, 4)],
        "rotationMatrix": yaw_to_rot_matrix(yaw_rad),
        "shapeName": shape_name,
        "scale": [1.0, 1.0, 1.0],
        "collisionType": "Collision Mesh",
        "decalType": "None",
        "dynamic": True,
        "meshCulling": False,
        "useInstanceRenderData": False,
        "instanceColor": "1 1 1 1",
        "instanceColor1": "0 0 0 1",
        "instanceColor2": "0 0 0 1",
        "signalInstance": signal_instance,
    }


def _try_place_near(
    res_index: SpatialReservationIndex,
    *,
    reservation_id: str,
    owner_id: str,
    base_x: float,
    base_y: float,
    out_nx: float,
    out_ny: float,
    along_x: float,
    along_y: float,
    prop_radius_m: float,
    min_clearance_m: float,
    candidate_filter: Callable[[float, float], bool] | None = None,
) -> tuple[float, float] | None:
    """Search deterministic lateral + longitudinal offsets via ``try_reserve_prop``."""
    lat_steps = (0.0, 0.5, 1.0, 1.6, 2.4)
    long_steps = (0.0, 1.2, -1.2, 2.5, -2.5)
    for d_long in long_steps:
        for d_lat in lat_steps:
            cx = base_x + out_nx * d_lat + along_x * d_long
            cy = base_y + out_ny * d_lat + along_y * d_long
            if candidate_filter is not None and not candidate_filter(cx, cy):
                continue
            if res_index.try_reserve_prop(
                reservation_id,
                ReservationKind.SIGNAL.value,
                cx,
                cy,
                prop_radius_m,
                min_clearance_m=min_clearance_m,
                blocked_kinds=_BLOCKED_PROP_KINDS,
                owner_id=owner_id,
            ):
                return (cx, cy)
    return None


def _extract_terrain_bounds_from_sampler(
    elevation_sampler: Callable[[float, float], float] | None,
    *,
    margin_m: float = 8.0,
) -> tuple[float, float, float, float] | None:
    """Derive ``(min_x, min_y, max_x, max_y)`` when ``elevation_sampler`` closes over a terrain build."""
    if elevation_sampler is None:
        return None
    closure = getattr(elevation_sampler, "__closure__", None) or ()
    for cell in closure:
        try:
            obj = cell.cell_contents
        except ValueError:
            continue
        if (
            hasattr(obj, "elevations")
            and hasattr(obj, "origin_x")
            and hasattr(obj, "origin_y")
            and hasattr(obj, "cell_size_m")
        ):
            elev = obj.elevations
            if hasattr(elev, "shape") and len(elev.shape) >= 2:
                rows, cols = int(elev.shape[0]), int(elev.shape[1])
                ox = float(obj.origin_x)
                oy = float(obj.origin_y)
                cs = float(obj.cell_size_m)
                if rows >= 2 and cols >= 2 and cs > 0.0:
                    span_x = (cols - 1) * cs
                    span_y = (rows - 1) * cs
                    eff_margin = min(margin_m, 0.05 * min(span_x, span_y))
                    min_x = ox + eff_margin
                    min_y = oy + eff_margin
                    max_x = ox + span_x - eff_margin
                    max_y = oy + span_y - eff_margin
                    if max_x > min_x and max_y > min_y:
                        return (min_x, min_y, max_x, max_y)
    return None


def _point_in_bounds(
    x: float,
    y: float,
    bounds: tuple[float, float, float, float] | None,
) -> bool:
    if bounds is None:
        return True
    min_x, min_y, max_x, max_y = bounds
    return min_x <= x <= max_x and min_y <= y <= max_y


def place_traffic_signals(
    network: RoadNetworkIR,
    models: Sequence[IntersectionModelIR],
    *,
    level_dir: Path | None = None,
    level_id: str = "ivanovo",
    parent_group: str = SIGNAL_SCENE_GROUP,
    elevation_sampler: Callable[[float, float], float] | None = None,
    min_controller_spacing_m: float = 28.0,
    terrain_bounds: tuple[float, float, float, float] | None = None,
) -> SignalPlacementReport:
    """Place Russian ``Т.1`` / ``Т.1.л`` / ``Т.1.п`` / ``П.1`` signals using ``SpatialReservationIndex``."""
    eff_bounds = (
        terrain_bounds
        if terrain_bounds is not None
        else _extract_terrain_bounds_from_sampler(elevation_sampler)
    )
    assets: dict[tuple[str, str], SignalGeometrySpec] = {}
    materials_path: Path | None = None
    if level_dir is not None:
        assets = emit_signal_assets(level_dir, level_id)
        materials_path = level_dir / "art" / "shapes" / "signals" / "main.materials.json"

    res_index = network.urban.reservation_index
    placed: list[PlacedSignalProp] = []
    tsstatics: list[dict[str, Any]] = []
    controllers: list[SignalControllerPlan] = []
    skipped: list[str] = []

    def _shape_path(sig_type: str, mount_style: str) -> str:
        if (sig_type, mount_style) in assets:
            rel = assets[(sig_type, mount_style)].rel_shape_path
            return rel if rel.startswith(f"/levels/{level_id}/") else f"/levels/{level_id}{rel}"
        for st, ms, fname in _SUPPORTED_SIGNAL_ASSETS:
            if st == sig_type and ms == mount_style:
                return f"/levels/{level_id}/{SIGNAL_SHAPES_REL_DIR}/{fname}"
        return f"/levels/{level_id}/{SIGNAL_SHAPES_REL_DIR}/t1_post.dae"

    signalized_models = [m for m in models if m.signalized]
    candidate_models: list[IntersectionModelIR] = []
    for m in signalized_models:
        if not _point_in_bounds(m.xy[0], m.xy[1], eff_bounds):
            skipped.append(f"ctrl_{m.node_id}: outside terrain bounds ({m.xy[0]:.1f}, {m.xy[1]:.1f})")
            continue
        if len(m.approaches) < 3 and not m.crosswalks:
            skipped.append(f"ctrl_{m.node_id}: skipped bare {len(m.approaches)}-arm non-crosswalk node")
            continue
        candidate_models.append(m)

    candidate_models.sort(
        key=lambda m: (
            len(m.approaches),
            sum(a.lanes_in for a in m.approaches),
            len(m.crosswalks),
            -m.node_id,
        ),
        reverse=True,
    )

    accepted_models: list[IntersectionModelIR] = []
    for candidate in candidate_models:
        cand_x, cand_y = candidate.xy
        duplicate_of: IntersectionModelIR | None = None
        for existing in accepted_models:
            required_spacing = (
                min(min_controller_spacing_m, 18.0)
                if len(candidate.approaches) >= 4 and len(existing.approaches) >= 4
                else min_controller_spacing_m
            )
            if math.hypot(cand_x - existing.xy[0], cand_y - existing.xy[1]) < required_spacing:
                duplicate_of = existing
                break
        if duplicate_of is not None:
            skipped.append(
                f"ctrl_{candidate.node_id}: deduplicated within controller spacing of ctrl_{duplicate_of.node_id}"
            )
            continue
        accepted_models.append(candidate)

    # Global across the entire level so dual carriageways & adjacent controllers never cluster P.1 poles.
    placed_ped_xy: list[tuple[float, float]] = []
    placed_veh_xy: list[tuple[float, float]] = []
    min_ped_sq = MIN_PEDESTRIAN_POLE_SPACING_M * MIN_PEDESTRIAN_POLE_SPACING_M
    min_ped_veh_sq = MIN_PED_TO_VEHICLE_POLE_SPACING_M * MIN_PED_TO_VEHICLE_POLE_SPACING_M

    def _ped_clear_of_peds(cx: float, cy: float) -> bool:
        return all((cx - ex) ** 2 + (cy - ey) ** 2 >= min_ped_sq for ex, ey in placed_ped_xy)

    def _ped_clear_of_veh(cx: float, cy: float) -> bool:
        return all((cx - vx) ** 2 + (cy - vy) ** 2 >= min_ped_veh_sq for vx, vy in placed_veh_xy)

    model_plans: list[tuple[IntersectionModelIR, SignalControllerPlan]] = []

    # Pass 1: build controller plans and place all vehicle T.1 signals globally first so P.1 poles
    # never displace vehicle signals and always keep >= MIN_PED_TO_VEHICLE_POLE_SPACING_M globally.
    for model in accepted_models:
        plan = build_signal_controller_plan(model)
        controllers.append(plan)
        model_plans.append((model, plan))

        # Vehicle signals on each incoming approach
        for app in model.approaches:
            if app.lanes_in <= 0:
                continue
            seg = network.get_segment(app.segment_id)
            sig_type, _ = select_signal_type(app, seg)
            mount_style = app.mount_style if app.mount_style in {"post", "cantilever"} else select_mount_style(app.lanes_in, app.width_m)

            # Traffic travel vector toward junction is (-app.dir_xy)
            tx, ty = _seg_dir_towards_junction(app)
            # Right curb normal when facing travel (tx, ty) is (ty, -tx)
            right_nx, right_ny = (ty, -tx)
            # Pole stands downstream of stop line (closer to junction) on right roadside
            if app.stop_line is not None:
                sl_x, sl_y = app.stop_line.xy
                # Downstream 3.5 m toward junction from stop line
                pole_base_x = sl_x + tx * 3.5 + right_nx * (app.width_m * 0.5 + 0.85)
                pole_base_y = sl_y + ty * 3.5 + right_ny * (app.width_m * 0.5 + 0.85)
            else:
                pole_base_x = model.xy[0] + app.dir_xy[0] * 3.0 + right_nx * (app.width_m * 0.5 + 0.85)
                pole_base_y = model.xy[1] + app.dir_xy[1] * 3.0 + right_ny * (app.width_m * 0.5 + 0.85)

            sig_id = f"sig_{model.node_id}_{app.segment_id}"
            pos = _try_place_near(
                res_index,
                reservation_id=f"res_{sig_id}",
                owner_id=app.segment_id,
                base_x=pole_base_x,
                base_y=pole_base_y,
                out_nx=right_nx,
                out_ny=right_ny,
                along_x=tx,
                along_y=ty,
                prop_radius_m=0.35 if mount_style == "cantilever" else 0.25,
                min_clearance_m=0.35,
                candidate_filter=(
                    (lambda cx, cy, _b=eff_bounds: _point_in_bounds(cx, cy, _b))
                    if eff_bounds is not None
                    else None
                ),
            )
            if pos is None:
                skipped.append(f"{sig_id}: blocked in SpatialReservationIndex")
                continue

            px, py = pos
            placed_veh_xy.append((px, py))
            pz = float(elevation_sampler(px, py)) if elevation_sampler is not None else model.z
            yaw_rad = math.atan2(-tx, ty)
            shape = _shape_path(sig_type, mount_style)
            ph_indices = tuple(
                ph.phase_index for ph in plan.phases if app.segment_id in ph.approach_segment_ids
            ) or (0,)
            ts_obj = _make_signal_tsstatic(
                level_id,
                key=sig_id,
                shape_name=shape,
                x=px,
                y=py,
                z=pz,
                yaw_rad=yaw_rad,
                parent=parent_group,
                signal_instance=sig_id,
            )
            tsstatics.append(ts_obj)
            placed.append(
                PlacedSignalProp(
                    signal_id=sig_id,
                    junction_id=model.junction_id,
                    segment_id=app.segment_id,
                    crossing_id=None,
                    signal_type=sig_type,
                    mount_style=mount_style,
                    shape_name=shape,
                    x=px,
                    y=py,
                    z=pz,
                    yaw_rad=yaw_rad,
                    dir_xy=(-tx, -ty),
                    controller_id=plan.controller_id,
                    phase_indices=ph_indices,
                    stop_line_xy=(app.stop_line.xy if app.stop_line is not None else None),
                    ai_stop_xy=app.ai_stop_xy,
                    tsstatic=ts_obj,
                )
            )

    # Pass 2: Pedestrian П.1 heads at signalized crosswalks: global >= 10 m P.1 spacing,
    # >= 2.5 m clearance from ALL placed T.1 vehicle poles, and <= 1 clean P.1 per intersection corner.
    for model, plan in model_plans:
        ref_ang = (
            math.atan2(model.approaches[0].dir_xy[1], model.approaches[0].dir_xy[0])
            if model.approaches
            else 0.0
        )
        used_corner_sectors: set[int] = set()
        cap_corners = len(model.approaches) >= 3

        def _corner_sector(cx: float, cy: float) -> int | None:
            if not cap_corners:
                return None
            if math.hypot(cx - model.xy[0], cy - model.xy[1]) > 28.0:
                return None
            ang = math.atan2(cy - model.xy[1], cx - model.xy[0])
            rel = (ang - ref_ang) % (2.0 * math.pi)
            return int(rel // (0.5 * math.pi)) % 4

        def _ped_clear_of_existing(cx: float, cy: float) -> bool:
            if not _point_in_bounds(cx, cy, eff_bounds):
                return False
            if not _ped_clear_of_peds(cx, cy) or not _ped_clear_of_veh(cx, cy):
                return False
            sec = _corner_sector(cx, cy)
            return sec is None or sec not in used_corner_sectors

        for cw in model.crosswalks:
            seg = network.get_segment(cw.segment_id)
            half_w = seg.half_width_m if seg is not None else 4.5
            # Crosswalk spans across roadway perpendicular to cw.heading_xy
            hx, hy = cw.heading_xy
            cross_lx, cross_ly = -hy, hx
            ped_ph = tuple(
                ph.phase_index for ph in plan.phases if cw.crossing_id in ph.pedestrian_crossing_ids
            ) or (0,)
            for side_tag, sign in (("L", 1.0), ("R", -1.0)):
                # Face opposite side across crosswalk
                face_x, face_y = -sign * cross_lx, -sign * cross_ly
                base_x = cw.xy[0] + sign * cross_lx * (half_w + 1.0)
                base_y = cw.xy[1] + sign * cross_ly * (half_w + 1.0)
                ped_id = f"ped_{model.node_id}_{cw.crossing_id}_{side_tag}"
                base_sec = _corner_sector(base_x, base_y)
                if not _ped_clear_of_peds(base_x, base_y) or (
                    base_sec is not None and base_sec in used_corner_sectors
                ):
                    skipped.append(
                        f"{ped_id}: deduplicated within {MIN_PEDESTRIAN_POLE_SPACING_M:.1f}m or corner cap"
                    )
                    continue
                pos = _try_place_near(
                    res_index,
                    reservation_id=f"res_{ped_id}",
                    owner_id=cw.segment_id,
                    base_x=base_x,
                    base_y=base_y,
                    out_nx=sign * cross_lx,
                    out_ny=sign * cross_ly,
                    along_x=hx,
                    along_y=hy,
                    prop_radius_m=0.20,
                    min_clearance_m=0.25,
                    candidate_filter=_ped_clear_of_existing,
                )
                if pos is None:
                    skipped.append(
                        f"{ped_id}: blocked or within {MIN_PEDESTRIAN_POLE_SPACING_M:.1f}m / "
                        f"{MIN_PED_TO_VEHICLE_POLE_SPACING_M:.1f}m of existing signal"
                    )
                    continue
                px, py = pos
                placed_ped_xy.append((px, py))
                placed_sec = _corner_sector(px, py)
                if placed_sec is not None:
                    used_corner_sectors.add(placed_sec)
                pz = float(elevation_sampler(px, py)) if elevation_sampler is not None else model.z
                # Mesh front faces -Y; to face (face_x, face_y), travel vector is (-face_x, -face_y)
                yaw_rad = math.atan2(face_x, -face_y)
                shape = _shape_path("P.1", "post")
                ts_obj = _make_signal_tsstatic(
                    level_id,
                    key=ped_id,
                    shape_name=shape,
                    x=px,
                    y=py,
                    z=pz,
                    yaw_rad=yaw_rad,
                    parent=parent_group,
                    signal_instance=ped_id,
                )
                tsstatics.append(ts_obj)
                placed.append(
                    PlacedSignalProp(
                        signal_id=ped_id,
                        junction_id=model.junction_id,
                        segment_id=cw.segment_id,
                        crossing_id=cw.crossing_id,
                        signal_type="P.1",
                        mount_style="post",
                        shape_name=shape,
                        x=px,
                        y=py,
                        z=pz,
                        yaw_rad=yaw_rad,
                        dir_xy=(face_x, face_y),
                        controller_id=plan.controller_id,
                        phase_indices=ped_ph,
                        stop_line_xy=None,
                        ai_stop_xy=None,
                        tsstatic=ts_obj,
                    )
                )

    return SignalPlacementReport(
        placed_signals=tuple(placed),
        tsstatic_objects=tuple(tsstatics),
        controllers=tuple(controllers),
        skipped_reasons=tuple(skipped),
        assets=assets,
        materials_path=materials_path,
    )


# --------------------------------------------------------------------------- #
# BeamNG lightsBasicEU / trafficSignals.json & Phase 6 AI Interface Export
# --------------------------------------------------------------------------- #


_NATIVE_GREEN_STATES = frozenset({"greenTrafficLight", "greenFlashingTrafficLight"})
_NATIVE_YELLOW_STATES = frozenset({"yellowTrafficLight"})


def _phase_spec_for_count(n_phases: int) -> tuple[float, float, float, float, float, float]:
    """Return ``(red_yellow_s, green_s, yellow_s, all_red_s, ped_green_s, ped_red_s)`` for N phases."""
    if n_phases <= 2:
        return (1.5, 11.5, 2.5, 1.5, 12.0, 5.0)
    if n_phases == 3:
        return (1.5, 9.5, 2.5, 1.5, 10.0, 5.0)
    return (1.5, 8.5, 2.5, 1.5, 9.0, 5.0)


def _stagger_offsets_for_count(n_phases: int) -> tuple[int, ...]:
    """Return deterministic ``startTime`` offsets (seconds) keeping total native sequences ``<= 12``."""
    if n_phases <= 2:
        return (0, 12)
    if n_phases == 3:
        return (0, 16)
    if n_phases == 4:
        return (0, 14, 28, 42)
    return (0,)


def _contiguous_runs(sorted_slots: Sequence[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    for s in sorted_slots:
        if runs and s == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], s)
        else:
            runs.append((s, s))
    return runs


def _build_multiphase_states(
    *,
    n_phases: int,
    active_slots: tuple[int, ...],
    phase_spec: tuple[float, float, float, float, float, float],
    is_ped: bool,
) -> list[dict[str, Any]]:
    """Build a full-cycle BeamNG ``lightsBasicEU`` state list covering ``active_slots``."""
    ry_s, g_s, y_s, r_s, pg_s, pr_s = phase_spec
    phase_dur = round(ry_s + g_s + y_s + r_s, 3)
    states: list[dict[str, Any]] = []

    def _push(state_name: str, dur: float) -> None:
        dur_r = round(dur, 3)
        if dur_r <= 0.0:
            return
        if states and states[-1]["state"] == state_name:
            states[-1]["duration"] = round(states[-1]["duration"] + dur_r, 3)
        else:
            states.append({"name": "State", "state": state_name, "duration": dur_r})

    runs = _contiguous_runs(sorted(set(active_slots)))
    cur_p = 0
    for run_start, run_end in runs:
        if run_start > cur_p:
            _push("redTrafficLight", (run_start - cur_p) * phase_dur)
        run_len = run_end - run_start + 1
        if is_ped:
            _push("greenTrafficLight", (run_len - 1) * phase_dur + pg_s)
            _push("redTrafficLight", pr_s)
        else:
            _push("redYellowTrafficLight", ry_s)
            _push("greenTrafficLight", g_s + (run_len - 1) * phase_dur)
            _push("yellowTrafficLight", y_s)
            _push("redTrafficLight", r_s)
        cur_p = run_end + 1
    if cur_p < n_phases:
        _push("redTrafficLight", (n_phases - cur_p) * phase_dur)
    return states


def _find_conflicting_maneuver_pair(
    seg1: str,
    seg2: str,
    mans_by_seg: dict[str, list[ManeuverIR]],
    conflict_map: dict[str, tuple[str, ...]],
) -> tuple[str, str] | None:
    """Return first conflicting ``(maneuver_id_1, maneuver_id_2)`` between two segments, if any."""
    if seg1 == seg2:
        return None
    for m1 in mans_by_seg.get(seg1, ()):
        peers = conflict_map.get(m1.maneuver_id, ())
        for m2 in mans_by_seg.get(seg2, ()):
            if m2.maneuver_id in peers:
                return (m1.maneuver_id, m2.maneuver_id)
    return None


def _sanitize_controller_phases_for_native_export(
    plan: SignalControllerPlan,
    ctrl_sigs: Sequence[PlacedSignalProp],
    model: IntersectionModelIR | None,
) -> tuple[dict[str, tuple[int, ...]], list[dict[str, Any]]]:
    """Validate/sanitize signal phase sets for BeamNG 0.40 whole-approach ``signals.json``.

    BeamNG 0.40 ignores ``useCurrentLane`` (one green/red state per approach edge),
    so two vehicle approaches with conflicting maneuvers in ``model.conflict_matrix``
    cannot safely share an arrow-only phase in ``signals.json``, and a ``P.1`` signal
    cannot share a phase with a vehicle signal whose other-phase maneuver crosses it.
    Any such exotic scheme is resolved safely and recorded for ``unsupportedSchemes``.
    """
    phases_by_sig: dict[str, list[int]] = {
        sig.signal_id: sorted(set(sig.phase_indices or (0,))) for sig in ctrl_sigs
    }
    if model is None:
        return {k: tuple(v) for k, v in phases_by_sig.items()}, []

    mans_by_seg: dict[str, list[ManeuverIR]] = {}
    for man in model.maneuvers:
        if man.allowed:
            mans_by_seg.setdefault(man.from_segment_id, []).append(man)
    cw_by_id = {cw.crossing_id: cw for cw in model.crosswalks}
    conflict_map = model.conflict_matrix

    def _segs_conflict(seg1: str, seg2: str) -> bool:
        return _find_conflicting_maneuver_pair(seg1, seg2, mans_by_seg, conflict_map) is not None

    def _cw_conflicts_seg(cw: CrosswalkGeometryIR | None, seg_id: str) -> bool:
        if cw is None:
            return False
        return any(_crosswalk_conflicts_with_maneuver(cw, m) for m in mans_by_seg.get(seg_id, ()))

    notes: list[dict[str, Any]] = []
    veh_sigs = [s for s in ctrl_sigs if s.signal_type != "P.1"]
    ped_sigs = [s for s in ctrl_sigs if s.signal_type == "P.1"]
    all_used = sorted({p for phs in phases_by_sig.values() for p in phs})
    next_extra_ph = (max(all_used) + 1) if all_used else 0

    # 1. Vehicle-vs-vehicle whole-approach compatibility per phase
    for ph in list(all_used):
        active_here = [s for s in veh_sigs if ph in phases_by_sig[s.signal_id]]
        if len(active_here) < 2:
            continue
        # Prioritize signals with fewest phases so single-phase signals are preserved first.
        ordered = sorted(active_here, key=lambda s: (len(phases_by_sig[s.signal_id]), s.signal_id))
        kept: list[PlacedSignalProp] = []
        dropped: list[PlacedSignalProp] = []
        for sig in ordered:
            if any(_segs_conflict(sig.segment_id, k.segment_id) for k in kept):
                dropped.append(sig)
            else:
                kept.append(sig)
        if dropped:
            notes.append(
                {
                    "controllerId": plan.controller_id,
                    "junctionId": plan.junction_id,
                    "reason": "beamng_040_shared_arrow_phase_unsupported_per_lane",
                    "phaseIndex": ph,
                    "signalIds": sorted(s.signal_id for s in active_here),
                    "droppedSignalIds": sorted(s.signal_id for s in dropped),
                    "detail": (
                        "BeamNG 0.40 ignores useCurrentLane; concurrent turn-arrow phase "
                        "cannot be represented per-lane without conflicting full-approach green."
                    ),
                }
            )
            for sig in dropped:
                phases_by_sig[sig.signal_id] = [p for p in phases_by_sig[sig.signal_id] if p != ph]
                if not phases_by_sig[sig.signal_id]:
                    phases_by_sig[sig.signal_id] = [next_extra_ph]
                    next_extra_ph += 1

    # 2. Pedestrian P.1 vs vehicle whole-approach compatibility per phase
    ped_dedicated_ph: int | None = None
    for s_ped in ped_sigs:
        cw = cw_by_id.get(s_ped.crossing_id or "")
        if cw is None:
            continue
        orig_phs = list(phases_by_sig[s_ped.signal_id])
        safe_phs = [
            p
            for p in orig_phs
            if not any(_cw_conflicts_seg(cw, s_veh.segment_id) for s_veh in veh_sigs if p in phases_by_sig[s_veh.signal_id])
        ]
        if len(safe_phs) == len(orig_phs):
            continue
        if not safe_phs:
            # Try reusing an existing controller phase that is safe against active vehicles
            candidate_phs = sorted({p for phs in phases_by_sig.values() for p in phs})
            reused = next(
                (
                    p
                    for p in candidate_phs
                    if not any(
                        _cw_conflicts_seg(cw, s_veh.segment_id)
                        for s_veh in veh_sigs
                        if p in phases_by_sig[s_veh.signal_id]
                    )
                ),
                None,
            )
            if reused is not None:
                safe_phs = [reused]
            else:
                if ped_dedicated_ph is None:
                    ped_dedicated_ph = next_extra_ph
                    next_extra_ph += 1
                safe_phs = [ped_dedicated_ph]
        notes.append(
            {
                "controllerId": plan.controller_id,
                "junctionId": plan.junction_id,
                "reason": "beamng_040_per_lane_ped_arrow_conflict",
                "signalIds": [s_ped.signal_id],
                "originalPhases": orig_phs,
                "mappedPhases": safe_phs,
                "detail": (
                    "BeamNG 0.40 ignores useCurrentLane; P.1 phase adjusted so no vehicle "
                    "approach with crossing maneuvers is concurrently green in signals.json."
                ),
            }
        )
        phases_by_sig[s_ped.signal_id] = safe_phs

    return {k: tuple(sorted(set(v))) for k, v in phases_by_sig.items()}, notes


def _simulate_sequence_timeline(
    seq_doc: dict[str, Any],
    ctrl_by_id: dict[int, dict[str, Any]],
) -> tuple[float, float, dict[int, str], list[tuple[float, float, dict[int, str]]]]:
    """Simulate a BeamNG ``SignalSequence`` timeline per ``core/trafficSignals.lua``."""
    seq_name = str(seq_doc.get("name", seq_doc.get("id")))
    start_time = float(seq_doc.get("startTime", 0.0))
    phases = seq_doc.get("phases") or []
    if not phases:
        raise SignalConflictError(f"Sequence {seq_name} has no phases")

    timeline: dict[float, list[tuple[int, str]]] = {}
    default_states: dict[int, str] = {}
    total_time = 0.0
    seq_total_duration = 0.0

    for phase in phases:
        has_start = "startTime" in phase and phase["startTime"] is not None
        phase_time = float(phase["startTime"]) if has_start else total_time
        phase_max_dur = 0.0
        for raw_cid in phase.get("controllerIds") or ():
            cid = int(raw_cid)
            ctrl = ctrl_by_id.get(cid)
            if ctrl is None:
                raise SignalConflictError(f"Sequence {seq_name} references missing controllerId {cid}")
            states = ctrl.get("states") or []
            if not states:
                raise SignalConflictError(f"Controller {cid} has no states")
            def_idx = int(ctrl.get("defaultIndex", len(states)))
            if not (1 <= def_idx <= len(states)):
                raise SignalConflictError(f"Controller {cid} has invalid defaultIndex {def_idx}")
            default_states[cid] = str(states[def_idx - 1]["state"])

            state_time = phase_time
            ctrl_dur = 0.0
            for st in states:
                dur = float(st["duration"])
                if dur < 0.0:
                    dur = 1e6
                elif dur == 0.0:
                    dur = 0.001
                t_key = round(state_time, 6)
                timeline.setdefault(t_key, []).append((cid, str(st["state"])))
                state_time += dur
                ctrl_dur += dur
                total_time = max(total_time, state_time)
            phase_max_dur = max(phase_max_dur, ctrl_dur)
        if has_start:
            seq_total_duration = max(seq_total_duration, phase_time + phase_max_dur)
        else:
            seq_total_duration += phase_max_dur

    if seq_total_duration <= 0.0:
        raise SignalConflictError(f"Sequence {seq_name} resolved zero totalDuration")

    timeline_times = sorted(t for t in timeline if t < seq_total_duration - 1e-6)
    if not timeline_times:
        raise SignalConflictError(f"Sequence {seq_name} produced empty timeline")

    intervals: list[tuple[float, float, dict[int, str]]] = []
    cur_states = dict(default_states)
    if timeline_times[0] > 1e-6:
        intervals.append((0.0, timeline_times[0], dict(cur_states)))

    for idx, t0 in enumerate(timeline_times):
        for cid, st_name in timeline[t0]:
            cur_states[cid] = st_name
        t1 = timeline_times[idx + 1] if idx + 1 < len(timeline_times) else seq_total_duration
        if t1 - t0 > 1e-6:
            intervals.append((t0, t1, dict(cur_states)))

    return start_time, seq_total_duration, default_states, intervals


def verify_native_signals_export(
    native_signals_doc: dict[str, Any],
    placed_signals: Sequence[PlacedSignalProp],
    models: Sequence[IntersectionModelIR],
) -> dict[str, Any]:
    """Simulate BeamNG ``SignalSequence`` timelines on ``signals.json`` and assert 0 conflicts."""
    controllers = native_signals_doc.get("controllers") or []
    sequences = native_signals_doc.get("sequences") or []
    instances = native_signals_doc.get("instances") or []

    seen_ids: set[int] = set()
    ctrl_by_id: dict[int, dict[str, Any]] = {}
    seq_by_id: dict[int, dict[str, Any]] = {}

    for group_name, items in (("controller", controllers), ("sequence", sequences), ("instance", instances)):
        for item in items:
            uid = int(item["id"])
            if uid in seen_ids:
                raise SignalConflictError(f"Duplicate native signals.json id {uid} ({group_name})")
            seen_ids.add(uid)
    for c in controllers:
        states = c.get("states") or []
        if not states:
            raise SignalConflictError(f"Native controller {c.get('name', c['id'])} has empty states")
        def_idx = int(c.get("defaultIndex", 0))
        if not (1 <= def_idx <= len(states)):
            raise SignalConflictError(f"Native controller {c.get('name', c['id'])} invalid defaultIndex {def_idx}")
        if states[def_idx - 1].get("state") != "redTrafficLight":
            raise SignalConflictError(
                f"Native controller {c.get('name', c['id'])} defaultIndex must point to redTrafficLight"
            )
        ctrl_by_id[int(c["id"])] = c
    for s in sequences:
        seq_by_id[int(s["id"])] = s

    sim_by_seq: dict[int, tuple[float, float, dict[int, str], list[tuple[float, float, dict[int, str]]]]] = {
        sid: _simulate_sequence_timeline(sdoc, ctrl_by_id) for sid, sdoc in seq_by_id.items()
    }

    placed_by_name = {sig.signal_id: sig for sig in placed_signals}
    insts_by_junc: dict[str, list[tuple[dict[str, Any], PlacedSignalProp]]] = {}
    for inst in instances:
        cid = int(inst["controllerId"])
        sid = int(inst["sequenceId"])
        if cid not in ctrl_by_id:
            raise SignalConflictError(f"SignalInstance {inst.get('name')} references missing controllerId {cid}")
        if sid not in seq_by_id:
            raise SignalConflictError(f"SignalInstance {inst.get('name')} references missing sequenceId {sid}")
        sig_prop = placed_by_name.get(str(inst.get("name", "")))
        if sig_prop is not None:
            insts_by_junc.setdefault(sig_prop.junction_id, []).append((inst, sig_prop))

    model_by_junc = {m.junction_id: m for m in models}
    total_intervals = 0
    checked_junctions = 0

    def _state_at_rel(intervals: list[tuple[float, float, dict[int, str]]], t_rel: float, cid: int, fallback: str) -> str:
        for t0, t1, st_map in intervals:
            if t0 - 1e-9 <= t_rel < t1 - 1e-9:
                return st_map.get(cid, fallback)
        return intervals[-1][2].get(cid, fallback)

    for junc_id, junc_items in insts_by_junc.items():
        model = model_by_junc.get(junc_id)
        if model is None:
            continue
        checked_junctions += 1
        conflict_map = model.conflict_matrix
        mans_by_seg: dict[str, list[ManeuverIR]] = {}
        for man in model.maneuvers:
            if man.allowed:
                mans_by_seg.setdefault(man.from_segment_id, []).append(man)
        cw_by_id = {cw.crossing_id: cw for cw in model.crosswalks}

        seq_ids = sorted({int(inst["sequenceId"]) for inst, _ in junc_items})
        sample_states: list[tuple[float, dict[str, str]]] = []
        if len(seq_ids) == 1:
            _, _, default_st, intervals = sim_by_seq[seq_ids[0]]
            for t0, t1, st_map in intervals:
                t_mid = 0.5 * (t0 + t1)
                inst_states = {
                    str(inst["name"]): st_map.get(int(inst["controllerId"]), default_st.get(int(inst["controllerId"]), "redTrafficLight"))
                    for inst, _ in junc_items
                }
                sample_states.append((t_mid, inst_states))
        else:
            # Multi-sequence junction: sample across union of transition edges over common horizon
            starts = [sim_by_seq[sid][0] for sid in seq_ids]
            durs = [sim_by_seq[sid][1] for sid in seq_ids]
            horizon = max(starts) + max(durs) * 2.0
            t_edges: set[float] = {0.0, round(horizon, 6)}
            for sid in seq_ids:
                st_t, dur_t, _, ivs = sim_by_seq[sid]
                k = 0
                while st_t + k * dur_t < horizon:
                    base = st_t + k * dur_t
                    for t0, t1, _ in ivs:
                        if 0.0 <= base + t0 <= horizon:
                            t_edges.add(round(base + t0, 6))
                        if 0.0 <= base + t1 <= horizon:
                            t_edges.add(round(base + t1, 6))
                    k += 1
            sorted_edges = sorted(t_edges)
            for idx in range(len(sorted_edges) - 1):
                t0, t1 = sorted_edges[idx], sorted_edges[idx + 1]
                if t1 - t0 <= 1e-6:
                    continue
                t_mid = 0.5 * (t0 + t1)
                inst_states = {}
                for inst, _ in junc_items:
                    sid = int(inst["sequenceId"])
                    cid = int(inst["controllerId"])
                    st_t, dur_t, def_st, ivs = sim_by_seq[sid]
                    if t_mid < st_t:
                        inst_states[str(inst["name"])] = def_st.get(cid, "redTrafficLight")
                    else:
                        t_rel = (t_mid - st_t) % dur_t
                        inst_states[str(inst["name"])] = _state_at_rel(ivs, t_rel, cid, def_st.get(cid, "redTrafficLight"))
                sample_states.append((t_mid, inst_states))

        for t_mid, inst_states in sample_states:
            total_intervals += 1
            green_veh: list[PlacedSignalProp] = []
            yellow_veh: list[PlacedSignalProp] = []
            green_ped: list[PlacedSignalProp] = []
            for _, sig_prop in junc_items:
                st = inst_states.get(sig_prop.signal_id, "redTrafficLight")
                if sig_prop.signal_type == "P.1":
                    if st in _NATIVE_GREEN_STATES:
                        green_ped.append(sig_prop)
                else:
                    if st in _NATIVE_GREEN_STATES:
                        green_veh.append(sig_prop)
                    elif st in _NATIVE_YELLOW_STATES:
                        yellow_veh.append(sig_prop)

            # Vehicle-vs-vehicle conflicts (concurrent greens, or green overlapping conflicting yellow)
            for i in range(len(green_veh)):
                s1 = green_veh[i]
                for s2 in green_veh[i + 1 :]:
                    pair = _find_conflicting_maneuver_pair(s1.segment_id, s2.segment_id, mans_by_seg, conflict_map)
                    if pair is not None:
                        raise SignalConflictError(
                            f"Native signals.json conflict at {junc_id} t={t_mid:.2f}s: "
                            f"{s1.signal_id} ({pair[0]}) and {s2.signal_id} ({pair[1]}) concurrently green"
                        )
                for s2 in yellow_veh:
                    pair = _find_conflicting_maneuver_pair(s1.segment_id, s2.segment_id, mans_by_seg, conflict_map)
                    if pair is not None:
                        raise SignalConflictError(
                            f"Native signals.json clearance conflict at {junc_id} t={t_mid:.2f}s: "
                            f"{s1.signal_id} green ({pair[0]}) overlaps {s2.signal_id} yellow ({pair[1]})"
                        )

            # Pedestrian-vs-vehicle conflicts
            for s_ped in green_ped:
                cw = cw_by_id.get(s_ped.crossing_id or "")
                if cw is None:
                    continue
                for s_veh in green_veh:
                    for man in mans_by_seg.get(s_veh.segment_id, ()):
                        if _crosswalk_conflicts_with_maneuver(cw, man):
                            raise SignalConflictError(
                                f"Native signals.json pedestrian conflict at {junc_id} t={t_mid:.2f}s: "
                                f"{s_ped.signal_id} ({cw.crossing_id}) green with {s_veh.signal_id} ({man.maneuver_id})"
                            )

    return {
        "verified": True,
        "junctions_checked": checked_junctions,
        "controllers_checked": len(ctrl_by_id),
        "sequences_checked": len(seq_by_id),
        "instances_checked": len(instances),
        "timeline_intervals_checked": total_intervals,
        "vehicle_conflicts": 0,
        "pedestrian_conflicts": 0,
    }


def export_beamng_traffic_signals(
    controllers: Sequence[SignalControllerPlan],
    placed_signals: Sequence[PlacedSignalProp],
    models: Sequence[IntersectionModelIR],
    output_dir: str | Path,
    *,
    level_id: str = "ivanovo",
    terrain_bounds: tuple[float, float, float, float] | None = None,
) -> tuple[Path, Path]:
    """Export BeamNG ``settings/trafficSignals.json`` and Phase 6 ``signals/traffic_interface.json``."""
    base_dir = Path(output_dir)
    settings_dir = base_dir / "settings"
    signals_dir = base_dir / "signals"
    settings_dir.mkdir(parents=True, exist_ok=True)
    signals_dir.mkdir(parents=True, exist_ok=True)

    filtered_signals = [
        sig for sig in placed_signals if _point_in_bounds(sig.x, sig.y, terrain_bounds)
    ]
    by_ctrl: dict[str, list[PlacedSignalProp]] = {}
    for sig in filtered_signals:
        by_ctrl.setdefault(sig.controller_id, []).append(sig)

    beamng_controllers: dict[str, Any] = {}
    beamng_sequences: list[dict[str, Any]] = []
    beamng_instances: list[dict[str, Any]] = []
    model_by_junc = {m.junction_id: m for m in models}

    def _resolve_signal_carriageway_pose(
        sig: PlacedSignalProp,
        model: IntersectionModelIR | None,
    ) -> tuple[list[float], list[float]]:
        """Place controller on the incoming carriageway stop-line with incoming travel unit vector."""
        app = None
        if model is not None:
            app = next((a for a in model.approaches if a.segment_id == sig.segment_id), None)

        if app is not None and app.stop_line is not None:
            px, py = float(app.stop_line.xy[0]), float(app.stop_line.xy[1])
        elif sig.stop_line_xy is not None:
            px, py = float(sig.stop_line_xy[0]), float(sig.stop_line_xy[1])
        elif sig.ai_stop_xy is not None:
            px, py = float(sig.ai_stop_xy[0]), float(sig.ai_stop_xy[1])
        elif app is not None and model is not None:
            px = float(model.xy[0]) + float(app.dir_xy[0]) * 4.5
            py = float(model.xy[1]) + float(app.dir_xy[1]) * 4.5
        else:
            px, py = float(sig.x), float(sig.y)

        if app is not None:
            dx, dy = -float(app.dir_xy[0]), -float(app.dir_xy[1])
        else:
            dx, dy = -float(sig.dir_xy[0]), -float(sig.dir_xy[1])
        dlen = math.hypot(dx, dy)
        if dlen > 1e-9:
            dx, dy = dx / dlen, dy / dlen
        else:
            dx, dy = 1.0, 0.0

        pz = float(sig.z) if math.isfinite(float(sig.z)) else (float(model.z) if model is not None else 0.0)
        return [round(px, 4), round(py, 4), round(pz, 4)], [round(dx, 6), round(dy, 6), 0.0]

    for plan in controllers:
        phases_doc = []
        for ph in plan.phases:
            if ph.is_pedestrian_only:
                states = [
                    {"state": "greenTrafficLight", "duration": ph.green_s},
                    {
                        "state": "greenFlashingTrafficLight",
                        "duration": ph.green_blink_s,
                        "halfPeriodS": ph.green_blink_half_period_s,
                    },
                    {"state": "redTrafficLight", "duration": ph.all_red_s},
                ]
            else:
                states = [
                    {"state": "redYellowTrafficLight", "duration": ph.red_yellow_s},
                    {"state": "greenTrafficLight", "duration": ph.green_s},
                    {
                        "state": "greenFlashingTrafficLight",
                        "duration": ph.green_blink_s,
                        "halfPeriodS": ph.green_blink_half_period_s,
                    },
                    {"state": "yellowTrafficLight", "duration": ph.yellow_s},
                    {"state": "redTrafficLight", "duration": ph.all_red_s},
                ]
            phases_doc.append(
                {
                    "phaseIndex": ph.phase_index,
                    "name": ph.name,
                    "isPedestrianOnly": ph.is_pedestrian_only,
                    "approachSegmentIds": list(ph.approach_segment_ids),
                    "maneuverIds": list(ph.maneuver_ids),
                    "pedestrianCrossingIds": list(ph.pedestrian_crossing_ids),
                    "activeArrows": list(ph.active_arrows),
                    "states": states,
                }
            )

        beamng_controllers[plan.controller_id] = {
            "name": plan.controller_id,
            "type": "lightsBasicEU",
            "junctionId": plan.junction_id,
            "cycleDuration": plan.cycle_s,
            "verifiedConflictFree": plan.verified_conflict_free,
            "phases": phases_doc,
        }
        beamng_sequences.append(
            {
                "name": f"seq_{plan.controller_id}",
                "controller": plan.controller_id,
                "phases": phases_doc,
            }
        )

        for sig in by_ctrl.get(plan.controller_id, ()):
            ctrl_pos, ctrl_dir = _resolve_signal_carriageway_pose(sig, model_by_junc.get(plan.junction_id))
            beamng_instances.append(
                {
                    "name": sig.signal_id,
                    "signalType": sig.signal_type,
                    "mountStyle": sig.mount_style,
                    "controller": plan.controller_id,
                    "sequence": f"seq_{plan.controller_id}",
                    "phaseIndices": list(sig.phase_indices),
                    "pos": ctrl_pos,
                    "dir": ctrl_dir,
                    "propPos": [round(sig.x, 3), round(sig.y, 3), round(sig.z, 3)],
                    "radius": 4.0,
                    "useCurrentLane": False,
                    "signalObjects": [sig.signal_id],
                    "stopLinePos": list(sig.stop_line_xy) if sig.stop_line_xy is not None else None,
                    "aiStopPos": list(sig.ai_stop_xy) if sig.ai_stop_xy is not None else None,
                    "aiStopClearanceM": DEFAULT_PLANNER_STOP_CLEARANCE_M,
                }
            )

    traffic_signals_path = settings_dir / "trafficSignals.json"
    traffic_signals_doc = {
        "schema": "beamng.trafficSignals.lightsBasicEU",
        "levelId": level_id,
        "engineNotes": {
            "useCurrentLaneSupported": False,
            "beamngVersionAudited": "0.40",
            "limitation": (
                "Stock BeamNG 0.40 core_trafficSignals ignores SignalInstance.useCurrentLane "
                "(SignalInstance:getBestRoad snaps only to nearest road centerline). "
                "Per-lane T.1.l/T.1.p arrow obedience requires detached lane-level Graphpath "
                "published via map.reset() in Phase 6."
            ),
        },
        "controllers": beamng_controllers,
        "sequences": beamng_sequences,
        "instances": beamng_instances,
    }
    traffic_signals_path.write_text(json.dumps(traffic_signals_doc, indent=2), encoding="utf-8")

    # Native BeamNG 0.40 core_trafficSignals file at level_dir / "signals.json".
    # Support arbitrary N-phase sequences (2..7+ phases) with zero slot compression,
    # full multi-phase timelines via dedicated phase-0 controllers (startTime: 0),
    # and staggered sequence startTime offsets.
    native_controllers: list[dict[str, Any]] = []
    native_sequences: list[dict[str, Any]] = []
    veh_native_instances: list[dict[str, Any]] = []
    ped_native_instances: list[dict[str, Any]] = []
    unsupported_schemes: list[dict[str, Any]] = []
    next_uid = 1

    pool_built: dict[str, tuple[int, list[int], list[int], list[dict[str, Any]], tuple[float, float, float, float, float, float]]] = {}
    multiphase_ctrl_cache: dict[tuple[str, bool, tuple[int, ...]], int] = {}
    stagger_counters: dict[int, int] = {}

    def _ensure_pool(n_phases: int, stagger_idx: int) -> tuple[int, list[int], list[int], list[dict[str, Any]], tuple[float, float, float, float, float, float]]:
        nonlocal next_uid
        pool_key = f"{n_phases}ph_s{stagger_idx}"
        if pool_key in pool_built:
            return pool_built[pool_key]
        phase_spec = _phase_spec_for_count(n_phases)
        ry_s, g_s, y_s, r_s, pg_s, pr_s = phase_spec
        phase_dur = round(ry_s + g_s + y_s + r_s, 3)
        offsets = _stagger_offsets_for_count(n_phases)
        start_time = offsets[stagger_idx % len(offsets)]

        seq_id = next_uid
        next_uid += 1
        veh_cids: list[int] = []
        ped_cids: list[int] = []
        seq_phases: list[dict[str, Any]] = []
        for p_idx in range(n_phases):
            vcid = next_uid
            next_uid += 1
            pcid = next_uid
            next_uid += 1
            v_states = [
                {"name": "State", "state": "redYellowTrafficLight", "duration": ry_s},
                {"name": "State", "state": "greenTrafficLight", "duration": g_s},
                {"name": "State", "state": "yellowTrafficLight", "duration": y_s},
                {"name": "State", "state": "redTrafficLight", "duration": r_s},
            ]
            p_states = [
                {"name": "State", "state": "greenTrafficLight", "duration": pg_s},
                {"name": "State", "state": "redTrafficLight", "duration": pr_s},
            ]
            native_controllers.append(
                {
                    "id": vcid,
                    "name": f"ctrl_{pool_key}_veh_ph{p_idx}",
                    "type": "lightsBasicEU",
                    "defaultIndex": len(v_states),
                    "isSimple": False,
                    "states": v_states,
                }
            )
            native_controllers.append(
                {
                    "id": pcid,
                    "name": f"ctrl_{pool_key}_ped_ph{p_idx}",
                    "type": "lightsBasicEU",
                    "defaultIndex": len(p_states),
                    "isSimple": False,
                    "states": p_states,
                }
            )
            veh_cids.append(vcid)
            ped_cids.append(pcid)
            seq_phases.append(
                {
                    "autoReset": True,
                    "startTime": round(p_idx * phase_dur, 3),
                    "controllerIds": [vcid, pcid],
                    "totalDuration": phase_dur,
                }
            )
        native_sequences.append(
            {
                "id": seq_id,
                "name": f"seq_rusng_{pool_key}",
                "ignoreTimer": False,
                "startDisabled": False,
                "startTime": start_time,
                "phases": seq_phases,
            }
        )
        pool_built[pool_key] = (seq_id, veh_cids, ped_cids, seq_phases, phase_spec)
        return pool_built[pool_key]

    def _ensure_multiphase_controller(
        *,
        pool_key: str,
        n_phases: int,
        is_ped: bool,
        active_slots: tuple[int, ...],
        seq_phases: list[dict[str, Any]],
        phase_spec: tuple[float, float, float, float, float, float],
    ) -> int:
        nonlocal next_uid
        cache_key = (pool_key, is_ped, active_slots)
        if cache_key in multiphase_ctrl_cache:
            return multiphase_ctrl_cache[cache_key]
        cid = next_uid
        next_uid += 1
        states = _build_multiphase_states(
            n_phases=n_phases,
            active_slots=active_slots,
            phase_spec=phase_spec,
            is_ped=is_ped,
        )
        kind_tag = "ped" if is_ped else "veh"
        slots_tag = "_".join(str(s) for s in active_slots)
        native_controllers.append(
            {
                "id": cid,
                "name": f"ctrl_{pool_key}_{kind_tag}_multi_{slots_tag}",
                "type": "lightsBasicEU",
                "defaultIndex": len(states),
                "isSimple": False,
                "states": states,
            }
        )
        # Attach full-cycle controller to phase 0 (startTime: 0) per core/trafficSignals.lua
        seq_phases[0]["controllerIds"].append(cid)
        multiphase_ctrl_cache[cache_key] = cid
        return cid

    for plan in controllers:
        ctrl_sigs = by_ctrl.get(plan.controller_id, ())
        if not ctrl_sigs:
            continue

        model = model_by_junc.get(plan.junction_id)
        phases_by_sig, scheme_notes = _sanitize_controller_phases_for_native_export(
            plan,
            ctrl_sigs,
            model,
        )
        unsupported_schemes.extend(scheme_notes)

        used_phases = sorted({p for phs in phases_by_sig.values() for p in phs})
        phase_slot_map = {orig_ph: slot_idx for slot_idx, orig_ph in enumerate(used_phases)}
        n_pool_phases = max(2, len(used_phases))
        offsets = _stagger_offsets_for_count(n_pool_phases)
        stagger_idx = stagger_counters.get(n_pool_phases, 0) % len(offsets)
        stagger_counters[n_pool_phases] = stagger_counters.get(n_pool_phases, 0) + 1
        pool_key = f"{n_pool_phases}ph_s{stagger_idx}"
        seq_id, veh_cids, ped_cids, seq_phases, phase_spec = _ensure_pool(n_pool_phases, stagger_idx)

        ref_veh_sig = next((vs for vs in ctrl_sigs if vs.signal_type != "P.1"), None)

        for sig in ctrl_sigs:
            active_slots = tuple(sorted({phase_slot_map[p] for p in phases_by_sig[sig.signal_id]}))
            is_ped = sig.signal_type == "P.1"
            if len(active_slots) == 1:
                slot = active_slots[0]
                cid = ped_cids[slot] if is_ped else veh_cids[slot]
            else:
                cid = _ensure_multiphase_controller(
                    pool_key=pool_key,
                    n_phases=n_pool_phases,
                    is_ped=is_ped,
                    active_slots=active_slots,
                    seq_phases=seq_phases,
                    phase_spec=phase_spec,
                )

            inst_id = next_uid
            next_uid += 1
            if is_ped:
                # Anchor mapNodeSignals lookup behind an incoming vehicle signal so AI cars never stop for P.1 red
                if ref_veh_sig is not None:
                    inst_pos, inst_dir = _resolve_signal_carriageway_pose(ref_veh_sig, model)
                else:
                    inst_pos = [round(sig.x, 4), round(sig.y, 4), round(sig.z, 4)]
                    inst_dir = [round(sig.dir_xy[0], 6), round(sig.dir_xy[1], 6), 0.0]
                ped_native_instances.append(
                    {
                        "id": inst_id,
                        "name": sig.signal_id,
                        "controllerId": cid,
                        "sequenceId": seq_id,
                        "pos": inst_pos,
                        "dir": inst_dir,
                        "group": sig.junction_id,
                        "startDisabled": False,
                    }
                )
            else:
                veh_pos, veh_dir = _resolve_signal_carriageway_pose(sig, model)
                veh_native_instances.append(
                    {
                        "id": inst_id,
                        "name": sig.signal_id,
                        "controllerId": cid,
                        "sequenceId": seq_id,
                        "pos": veh_pos,
                        "dir": veh_dir,
                        "group": sig.junction_id,
                        "startDisabled": False,
                    }
                )

    # Prune unreferenced base controllers per phase slot (keeping at least 1 timing anchor per slot)
    # so signals.json stays lean like stock west_coast_usa while preserving exact sequence durations.
    used_cids = {int(inst["controllerId"]) for inst in veh_native_instances} | {
        int(inst["controllerId"]) for inst in ped_native_instances
    }
    kept_cids: set[int] = set(used_cids)
    for seq in native_sequences:
        for ph in seq["phases"]:
            cids = [int(c) for c in ph["controllerIds"]]
            active = [c for c in cids if c in used_cids]
            if active:
                ph["controllerIds"] = active
                kept_cids.update(active)
            elif cids:
                ph["controllerIds"] = [cids[0]]
                kept_cids.add(cids[0])
    native_controllers = [c for c in native_controllers if int(c["id"]) in kept_cids]

    native_signals_doc = {
        "controllers": native_controllers,
        "sequences": native_sequences,
        "instances": veh_native_instances + ped_native_instances,
    }
    verify_native_signals_export(native_signals_doc, filtered_signals, models)
    (base_dir / "signals.json").write_text(json.dumps(native_signals_doc, indent=2), encoding="utf-8")

    # Phase 6 AI / Navgraph traffic_interface.json
    intersections_doc = []
    for m in models:
        intersections_doc.append(
            {
                "junctionId": m.junction_id,
                "nodeId": m.node_id,
                "kind": m.kind,
                "xy": [round(m.xy[0], 3), round(m.xy[1], 3)],
                "signalized": m.signalized,
                "priorityConfidence": m.priority_confidence.value,
                "priorityHierarchy": list(m.priority_hierarchy),
                "approaches": [
                    {
                        "segmentId": a.segment_id,
                        "control": a.control,
                        "confidence": a.confidence.value,
                        "lanesIn": a.lanes_in,
                        "lanesOut": a.lanes_out,
                        "mountStyle": a.mount_style,
                        "stopLineXY": list(a.stop_line.xy) if a.stop_line is not None else None,
                        "stopLineGost": a.stop_line.gost_code if a.stop_line is not None else None,
                        "aiStopXY": list(a.ai_stop_xy) if a.ai_stop_xy is not None else None,
                        "aiStopClearanceM": a.ai_stop_clearance_m,
                        "turnPockets": [
                            {
                                "pocketId": pk.pocket_id,
                                "laneIndex": pk.lane_index,
                                "turnKind": pk.turn_kind,
                                "lengthM": pk.length_m,
                                "confidence": pk.confidence.value,
                            }
                            for pk in a.turn_pockets
                        ],
                    }
                    for a in m.approaches
                ],
                "maneuvers": [
                    {
                        "maneuverId": mn.maneuver_id,
                        "fromSegmentId": mn.from_segment_id,
                        "toSegmentId": mn.to_segment_id,
                        "turnKind": mn.turn_kind,
                        "allowed": mn.allowed,
                        "fromLanes": list(mn.from_lanes),
                        "toLanes": list(mn.to_lanes),
                        "signalGroupId": mn.signal_group_id,
                    }
                    for mn in m.maneuvers
                ],
                "conflictMatrix": {k: list(v) for k, v in m.conflict_matrix.items()},
            }
        )

    interface_path = signals_dir / "traffic_interface.json"
    interface_doc = {
        "schema": "rusng.traffic_interface.v1",
        "levelId": level_id,
        "engineLimitations": {
            "beamngVersion": "0.40",
            "useCurrentLane": "unused in core_trafficSignals (getBestRoad snaps to single centerline)",
            "decalRoadNavgraph": "cannot represent parallel same-pair edges or turn:lanes without Phase 6 map.reset()",
            "aiPlannerStopClearanceM": DEFAULT_PLANNER_STOP_CLEARANCE_M,
        },
        "unsupportedSchemes": unsupported_schemes,
        "controllers": [
            {
                "controllerId": c.controller_id,
                "junctionId": c.junction_id,
                "cycleS": c.cycle_s,
                "verifiedConflictFree": c.verified_conflict_free,
                "phases": [
                    {
                        "phaseIndex": ph.phase_index,
                        "name": ph.name,
                        "isPedestrianOnly": ph.is_pedestrian_only,
                        "maneuverIds": list(ph.maneuver_ids),
                        "pedestrianCrossingIds": list(ph.pedestrian_crossing_ids),
                        "activeArrows": list(ph.active_arrows),
                        "hideBeforeRevealChannels": list(ph.hide_before_reveal_channels),
                        "timingsS": {
                            "redYellow": ph.red_yellow_s,
                            "green": ph.green_s,
                            "greenBlink": ph.green_blink_s,
                            "greenBlinkHalfPeriod": ph.green_blink_half_period_s,
                            "yellow": ph.yellow_s,
                            "allRed": ph.all_red_s,
                        },
                    }
                    for ph in c.phases
                ],
            }
            for c in controllers
        ],
        "intersections": intersections_doc,
    }
    interface_path.write_text(json.dumps(interface_doc, indent=2), encoding="utf-8")
    return traffic_signals_path, interface_path


# --------------------------------------------------------------------------- #
# P7 Urban Infrastructure Interface Serializer
# --------------------------------------------------------------------------- #


def _pts_to_list(arr: np.ndarray | Sequence[tuple[float, float]]) -> list[list[float]]:
    if isinstance(arr, np.ndarray):
        return [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in arr]
    return [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in arr]


def _serialize_reservation(res: SpatialReservation) -> dict[str, Any]:
    return {
        "reservationId": res.reservation_id,
        "kind": res.kind,
        "x": round(res.x, 3),
        "y": round(res.y, 3),
        "radiusM": round(res.radius_m, 3),
        "bbox": [round(v, 3) for v in res.bbox],
        "layer": res.layer,
        "ownerId": res.owner_id,
        "polygonXY": _pts_to_list(res.polygon_xy) if res.polygon_xy else [],
        "segmentXY": (
            [
                [round(res.segment_xy[0][0], 3), round(res.segment_xy[0][1], 3)],
                [round(res.segment_xy[1][0], 3), round(res.segment_xy[1][1], 3)],
            ]
            if res.segment_xy is not None
            else None
        ),
    }


def serialize_urban_interface(
    network_or_urban: RoadNetworkIR | UrbanExportIR,
    *,
    intersection_models: Sequence[IntersectionModelIR] = (),
    signal_report: SignalPlacementReport | None = None,
) -> dict[str, Any]:
    """Convert :class:`UrbanExportIR` (or :class:`RoadNetworkIR`) into a JSON-ready P7 dict."""
    if isinstance(network_or_urban, RoadNetworkIR):
        urban = network_or_urban.urban
        network: RoadNetworkIR | None = network_or_urban
    else:
        urban = network_or_urban
        network = None

    counts_by_kind: dict[str, int] = {}
    for res in urban.reservation_index.reservations:
        counts_by_kind[res.kind] = counts_by_kind.get(res.kind, 0) + 1

    doc: dict[str, Any] = {
        "schema": "rusng.urban_interface.v1",
        "carriagewayEdges": [
            {
                "segmentId": e.segment_id,
                "side": e.side,
                "pointsXY": _pts_to_list(e.points_xy),
                "curbOffsetM": round(e.curb_offset_m, 3),
                "hasCurb": e.has_curb,
                "bridge": e.bridge,
                "inSettlement": e.in_settlement,
                "curbKind": e.curb_kind,
            }
            for e in urban.carriageway_edges
        ],
        "crosswalkPolys": [_pts_to_list(poly) for poly in urban.crosswalk_polys],
        "junctionPolys": [_pts_to_list(poly) for poly in urban.junction_polys],
        "islandPolys": [_pts_to_list(poly) for poly in urban.island_polys],
        "sidewalkCorridors": [
            {
                "corridorId": sw.corridor_id,
                "segmentId": sw.segment_id,
                "side": sw.side,
                "centerlineXY": _pts_to_list(sw.centerline_xy),
                "widthM": round(sw.width_m, 3),
                "offsetFromEdgeM": round(sw.offset_from_edge_m, 3),
            }
            for sw in urban.sidewalk_corridors
        ],
        "drivewayAnchors": [
            {
                "anchorId": da.anchor_id,
                "segmentId": da.segment_id,
                "xy": [round(da.xy[0], 3), round(da.xy[1], 3)],
                "tangentXY": [round(da.tangent_xy[0], 5), round(da.tangent_xy[1], 5)],
                "widthM": round(da.width_m, 3),
                "kind": da.kind,
                "curbCutWidthM": round(da.curb_cut_width_m, 3),
            }
            for da in urban.driveway_anchors
        ],
        "busBayAnchors": [
            {
                "bayId": bb.bay_id,
                "stopId": bb.stop_id,
                "segmentId": bb.segment_id,
                "xy": [round(bb.xy[0], 3), round(bb.xy[1], 3)],
                "tangentXY": [round(bb.tangent_xy[0], 5), round(bb.tangent_xy[1], 5)],
                "side": bb.side,
                "bayLengthM": round(bb.bay_length_m, 3),
                "bayDepthM": round(bb.bay_depth_m, 3),
            }
            for bb in urban.bus_bay_anchors
        ],
        "reservationSummary": counts_by_kind,
        "reservedSlots": [_serialize_reservation(r) for r in urban.reservation_index.reservations],
    }

    if network is not None:
        doc["crosswalks"] = [
            {
                "crossingId": cw.crossing_id,
                "segmentId": cw.segment_id,
                "sM": round(cw.s_m, 3),
                "xy": [round(cw.xy[0], 3), round(cw.xy[1], 3)],
                "headingXY": [round(cw.heading_xy[0], 5), round(cw.heading_xy[1], 5)],
                "widthM": round(cw.width_m, 3),
                "curbCutWidthM": round(cw.curb_cut_width_m, 3),
                "gostCode": cw.gost_code,
                "hasSignals": cw.has_signals,
                "polygonXY": _pts_to_list(cw.polygon_xy),
            }
            for cw in network.crosswalks
        ]

    if intersection_models:
        doc["intersectionControls"] = [
            {
                "junctionId": m.junction_id,
                "nodeId": m.node_id,
                "kind": m.kind,
                "signalized": m.signalized,
                "priorityConfidence": m.priority_confidence.value,
                "priorityHierarchy": list(m.priority_hierarchy),
                "islandPolys": [_pts_to_list(isl.polygon_xy) for isl in m.islands],
            }
            for m in intersection_models
        ]

    if signal_report is not None:
        doc["placedSignalIds"] = [s.signal_id for s in signal_report.placed_signals]

    return doc


def export_urban_interface(
    network_or_urban: RoadNetworkIR | UrbanExportIR,
    output_path: str | Path,
    *,
    intersection_models: Sequence[IntersectionModelIR] = (),
    signal_report: SignalPlacementReport | None = None,
) -> Path:
    """Serialize P7 :class:`UrbanExportIR` to ``urban_interface.json`` and return its path."""
    target = Path(output_path)
    if target.suffix.lower() != ".json":
        target = target / "urban_interface.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_urban_interface(
        network_or_urban,
        intersection_models=intersection_models,
        signal_report=signal_report,
    )
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def infer_approach_turn_arrows(
    junction: JunctionIR,
    approach: JunctionApproachIR,
    lanes_in: int | None = None,
) -> list[tuple[str, ...]]:
    """Infer coherent GOST ``1.18`` per-lane turn arrows from junction approach angles.

    Used on multi-lane ``avenue`` / ``arterial`` approaches where OSM lacks
    explicit ``turn:lanes`` tags. Returned list is ordered from leftmost lane
    (index ``0``, facing travel) to rightmost lane (index ``n - 1``).
    """
    n_lanes = max(1, int(lanes_in if lanes_in is not None else approach.lanes_in))
    # Incoming travel direction towards junction center is -approach.dir_xy
    in_dx, in_dy = -float(approach.dir_xy[0]), -float(approach.dir_xy[1])
    in_len = math.hypot(in_dx, in_dy) or 1.0
    in_dx, in_dy = in_dx / in_len, in_dy / in_len

    has_left = False
    has_through = False
    has_right = False
    for other in junction.approaches:
        if other.segment_id == approach.segment_id:
            continue
        if other.lanes_out <= 0:
            continue
        ox, oy = float(other.dir_xy[0]), float(other.dir_xy[1])
        olen = math.hypot(ox, oy) or 1.0
        ox, oy = ox / olen, oy / olen
        dot = max(-1.0, min(1.0, in_dx * ox + in_dy * oy))
        cross = in_dx * oy - in_dy * ox  # > 0 means left turn in standard XY
        ang_deg = math.degrees(math.atan2(cross, dot))
        if -35.0 <= ang_deg <= 35.0:
            has_through = True
        elif 35.0 < ang_deg <= 145.0:
            has_left = True
        elif -145.0 <= ang_deg < -35.0:
            has_right = True

    if n_lanes == 1:
        toks: list[str] = []
        if has_left:
            toks.append("left")
        if has_through or not (has_left or has_right):
            toks.append("through")
        if has_right:
            toks.append("right")
        return [tuple(toks)]

    out: list[tuple[str, ...]] = [("through",)] * n_lanes
    # Leftmost lane (index 0)
    if has_left:
        if has_through and n_lanes == 2:
            out[0] = ("through", "left")
        elif has_through and n_lanes >= 3:
            out[0] = ("left",)
        else:
            out[0] = ("left",)
    # Rightmost lane (index n_lanes - 1)
    if has_right:
        out[-1] = ("through", "right") if has_through else ("right",)
    elif not has_through and has_left:
        out[-1] = ("left",)
    return out


def infer_junction_priority_signs(junction: JunctionIR) -> dict[str, str]:
    """Infer Russian ``2.1`` (Main Road) / ``2.4`` (Yield) priority signs on unsignalized junctions.

    Returns ``{segment_id: gost_code}`` for junctions with ``>= 3`` approaches
    that are not signalized. Higher ``priority_rank`` approaches receive ``2.1``;
    lower-priority intersecting approaches receive ``2.4``.
    """
    if junction.signalized or len(junction.approaches) < 3:
        return {}
    ranks = [int(a.priority_rank) for a in junction.approaches]
    max_rank = max(ranks)
    min_rank = min(ranks)
    if max_rank == min_rank:
        return {}
    out: dict[str, str] = {}
    for app in junction.approaches:
        if app.lanes_in <= 0:
            continue
        out[app.segment_id] = "2.1" if int(app.priority_rank) == max_rank else "2.4"
    return out
