"""Engine-agnostic Russian road network & traffic semantics Intermediate Representation (IR).

This module bridges raw OpenStreetMap extracts (``OsmData``) / projected road
centerlines (``Road``) and downstream procedural generators:

- Road markings (GOST R 51256-2018 / GOST R 52289-2019 lines, overtaking zones,
  crosswalks, stop/yield lines, islands)
- Roadside signage, traffic lights, bus stops, and level crossings
- Junction topology, lane connectivity, turn restrictions, and conflict pairs
- P7 ``urban/`` infrastructure interface & 2D spatial reservation index

Design invariants
-----------------
1. **Strict provenance on every rule:** Every inferred or explicit attribute
   carries :class:`RuleProvenance` with :class:`ConfidenceLevel`
   (``EXPLICIT``, ``INFERRED``, ``MANUAL_OVERRIDE``). Inferred heuristics are
   never mislabeled as real OSM tags.
2. **Non-naive GOST markings:** Overtaking bans (``1.1`` / ``1.3`` / ``1.6`` /
   ``1.11``) are computed from explicit tags, lane count, junction/crosswalk/rail
   approaches, bridges, and horizontal/vertical sight geometry — never blind
   solid lines on every gentle bend. Unpaved tracks and courtyard driveways have
   markings suppressed.
3. **Engine-agnostic:** Pure Python + NumPy + Shapely; zero BeamNG JSON or
   Torque3D dependencies.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from numpy.typing import NDArray
from shapely import MultiPolygon, Point, Polygon, STRtree
from shapely.ops import polygonize
from shapely.validation import make_valid

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ivanovo2beam.config import RoadClassSpec, RoadSettings
    from ivanovo2beam.gis.projection import RegionProjection
    from ivanovo2beam.osm.types import OsmData, OsmRelation, OsmWay
    from ivanovo2beam.roads.network import Road
    from ivanovo2beam.roads.railways import Railway

__all__ = [
    "BusBayAnchorIR",
    "BusStopIR",
    "CarriagewayEdgeIR",
    "ConfidenceLevel",
    "ConflictPairIR",
    "ControlType",
    "DrivewayAnchorIR",
    "IslandIR",
    "JunctionApproachIR",
    "JunctionIR",
    "JunctionKind",
    "LaneDirection",
    "LaneSpec",
    "LevelCrossingIR",
    "ManeuverIR",
    "ManualRuleOverride",
    "MarkingZone",
    "OvertakingZone",
    "PedestrianCrossingIR",
    "ReservationKind",
    "RoadNetworkIR",
    "RoadRole",
    "RoadSegmentIR",
    "RuleOverrideSet",
    "RuleProvenance",
    "SettlementZoneIR",
    "SidewalkCorridorIR",
    "SignalGroupIR",
    "SpatialReservation",
    "SpatialReservationIndex",
    "StopLineIR",
    "TrafficRuleIR",
    "TurnRestrictionIR",
    "UrbanExportIR",
    "UrbanInfrastructureInterface",
    "build_road_network_ir",
    "classify_street_archetype",
    "compute_incoming_stop_line_geometry",
    "load_rule_overrides",
    "parse_rule_overrides",
]

# --------------------------------------------------------------------------- #
# Constants & Tag Tables
# --------------------------------------------------------------------------- #

_TRUTHY = frozenset({"1", "true", "yes"})
_FALSY = frozenset({"0", "false", "no"})
_INT_RE = re.compile(r"-?\d+")
_FLOAT_RE = re.compile(r"-?\d+(?:[.,]\d+)?")

_UNPAVED_SURFACES = frozenset(
    {
        "compacted",
        "dirt",
        "earth",
        "fine_gravel",
        "grass",
        "gravel",
        "ground",
        "mud",
        "pebblestone",
        "sand",
        "unpaved",
        "woodchips",
    }
)
_PAVED_SURFACES = frozenset(
    {
        "asphalt",
        "cobblestone",
        "concrete",
        "concrete:lanes",
        "concrete:plates",
        "paved",
        "paving_stones",
        "sett",
    }
)
_COURTYARD_SERVICES = frozenset({"alley", "driveway", "parking_aisle"})
_SETTLEMENT_PLACE_KINDS = frozenset({"city", "town", "village", "hamlet"})
_SHUYA_ROUTE = "24К-260"
_FORMER_SHUYA_REFS = frozenset({"Р152", "Р-152", "P152", "P-152"})

_DEFAULT_PRIORITY_BY_HIGHWAY: dict[str, int] = {
    "motorway": 100,
    "motorway_link": 95,
    "trunk": 90,
    "trunk_link": 85,
    "primary": 80,
    "primary_link": 75,
    "secondary": 70,
    "secondary_link": 65,
    "tertiary": 60,
    "tertiary_link": 55,
    "unclassified": 50,
    "residential": 45,
    "living_street": 40,
    "service": 30,
    "track": 20,
    "path": 10,
    "footway": 5,
    "cycleway": 5,
    "pedestrian": 5,
    "steps": 1,
}

_DEFAULT_WIDTH_BY_HIGHWAY: dict[str, float] = {
    "motorway": 15.0,
    "motorway_link": 7.5,
    "trunk": 14.0,
    "trunk_link": 7.5,
    "primary": 10.0,
    "primary_link": 6.5,
    "secondary": 9.0,
    "secondary_link": 6.0,
    "tertiary": 8.0,
    "tertiary_link": 6.0,
    "unclassified": 6.5,
    "residential": 6.0,
    "living_street": 5.5,
    "service": 4.5,
    "track": 3.5,
    "path": 2.0,
    "footway": 2.0,
    "cycleway": 2.0,
    "pedestrian": 3.0,
    "steps": 1.5,
}

_DEFAULT_SURFACE_BY_HIGHWAY: dict[str, str] = {
    "track": "gravel",
    "path": "ground",
    "footway": "concrete",
    "pedestrian": "concrete",
    "steps": "concrete",
}

_HIGHWAY_LANE_WIDTH_M = 3.75
_URBAN_LANE_WIDTH_M = 3.50
_MINOR_LANE_WIDTH_M = 3.25

_ALLOWED_TURN_TOKENS = frozenset(
    {
        "left",
        "merge_to_left",
        "merge_to_right",
        "none",
        "reverse",
        "right",
        "sharp_left",
        "sharp_right",
        "slight_left",
        "slight_right",
        "through",
    }
)


# --------------------------------------------------------------------------- #
# Enums & Provenance
# --------------------------------------------------------------------------- #


class ConfidenceLevel(str, Enum):
    """Confidence classification for every road-semantic rule or attribute."""

    EXPLICIT = "explicit"
    INFERRED = "inferred"
    MANUAL_OVERRIDE = "manual_override"


class RoadRole(str, Enum):
    """Functional classification of a road segment."""

    HIGHWAY = "highway"
    ARTERIAL = "arterial"
    COLLECTOR = "collector"
    URBAN_STREET = "urban_street"
    RESIDENTIAL = "residential"
    SERVICE_DRIVEWAY = "service_driveway"
    UNPAVED = "unpaved"
    RAMP = "ramp"


def classify_street_archetype(segment: RoadSegmentIR | Any) -> str:
    """Classify a road segment into a RusNG streetscape archetype.

    Returns one of ``"avenue"``, ``"arterial"``, ``"collector"``,
    ``"residential"``, or ``"highway"``.
    """
    hw = str(getattr(segment, "highway", "") or "").lower()
    role = str(getattr(segment, "role", "") or "").lower()
    in_settlement = bool(getattr(segment, "in_settlement", False))
    total_lanes = int(getattr(segment, "total_lanes", 2) or 2)
    width_m = float(getattr(segment, "width_m", 0.0) or 0.0)

    if hw in {"motorway", "motorway_link"}:
        return "highway"
    if hw in {"trunk", "trunk_link"} and not in_settlement:
        return "highway"
    if in_settlement and hw in {"primary", "secondary", "trunk"} and (total_lanes >= 4 or width_m >= 12.0):
        return "avenue"
    if hw in {"primary", "primary_link", "secondary", "secondary_link", "trunk", "trunk_link"} or role in {
        RoadRole.ARTERIAL.value,
        RoadRole.HIGHWAY.value,
    }:
        return "arterial"
    if hw in {"tertiary", "tertiary_link"} or role == RoadRole.COLLECTOR.value:
        return "collector"
    return "residential"


class LaneDirection(str, Enum):
    """Traffic direction of an individual lane relative to segment orientation."""

    FORWARD = "forward"
    BACKWARD = "backward"
    BIDIRECTIONAL = "bidirectional"


class JunctionKind(str, Enum):
    """Topological classification of a junction node."""

    T_JUNCTION = "t_junction"
    FOUR_WAY = "four_way"
    MULTILANE = "multilane"
    ONEWAY_SPLIT_MERGE = "oneway_split_merge"
    ROUNDABOUT = "roundabout"
    RAIL_CROSSING = "rail_crossing"
    SIMPLE = "simple"


class ControlType(str, Enum):
    """Right-of-way control at a junction approach."""

    MAIN = "main"
    YIELD = "yield"
    STOP = "stop"
    SIGNAL = "signal"


class ReservationKind(str, Enum):
    """Object category stored in :class:`SpatialReservationIndex`."""

    CARRIAGEWAY = "carriageway"
    BRIDGE = "bridge"
    GUARDRAIL = "guardrail"
    BUILDING = "building"
    FENCE = "fence"
    POLE = "pole"
    SIGN = "sign"
    SIGNAL = "signal"
    GANTRY = "gantry"
    BUS_STOP = "bus_stop"
    CROSSWALK = "crosswalk"
    ISLAND = "island"
    RAIL_CROSSING = "rail_crossing"
    SIDEWALK = "sidewalk"
    DRIVEWAY = "driveway"


@dataclass(frozen=True, slots=True)
class RuleProvenance:
    """Audit trail explaining where a semantic attribute or rule originated.

    Attributes:
        source: Short machine-readable source key (e.g. ``"osm_tag"``,
            ``"osm_relation"``, ``"pdd_rf"``, ``"gost_r_52289"``,
            ``"settlement_polygon"``, ``"geometry_sight"``, ``"manual_override"``).
        confidence: Whether the value was explicitly tagged in OSM, inferred by
            Russian PDD/GOST heuristics, or overridden manually.
        reason: Human-readable explanation of the rule decision.
        osm_id: Optional OSM node, way, or relation identifier.
        raw_tags: Relevant raw OSM tag subset when applicable.
    """

    source: str
    confidence: ConfidenceLevel
    reason: str
    osm_id: int | None = None
    raw_tags: dict[str, str] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Manual Rule Overrides (YAML / JSON)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ManualRuleOverride:
    """Explicit override payload for a way, segment, node, or junction."""

    target_id: str
    speed_limit_kph: float | None = None
    lanes_forward: int | None = None
    lanes_backward: int | None = None
    oneway: bool | None = None
    role: str | None = None
    width_m: float | None = None
    suppress_markings: bool | None = None
    overtaking_zones: tuple[dict[str, Any], ...] = ()
    marking_zones: tuple[dict[str, Any], ...] = ()
    junction_control: str | None = None
    signalized: bool | None = None
    priority_rank: int | None = None
    reason: str = "manual override"


@dataclass(frozen=True, slots=True)
class RuleOverrideSet:
    """Collection of manual overrides keyed by OSM way/node or IR segment/junction id."""

    by_way_id: dict[int, ManualRuleOverride] = field(default_factory=dict)
    by_node_id: dict[int, ManualRuleOverride] = field(default_factory=dict)
    by_segment_id: dict[str, ManualRuleOverride] = field(default_factory=dict)
    by_junction_id: dict[str, ManualRuleOverride] = field(default_factory=dict)

    def for_segment(self, segment_id: str, osm_way_id: int) -> ManualRuleOverride | None:
        """Return segment-specific override first, else OSM way-level override."""
        return self.by_segment_id.get(segment_id) or self.by_way_id.get(osm_way_id)

    def for_junction(self, junction_id: str, node_id: int) -> ManualRuleOverride | None:
        """Return junction-specific override first, else OSM node-level override."""
        return self.by_junction_id.get(junction_id) or self.by_node_id.get(node_id)


def _coerce_override(target_id: str, raw: Mapping[str, Any]) -> ManualRuleOverride:
    return ManualRuleOverride(
        target_id=target_id,
        speed_limit_kph=(None if raw.get("speed_limit_kph") is None else float(raw["speed_limit_kph"])),
        lanes_forward=(None if raw.get("lanes_forward") is None else int(raw["lanes_forward"])),
        lanes_backward=(None if raw.get("lanes_backward") is None else int(raw["lanes_backward"])),
        oneway=(None if raw.get("oneway") is None else bool(raw["oneway"])),
        role=(None if raw.get("role") is None else str(raw["role"])),
        width_m=(None if raw.get("width_m") is None else float(raw["width_m"])),
        suppress_markings=(None if raw.get("suppress_markings") is None else bool(raw["suppress_markings"])),
        overtaking_zones=tuple(dict(z) for z in (raw.get("overtaking_zones") or ())),
        marking_zones=tuple(dict(z) for z in (raw.get("marking_zones") or ())),
        junction_control=(None if raw.get("junction_control") is None else str(raw["junction_control"])),
        signalized=(None if raw.get("signalized") is None else bool(raw["signalized"])),
        priority_rank=(None if raw.get("priority_rank") is None else int(raw["priority_rank"])),
        reason=str(raw.get("reason", "manual override")),
    )


def parse_rule_overrides(data: Mapping[str, Any] | None) -> RuleOverrideSet:
    """Parse a mapping loaded from YAML/JSON into a :class:`RuleOverrideSet`.

    Supported top-level sections: ``ways`` (or ``osm_ways``), ``nodes`` (or
    ``osm_nodes``), ``segments``, ``junctions``.
    Also accepts flat entries prefixed with ``way:``, ``node:``, ``way``+digits,
    or ``junc_`` for convenience.
    """
    if not data:
        return RuleOverrideSet()

    by_way: dict[int, ManualRuleOverride] = {}
    by_node: dict[int, ManualRuleOverride] = {}
    by_seg: dict[str, ManualRuleOverride] = {}
    by_junc: dict[str, ManualRuleOverride] = {}

    for key in ("ways", "osm_ways"):
        section = data.get(key)
        if isinstance(section, Mapping):
            for k, v in section.items():
                if isinstance(v, Mapping):
                    wid = int(str(k).removeprefix("way:").removeprefix("way"))
                    by_way[wid] = _coerce_override(f"way{wid}", v)

    for key in ("nodes", "osm_nodes"):
        section = data.get(key)
        if isinstance(section, Mapping):
            for k, v in section.items():
                if isinstance(v, Mapping):
                    nid = int(str(k).removeprefix("node:").removeprefix("node"))
                    by_node[nid] = _coerce_override(f"node{nid}", v)

    for key in ("segments", "edges"):
        section = data.get(key)
        if isinstance(section, Mapping):
            for k, v in section.items():
                if isinstance(v, Mapping):
                    by_seg[str(k)] = _coerce_override(str(k), v)

    section = data.get("junctions")
    if isinstance(section, Mapping):
        for k, v in section.items():
            if isinstance(v, Mapping):
                by_junc[str(k)] = _coerce_override(str(k), v)

    for k, v in data.items():
        if k in {"ways", "osm_ways", "nodes", "osm_nodes", "segments", "edges", "junctions"}:
            continue
        if not isinstance(v, Mapping):
            continue
        ks = str(k)
        if ks.startswith("way:"):
            wid = int(ks[4:])
            by_way[wid] = _coerce_override(f"way{wid}", v)
        elif ks.startswith("node:"):
            nid = int(ks[5:])
            by_node[nid] = _coerce_override(f"node{nid}", v)
        elif ks.isdigit():
            wid = int(ks)
            by_way[wid] = _coerce_override(f"way{wid}", v)
        elif ks.startswith("junc"):
            by_junc[ks] = _coerce_override(ks, v)
        else:
            by_seg[ks] = _coerce_override(ks, v)

    return RuleOverrideSet(
        by_way_id=by_way,
        by_node_id=by_node,
        by_segment_id=by_seg,
        by_junction_id=by_junc,
    )


def load_rule_overrides(path: str | Path) -> RuleOverrideSet:
    """Load manual traffic-rule overrides from a YAML or JSON file."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        raw = yaml.safe_load(text)
    if raw is None:
        return RuleOverrideSet()
    if not isinstance(raw, Mapping):
        raise ValueError(f"{file_path}: top-level override document must be a mapping")
    return parse_rule_overrides(raw)


# --------------------------------------------------------------------------- #
# Segment, Lane & Marking IR
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class LaneSpec:
    """Specification of a single traffic lane along a :class:`RoadSegmentIR`.

    Attributes:
        index: 0-based global lane index from left to right when facing the
            segment's forward orientation.
        direction_index: 0-based lane index from left to right when facing this
            lane's own direction of travel.
        direction: ``"forward"``, ``"backward"``, or ``"bidirectional"``.
        turn_allowances: Permitted movement tokens (e.g. ``("left", "through")``).
        speed_limit_kph: Effective speed limit on this lane in km/h.
        width_m: Lane width in metres.
        can_change_left: Whether lane changes to the left (facing travel) are allowed.
        can_change_right: Whether lane changes to the right (facing travel) are allowed.
        provenance: Provenance for lane count/geometry.
        turn_provenance: Separate provenance for ``turn_allowances``.
        change_provenance: Separate provenance for ``can_change_left``/``right``.
        is_bus_lane: Whether dedicated PSV/bus lane (GOST ``1.23.1`` / sign ``5.14``).
    """

    index: int
    direction_index: int
    direction: str
    turn_allowances: tuple[str, ...]
    speed_limit_kph: float
    width_m: float
    can_change_left: bool
    can_change_right: bool
    provenance: RuleProvenance
    turn_provenance: RuleProvenance | None = None
    change_provenance: RuleProvenance | None = None
    is_bus_lane: bool = False


@dataclass(frozen=True, slots=True)
class OvertakingZone:
    """Arc-length span ``[s0_m, s1_m]`` governing overtaking & centerline rules.

    Attributes:
        s0_m: Start arc-length along segment in metres.
        s1_m: End arc-length along segment in metres.
        allow_forward: Whether forward-travel overtaking across center is allowed.
        allow_backward: Whether backward-travel overtaking across center is allowed.
        center_marking: GOST code (``"1.1"``, ``"1.3"``, ``"1.5"``, ``"1.6"``,
            ``"1.11"``, ``"none"``).
        reason: Rule reason (e.g. ``"clear_sight"``, ``"junction_approach"``,
            ``"curve_sight_restricted"``, ``"crest_sight_restricted"``,
            ``"unpaved_suppressed"``).
        min_sight_distance_m: Estimated minimum sight distance on this span.
        min_curve_radius_m: Minimum horizontal curve radius on this span.
        provenance: Rule provenance.
    """

    s0_m: float
    s1_m: float
    allow_forward: bool
    allow_backward: bool
    center_marking: str
    reason: str
    min_sight_distance_m: float | None = None
    min_curve_radius_m: float | None = None
    provenance: RuleProvenance = field(
        default_factory=lambda: RuleProvenance("gost_r_52289", ConfidenceLevel.INFERRED, "default")
    )


@dataclass(frozen=True, slots=True)
class MarkingZone:
    """Arc-length span ``[s0_m, s1_m]`` for a longitudinal GOST road marking line.

    Attributes:
        s0_m: Start arc-length in metres.
        s1_m: End arc-length in metres.
        gost_code: GOST R 51256-2018 code (``"1.1"``, ``"1.2"``, ``"1.3"``,
            ``"1.5"``, ``"1.6"``, ``"1.11"``, ``"1.23.1"``, ``"none"``).
        placement: ``"center"``, ``"lane_divider"``, ``"left_edge"``, ``"right_edge"``,
            or ``"lane_symbol"``.
        lane_boundary_index: Optional lane divider index (between lane ``k`` and ``k+1``).
        solid_side: For ``1.11`` or directional lines, which travel direction faces
            the solid bar: ``"none"``, ``"both"``, ``"forward"``, or ``"backward"``.
        provenance: Rule provenance.
    """

    s0_m: float
    s1_m: float
    gost_code: str
    placement: str
    lane_boundary_index: int | None = None
    solid_side: str = "none"
    provenance: RuleProvenance = field(
        default_factory=lambda: RuleProvenance("gost_r_51256", ConfidenceLevel.INFERRED, "default")
    )


@dataclass(frozen=True, slots=True)
class RoadSegmentIR:
    """Engine-agnostic semantic representation of one directed/undirected road edge."""

    segment_id: str
    osm_way_id: int
    start_node_id: int
    end_node_id: int
    node_ids: tuple[int, ...]
    points_xy: NDArray[np.float64]
    points_z: NDArray[np.float64] | None
    length_m: float
    highway: str
    role: str
    surface: str
    paved: bool
    drivable: bool
    bridge: bool
    tunnel: bool
    layer: int
    oneway: bool
    roundabout: bool
    divided: bool
    width_m: float
    lanes_forward: int
    lanes_backward: int
    lanes: tuple[LaneSpec, ...]
    speed_limit_kph: float
    overtaking_zones: tuple[OvertakingZone, ...]
    marking_zones: tuple[MarkingZone, ...]
    in_settlement: bool
    settlement_name: str
    settlement_kind: str
    road_ref: str
    street_name: str
    priority_rank: int
    access: str = ""
    service: str = ""
    markings_suppressed: bool = False
    lit: bool | None = None
    trolley_wire: bool = False
    trolleybus_routes: tuple[str, ...] = ()
    oneway_reversed: bool = False
    provenance: dict[str, RuleProvenance] = field(default_factory=dict)

    @property
    def half_width_m(self) -> float:
        return self.width_m * 0.5

    @property
    def total_lanes(self) -> int:
        return max(1, len(self.lanes))


# --------------------------------------------------------------------------- #
# Junction, Maneuver & Restriction IR
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class JunctionApproachIR:
    """One road arm incident to a :class:`JunctionIR`.

    ``bearing_deg`` is azimuth in ``[0, 360)`` clockwise from North (``+Y``)
    pointing *away* from the junction along the arm (same direction as ``dir_xy``).
    """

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
    stop_line_offset_m: float | None = None
    provenance: RuleProvenance = field(
        default_factory=lambda: RuleProvenance("topology", ConfidenceLevel.INFERRED, "approach")
    )


@dataclass(frozen=True, slots=True)
class TurnRestrictionIR:
    """Parsed OSM ``type=restriction`` relation bound to graph segments."""

    restriction_id: str
    osm_relation_id: int
    restriction_type: str
    is_only: bool
    from_segment_id: str
    from_way_id: int
    via_node_id: int | None
    via_way_ids: tuple[int, ...]
    to_segment_id: str
    to_way_id: int
    except_modes: tuple[str, ...] = ()
    provenance: RuleProvenance = field(
        default_factory=lambda: RuleProvenance("osm_relation", ConfidenceLevel.EXPLICIT, "turn restriction")
    )


@dataclass(frozen=True, slots=True)
class ManeuverIR:
    """A directed movement from an incoming approach to an outgoing approach."""

    maneuver_id: str
    from_segment_id: str
    to_segment_id: str
    turn_kind: str
    turn_angle_deg: float
    allowed: bool
    from_lanes: tuple[int, ...]
    to_lanes: tuple[int, ...]
    signal_group_id: str | None = None
    provenance: RuleProvenance = field(
        default_factory=lambda: RuleProvenance("topology", ConfidenceLevel.INFERRED, "maneuver")
    )


@dataclass(frozen=True, slots=True)
class ConflictPairIR:
    """Pair of allowed junction maneuvers whose paths conflict."""

    maneuver_a_id: str
    maneuver_b_id: str
    conflict_kind: str
    conflict_xy: tuple[float, float]


@dataclass(frozen=True, slots=True)
class StopLineIR:
    """GOST ``1.12`` stop line or ``1.13`` yield line placed on a junction approach."""

    stop_line_id: str
    segment_id: str
    xy: tuple[float, float]
    heading_xy: tuple[float, float]
    width_m: float
    gost_code: str
    offset_from_junction_m: float
    provenance: RuleProvenance


@dataclass(frozen=True, slots=True)
class IslandIR:
    """Channelizing, splitter, or roundabout central island geometry."""

    island_id: str
    polygon_xy: tuple[tuple[float, float], ...]
    kind: str
    gost_code: str
    provenance: RuleProvenance


@dataclass(frozen=True, slots=True)
class SignalGroupIR:
    """Traffic signal phase group at a signalized junction (GOST R 52289 T.1 / P.1)."""

    group_id: str
    junction_id: str
    phase_index: int
    approach_segment_ids: tuple[str, ...]
    maneuver_ids: tuple[str, ...]
    green_s: float
    yellow_s: float
    red_s: float
    has_pedestrian_phase: bool = False
    green_blink_s: float = 3.0
    red_yellow_s: float = 2.0
    all_red_s: float = 1.0
    signal_type: str = "T.1"
    extra_arrows: tuple[str, ...] = ()
    pedestrian_crossing_ids: tuple[str, ...] = ()
    provenance: RuleProvenance = field(
        default_factory=lambda: RuleProvenance("gost_r_52289", ConfidenceLevel.INFERRED, "signal timing")
    )


@dataclass(frozen=True, slots=True)
class JunctionIR:
    """Complete semantic representation of an intersection or topological node."""

    junction_id: str
    node_id: int
    xy: tuple[float, float]
    z: float
    kind: str
    approaches: tuple[JunctionApproachIR, ...]
    maneuvers: tuple[ManeuverIR, ...]
    turn_restrictions: tuple[TurnRestrictionIR, ...]
    conflict_pairs: tuple[ConflictPairIR, ...]
    stop_lines: tuple[StopLineIR, ...]
    crosswalks: tuple[str, ...]
    islands: tuple[IslandIR, ...]
    signalized: bool
    signal_groups: tuple[SignalGroupIR, ...]
    polygon_xy: tuple[tuple[float, float], ...] = ()
    provenance: RuleProvenance = field(
        default_factory=lambda: RuleProvenance("topology", ConfidenceLevel.INFERRED, "junction")
    )


# --------------------------------------------------------------------------- #
# Point / Zone / TrafficRule IRs
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class PedestrianCrossingIR:
    """Pedestrian crossing (``1.14.1`` / ``1.14.2``, signs ``5.19.1``/``5.19.2``)."""

    crossing_id: str
    osm_node_id: int | None
    segment_id: str
    s_m: float
    xy: tuple[float, float]
    heading_xy: tuple[float, float]
    width_m: float
    crossing_type: str
    has_zebra: bool
    has_signals: bool
    gost_code: str
    sign_codes: tuple[str, ...]
    polygon_xy: tuple[tuple[float, float], ...]
    provenance: RuleProvenance
    curb_cut_width_m: float = 4.0


@dataclass(frozen=True, slots=True)
class BusStopIR:
    """Public transport bus stop (sign ``5.16``, optional bay & ``1.17.1`` marking)."""

    stop_id: str
    osm_node_id: int | None
    segment_id: str
    s_m: float
    xy: tuple[float, float]
    side: str
    tangent_xy: tuple[float, float]
    name: str
    has_shelter: bool
    has_bay: bool
    sign_code: str
    gost_marking: str
    provenance: RuleProvenance


@dataclass(frozen=True, slots=True)
class LevelCrossingIR:
    """At-grade road/rail crossing (signs ``1.1``–``1.4.6``, ``2.5``)."""

    crossing_id: str
    osm_node_id: int | None
    segment_id: str
    railway_osm_id: int | None
    s_m: float
    xy: tuple[float, float]
    road_heading_xy: tuple[float, float]
    rail_heading_xy: tuple[float, float]
    has_barrier: bool
    has_lights: bool
    has_bell: bool
    track_count: int
    sign_codes: tuple[str, ...]
    provenance: RuleProvenance


@dataclass(frozen=True, slots=True)
class SettlementZoneIR:
    """Named Russian settlement polygon governing urban speed limits (``5.23.1``/``5.25``)."""

    settlement_id: str
    osm_id: int
    name: str
    place_kind: str
    polygon_xy: tuple[tuple[float, float], ...]
    bounds: tuple[float, float, float, float]
    speed_limit_kph: float
    is_white_sign: bool
    provenance: RuleProvenance


@dataclass(frozen=True, slots=True)
class TrafficRuleIR:
    """Atomic traffic rule emitted for signage, markings, signals, or AI consumers."""

    rule_id: str
    rule_kind: str
    target_id: str
    s0_m: float | None
    s1_m: float | None
    xy: tuple[float, float] | None
    value: Any
    sign_codes: tuple[str, ...] = ()
    marking_codes: tuple[str, ...] = ()
    provenance: RuleProvenance = field(
        default_factory=lambda: RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "traffic rule")
    )


# --------------------------------------------------------------------------- #
# P7 Urban & Spatial Reservation Interface
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class SpatialReservation:
    """2D geometric footprint reserved in :class:`SpatialReservationIndex`."""

    reservation_id: str
    kind: str
    x: float
    y: float
    radius_m: float
    bbox: tuple[float, float, float, float]
    layer: int = 0
    owner_id: str = ""
    polygon_xy: tuple[tuple[float, float], ...] = ()
    segment_xy: tuple[tuple[float, float], tuple[float, float]] | None = None


class SpatialReservationIndex:
    """2D spatial grid preventing roadside props and urban furniture collisions.

    Prevents poles, signs, traffic signals, gantries, and bus shelters from
    colliding with carriageways, bridges, guardrails, buildings, fences,
    crosswalks, islands, or each other.
    """

    def __init__(self, cell_size_m: float = 16.0) -> None:
        if cell_size_m <= 0.0:
            raise ValueError(f"cell_size_m must be positive, got {cell_size_m}")
        self.cell_size_m = float(cell_size_m)
        self.reservations: list[SpatialReservation] = []
        self._by_id: dict[str, int] = {}
        self._grid: dict[tuple[int, int], list[int]] = {}
        self._poly_cache: dict[int, Polygon] = {}

    def _insert(self, res: SpatialReservation) -> None:
        idx = len(self.reservations)
        self.reservations.append(res)
        self._by_id[res.reservation_id] = idx
        min_x, min_y, max_x, max_y = res.bbox
        cell = self.cell_size_m
        gx0 = math.floor(min_x / cell)
        gx1 = math.floor(max_x / cell)
        gy0 = math.floor(min_y / cell)
        gy1 = math.floor(max_y / cell)
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                self._grid.setdefault((gx, gy), []).append(idx)

    def reserve_circle(
        self,
        reservation_id: str,
        kind: str,
        x: float,
        y: float,
        radius_m: float,
        *,
        layer: int = 0,
        owner_id: str = "",
    ) -> bool:
        """Register a circular footprint (pole, sign, signal, tree, bollard)."""
        if reservation_id in self._by_id:
            return False
        r = max(0.0, float(radius_m))
        res = SpatialReservation(
            reservation_id=reservation_id,
            kind=str(kind),
            x=float(x),
            y=float(y),
            radius_m=r,
            bbox=(x - r, y - r, x + r, y + r),
            layer=int(layer),
            owner_id=str(owner_id),
        )
        self._insert(res)
        return True

    def reserve_segment(
        self,
        reservation_id: str,
        kind: str,
        ax: float,
        ay: float,
        bx: float,
        by: float,
        half_width_m: float,
        *,
        layer: int = 0,
        owner_id: str = "",
    ) -> bool:
        """Register a capsule/ribbon segment (carriageway, bridge deck, guardrail, fence)."""
        if reservation_id in self._by_id:
            return False
        hw = max(0.0, float(half_width_m))
        min_x = min(ax, bx) - hw
        min_y = min(ay, by) - hw
        max_x = max(ax, bx) + hw
        max_y = max(ay, by) + hw
        res = SpatialReservation(
            reservation_id=reservation_id,
            kind=str(kind),
            x=0.5 * (ax + bx),
            y=0.5 * (ay + by),
            radius_m=hw,
            bbox=(min_x, min_y, max_x, max_y),
            layer=int(layer),
            owner_id=str(owner_id),
            segment_xy=((float(ax), float(ay)), (float(bx), float(by))),
        )
        self._insert(res)
        return True

    def reserve_polyline(
        self,
        prefix_id: str,
        kind: str,
        points_xy: NDArray[np.float64] | Sequence[tuple[float, float]],
        half_width_m: float,
        *,
        layer: int = 0,
        owner_id: str = "",
    ) -> int:
        """Register every segment of a polyline; returns number of segments added."""
        pts = np.asarray(points_xy, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2:
            return 0
        added = 0
        for i in range(pts.shape[0] - 1):
            ax, ay = float(pts[i, 0]), float(pts[i, 1])
            bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(bx) and math.isfinite(by)):
                continue
            if math.hypot(bx - ax, by - ay) < 1e-6:
                continue
            if self.reserve_segment(
                f"{prefix_id}#{i}",
                kind,
                ax,
                ay,
                bx,
                by,
                half_width_m,
                layer=layer,
                owner_id=owner_id,
            ):
                added += 1
        return added

    def reserve_polygon(
        self,
        reservation_id: str,
        kind: str,
        polygon_xy: Sequence[tuple[float, float]],
        *,
        margin_m: float = 0.0,
        layer: int = 0,
        owner_id: str = "",
    ) -> bool:
        """Register a closed polygon (building, island, crosswalk, bus shelter)."""
        if reservation_id in self._by_id or len(polygon_xy) < 3:
            return False
        pts = tuple((float(p[0]), float(p[1])) for p in polygon_xy)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        pad = max(0.0, float(margin_m))
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        res = SpatialReservation(
            reservation_id=reservation_id,
            kind=str(kind),
            x=cx,
            y=cy,
            radius_m=pad,
            bbox=(min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad),
            layer=int(layer),
            owner_id=str(owner_id),
            polygon_xy=pts,
        )
        self._insert(res)
        return True

    def query_conflicts(
        self,
        x: float,
        y: float,
        radius_m: float = 0.5,
        *,
        kinds: Iterable[str] | None = None,
        exclude_kinds: Iterable[str] | None = None,
        layer: int | None = None,
        ignore_owner_id: str | None = None,
    ) -> list[SpatialReservation]:
        """Return all reservations intersecting disk ``((x, y), radius_m)``."""
        r = max(0.0, float(radius_m))
        allowed_kinds = {str(k) for k in kinds} if kinds is not None else None
        skipped_kinds = {str(k) for k in exclude_kinds} if exclude_kinds is not None else None
        cell = self.cell_size_m
        gx0 = math.floor((x - r) / cell)
        gx1 = math.floor((x + r) / cell)
        gy0 = math.floor((y - r) / cell)
        gy1 = math.floor((y + r) / cell)

        seen: set[int] = set()
        conflicts: list[SpatialReservation] = []
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for idx in self._grid.get((gx, gy), ()):
                    if idx in seen:
                        continue
                    seen.add(idx)
                    res = self.reservations[idx]
                    if allowed_kinds is not None and res.kind not in allowed_kinds:
                        continue
                    if skipped_kinds is not None and res.kind in skipped_kinds:
                        continue
                    if layer is not None and res.layer != layer:
                        continue
                    if ignore_owner_id is not None and res.owner_id == ignore_owner_id:
                        continue
                    min_x, min_y, max_x, max_y = res.bbox
                    if x + r < min_x or x - r > max_x or y + r < min_y or y - r > max_y:
                        continue
                    if self._intersects_circle(idx, res, x, y, r):
                        conflicts.append(res)
        return conflicts

    def _intersects_circle(
        self,
        idx: int,
        res: SpatialReservation,
        x: float,
        y: float,
        r: float,
    ) -> bool:
        if res.segment_xy is not None:
            (ax, ay), (bx, by) = res.segment_xy
            dx, dy = bx - ax, by - ay
            len2 = dx * dx + dy * dy
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / len2)) if len2 > 0.0 else 0.0
            dist = math.hypot(ax + t * dx - x, ay + t * dy - y)
            return dist < (res.radius_m + r)
        if res.polygon_xy:
            poly = self._poly_cache.get(idx)
            if poly is None:
                poly = Polygon(res.polygon_xy)
                if not poly.is_valid:
                    poly = make_valid(poly)
                self._poly_cache[idx] = poly
            return float(poly.distance(Point(x, y))) < (res.radius_m + r)
        dist = math.hypot(res.x - x, res.y - y)
        return dist < (res.radius_m + r)

    def is_clear(
        self,
        x: float,
        y: float,
        radius_m: float = 0.5,
        *,
        kinds: Iterable[str] | None = None,
        exclude_kinds: Iterable[str] | None = None,
        layer: int | None = None,
        ignore_owner_id: str | None = None,
    ) -> bool:
        """Return ``True`` when disk ``((x, y), radius_m)`` has no conflicts."""
        return not self.query_conflicts(
            x,
            y,
            radius_m,
            kinds=kinds,
            exclude_kinds=exclude_kinds,
            layer=layer,
            ignore_owner_id=ignore_owner_id,
        )

    def try_reserve_prop(
        self,
        reservation_id: str,
        kind: str,
        x: float,
        y: float,
        radius_m: float,
        *,
        min_clearance_m: float = 0.0,
        blocked_kinds: Iterable[str] | None = None,
        layer: int | None = None,
        ignore_owner_id: str | None = None,
        owner_id: str = "",
    ) -> bool:
        """Atomically check clearance against ``blocked_kinds`` and reserve if free."""
        if not self.is_clear(
            x,
            y,
            radius_m + max(0.0, min_clearance_m),
            kinds=blocked_kinds,
            layer=layer,
            ignore_owner_id=ignore_owner_id,
        ):
            return False
        return self.reserve_circle(
            reservation_id,
            kind,
            x,
            y,
            radius_m,
            layer=(0 if layer is None else layer),
            owner_id=owner_id,
        )


@dataclass(frozen=True, slots=True)
class CarriagewayEdgeIR:
    """Left or right physical edge polyline of a carriageway for ``urban/`` curbs & verges."""

    segment_id: str
    side: str
    points_xy: NDArray[np.float64]
    curb_offset_m: float
    has_curb: bool
    bridge: bool = False
    in_settlement: bool = False
    curb_kind: str = "none"


@dataclass(frozen=True, slots=True)
class SidewalkCorridorIR:
    """Sidewalk corridor parallel to an urban street edge for future ``urban/`` meshes."""

    corridor_id: str
    segment_id: str
    side: str
    centerline_xy: NDArray[np.float64]
    width_m: float
    offset_from_edge_m: float


@dataclass(frozen=True, slots=True)
class DrivewayAnchorIR:
    """Anchor where a service driveway or yard access connects to a road."""

    anchor_id: str
    segment_id: str
    xy: tuple[float, float]
    tangent_xy: tuple[float, float]
    width_m: float
    kind: str
    curb_cut_width_m: float = 4.5


@dataclass(frozen=True, slots=True)
class BusBayAnchorIR:
    """Anchor for a recessed/roadside public-transport bus bay."""

    bay_id: str
    stop_id: str
    segment_id: str
    xy: tuple[float, float]
    tangent_xy: tuple[float, float]
    side: str
    bay_length_m: float
    bay_depth_m: float


@dataclass(frozen=True, slots=True)
class UrbanExportIR:
    """P7 interface exporting road-adjacent geometry & spatial reservations for ``urban/``."""

    carriageway_edges: tuple[CarriagewayEdgeIR, ...]
    crosswalk_polys: tuple[tuple[tuple[float, float], ...], ...]
    junction_polys: tuple[tuple[tuple[float, float], ...], ...]
    island_polys: tuple[tuple[tuple[float, float], ...], ...]
    sidewalk_corridors: tuple[SidewalkCorridorIR, ...]
    driveway_anchors: tuple[DrivewayAnchorIR, ...]
    bus_bay_anchors: tuple[BusBayAnchorIR, ...]
    reservation_index: SpatialReservationIndex


UrbanInfrastructureInterface = UrbanExportIR


# --------------------------------------------------------------------------- #
# Top-level Container: RoadNetworkIR
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class RoadNetworkIR:
    """Top-level road semantics graph, rules, and urban interface container."""

    segments: tuple[RoadSegmentIR, ...]
    junctions: tuple[JunctionIR, ...]
    crosswalks: tuple[PedestrianCrossingIR, ...]
    bus_stops: tuple[BusStopIR, ...]
    level_crossings: tuple[LevelCrossingIR, ...]
    settlements: tuple[SettlementZoneIR, ...]
    rules: tuple[TrafficRuleIR, ...]
    turn_restrictions: tuple[TurnRestrictionIR, ...]
    urban: UrbanExportIR
    segments_by_id: dict[str, RoadSegmentIR] = field(default_factory=dict)
    segments_by_osm_way: dict[int, tuple[RoadSegmentIR, ...]] = field(default_factory=dict)
    junctions_by_id: dict[str, JunctionIR] = field(default_factory=dict)
    junctions_by_node: dict[int, JunctionIR] = field(default_factory=dict)
    adjacency: dict[int, tuple[str, ...]] = field(default_factory=dict)
    _segment_grid: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    _segment_cell_m: float = 64.0
    _settlement_tree: STRtree | None = None
    _settlement_polys: tuple[Polygon, ...] = ()

    def __post_init__(self) -> None:
        if not self.segments_by_id and self.segments:
            self.segments_by_id = {seg.segment_id: seg for seg in self.segments}
        if not self.segments_by_osm_way and self.segments:
            by_way: dict[int, list[RoadSegmentIR]] = {}
            for seg in self.segments:
                by_way.setdefault(seg.osm_way_id, []).append(seg)
            self.segments_by_osm_way = {wid: tuple(lst) for wid, lst in by_way.items()}
        if not self.junctions_by_id and self.junctions:
            self.junctions_by_id = {j.junction_id: j for j in self.junctions}
        if not self.junctions_by_node and self.junctions:
            self.junctions_by_node = {j.node_id: j for j in self.junctions}
        if not self.adjacency and self.segments:
            adj: dict[int, list[str]] = {}
            for seg in self.segments:
                adj.setdefault(seg.start_node_id, []).append(seg.segment_id)
                if seg.end_node_id != seg.start_node_id:
                    adj.setdefault(seg.end_node_id, []).append(seg.segment_id)
            self.adjacency = {nid: tuple(sids) for nid, sids in adj.items()}
        if not self._segment_grid and self.segments:
            cell = self._segment_cell_m
            grid: dict[tuple[int, int], list[int]] = {}
            for idx, seg in enumerate(self.segments):
                pts = seg.points_xy
                if pts.shape[0] < 2:
                    continue
                pad = seg.half_width_m
                gx0 = math.floor((float(pts[:, 0].min()) - pad) / cell)
                gx1 = math.floor((float(pts[:, 0].max()) + pad) / cell)
                gy0 = math.floor((float(pts[:, 1].min()) - pad) / cell)
                gy1 = math.floor((float(pts[:, 1].max()) + pad) / cell)
                for gx in range(gx0, gx1 + 1):
                    for gy in range(gy0, gy1 + 1):
                        grid.setdefault((gx, gy), []).append(idx)
            self._segment_grid = grid
        if self._settlement_tree is None and self.settlements:
            polys = [Polygon(s.polygon_xy) for s in self.settlements if len(s.polygon_xy) >= 3]
            if polys:
                self._settlement_polys = tuple(polys)
                self._settlement_tree = STRtree(polys)

    def get_segment(self, segment_id: str) -> RoadSegmentIR | None:
        return self.segments_by_id.get(segment_id)

    def get_junction(self, node_or_id: int | str) -> JunctionIR | None:
        if isinstance(node_or_id, int):
            return self.junctions_by_node.get(node_or_id)
        return self.junctions_by_id.get(node_or_id)

    def neighbors(self, node_id: int) -> tuple[RoadSegmentIR, ...]:
        sids = self.adjacency.get(node_id, ())
        return tuple(self.segments_by_id[sid] for sid in sids if sid in self.segments_by_id)

    def segments_near(self, x: float, y: float, radius_m: float = 25.0) -> list[RoadSegmentIR]:
        """Return road segments whose bounding/segment distance is within ``radius_m``."""
        cell = self._segment_cell_m
        gx0 = math.floor((x - radius_m) / cell)
        gx1 = math.floor((x + radius_m) / cell)
        gy0 = math.floor((y - radius_m) / cell)
        gy1 = math.floor((y + radius_m) / cell)
        seen: set[int] = set()
        hits: list[tuple[float, RoadSegmentIR]] = []
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for idx in self._segment_grid.get((gx, gy), ()):
                    if idx in seen:
                        continue
                    seen.add(idx)
                    seg = self.segments[idx]
                    d = _point_to_polyline_dist(x, y, seg.points_xy)
                    if d <= radius_m + seg.half_width_m:
                        hits.append((d, seg))
        hits.sort(key=lambda item: item[0])
        return [seg for _, seg in hits]

    def settlement_at(self, x: float, y: float) -> SettlementZoneIR | None:
        """Return the enclosing :class:`SettlementZoneIR` at ``(x, y)`` if any."""
        if self._settlement_tree is None:
            return None
        pt = Point(x, y)
        matches: list[SettlementZoneIR] = []
        for idx in self._settlement_tree.query(pt):
            i = int(idx)
            if self._settlement_polys[i].covers(pt):
                matches.append(self.settlements[i])
        if not matches:
            return None
        # Prefer smallest/most specific settlement polygon (e.g. village over city)
        matches.sort(key=lambda s: _polygon_area_xy(s.polygon_xy))
        return matches[0]

    def trolleybus_segments(self) -> tuple[RoadSegmentIR, ...]:
        """Return all drivable road segments carrying trolleybus overhead wires."""
        return tuple(seg for seg in self.segments if seg.trolley_wire and seg.drivable and not seg.tunnel)

    def to_summary_dict(self) -> dict[str, Any]:
        """Return deterministic telemetry summary counts."""
        return {
            "segments": len(self.segments),
            "drivable_segments": sum(1 for s in self.segments if s.drivable),
            "paved_segments": sum(1 for s in self.segments if s.paved),
            "trolleybus_segments": sum(1 for s in self.segments if s.trolley_wire),
            "lit_segments": sum(1 for s in self.segments if s.lit is True),
            "junctions": len(self.junctions),
            "signalized_junctions": sum(1 for j in self.junctions if j.signalized),
            "crosswalks": len(self.crosswalks),
            "bus_stops": len(self.bus_stops),
            "level_crossings": len(self.level_crossings),
            "settlements": len(self.settlements),
            "turn_restrictions": len(self.turn_restrictions),
            "rules": len(self.rules),
            "reservations": len(self.urban.reservation_index.reservations),
        }


# --------------------------------------------------------------------------- #
# Parsing & Geometry Helpers
# --------------------------------------------------------------------------- #


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in _TRUTHY


def _is_falsy(value: str | None) -> bool:
    return (value or "").strip().lower() in _FALSY


def _parse_int(value: str | None) -> int | None:
    if not value:
        return None
    m = _INT_RE.search(value)
    return int(m.group()) if m else None


def _parse_positive_int(value: str | None) -> int | None:
    if not value:
        return None
    nums = [int(n) for n in _INT_RE.findall(value) if int(n) > 0]
    if not nums:
        return None
    return sum(nums) if len(nums) > 1 else nums[0]


def _parse_width_m(value: str | None) -> float | None:
    if not value:
        return None
    text = value.strip().lower()
    m = _FLOAT_RE.search(text)
    if m is None:
        return None
    val = float(m.group().replace(",", "."))
    if text.endswith("'") or text.endswith("ft"):
        val *= 0.3048
    return val if 0.5 <= val <= 60.0 else None


def _parse_maxspeed_tag(value: str | None) -> tuple[float | None, str, ConfidenceLevel]:
    """Parse OSM ``maxspeed`` including ``RU:urban``, ``RU:rural``, ``RU:motorway``."""
    if not value:
        return None, "", ConfidenceLevel.INFERRED
    text = value.strip()
    low = text.lower()
    if low == "ru:urban":
        return 60.0, "osm_maxspeed_zone", ConfidenceLevel.EXPLICIT
    if low == "ru:rural":
        return 90.0, "osm_maxspeed_zone", ConfidenceLevel.EXPLICIT
    if low == "ru:motorway":
        return 110.0, "osm_maxspeed_zone", ConfidenceLevel.EXPLICIT
    if low in {"ru:living_street", "walk"}:
        return 20.0, "osm_maxspeed_zone", ConfidenceLevel.EXPLICIT
    if low in {"none", "implicit", "signals", "variable"}:
        return None, "", ConfidenceLevel.INFERRED
    m = _FLOAT_RE.search(low)
    if m is None:
        return None, "", ConfidenceLevel.INFERRED
    speed = float(m.group().replace(",", "."))
    if "mph" in low:
        speed *= 1.609344
    if 0.0 < speed <= 200.0:
        return speed, "osm_tag", ConfidenceLevel.EXPLICIT
    return None, "", ConfidenceLevel.INFERRED


def _parse_turn_lanes(value: str | None) -> list[tuple[str, ...]] | None:
    """Parse OSM ``turn:lanes*`` string into per-lane movement tuples."""
    if not value:
        return None
    raw_lanes = value.split("|")
    out: list[tuple[str, ...]] = []
    for lane_str in raw_lanes:
        part = lane_str.strip().lower()
        if not part or part == "none":
            out.append(())
            continue
        tokens: list[str] = []
        for tok in part.split(";"):
            t = tok.strip()
            if t in _ALLOWED_TURN_TOKENS and t != "none":
                tokens.append(t)
        out.append(tuple(tokens))
    return out if out else None


def _parse_change_lanes(value: str | None) -> list[tuple[bool, bool]] | None:
    """Parse OSM ``change:lanes*`` string into ``(can_left, can_right)`` per lane."""
    if not value:
        return None
    raw_lanes = value.split("|")
    out: list[tuple[bool, bool]] = []
    for lane_str in raw_lanes:
        t = lane_str.strip().lower()
        if t in {"", "yes"}:
            out.append((True, True))
        elif t == "no":
            out.append((False, False))
        elif t in {"not_left", "only_right"}:
            out.append((False, True))
        elif t in {"not_right", "only_left"}:
            out.append((True, False))
        else:
            out.append((True, True))
    return out if out else None


def _parse_bus_lanes(value: str | None) -> list[bool] | None:
    """Parse OSM ``bus:lanes*`` / ``psv:lanes*`` into per-lane dedicated bus flags."""
    if not value:
        return None
    out: list[bool] = []
    for lane_str in value.split("|"):
        t = lane_str.strip().lower()
        out.append(t in {"designated", "yes", "only", "official"})
    return out if out else None


def _polyline_cum_len(pts: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if pts.shape[0] < 2:
        return np.empty(0, dtype=np.float64), np.zeros(pts.shape[0], dtype=np.float64)
    deltas = np.diff(pts[:, :2], axis=0)
    lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(lens)))
    return lens, cum


def _sample_polyline(
    pts: NDArray[np.float64],
    cum: NDArray[np.float64],
    s_m: float,
) -> tuple[float, float, float, float]:
    """Return ``(x, y, tx, ty)`` at arc length ``s_m``."""
    total = float(cum[-1])
    if total <= 1e-9 or pts.shape[0] < 2:
        return float(pts[0, 0]), float(pts[0, 1]), 1.0, 0.0
    d = max(0.0, min(total, float(s_m)))
    idx = int(np.searchsorted(cum, d, side="right") - 1)
    idx = max(0, min(idx, pts.shape[0] - 2))
    d0, d1 = float(cum[idx]), float(cum[idx + 1])
    span = d1 - d0
    t = 0.0 if span <= 1e-9 else (d - d0) / span
    ax, ay = float(pts[idx, 0]), float(pts[idx, 1])
    bx, by = float(pts[idx + 1, 0]), float(pts[idx + 1, 1])
    dx, dy = bx - ax, by - ay
    seg_len = math.hypot(dx, dy)
    if seg_len <= 1e-9:
        return ax, ay, 1.0, 0.0
    return ax + t * dx, ay + t * dy, dx / seg_len, dy / seg_len


def _project_point_to_polyline(
    x: float,
    y: float,
    pts: NDArray[np.float64],
    cum: NDArray[np.float64],
) -> tuple[float, float, float, float, float, float]:
    """Return ``(dist, s_m, cx, cy, tx, ty)`` of closest point on polyline."""
    best_dist = float("inf")
    best_s = 0.0
    best_cx, best_cy = float(pts[0, 0]), float(pts[0, 1])
    best_tx, best_ty = 1.0, 0.0
    for i in range(pts.shape[0] - 1):
        ax, ay = float(pts[i, 0]), float(pts[i, 1])
        bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 <= 1e-12:
            t = 0.0
            slen = 0.0
        else:
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
            slen = math.sqrt(l2)
        cx, cy = ax + t * dx, ay + t * dy
        d = math.hypot(cx - x, cy - y)
        if d < best_dist:
            best_dist = d
            best_s = float(cum[i]) + t * slen
            best_cx, best_cy = cx, cy
            if slen > 1e-9:
                best_tx, best_ty = dx / slen, dy / slen
    return best_dist, best_s, best_cx, best_cy, best_tx, best_ty


def _point_to_polyline_dist(x: float, y: float, pts: NDArray[np.float64]) -> float:
    best = float("inf")
    for i in range(pts.shape[0] - 1):
        ax, ay = float(pts[i, 0]), float(pts[i, 1])
        bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2)) if l2 > 1e-12 else 0.0
        d = math.hypot(ax + t * dx - x, ay + t * dy - y)
        if d < best:
            best = d
    return best


def _polygon_area_xy(coords: Sequence[tuple[float, float]]) -> float:
    n = len(coords)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x0, y0 = coords[i]
        x1, y1 = coords[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return abs(area) * 0.5


def _bearing_cw_north(dx: float, dy: float) -> float:
    """Azimuth in degrees ``[0, 360)`` clockwise from North (``+Y``)."""
    ang = math.degrees(math.atan2(dx, dy))
    return ang % 360.0


def _compute_left_normals(pts: NDArray[np.float64]) -> NDArray[np.float64]:
    n = pts.shape[0]
    diffs = np.diff(pts[:, :2], axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    safe = np.where(lens < 1e-9, 1.0, lens)
    tans = diffs / safe[:, None]
    normals = np.zeros((n, 2), dtype=np.float64)
    normals[0] = [-tans[0, 1], tans[0, 0]]
    normals[-1] = [-tans[-1, 1], tans[-1, 0]]
    if n > 2:
        mids = (tans[:-1] + tans[1:]) * 0.5
        mlens = np.hypot(mids[:, 0], mids[:, 1])
        bad = mlens < 1e-9
        if np.any(bad):
            mids[bad] = tans[:-1][bad]
            mlens = np.hypot(mids[:, 0], mids[:, 1])
            mlens = np.where(mlens < 1e-9, 1.0, mlens)
        mids /= mlens[:, None]
        normals[1:-1] = np.column_stack((-mids[:, 1], mids[:, 0]))
    return normals


def _offset_polyline(pts: NDArray[np.float64], offset_left_m: float) -> NDArray[np.float64]:
    normals = _compute_left_normals(pts)
    return pts[:, :2] + offset_left_m * normals


def compute_incoming_stop_line_geometry(
    seg: RoadSegmentIR,
    xy: tuple[float, float],
    heading_xy: tuple[float, float],
    *,
    curb_inset_m: float = 0.15,
    center_clearance_m: float = 0.20,
    max_snap_dist_m: float | None = None,
) -> tuple[tuple[float, float], float]:
    """Compute stop/yield line midpoint ``(cx, cy)`` and span width strictly on incoming lanes.

    Even when ``xy`` lies on the road centerline (for example from a junction
    model that did not apply lateral lane offsetting), this projects ``xy`` onto
    ``seg.points_xy``, determines whether ``heading_xy`` travels in the
    segment's forward or backward direction, and returns the exact lateral
    center and width spanning ONLY the incoming approach lanes (with
    ``center_clearance_m`` clearance from the opposing-traffic centerline so
    stop lines never bleed into oncoming lanes).
    """
    hx, hy = float(heading_xy[0]), float(heading_xy[1])
    hlen = math.hypot(hx, hy)
    if hlen > 1e-9:
        hx, hy = hx / hlen, hy / hlen
    else:
        hx, hy = 1.0, 0.0

    pts = np.asarray(seg.points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2 or seg.width_m <= 0.0:
        return (float(xy[0]), float(xy[1])), max(1.5, float(seg.width_m) * (1.0 if seg.oneway else 0.5))

    _, cum = _polyline_cum_len(pts)
    dist, _, cx, cy, ftx, fty = _project_point_to_polyline(float(xy[0]), float(xy[1]), pts, cum)
    snap_lim = max(seg.width_m + 3.0, 12.0) if max_snap_dist_m is None else float(max_snap_dist_m)
    if dist > snap_lim:
        # Fallback when xy does not lie near seg.points_xy: orient relative to heading_xy
        cx, cy = float(xy[0]), float(xy[1])
        ftx, fty = hx, hy

    # Forward left-normal: Russian right-hand traffic puts forward lanes on the RIGHT
    # (negative along left-normal) and backward lanes on the LEFT (positive along left-normal).
    lnx, lny = -fty, ftx
    n_fwd = max(0, int(seg.lanes_forward))
    n_bwd = max(0, int(seg.lanes_backward))
    half_w = seg.half_width_m

    if seg.oneway or n_bwd == 0 or (n_fwd == 1 and n_bwd == 0):
        lo = -half_w + curb_inset_m
        hi = half_w - curb_inset_m
        if hi <= lo:
            lo, hi = -max(0.75, half_w * 0.8), max(0.75, half_w * 0.8)
        mid_off = 0.5 * (lo + hi)
        span_w = max(1.2, hi - lo)
        return (cx + mid_off * lnx, cy + mid_off * lny), span_w

    total_lanes = max(1, n_fwd + n_bwd)
    lane_w = seg.width_m / float(total_lanes)
    # Lateral position of the opposing-traffic dividing line along forward left-normal:
    # forward lanes occupy [-half_w, center_off], backward lanes occupy [center_off, +half_w].
    center_off = half_w - n_bwd * lane_w

    is_forward_approach = (hx * ftx + hy * fty) >= 0.0
    if is_forward_approach:
        lo = -half_w + curb_inset_m
        hi = center_off - center_clearance_m
        if hi - lo < 1.0:
            # Narrow lane fallback: keep strictly <= center_off - 0.08 so zero bleed across centerline
            hi = center_off - min(0.08, center_clearance_m)
            lo = min(lo, hi - max(0.8, n_fwd * lane_w - 0.16))
            lo = max(-half_w + 0.05, lo)
    else:
        lo = center_off + center_clearance_m
        hi = half_w - curb_inset_m
        if hi - lo < 1.0:
            lo = center_off + min(0.08, center_clearance_m)
            hi = max(hi, lo + max(0.8, n_bwd * lane_w - 0.16))
            hi = min(half_w - 0.05, hi)

    mid_off = 0.5 * (lo + hi)
    span_w = max(0.8, hi - lo)
    return (cx + mid_off * lnx, cy + mid_off * lny), span_w


# --------------------------------------------------------------------------- #
# Settlement Extraction
# --------------------------------------------------------------------------- #


def _extract_settlement_zones(
    osm: OsmData,
    projection: RegionProjection,
) -> list[SettlementZoneIR]:
    """Extract settlement boundary polygons from OSM ways and multipolygon relations."""
    # Check explicit city_limit blue signs to avoid enforcing 60 km/h on 5.25 blue-sign hamlets
    blue_sign_names: set[str] = set()
    white_sign_names: set[str] = set()
    for tags in osm.node_tags.values():
        if tags.get("traffic_sign") == "city_limit":
            nm = (tags.get("name") or "").strip().lower()
            if not nm:
                continue
            back = (tags.get("colour:back") or "").strip().lower()
            if back == "blue":
                blue_sign_names.add(nm)
            elif back == "white":
                white_sign_names.add(nm)

    zones: list[SettlementZoneIR] = []
    seen_ids: set[str] = set()

    def _add_poly_zone(osm_id: int, prefix: str, tags: Mapping[str, str], poly: Polygon) -> None:
        if poly.is_empty or poly.area < 100.0:
            return
        place = (tags.get("place") or "").strip().lower()
        if place not in _SETTLEMENT_PLACE_KINDS:
            return
        name = (tags.get("name") or tags.get("name:ru") or "").strip()
        name_low = name.lower()
        if place in {"city", "town", "village"}:
            is_white = name_low not in blue_sign_names or (name_low in white_sign_names)
        else:
            # Hamlets default to white-sign 60 km/h unless tagged blue (5.25),
            # matching Russian village residential street defaults.
            is_white = name_low not in blue_sign_names
        speed = 60.0 if is_white else 90.0
        ext_coords = tuple((float(x), float(y)) for x, y in poly.exterior.coords)
        bounds = tuple(float(v) for v in poly.bounds)
        sid = f"{prefix}_{osm_id}"
        if sid in seen_ids:
            return
        seen_ids.add(sid)
        zones.append(
            SettlementZoneIR(
                settlement_id=sid,
                osm_id=osm_id,
                name=name or sid,
                place_kind=place,
                polygon_xy=ext_coords,
                bounds=(bounds[0], bounds[1], bounds[2], bounds[3]),
                speed_limit_kph=speed,
                is_white_sign=is_white,
                provenance=RuleProvenance(
                    source="settlement_polygon",
                    confidence=ConfidenceLevel.EXPLICIT,
                    reason=f"OSM place={place} ({'5.23.1 white' if is_white else '5.25 blue'})",
                    osm_id=osm_id,
                    raw_tags={k: v for k, v in tags.items() if k in {"place", "name", "official_status"}},
                ),
            )
        )

    # 1. Closed place=* ways
    for way in osm.ways:
        place = way.tags.get("place")
        if place not in _SETTLEMENT_PLACE_KINDS or not way.is_closed or len(way.nodes) < 4:
            continue
        coords = osm.way_coords(way)
        if len(coords) < 4:
            continue
        lons = np.asarray([c[0] for c in coords], dtype=np.float64)
        lats = np.asarray([c[1] for c in coords], dtype=np.float64)
        xs, ys = projection.geo_to_world_array(lons, lats)
        poly = Polygon(np.column_stack((xs, ys)))
        if not poly.is_valid:
            poly = make_valid(poly)
        if isinstance(poly, Polygon):
            _add_poly_zone(way.id, "settlement_way", way.tags, poly)
        elif isinstance(poly, MultiPolygon):
            for idx_p, part in enumerate(poly.geoms):
                _add_poly_zone(way.id * 100 + idx_p, "settlement_way", way.tags, part)

    # 2. Multipolygon place=* relations
    way_map = {w.id: w for w in osm.ways}
    for rel in osm.relations:
        place = rel.tags.get("place")
        if place not in _SETTLEMENT_PLACE_KINDS or rel.type != "multipolygon":
            continue
        outer_lines = []
        for mtype, ref, role in rel.members:
            if mtype != "way" or role not in {"", "outer"}:
                continue
            w = way_map.get(ref)
            if w is None:
                continue
            coords = osm.way_coords(w)
            if len(coords) < 2:
                continue
            lons = np.asarray([c[0] for c in coords], dtype=np.float64)
            lats = np.asarray([c[1] for c in coords], dtype=np.float64)
            xs, ys = projection.geo_to_world_array(lons, lats)
            outer_lines.append(list(zip(xs.tolist(), ys.tolist(), strict=True)))
        if not outer_lines:
            continue
        try:
            polys = list(polygonize(outer_lines))
        except Exception:
            polys = []
        for idx_p, p in enumerate(polys):
            if not p.is_valid:
                p = make_valid(p)
            if isinstance(p, Polygon):
                _add_poly_zone(rel.id if idx_p == 0 else rel.id * 100 + idx_p, "settlement_rel", rel.tags, p)

    return zones


# --------------------------------------------------------------------------- #
# Overtaking & GOST Marking Span Computation
# --------------------------------------------------------------------------- #


def _estimate_curvature_radii(pts: NDArray[np.float64]) -> NDArray[np.float64]:
    """Estimate osculating horizontal radius (m) at each vertex of ``pts``."""
    n = pts.shape[0]
    radii = np.full(n, float("inf"), dtype=np.float64)
    if n < 3:
        return radii
    for i in range(1, n - 1):
        ax, ay = float(pts[i - 1, 0]), float(pts[i - 1, 1])
        bx, by = float(pts[i, 0]), float(pts[i, 1])
        cx, cy = float(pts[i + 1, 0]), float(pts[i + 1, 1])
        ab = math.hypot(bx - ax, by - ay)
        bc = math.hypot(cx - bx, cy - by)
        ac = math.hypot(cx - ax, cy - ay)
        if ab < 0.5 or bc < 0.5 or ac < 0.5:
            continue
        cross = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
        if cross > 1e-6:
            radii[i] = (ab * bc * ac) / (2.0 * cross)
    return radii


def _estimate_vertical_crest_sight(
    cum: NDArray[np.float64],
    z: NDArray[np.float64],
    eye_height_m: float = 1.0,
) -> NDArray[np.float64]:
    """Estimate vertical crest sight distance (m) at each vertex along ``z``."""
    n = z.shape[0]
    sight = np.full(n, float("inf"), dtype=np.float64)
    if n < 3 or z.shape[0] != cum.shape[0]:
        return sight
    for i in range(1, n - 1):
        ds1 = float(cum[i] - cum[i - 1])
        ds2 = float(cum[i + 1] - cum[i])
        if ds1 < 1.0 or ds2 < 1.0:
            continue
        g1 = float(z[i] - z[i - 1]) / ds1
        g2 = float(z[i + 1] - z[i]) / ds2
        # Crest curve has decreasing grade (g2 < g1)
        dg = g1 - g2
        if dg > 1e-4:
            span = 0.5 * (ds1 + ds2)
            r_vert = span / dg
            sight[i] = 2.0 * math.sqrt(2.0 * r_vert * eye_height_m)
    return sight


def _compute_overtaking_and_markings(
    *,
    osm_way_id: int,
    raw_tags: Mapping[str, str],
    pts_xy: NDArray[np.float64],
    pts_z: NDArray[np.float64] | None,
    length_m: float,
    highway: str,
    role: str,
    paved: bool,
    drivable: bool,
    bridge: bool,
    oneway: bool,
    roundabout: bool,
    lanes_forward: int,
    lanes_backward: int,
    width_m: float,
    speed_limit_kph: float,
    in_settlement: bool,
    has_start_junction: bool,
    has_end_junction: bool,
    crosswalk_s_positions: Sequence[float],
    rail_s_positions: Sequence[float],
    suppress_markings: bool,
    override: ManualRuleOverride | None,
) -> tuple[tuple[OvertakingZone, ...], tuple[MarkingZone, ...], bool, RuleProvenance]:
    """Compute non-naive GOST R 52289 / 51256 overtaking & marking zones."""
    total_lanes = lanes_forward + lanes_backward

    if override is not None and override.suppress_markings is True:
        prov = RuleProvenance("manual_override", ConfidenceLevel.MANUAL_OVERRIDE, override.reason, osm_way_id)
        oz = OvertakingZone(0.0, length_m, True, True, "none", "manual_suppressed", provenance=prov)
        return (oz,), (), True, prov

    # Suppress markings on unpaved, undrivable, courtyard driveways, living streets, or narrow 1-lane streets
    if (
        suppress_markings
        or not drivable
        or not paved
        or role in {RoadRole.UNPAVED.value, RoadRole.SERVICE_DRIVEWAY.value}
        or highway in {"living_street", "service", "track", "path", "footway", "cycleway", "pedestrian", "steps"}
        or (not oneway and total_lanes < 2 and width_m < 5.0)
    ):
        prov = RuleProvenance(
            "gost_r_52289",
            ConfidenceLevel.INFERRED,
            "Markings suppressed on unpaved road, courtyard driveway, or narrow minor street",
            osm_way_id,
        )
        oz = OvertakingZone(0.0, length_m, True, True, "none", "unpaved_or_minor_suppressed", provenance=prov)
        return (oz,), (), True, prov

    if override is not None and override.overtaking_zones:
        prov = RuleProvenance("manual_override", ConfidenceLevel.MANUAL_OVERRIDE, override.reason, osm_way_id)
        oz_list = tuple(
            OvertakingZone(
                s0_m=float(z.get("s0_m", 0.0)),
                s1_m=float(z.get("s1_m", length_m)),
                allow_forward=bool(z.get("allow_forward", False)),
                allow_backward=bool(z.get("allow_backward", False)),
                center_marking=str(z.get("center_marking", "1.1")),
                reason=str(z.get("reason", "manual_override")),
                provenance=prov,
            )
            for z in override.overtaking_zones
        )
        mz_list = tuple(
            MarkingZone(
                s0_m=float(m.get("s0_m", 0.0)),
                s1_m=float(m.get("s1_m", length_m)),
                gost_code=str(m.get("gost_code", "1.1")),
                placement=str(m.get("placement", "center")),
                solid_side=str(m.get("solid_side", "none")),
                provenance=prov,
            )
            for m in override.marking_zones
        ) or tuple(
            MarkingZone(
                s0_m=oz.s0_m,
                s1_m=oz.s1_m,
                gost_code=oz.center_marking,
                placement="center",
                solid_side=("both" if oz.center_marking in {"1.1", "1.3"} else "none"),
                provenance=prov,
            )
            for oz in oz_list
            if oz.center_marking != "none"
        )
        return oz_list, mz_list, False, prov

    markings: list[MarkingZone] = []
    emit_edge_lines = highway in {
        "motorway",
        "motorway_link",
        "trunk",
        "trunk_link",
        "primary",
        "primary_link",
        "secondary",
        "secondary_link",
    } or total_lanes >= 4

    if emit_edge_lines and not roundabout:
        edge_prov = RuleProvenance(
            "gost_r_51256",
            ConfidenceLevel.INFERRED,
            f"GOST 1.2 edge lines for {highway}",
            osm_way_id,
        )
        markings.append(MarkingZone(0.0, length_m, "1.2", "left_edge", provenance=edge_prov))
        markings.append(MarkingZone(0.0, length_m, "1.2", "right_edge", provenance=edge_prov))

    # Helper to add lane dividers inside a same-direction carriageway
    def _append_same_dir_dividers(n_dir_lanes: int, start_lane_idx: int) -> None:
        if n_dir_lanes < 2:
            return
        junc_solid = 25.0 if in_settlement else 35.0
        for k in range(n_dir_lanes - 1):
            b_idx = start_lane_idx + k
            div_prov = RuleProvenance("gost_r_51256", ConfidenceLevel.INFERRED, "Same-direction lane divider", osm_way_id)
            s_a = 0.0
            s_b = length_m
            if has_start_junction and length_m > 2.2 * junc_solid:
                markings.append(MarkingZone(0.0, junc_solid, "1.1", "lane_divider", b_idx, "both", div_prov))
                s_a = junc_solid
            if has_end_junction and length_m > 2.2 * junc_solid:
                s_b = length_m - junc_solid
                if s_b > s_a:
                    markings.append(MarkingZone(s_a, s_b, "1.5", "lane_divider", b_idx, "none", div_prov))
                markings.append(MarkingZone(s_b, length_m, "1.1", "lane_divider", b_idx, "both", div_prov))
            elif s_b > s_a:
                markings.append(MarkingZone(s_a, s_b, "1.5", "lane_divider", b_idx, "none", div_prov))

    # Case A: One-way or roundabout
    if oneway or roundabout:
        prov = RuleProvenance(
            "gost_r_52289",
            ConfidenceLevel.INFERRED,
            "One-way/roundabout segment: no opposing-lane center line",
            osm_way_id,
        )
        _append_same_dir_dividers(lanes_forward, 0)
        oz = OvertakingZone(
            0.0,
            length_m,
            allow_forward=False,
            allow_backward=False,
            center_marking="none",
            reason="oneway_no_opposing",
            provenance=prov,
        )
        return (oz,), tuple(markings), False, prov

    # Case B: Multi-lane two-way (>= 4 lanes) -> continuous double solid 1.3 (PDD 9.2)
    if total_lanes >= 4 or (lanes_forward >= 2 and lanes_backward >= 2):
        prov = RuleProvenance(
            "pdd_rf",
            ConfidenceLevel.INFERRED,
            f"Double solid 1.3 required for {total_lanes}-lane two-way road (PDD 9.2)",
            osm_way_id,
        )
        oz = OvertakingZone(
            0.0,
            length_m,
            allow_forward=False,
            allow_backward=False,
            center_marking="1.3",
            reason="multilane_center_1_3",
            provenance=prov,
        )
        markings.append(MarkingZone(0.0, length_m, "1.3", "center", solid_side="both", provenance=prov))
        _append_same_dir_dividers(lanes_forward, 0)
        _append_same_dir_dividers(lanes_backward, lanes_forward)
        return (oz,), tuple(markings), False, prov

    # Case C: 2-lane or 3-lane two-way paved road
    # Check explicit OSM overtaking tag first
    explicit_ot = (raw_tags.get("overtaking") or "").strip().lower()
    if explicit_ot in {"no", "yes", "forward", "backward"}:
        prov = RuleProvenance(
            "osm_tag",
            ConfidenceLevel.EXPLICIT,
            f"Explicit OSM overtaking={explicit_ot}",
            osm_way_id,
            {"overtaking": explicit_ot},
        )
        if explicit_ot == "no":
            oz = OvertakingZone(0.0, length_m, False, False, "1.1", "explicit_overtaking_tag", provenance=prov)
            markings.append(MarkingZone(0.0, length_m, "1.1", "center", solid_side="both", provenance=prov))
        elif explicit_ot == "yes":
            oz = OvertakingZone(0.0, length_m, True, True, "1.5", "explicit_overtaking_tag", provenance=prov)
            markings.append(MarkingZone(0.0, length_m, "1.5", "center", solid_side="none", provenance=prov))
        elif explicit_ot == "forward":
            oz = OvertakingZone(0.0, length_m, True, False, "1.11", "explicit_overtaking_tag", provenance=prov)
            markings.append(MarkingZone(0.0, length_m, "1.11", "center", solid_side="backward", provenance=prov))
        else:
            oz = OvertakingZone(0.0, length_m, False, True, "1.11", "explicit_overtaking_tag", provenance=prov)
            markings.append(MarkingZone(0.0, length_m, "1.11", "center", solid_side="forward", provenance=prov))
        return (oz,), tuple(markings), False, prov

    # Sample segment every ~5m to classify clear vs sight-restricted vs junction/bridge/crossing bans
    if length_m < 1.0 or pts_xy.shape[0] < 2:
        prov = RuleProvenance("gost_r_52289", ConfidenceLevel.INFERRED, "Short paved segment", osm_way_id)
        oz = OvertakingZone(0.0, length_m, True, True, "1.5", "clear_sight", provenance=prov)
        markings.append(MarkingZone(0.0, length_m, "1.5", "center", solid_side="none", provenance=prov))
        return (oz,), tuple(markings), False, prov

    _, cum = _polyline_cum_len(pts_xy)
    radii = _estimate_curvature_radii(pts_xy)
    crest_sight = (
        _estimate_vertical_crest_sight(cum, pts_z)
        if pts_z is not None and pts_z.shape[0] == pts_xy.shape[0]
        else np.full(pts_xy.shape[0], float("inf"), dtype=np.float64)
    )

    # GOST R 52289-2019: minimum overtaking sight distance & tight-bend radius thresholds.
    # Only genuinely tight horizontal curves (< 180 m rural, < 110 m urban) with sustained
    # angular turn (>= 25 deg total deflection) or blind crests trigger solid 1.1; gentle bends
    # stay dashed 1.5!
    req_sight_m = 250.0 if speed_limit_kph >= 80.0 else 150.0
    r_crit_m = 180.0 if speed_limit_kph >= 80.0 else 110.0
    junc_solid_m = 30.0 if speed_limit_kph >= 80.0 else 20.0
    approach_16_m = 100.0 if speed_limit_kph >= 80.0 else 50.0
    rail_solid_m = 100.0
    crosswalk_solid_m = 15.0

    # Identify tight curve vertex ranges where radius < r_crit_m AND cumulative deflection >= 25 deg
    tight_vertex = np.zeros(pts_xy.shape[0], dtype=bool)
    i = 1
    while i < pts_xy.shape[0] - 1:
        if radii[i] < r_crit_m:
            j = i
            total_deflection_rad = 0.0
            while j < pts_xy.shape[0] - 1 and radii[j] < r_crit_m * 1.25:
                v0 = pts_xy[j] - pts_xy[j - 1]
                v1 = pts_xy[j + 1] - pts_xy[j]
                l0, l1 = math.hypot(float(v0[0]), float(v0[1])), math.hypot(float(v1[0]), float(v1[1]))
                if l0 > 1e-3 and l1 > 1e-3:
                    cos_t = max(-1.0, min(1.0, float(v0[0] * v1[0] + v0[1] * v1[1]) / (l0 * l1)))
                    total_deflection_rad += math.acos(cos_t)
                j += 1
            if math.degrees(total_deflection_rad) >= 25.0:
                tight_vertex[i:j] = True
            i = j
        else:
            i += 1

    # Discretize into bins along arc-length
    step_m = 5.0
    n_bins = max(1, math.ceil(length_m / step_m))
    bin_edges = np.linspace(0.0, length_m, n_bins + 1)

    # State per bin: (allow_fwd, allow_bwd, reason, min_sight, min_radius)
    allow_fwd = np.ones(n_bins, dtype=bool)
    allow_bwd = np.ones(n_bins, dtype=bool)
    reasons = ["clear_sight"] * n_bins
    bin_sight: list[float | None] = [None] * n_bins
    bin_rad: list[float | None] = [None] * n_bins

    def _ban_span(s_a: float, s_b: float, reason: str, fwd: bool = True, bwd: bool = True, sight: float | None = None, rad: float | None = None) -> None:
        for b in range(n_bins):
            mid = 0.5 * (float(bin_edges[b]) + float(bin_edges[b + 1]))
            if s_a <= mid <= s_b:
                if fwd:
                    allow_fwd[b] = False
                if bwd:
                    allow_bwd[b] = False
                reasons[b] = reason
                if sight is not None:
                    bin_sight[b] = sight if bin_sight[b] is None else min(bin_sight[b], sight)  # type: ignore[arg-type]
                if rad is not None:
                    bin_rad[b] = rad if bin_rad[b] is None else min(bin_rad[b], rad)  # type: ignore[arg-type]

    # 1) Bridge ban (PDD 11.4)
    if bridge and length_m >= 15.0:
        _ban_span(0.0, length_m, "bridge_span", fwd=True, bwd=True)

    # 2) Sight-restricted curves
    for vi in range(1, pts_xy.shape[0] - 1):
        if tight_vertex[vi]:
            s_v = float(cum[vi])
            r_v = float(radii[vi])
            # Lateral sight chord estimate assuming 8m clear corridor
            est_s = 2.0 * math.sqrt(2.0 * max(10.0, r_v) * 8.0)
            _ban_span(max(0.0, s_v - 25.0), min(length_m, s_v + 25.0), "curve_sight_restricted", fwd=True, bwd=True, sight=est_s, rad=r_v)
        if crest_sight[vi] < req_sight_m:
            s_v = float(cum[vi])
            cs = float(crest_sight[vi])
            _ban_span(max(0.0, s_v - 30.0), min(length_m, s_v + 30.0), "crest_sight_restricted", fwd=True, bwd=True, sight=cs)

    # 3) Level crossings (100 m both sides)
    for rs in rail_s_positions:
        _ban_span(max(0.0, rs - rail_solid_m), min(length_m, rs + rail_solid_m), "rail_crossing_approach", fwd=True, bwd=True)

    # 4) Crosswalks (15 m approach before crossing in each direction)
    for cs in crosswalk_s_positions:
        _ban_span(max(0.0, cs - crosswalk_solid_m), cs, "crosswalk_approach", fwd=True, bwd=False)
        _ban_span(cs, min(length_m, cs + crosswalk_solid_m), "crosswalk_approach", fwd=False, bwd=True)

    # 5) Junction approaches (solid 1.1 in both directions only when length supports it)
    if has_start_junction and length_m > 2.0 * junc_solid_m:
        _ban_span(0.0, junc_solid_m, "junction_approach", fwd=True, bwd=True)
    if has_end_junction and length_m > 2.0 * junc_solid_m:
        _ban_span(length_m - junc_solid_m, length_m, "junction_approach", fwd=True, bwd=True)

    # Build GOST center codes per bin, inserting 1.6 approach line ahead of 1.1 zones when space allows
    codes: list[str] = []
    for b in range(n_bins):
        f_ok, b_ok = bool(allow_fwd[b]), bool(allow_bwd[b])
        if f_ok and b_ok:
            codes.append("1.5")
        elif not f_ok and not b_ok:
            codes.append("1.1")
        else:
            codes.append("1.11")

    # Apply GOST 1.6 approach markings before solid 1.1 transitions along open dashed spans
    # Forward direction approaching solid at higher s
    solid_fwd_bins = [b for b in range(n_bins) if not allow_fwd[b]]
    for b in solid_fwd_bins:
        if b > 0 and codes[b - 1] == "1.5":
            s_transition = float(bin_edges[b])
            for pb in range(b - 1, -1, -1):
                if codes[pb] != "1.5":
                    break
                if s_transition - float(bin_edges[pb]) <= approach_16_m:
                    codes[pb] = "1.6"
                    reasons[pb] = "approach_1_6"
                else:
                    break
    # Backward direction approaching solid at lower s
    solid_bwd_bins = [b for b in range(n_bins) if not allow_bwd[b]]
    for b in solid_bwd_bins:
        if b + 1 < n_bins and codes[b + 1] == "1.5":
            s_transition = float(bin_edges[b + 1])
            for nb in range(b + 1, n_bins):
                if codes[nb] != "1.5":
                    break
                if float(bin_edges[nb + 1]) - s_transition <= approach_16_m:
                    codes[nb] = "1.6"
                    reasons[nb] = "approach_1_6"
                else:
                    break

    # Coalesce contiguous identical bins into OvertakingZone + center MarkingZone spans
    inf_prov = RuleProvenance(
        "gost_r_52289",
        ConfidenceLevel.INFERRED,
        "GOST R 52289-2019 overtaking & centerline zones from geometry and junction/crossing context",
        osm_way_id,
    )
    oz_out: list[OvertakingZone] = []
    b0 = 0
    while b0 < n_bins:
        key0 = (bool(allow_fwd[b0]), bool(allow_bwd[b0]), codes[b0], reasons[b0])
        b1 = b0 + 1
        min_s = bin_sight[b0]
        min_r = bin_rad[b0]
        while b1 < n_bins:
            key1 = (bool(allow_fwd[b1]), bool(allow_bwd[b1]), codes[b1], reasons[b1])
            if key1 != key0:
                break
            if bin_sight[b1] is not None:
                min_s = bin_sight[b1] if min_s is None else min(min_s, bin_sight[b1])  # type: ignore[arg-type]
            if bin_rad[b1] is not None:
                min_r = bin_rad[b1] if min_r is None else min(min_r, bin_rad[b1])  # type: ignore[arg-type]
            b1 += 1
        s0 = round(float(bin_edges[b0]), 3)
        s1 = round(float(bin_edges[b1]), 3)
        oz_out.append(
            OvertakingZone(
                s0_m=s0,
                s1_m=s1,
                allow_forward=key0[0],
                allow_backward=key0[1],
                center_marking=key0[2],
                reason=key0[3],
                min_sight_distance_m=(None if min_s is None else round(min_s, 1)),
                min_curve_radius_m=(None if min_r is None else round(min_r, 1)),
                provenance=inf_prov,
            )
        )
        solid_side = "none"
        if key0[2] == "1.1":
            solid_side = "both"
        elif key0[2] == "1.11":
            solid_side = "forward" if not key0[0] else "backward"
        markings.append(
            MarkingZone(
                s0_m=s0,
                s1_m=s1,
                gost_code=key0[2],
                placement="center",
                solid_side=solid_side,
                provenance=inf_prov,
            )
        )
        b0 = b1

    return tuple(oz_out), tuple(markings), False, inf_prov


# --------------------------------------------------------------------------- #
# Turn Restrictions & Maneuver Helpers
# --------------------------------------------------------------------------- #


def _classify_turn_kind(angle_deg: float) -> str:
    """Classify signed turn angle ``(-180, 180]`` (positive = left, negative = right)."""
    a = abs(angle_deg)
    if a <= 25.0:
        return "straight"
    if a > 145.0:
        return "u_turn"
    if angle_deg > 0.0:
        return "slight_left" if a <= 60.0 else "left"
    return "slight_right" if a <= 60.0 else "right"


def _signed_turn_angle_deg(in_vec: tuple[float, float], out_vec: tuple[float, float]) -> float:
    """Signed turn angle in degrees ``(-180, 180]`` from incoming travel ``in_vec`` to ``out_vec``."""
    ix, iy = in_vec
    ox, oy = out_vec
    dot = max(-1.0, min(1.0, ix * ox + iy * oy))
    cross = ix * oy - iy * ox
    return math.degrees(math.atan2(cross, dot))


def _turn_matches_restriction(turn_kind: str, restriction_type: str) -> bool:
    rt = restriction_type.lower()
    if rt.endswith("_straight_on"):
        return turn_kind == "straight"
    if rt.endswith("_left_turn"):
        return turn_kind in {"left", "slight_left"}
    if rt.endswith("_right_turn"):
        return turn_kind in {"right", "slight_right"}
    if rt.endswith("_u_turn"):
        return turn_kind == "u_turn"
    return False


def _lane_allows_turn(lane: LaneSpec, turn_kind: str) -> bool:
    if not lane.turn_allowances:
        return True
    if turn_kind in lane.turn_allowances:
        return True
    if turn_kind == "straight" and "through" in lane.turn_allowances:
        return True
    if turn_kind == "slight_left" and "left" in lane.turn_allowances:
        return True
    if turn_kind == "slight_right" and "right" in lane.turn_allowances:
        return True
    if turn_kind == "u_turn" and ("reverse" in lane.turn_allowances or "left" in lane.turn_allowances):
        return True
    return False


_TURN_KIND_TO_CANONICAL: dict[str, str] = {
    "straight": "through",
    "left": "left",
    "slight_left": "left",
    "right": "right",
    "slight_right": "right",
}


def _reconcile_dir_lanes_for_maneuvers(
    lanes: Sequence[LaneSpec],
    *,
    direction: str,
    avail_dirs: set[str],
    junction_id: str,
    osm_way_id: int,
) -> tuple[list[LaneSpec], bool]:
    """Constrain inferred lane ``turn_allowances`` to maneuvers allowed at ``junction_id``.

    Explicit OSM ``turn:lanes*`` and ``MANUAL_OVERRIDE`` lanes are never altered.
    """
    dir_indices = [idx for idx, ln in enumerate(lanes) if ln.direction == direction]
    if not dir_indices:
        return list(lanes), False

    n_dir = len(dir_indices)
    out = list(lanes)
    changed = False
    reason = f"Reconciled with junction {junction_id} allowed maneuvers {sorted(avail_dirs)}"
    new_prov = RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, reason, osm_way_id)

    for rank, idx in enumerate(dir_indices):
        ln = out[idx]
        if ln.turn_provenance is not None and ln.turn_provenance.confidence != ConfidenceLevel.INFERRED:
            continue
        if not avail_dirs:
            new_allow: tuple[str, ...] = ()
        elif n_dir == 1:
            new_allow = tuple(d for d in ("left", "through", "right") if d in avail_dirs)
        elif avail_dirs == {"left", "through", "right"}:
            if rank == 0:
                new_allow = ("left", "through")
            elif rank == n_dir - 1:
                new_allow = ("through", "right")
            else:
                new_allow = ("through",)
        elif avail_dirs == {"through"}:
            new_allow = ("through",)
        elif avail_dirs == {"left"}:
            new_allow = ("left",)
        elif avail_dirs == {"right"}:
            new_allow = ("right",)
        elif avail_dirs == {"left", "through"}:
            new_allow = ("left", "through") if rank == 0 else ("through",)
        elif avail_dirs == {"through", "right"}:
            new_allow = ("through", "right") if rank == n_dir - 1 else ("through",)
        elif avail_dirs == {"left", "right"}:
            if rank == 0:
                new_allow = ("left",)
            elif rank == n_dir - 1:
                new_allow = ("right",)
            else:
                new_allow = ("left",) if rank * 2 < n_dir else ("right",)
        else:  # pragma: no cover - defensive
            new_allow = tuple(d for d in ("left", "through", "right") if d in avail_dirs)

        if new_allow != ln.turn_allowances:
            out[idx] = replace(ln, turn_allowances=new_allow, turn_provenance=new_prov)
            changed = True

    return out, changed


def _segments_cross_2d(
    a0: tuple[float, float],
    a1: tuple[float, float],
    b0: tuple[float, float],
    b1: tuple[float, float],
) -> tuple[float, float] | None:
    """Return intersection XY if open segments ``a0->a1`` and ``b0->b1`` cross."""
    ax, ay = a0
    bx, by = a1
    cx, cy = b0
    dx, dy = b1
    rx, ry = bx - ax, by - ay
    sx, sy = dx - cx, dy - cy
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-9:
        return None
    qpx, qpy = cx - ax, cy - ay
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * ry - qpy * rx) / denom
    if 0.05 < t < 0.95 and 0.05 < u < 0.95:
        return (ax + t * rx, ay + t * ry)
    return None


# --------------------------------------------------------------------------- #
# Main Builder
# --------------------------------------------------------------------------- #


def build_road_network_ir(
    osm: OsmData,
    projection: RegionProjection,
    settings: RoadSettings | None = None,
    *,
    roads: Sequence[Road] | None = None,
    railways: Sequence[Railway] | None = None,
    elevation_sampler: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
    overrides: RuleOverrideSet | Mapping[str, Any] | str | Path | None = None,
    clip_bounds: tuple[float, float, float, float] | None = None,
    buildings: Sequence[Any] | None = None,
    fences: Sequence[Any] | None = None,
    guardrails: Sequence[Any] | None = None,
    include_undrivable: bool = False,
) -> RoadNetworkIR:
    """Build a complete :class:`RoadNetworkIR` from OSM data and optional road/terrain inputs.

    Args:
        osm: Parsed :class:`~ivanovo2beam.osm.types.OsmData` extract.
        projection: Region metric world projection.
        settings: Optional :class:`~ivanovo2beam.config.RoadSettings` for fallback defaults.
        roads: Optional pre-extracted :class:`~ivanovo2beam.roads.network.Road` list
            (used as fallback/hint when an OSM way isn't found or for custom widths).
        railways: Optional pre-extracted railways for level-crossing geometry.
        elevation_sampler: Optional callable ``(n, 2) -> (n,)`` supplying terrain Z
            in metres for vertical crest sight & junction Z coordinates.
        overrides: Optional manual rule overrides (``RuleOverrideSet``, mapping, or
            path to YAML/JSON file).
        clip_bounds: Optional ``(x0, y0, x1, y1)`` world-metre bounds filter.
        buildings: Optional building footprints (with ``.ring``) to reserve in
            :class:`SpatialReservationIndex`.
        fences: Optional fences/barriers (with ``.points`` / ``.ring``) to reserve.
        guardrails: Optional guardrail polylines to reserve.
        include_undrivable: Include footways/paths/steps in ``segments`` when True.

    Returns:
        Populated :class:`RoadNetworkIR`.
    """
    from ivanovo2beam.config import RoadSettings as _RoadSettings

    eff_settings = settings if settings is not None else _RoadSettings()
    if overrides is None:
        override_set = RuleOverrideSet()
    elif isinstance(overrides, RuleOverrideSet):
        override_set = overrides
    elif isinstance(overrides, (str, Path)):
        override_set = load_rule_overrides(overrides)
    elif isinstance(overrides, Mapping):
        override_set = parse_rule_overrides(overrides)
    else:
        raise TypeError(f"Unsupported overrides type: {type(overrides).__name__}")

    # Pre-index Road objects by osm_id if supplied
    road_hint_by_id: dict[int, Road] = {r.osm_id: r for r in roads} if roads else {}

    # 1. Settlement polygons & STRtree
    settlements = _extract_settlement_zones(osm, projection)
    settlement_polys = [Polygon(s.polygon_xy) for s in settlements if len(s.polygon_xy) >= 3]
    settlement_tree = STRtree(settlement_polys) if settlement_polys else None

    def _lookup_settlement(x: float, y: float) -> SettlementZoneIR | None:
        if settlement_tree is None:
            return None
        pt = Point(x, y)
        hits = []
        for idx in settlement_tree.query(pt):
            i = int(idx)
            if settlement_polys[i].covers(pt):
                hits.append(settlements[i])
        if not hits:
            return None
        hits.sort(key=lambda s: _polygon_area_xy(s.polygon_xy))
        return hits[0]

    # 2. Collect candidate highway ways & split topological junction nodes
    candidate_ways: list[tuple[OsmWay, RoadClassSpec]] = []
    node_way_count: dict[int, int] = {}
    node_endpoint_count: dict[int, int] = {}

    for way in osm.ways:
        highway = way.tags.get("highway")
        if not highway:
            continue
        spec = eff_settings.spec_for(highway)
        if spec is None:
            continue
        if not spec.drivable and not include_undrivable:
            continue
        valid_nodes = [nid for nid in way.nodes if nid in osm.nodes]
        if len(valid_nodes) < 2:
            continue
        if clip_bounds is not None:
            x0, y0, x1, y1 = clip_bounds
            coords = [projection.geo_to_world(*osm.nodes[nid]) for nid in valid_nodes]
            if not any(x0 <= px <= x1 and y0 <= py <= y1 for px, py in coords):
                continue
        candidate_ways.append((way, spec))
        if spec.drivable:
            for nid in set(valid_nodes):
                node_way_count[nid] = node_way_count.get(nid, 0) + 1
            node_endpoint_count[valid_nodes[0]] = node_endpoint_count.get(valid_nodes[0], 0) + 1
            node_endpoint_count[valid_nodes[-1]] = node_endpoint_count.get(valid_nodes[-1], 0) + 1

    # Nodes where an interior vertex must split the way into graph edges:
    # - shared by >= 2 drivable ways when not purely an endpoint join (interior T-junction/split)
    # - level crossings or restriction via nodes
    split_nodes: set[int] = set()
    for nid, cnt in node_way_count.items():
        if cnt >= 2:
            # If every use is an endpoint and cnt == 2, no interior split needed; otherwise split!
            if cnt >= 3 or node_endpoint_count.get(nid, 0) < cnt:
                split_nodes.add(nid)
    for nid, ntags in osm.node_tags.items():
        if (
            ntags.get("railway") == "level_crossing"
            or ntags.get("highway") == "traffic_signals"
            or ntags.get("crossing") == "traffic_signals"
        ):
            if node_way_count.get(nid, 0) >= 1:
                split_nodes.add(nid)
    for rel in osm.relations:
        if rel.type == "restriction":
            for mtype, ref, role in rel.members:
                if mtype == "node" and role == "via":
                    split_nodes.add(ref)

    # 3. Pre-collect OSM point features (crossings, bus stops, rail crossings, traffic signals)
    #    and route relations. Parts of улица Куконковых carry the current
    #    regional number only on the road relation, not the individual ways.
    shuya_route_ways: set[int] = set()
    trolleybus_routes_by_way: dict[int, set[str]] = {}
    for rel in osm.relations:
        route = (rel.tags.get("route") or "").strip().lower()
        if route == "road" and rel.tags.get("ref") == _SHUYA_ROUTE:
            shuya_route_ways.update(ref_id for mtype, ref_id, _ in rel.members if mtype == "way")
        elif route == "trolleybus":
            r_label = (rel.tags.get("ref") or rel.tags.get("name") or f"rel{rel.id}").strip()
            for mtype, ref_id, _ in rel.members:
                if mtype == "way":
                    trolleybus_routes_by_way.setdefault(ref_id, set()).add(r_label)

    crossing_nodes: list[tuple[int, float, float, dict[str, str]]] = []
    bus_stop_nodes: list[tuple[int, float, float, dict[str, str]]] = []
    level_crossing_nodes: list[tuple[int, float, float, dict[str, str]]] = []
    signal_nodes: list[tuple[int, float, float, dict[str, str]]] = []
    give_way_nodes: set[int] = set()
    stop_sign_nodes: set[int] = set()

    for nid, ntags in osm.node_tags.items():
        lon_lat = osm.nodes.get(nid)
        if lon_lat is None:
            continue
        hw = ntags.get("highway", "")
        pt_tag = ntags.get("public_transport", "")
        rw = ntags.get("railway", "")
        wx, wy = projection.geo_to_world(lon_lat[0], lon_lat[1])
        if clip_bounds is not None:
            x0, y0, x1, y1 = clip_bounds
            if not (x0 <= wx <= x1 and y0 <= wy <= y1):
                continue
        if hw == "crossing":
            crossing_nodes.append((nid, wx, wy, dict(ntags)))
        if hw == "bus_stop" or (pt_tag == "platform" and ntags.get("bus") == "yes"):
            bus_stop_nodes.append((nid, wx, wy, dict(ntags)))
        if rw == "level_crossing":
            level_crossing_nodes.append((nid, wx, wy, dict(ntags)))
        if hw == "traffic_signals" or ntags.get("crossing") == "traffic_signals":
            signal_nodes.append((nid, wx, wy, dict(ntags)))
        if hw == "give_way":
            give_way_nodes.add(nid)
        if hw == "stop":
            stop_sign_nodes.add(nid)

    # Also build railway way segments for level crossing heading estimation
    rail_segments_xy: list[tuple[int, NDArray[np.float64]]] = []
    if railways:
        for rw in railways:
            rail_segments_xy.append((rw.osm_id, rw.points))
    else:
        for way in osm.ways:
            if way.tags.get("railway") in {"rail", "light_rail", "tram"}:
                coords = osm.way_coords(way)
                if len(coords) >= 2:
                    lons = np.asarray([c[0] for c in coords], dtype=np.float64)
                    lats = np.asarray([c[1] for c in coords], dtype=np.float64)
                    xs, ys = projection.geo_to_world_array(lons, lats)
                    rail_segments_xy.append((way.id, np.column_stack((xs, ys))))

    # 4. Split candidate ways into graph segments
    raw_segments: list[tuple[str, OsmWay, RoadClassSpec, tuple[int, ...], NDArray[np.float64]]] = []
    for way, spec in candidate_ways:
        valid_nodes = [nid for nid in way.nodes if nid in osm.nodes]
        oneway_tag = (way.tags.get("oneway") or "").strip().lower()
        if oneway_tag == "-1":
            valid_nodes = list(reversed(valid_nodes))

        # Split at interior split_nodes
        chunks: list[list[int]] = []
        curr: list[int] = [valid_nodes[0]]
        for idx_n in range(1, len(valid_nodes)):
            nid = valid_nodes[idx_n]
            curr.append(nid)
            if idx_n < len(valid_nodes) - 1 and nid in split_nodes and len(curr) >= 2:
                chunks.append(curr)
                curr = [nid]
        if len(curr) >= 2:
            chunks.append(curr)

        for part_idx, chunk_nodes in enumerate(chunks):
            seg_id = f"way{way.id}" if len(chunks) == 1 else f"way{way.id}#{part_idx}"
            lons = np.asarray([osm.nodes[nid][0] for nid in chunk_nodes], dtype=np.float64)
            lats = np.asarray([osm.nodes[nid][1] for nid in chunk_nodes], dtype=np.float64)
            xs, ys = projection.geo_to_world_array(lons, lats)
            pts_xy = np.column_stack((xs, ys))
            # Filter consecutive zero-length nodes safely while keeping endpoint node IDs aligned
            keep = [0]
            for k in range(1, len(chunk_nodes)):
                if k == len(chunk_nodes) - 1 or math.hypot(float(pts_xy[k, 0] - pts_xy[keep[-1], 0]), float(pts_xy[k, 1] - pts_xy[keep[-1], 1])) > 1e-4:
                    keep.append(k)
            if len(keep) < 2:
                continue
            kept_nodes = tuple(chunk_nodes[k] for k in keep)
            kept_xy = pts_xy[keep]
            if float(np.hypot(*np.diff(kept_xy, axis=0).T).sum()) < 0.25:
                continue
            raw_segments.append((seg_id, way, spec, kept_nodes, kept_xy))

    # Count degree of segment endpoints so we know which segment ends hit junctions
    seg_end_degree: dict[int, int] = {}
    for _, _, spec, node_ids, _ in raw_segments:
        if not spec.drivable:
            continue
        seg_end_degree[node_ids[0]] = seg_end_degree.get(node_ids[0], 0) + 1
        seg_end_degree[node_ids[-1]] = seg_end_degree.get(node_ids[-1], 0) + 1

    # Helper to attach OSM node features (crossings, bus stops, rail crossings) onto nearest segment
    seg_cell_m = 64.0
    seg_grid_tmp: dict[tuple[int, int], list[int]] = {}
    for s_idx, (_, _, spec, _, pts_xy) in enumerate(raw_segments):
        if not spec.drivable:
            continue
        gx0 = math.floor(float(pts_xy[:, 0].min()) / seg_cell_m)
        gx1 = math.floor(float(pts_xy[:, 0].max()) / seg_cell_m)
        gy0 = math.floor(float(pts_xy[:, 1].min()) / seg_cell_m)
        gy1 = math.floor(float(pts_xy[:, 1].max()) / seg_cell_m)
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                seg_grid_tmp.setdefault((gx, gy), []).append(s_idx)

    seg_cums = [_polyline_cum_len(pts_xy)[1] for _, _, _, _, pts_xy in raw_segments]

    def _find_nearest_segment(x: float, y: float, max_dist_m: float = 28.0) -> tuple[int, float, float, float, float, float] | None:
        cx_cell, cy_cell = math.floor(x / seg_cell_m), math.floor(y / seg_cell_m)
        best: tuple[float, int, float, float, float, float, float] | None = None
        seen: set[int] = set()
        for gx in range(cx_cell - 1, cx_cell + 2):
            for gy in range(cy_cell - 1, cy_cell + 2):
                for s_idx in seg_grid_tmp.get((gx, gy), ()):
                    if s_idx in seen:
                        continue
                    seen.add(s_idx)
                    pts_xy = raw_segments[s_idx][4]
                    d, s_m, px, py, tx, ty = _project_point_to_polyline(x, y, pts_xy, seg_cums[s_idx])
                    if d <= max_dist_m and (best is None or d < best[0]):
                        best = (d, s_idx, s_m, px, py, tx, ty)
        if best is None:
            return None
        return best[1], best[2], best[3], best[4], best[5], best[6]

    seg_crosswalk_s: dict[int, list[float]] = {}
    seg_rail_s: dict[int, list[float]] = {}
    crossing_to_seg: dict[int, tuple[int, float, float, float, float, float]] = {}
    rail_to_seg: dict[int, tuple[int, float, float, float, float, float]] = {}

    for nid, wx, wy, _ in crossing_nodes:
        hit = _find_nearest_segment(wx, wy, max_dist_m=15.0)
        if hit is not None:
            s_idx, s_m, px, py, tx, ty = hit
            seg_crosswalk_s.setdefault(s_idx, []).append(s_m)
            crossing_to_seg[nid] = hit

    for nid, wx, wy, _ in level_crossing_nodes:
        # Prefer segment directly containing node nid
        matched_idx: int | None = None
        for s_idx, (_, _, spec, node_ids, _) in enumerate(raw_segments):
            if spec.drivable and nid in node_ids:
                matched_idx = s_idx
                break
        if matched_idx is not None:
            d, s_m, px, py, tx, ty = _project_point_to_polyline(wx, wy, raw_segments[matched_idx][4], seg_cums[matched_idx])
            seg_rail_s.setdefault(matched_idx, []).append(s_m)
            rail_to_seg[nid] = (matched_idx, s_m, px, py, tx, ty)
        else:
            hit = _find_nearest_segment(wx, wy, max_dist_m=15.0)
            if hit is not None:
                s_idx, s_m, px, py, tx, ty = hit
                seg_rail_s.setdefault(s_idx, []).append(s_m)
                rail_to_seg[nid] = hit

    # 5. Build RoadSegmentIR instances
    segments: list[RoadSegmentIR] = []
    traffic_rules: list[TrafficRuleIR] = []
    rule_seq = 0

    def _next_rule_id(prefix: str) -> str:
        nonlocal rule_seq
        rule_seq += 1
        return f"{prefix}_{rule_seq}"

    for s_idx, (seg_id, way, spec, node_ids, pts_xy) in enumerate(raw_segments):
        tags = way.tags
        highway = tags["highway"]
        length_m = float(seg_cums[s_idx][-1])
        pts_z: NDArray[np.float64] | None = None
        if elevation_sampler is not None:
            z_vals = np.asarray(elevation_sampler(pts_xy), dtype=np.float64)
            if z_vals.shape[0] == pts_xy.shape[0] and np.all(np.isfinite(z_vals)):
                pts_z = z_vals

        override = override_set.for_segment(seg_id, way.id)
        prov: dict[str, RuleProvenance] = {}

        # Surface & paved (respect coherent street surface from Road hint when harmonized)
        raw_surface = tags.get("surface")
        hint = road_hint_by_id.get(way.id)
        if hint is not None and hint.surface_provenance in {"coherent_inferred", "coherent_smoothed"} and hint.surface:
            surface = hint.surface.strip().lower()
            paved = surface not in _UNPAVED_SURFACES and highway not in {"track", "path"}
            prov["surface"] = RuleProvenance(
                "surface_coherence",
                ConfidenceLevel.INFERRED,
                f"Coherent street surface={surface} ({hint.surface_provenance})",
                way.id,
                {"surface": raw_surface} if raw_surface else {},
            )
        elif raw_surface:
            surface = raw_surface.strip().lower()
            paved = surface not in _UNPAVED_SURFACES
            prov["surface"] = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, f"surface={surface}", way.id, {"surface": raw_surface})
        else:
            surface = _DEFAULT_SURFACE_BY_HIGHWAY.get(highway, spec.surface).strip().lower()
            paved = surface not in _UNPAVED_SURFACES and highway not in {"track", "path"}
            prov["surface"] = RuleProvenance("road_class_default", ConfidenceLevel.INFERRED, f"Default surface={surface} for highway={highway}", way.id)

        access = (tags.get("access") or "").strip().lower()
        service = (tags.get("service") or "").strip().lower()
        bridge = _is_truthy(tags.get("bridge")) or (tags.get("bridge") or "").strip().lower() in {"viaduct", "boardwalk"}
        tunnel = _is_truthy(tags.get("tunnel")) or (tags.get("tunnel") or "").strip().lower() in {"culvert", "building_passage"}
        layer = _parse_int(tags.get("layer")) or 0
        roundabout = (tags.get("junction") or "").strip().lower() in {"roundabout", "circular"}

        # Oneway
        oneway_raw = (tags.get("oneway") or "").strip().lower()
        if override is not None and override.oneway is not None:
            oneway = override.oneway
            prov["oneway"] = RuleProvenance("manual_override", ConfidenceLevel.MANUAL_OVERRIDE, override.reason, way.id)
        elif oneway_raw in _TRUTHY or oneway_raw == "-1":
            oneway = True
            prov["oneway"] = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, f"oneway={oneway_raw}", way.id, {"oneway": oneway_raw})
        elif oneway_raw in _FALSY:
            oneway = False
            prov["oneway"] = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, f"oneway={oneway_raw}", way.id, {"oneway": oneway_raw})
        elif roundabout or highway in {"motorway", "motorway_link"}:
            oneway = True
            prov["oneway"] = RuleProvenance("osm_convention", ConfidenceLevel.INFERRED, "Roundabouts and motorways default to oneway", way.id)
        else:
            oneway = False
            prov["oneway"] = RuleProvenance("osm_convention", ConfidenceLevel.INFERRED, "Two-way default when oneway tag absent", way.id)

        # Settlement enclosure (check midpoint + endpoints)
        mid_x, mid_y, _, _ = _sample_polyline(pts_xy, seg_cums[s_idx], length_m * 0.5)
        settlement = _lookup_settlement(mid_x, mid_y) or _lookup_settlement(float(pts_xy[0, 0]), float(pts_xy[0, 1])) or _lookup_settlement(float(pts_xy[-1, 0]), float(pts_xy[-1, 1]))
        in_settlement = settlement is not None and settlement.is_white_sign
        settlement_name = settlement.name if settlement is not None else ""
        settlement_kind = settlement.place_kind if settlement is not None else ""

        # Speed limit (manual override -> explicit maxspeed / RU:zone -> settlement polygon / rural PDD)
        if override is not None and override.speed_limit_kph is not None:
            speed_kph = float(override.speed_limit_kph)
            prov["speed_limit_kph"] = RuleProvenance("manual_override", ConfidenceLevel.MANUAL_OVERRIDE, override.reason, way.id)
        else:
            parsed_speed, sp_source, sp_conf = _parse_maxspeed_tag(tags.get("maxspeed"))
            if parsed_speed is not None:
                speed_kph = parsed_speed
                prov["speed_limit_kph"] = RuleProvenance(
                    sp_source,
                    sp_conf,
                    f"Explicit OSM maxspeed={tags['maxspeed']}",
                    way.id,
                    {"maxspeed": tags["maxspeed"]},
                )
            elif highway == "living_street" or service in _COURTYARD_SERVICES:
                speed_kph = 20.0
                prov["speed_limit_kph"] = RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "PDD 10.2 residential/courtyard zone 20 km/h", way.id)
            elif highway == "motorway":
                speed_kph = 110.0
                prov["speed_limit_kph"] = RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "PDD 10.3 motorway 110 km/h", way.id)
            elif in_settlement:
                speed_kph = 60.0
                prov["speed_limit_kph"] = RuleProvenance(
                    "settlement_polygon",
                    ConfidenceLevel.INFERRED,
                    f"Inside settlement '{settlement_name}' (PDD 10.2 -> 60 km/h)",
                    way.id,
                )
            elif not paved:
                speed_kph = float(spec.speed_kph)
                prov["speed_limit_kph"] = RuleProvenance("road_class_default", ConfidenceLevel.INFERRED, f"Unpaved default {speed_kph:.0f} km/h", way.id)
            else:
                speed_kph = 90.0
                prov["speed_limit_kph"] = RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "Outside settlement paved rural road (PDD 10.3 -> 90 km/h)", way.id)

        # Lanes (forward / backward)
        turn_all = _parse_turn_lanes(tags.get("turn:lanes"))
        turn_fwd = _parse_turn_lanes(tags.get("turn:lanes:forward"))
        turn_bwd = _parse_turn_lanes(tags.get("turn:lanes:backward"))
        chg_all = _parse_change_lanes(tags.get("change:lanes"))
        chg_fwd = _parse_change_lanes(tags.get("change:lanes:forward"))
        chg_bwd = _parse_change_lanes(tags.get("change:lanes:backward"))

        raw_lanes = _parse_positive_int(tags.get("lanes"))
        raw_lf = _parse_positive_int(tags.get("lanes:forward"))
        raw_lb = _parse_positive_int(tags.get("lanes:backward"))

        if override is not None and (override.lanes_forward is not None or override.lanes_backward is not None):
            lanes_fwd = override.lanes_forward if override.lanes_forward is not None else (1 if oneway else 1)
            lanes_bwd = 0 if oneway else (override.lanes_backward if override.lanes_backward is not None else 1)
            prov["lanes"] = RuleProvenance("manual_override", ConfidenceLevel.MANUAL_OVERRIDE, override.reason, way.id)
        elif oneway:
            oneway_lf = (raw_lb if raw_lb is not None else raw_lf) if oneway_raw == "-1" else raw_lf
            oneway_turn = (turn_bwd if turn_bwd is not None else (turn_fwd or turn_all)) if oneway_raw == "-1" else (turn_fwd or turn_all)
            if oneway_lf is not None:
                lanes_fwd = oneway_lf
                prov["lanes"] = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, f"oneway lanes_forward={oneway_lf}", way.id)
            elif raw_lanes is not None:
                lanes_fwd = raw_lanes
                prov["lanes"] = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, f"oneway lanes={raw_lanes}", way.id, {"lanes": tags["lanes"]})
            elif oneway_turn is not None:
                lanes_fwd = len(oneway_turn)
                prov["lanes"] = RuleProvenance("osm_tag", ConfidenceLevel.INFERRED, "Inferred oneway lane count from turn:lanes", way.id)
            else:
                lanes_fwd = 1 if (highway.endswith("_link") or roundabout or highway in {"service", "residential", "track"}) else max(1, spec.lanes // 2)
                prov["lanes"] = RuleProvenance("road_class_default", ConfidenceLevel.INFERRED, f"Inferred oneway lanes_forward={lanes_fwd}", way.id)
            lanes_bwd = 0
        else:
            if raw_lf is not None and raw_lb is not None:
                lanes_fwd, lanes_bwd = raw_lf, raw_lb
                prov["lanes"] = RuleProvenance(
                    "osm_tag",
                    ConfidenceLevel.EXPLICIT,
                    f"Explicit lanes:forward={raw_lf}, lanes:backward={raw_lb}",
                    way.id,
                    {"lanes:forward": tags["lanes:forward"], "lanes:backward": tags["lanes:backward"]},
                )
            elif raw_lf is not None:
                lanes_fwd = raw_lf
                lanes_bwd = max(1, (raw_lanes - raw_lf) if raw_lanes is not None else raw_lf)
                prov["lanes"] = RuleProvenance("osm_tag", ConfidenceLevel.INFERRED, f"lanes:forward={raw_lf} explicit; lanes:backward={lanes_bwd} inferred", way.id)
            elif raw_lb is not None:
                lanes_bwd = raw_lb
                lanes_fwd = max(1, (raw_lanes - raw_lb) if raw_lanes is not None else raw_lb)
                prov["lanes"] = RuleProvenance("osm_tag", ConfidenceLevel.INFERRED, f"lanes:backward={raw_lb} explicit; lanes:forward={lanes_fwd} inferred", way.id)
            elif raw_lanes is not None:
                if raw_lanes == 1:
                    lanes_fwd, lanes_bwd = 1, 0  # single bidirectional shared lane
                elif turn_fwd is not None and turn_bwd is not None and len(turn_fwd) + len(turn_bwd) == raw_lanes:
                    lanes_fwd, lanes_bwd = len(turn_fwd), len(turn_bwd)
                else:
                    lanes_fwd = raw_lanes - raw_lanes // 2
                    lanes_bwd = raw_lanes // 2
                prov["lanes"] = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT if raw_lanes % 2 == 0 else ConfidenceLevel.INFERRED, f"lanes={raw_lanes} split {lanes_fwd}+{lanes_bwd}", way.id, {"lanes": tags["lanes"]})
            elif turn_fwd is not None or turn_bwd is not None:
                lanes_fwd = len(turn_fwd) if turn_fwd is not None else max(1, spec.lanes - spec.lanes // 2)
                lanes_bwd = len(turn_bwd) if turn_bwd is not None else max(1, spec.lanes // 2)
                prov["lanes"] = RuleProvenance(
                    "osm_tag",
                    ConfidenceLevel.INFERRED,
                    f"Inferred asymmetric lanes={lanes_fwd}+{lanes_bwd} from turn:lanes:forward/backward",
                    way.id,
                )
            else:
                lanes_fwd = max(1, spec.lanes - spec.lanes // 2)
                lanes_bwd = max(0, spec.lanes // 2) if spec.lanes >= 2 else 0
                prov["lanes"] = RuleProvenance("road_class_default", ConfidenceLevel.INFERRED, f"Default lanes={lanes_fwd}+{lanes_bwd} for {highway}", way.id)

        total_lane_slots = max(1, lanes_fwd + lanes_bwd)

        # Role classification
        if override is not None and override.role is not None:
            role = override.role
            prov["role"] = RuleProvenance("manual_override", ConfidenceLevel.MANUAL_OVERRIDE, override.reason, way.id)
        elif not paved or highway in {"track", "path"}:
            role = RoadRole.UNPAVED.value
            prov["role"] = RuleProvenance("road_class", ConfidenceLevel.INFERRED, "Unpaved road surface/class", way.id)
        elif highway.endswith("_link") or (oneway and total_lane_slots == 1 and highway in {"motorway", "trunk", "primary"} and length_m < 250.0):
            role = RoadRole.RAMP.value
            prov["role"] = RuleProvenance("road_class", ConfidenceLevel.INFERRED, "Slip/split ramp or _link", way.id)
        elif highway in {"motorway", "trunk"}:
            role = RoadRole.HIGHWAY.value
            prov["role"] = RuleProvenance("road_class", ConfidenceLevel.INFERRED, f"highway={highway}", way.id)
        elif highway == "primary":
            role = RoadRole.ARTERIAL.value
            prov["role"] = RuleProvenance("road_class", ConfidenceLevel.INFERRED, "primary arterial", way.id)
        elif highway == "secondary":
            role = RoadRole.COLLECTOR.value
            prov["role"] = RuleProvenance("road_class", ConfidenceLevel.INFERRED, "secondary collector", way.id)
        elif highway in {"tertiary", "unclassified"}:
            role = RoadRole.URBAN_STREET.value if in_settlement else RoadRole.COLLECTOR.value
            prov["role"] = RuleProvenance("road_class", ConfidenceLevel.INFERRED, f"{highway} ({'urban' if in_settlement else 'rural'})", way.id)
        elif highway in {"residential", "living_street"}:
            role = RoadRole.RESIDENTIAL.value
            prov["role"] = RuleProvenance("road_class", ConfidenceLevel.INFERRED, f"highway={highway}", way.id)
        else:
            role = RoadRole.SERVICE_DRIVEWAY.value
            prov["role"] = RuleProvenance("road_class", ConfidenceLevel.INFERRED, f"highway={highway}", way.id)

        # Width resolution (fixes 1-lane oneway primary split ballooning to 10 m)
        lane_w_nom = _HIGHWAY_LANE_WIDTH_M if role in {RoadRole.HIGHWAY.value, RoadRole.ARTERIAL.value, RoadRole.RAMP.value} else (_URBAN_LANE_WIDTH_M if paved else _MINOR_LANE_WIDTH_M)
        raw_width = _parse_width_m(tags.get("width"))
        if override is not None and override.width_m is not None:
            width_m = float(override.width_m)
            prov["width_m"] = RuleProvenance("manual_override", ConfidenceLevel.MANUAL_OVERRIDE, override.reason, way.id)
        elif raw_width is not None:
            width_m = raw_width
            prov["width_m"] = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, f"width={tags['width']}", way.id, {"width": tags["width"]})
        elif oneway:
            min_oneway = 4.5 if highway in {"motorway", "trunk", "primary", "secondary"} else 3.75
            width_m = max(min_oneway, total_lane_slots * lane_w_nom + (0.75 if total_lane_slots == 1 else 0.0))
            prov["width_m"] = RuleProvenance("lane_geometry", ConfidenceLevel.INFERRED, f"Oneway width from {total_lane_slots} lanes", way.id)
        else:
            hint = road_hint_by_id.get(way.id)
            if hint is not None and raw_lanes is None and raw_lf is None and raw_lb is None:
                width_m = hint.width_m
            else:
                class_w = _DEFAULT_WIDTH_BY_HIGHWAY.get(highway, spec.width_m)
                width_m = max(class_w, total_lane_slots * lane_w_nom)
            prov["width_m"] = RuleProvenance("lane_geometry", ConfidenceLevel.INFERRED, f"Two-way width from class/lanes ({total_lane_slots})", way.id)

        divided = _is_truthy(tags.get("dual_carriageway")) or _is_truthy(tags.get("divider")) or (not oneway and lanes_fwd >= 2 and lanes_bwd >= 2)
        prov["divided"] = RuleProvenance(
            "osm_tag" if ("dual_carriageway" in tags or "divider" in tags) else "pdd_rf",
            ConfidenceLevel.EXPLICIT if ("dual_carriageway" in tags or "divider" in tags) else ConfidenceLevel.INFERRED,
            "Explicit divider tag" if ("dual_carriageway" in tags or "divider" in tags) else ("4+ lane two-way divided by 1.3" if divided else "Undivided"),
            way.id,
        )

        # Overtaking & Marking zones
        has_start_junc = seg_end_degree.get(node_ids[0], 0) >= 3
        has_end_junc = seg_end_degree.get(node_ids[-1], 0) >= 3
        suppress_flag = service in _COURTYARD_SERVICES or access in {"private", "no"}
        overtaking_zones, marking_zones, markings_suppressed, mark_prov = _compute_overtaking_and_markings(
            osm_way_id=way.id,
            raw_tags=tags,
            pts_xy=pts_xy,
            pts_z=pts_z,
            length_m=length_m,
            highway=highway,
            role=role,
            paved=paved,
            drivable=spec.drivable,
            bridge=bridge,
            oneway=oneway,
            roundabout=roundabout,
            lanes_forward=lanes_fwd,
            lanes_backward=lanes_bwd,
            width_m=width_m,
            speed_limit_kph=speed_kph,
            in_settlement=in_settlement,
            has_start_junction=has_start_junc,
            has_end_junction=has_end_junc,
            crosswalk_s_positions=seg_crosswalk_s.get(s_idx, ()),
            rail_s_positions=seg_rail_s.get(s_idx, ()),
            suppress_markings=suppress_flag,
            override=override,
        )
        prov["markings"] = mark_prov

        # Build per-lane specs
        actual_lane_w = width_m / float(total_lane_slots)
        lane_specs: list[LaneSpec] = []
        center_is_solid = any(oz.center_marking in {"1.1", "1.3"} for oz in overtaking_zones)
        bus_all = _parse_bus_lanes(tags.get("bus:lanes") or tags.get("psv:lanes"))
        bus_fwd = _parse_bus_lanes(tags.get("bus:lanes:forward") or tags.get("psv:lanes:forward"))
        bus_bwd = _parse_bus_lanes(tags.get("bus:lanes:backward") or tags.get("psv:lanes:backward"))
        extra_bus_markings: list[MarkingZone] = []

        if not oneway and lanes_fwd == 1 and lanes_bwd == 0:
            # 1-lane bidirectional shared road
            t_allow = turn_all[0] if turn_all and len(turn_all) >= 1 else ("left", "through", "right")
            t_prov = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, "turn:lanes", way.id) if turn_all else RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "Bidirectional single lane", way.id)
            c_left, c_right = chg_all[0] if chg_all and len(chg_all) >= 1 else (False, False)
            c_prov = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, "change:lanes", way.id) if chg_all else RuleProvenance("gost_r_52289", ConfidenceLevel.INFERRED, "Single shared lane", way.id)
            lane_specs.append(
                LaneSpec(
                    index=0,
                    direction_index=0,
                    direction=LaneDirection.BIDIRECTIONAL.value,
                    turn_allowances=t_allow,
                    speed_limit_kph=speed_kph,
                    width_m=actual_lane_w,
                    can_change_left=c_left,
                    can_change_right=c_right,
                    provenance=prov["lanes"],
                    turn_provenance=t_prov,
                    change_provenance=c_prov,
                    is_bus_lane=(bus_all[0] if bus_all else False),
                )
            )
        else:
            # Forward lanes (leftmost=0 -> rightmost=lanes_fwd-1)
            if oneway and oneway_raw == "-1":
                fwd_turns_src = turn_bwd if turn_bwd is not None else (turn_fwd if turn_fwd is not None else turn_all)
                fwd_chg_src = chg_bwd if chg_bwd is not None else (chg_fwd if chg_fwd is not None else chg_all)
                fwd_bus_src = bus_bwd if bus_bwd is not None else (bus_fwd if bus_fwd is not None else bus_all)
            else:
                fwd_turns_src = turn_fwd if turn_fwd is not None else (turn_all if oneway else None)
                fwd_chg_src = chg_fwd if chg_fwd is not None else (chg_all if oneway else None)
                fwd_bus_src = bus_fwd if bus_fwd is not None else (bus_all if oneway else None)
            for li in range(lanes_fwd):
                if fwd_turns_src is not None and li < len(fwd_turns_src) and fwd_turns_src[li]:
                    t_allow = fwd_turns_src[li]
                    t_prov = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, "turn:lanes", way.id)
                elif lanes_fwd == 1:
                    t_allow = ("left", "through", "right")
                    t_prov = RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "Single forward lane allows all turns unless restricted", way.id)
                elif li == 0:
                    t_allow = ("left", "through")
                    t_prov = RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "Leftmost lane default (PDD 8.5)", way.id)
                elif li == lanes_fwd - 1:
                    t_allow = ("through", "right")
                    t_prov = RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "Rightmost lane default (PDD 8.5)", way.id)
                else:
                    t_allow = ("through",)
                    t_prov = RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "Interior through lane", way.id)

                if fwd_chg_src is not None and li < len(fwd_chg_src):
                    c_left, c_right = fwd_chg_src[li]
                    c_prov = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, "change:lanes", way.id)
                else:
                    c_left = (li > 0) and not markings_suppressed
                    if not oneway and li == 0 and not center_is_solid and not markings_suppressed:
                        c_left = any(oz.allow_forward for oz in overtaking_zones)
                    c_right = (li < lanes_fwd - 1) and not markings_suppressed
                    c_prov = RuleProvenance("gost_r_52289", ConfidenceLevel.INFERRED, "Inferred from lane position and center marking", way.id)

                is_bus = bool(fwd_bus_src[li]) if (fwd_bus_src is not None and li < len(fwd_bus_src)) else False
                if is_bus and not markings_suppressed:
                    extra_bus_markings.append(
                        MarkingZone(
                            s0_m=0.0,
                            s1_m=length_m,
                            gost_code="1.23.1",
                            placement="lane_symbol",
                            lane_boundary_index=li,
                            solid_side="none",
                            provenance=RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, "Dedicated bus lane (1.23.1)", way.id),
                        )
                    )

                lane_specs.append(
                    LaneSpec(
                        index=li,
                        direction_index=li,
                        direction=LaneDirection.FORWARD.value,
                        turn_allowances=t_allow,
                        speed_limit_kph=speed_kph,
                        width_m=actual_lane_w,
                        can_change_left=c_left,
                        can_change_right=c_right,
                        provenance=prov["lanes"],
                        turn_provenance=t_prov,
                        change_provenance=c_prov,
                        is_bus_lane=is_bus,
                    )
                )

            # Backward lanes (direction_index 0 = leftmost facing backward)
            for bi in range(lanes_bwd):
                if turn_bwd is not None and bi < len(turn_bwd) and turn_bwd[bi]:
                    t_allow = turn_bwd[bi]
                    t_prov = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, "turn:lanes:backward", way.id)
                elif lanes_bwd == 1:
                    t_allow = ("left", "through", "right")
                    t_prov = RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "Single backward lane allows all turns unless restricted", way.id)
                elif bi == 0:
                    t_allow = ("left", "through")
                    t_prov = RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "Leftmost backward lane default (PDD 8.5)", way.id)
                elif bi == lanes_bwd - 1:
                    t_allow = ("through", "right")
                    t_prov = RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "Rightmost backward lane default (PDD 8.5)", way.id)
                else:
                    t_allow = ("through",)
                    t_prov = RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "Interior backward through lane", way.id)

                if chg_bwd is not None and bi < len(chg_bwd):
                    c_left, c_right = chg_bwd[bi]
                    c_prov = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, "change:lanes:backward", way.id)
                else:
                    c_left = (bi > 0) and not markings_suppressed
                    if bi == 0 and not center_is_solid and not markings_suppressed:
                        c_left = any(oz.allow_backward for oz in overtaking_zones)
                    c_right = (bi < lanes_bwd - 1) and not markings_suppressed
                    c_prov = RuleProvenance("gost_r_52289", ConfidenceLevel.INFERRED, "Inferred from backward lane position and center marking", way.id)

                is_bus_b = bool(bus_bwd[bi]) if (bus_bwd is not None and bi < len(bus_bwd)) else False
                if is_bus_b and not markings_suppressed:
                    extra_bus_markings.append(
                        MarkingZone(
                            s0_m=0.0,
                            s1_m=length_m,
                            gost_code="1.23.1",
                            placement="lane_symbol",
                            lane_boundary_index=lanes_fwd + bi,
                            solid_side="none",
                            provenance=RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, "Dedicated backward bus lane (1.23.1)", way.id),
                        )
                    )

                lane_specs.append(
                    LaneSpec(
                        index=lanes_fwd + bi,
                        direction_index=bi,
                        direction=LaneDirection.BACKWARD.value,
                        turn_allowances=t_allow,
                        speed_limit_kph=speed_kph,
                        width_m=actual_lane_w,
                        can_change_left=c_left,
                        can_change_right=c_right,
                        provenance=prov["lanes"],
                        turn_provenance=t_prov,
                        change_provenance=c_prov,
                        is_bus_lane=is_bus_b,
                    )
                )

        if extra_bus_markings:
            marking_zones = marking_zones + tuple(extra_bus_markings)

        priority_rank = (
            int(override.priority_rank)
            if override is not None and override.priority_rank is not None
            else _DEFAULT_PRIORITY_BY_HIGHWAY.get(highway, spec.priority)
        )
        road_ref = (tags.get("ref") or "").strip()
        if way.id in shuya_route_ways and (not road_ref or road_ref in _FORMER_SHUYA_REFS):
            road_ref = _SHUYA_ROUTE
        elif not road_ref:
            # The former Р152 also followed roads off today's route (e.g. the
            # Kitovo fork). Never sign those from the historical number alone.
            old_ref = (tags.get("old_ref") or "").strip()
            if old_ref not in _FORMER_SHUYA_REFS:
                road_ref = old_ref
        street_name = (tags.get("name") or "").strip()

        # Street lighting (`lit=*`)
        lit_raw = (tags.get("lit") or "").strip().lower()
        lit_val: bool | None
        if lit_raw in _TRUTHY or lit_raw in {"24/7", "automatic", "sunset-sunrise", "limited"}:
            lit_val = True
            prov["lit"] = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, f"lit={lit_raw}", way.id, {"lit": lit_raw})
        elif lit_raw in _FALSY or lit_raw == "disused":
            lit_val = False
            prov["lit"] = RuleProvenance("osm_tag", ConfidenceLevel.EXPLICIT, f"lit={lit_raw}", way.id, {"lit": lit_raw})
        else:
            lit_val = None

        # Trolleybus overhead catenary (`trolley_wire=*` or member of `route=trolleybus` relation)
        tw_raw = (tags.get("trolley_wire") or "").strip().lower()
        tb_routes = tuple(sorted(trolleybus_routes_by_way.get(way.id, ())))
        has_trolley_wire = (tw_raw in _TRUTHY or tw_raw in {"both", "forward", "backward"}) or (
            bool(tb_routes) and tw_raw not in _FALSY
        )
        if has_trolley_wire:
            prov["trolley_wire"] = RuleProvenance(
                "osm_tag" if tw_raw else "osm_relation",
                ConfidenceLevel.EXPLICIT,
                f"trolley_wire={tw_raw or 'route=trolleybus'}",
                way.id,
                {"trolley_wire": tw_raw} if tw_raw else {},
            )

        seg_ir = RoadSegmentIR(
            segment_id=seg_id,
            osm_way_id=way.id,
            start_node_id=node_ids[0],
            end_node_id=node_ids[-1],
            node_ids=node_ids,
            points_xy=pts_xy,
            points_z=pts_z,
            length_m=length_m,
            highway=highway,
            role=role,
            surface=surface,
            paved=paved,
            drivable=spec.drivable,
            bridge=bridge,
            tunnel=tunnel,
            layer=layer,
            oneway=oneway,
            roundabout=roundabout,
            divided=divided,
            width_m=width_m,
            lanes_forward=lanes_fwd,
            lanes_backward=lanes_bwd,
            lanes=tuple(lane_specs),
            speed_limit_kph=speed_kph,
            overtaking_zones=overtaking_zones,
            marking_zones=marking_zones,
            in_settlement=in_settlement,
            settlement_name=settlement_name,
            settlement_kind=settlement_kind,
            road_ref=road_ref,
            street_name=street_name,
            priority_rank=priority_rank,
            access=access,
            service=service,
            markings_suppressed=markings_suppressed,
            lit=lit_val,
            trolley_wire=has_trolley_wire,
            trolleybus_routes=tb_routes,
            oneway_reversed=(oneway_raw == "-1"),
            provenance=prov,
        )
        segments.append(seg_ir)

        # Emit speed rule
        traffic_rules.append(
            TrafficRuleIR(
                rule_id=_next_rule_id("spd"),
                rule_kind="speed_limit",
                target_id=seg_id,
                s0_m=0.0,
                s1_m=length_m,
                xy=(mid_x, mid_y),
                value=speed_kph,
                sign_codes=(("3.24",) if prov["speed_limit_kph"].confidence == ConfidenceLevel.EXPLICIT else ()),
                provenance=prov["speed_limit_kph"],
            )
        )

    seg_by_id = {s.segment_id: s for s in segments}
    segs_by_way: dict[int, list[RoadSegmentIR]] = {}
    for s in segments:
        segs_by_way.setdefault(s.osm_way_id, []).append(s)

    # 6. Build point features: PedestrianCrossings, BusStops, LevelCrossings
    crosswalks: list[PedestrianCrossingIR] = []
    crosswalk_by_seg_idx: dict[str, list[PedestrianCrossingIR]] = {}
    cw_seq = 0
    for nid, wx, wy, ntags in crossing_nodes:
        hit = crossing_to_seg.get(nid)
        if hit is None:
            continue
        s_idx, s_m, cx, cy, tx, ty = hit
        seg_id = raw_segments[s_idx][0]
        seg = seg_by_id.get(seg_id)
        if seg is None or not seg.drivable:
            continue
        cw_seq += 1
        cw_type = (ntags.get("crossing") or "uncontrolled").strip().lower()
        mark_tag = (ntags.get("crossing:markings") or "").strip().lower()
        has_signals = cw_type == "traffic_signals"
        has_zebra = seg.paved and (mark_tag not in {"no", "none"}) and (cw_type != "unmarked")
        gost_code = "1.14.2" if (has_zebra and seg.total_lanes >= 4) else ("1.14.1" if has_zebra else "")
        signs = ("5.19.1", "5.19.2") if (has_zebra or has_signals) else ()
        nx, ny = -ty, tx
        cw_half_l = 2.0  # 4 m crosswalk stripe length along road
        cw_half_w = seg.half_width_m
        poly = (
            (cx - cw_half_l * tx - cw_half_w * nx, cy - cw_half_l * ty - cw_half_w * ny),
            (cx + cw_half_l * tx - cw_half_w * nx, cy + cw_half_l * ty - cw_half_w * ny),
            (cx + cw_half_l * tx + cw_half_w * nx, cy + cw_half_l * ty + cw_half_w * ny),
            (cx - cw_half_l * tx + cw_half_w * nx, cy - cw_half_l * ty + cw_half_w * ny),
        )
        cw_ir = PedestrianCrossingIR(
            crossing_id=f"cw_{nid}",
            osm_node_id=nid,
            segment_id=seg.segment_id,
            s_m=s_m,
            xy=(cx, cy),
            heading_xy=(tx, ty),
            width_m=4.0,
            crossing_type=cw_type,
            has_zebra=has_zebra,
            has_signals=has_signals,
            gost_code=gost_code,
            sign_codes=signs,
            polygon_xy=poly,
            provenance=RuleProvenance("osm_node", ConfidenceLevel.EXPLICIT, f"crossing={cw_type}", nid, ntags),
        )
        crosswalks.append(cw_ir)
        crosswalk_by_seg_idx.setdefault(seg.segment_id, []).append(cw_ir)
        traffic_rules.append(
            TrafficRuleIR(
                rule_id=_next_rule_id("cw"),
                rule_kind="crossing",
                target_id=seg.segment_id,
                s0_m=max(0.0, s_m - 2.0),
                s1_m=min(seg.length_m, s_m + 2.0),
                xy=(cx, cy),
                value=cw_type,
                sign_codes=signs,
                marking_codes=(gost_code,) if gost_code else (),
                provenance=cw_ir.provenance,
            )
        )

    bus_stops: list[BusStopIR] = []
    for nid, wx, wy, ntags in bus_stop_nodes:
        hit = _find_nearest_segment(wx, wy, max_dist_m=28.0)
        if hit is None:
            continue
        s_idx, s_m, cx, cy, tx, ty = hit
        seg = seg_by_id.get(raw_segments[s_idx][0])
        if seg is None or not seg.drivable:
            continue
        cross_side = (wx - cx) * (-ty) + (wy - cy) * tx
        side = "left" if cross_side >= 0.0 else "right"
        out_nx, out_ny = (-ty, tx) if side == "left" else (ty, -tx)
        anchor_x = cx + out_nx * (seg.half_width_m + 1.8)
        anchor_y = cy + out_ny * (seg.half_width_m + 1.8)
        has_shelter = _is_truthy(ntags.get("shelter")) or True
        has_bay = seg.role in {RoadRole.HIGHWAY.value, RoadRole.ARTERIAL.value, RoadRole.COLLECTOR.value} and not seg.bridge
        bs_ir = BusStopIR(
            stop_id=f"bus_{nid}",
            osm_node_id=nid,
            segment_id=seg.segment_id,
            s_m=s_m,
            xy=(anchor_x, anchor_y),
            side=side,
            tangent_xy=(tx, ty),
            name=(ntags.get("name") or "").strip(),
            has_shelter=has_shelter,
            has_bay=has_bay,
            sign_code="5.16",
            gost_marking="1.17.1" if seg.paved else "",
            provenance=RuleProvenance("osm_node", ConfidenceLevel.EXPLICIT, "OSM bus_stop/platform", nid, ntags),
        )
        bus_stops.append(bs_ir)
        traffic_rules.append(
            TrafficRuleIR(
                rule_id=_next_rule_id("bus"),
                rule_kind="bus_stop",
                target_id=seg.segment_id,
                s0_m=max(0.0, s_m - 10.0),
                s1_m=min(seg.length_m, s_m + 10.0),
                xy=(anchor_x, anchor_y),
                value=bs_ir.name or "bus_stop",
                sign_codes=("5.16",),
                marking_codes=("1.17.1",) if bs_ir.gost_marking else (),
                provenance=bs_ir.provenance,
            )
        )

    level_crossings: list[LevelCrossingIR] = []
    level_crossing_node_ids: set[int] = set()
    for nid, wx, wy, ntags in level_crossing_nodes:
        hit = rail_to_seg.get(nid)
        if hit is None:
            continue
        s_idx, s_m, cx, cy, tx, ty = hit
        seg = seg_by_id.get(raw_segments[s_idx][0])
        if seg is None:
            continue
        # Find nearest railway polyline for heading
        best_rw_id: int | None = None
        best_rw_d = float("inf")
        rw_tx, rw_ty = -ty, tx
        for rw_id, rpts in rail_segments_xy:
            if rpts.shape[0] < 2:
                continue
            rcum = _polyline_cum_len(rpts)[1]
            rd, _, _, _, rdx, rdy = _project_point_to_polyline(cx, cy, rpts, rcum)
            if rd < best_rw_d:
                best_rw_d = rd
                best_rw_id = rw_id
                rw_tx, rw_ty = rdx, rdy
        has_barrier = _is_truthy(ntags.get("crossing:barrier")) or (ntags.get("crossing:barrier") or "").lower() in {"full", "half", "yes"}
        has_lights = _is_truthy(ntags.get("crossing:light"))
        has_bell = _is_truthy(ntags.get("crossing:bell"))
        tracks = _parse_int(ntags.get("tracks")) or 1
        signs = ["1.1" if has_barrier else "1.2", "1.3.2" if tracks >= 2 else "1.3.1", "1.4.1", "1.4.2", "1.4.3"]
        if not has_barrier and not has_lights:
            signs.append("2.5")
        lc_ir = LevelCrossingIR(
            crossing_id=f"railx_{nid}",
            osm_node_id=nid,
            segment_id=seg.segment_id,
            railway_osm_id=best_rw_id,
            s_m=s_m,
            xy=(cx, cy),
            road_heading_xy=(tx, ty),
            rail_heading_xy=(rw_tx, rw_ty),
            has_barrier=has_barrier,
            has_lights=has_lights,
            has_bell=has_bell,
            track_count=tracks,
            sign_codes=tuple(signs),
            provenance=RuleProvenance("osm_node", ConfidenceLevel.EXPLICIT, "railway=level_crossing", nid, ntags),
        )
        level_crossings.append(lc_ir)
        level_crossing_node_ids.add(nid)
        traffic_rules.append(
            TrafficRuleIR(
                rule_id=_next_rule_id("rail"),
                rule_kind="level_crossing",
                target_id=seg.segment_id,
                s0_m=max(0.0, s_m - 50.0),
                s1_m=min(seg.length_m, s_m + 50.0),
                xy=(cx, cy),
                value={"has_barrier": has_barrier, "tracks": tracks},
                sign_codes=tuple(signs),
                marking_codes=("1.1", "1.12"),
                provenance=lc_ir.provenance,
            )
        )

    # 7. Parse OSM Turn Restrictions (`type=restriction`)
    restrictions_by_node: dict[int, list[TurnRestrictionIR]] = {}
    all_restrictions: list[TurnRestrictionIR] = []

    def _pick_incident_seg(way_id: int, node_id: int | None) -> RoadSegmentIR | None:
        cands = segs_by_way.get(way_id, [])
        if not cands:
            return None
        if node_id is not None:
            for c in cands:
                if c.start_node_id == node_id or c.end_node_id == node_id:
                    return c
        return cands[0]

    for rel in osm.relations:
        if rel.type != "restriction":
            continue
        r_type = ""
        for k, v in rel.tags.items():
            if k == "restriction" or k.startswith("restriction:"):
                r_type = v.strip().lower()
                if k == "restriction":
                    break
        if not r_type:
            continue
        from_ways = rel.members_of("way", "from")
        to_ways = rel.members_of("way", "to")
        via_nodes = rel.members_of("node", "via")
        via_ways = rel.members_of("way", "via")
        if not from_ways or not to_ways:
            continue
        from_wid = from_ways[0]
        to_wid = to_ways[0]
        via_nid: int | None = via_nodes[0] if via_nodes else None
        from_seg = _pick_incident_seg(from_wid, via_nid)
        to_seg = _pick_incident_seg(to_wid, via_nid)
        if from_seg is None or to_seg is None:
            continue
        if via_nid is None:
            # Try shared endpoint between from_seg and to_seg
            shared = {from_seg.start_node_id, from_seg.end_node_id}.intersection({to_seg.start_node_id, to_seg.end_node_id})
            via_nid = next(iter(shared), None)
        except_raw = (rel.tags.get("except") or "").strip()
        except_modes = tuple(m.strip().lower() for m in except_raw.split(";") if m.strip()) if except_raw else ()
        tr = TurnRestrictionIR(
            restriction_id=f"rel{rel.id}",
            osm_relation_id=rel.id,
            restriction_type=r_type,
            is_only=r_type.startswith("only_"),
            from_segment_id=from_seg.segment_id,
            from_way_id=from_wid,
            via_node_id=via_nid,
            via_way_ids=via_ways,
            to_segment_id=to_seg.segment_id,
            to_way_id=to_wid,
            except_modes=except_modes,
            provenance=RuleProvenance("osm_relation", ConfidenceLevel.EXPLICIT, f"restriction={r_type}", rel.id, dict(rel.tags)),
        )
        all_restrictions.append(tr)
        if via_nid is not None:
            restrictions_by_node.setdefault(via_nid, []).append(tr)
        traffic_rules.append(
            TrafficRuleIR(
                rule_id=_next_rule_id("rest"),
                rule_kind="turn_restriction",
                target_id=from_seg.segment_id,
                s0_m=None,
                s1_m=None,
                xy=(
                    projection.geo_to_world(*osm.nodes[via_nid])
                    if via_nid is not None and via_nid in osm.nodes
                    else None
                ),
                value=r_type,
                provenance=tr.provenance,
            )
        )

    # 8. Build JunctionIR graph
    incident_by_node: dict[int, list[tuple[RoadSegmentIR, bool]]] = {}
    for seg in segments:
        if not seg.drivable:
            continue
        incident_by_node.setdefault(seg.start_node_id, []).append((seg, False))
        if seg.end_node_id != seg.start_node_id:
            incident_by_node.setdefault(seg.end_node_id, []).append((seg, True))

    level_crossing_by_node = {lc.osm_node_id: lc for lc in level_crossings if lc.osm_node_id is not None}
    signal_coords = [(wx, wy) for _, wx, wy, _ in signal_nodes]

    def _is_node_signalized(nid: int, jx: float, jy: float) -> bool:
        ntags = osm.node_tags.get(nid, {})
        if ntags.get("highway") == "traffic_signals" or ntags.get("crossing") == "traffic_signals":
            return True
        return any(math.hypot(sx - jx, sy - jy) <= 18.0 for sx, sy in signal_coords)

    junctions: list[JunctionIR] = []
    for nid, arms in incident_by_node.items():
        if nid not in osm.nodes:
            continue
        jx, jy = projection.geo_to_world(*osm.nodes[nid])
        jz = float(elevation_sampler(np.array([[jx, jy]], dtype=np.float64))[0]) if elevation_sampler is not None else 0.0
        if not math.isfinite(jz):
            jz = 0.0
        is_rail = nid in level_crossing_node_ids
        is_sig = _is_node_signalized(nid, jx, jy)
        has_rest = nid in restrictions_by_node
        # Keep junctions for >=3 arms, rail crossings, signalized nodes, restriction nodes, or roundabouts
        is_roundabout_node = any(seg.roundabout for seg, _ in arms)
        if len(arms) < 3 and not (is_rail or is_sig or has_rest or (len(arms) == 2 and is_roundabout_node)):
            # Also include degree-2 nodes where speed/oneway/role changes significantly
            if len(arms) == 2:
                s0, s1 = arms[0][0], arms[1][0]
                if s0.speed_limit_kph == s1.speed_limit_kph and s0.oneway == s1.oneway and s0.role == s1.role:
                    continue
            else:
                continue

        junc_id = f"junc_{nid}"
        j_override = override_set.for_junction(junc_id, nid)
        if j_override is not None and j_override.signalized is not None:
            is_sig = j_override.signalized

        # Determine junction kind
        has_oneway = any(seg.oneway for seg, _ in arms)
        has_twoway = any(not seg.oneway for seg, _ in arms)
        max_lanes = max(seg.total_lanes for seg, _ in arms)
        if is_rail:
            jkind = JunctionKind.RAIL_CROSSING.value
        elif is_roundabout_node:
            jkind = JunctionKind.ROUNDABOUT.value
        elif len(arms) == 2:
            jkind = JunctionKind.SIMPLE.value
        elif len(arms) >= 3 and has_oneway and (has_twoway or sum(1 for s, _ in arms if s.oneway) >= 2) and len(arms) == 3:
            # Check if it's a split/merge Y rather than an orthogonal T
            jkind = JunctionKind.ONEWAY_SPLIT_MERGE.value
        elif max_lanes >= 4 and len(arms) >= 3:
            jkind = JunctionKind.MULTILANE.value
        elif len(arms) >= 4:
            jkind = JunctionKind.FOUR_WAY.value
        else:
            jkind = JunctionKind.T_JUNCTION.value

        max_rank = max(seg.priority_rank for seg, _ in arms)
        # Approaches with control & bearing
        approaches: list[JunctionApproachIR] = []
        stop_lines: list[StopLineIR] = []
        junc_cw_ids: list[str] = []

        for seg, at_end in arms:
            pts = seg.points_xy
            p0 = pts[-1] if at_end else pts[0]
            p_in = pts[-2] if at_end else pts[1]
            dx = float(p_in[0] - p0[0])
            dy = float(p_in[1] - p0[1])
            dlen = math.hypot(dx, dy)
            ux, uy = (dx / dlen, dy / dlen) if dlen > 1e-9 else (1.0, 0.0)
            bearing = _bearing_cw_north(ux, uy)

            # Entering vs exiting lanes relative to junction
            if seg.oneway:
                lanes_in = seg.lanes_forward if at_end else 0
                lanes_out = 0 if at_end else seg.lanes_forward
            else:
                lanes_in = seg.lanes_forward if at_end else max(1, seg.lanes_backward or 1)
                lanes_out = max(1, seg.lanes_backward or 1) if at_end else seg.lanes_forward

            # Control assignment
            if j_override is not None and j_override.junction_control is not None:
                ctrl = j_override.junction_control
                c_prov = RuleProvenance("manual_override", ConfidenceLevel.MANUAL_OVERRIDE, j_override.reason, nid)
            elif is_sig:
                ctrl = ControlType.SIGNAL.value
                c_prov = RuleProvenance("osm_node", ConfidenceLevel.EXPLICIT, "Signalized intersection", nid)
            elif nid in stop_sign_nodes or (
                nid in level_crossing_by_node and not level_crossing_by_node[nid].has_barrier
            ):
                ctrl = ControlType.STOP.value
                c_prov = RuleProvenance("osm_node", ConfidenceLevel.EXPLICIT, "Stop sign / unbarriered rail crossing", nid)
            elif jkind == JunctionKind.ROUNDABOUT.value and not seg.roundabout and lanes_in > 0:
                ctrl = ControlType.YIELD.value
                c_prov = RuleProvenance("pdd_rf", ConfidenceLevel.INFERRED, "PDD 13.11(1) yield upon entering roundabout", nid)
            elif nid in give_way_nodes and seg.priority_rank < max_rank:
                ctrl = ControlType.YIELD.value
                c_prov = RuleProvenance("osm_node", ConfidenceLevel.EXPLICIT, "OSM give_way node", nid)
            elif seg.priority_rank < max_rank:
                ctrl = ControlType.YIELD.value
                c_prov = RuleProvenance("road_priority", ConfidenceLevel.INFERRED, f"Minor rank {seg.priority_rank} < main {max_rank}", nid)
            else:
                ctrl = ControlType.MAIN.value
                c_prov = RuleProvenance("road_priority", ConfidenceLevel.INFERRED, f"Main priority rank {seg.priority_rank}", nid)

            near_cws: list[tuple[float, PedestrianCrossingIR]] = []
            for cw in crosswalk_by_seg_idx.get(seg.segment_id, ()):
                dist_cw = cw.s_m if not at_end else (seg.length_m - cw.s_m)
                if dist_cw <= 25.0:
                    near_cws.append((dist_cw, cw))
                    if cw.crossing_id not in junc_cw_ids:
                        junc_cw_ids.append(cw.crossing_id)

            stop_offset = None
            if lanes_in > 0 and (
                (ctrl in {ControlType.SIGNAL.value, ControlType.STOP.value, ControlType.YIELD.value} and len(arms) >= 3)
                or (is_sig and len(arms) >= 2)
            ):
                stop_offset = min(max(4.0, max(s.half_width_m for s, _ in arms) + 2.0), seg.length_m * 0.4)
                for dist_cw, cw in near_cws:
                    cw_clear = dist_cw + cw.width_m * 0.5 + 1.5
                    if stop_offset < cw_clear:
                        stop_offset = min(cw_clear, seg.length_m * 0.65)
                _, sl_cum = _polyline_cum_len(seg.points_xy)
                s_sl = (seg.length_m - stop_offset) if at_end else stop_offset
                cl_x, cl_y, ftx_sl, fty_sl = _sample_polyline(seg.points_xy, sl_cum, s_sl)
                sl_heading = (ftx_sl, fty_sl) if at_end else (-ftx_sl, -fty_sl)
                (sx, sy), sl_width = compute_incoming_stop_line_geometry(
                    seg,
                    (cl_x, cl_y),
                    sl_heading,
                )
                gost_sl = "1.13" if ctrl == ControlType.YIELD.value else "1.12"
                stop_lines.append(
                    StopLineIR(
                        stop_line_id=f"sl_{nid}_{seg.segment_id}",
                        segment_id=seg.segment_id,
                        xy=(sx, sy),
                        heading_xy=sl_heading,
                        width_m=sl_width,
                        gost_code=gost_sl,
                        offset_from_junction_m=stop_offset,
                        provenance=c_prov,
                    )
                )

            approaches.append(
                JunctionApproachIR(
                    segment_id=seg.segment_id,
                    osm_way_id=seg.osm_way_id,
                    at_end=at_end,
                    bearing_deg=bearing,
                    dir_xy=(ux, uy),
                    road_role=seg.role,
                    highway=seg.highway,
                    lanes_in=lanes_in,
                    lanes_out=lanes_out,
                    width_m=seg.width_m,
                    priority_rank=seg.priority_rank,
                    control=ctrl,
                    stop_line_offset_m=stop_offset,
                    provenance=c_prov,
                )
            )

        # Build ManeuverIR & evaluate TurnRestrictionIRs
        node_rests = restrictions_by_node.get(nid, [])
        maneuvers: list[ManeuverIR] = []
        app_by_seg = {a.segment_id: a for a in approaches}
        for app_in in approaches:
            if app_in.lanes_in <= 0:
                continue
            seg_in = seg_by_id[app_in.segment_id]
            in_travel = (-app_in.dir_xy[0], -app_in.dir_xy[1])
            seg_rests = [r for r in node_rests if r.from_segment_id == app_in.segment_id or r.from_way_id == app_in.osm_way_id]
            only_targets = {r.to_segment_id for r in seg_rests if r.is_only}
            only_ways = {r.to_way_id for r in seg_rests if r.is_only}

            for app_out in approaches:
                if app_out.lanes_out <= 0:
                    continue
                if app_out.segment_id == app_in.segment_id and seg_in.oneway:
                    continue
                seg_out = seg_by_id[app_out.segment_id]
                angle_deg = _signed_turn_angle_deg(in_travel, app_out.dir_xy)
                t_kind = _classify_turn_kind(angle_deg)

                allowed = True
                m_prov = RuleProvenance("topology", ConfidenceLevel.INFERRED, f"Geometric maneuver {t_kind}", nid)
                if only_targets or only_ways:
                    if app_out.segment_id not in only_targets and app_out.osm_way_id not in only_ways:
                        allowed = False
                        only_r = next(r for r in seg_rests if r.is_only)
                        m_prov = only_r.provenance
                if allowed:
                    for r in seg_rests:
                        if not r.is_only and (r.to_segment_id == app_out.segment_id or r.to_way_id == app_out.osm_way_id):
                            allowed = False
                            m_prov = r.provenance
                            break
                        if not r.is_only and _turn_matches_restriction(t_kind, r.restriction_type) and r.to_segment_id == app_out.segment_id:
                            allowed = False
                            m_prov = r.provenance
                            break

                # Map incoming/outgoing lane indices
                dir_in = LaneDirection.FORWARD.value if app_in.at_end else LaneDirection.BACKWARD.value
                cand_in_lanes = [
                    ln for ln in seg_in.lanes
                    if ln.direction in {dir_in, LaneDirection.BIDIRECTIONAL.value}
                ]
                matched_in = tuple(ln.index for ln in cand_in_lanes if _lane_allows_turn(ln, t_kind))
                if not matched_in and cand_in_lanes:
                    matched_in = (cand_in_lanes[0].index,)

                dir_out = LaneDirection.BACKWARD.value if app_out.at_end else LaneDirection.FORWARD.value
                cand_out_lanes = tuple(
                    ln.index for ln in seg_out.lanes
                    if ln.direction in {dir_out, LaneDirection.BIDIRECTIONAL.value}
                )
                maneuvers.append(
                    ManeuverIR(
                        maneuver_id=f"man_{nid}_{app_in.segment_id}_to_{app_out.segment_id}",
                        from_segment_id=app_in.segment_id,
                        to_segment_id=app_out.segment_id,
                        turn_kind=t_kind,
                        turn_angle_deg=round(angle_deg, 1),
                        allowed=allowed,
                        from_lanes=matched_in,
                        to_lanes=cand_out_lanes,
                        provenance=m_prov,
                    )
                )

        # Conflict pairs among allowed maneuvers
        conflicts: list[ConflictPairIR] = []
        allowed_mans = [m for m in maneuvers if m.allowed]
        for i in range(len(allowed_mans)):
            m1 = allowed_mans[i]
            a1_in = app_by_seg[m1.from_segment_id]
            a1_out = app_by_seg[m1.to_segment_id]
            p1_a = (jx + a1_in.dir_xy[0] * 8.0, jy + a1_in.dir_xy[1] * 8.0)
            p1_b = (jx + a1_out.dir_xy[0] * 8.0, jy + a1_out.dir_xy[1] * 8.0)
            for j in range(i + 1, len(allowed_mans)):
                m2 = allowed_mans[j]
                if m1.from_segment_id == m2.from_segment_id:
                    continue
                a2_in = app_by_seg[m2.from_segment_id]
                a2_out = app_by_seg[m2.to_segment_id]
                if m1.to_segment_id == m2.to_segment_id:
                    conflicts.append(ConflictPairIR(m1.maneuver_id, m2.maneuver_id, "merging", (jx, jy)))
                    continue
                p2_a = (jx + a2_in.dir_xy[0] * 8.0, jy + a2_in.dir_xy[1] * 8.0)
                p2_b = (jx + a2_out.dir_xy[0] * 8.0, jy + a2_out.dir_xy[1] * 8.0)
                hit_xy = _segments_cross_2d(p1_a, p1_b, p2_a, p2_b)
                if hit_xy is not None:
                    conflicts.append(ConflictPairIR(m1.maneuver_id, m2.maneuver_id, "crossing", hit_xy))

        # Signal groups (pair roughly opposing approaches into 2+ phases when signalized)
        signal_groups: list[SignalGroupIR] = []
        if is_sig and len(approaches) >= 2:
            sorted_apps = sorted(approaches, key=lambda a: a.bearing_deg)
            used_apps: set[str] = set()
            phase_idx = 0
            for app in sorted_apps:
                if app.segment_id in used_apps or app.lanes_in <= 0:
                    continue
                # Find best opposing arm (~180 deg away)
                partner = None
                best_diff = 45.0
                for cand in sorted_apps:
                    if cand.segment_id == app.segment_id or cand.segment_id in used_apps or cand.lanes_in <= 0:
                        continue
                    diff = abs(((cand.bearing_deg - app.bearing_deg + 180.0) % 360.0) - 180.0)
                    ang_from_opp = abs(180.0 - diff)
                    if ang_from_opp < best_diff:
                        best_diff = ang_from_opp
                        partner = cand
                grp_apps = [app.segment_id]
                used_apps.add(app.segment_id)
                if partner is not None:
                    grp_apps.append(partner.segment_id)
                    used_apps.add(partner.segment_id)
                grp_mans = tuple(
                    m.maneuver_id for m in allowed_mans if m.from_segment_id in grp_apps
                )
                gid = f"sig_{nid}_p{phase_idx}"
                # Detect if any grouped approach has dedicated left/right arrow lanes
                arrows: list[str] = []
                for sid_a in grp_apps:
                    seg_a = seg_by_id.get(sid_a)
                    if seg_a is None:
                        continue
                    for ln in seg_a.lanes:
                        if ln.turn_provenance and ln.turn_provenance.confidence == ConfidenceLevel.EXPLICIT:
                            if ln.turn_allowances == ("left",):
                                if "left" not in arrows:
                                    arrows.append("left")
                            elif ln.turn_allowances == ("right",):
                                if "right" not in arrows:
                                    arrows.append("right")
                if "left" in arrows and "right" in arrows:
                    sig_type = "T.1.lp"
                elif "left" in arrows:
                    sig_type = "T.1.l"
                elif "right" in arrows:
                    sig_type = "T.1.p"
                else:
                    sig_type = "T.1"
                signal_groups.append(
                    SignalGroupIR(
                        group_id=gid,
                        junction_id=junc_id,
                        phase_index=phase_idx,
                        approach_segment_ids=tuple(grp_apps),
                        maneuver_ids=grp_mans,
                        green_s=24.0 if phase_idx == 0 else 18.0,
                        yellow_s=3.0,
                        red_s=27.0 if phase_idx == 0 else 21.0,
                        has_pedestrian_phase=bool(junc_cw_ids),
                        green_blink_s=3.0,
                        red_yellow_s=2.0,
                        all_red_s=1.0,
                        signal_type=sig_type,
                        extra_arrows=tuple(arrows),
                        pedestrian_crossing_ids=tuple(junc_cw_ids) if junc_cw_ids else (),
                        provenance=RuleProvenance("gost_r_52289", ConfidenceLevel.INFERRED, "Two-phase opposed signal plan", nid),
                    )
                )
                phase_idx += 1

            # Stamp signal_group_id onto maneuvers
            gid_by_man = {mid: sg.group_id for sg in signal_groups for mid in sg.maneuver_ids}
            maneuvers = [
                ManeuverIR(
                    maneuver_id=m.maneuver_id,
                    from_segment_id=m.from_segment_id,
                    to_segment_id=m.to_segment_id,
                    turn_kind=m.turn_kind,
                    turn_angle_deg=m.turn_angle_deg,
                    allowed=m.allowed,
                    from_lanes=m.from_lanes,
                    to_lanes=m.to_lanes,
                    signal_group_id=gid_by_man.get(m.maneuver_id),
                    provenance=m.provenance,
                )
                for m in maneuvers
            ]

        # Junction polygon around arms (for >= 3 approaches)
        j_poly: tuple[tuple[float, float], ...] = ()
        if len(approaches) >= 3:
            sorted_a = sorted(approaches, key=lambda a: a.bearing_deg)
            ring_pts: list[tuple[float, float]] = []
            for a in sorted_a:
                reach = max(4.0, a.width_m * 0.65)
                lx, ly = -a.dir_xy[1], a.dir_xy[0]
                ring_pts.append((jx + a.dir_xy[0] * reach - lx * a.width_m * 0.5, jy + a.dir_xy[1] * reach - ly * a.width_m * 0.5))
                ring_pts.append((jx + a.dir_xy[0] * reach + lx * a.width_m * 0.5, jy + a.dir_xy[1] * reach + ly * a.width_m * 0.5))
            j_poly = tuple(ring_pts)

        # Islands for oneway splits/merges (triangular 1.16.2 splitter)
        islands: list[IslandIR] = []
        if jkind == JunctionKind.ONEWAY_SPLIT_MERGE.value and len(approaches) == 3:
            # Place compact splitter triangle between the two closest-bearing oneway arms
            sorted_a = sorted(approaches, key=lambda a: a.bearing_deg)
            best_pair_idx = (0, 1)
            best_ang = 360.0
            for idx_a in range(3):
                idx_b = (idx_a + 1) % 3
                d_ang = (sorted_a[idx_b].bearing_deg - sorted_a[idx_a].bearing_deg) % 360.0
                if d_ang < best_ang:
                    best_ang = d_ang
                    best_pair_idx = (idx_a, idx_b)
            if best_ang < 85.0:
                aa = sorted_a[best_pair_idx[0]]
                ab = sorted_a[best_pair_idx[1]]
                mx = 0.5 * (aa.dir_xy[0] + ab.dir_xy[0])
                my = 0.5 * (aa.dir_xy[1] + ab.dir_xy[1])
                ml = math.hypot(mx, my) or 1.0
                mx, my = mx / ml, my / ml
                island_poly = (
                    (jx + mx * 2.5, jy + my * 2.5),
                    (jx + aa.dir_xy[0] * 10.0, jy + aa.dir_xy[1] * 10.0),
                    (jx + ab.dir_xy[0] * 10.0, jy + ab.dir_xy[1] * 10.0),
                )
                islands.append(
                    IslandIR(
                        island_id=f"isl_{nid}",
                        polygon_xy=island_poly,
                        kind="splitter",
                        gost_code="1.16.2",
                        provenance=RuleProvenance("gost_r_51256", ConfidenceLevel.INFERRED, "Oneway split/merge gore island 1.16.2", nid),
                    )
                )

        junctions.append(
            JunctionIR(
                junction_id=junc_id,
                node_id=nid,
                xy=(jx, jy),
                z=jz,
                kind=jkind,
                approaches=tuple(approaches),
                maneuvers=tuple(maneuvers),
                turn_restrictions=tuple(node_rests),
                conflict_pairs=tuple(conflicts),
                stop_lines=tuple(stop_lines),
                crosswalks=tuple(junc_cw_ids),
                islands=tuple(islands),
                signalized=is_sig,
                signal_groups=tuple(signal_groups),
                polygon_xy=j_poly,
                provenance=RuleProvenance("topology", ConfidenceLevel.INFERRED, f"Junction kind={jkind} ({len(approaches)} arms)", nid),
            )
        )

    # 8b. Reconcile inferred lane turn_allowances against actual allowed junction maneuvers
    for j_idx, junc in enumerate(junctions):
        if junc.kind == JunctionKind.ROUNDABOUT.value or not junc.maneuvers:
            continue
        any_seg_changed = False
        for app in junc.approaches:
            if app.lanes_in <= 0:
                continue
            seg = seg_by_id.get(app.segment_id)
            if seg is None:
                continue
            target_dir = LaneDirection.FORWARD.value if app.at_end else LaneDirection.BACKWARD.value
            avail_dirs = {
                _TURN_KIND_TO_CANONICAL[m.turn_kind]
                for m in junc.maneuvers
                if m.from_segment_id == app.segment_id and m.allowed and m.turn_kind in _TURN_KIND_TO_CANONICAL
            }
            new_lanes, changed = _reconcile_dir_lanes_for_maneuvers(
                seg.lanes,
                direction=target_dir,
                avail_dirs=avail_dirs,
                junction_id=junc.junction_id,
                osm_way_id=seg.osm_way_id,
            )
            if changed:
                updated_seg = replace(seg, lanes=tuple(new_lanes))
                seg_by_id[seg.segment_id] = updated_seg
                any_seg_changed = True
        if any_seg_changed:
            updated_mans: list[ManeuverIR] = []
            app_by_seg_j = {a.segment_id: a for a in junc.approaches}
            for m in junc.maneuvers:
                seg_in = seg_by_id.get(m.from_segment_id)
                app_in = app_by_seg_j.get(m.from_segment_id)
                if seg_in is not None and app_in is not None:
                    dir_in = LaneDirection.FORWARD.value if app_in.at_end else LaneDirection.BACKWARD.value
                    cand_in = [
                        ln for ln in seg_in.lanes
                        if ln.direction in {dir_in, LaneDirection.BIDIRECTIONAL.value}
                    ]
                    matched_in = tuple(ln.index for ln in cand_in if _lane_allows_turn(ln, m.turn_kind))
                    if not matched_in and cand_in and m.allowed:
                        matched_in = (cand_in[0].index,)
                    updated_mans.append(replace(m, from_lanes=matched_in))
                else:
                    updated_mans.append(m)
            junctions[j_idx] = replace(junc, maneuvers=tuple(updated_mans))

    segments = [seg_by_id[s.segment_id] for s in segments]

    # 9. Build P7 UrbanExportIR & populate SpatialReservationIndex
    res_index = SpatialReservationIndex(cell_size_m=16.0)
    cw_edges: list[CarriagewayEdgeIR] = []
    sidewalks: list[SidewalkCorridorIR] = []
    driveways: list[DrivewayAnchorIR] = []
    bus_bays: list[BusBayAnchorIR] = []

    for seg in segments:
        if seg.drivable and not seg.tunnel:
            kind = ReservationKind.BRIDGE.value if seg.bridge else ReservationKind.CARRIAGEWAY.value
            res_index.reserve_polyline(
                f"road_{seg.segment_id}",
                kind,
                seg.points_xy,
                seg.half_width_m,
                layer=seg.layer,
                owner_id=seg.segment_id,
            )
        if seg.drivable and seg.paved and not seg.tunnel:
            has_curb = (not seg.bridge) and seg.in_settlement and seg.role in {
                RoadRole.ARTERIAL.value,
                RoadRole.COLLECTOR.value,
                RoadRole.URBAN_STREET.value,
                RoadRole.RESIDENTIAL.value,
            }
            curb_off = 0.2 if has_curb else 0.0
            curb_kind = "raised" if has_curb else "none"
            left_edge = _offset_polyline(seg.points_xy, seg.half_width_m)
            right_edge = _offset_polyline(seg.points_xy, -seg.half_width_m)
            cw_edges.append(
                CarriagewayEdgeIR(
                    seg.segment_id,
                    "left",
                    left_edge,
                    curb_off,
                    has_curb,
                    bridge=seg.bridge,
                    in_settlement=seg.in_settlement,
                    curb_kind=curb_kind,
                )
            )
            cw_edges.append(
                CarriagewayEdgeIR(
                    seg.segment_id,
                    "right",
                    right_edge,
                    curb_off,
                    has_curb,
                    bridge=seg.bridge,
                    in_settlement=seg.in_settlement,
                    curb_kind=curb_kind,
                )
            )

            if has_curb and not seg.bridge and seg.length_m >= 15.0:
                sw_offset = 1.5
                sw_width = 2.0
                sw_left = _offset_polyline(seg.points_xy, seg.half_width_m + sw_offset + sw_width * 0.5)
                sw_right = _offset_polyline(seg.points_xy, -(seg.half_width_m + sw_offset + sw_width * 0.5))
                sidewalks.append(SidewalkCorridorIR(f"sw_{seg.segment_id}_L", seg.segment_id, "left", sw_left, sw_width, sw_offset))
                sidewalks.append(SidewalkCorridorIR(f"sw_{seg.segment_id}_R", seg.segment_id, "right", sw_right, sw_width, sw_offset))

        if seg.role == RoadRole.SERVICE_DRIVEWAY.value and seg.drivable:
            # Driveway anchor at start/end if touching higher-priority road
            for at_end, nid_anchor in ((False, seg.start_node_id), (True, seg.end_node_id)):
                if seg_end_degree.get(nid_anchor, 0) >= 2:
                    pt = seg.points_xy[-1] if at_end else seg.points_xy[0]
                    p_in = seg.points_xy[-2] if at_end else seg.points_xy[1]
                    dx = float(p_in[0] - pt[0])
                    dy = float(p_in[1] - pt[1])
                    dl = math.hypot(dx, dy) or 1.0
                    driveways.append(
                        DrivewayAnchorIR(
                            anchor_id=f"drv_{seg.segment_id}_{'end' if at_end else 'start'}",
                            segment_id=seg.segment_id,
                            xy=(float(pt[0]), float(pt[1])),
                            tangent_xy=(dx / dl, dy / dl),
                            width_m=seg.width_m,
                            kind=seg.service or "service",
                            curb_cut_width_m=round(seg.width_m + 1.0, 2),
                        )
                    )

    for cw in crosswalks:
        res_index.reserve_polygon(cw.crossing_id, ReservationKind.CROSSWALK.value, cw.polygon_xy, owner_id=cw.segment_id)

    for j in junctions:
        for isl in j.islands:
            res_index.reserve_polygon(isl.island_id, ReservationKind.ISLAND.value, isl.polygon_xy, owner_id=j.junction_id)

    for lc in level_crossings:
        res_index.reserve_circle(lc.crossing_id, ReservationKind.RAIL_CROSSING.value, lc.xy[0], lc.xy[1], 4.5, owner_id=lc.segment_id)

    for bs in bus_stops:
        res_index.reserve_circle(bs.stop_id, ReservationKind.BUS_STOP.value, bs.xy[0], bs.xy[1], 2.0, owner_id=bs.segment_id)
        if bs.has_bay:
            bay_len = 18.0
            bay_depth = 3.0
            tx, ty = bs.tangent_xy
            out_nx, out_ny = (-ty, tx) if bs.side == "left" else (ty, -tx)
            # Reserve full boarding pad + recessed pocket footprint so poles/signs never collide
            bx0 = bs.xy[0] - tx * (bay_len * 0.5) - out_nx * 0.5
            by0 = bs.xy[1] - ty * (bay_len * 0.5) - out_ny * 0.5
            bx1 = bs.xy[0] + tx * (bay_len * 0.5) - out_nx * 0.5
            by1 = bs.xy[1] + ty * (bay_len * 0.5) - out_ny * 0.5
            bx2 = bs.xy[0] + tx * (bay_len * 0.5) + out_nx * bay_depth
            by2 = bs.xy[1] + ty * (bay_len * 0.5) + out_ny * bay_depth
            bx3 = bs.xy[0] - tx * (bay_len * 0.5) + out_nx * bay_depth
            by3 = bs.xy[1] - ty * (bay_len * 0.5) + out_ny * bay_depth
            res_index.reserve_polygon(
                f"bay_{bs.stop_id}",
                ReservationKind.BUS_STOP.value,
                ((bx0, by0), (bx1, by1), (bx2, by2), (bx3, by3)),
                owner_id=bs.segment_id,
            )
            bus_bays.append(
                BusBayAnchorIR(
                    bay_id=f"bay_{bs.stop_id}",
                    stop_id=bs.stop_id,
                    segment_id=bs.segment_id,
                    xy=bs.xy,
                    tangent_xy=bs.tangent_xy,
                    side=bs.side,
                    bay_length_m=bay_len,
                    bay_depth_m=bay_depth,
                )
            )

    if buildings:
        for b_idx, bld in enumerate(buildings):
            ring = getattr(bld, "ring", None)
            if ring is not None and len(ring) >= 3:
                bid = f"bld_{getattr(bld, 'osm_id', b_idx)}_{b_idx}"
                res_index.reserve_polygon(bid, ReservationKind.BUILDING.value, [(float(p[0]), float(p[1])) for p in ring], margin_m=0.5)

    if fences:
        for f_idx, fnc in enumerate(fences):
            pts = getattr(fnc, "points", None)
            if pts is None:
                pts = getattr(fnc, "ring", None)
            if pts is not None and len(pts) >= 2:
                res_index.reserve_polyline(f"fence_{f_idx}", ReservationKind.FENCE.value, pts, 0.25)

    if guardrails:
        for g_idx, gr in enumerate(guardrails):
            pts = getattr(gr, "points", gr)
            if pts is not None and len(pts) >= 2:
                res_index.reserve_polyline(f"guardrail_{g_idx}", ReservationKind.GUARDRAIL.value, pts, 0.35)

    urban_ir = UrbanExportIR(
        carriageway_edges=tuple(cw_edges),
        crosswalk_polys=tuple(cw.polygon_xy for cw in crosswalks),
        junction_polys=tuple(j.polygon_xy for j in junctions if j.polygon_xy),
        island_polys=tuple(isl.polygon_xy for j in junctions for isl in j.islands),
        sidewalk_corridors=tuple(sidewalks),
        driveway_anchors=tuple(driveways),
        bus_bay_anchors=tuple(bus_bays),
        reservation_index=res_index,
    )

    return RoadNetworkIR(
        segments=tuple(segments),
        junctions=tuple(junctions),
        crosswalks=tuple(crosswalks),
        bus_stops=tuple(bus_stops),
        level_crossings=tuple(level_crossings),
        settlements=tuple(settlements),
        rules=tuple(traffic_rules),
        turn_restrictions=tuple(all_restrictions),
        urban=urban_ir,
    )
