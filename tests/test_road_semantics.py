"""Offline unit tests for Russian Road System IR (``ivanovo2beam.roads.semantics``)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from ivanovo2beam.config import RoadSettings
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData, OsmRelation, OsmWay
from ivanovo2beam.roads import (
    BusBayAnchorIR,
    BusStopIR,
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
    LaneSpec,
    LevelCrossingIR,
    ManeuverIR,
    ManualRuleOverride,
    MarkingZone,
    OvertakingZone,
    PedestrianCrossingIR,
    ReservationKind,
    RoadNetworkIR,
    RoadRole,
    RoadSegmentIR,
    RuleOverrideSet,
    RuleProvenance,
    SettlementZoneIR,
    SidewalkCorridorIR,
    SignalGroupIR,
    SpatialReservation,
    SpatialReservationIndex,
    StopLineIR,
    TrafficRuleIR,
    TurnRestrictionIR,
    UrbanExportIR,
    UrbanInfrastructureInterface,
    build_road_network_ir,
    load_rule_overrides,
    parse_rule_overrides,
)

BBOX = BBox(west=39.0, south=56.1, east=43.2, north=57.8)


@pytest.fixture(scope="module")
def projection():
    return make_projection(BBOX, origin_lon=40.97393, origin_lat=56.99987)


def _build_osm(
    projection,
    *,
    ways: list[tuple[list[tuple[float, float]], dict[str, str], int, list[int] | None]] | None = None,
    tagged_nodes: list[tuple[int, tuple[float, float], dict[str, str]]] | None = None,
    relations: list[OsmRelation] | None = None,
) -> OsmData:
    """Create a synthetic OsmData extract from world-metre coordinates."""
    nodes: dict[int, tuple[float, float]] = {}
    node_tags: dict[int, dict[str, str]] = {}
    coord_to_nid: dict[tuple[int, int], int] = {}
    next_nid = 1000

    def _get_nid(x: float, y: float, explicit_nid: int | None = None) -> int:
        nonlocal next_nid
        if explicit_nid is not None:
            if explicit_nid not in nodes:
                nodes[explicit_nid] = projection.world_to_geo(x, y)
            return explicit_nid
        key = (round(x * 100), round(y * 100))
        if key not in coord_to_nid:
            next_nid += 1
            coord_to_nid[key] = next_nid
            nodes[next_nid] = projection.world_to_geo(x, y)
        return coord_to_nid[key]

    if tagged_nodes:
        for nid, (x, y), tags in tagged_nodes:
            nodes[nid] = projection.world_to_geo(x, y)
            node_tags[nid] = dict(tags)
            coord_to_nid[(round(x * 100), round(y * 100))] = nid

    osm_ways: list[OsmWay] = []
    if ways:
        for entry in ways:
            coords, tags, way_id, explicit_nids = entry
            refs = []
            for idx, (x, y) in enumerate(coords):
                enid = explicit_nids[idx] if explicit_nids and idx < len(explicit_nids) else None
                refs.append(_get_nid(x, y, enid))
            osm_ways.append(OsmWay(id=way_id, nodes=tuple(refs), tags=dict(tags)))

    return OsmData(
        nodes=nodes,
        node_tags=node_tags,
        ways=osm_ways,
        relations=list(relations or ()),
        source="synthetic_test",
    )


class TestExportsAndContracts:
    def test_public_exports_exist(self) -> None:
        assert UrbanInfrastructureInterface is UrbanExportIR
        assert ConfidenceLevel.EXPLICIT.value == "explicit"
        assert ConfidenceLevel.INFERRED.value == "inferred"
        assert ConfidenceLevel.MANUAL_OVERRIDE.value == "manual_override"
        assert RoadRole.RAMP.value == "ramp"
        assert JunctionKind.ONEWAY_SPLIT_MERGE.value == "oneway_split_merge"
        assert ControlType.SIGNAL.value == "signal"
        assert ReservationKind.BUS_STOP.value == "bus_stop"
        assert LaneDirection.BIDIRECTIONAL.value == "bidirectional"
        # Ensure all IR types are importable from ivanovo2beam.roads
        for cls in (
            BusBayAnchorIR,
            BusStopIR,
            CarriagewayEdgeIR,
            ConflictPairIR,
            DrivewayAnchorIR,
            IslandIR,
            JunctionApproachIR,
            JunctionIR,
            LaneSpec,
            LevelCrossingIR,
            ManeuverIR,
            ManualRuleOverride,
            MarkingZone,
            OvertakingZone,
            PedestrianCrossingIR,
            RoadNetworkIR,
            RoadSegmentIR,
            RuleOverrideSet,
            RuleProvenance,
            SettlementZoneIR,
            SidewalkCorridorIR,
            SignalGroupIR,
            SpatialReservation,
            SpatialReservationIndex,
            StopLineIR,
            TrafficRuleIR,
            TurnRestrictionIR,
        ):
            assert cls is not None


class TestConfidenceAndOverrides:
    def test_explicit_vs_inferred_provenance(self, projection) -> None:
        osm = _build_osm(
            projection,
            ways=[
                (
                    [(0.0, 0.0), (200.0, 0.0)],
                    {"highway": "primary", "maxspeed": "70", "surface": "asphalt", "oneway": "no"},
                    101,
                    None,
                ),
                (
                    [(0.0, 100.0), (200.0, 100.0)],
                    {"highway": "secondary"},
                    102,
                    None,
                ),
            ],
        )
        ir = build_road_network_ir(osm, projection, RoadSettings())
        s1 = ir.get_segment("way101")
        s2 = ir.get_segment("way102")
        assert s1 is not None and s2 is not None

        assert s1.speed_limit_kph == pytest.approx(70.0)
        assert s1.provenance["speed_limit_kph"].confidence == ConfidenceLevel.EXPLICIT
        assert s1.provenance["speed_limit_kph"].osm_id == 101
        assert s1.provenance["surface"].confidence == ConfidenceLevel.EXPLICIT
        assert s1.provenance["oneway"].confidence == ConfidenceLevel.EXPLICIT
        assert s1.provenance["markings"].confidence == ConfidenceLevel.INFERRED

        # Unspecified secondary outside settlement -> inferred 90 km/h, never labeled explicit
        assert s2.speed_limit_kph == pytest.approx(90.0)
        assert s2.provenance["speed_limit_kph"].confidence == ConfidenceLevel.INFERRED
        assert s2.provenance["surface"].confidence == ConfidenceLevel.INFERRED
        assert s2.provenance["oneway"].confidence == ConfidenceLevel.INFERRED
        assert s2.lanes[0].change_provenance is not None
        assert s2.lanes[0].change_provenance.confidence == ConfidenceLevel.INFERRED

    def test_ru_maxspeed_zone_tags(self, projection) -> None:
        osm = _build_osm(
            projection,
            ways=[
                ([(0.0, 0.0), (100.0, 0.0)], {"highway": "primary", "maxspeed": "RU:urban"}, 1, None),
                ([(0.0, 20.0), (100.0, 20.0)], {"highway": "primary", "maxspeed": "RU:rural"}, 2, None),
                ([(0.0, 40.0), (100.0, 40.0)], {"highway": "motorway", "maxspeed": "RU:motorway"}, 3, None),
                ([(0.0, 60.0), (100.0, 60.0)], {"highway": "residential", "maxspeed": "RU:living_street"}, 4, None),
            ],
        )
        ir = build_road_network_ir(osm, projection)
        assert ir.get_segment("way1").speed_limit_kph == pytest.approx(60.0)
        assert ir.get_segment("way2").speed_limit_kph == pytest.approx(90.0)
        assert ir.get_segment("way3").speed_limit_kph == pytest.approx(110.0)
        assert ir.get_segment("way4").speed_limit_kph == pytest.approx(20.0)
        for sid in ("way1", "way2", "way3", "way4"):
            assert ir.get_segment(sid).provenance["speed_limit_kph"].confidence == ConfidenceLevel.EXPLICIT

    def test_manual_yaml_and_json_overrides(self, projection, tmp_path: Path) -> None:
        yaml_path = tmp_path / "overrides.yaml"
        yaml_path.write_text(
            """
ways:
  "201":
    speed_limit_kph: 40
    lanes_forward: 2
    lanes_backward: 1
    role: arterial
    reason: "School zone override"
    overtaking_zones:
      - s0_m: 0.0
        s1_m: 150.0
        allow_forward: false
        allow_backward: false
        center_marking: "1.1"
        reason: "manual_no_pass"
nodes:
  "9001":
    signalized: true
    junction_control: signal
    reason: "Temporary construction signal"
""",
            encoding="utf-8",
        )
        json_path = tmp_path / "overrides.json"
        json_path.write_text(
            json.dumps({"segments": {"way202": {"speed_limit_kph": 50, "suppress_markings": True, "reason": "json test"}}}),
            encoding="utf-8",
        )

        osm = _build_osm(
            projection,
            ways=[
                ([(0.0, 0.0), (150.0, 0.0)], {"highway": "secondary", "maxspeed": "90"}, 201, [9000, 9001]),
                ([(150.0, 0.0), (300.0, 0.0)], {"highway": "secondary"}, 202, [9001, 9002]),
                ([(150.0, 0.0), (150.0, 120.0)], {"highway": "residential"}, 203, [9001, 9003]),
            ],
        )
        ir_yaml = build_road_network_ir(osm, projection, overrides=yaml_path)
        s201 = ir_yaml.get_segment("way201")
        assert s201 is not None
        assert s201.speed_limit_kph == pytest.approx(40.0)
        assert s201.lanes_forward == 2
        assert s201.lanes_backward == 1
        assert s201.role == RoadRole.ARTERIAL.value
        assert s201.provenance["speed_limit_kph"].confidence == ConfidenceLevel.MANUAL_OVERRIDE
        assert s201.provenance["lanes"].confidence == ConfidenceLevel.MANUAL_OVERRIDE
        assert s201.overtaking_zones[0].center_marking == "1.1"
        assert s201.overtaking_zones[0].provenance.confidence == ConfidenceLevel.MANUAL_OVERRIDE

        junc = ir_yaml.get_junction(9001)
        assert junc is not None
        assert junc.signalized is True
        assert all(a.control == ControlType.SIGNAL.value for a in junc.approaches)

        ov_json = load_rule_overrides(json_path)
        ir_json = build_road_network_ir(osm, projection, overrides=ov_json)
        s202 = ir_json.get_segment("way202")
        assert s202 is not None
        assert s202.speed_limit_kph == pytest.approx(50.0)
        assert s202.markings_suppressed is True
        assert s202.marking_zones == ()
        assert s202.provenance["speed_limit_kph"].confidence == ConfidenceLevel.MANUAL_OVERRIDE


class TestLanesAndSettlementSpeed:
    def test_asymmetric_lanes_turn_and_bus_lanes(self, projection) -> None:
        osm = _build_osm(
            projection,
            ways=[
                (
                    [(0.0, 0.0), (300.0, 0.0)],
                    {
                        "highway": "primary",
                        "lanes": "3",
                        "lanes:forward": "2",
                        "lanes:backward": "1",
                        "turn:lanes:forward": "left|through;right",
                        "turn:lanes:backward": "left;through;right",
                        "bus:lanes:forward": "no|designated",
                        "surface": "asphalt",
                    },
                    301,
                    None,
                )
            ],
        )
        ir = build_road_network_ir(osm, projection)
        seg = ir.get_segment("way301")
        assert seg is not None
        assert seg.lanes_forward == 2
        assert seg.lanes_backward == 1
        assert len(seg.lanes) == 3
        assert seg.lanes[0].direction == LaneDirection.FORWARD.value
        assert seg.lanes[0].turn_allowances == ("left",)
        assert seg.lanes[0].is_bus_lane is False
        assert seg.lanes[1].direction == LaneDirection.FORWARD.value
        assert seg.lanes[1].turn_allowances == ("through", "right")
        assert seg.lanes[1].is_bus_lane is True
        assert seg.lanes[2].direction == LaneDirection.BACKWARD.value
        assert seg.lanes[2].direction_index == 0
        assert seg.lanes[2].turn_allowances == ("left", "through", "right")
        assert seg.lanes[0].turn_provenance.confidence == ConfidenceLevel.EXPLICIT
        assert any(mz.gost_code == "1.23.1" for mz in seg.marking_zones)

    def test_oneway_single_lane_ramp_width_and_split_way55544193(self, projection) -> None:
        # Mirrors way55544193 (oneway=yes, lanes=1, highway=primary) splitting from interior node of way105513736
        osm = _build_osm(
            projection,
            ways=[
                (
                    [(100.0, 0.0), (0.0, 0.0), (-80.0, 50.0)],
                    {"highway": "primary", "lanes": "2", "maxspeed": "RU:rural", "surface": "asphalt"},
                    105513736,
                    [698074192, 698074201, 295895151],
                ),
                (
                    [(0.0, 0.0), (-30.0, -10.0), (-60.0, -30.0)],
                    {"highway": "primary", "lanes": "1", "maxspeed": "RU:rural", "oneway": "yes", "surface": "asphalt"},
                    55544193,
                    [698074201, 11595172248, 698074200],
                ),
                (
                    [(-80.0, 50.0), (-65.0, 10.0), (-60.0, -30.0)],
                    {"highway": "primary", "lanes": "1", "maxspeed": "RU:rural", "oneway": "yes", "surface": "asphalt"},
                    1247305283,
                    [295895151, 11595172252, 698074200],
                ),
                (
                    [(-60.0, -30.0), (-120.0, -150.0)],
                    {"highway": "primary", "lanes": "2", "maxspeed": "RU:rural", "oneway": "yes", "surface": "asphalt"},
                    49922863,
                    [698074200, 295895134],
                ),
            ],
        )
        ir = build_road_network_ir(osm, projection)
        ramp = ir.get_segment("way55544193")
        assert ramp is not None
        assert ramp.oneway is True
        assert ramp.lanes_forward == 1
        assert ramp.lanes_backward == 0
        assert ramp.role == RoadRole.RAMP.value
        assert ramp.width_m == pytest.approx(4.5)  # NOT 10.0 m two-way primary default!

        # Interior split on way105513736 at node 698074201
        split_parts = ir.segments_by_osm_way[105513736]
        assert len(split_parts) == 2
        j_split = ir.get_junction(698074201)
        j_merge = ir.get_junction(698074200)
        assert j_split is not None and j_split.kind == JunctionKind.ONEWAY_SPLIT_MERGE.value
        assert j_merge is not None and j_merge.kind == JunctionKind.ONEWAY_SPLIT_MERGE.value
        assert len(j_merge.islands) == 1
        assert j_merge.islands[0].gost_code == "1.16.2"

    def test_settlement_polygon_vs_rural_and_blue_sign_speed(self, projection) -> None:
        osm = _build_osm(
            projection,
            ways=[
                # White-sign village polygon [0..400, 0..400]
                (
                    [(0.0, 0.0), (400.0, 0.0), (400.0, 400.0), (0.0, 400.0), (0.0, 0.0)],
                    {"place": "village", "name": "Китово"},
                    10,
                    None,
                ),
                # Blue-sign 5.25 hamlet polygon [1000..1300, 0..300]
                (
                    [(1000.0, 0.0), (1300.0, 0.0), (1300.0, 300.0), (1000.0, 300.0), (1000.0, 0.0)],
                    {"place": "hamlet", "name": "Остапово"},
                    11,
                    None,
                ),
                # Road inside Китово (no maxspeed tag -> 60 km/h)
                ([(50.0, 200.0), (350.0, 200.0)], {"highway": "primary", "surface": "asphalt"}, 401, None),
                # Road outside settlements (no maxspeed tag -> 90 km/h)
                ([(500.0, 200.0), (900.0, 200.0)], {"highway": "primary", "surface": "asphalt"}, 402, None),
                # Road inside blue-sign Остапово (5.25 -> 90 km/h)
                ([(1050.0, 150.0), (1250.0, 150.0)], {"highway": "primary", "surface": "asphalt"}, 403, None),
            ],
            tagged_nodes=[
                (5001, (1010.0, 150.0), {"traffic_sign": "city_limit", "colour:back": "blue", "name": "Остапово"}),
            ],
        )
        ir = build_road_network_ir(osm, projection)
        s_urban = ir.get_segment("way401")
        s_rural = ir.get_segment("way402")
        s_blue = ir.get_segment("way403")
        assert s_urban is not None and s_urban.in_settlement is True and s_urban.settlement_name == "Китово"
        assert s_urban.speed_limit_kph == pytest.approx(60.0)
        assert s_rural is not None and s_rural.in_settlement is False
        assert s_rural.speed_limit_kph == pytest.approx(90.0)
        assert s_blue is not None and s_blue.in_settlement is False
        assert s_blue.speed_limit_kph == pytest.approx(90.0)


class TestOvertakingAndMarkingRules:
    def test_gentle_curve_keeps_dashed_1_5_while_tight_curve_bans(self, projection) -> None:
        # Gentle R=500m curve over 300m -> arc deflection ~34 deg, R=500m >> 180m -> must stay 1.5!
        t_gentle = np.linspace(0.0, 300.0 / 500.0, 20)
        gentle_pts = [(float(500.0 * math.sin(t)), float(500.0 * (1.0 - math.cos(t)))) for t in t_gentle]

        # Sharp R=70m curve (deflection 90 deg) in middle of 500m rural road -> solid 1.1 + approach 1.6
        sharp_pts = [(0.0, 500.0), (100.0, 500.0), (200.0, 500.0)]
        for ang in np.linspace(0.0, math.pi * 0.5, 10)[1:]:
            sharp_pts.append((200.0 + 70.0 * math.sin(ang), 500.0 + 70.0 * (1.0 - math.cos(ang))))
        sharp_pts.extend([(270.0, 670.0), (270.0, 800.0)])

        osm = _build_osm(
            projection,
            ways=[
                (gentle_pts, {"highway": "primary", "lanes": "2", "surface": "asphalt"}, 501, None),
                (sharp_pts, {"highway": "primary", "lanes": "2", "surface": "asphalt"}, 502, None),
            ],
        )
        ir = build_road_network_ir(osm, projection)
        s_gentle = ir.get_segment("way501")
        s_sharp = ir.get_segment("way502")
        assert s_gentle is not None and s_sharp is not None

        # Gentle curve: NO blind solid 1.1!
        assert all(oz.center_marking == "1.5" and oz.allow_forward and oz.allow_backward for oz in s_gentle.overtaking_zones)

        # Sharp curve: has solid 1.1 at curve + 1.6 approach + 1.5 on straightaway
        codes = [oz.center_marking for oz in s_sharp.overtaking_zones]
        assert "1.1" in codes
        assert "1.6" in codes
        assert "1.5" in codes

    def test_vertical_crest_sight_triggers_solid_1_1(self, projection) -> None:
        # 500m straight road with a sharp vertical hill crest at s=250m
        pts = [(float(x), 0.0) for x in range(0, 501, 20)]
        osm = _build_osm(
            projection,
            ways=[(pts, {"highway": "secondary", "lanes": "2", "surface": "asphalt"}, 503, None)],
        )

        def crest_dem(xy: np.ndarray) -> np.ndarray:
            x = xy[:, 0]
            return 100.0 + 18.0 * np.exp(-((x - 250.0) ** 2) / (2.0 * 35.0**2))

        ir = build_road_network_ir(osm, projection, elevation_sampler=crest_dem)
        seg = ir.get_segment("way503")
        assert seg is not None
        assert any(oz.center_marking == "1.1" and oz.reason == "crest_sight_restricted" for oz in seg.overtaking_zones)

    def test_four_lane_uses_double_solid_1_3_and_crosswalk_uses_1_11(self, projection) -> None:
        osm = _build_osm(
            projection,
            ways=[
                ([(0.0, 0.0), (200.0, 0.0)], {"highway": "primary", "lanes": "4", "surface": "asphalt"}, 504, None),
                ([(0.0, 100.0), (200.0, 100.0)], {"highway": "secondary", "lanes": "2", "surface": "asphalt"}, 505, None),
            ],
            tagged_nodes=[
                (7001, (100.0, 100.0), {"highway": "crossing", "crossing": "marked"}),
            ],
        )
        ir = build_road_network_ir(osm, projection)
        s4 = ir.get_segment("way504")
        s2 = ir.get_segment("way505")
        assert s4 is not None and s4.divided is True
        assert s4.overtaking_zones[0].center_marking == "1.3"
        assert s2 is not None
        assert any(oz.center_marking == "1.11" for oz in s2.overtaking_zones)
        cw_marks = [mz for mz in s2.marking_zones if mz.placement == "center" and mz.gost_code == "1.11"]
        assert len(cw_marks) >= 2
        assert {m.solid_side for m in cw_marks} == {"forward", "backward"}

    def test_unpaved_and_driveways_suppress_all_markings(self, projection) -> None:
        osm = _build_osm(
            projection,
            ways=[
                ([(0.0, 0.0), (200.0, 0.0)], {"highway": "track", "surface": "gravel"}, 506, None),
                ([(0.0, 50.0), (200.0, 50.0)], {"highway": "residential", "surface": "dirt"}, 507, None),
                ([(0.0, 100.0), (80.0, 100.0)], {"highway": "service", "service": "driveway"}, 508, None),
            ],
        )
        ir = build_road_network_ir(osm, projection)
        for sid in ("way506", "way507", "way508"):
            seg = ir.get_segment(sid)
            assert seg is not None
            assert seg.markings_suppressed is True
            assert seg.marking_zones == ()
            assert seg.overtaking_zones[0].center_marking == "none"


class TestJunctionsRestrictionsAndUrbanInterface:
    def test_osm_restriction_relations_signals_and_conflicts(self, projection) -> None:
        # 4-way signalized intersection at node 8000 (0, 0)
        # West (way1) -> East (way2), South (way3) -> North (way4)
        # Restriction: no_left_turn from way1 -> via 8000 -> way4
        rel = OsmRelation(
            id=9901,
            members=(("way", 1, "from"), ("node", 8000, "via"), ("way", 4, "to")),
            tags={"type": "restriction", "restriction": "no_left_turn"},
        )
        osm = _build_osm(
            projection,
            ways=[
                ([(-100.0, 0.0), (0.0, 0.0)], {"highway": "primary", "lanes": "4", "turn:lanes:forward": "left|through;right", "surface": "asphalt"}, 1, [8001, 8000]),
                ([(0.0, 0.0), (100.0, 0.0)], {"highway": "primary", "lanes": "4", "surface": "asphalt"}, 2, [8000, 8002]),
                ([(0.0, -100.0), (0.0, 0.0)], {"highway": "secondary", "lanes": "2", "surface": "asphalt"}, 3, [8003, 8000]),
                ([(0.0, 0.0), (0.0, 100.0)], {"highway": "secondary", "lanes": "2", "surface": "asphalt"}, 4, [8000, 8004]),
            ],
            tagged_nodes=[
                (8000, (0.0, 0.0), {"highway": "traffic_signals"}),
                (8010, (-12.0, 0.0), {"highway": "crossing", "crossing": "traffic_signals"}),
            ],
            relations=[rel],
        )
        ir = build_road_network_ir(osm, projection)
        j = ir.get_junction(8000)
        assert j is not None
        assert j.kind == JunctionKind.MULTILANE.value
        assert j.signalized is True
        assert len(j.signal_groups) >= 2
        assert j.signal_groups[0].green_blink_s == pytest.approx(3.0)
        assert j.signal_groups[0].red_yellow_s == pytest.approx(2.0)
        assert "cw_8010" in j.crosswalks

        # Verify no_left_turn restriction blocked way1 -> way4 with EXPLICIT provenance
        man_left = next(m for m in j.maneuvers if m.from_segment_id == "way1" and m.to_segment_id == "way4")
        assert man_left.turn_kind == "left"
        assert man_left.allowed is False
        assert man_left.provenance.confidence == ConfidenceLevel.EXPLICIT
        assert man_left.provenance.osm_id == 9901

        man_straight = next(m for m in j.maneuvers if m.from_segment_id == "way1" and m.to_segment_id == "way2")
        assert man_straight.allowed is True
        assert len(j.stop_lines) == 4
        assert len(j.conflict_pairs) >= 1

    def test_level_crossing_bus_stop_and_spatial_reservation_index(self, projection) -> None:
        osm = _build_osm(
            projection,
            ways=[
                (
                    [(0.0, 0.0), (200.0, 0.0), (200.0, 200.0), (0.0, 200.0), (0.0, 0.0)],
                    {"place": "town", "name": "Шуя"},
                    20,
                    None,
                ),
                # Urban street inside Шуя (shares node 6104 with rail and 6102 with driveway)
                (
                    [(10.0, 50.0), (50.0, 50.0), (100.0, 50.0), (190.0, 50.0)],
                    {"highway": "secondary", "lanes": "2", "surface": "asphalt"},
                    601,
                    [6100, 6104, 6102, 6101],
                ),
                # Driveway connecting to street at node 6102
                ([(100.0, 50.0), (100.0, 20.0)], {"highway": "service", "service": "driveway"}, 602, [6102, 6103]),
                # Bridge over river outside town
                ([(220.0, 50.0), (300.0, 50.0)], {"highway": "secondary", "bridge": "yes", "surface": "asphalt"}, 603, None),
                # Railway crossing street at (50, 50)
                ([(50.0, 0.0), (50.0, 100.0)], {"railway": "rail"}, 701, [7100, 6104, 7101]),
            ],
            tagged_nodes=[
                (6104, (50.0, 50.0), {"railway": "level_crossing", "crossing:barrier": "no"}),
                (6105, (140.0, 56.0), {"highway": "bus_stop", "name": "Вокзал"}),
                (6106, (80.0, 50.0), {"highway": "crossing", "crossing": "marked"}),
            ],
        )

        # Fake building + guardrail to test reservation collision prevention
        class _DummyBld:
            osm_id = 99
            ring = np.array([[160.0, 62.0], [175.0, 62.0], [175.0, 72.0], [160.0, 72.0], [160.0, 62.0]])

        ir = build_road_network_ir(
            osm,
            projection,
            buildings=[_DummyBld()],
            guardrails=[np.array([[120.0, 44.0], [135.0, 44.0]])],
        )
        assert len(ir.level_crossings) == 1
        lc = ir.level_crossings[0]
        assert "2.5" in lc.sign_codes  # unbarriered crossing gets STOP 2.5

        assert len(ir.bus_stops) == 1
        assert ir.bus_stops[0].sign_code == "5.16"
        assert ir.bus_stops[0].gost_marking == "1.17.1"

        # Urban interface checks
        urban = ir.urban
        assert len(urban.sidewalk_corridors) >= 2
        assert len(urban.crosswalk_polys) == 1
        assert len(urban.bus_bay_anchors) == 1
        assert len(urban.driveway_anchors) >= 1
        assert urban.driveway_anchors[0].curb_cut_width_m > 4.5

        bridge_edges = [e for e in urban.carriageway_edges if e.segment_id == "way603"]
        assert bridge_edges and all(e.bridge is True and e.has_curb is False and e.curb_kind == "none" for e in bridge_edges)

        # SpatialReservationIndex collision checks
        idx = urban.reservation_index
        # Cannot place sign inside carriageway (80, 50)
        assert idx.try_reserve_prop("sign_bad_road", ReservationKind.SIGN.value, 80.0, 50.0, 0.5) is False
        # Cannot place pole inside building (165, 67)
        assert idx.try_reserve_prop("pole_bad_bld", ReservationKind.POLE.value, 165.0, 67.0, 0.4) is False
        # Cannot place sign on guardrail (125, 44)
        assert idx.try_reserve_prop("sign_bad_gr", ReservationKind.SIGN.value, 125.0, 44.0, 0.4) is False
        # Cannot place pole inside bus bay pad/pocket at (140, 56.3)
        assert idx.try_reserve_prop("pole_bad_bus", ReservationKind.POLE.value, 140.0, 56.3, 0.4) is False
        # Clear verge spot (20, 44) succeeds once, then second prop at same spot is rejected
        assert idx.try_reserve_prop("sign_ok_1", ReservationKind.SIGN.value, 20.0, 44.0, 0.5) is True
        assert idx.try_reserve_prop("pole_overlap", ReservationKind.POLE.value, 20.3, 44.0, 0.5) is False
        # Lookup helpers
        assert len(ir.segments_near(80.0, 50.0, 10.0)) >= 1
        assert ir.settlement_at(100.0, 50.0) is not None
        assert ir.to_summary_dict()["segments"] == len(ir.segments)
