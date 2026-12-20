"""Unit tests for RusNG gameplay layer: facilities, missions, speed traps, and PDD driving school."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ivanovo2beam.gameplay import (
    DEFAULT_PENALTIES,
    DELIVERY_FACILITY_FILENAME,
    DELIVERY_SITES_FILENAME,
    PddScenarioSpec,
    PddTelemetrySample,
    build_delivery_facilities_payload,
    build_delivery_routes,
    build_pdd_scenarios,
    build_rally_stages,
    build_speed_traps,
    build_taxi_routes,
    classify_facility_kind,
    driving_school_extension_name,
    evaluate_pdd_run,
    export_delivery_facilities,
    export_driving_school,
    export_gameplay_missions,
    render_driving_school_lua,
)
from ivanovo2beam.roads.semantics import (
    ConfidenceLevel,
    JunctionIR,
    LevelCrossingIR,
    RoadNetworkIR,
    RoadSegmentIR,
    RuleProvenance,
    SignalGroupIR,
    SpatialReservationIndex,
    StopLineIR,
    UrbanExportIR,
)
from ivanovo2beam.world_ir import WorldFeatureIR, WorldFeatureRegistry


def _prov() -> RuleProvenance:
    return RuleProvenance(source="osm", confidence=ConfidenceLevel.EXPLICIT, reason="test fixture")


def _sample_registry() -> WorldFeatureRegistry:
    return WorldFeatureRegistry(
        [
            WorldFeatureIR(
                stable_id="azs_1",
                world_xy=(0.0, 0.0),
                z=100.0,
                category="fuel",
                name="AZS Tatneft #1",
                address={"label": "пр. Ленина, 10"},
                tags={"amenity": "fuel"},
                road_link={"segment_id": "seg_main_1"},
            ),
            WorldFeatureIR(
                stable_id="wh_1",
                world_xy=(400.0, 0.0),
                z=102.0,
                category="warehouse",
                name="Central Depot",
                address={"street": "ул. Складская", "housenumber": "5"},
                tags={"building": "warehouse"},
            ),
            WorldFeatureIR(
                stable_id="shop_1",
                world_xy=(800.0, 200.0),
                z=101.0,
                category="shop",
                name="Magnit",
                address={"label": "ул. Мира, 24"},
                tags={"shop": "supermarket"},
            ),
            WorldFeatureIR(
                stable_id="ind_1",
                world_xy=(1000.0, 500.0),
                z=105.0,
                category="industrial",
                name="Ivanovo Textile Plant",
                tags={"landuse": "industrial"},
            ),
            WorldFeatureIR(
                stable_id="garage_1",
                world_xy=(200.0, 150.0),
                z=100.0,
                category="garage",
                name="STO AvtoMaster",
                tags={"amenity": "car_repair"},
            ),
            WorldFeatureIR(
                stable_id="tree_1",
                world_xy=(50.0, 50.0),
                category="tree",
                name="Birch",
            ),
        ],
        level_id="ivanovo_test",
    )


def _make_seg(
    *,
    segment_id: str,
    osm_way_id: int,
    start_node_id: int,
    end_node_id: int,
    points_xy: list[list[float]],
    points_z: list[float],
    length_m: float,
    highway: str,
    role: str,
    surface: str,
    paved: bool,
    width_m: float,
    speed_limit_kph: float = 60.0,
    street_name: str = "",
) -> RoadSegmentIR:
    return RoadSegmentIR(
        segment_id=segment_id,
        osm_way_id=osm_way_id,
        start_node_id=start_node_id,
        end_node_id=end_node_id,
        node_ids=(start_node_id, end_node_id),
        points_xy=np.array(points_xy, dtype=np.float64),
        points_z=np.array(points_z, dtype=np.float64),
        length_m=length_m,
        highway=highway,
        role=role,
        surface=surface,
        paved=paved,
        drivable=True,
        bridge=False,
        tunnel=False,
        layer=0,
        oneway=False,
        roundabout=False,
        divided=False,
        width_m=width_m,
        lanes_forward=1,
        lanes_backward=1,
        lanes=(),
        speed_limit_kph=speed_limit_kph,
        overtaking_zones=(),
        marking_zones=(),
        in_settlement=True,
        settlement_name="Ivanovo",
        settlement_kind="city",
        road_ref="",
        street_name=street_name,
        priority_rank=1,
    )


def _sample_road_ir() -> RoadNetworkIR:
    seg1 = _make_seg(
        segment_id="seg_main_1",
        osm_way_id=101,
        start_node_id=1,
        end_node_id=2,
        points_xy=[[0.0, 0.0], [400.0, 0.0]],
        points_z=[100.0, 102.0],
        length_m=400.0,
        highway="primary",
        role="arterial",
        surface="asphalt",
        paved=True,
        speed_limit_kph=60.0,
        street_name="пр. Ленина",
        width_m=7.5,
    )
    seg2 = _make_seg(
        segment_id="seg_main_2",
        osm_way_id=102,
        start_node_id=2,
        end_node_id=3,
        points_xy=[[400.0, 0.0], [800.0, 200.0]],
        points_z=[102.0, 101.0],
        length_m=447.2,
        highway="secondary",
        role="collector",
        surface="asphalt",
        paved=True,
        speed_limit_kph=60.0,
        street_name="ул. Мира",
        width_m=7.0,
    )
    gravel1 = _make_seg(
        segment_id="seg_gravel_1",
        osm_way_id=201,
        start_node_id=10,
        end_node_id=11,
        points_xy=[[1000.0, 1000.0], [1350.0, 1050.0]],
        points_z=[110.0, 115.0],
        length_m=353.5,
        highway="track",
        role="rural",
        surface="gravel",
        paved=False,
        speed_limit_kph=50.0,
        width_m=4.0,
    )
    gravel2 = _make_seg(
        segment_id="seg_gravel_2",
        osm_way_id=202,
        start_node_id=11,
        end_node_id=12,
        points_xy=[[1350.0, 1050.0], [1750.0, 1200.0]],
        points_z=[115.0, 122.0],
        length_m=427.2,
        highway="unclassified",
        role="rural",
        surface="dirt",
        paved=False,
        speed_limit_kph=50.0,
        width_m=4.5,
    )
    stop_line = StopLineIR(
        stop_line_id="sl_1",
        segment_id="seg_main_1",
        xy=(395.0, 0.0),
        heading_xy=(1.0, 0.0),
        width_m=3.5,
        gost_code="1.12",
        offset_from_junction_m=5.0,
        provenance=_prov(),
    )
    sig_group = SignalGroupIR(
        group_id="sig_j1_0",
        junction_id="j_1",
        phase_index=0,
        approach_segment_ids=("seg_main_1",),
        maneuver_ids=(),
        green_s=25.0,
        yellow_s=3.0,
        red_s=25.0,
        has_pedestrian_phase=False,
        provenance=_prov(),
    )
    junc = JunctionIR(
        junction_id="j_1",
        node_id=2,
        xy=(400.0, 0.0),
        z=102.0,
        kind="t_junction",
        approaches=(),
        maneuvers=(),
        turn_restrictions=(),
        conflict_pairs=(),
        stop_lines=(stop_line,),
        crosswalks=(),
        islands=(),
        signalized=True,
        signal_groups=(sig_group,),
        provenance=_prov(),
    )
    rc = LevelCrossingIR(
        crossing_id="rc_1",
        osm_node_id=501,
        segment_id="seg_main_2",
        railway_osm_id=901,
        s_m=100.0,
        xy=(500.0, 50.0),
        road_heading_xy=(0.894, 0.447),
        rail_heading_xy=(-0.447, 0.894),
        has_barrier=True,
        has_lights=True,
        has_bell=True,
        track_count=1,
        sign_codes=("1.1", "1.3.1"),
        provenance=_prov(),
    )
    segs = (seg1, seg2, gravel1, gravel2)
    return RoadNetworkIR(
        segments=segs,
        junctions=(junc,),
        crosswalks=(),
        bus_stops=(),
        level_crossings=(rc,),
        settlements=(),
        rules=(),
        turn_restrictions=(),
        urban=UrbanExportIR(
            carriageway_edges=(),
            crosswalk_polys=(),
            junction_polys=(),
            island_polys=(),
            sidewalk_corridors=(),
            driveway_anchors=(),
            bus_bay_anchors=(),
            reservation_index=SpatialReservationIndex(),
        ),
        segments_by_id={s.segment_id: s for s in segs},
        junctions_by_id={"j_1": junc},
        junctions_by_node={2: junc},
        adjacency={
            1: ("seg_main_1",),
            2: ("seg_main_1", "seg_main_2"),
            3: ("seg_main_2",),
            10: ("seg_gravel_1",),
            11: ("seg_gravel_1", "seg_gravel_2"),
            12: ("seg_gravel_2",),
        },
    )


def test_facilities_schema_and_single_source_binding(tmp_path: Path) -> None:
    reg = _sample_registry()
    road_ir = _sample_road_ir()

    assert classify_facility_kind(reg.get("azs_1")) == "fuel"  # type: ignore[arg-type]
    assert classify_facility_kind(reg.get("wh_1")) == "warehouse"  # type: ignore[arg-type]
    assert classify_facility_kind(reg.get("shop_1")) == "shop"  # type: ignore[arg-type]
    assert classify_facility_kind(reg.get("ind_1")) == "industrial"  # type: ignore[arg-type]
    assert classify_facility_kind(reg.get("garage_1")) == "garage"  # type: ignore[arg-type]
    assert classify_facility_kind(reg.get("tree_1")) is None  # type: ignore[arg-type]

    payload = build_delivery_facilities_payload(reg, level_id="ivanovo_test", road_ir=road_ir)
    assert len(payload["deliveryProviders"]) == 4
    assert len(payload["garages"]) == 1

    by_sid = {p["stableId"]: p for p in payload["deliveryProviders"]}
    assert by_sid["azs_1"]["logisticTypesReceived"] == ["gasoline", "diesel"]
    assert by_sid["azs_1"]["streetName"] == "пр. Ленина"
    assert by_sid["azs_1"]["sitesFile"] == DELIVERY_SITES_FILENAME
    assert by_sid["wh_1"]["manualAccessPoints"][0]["isInspectSpot"] is True
    assert any(g["type"] == "materialReceiver" for g in by_sid["azs_1"]["logisticGenerators"])
    assert any(g["type"] == "parcelReceiver" for g in by_sid["shop_1"]["logisticGenerators"])

    out_path = export_delivery_facilities(reg, tmp_path, level_id="ivanovo_test", road_ir=road_ir)
    assert out_path.name == DELIVERY_FACILITY_FILENAME
    assert (tmp_path / "facilities" / DELIVERY_SITES_FILENAME).exists()
    parsed_sites = json.loads((tmp_path / "facilities" / DELIVERY_SITES_FILENAME).read_text(encoding="utf-8"))
    assert len(parsed_sites["parkingSpots"]) == 5


def test_missions_and_speed_traps_schema(tmp_path: Path) -> None:
    reg = _sample_registry()
    road_ir = _sample_road_ir()

    taxi = build_taxi_routes(reg, road_ir=road_ir, level_id="ivanovo_test", min_distance_m=150.0)
    assert len(taxi) >= 1
    assert taxi[0]["missionType"] == "arrive"
    assert taxi[0]["startTrigger"]["level"] == "ivanovo_test"
    assert taxi[0]["missionTypeData"]["originStableId"] in {f.stable_id for f in reg}
    assert taxi[0]["missionTypeData"]["destinationStableId"] in {f.stable_id for f in reg}
    assert taxi[0]["missionTypeData"]["routingMode"] in {"graph", "direct"}

    deliveries = build_delivery_routes(reg, road_ir=road_ir, level_id="ivanovo_test")
    assert len(deliveries) >= 2
    assert deliveries[0]["missionType"] == "delivery"
    assert deliveries[0]["missionTypeData"]["cargoType"] in {"fuel", "shopSupplies"}

    rally = build_rally_stages(road_ir, level_id="ivanovo_test", min_stage_length_m=300.0)
    assert len(rally) == 1
    assert rally[0]["missionType"] == "rallyStage"
    assert rally[0]["missionTypeData"]["segmentIds"] == ["seg_gravel_1", "seg_gravel_2"]
    assert rally[0]["missionTypeData"]["goldTime"] < rally[0]["missionTypeData"]["silverTime"] < rally[0]["missionTypeData"]["bronzeTime"]

    traps_off = build_speed_traps(road_ir, level_id="ivanovo_test", fines_enabled=False, min_spacing_m=100.0)
    traps_on = build_speed_traps(road_ir, level_id="ivanovo_test", fines_enabled=True, min_spacing_m=100.0)
    speed_traps = [t for t in traps_off if t["speedTrapType"] == "speed"]
    red_traps = [t for t in traps_off if t["speedTrapType"] == "redLight"]
    assert len(speed_traps) >= 1
    assert len(red_traps) == 1
    assert speed_traps[0]["class"] == "BeamNGTrigger"
    assert speed_traps[0]["luaFunction"] == "onBeamNGTrigger"
    assert isinstance(speed_traps[0]["speedLimit"], str)
    assert len(speed_traps[0]["rotationMatrix"]) == 9
    assert speed_traps[0]["rusngFinesEnabled"] is False
    assert speed_traps[0]["rusngFineRub"] == 0
    assert traps_on[0]["rusngFinesEnabled"] is True
    assert traps_on[0]["rusngFineRub"] > 0

    written = export_gameplay_missions(reg, road_ir, tmp_path, level_id="ivanovo_test")
    assert set(written.keys()) == {"taxi", "delivery", "rally", "speed_traps"}
    for p in written.values():
        assert json.loads(p.read_text(encoding="utf-8"))


def test_driving_school_lua_contract_and_export(tmp_path: Path) -> None:
    reg = _sample_registry()
    road_ir = _sample_road_ir()

    ext_name = driving_school_extension_name("ivanovo_test-map")
    assert ext_name == "rusngIvanovoTestMapDrivingSchool"
    assert "_" not in ext_name

    lua_src = render_driving_school_lua("ivanovo_test-map", "/levels/ivanovo_test-map/driving_school.json")
    assert "M.onExtensionLoaded = M.load" in lua_src
    assert "M.onExtensionUnloaded = M.unload" in lua_src
    assert "function M.evaluateTelemetry(" in lua_src
    assert "settings.setValue" not in lua_src

    out = export_driving_school(road_ir, reg, tmp_path, level_id="ivanovo_test")
    assert out["lua"].name == "rusngIvanovoTestDrivingSchool.lua"
    assert "_" not in out["lua"].stem
    data = json.loads(out["data"].read_text(encoding="utf-8"))
    modes = {s["mode"] for s in data["scenarios"]}
    assert modes == {"city_signals", "rail_crossing", "parking"}


def test_pdd_evaluator_scoring_edge_cases() -> None:
    scenario = PddScenarioSpec(
        scenario_id="test-pdd",
        title="Test",
        mode="full",
        start_xy=(0.0, 0.0),
        target_xy=(100.0, 0.0),
        speed_limit_kph=60.0,
        lane_half_width_m=1.75,
        rail_speed_limit_kph=40.0,
        stop_lines=({"id": "sl1", "xy": [20.0, 0.0], "radius_m": 4.0},),
        red_light_zones=({"id": "rl1", "xy": [30.0, 0.0], "radius_m": 4.0},),
        rail_crossings=({"id": "rc1", "xy": [60.0, 0.0], "radius_m": 6.0, "speed_limit_kph": 40.0},),
        parking_box={
            "xy": [100.0, 0.0],
            "half_length_m": 3.0,
            "half_width_m": 1.5,
            "heading_deg": 0.0,
            "max_angle_err_deg": 10.0,
        },
        passing_score=75,
    )

    # Empty telemetry fails cleanly
    empty_res = evaluate_pdd_run(scenario, [])
    assert not empty_res.passed
    assert empty_res.score == 0

    # Clean run scores 100
    clean_samples = [
        PddTelemetrySample(t_s=0.0, x=0.0, y=0.0, speed_kph=40.0),
        PddTelemetrySample(t_s=2.0, x=20.0, y=0.0, speed_kph=0.0, signal_state="red"),
        PddTelemetrySample(t_s=3.5, x=20.0, y=0.0, speed_kph=0.0, signal_state="green"),
        PddTelemetrySample(t_s=5.0, x=30.0, y=0.0, speed_kph=30.0, signal_state="green"),
        PddTelemetrySample(t_s=7.0, x=60.0, y=0.0, speed_kph=35.0),
        PddTelemetrySample(t_s=10.0, x=100.0, y=0.0, speed_kph=0.0, heading_deg=2.0),
    ]
    clean_res = evaluate_pdd_run(scenario, clean_samples)
    assert clean_res.passed
    assert clean_res.score == 100
    assert clean_res.violations == ()

    # Multiple violations: speeding, lane keeping, rolling stop line, red light, fast rail crossing, bad parking
    bad_samples = [
        PddTelemetrySample(t_s=0.0, x=0.0, y=0.0, speed_kph=75.0, lateral_offset_m=2.5),
        PddTelemetrySample(t_s=1.0, x=5.0, y=0.0, speed_kph=75.0, lateral_offset_m=2.5),
        PddTelemetrySample(t_s=2.0, x=20.0, y=0.0, speed_kph=15.0),  # rolling stop line
        PddTelemetrySample(t_s=3.0, x=30.0, y=0.0, speed_kph=25.0, signal_state="red"),
        PddTelemetrySample(t_s=5.0, x=60.0, y=0.0, speed_kph=55.0),
        PddTelemetrySample(t_s=8.0, x=110.0, y=5.0, speed_kph=5.0, heading_deg=45.0),
    ]
    bad_res = evaluate_pdd_run(scenario, bad_samples)
    assert not bad_res.passed
    assert bad_res.breakdown["speeding"] == DEFAULT_PENALTIES["speeding"]  # charged once per excursion
    assert bad_res.breakdown["lane_keeping"] == DEFAULT_PENALTIES["lane_keeping"]
    assert bad_res.breakdown["stop_line"] == DEFAULT_PENALTIES["stop_line"]
    assert bad_res.breakdown["red_light"] == DEFAULT_PENALTIES["red_light"]
    assert bad_res.breakdown["rail_crossing_speed"] == DEFAULT_PENALTIES["rail_crossing_speed"]
    assert bad_res.breakdown["parking_miss"] == DEFAULT_PENALTIES["parking_miss"]
    assert bad_res.breakdown["parking_angle"] == DEFAULT_PENALTIES["parking_angle"]
    assert bad_res.breakdown["parking_not_stopped"] == DEFAULT_PENALTIES["parking_not_stopped"]
    assert bad_res.score == 0

    # Scenario generation from IR stays deterministic and references source IDs
    scenarios = build_pdd_scenarios(_sample_road_ir(), _sample_registry(), level_id="ivanovo_test")
    assert len(scenarios) == 3
    assert all(s.source_ids for s in scenarios)
