"""Tests for AZS Unified Functional Complex & Block-Level Russian Courtyard System."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from shapely.geometry import Polygon

from ivanovo2beam.beamng.night_lighting import DEFAULT_LIGHT_CATEGORIES, DEFAULT_WINDOW_PREFIXES
from ivanovo2beam.buildings.footprints import BuildingFootprint
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData, OsmWay
from ivanovo2beam.urban.courtyards import (
    PARKING_SPOT_LENGTH_M,
    PARKING_SPOT_WIDTH_M,
    cluster_residential_blocks,
    extract_osm_courtyard_features,
    plan_courtyard_blocks,
)
from ivanovo2beam.urban.dressing import export_urban_dressing
from ivanovo2beam.urban.fuel_facilities import (
    FACILITY_REGISTRY,
    FUEL_STATIONS_GROUP,
    PUMP_LANE_BOX_SCALE,
    FacilityKind,
    build_azs_night_objects,
    compute_azs_suppression_zones,
    emit_fuel_station_facilities,
    extract_fuel_station_sites,
    filter_suppressed_azs_buildings,
    site_has_exterior_shop,
)
from ivanovo2beam.world_constraints import KeepoutCategory, SpatialKeepoutIndex

BBOX = BBox(west=40.8, south=56.8, east=41.5, north=57.1)


def _rect_ring(w: float, h: float, x0: float = 0.0, y0: float = 0.0) -> np.ndarray:
    return np.array(
        [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h], [x0, y0]],
        dtype=np.float64,
    )


def _check_lua_balanced(src: str) -> None:
    """Lightweight static check that Lua block openers match ``end`` keywords."""
    cleaned = re.sub(r"--[^\n]*", "", src)
    cleaned = re.sub(r'"[^"]*"', '""', cleaned)
    tokens = re.findall(r"\b(?:function|if|for|while|repeat|do|then|end|until)\b", cleaned)
    depth = 0
    for tok in tokens:
        if tok in ("function", "if", "for", "while"):
            depth += 1
        elif tok == "end":
            depth -= 1
            assert depth >= 0, f"Unexpected 'end' in Lua:\n{src}"
    assert depth == 0, f"Unbalanced Lua blocks (remaining depth={depth}):\n{src}"


def _make_osm_with_world_pts(
    projection: object,
    *,
    ways: list[tuple[int, list[tuple[float, float]], dict[str, str]]] = (),
    nodes: list[tuple[int, tuple[float, float], dict[str, str]]] = (),
) -> OsmData:
    osm = OsmData()
    nid = 1
    for oid, pts_xy, tags in ways:
        node_ids: list[int] = []
        for x, y in pts_xy:
            lon, lat = projection.world_to_geo(x, y)  # type: ignore[attr-defined]
            osm.nodes[nid] = (float(lon), float(lat))
            node_ids.append(nid)
            nid += 1
        if len(pts_xy) >= 3 and pts_xy[0] == pts_xy[-1]:
            node_ids[-1] = node_ids[0]
        osm.ways.append(OsmWay(id=oid, nodes=tuple(node_ids), tags=dict(tags)))
    for node_id, (x, y), tags in nodes:
        lon, lat = projection.world_to_geo(x, y)  # type: ignore[attr-defined]
        osm.nodes[node_id] = (float(lon), float(lat))
        osm.node_tags[node_id] = dict(tags)
    return osm


class TestAzsFacilitiesAndSuppression:
    def test_facility_registry_has_fuel_and_future_stubs(self) -> None:
        assert FacilityKind.FUEL in FACILITY_REGISTRY
        assert FACILITY_REGISTRY[FacilityKind.FUEL].implemented is True
        assert FACILITY_REGISTRY[FacilityKind.FUEL].has_native_beamng_facility is True
        for stub_kind in (
            FacilityKind.STO,
            FacilityKind.PARKING,
            FacilityKind.GARAGE,
            FacilityKind.EV_CHARGER,
            FacilityKind.CARWASH,
        ):
            assert stub_kind in FACILITY_REGISTRY
            assert FACILITY_REGISTRY[stub_kind].implemented is False

    def test_suppression_removes_roof_and_small_shed_preserves_exterior_shop(self) -> None:
        proj = make_projection(BBOX)
        osm = _make_osm_with_world_pts(
            proj,
            ways=[
                (
                    5001,
                    [(10.0, 10.0), (26.0, 10.0), (26.0, 22.0), (10.0, 22.0), (10.0, 10.0)],
                    {"amenity": "fuel", "name": "АЗС Север", "fuel:octane_95": "yes", "fuel:diesel": "yes"},
                )
            ],
            # Nearby duplicate node within 25 m must dedupe cleanly in favor of the way
            nodes=[(5002, (18.0, 16.0), {"amenity": "fuel"})],
        )
        road = SimpleNamespace(points=[(0.0, 0.0), (60.0, 0.0)], width_m=8.0, drivable=True, bridge=False, tunnel=False)
        sites = extract_fuel_station_sites(osm, proj, roads=[road])
        assert len(sites) == 1
        site = sites[0]
        assert site.osm_id == 5001
        assert site.energy_types == ("gasoline", "diesel")
        assert site.display_name == "АЗС Север"

        buildings = [
            # Fuel way polygon itself -> MUST suppress
            BuildingFootprint(5001, _rect_ring(16.0, 12.0, 10.0, 10.0), "fuel", 5.0, 1.0, "", 192.0, "default"),
            # Canopy/roof within 22 m -> MUST suppress
            BuildingFootprint(6001, _rect_ring(12.0, 8.0, 12.0, 12.0), "roof", 5.0, 1.0, "", 96.0, "default"),
            # Small low-rise shed overlapping pump forecourt -> MUST suppress
            BuildingFootprint(6002, _rect_ring(6.0, 5.0, 14.0, 13.0), "yes", 3.2, 1.0, "", 30.0, "default"),
            # Real exterior OSM operator shop outside pump zone -> MUST PRESERVE
            BuildingFootprint(6003, _rect_ring(10.0, 8.0, 30.0, 14.0), "retail", 4.0, 1.0, "Магазин АЗС", 80.0, "default"),
            # Far residential building -> MUST PRESERVE
            BuildingFootprint(6004, _rect_ring(30.0, 14.0, 80.0, 60.0), "apartments", 15.0, 5.0, "Дом", 420.0, "levels"),
        ]

        zones = compute_azs_suppression_zones(sites)
        assert len(zones) == 1
        kept, suppressed_ids = filter_suppressed_azs_buildings(buildings, sites)
        assert suppressed_ids == {5001, 6001, 6002}
        assert {b.osm_id for b in kept} == {6003, 6004}
        assert site_has_exterior_shop(site, kept) is True

    def test_island_count_scales_with_footprint(self) -> None:
        proj = make_projection(BBOX)
        osm = _make_osm_with_world_pts(
            proj,
            ways=[
                (10, [(0.0, 0.0), (14.0, 0.0), (14.0, 12.0), (0.0, 12.0), (0.0, 0.0)], {"amenity": "fuel"}),
                (20, [(100.0, 0.0), (125.0, 0.0), (125.0, 20.0), (100.0, 20.0), (100.0, 0.0)], {"amenity": "fuel"}),
                (30, [(200.0, 0.0), (240.0, 0.0), (240.0, 24.0), (200.0, 24.0), (200.0, 0.0)], {"amenity": "fuel"}),
            ],
        )
        sites = extract_fuel_station_sites(osm, proj)
        counts = {s.osm_id: s.island_count for s in sites}
        assert counts == {10: 2, 20: 3, 30: 4}

    def test_emit_native_beamng_fuel_facilities_and_lua_safety(self, tmp_path: Path) -> None:
        proj = make_projection(BBOX)
        osm = _make_osm_with_world_pts(
            proj,
            nodes=[(7001, (50.0, 20.0), {"amenity": "fuel", "brand": "ТестТопливо"})],
        )
        road = SimpleNamespace(points=[(0.0, 0.0), (100.0, 0.0)], width_m=8.0, drivable=True, bridge=False, tunnel=False)
        sites = extract_fuel_station_sites(osm, proj, roads=[road])
        mod_root = tmp_path / "mod"
        level_dir = mod_root / "levels" / "ivanovo-test"

        res = emit_fuel_station_facilities(
            level_dir,
            "ivanovo-test",
            sites,
            ground_z=lambda x, y: 100.0 + 0.01 * x,
            mod_root=mod_root,
        )
        assert res.station_count == 1
        assert res.pump_lane_count == 4  # 2 islands x 2 lanes each

        # Check BeamNG 0.41 facilities JSON schema
        fac_data = json.loads(res.facilities_json_path.read_text(encoding="utf-8"))
        assert "gasStations" in fac_data
        gs = fac_data["gasStations"][0]
        assert gs["id"] == "rusng_fuel_7001"
        assert gs["energyTypes"] == ["gasoline", "diesel"]
        assert len(gs["pumps"]) == 4
        assert "gasoline" in gs["prices"] and "diesel" in gs["prices"]
        assert "priceBaseline" in gs["prices"]["gasoline"]

        # Check scene JSONL nodes (BeamNGGameplayArea + BeamNGPointOfInterest)
        lines = [json.loads(ln) for ln in res.scene_items_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        areas = [o for o in lines if o["class"] == "BeamNGGameplayArea"]
        pois = [o for o in lines if o["class"] == "BeamNGPointOfInterest"]
        assert len(areas) == 4 and len(pois) == 4
        for area in areas:
            assert area["__parent"] == FUEL_STATIONS_GROUP
            assert tuple(area["scale"]) == PUMP_LANE_BOX_SCALE
            assert len(area["rotationMatrix"]) == 9

        # Check Lua hook syntax & ZERO global setting mutations
        assert res.lua_extension_path.name == "rusngIvanovoTestFuel.lua"
        assert "_" not in res.extension_stem
        lua_src = res.lua_extension_path.read_text(encoding="utf-8")
        _check_lua_balanced(lua_src)
        assert "onGetRawPoiListForLevel" in lua_src
        assert "freeroam_gasStations.formatGasStationPoi" in lua_src
        assert "settings.setValue" not in lua_src
        assert "saveSettings" not in lua_src

        # Check contract #13 night light names — no shapeless TSStatic emitted by default
        night_objs_default = build_azs_night_objects("ivanovo-test", sites[0], lambda _x, _y: 100.0)
        lights = [o for o in night_objs_default if o["class"] == "SpotLight"]
        lit_default = [o for o in night_objs_default if o["class"] == "TSStatic"]
        assert len(lights) == 2
        assert len(lit_default) == 0
        azs_light_prefix = next(c.prefix for c in DEFAULT_LIGHT_CATEGORIES if c.role == "azs")
        assert all(o["name"].startswith(azs_light_prefix) for o in lights)
        assert all(o["isEnabled"] is False for o in lights)

        # When a real shape_name is supplied, lit TSStatic includes it
        night_objs = build_azs_night_objects(
            "ivanovo-test",
            sites[0],
            lambda _x, _y: 100.0,
            shape_name="/levels/ivanovo-test/art/shapes/urban/azs_fascia.dae",
        )
        lit = [o for o in night_objs if o["class"] == "TSStatic"]
        assert len(lit) == 1
        assert lit[0]["shapeName"] == "/levels/ivanovo-test/art/shapes/urban/azs_fascia.dae"
        assert any(lit[0]["name"].startswith(p) for p, role in DEFAULT_WINDOW_PREFIXES.items() if role == "azs")
        assert lit[0]["useInstanceRenderData"] is True
        assert lit[0]["rusngAllNight"] == "1"


class TestBlockLevelCourtyards:
    def test_clusters_residential_buildings_and_prioritizes_osm(self) -> None:
        proj = make_projection(BBOX)
        # 2 nearby apartment buildings enclosing a shared courtyard around (50, 40)
        bldgs = [
            BuildingFootprint(101, _rect_ring(40.0, 12.0, 30.0, 15.0), "apartments", 15.0, 5.0, "Дом 1", 480.0, "levels"),
            BuildingFootprint(102, _rect_ring(40.0, 12.0, 30.0, 53.0), "apartments", 15.0, 5.0, "Дом 2", 480.0, "levels"),
            # Far away apartment block -> separate cluster
            BuildingFootprint(103, _rect_ring(30.0, 12.0, 220.0, 120.0), "apartments", 15.0, 5.0, "Дом 3", 360.0, "levels"),
        ]
        clusters = cluster_residential_blocks(bldgs, cluster_distance_m=48.0)
        assert len(clusters) == 2
        sizes = sorted(len(c) for c in clusters)
        assert sizes == [1, 2]

        # Real OSM playground + pitch + parking in block 1 -> procedural fill MUST NOT duplicate them!
        osm = _make_osm_with_world_pts(
            proj,
            ways=[
                (
                    8001,
                    [(35.0, 31.0), (47.0, 31.0), (47.0, 41.0), (35.0, 41.0), (35.0, 31.0)],
                    {"leisure": "playground"},
                ),
                (
                    8002,
                    [(50.0, 30.0), (66.0, 30.0), (66.0, 44.0), (50.0, 44.0), (50.0, 30.0)],
                    {"leisure": "pitch"},
                ),
                (
                    8003,
                    [(35.0, 44.0), (58.0, 44.0), (58.0, 51.0), (35.0, 51.0), (35.0, 44.0)],
                    {"amenity": "parking"},
                ),
            ],
            nodes=[(8004, (40.0, 27.0), {"entrance": "yes"})],
        )
        road = SimpleNamespace(points=[(0.0, 0.0), (300.0, 0.0)], width_m=8.0, drivable=True, bridge=False, tunnel=False)
        feats = extract_osm_courtyard_features(osm, proj)
        assert len(feats.playgrounds) == 1
        assert len(feats.pitches) == 1
        assert len(feats.parking_lots) == 1
        assert len(feats.entrances) == 1

        plan = plan_courtyard_blocks(
            buildings=bldgs,
            roads=[road],
            osm_data=osm,
            projection=proj,
            ground_z=lambda x, y: 100.0,
            level_id="test_level",
        )
        blk1 = next(b for b in plan.blocks if 101 in b.building_osm_ids)
        assert blk1.has_osm_playground is True
        assert blk1.has_osm_pitch is True
        assert blk1.has_osm_parking is True
        # No duplicate procedural playground/pitch/parking inside blk1!
        assert not any(z.kind in {"playground", "pitch", "parking"} for z in blk1.zones)
        assert len(plan.osm_zones) == 3
        assert len(plan.parking_spots) > 0
        for sp in plan.parking_spots:
            assert sp.width_m == PARKING_SPOT_WIDTH_M
            assert sp.length_m == PARKING_SPOT_LENGTH_M
            assert sp.accessible is True
            assert sp.linked_road_pt is not None

        # Courtyard lamps follow contract #13 prefix
        cy_prefix = next(c.prefix for c in DEFAULT_LIGHT_CATEGORIES if c.role == "courtyard")
        assert len(plan.light_objects) >= 3
        assert all(o["name"].startswith(cy_prefix) for o in plan.light_objects)

    def test_keepout_prevents_overlap_with_water_and_azs(self) -> None:
        bldgs = [
            BuildingFootprint(201, _rect_ring(40.0, 12.0, 20.0, 10.0), "apartments", 15.0, 5.0, "", 480.0, "levels"),
            BuildingFootprint(202, _rect_ring(40.0, 12.0, 20.0, 50.0), "apartments", 15.0, 5.0, "", 480.0, "levels"),
        ]
        road = SimpleNamespace(points=[(0.0, 0.0), (120.0, 0.0)], width_m=8.0, drivable=True, bridge=False, tunnel=False)
        # Waterbody covering the entire left half of the courtyard
        lake = Polygon([(10.0, 20.0), (42.0, 20.0), (42.0, 52.0), (10.0, 52.0)])
        azs_poly = Polygon([(43.0, 22.0), (62.0, 22.0), (62.0, 50.0), (43.0, 50.0)])

        ko = SpatialKeepoutIndex.from_scene(
            roads=[road],
            buildings=bldgs,
            water=[lake],
            azs_sites=[azs_poly],
        )
        plan = plan_courtyard_blocks(
            buildings=bldgs,
            roads=[road],
            keepout=ko,
            ground_z=lambda _x, _y: 100.0,
            level_id="test_ko",
        )
        for blk in plan.blocks:
            for zone in blk.zones:
                cx, cy = zone.center_xy
                assert not lake.contains(zone.polygon.centroid)
                assert not azs_poly.contains(zone.polygon.centroid)
                assert ko.is_clear(cx, cy, categories=[KeepoutCategory.WATER, KeepoutCategory.AZS])
                assert not zone.polygon.intersects(lake)
                assert not zone.polygon.intersects(azs_poly)

    def test_end_to_end_export_urban_dressing_with_azs_and_courtyards(self, tmp_path: Path) -> None:
        proj = make_projection(BBOX)
        osm = _make_osm_with_world_pts(
            proj,
            nodes=[(9001, (20.0, 18.0), {"amenity": "fuel", "name": "АЗС Юг"})],
            ways=[
                (
                    9002,
                    [(85.0, 28.0), (100.0, 28.0), (100.0, 40.0), (85.0, 40.0), (85.0, 28.0)],
                    {"leisure": "playground"},
                ),
            ],
        )
        road = SimpleNamespace(points=[(0.0, 0.0), (160.0, 0.0)], width_m=8.0, drivable=True, bridge=False, tunnel=False)
        bldgs = [
            BuildingFootprint(301, _rect_ring(36.0, 12.0, 70.0, 12.0), "apartments", 15.0, 5.0, "", 432.0, "levels"),
            BuildingFootprint(302, _rect_ring(36.0, 12.0, 70.0, 48.0), "apartments", 15.0, 5.0, "", 432.0, "levels"),
        ]
        mod_root = tmp_path / "mod"
        level_dir = mod_root / "levels" / "rusng_test"
        objs, stats = export_urban_dressing(
            buildings=bldgs,
            roads=[road],
            osm_data=osm,
            projection=proj,
            level_id="rusng_test",
            level_dir=level_dir,
            generate_textures=False,
            terrain_sampler=lambda _x, _y: 100.0,
            mod_root=mod_root,
        )
        assert stats.fuel_stations == 1
        assert stats.fuel_pump_lanes == 4
        assert stats.courtyard_blocks >= 1
        assert stats.playgrounds >= 1
        assert stats.night_lights_emitted >= 3
        assert (level_dir / "facilities" / "rusng_fuel.facilities.json").exists()
        assert (level_dir / "main" / "MissionGroup" / FUEL_STATIONS_GROUP / "items.level.json").exists()
        assert (mod_root / "lua" / "ge" / "extensions" / "rusngRusngTestFuel.lua").exists()
        assert any(o.get("class") == "BeamNGGameplayArea" for o in stats.fuel_scene_nodes)
        assert any(o.get("class") == "BeamNGPointOfInterest" for o in stats.fuel_scene_nodes)
        assert any(o.get("name", "").startswith("rusng_azs_light_") for o in stats.night_light_objects)
        assert any(o.get("name", "").startswith("rusng_lamp_courtyard_") for o in stats.night_light_objects)
        assert len(objs) == stats.chunks
