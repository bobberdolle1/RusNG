"""Tests for persistent geographic overrides and the offline HTML/Leaflet World Inspector."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from ivanovo2beam.buildings.footprints import BuildingFootprint
from ivanovo2beam.config import ProjectConfig
from ivanovo2beam.gis.projection import BBox
from ivanovo2beam.overrides import (
    ALLOWED_SOURCES,
    VALID_ACTIONS,
    VALID_TARGET_KINDS,
    OverrideEntry,
    OverrideStore,
    ProhibitedOverrideSourceError,
    apply_building_overrides,
    apply_road_overrides,
    guard_override_source,
)
from ivanovo2beam.roads.network import Road

REPO_ROOT = Path(__file__).resolve().parents[1]
CITY_SLICE_CFG = REPO_ROOT / "configs" / "ivanovo_city_slice.yaml"
WORLD_INSPECTOR_SCRIPT = REPO_ROOT / "scripts" / "world_inspector.py"


def _load_world_inspector_module():
    spec = importlib.util.spec_from_file_location("world_inspector_cli", WORLD_INSPECTOR_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["world_inspector_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def city_config() -> ProjectConfig:
    return ProjectConfig.load(CITY_SLICE_CFG)


def _make_building(
    osm_id: int,
    cx: float,
    cy: float,
    *,
    half_size: float = 10.0,
    klass: str = "apartments",
    levels: float = 5.0,
    height_m: float = 15.0,
    name: str = "",
) -> BuildingFootprint:
    ring = np.array(
        [
            [cx - half_size, cy - half_size],
            [cx + half_size, cy - half_size],
            [cx + half_size, cy + half_size],
            [cx - half_size, cy + half_size],
            [cx - half_size, cy - half_size],
        ],
        dtype=np.float64,
    )
    return BuildingFootprint(
        osm_id=osm_id,
        ring=ring,
        klass=klass,
        height_m=height_m,
        levels=levels,
        name=name,
        area_m2=float((2.0 * half_size) ** 2),
        height_source="levels",
        roof_shape="flat",
        material="brick",
        building_tag=klass,
        tags={"building": klass, "building:levels": str(int(levels))},
    )


def _make_road(
    osm_id: int,
    pts: list[tuple[float, float]],
    *,
    highway: str = "secondary",
    lanes: int = 2,
    width_m: float = 9.0,
    surface: str = "asphalt",
    oneway: bool = False,
    name: str = "Шереметевский проспект",
) -> Road:
    return Road(
        osm_id=osm_id,
        highway=highway,
        points=np.asarray(pts, dtype=np.float64),
        width_m=width_m,
        lanes=lanes,
        surface=surface,
        oneway=oneway,
        bridge=False,
        tunnel=False,
        layer=0,
        name=name,
        maxspeed_kph=60.0,
        priority=70,
        drivable=True,
        material_key="Asphalt",
        decal_material="road_asphalt_2lane",
    )


# --------------------------------------------------------------------------- #
# 1. OverrideEntry & Prohibited-Source License Guard
# --------------------------------------------------------------------------- #


def test_override_enums_and_prohibited_source_guard() -> None:
    expected_kinds = {
        "building",
        "road",
        "sign",
        "signal",
        "azs",
        "courtyard",
        "vegetation",
        "railway",
        "water",
        "custom_model",
    }
    assert set(VALID_TARGET_KINDS) == expected_kinds
    assert set(VALID_ACTIONS) == {"suppress", "modify", "replace_model", "add"}
    assert set(ALLOWED_SOURCES) == {"manual", "osm", "mapillary", "wikimedia_commons", "field_survey"}

    # Prohibited commercial panorama/tile extraction sources MUST be rejected
    for bad_src in ("google_street_view_extract", "yandex_panorama_extract", "google_maps_scrape"):
        with pytest.raises(ProhibitedOverrideSourceError, match="prohibited scrape source"):
            OverrideEntry(
                override_id=f"bad_{bad_src}",
                target_kind="building",
                action="modify",
                osm_id=101,
                source=bad_src,
            )

    # Prohibited source smuggled via fields["texture_source"] or model_path MUST also be rejected
    with pytest.raises(ProhibitedOverrideSourceError, match="texture_source"):
        OverrideEntry(
            override_id="bad_field_tex",
            target_kind="building",
            action="modify",
            osm_id=102,
            source="manual",
            fields={"levels": 5, "texture_source": "google_street_view_extract"},
        )

    with pytest.raises(ProhibitedOverrideSourceError, match="model_path"):
        OverrideEntry(
            override_id="bad_model_path",
            target_kind="custom_model",
            action="replace_model",
            osm_id=103,
            model_path="assets_external/yandex_panorama_extract/facade.dae",
            source="manual",
        )

    # Non-strict mode emits UserWarning and returns diagnostic list
    with pytest.warns(UserWarning, match="prohibited scrape source"):
        issues = guard_override_source(
            "google_street_view_extract",
            override_id="warn_check",
            strict=False,
        )
    assert len(issues) == 1

    # Citing Yandex Panoramas or Google Street View in free-text 'notes' as human visual reference IS allowed
    valid_visual_note = OverrideEntry(
        override_id="ok_visual_note",
        target_kind="road",
        action="modify",
        osm_id=41422270,
        fields={"lanes": 3, "oneway": True},
        source="manual",
        license="ODbL-1.0",
        notes="Verified 3 incoming lanes visually via Yandex Panoramas & Mapillary links.",
    )
    assert valid_visual_note.is_redistributable is True


# --------------------------------------------------------------------------- #
# 2. OverrideStore YAML/JSON Roundtrip, Lookups & Merge Deduplication
# --------------------------------------------------------------------------- #


def test_override_store_yaml_json_roundtrip_and_lookups(
    tmp_path: Path,
    city_config: ProjectConfig,
) -> None:
    proj = city_config.projection
    lon_a, lat_a = proj.world_to_geo(650.0, 500.0)
    lon_b, lat_b = proj.world_to_geo(1192.7, 638.8)

    e1 = OverrideEntry(
        override_id="ovr_bld_sheremetev_72",
        target_kind="building",
        action="modify",
        osm_id=200100,
        stable_id="building:way/200100",
        lon=lon_a,
        lat=lat_a,
        radius_m=20.0,
        fields={"levels": 9, "roof_shape": "flat", "material": "concrete"},
        source="mapillary",
        license="CC-BY-SA-4.0",
        confidence=0.95,
        notes="9-storey Brezhnevka block.",
        author="kiril",
        updated_at="2026-12-19T18:00:00Z",
    )
    e2 = OverrideEntry(
        override_id="ovr_azs_opti",
        target_kind="azs",
        action="modify",
        osm_id=300200,
        stable_id="rusng_fuel_300200",
        world_xy=(1192.7, 638.8),
        radius_m=25.0,
        fields={"brand": "Опти", "islands": 3},
        source="field_survey",
        license="ODbL-1.0",
        confidence=1.0,
        author="kiril",
        updated_at="2026-12-19T18:30:00Z",
    )

    store = OverrideStore(level_id="ivanovo_city_slice", entries=[e2, e1])
    yaml_path = tmp_path / "configs" / "overrides" / "ivanovo_city_slice.yaml"
    json_path = tmp_path / "configs" / "overrides" / "ivanovo_city_slice.json"

    store.save(yaml_path)
    first_yaml_bytes = yaml_path.read_bytes()
    loaded_yaml = OverrideStore.load(yaml_path, projection=proj)
    assert len(loaded_yaml) == 2

    # Save a second time to verify byte-for-byte determinism
    yaml_path_2 = tmp_path / "roundtrip2.yaml"
    loaded_yaml_no_proj = OverrideStore.load(yaml_path)
    loaded_yaml_no_proj.save(yaml_path_2)
    assert yaml_path_2.read_bytes() == first_yaml_bytes

    # JSON roundtrip + load_for_level
    loaded_yaml.save(json_path)
    loaded_json = OverrideStore.load(json_path, projection=proj)
    assert [e.override_id for e in loaded_json] == ["ovr_azs_opti", "ovr_bld_sheremetev_72"]

    auto_loaded = OverrideStore.load_for_level(tmp_path, "ivanovo_city_slice", projection=proj)
    assert len(auto_loaded) == 2

    # Lookup by osm_id and stable_id
    assert [e.override_id for e in loaded_yaml.lookup_by_osm_id(200100)] == ["ovr_bld_sheremetev_72"]
    assert loaded_yaml.lookup_by_osm_id(200100, target_kind="road") == []
    assert [e.override_id for e in loaded_yaml.lookup_by_stable_id("rusng_fuel_300200")] == ["ovr_azs_opti"]

    # Lookup spatial: world_xy radius, WGS84 lon/lat radius, bbox_world, and bbox_geo
    near_bld = loaded_yaml.lookup_spatial(world_xy=(655.0, 505.0), radius_m=10.0, projection=proj)
    assert [e.override_id for e in near_bld] == ["ovr_bld_sheremetev_72"]

    near_azs_geo = loaded_yaml.lookup_spatial(lon=lon_b, lat=lat_b, radius_m=5.0, projection=proj)
    assert [e.override_id for e in near_azs_geo] == ["ovr_azs_opti"]

    in_world_box = loaded_yaml.lookup_spatial(bbox_world=(600.0, 450.0, 700.0, 550.0), projection=proj)
    assert [e.override_id for e in in_world_box] == ["ovr_bld_sheremetev_72"]

    geo_box = BBox(west=lon_b - 0.001, south=lat_b - 0.001, east=lon_b + 0.001, north=lat_b + 0.001)
    in_geo_box = loaded_yaml.lookup_spatial(bbox_geo=geo_box, projection=proj)
    assert [e.override_id for e in in_geo_box] == ["ovr_azs_opti"]

    # Merge & deduplication on same target merges modify fields and prefers newer updated_at
    newer_update = OverrideEntry(
        override_id="ovr_bld_sheremetev_72_v2",
        target_kind="building",
        action="modify",
        osm_id=200100,
        stable_id="building:way/200100",
        world_xy=(650.0, 500.0),
        fields={"building_colour": "#d8d2c8"},
        source="wikimedia_commons",
        license="CC-BY-4.0",
        updated_at="2026-12-19T19:30:00Z",
    )
    merged = loaded_yaml.merge([newer_update])
    assert len(merged) == 2
    bld_merged = merged.lookup_by_osm_id(200100)[0]
    assert bld_merged.override_id == "ovr_bld_sheremetev_72_v2"
    assert bld_merged.fields["levels"] == 9
    assert bld_merged.fields["building_colour"] == "#d8d2c8"


# --------------------------------------------------------------------------- #
# 3. Affected Spatial Chunks for Incremental Rebuild Planning
# --------------------------------------------------------------------------- #


def test_affected_chunks_incremental_rebuild(city_config: ProjectConfig) -> None:
    proj = city_config.projection
    # Interior of chunk (1, 1) at 500 m grid: x=750, y=750, radius=10 m -> strictly [(1, 1)]
    e_interior = OverrideEntry(
        override_id="ovr_interior",
        target_kind="building",
        action="modify",
        osm_id=1001,
        world_xy=(750.0, 750.0),
        radius_m=10.0,
        fields={"levels": 4},
    )
    # Near chunk corner (500, 500) with radius 15 m -> overlaps (0,0), (0,1), (1,0), (1,1)
    lon_corner, lat_corner = proj.world_to_geo(495.0, 495.0)
    e_corner = OverrideEntry(
        override_id="ovr_corner",
        target_kind="road",
        action="modify",
        osm_id=1002,
        lon=lon_corner,
        lat=lat_corner,
        radius_m=15.0,
        fields={"lanes": 4},
    )

    base_store = OverrideStore(level_id="ivanovo_city_slice", entries=[e_interior])
    assert base_store.affected_chunks(500.0, projection=proj) == [(1, 1)]

    next_store = OverrideStore(level_id="ivanovo_city_slice", entries=[e_interior, e_corner])
    all_chunks = next_store.affected_chunks(500.0, projection=proj)
    assert all_chunks == [(0, 0), (0, 1), (1, 0), (1, 1)]

    # Incremental diff relative to base_store: e_interior is unchanged, only e_corner's 4 chunks rebuild
    diff_store = OverrideStore(
        level_id="ivanovo_city_slice",
        entries=[
            e_interior,
            OverrideEntry(
                override_id="ovr_far_east",
                target_kind="building",
                action="suppress",
                osm_id=1003,
                world_xy=(1620.0, -210.0),
                radius_m=5.0,
            ),
        ],
    )
    incremental = diff_store.affected_chunks(500.0, projection=proj, previous=base_store)
    assert incremental == [(3, -1)]


# --------------------------------------------------------------------------- #
# 4. Regeneration Survival: apply_building_overrides & apply_road_overrides
# --------------------------------------------------------------------------- #


def test_building_and_road_overrides_survive_regeneration(city_config: ProjectConfig) -> None:
    proj = city_config.projection

    store = OverrideStore(
        level_id="ivanovo_city_slice",
        entries=[
            # 1. Suppress intrusive canopy box
            OverrideEntry(
                override_id="sup_canopy_501",
                target_kind="building",
                action="suppress",
                osm_id=501,
                world_xy=(1190.0, 640.0),
            ),
            # 2. Modify apartment height/levels/material
            OverrideEntry(
                override_id="mod_apt_502",
                target_kind="building",
                action="modify",
                osm_id=502,
                world_xy=(650.0, 500.0),
                fields={"levels": 12, "height_m": 38.0, "roof_shape": "flat", "material": "concrete"},
            ),
            # 3. Replace procedural landmark with hero custom model (suppresses procedural box)
            OverrideEntry(
                override_id="hero_theater_503",
                target_kind="building",
                action="replace_model",
                osm_id=503,
                world_xy=(120.0, 220.0),
                model_path="assets_external/ivanovo_drama_theater.dae",
                source="wikimedia_commons",
                license="CC-BY-SA-4.0",
            ),
            # 4. Add missing courtyard substation building
            OverrideEntry(
                override_id="add_substation",
                target_kind="building",
                action="add",
                world_xy=(680.0, 515.0),
                fields={"klass": "industrial", "levels": 1, "height_m": 3.5, "width_m": 6.0, "depth_m": 5.0, "name": "ТП-14"},
            ),
            # 5. Suppress phantom service road
            OverrideEntry(
                override_id="sup_road_901",
                target_kind="road",
                action="suppress",
                osm_id=901,
                world_xy=(300.0, 300.0),
            ),
            # 6. Modify main avenue lanes, oneway, surface & speed
            OverrideEntry(
                override_id="mod_road_902",
                target_kind="road",
                action="modify",
                osm_id=902,
                world_xy=(650.0, 520.0),
                fields={"lanes": 4, "width_m": 14.0, "oneway": True, "surface": "concrete", "maxspeed_kph": 50.0},
            ),
            # 7. Add manual courtyard connector driveway
            OverrideEntry(
                override_id="add_road_connector",
                target_kind="road",
                action="add",
                world_xy=(665.0, 515.0),
                fields={
                    "highway": "service",
                    "points": [[650.0, 520.0], [680.0, 515.0]],
                    "width_m": 4.5,
                    "surface": "asphalt",
                    "name": "Дворовый проезд 72",
                },
            ),
        ],
    )

    def run_fresh_procedural_pass():
        raw_blds = [
            _make_building(501, 1190.0, 640.0, klass="commercial", levels=1, height_m=4.5),
            _make_building(502, 650.0, 500.0, klass="apartments", levels=5, height_m=15.0),
            _make_building(503, 120.0, 220.0, klass="commercial", levels=3, height_m=14.0),
        ]
        raw_roads = [
            _make_road(901, [(290.0, 300.0), (310.0, 300.0)], highway="service"),
            _make_road(902, [(600.0, 520.0), (700.0, 520.0)], highway="secondary", lanes=2, width_m=9.0),
        ]
        out_blds = apply_building_overrides(raw_blds, store, projection=proj)
        out_roads = apply_road_overrides(raw_roads, store, projection=proj)
        # Ensure raw inputs were not mutated
        assert raw_blds[1].levels == 5.0
        assert raw_roads[1].lanes == 2
        return out_blds, out_roads

    # Run two full simulated regenerations and verify manual overrides survive identically
    blds_pass1, roads_pass1 = run_fresh_procedural_pass()
    blds_pass2, roads_pass2 = run_fresh_procedural_pass()

    assert [b.osm_id for b in blds_pass1] == [b.osm_id for b in blds_pass2]
    assert 501 not in {b.osm_id for b in blds_pass1}
    assert 503 not in {b.osm_id for b in blds_pass1}
    assert len(store.get_model_replacements(target_kind="building")) == 1

    mod_b = next(b for b in blds_pass1 if b.osm_id == 502)
    assert mod_b.levels == 12.0
    assert mod_b.height_m == 38.0
    assert mod_b.material == "concrete"
    assert mod_b.height_source == "override"
    assert mod_b.tags["building:levels"] == "12.0"
    assert mod_b.tags["rusng:override_id"] == "mod_apt_502"

    added_b = next(b for b in blds_pass1 if b.osm_id < 0)
    assert added_b.name == "ТП-14"
    assert added_b.height_m == 3.5

    assert [r.osm_id for r in roads_pass1] == [r.osm_id for r in roads_pass2]
    assert 901 not in {r.osm_id for r in roads_pass1}

    mod_r = next(r for r in roads_pass1 if r.osm_id == 902)
    assert mod_r.lanes == 4
    assert mod_r.width_m == 14.0
    assert mod_r.oneway is True
    assert mod_r.surface == "concrete"
    assert mod_r.decal_material == "road1_concrete"
    assert mod_r.maxspeed_kph == 50.0
    assert mod_r.surface_provenance == "override"

    added_r = next(r for r in roads_pass1 if r.osm_id < 0)
    assert added_r.highway == "service"
    assert added_r.name == "Дворовый проезд 72"
    assert added_r.length_m == pytest.approx(30.4138, rel=1e-3)


# --------------------------------------------------------------------------- #
# 5. Offline HTML/Leaflet World Inspector CLI & Round-Trip Override Template
# --------------------------------------------------------------------------- #


def test_world_inspector_generates_valid_html_layers_links_and_template(
    tmp_path: Path,
    city_config: ProjectConfig,
) -> None:
    inspector = _load_world_inspector_module()
    proj = city_config.projection

    level_dir = tmp_path / "levels" / "ivanovo_city_slice"
    (level_dir / "main" / "MissionGroup" / "level_objects" / "road_network").mkdir(parents=True)
    (level_dir / "main" / "MissionGroup" / "fuel_stations").mkdir(parents=True)
    (level_dir / "facilities").mkdir(parents=True)

    # 1. SceneTree DecalRoad items (NDJSON)
    road_items = [
        {
            "class": "DecalRoad",
            "name": "way41422270",
            "material": "road_asphalt_2lane",
            "oneWay": True,
            "lanesLeft": 0,
            "lanesRight": 3,
            "speedLimit": 16.67,
            "drivability": 1.0,
            "nodes": [
                [600.0, 500.0, 122.5, 10.5],
                [650.0, 510.0, 122.8, 10.5],
                [700.0, 520.0, 123.0, 10.5],
            ],
        }
    ]
    (
        level_dir / "main" / "MissionGroup" / "level_objects" / "road_network" / "items.level.json"
    ).write_text("\n".join(json.dumps(x) for x in road_items) + "\n", encoding="utf-8")

    # 2. Railways (with one valid elevated track and one Z=0 defect track)
    rail_doc = {
        "version": 2,
        "level_id": "ivanovo_city_slice",
        "gauge_default_m": 1.52,
        "tracks": [
            {
                "osm_id": 77001,
                "railway": "rail",
                "name": "Иваново — Шуя",
                "gauge_m": 1.52,
                "electrified": True,
                "bridge": False,
                "tunnel": False,
                "length_m": 120.0,
                "points": [[500.0, 400.0, 121.4], [620.0, 410.0, 121.8]],
            },
            {
                "osm_id": 77002,
                "railway": "rail",
                "name": "Broken Z0 Siding",
                "gauge_m": 1.52,
                "electrified": False,
                "bridge": False,
                "tunnel": False,
                "length_m": 80.0,
                "points": [[510.0, 380.0, 0.0], [590.0, 380.0, 0.0]],
            },
        ],
        "level_crossings": [
            {"osm_id": 88001, "position": [560.0, 405.0], "track_count": 2, "has_barrier": True, "has_lights": True}
        ],
        "platforms": [
            {"osm_id": 88002, "name": "Платформа 1", "is_area": False, "height_m": 1.1, "points": [[520.0, 402.0], [580.0, 407.0]]}
        ],
        "stations": [],
    }
    (level_dir / "railways_map.json").write_text(json.dumps(rail_doc), encoding="utf-8")

    # 3. Native BeamNG 0.41 AZS Fuel Facilities + Scene Nodes
    fuel_nodes = [
        {
            "name": "rusng_fuel_300200_pump_1_area",
            "class": "BeamNGGameplayArea",
            "position": [1192.7, 638.8, 124.0],
        },
        {
            "name": "rusng_fuel_300200_pump_1_icon",
            "class": "BeamNGPointOfInterest",
            "position": [1192.7, 638.8, 126.0],
        },
    ]
    (level_dir / "main" / "MissionGroup" / "fuel_stations" / "items.level.json").write_text(
        "\n".join(json.dumps(x) for x in fuel_nodes) + "\n",
        encoding="utf-8",
    )
    (level_dir / "facilities" / "rusng_fuel.facilities.json").write_text(
        json.dumps(
            {
                "gasStations": [
                    {
                        "id": "rusng_fuel_300200",
                        "name": "АЗС Опти",
                        "energyTypes": ["gasoline", "diesel"],
                        "pumps": [["rusng_fuel_300200_pump_1_area", "rusng_fuel_300200_pump_1_icon"]],
                        "prices": {"gasoline": {"priceBaseline": 59.8}},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # 4. WorldFeatureIR with a low-confidence flagged feature
    lon_wf, lat_wf = proj.world_to_geo(820.0, 610.0)
    (level_dir / "world_features.json").write_text(
        json.dumps(
            {
                "features": [
                    {
                        "stable_id": "poi:church_vvedenskaya",
                        "osm_id": 939122,
                        "lon": lon_wf,
                        "lat": lat_wf,
                        "world_xy": [820.0, 610.0],
                        "category": "building",
                        "name": "Свято-Введенский монастырь",
                        "source": "osm",
                        "confidence": 0.62,
                        "tags": {"religion": "christian", "denomination": "russian_orthodox"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # 5. Active Override file
    ovr_yaml_path = tmp_path / "active_overrides.yaml"
    OverrideStore(
        level_id="ivanovo_city_slice",
        entries=[
            OverrideEntry(
                override_id="ovr_test_road_41422270",
                target_kind="road",
                action="modify",
                osm_id=41422270,
                world_xy=(650.0, 510.0),
                radius_m=18.0,
                fields={"lanes": 3, "oneway": True},
                source="manual",
                license="ODbL-1.0",
            )
        ],
    ).save(ovr_yaml_path)

    out_html = tmp_path / "inspector" / "city_slice_inspector.html"
    tpl_yaml = tmp_path / "exported_template.yaml"

    rc = inspector.main(
        [
            "--level-dir",
            str(level_dir),
            "--config",
            str(CITY_SLICE_CFG),
            "--overrides",
            str(ovr_yaml_path),
            "--out",
            str(out_html),
            "--export-template-overrides",
            str(tpl_yaml),
        ]
    )
    assert rc == 0
    assert out_html.is_file()
    assert tpl_yaml.is_file()

    # Verify exported template YAML parses cleanly back into OverrideStore
    reloaded_tpl = OverrideStore.load(tpl_yaml, projection=proj)
    assert len(reloaded_tpl) == 1

    # Also test fresh blank template export when no prior overrides exist
    fresh_tpl = tmp_path / "fresh_template.yaml"
    inspector.export_override_template(fresh_tpl, level_id="ivanovo_city_slice", projection=proj)
    fresh_parsed = yaml.safe_load(fresh_tpl.read_text(encoding="utf-8"))
    assert fresh_parsed["level_id"] == "ivanovo_city_slice"
    assert fresh_parsed["overrides"] == []

    # Verify HTML structure, layers, external panorama links & Copy Override YAML helper
    html_text = out_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "leaflet.js" in html_text
    assert "https://tile.openstreetmap.org/{z}/{x}/{y}.png" in html_text
    assert "World_Imagery/MapServer/tile" in html_text
    assert "Copy Override YAML" in html_text
    assert "https://www.mapillary.com/app/" in html_text
    assert "https://commons.wikimedia.org/wiki/Special:Nearby" in html_text
    assert "https://yandex.ru/maps/" in html_text
    assert "map_action=pano" in html_text

    # Extract embedded JSON data block and assert all GeoJSON layers populated accurately
    m = re.search(
        r'<script id="rusng-inspector-data" type="application/json">(.*?)</script>',
        html_text,
        flags=re.DOTALL,
    )
    assert m is not None
    embedded = json.loads(m.group(1))
    counts = embedded["meta"]["counts"]
    assert counts["roads"] == 1
    assert counts["railways"] == 4  # 2 tracks + 1 crossing + 1 platform
    assert counts["azs_pois"] == 2  # 1 AZS Opti + 1 WorldFeatureIR church
    assert counts["overrides"] == 1
    assert counts["affected_chunks"] == 2  # y=510 +/- 18m crosses y=500 into chunks (1,0) & (1,1)
    assert counts["defects"] >= 2  # Z=0 rail defect + low-confidence 0.62 WorldFeatureIR


def test_spatial_only_matching_legacy_bridge_and_navgraph_layers(
    tmp_path: Path,
    city_config: ProjectConfig,
) -> None:
    inspector = _load_world_inspector_module()
    proj = city_config.projection

    # Spatial-only road & building matching via WGS84 lon/lat + radius_m
    lon_pt, lat_pt = proj.world_to_geo(650.0, 520.0)
    spatial_road_ovr = OverrideEntry(
        override_id="spatial_road_speed_calm",
        target_kind="road",
        action="modify",
        lon=lon_pt,
        lat=lat_pt,
        radius_m=8.0,
        fields={"maxspeed_kph": 40.0},
        source="field_survey",
        license="ODbL-1.0",
    )
    # Snippet roundtrip check (matches Copy Override YAML output format)
    snippet_list = yaml.safe_load(spatial_road_ovr.to_yaml_snippet())
    store = OverrideStore.from_dict(
        {
            "level_id": "ivanovo_city_slice",
            "overrides": snippet_list,
            "excluded_building_ids": [777],
            "building_overrides": {"888": {"levels": 7}},
        },
        projection=proj,
    )
    assert len(store) == 3

    legacy_dict = store.to_legacy_local_overrides()
    assert legacy_dict["excluded_building_ids"] == [777]
    assert legacy_dict["building_overrides"]["888"]["levels"] == 7

    attr_source = store.build_attribution_source_entry()
    assert attr_source["id"] == "geographic_overrides"
    assert attr_source["redistributable"] is True
    assert attr_source["entry_count"] == 3

    roads = [_make_road(1234, [(600.0, 520.0), (700.0, 520.0)], highway="secondary")]
    updated_roads = apply_road_overrides(roads, store, projection=proj)
    assert updated_roads[0].maxspeed_kph == 40.0

    # Verify rusng_navigation.json + rusng_map_index.json + signals.json + manifest.json ingestion
    nav_level = tmp_path / "nav_level"
    nav_level.mkdir(parents=True)
    (nav_level / "rusng_map_index.json").write_text(
        json.dumps(
            {
                "streets": [{"osm_id": 55501, "name": "проспект Ленина", "highway": "primary"}],
                "pois": [{"name": "Площадь Революции", "world_xy": [-10.0, 18.0], "category": "square"}],
            }
        ),
        encoding="utf-8",
    )
    (nav_level / "rusng_navigation.json").write_text(
        json.dumps(
            {
                "nodes": {
                    "n1": {"pos": [-10.0, 18.0, 115.0]},
                    "n2": {"pos": [40.0, 68.0, 115.5]},
                },
                "edges": [
                    {
                        "id": "way55501_lane0",
                        "osm_id": 55501,
                        "from": "n1",
                        "to": "n2",
                        "lanes": 3,
                        "oneWay": True,
                        "speedLimit": 16.67,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (nav_level / "signals.json").write_text(
        json.dumps({"controllers": [{"id": "sig_rev_sq", "pos": [-8.0, 20.0, 115.0]}]}),
        encoding="utf-8",
    )
    (nav_level / "manifest.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    (nav_level / "attribution.json").write_text(json.dumps({"redistributable": True}), encoding="utf-8")

    data = inspector.collect_inspector_data(nav_level, city_config, store=store)
    assert data["meta"]["counts"]["roads"] == 1
    assert data["layers"]["roads"]["features"][0]["properties"]["name"] == "проспект Ленина"
    assert data["layers"]["roads"]["features"][0]["properties"]["oneway"] is True
    assert data["meta"]["counts"]["azs_pois"] == 2  # 1 map_index POI + 1 signal controller
    assert "rusng_navigation.json" in data["meta"]["discovered_artifacts"]
    assert "rusng_map_index.json" in data["meta"]["discovered_artifacts"]

