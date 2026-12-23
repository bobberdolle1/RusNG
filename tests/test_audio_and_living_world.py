"""Unit tests for BeamNG 0.41 spatial audio and living-world generators."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ivanovo2beam.beamng.audio import (
    DEFAULT_MAIN_WIND_EVENT,
    DEFAULT_ROOMTONE_EVENT,
    VERIFIED_AMBIENT_TRACKS,
    VERIFIED_RIBBON_EVENTS,
    AudioConfig,
    AudioZoneSpec,
    ForestShapeEntry,
    RibbonSpec,
    build_forest_audio_sfx_lines,
    build_ribbon_audio_sfx_records,
    build_sfx_emitters,
    export_spatial_audio,
)
from ivanovo2beam.urban.living_world import (
    PLATE_TEMPLATE_ID,
    RUSSIAN_PLATE_LATIN_CHARS,
    RUSSIAN_PLATE_REGION,
    BusRouteSpec,
    BusStopSpec,
    LivingWorldConfig,
    build_bus_stops_metadata,
    build_buslines_payload,
    build_license_plate_template,
    build_living_world_schedule,
    export_living_world,
    generate_sample_rus37_plates,
    parse_osm_bus_routes,
)


def _parse_jsonl(raw: str) -> list[dict]:
    stripped = raw.strip()
    if not stripped:
        return []
    return [json.loads(line) for line in stripped.splitlines()]


def _capture_fs_writes(monkeypatch: pytest.MonkeyPatch) -> dict[Path, str]:
    written: dict[Path, str] = {}

    def fake_mkdir(self: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False) -> None:
        return None

    def fake_write_text(self: Path, data: str, encoding: str | None = None, errors: str | None = None, newline: str | None = None) -> int:
        written[self] = data
        return len(data)

    monkeypatch.setattr(Path, "mkdir", fake_mkdir)
    monkeypatch.setattr(Path, "write_text", fake_write_text)
    return written


def test_forest_audio_sfx_schema_and_dedup() -> None:
    shapes = [
        ForestShapeEntry("/levels/ivanovo/art/shapes/trees/birch_a.dae", include=True, class_sel=2, class_ovr=1),
        ForestShapeEntry("/levels/ivanovo/art/shapes/trees/birch_a.dae", include=True, class_sel=2, class_ovr=1),
        ForestShapeEntry("/levels/ivanovo/art/shapes/rocks/rock_a.dae", include=False, class_sel=1, class_ovr=0),
    ]
    lines = build_forest_audio_sfx_lines(shapes)
    assert len(lines) == 3
    meta = lines[0]
    assert meta["type"] == "meta"
    assert meta["version"] == 1
    assert meta["mainEvent"] == DEFAULT_MAIN_WIND_EVENT
    assert meta["roomtoneEnabled"] == 1
    assert meta["roomtoneEvent"] == DEFAULT_ROOMTONE_EVENT
    assert lines[1]["type"] == "shape"
    assert lines[1]["include"] == 0
    assert lines[2]["include"] == 1


def test_forest_audio_rejects_unverified_wind_event() -> None:
    cfg = AudioConfig(main_wind_event="event:>Fake>Wind")
    with pytest.raises(ValueError, match=r"Unverified BeamNG 0\.41 wind event"):
        build_forest_audio_sfx_lines([], cfg)


def test_ribbon_audio_sfx_schema_and_skipping() -> None:
    ribbons = [
        RibbonSpec(
            name="Uvod River",
            kind="river",
            nodes=[(0.0, 0.0, 100.0), (50.0, 20.0, 99.5, 12.0)],
            depth=8.0,
        ),
        RibbonSpec(name="Short", kind="river", nodes=[(0.0, 0.0, 0.0)]),
        RibbonSpec(name="Main Ave", kind="road", nodes=[(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)]),
    ]
    records, skipped = build_ribbon_audio_sfx_records(ribbons)
    assert len(records) == 1
    rec = records[0]
    # Exact BeamNG 0.41 key spelling verified in snowy_mountain.zip
    assert "persistantId" in rec
    assert rec["isEnabled"] == 1
    assert rec["isUpRibbon"] == 1
    assert rec["eventNameA"] in VERIFIED_RIBBON_EVENTS
    assert rec["eventNameA"] == rec["eventNameF"] == rec["eventNameL"] == rec["eventNameR"] == rec["eventNameB"]
    assert rec["nodes"] == [
        {"x": 0.0, "y": 0.0, "z": 100.0, "depth": 8.0},
        {"x": 50.0, "y": 20.0, "z": 99.5, "depth": 12.0},
    ]
    reasons = {item["name"]: item["reason"] for item in skipped}
    assert reasons["Short"] == "fewer_than_2_nodes"
    assert reasons["Main Ave"].startswith("no_verified_event_for_kind:road")


def test_sfx_emitters_culling_dedup_and_overrides() -> None:
    zones = [
        AudioZoneSpec("ind_a", "industrial", (10.0, 10.0, 100.0), max_distance=150.0, reference_distance=12.0),
        AudioZoneSpec("ind_close", "industrial", (15.0, 12.0, 100.0), max_distance=150.0),
        AudioZoneSpec("ind_far", "industrial", (500.0, 500.0, 100.0)),
        AudioZoneSpec("pwr_a", "power_plant", (80.0, 10.0, 100.0), max_distance=120.0),
        AudioZoneSpec("bell_skip", "church_bell", (20.0, 20.0, 105.0)),
        AudioZoneSpec("rail_local", "rail", (30.0, 30.0, 100.0), track="/levels/ivanovo/art/sound/rail_amb.ogg"),
        AudioZoneSpec("reverb_2d", "forest", (0.0, 0.0, 100.0), track="snapshot:>Reverb_ATT_Forest", is_3d=False),
    ]
    cfg = AudioConfig(
        emitter_cull_center=(0.0, 0.0),
        emitter_cull_radius_m=200.0,
        min_emitter_spacing_m=30.0,
        max_emitters=4,
    )
    emitters, skipped = build_sfx_emitters(zones, cfg)
    names = [e["name"] for e in emitters]
    assert "ind_a" in names
    assert "ind_close" not in names
    assert "ind_far" not in names
    assert "bell_skip" not in names
    assert "pwr_a" in names
    assert "rail_local" in names
    assert "reverb_2d" in names

    reverb = next(e for e in emitters if e["name"] == "reverb_2d")
    assert reverb["is3D"] is False
    for em in emitters:
        assert em["class"] == "SFXEmitter"
        assert em["__parent"] == "Audio"
        assert em["useTrackDescriptionOnly"] is True
        assert em["scale"] == [em["maxDistance"]] * 3
        assert em["track"] in VERIFIED_AMBIENT_TRACKS or em["track"].endswith(".ogg")

    skip_reasons = {s["name"]: s["reason"] for s in skipped}
    assert skip_reasons["ind_close"] == "spacing_dedup"
    assert skip_reasons["ind_far"] == "outside_cull_radius"
    assert skip_reasons["bell_skip"] == "no_verified_track_for_kind:church_bell"


def test_export_spatial_audio_writes_files_and_respects_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    written = _capture_fs_writes(monkeypatch)
    disabled = export_spatial_audio(Path("levels/off"), config=AudioConfig(enabled=False))
    assert disabled.files_written == []
    assert written == {}

    res = export_spatial_audio(
        Path("levels/lvl"),
        forest_shapes=[ForestShapeEntry("/levels/ivanovo/art/shapes/trees/pine.dae")],
        ribbons=[RibbonSpec("Talka", [(0.0, 0.0, 90.0), (10.0, 10.0, 89.0)])],
        zones=[AudioZoneSpec("sub_1", "substation", (5.0, 5.0, 95.0))],
    )
    assert res.forest_path is not None and res.forest_path in written
    assert res.ribbon_path is not None and res.ribbon_path in written
    assert res.emitters_path is not None and res.emitters_path in written
    assert res.forest_shape_count == 1
    assert res.ribbon_count == 1
    assert res.emitter_count == 1
    assert len(_parse_jsonl(written[res.forest_path])) == 2
    assert len(_parse_jsonl(written[res.ribbon_path])) == 1
    assert len(_parse_jsonl(written[res.emitters_path])) == 1


def test_license_plate_template_rusng_37_schema() -> None:
    tpl = build_license_plate_template()
    assert tpl["type"] == "licenseplate"
    assert tpl["version"] == 3
    assert "52-11" in tpl["format"]
    assert "30-15" in tpl["format"]
    fmt52 = tpl["format"]["52-11"]
    assert fmt52["size"] == [1024, 196]
    assert fmt52["segments"] == [[0, 1], [1, 4], [4, 6]]

    nodes = {n["name"]: n for n in fmt52["root"]["children"]}
    assert "plate_border" in nodes and nodes["plate_border"]["type"] == "box"
    assert "divider" in nodes and nodes["divider"]["type"] == "box"
    assert 0.72 <= nodes["divider"]["style"]["left"] / 1024.0 <= 0.76
    assert "bolt_left" in nodes and "bolt_right" in nodes
    assert nodes["seg1"]["text"] == "{seg1}"
    assert nodes["seg2"]["text"] == "{seg2}"
    assert nodes["seg3"]["text"] == "{seg3}"
    # Authentic GOST R 50577-2018 Type 1 height ratio: 58 mm letters vs 76 mm digits (~0.74-0.78)
    assert nodes["seg1"]["fontSize"] == nodes["seg3"]["fontSize"]
    ratio = nodes["seg1"]["fontSize"] / nodes["seg2"]["fontSize"]
    assert 0.70 <= ratio <= 0.80
    # Shared baseline alignment
    b1 = nodes["seg1"]["style"]["top"] + nodes["seg1"]["style"]["height"]
    b2 = nodes["seg2"]["style"]["top"] + nodes["seg2"]["style"]["height"]
    b3 = nodes["seg3"]["style"]["top"] + nodes["seg3"]["style"]["height"]
    assert b1 == b2 == b3
    # Region box: big 37 + RUS + bordered tricolor flag
    assert nodes["region_code"]["text"] == RUSSIAN_PLATE_REGION
    assert nodes["region_code"]["fontSize"] >= 110
    assert nodes["rus_label"]["text"] == "RUS"
    for name in ("flag_border", "flag_white", "flag_blue", "flag_red"):
        assert name in nodes and nodes[name]["type"] == "box"
    assert nodes["flag_white"]["color"].lower() == "#ffffff"
    assert nodes["flag_blue"]["color"].lower() == "#0039a6"
    assert nodes["flag_red"]["color"].lower() == "#d52b1e"

    # Official 12-char GOST charset only (no forbidden Latin letters)
    charset = tpl["vars"]["plate"]["charsets"]["c"]
    assert charset == RUSSIAN_PLATE_LATIN_CHARS
    assert len(charset) == 12
    assert set(charset).isdisjoint(set("DFGIJLNQRSUVWZ"))
    assert tpl["vars"]["region"]["default"] == RUSSIAN_PLATE_REGION
    assert tpl["rusngMeta"]["templateId"] == PLATE_TEMPLATE_ID
    assert "GOST R 50577-2018" in tpl["rusngMeta"]["standard"]

    samples = generate_sample_rus37_plates(20, seed=37)
    assert len(samples) == 20
    assert samples == generate_sample_rus37_plates(20, seed=37)
    for plate in samples:
        main, reg = plate.split(" ")
        assert reg == "37"
        assert len(main) == 6
        assert main[0] in RUSSIAN_PLATE_LATIN_CHARS
        assert main[1:4].isdigit()
        assert main[4] in RUSSIAN_PLATE_LATIN_CHARS
        assert main[5] in RUSSIAN_PLATE_LATIN_CHARS


def test_parse_osm_bus_routes_and_empty_handling() -> None:
    assert parse_osm_bus_routes([]) == []
    elements = [
        {"type": "node", "id": 1, "lat": 57.00, "lon": 40.97, "tags": {"highway": "bus_stop", "name": "Pl. Pushkina"}},
        {"type": "node", "id": 2, "lat": 57.01, "lon": 40.98, "tags": {"public_transport": "platform", "name": "Vokzal"}},
        {"type": "node", "id": 3, "lat": 57.02, "lon": 40.99, "tags": {"highway": "crossing"}},
        {
            "type": "relation",
            "id": 100,
            "tags": {"route": "bus", "ref": "7", "name": "Pushkina - Vokzal", "to": "Vokzal", "colour": "#d62828"},
            "members": [
                {"type": "node", "ref": 1, "role": "stop"},
                {"type": "node", "ref": 3, "role": ""},
                {"type": "node", "ref": 2, "role": "platform"},
            ],
        },
    ]
    routes = parse_osm_bus_routes(
        elements,
        coord_fn=lambda lon, lat: (lon * 100.0, lat * 100.0),
        height_fn=lambda x, y: 120.0,
    )
    assert len(routes) == 1
    assert routes[0].route_id == "7"
    assert routes[0].color == "#d62828"
    assert len(routes[0].stops) == 2
    assert routes[0].stops[0].position[2] == 120.0


def test_buslines_payload_and_empty_routes() -> None:
    empty_payload = build_buslines_payload("ivanovo", [])
    assert empty_payload == {"version": 1, "routes": []}

    route = BusRouteSpec(
        route_id="1",
        name="Center Loop",
        direction="Vokzal",
        stops=[
            BusStopSpec("bs_1", "Start", (0.0, 0.0, 100.0)),
            BusStopSpec("bs_2", "End", (100.0, 0.0, 101.0)),
        ],
        preview="01_Vokzal.png",
        mission_start_pos=(5.0, 0.0, 100.0),
    )
    payload = build_buslines_payload("ivanovo", [route])
    assert payload["version"] == 1
    assert len(payload["routes"]) == 1
    r0 = payload["routes"][0]
    assert r0["routeID"] == "1"
    assert r0["variance"] == "a"
    assert r0["name"] == "levels.ivanovo.buslines.routes.1a"
    assert r0["tasklist"] == ["bs_1", "bs_2"]
    assert r0["spawnLocation"]["pos"] == {"x": 0.0, "y": 0.0, "z": 100.0}
    assert r0["spawnLocation"]["rotAngAxisF"] == {"x": 0, "y": 0, "z": 1, "w": 0.0}
    assert r0["previews"] == ["01_Vokzal.png"]
    assert r0["missionStartTriggerPos"] == {"x": 5.0, "y": 0.0, "z": 100.0}

    meta = build_bus_stops_metadata("ivanovo", [route])
    assert len(meta["stops"]) == 2
    assert meta["stops"][0]["routeIds"] == ["1"]


def test_living_world_schedule_toggles_and_export(monkeypatch: pytest.MonkeyPatch) -> None:
    written = _capture_fs_writes(monkeypatch)
    default_sched = build_living_world_schedule("ivanovo")
    assert default_sched["features"]["trafficSchedule"] is True
    assert default_sched["features"]["regionalEvents"] is False
    assert default_sched["events"]["schedule"] == []
    assert len(default_sched["traffic"]["windows"]) >= 4
    assert "center" in default_sched["traffic"]["districts"]

    res = export_living_world(
        Path("levels/lvl"),
        "ivanovo",
        osm_elements=[],
        config=LivingWorldConfig(regional_events_enabled=True),
    )
    assert res.plate_template_path is not None and res.plate_template_path in written
    assert res.buslines_path is not None and res.buslines_path in written
    assert res.busstops_metadata_path is not None and res.busstops_metadata_path in written
    assert res.living_world_config_path is not None and res.living_world_config_path in written
    assert res.bus_route_count == 0
    assert res.bus_stop_count == 0

    written_sched = json.loads(written[res.living_world_config_path])
    assert written_sched["events"]["enabled"] is True
    assert len(written_sched["events"]["schedule"]) == 2
    assert all(not ev["activeByDefault"] for ev in written_sched["events"]["schedule"])

    disabled = export_living_world(Path("levels/off"), "ivanovo", config=LivingWorldConfig(enabled=False))
    assert disabled.files_written == []
