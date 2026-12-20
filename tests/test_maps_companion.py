"""Tests for RusNG wayfinding boards, BigMap generator, and offline Companion server."""

from __future__ import annotations

import json
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from ivanovo2beam.beamng.bigmap import (
    apply_bigmap_to_scene_tree,
    build_bigmap_bundle,
    classify_world_feature_category,
    merge_spawn_points_into_info,
)
from ivanovo2beam.beamng.level import SceneTree
from ivanovo2beam.roads.semantics import (
    ConfidenceLevel,
    RoadNetworkIR,
    RoadSegmentIR,
    RuleProvenance,
    SettlementZoneIR,
    SpatialReservationIndex,
    UrbanExportIR,
)
from ivanovo2beam.roads.wayfinding import (
    format_address_plaque_lines,
    format_river_label,
    plan_wayfinding_boards,
)
from ivanovo2beam.world_ir import WorldFeatureIR

# Import scripts/rusng_companion.py directly
_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import rusng_companion  # noqa: E402


def _make_segment(
    segment_id: str,
    pts_xy: list[tuple[float, float]],
    *,
    highway: str = "primary",
    width_m: float = 7.0,
    bridge: bool = False,
    oneway: bool = False,
    street_name: str = "",
    road_ref: str = "",
) -> RoadSegmentIR:
    arr = np.asarray(pts_xy, dtype=np.float64)
    z = np.zeros(len(pts_xy), dtype=np.float64)
    length = float(np.sum(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))))
    return RoadSegmentIR(
        segment_id=segment_id,
        osm_way_id=abs(hash(segment_id)) % 100000,
        start_node_id=1,
        end_node_id=2,
        node_ids=(1, 2),
        points_xy=arr,
        points_z=z,
        length_m=length,
        highway=highway,
        role="arterial",
        surface="asphalt",
        paved=True,
        drivable=True,
        bridge=bridge,
        tunnel=False,
        layer=1 if bridge else 0,
        oneway=oneway,
        roundabout=False,
        divided=False,
        width_m=width_m,
        lanes_forward=1,
        lanes_backward=0 if oneway else 1,
        lanes=(),
        speed_limit_kph=60.0,
        overtaking_zones=(),
        marking_zones=(),
        in_settlement=False,
        settlement_name="",
        settlement_kind="",
        road_ref=road_ref,
        street_name=street_name,
        priority_rank=1,
        access="yes",
        service="",
        provenance={"test": RuleProvenance("test", ConfidenceLevel.EXPLICIT, "fixture")},
    )


def _make_sample_network() -> RoadNetworkIR:
    main_seg = _make_segment(
        "seg_main",
        [(-120.0, 0.0), (120.0, 0.0)],
        width_m=8.0,
        street_name="ул. Ленина",
        road_ref="Р-152",
    )
    bridge_seg = _make_segment(
        "seg_bridge_uvod",
        [(120.0, 0.0), (200.0, 0.0)],
        width_m=9.0,
        bridge=True,
        road_ref="Р-152",
    )
    zone = SettlementZoneIR(
        settlement_id="set_kokhma",
        osm_id=5001,
        name="Кохма",
        place_kind="town",
        polygon_xy=((-50.0, -60.0), (50.0, -60.0), (50.0, 60.0), (-50.0, 60.0)),
        bounds=(-50.0, -60.0, 50.0, 60.0),
        speed_limit_kph=60.0,
        is_white_sign=True,
        provenance=RuleProvenance("osm", ConfidenceLevel.EXPLICIT, "fixture"),
    )
    urban = UrbanExportIR(
        carriageway_edges=(),
        crosswalk_polys=(),
        junction_polys=(),
        island_polys=(),
        sidewalk_corridors=(),
        driveway_anchors=(),
        bus_bay_anchors=(),
        reservation_index=SpatialReservationIndex(cell_size_m=16.0),
    )
    return RoadNetworkIR(
        segments=(main_seg, bridge_seg),
        junctions=(),
        crosswalks=(),
        bus_stops=(),
        level_crossings=(),
        settlements=(zone,),
        rules=(),
        turn_restrictions=(),
        urban=urban,
    )


def _sample_world_features() -> list[WorldFeatureIR]:
    return [
        WorldFeatureIR(
            stable_id="azs_1",
            osm_id=101,
            world_xy=(10.0, 12.0),
            z=1.0,
            category="fuel",
            name="АЗС Газпромнефть",
            address={"street": "ул. Ленина", "housenumber": "12"},
            tags={"amenity": "fuel"},
        ),
        WorldFeatureIR(
            stable_id="st_1",
            osm_id=102,
            world_xy=(30.0, 14.0),
            z=1.0,
            category="station",
            name="Станция Кохма",
            address={"street": "Вокзальная ул.", "housenumber": "1"},
            tags={"railway": "station"},
        ),
        WorldFeatureIR(
            stable_id="ch_1",
            osm_id=103,
            world_xy=(-10.0, 16.0),
            z=2.0,
            category="church",
            name="Благовещенский храм",
            tags={"amenity": "place_of_worship"},
        ),
        WorldFeatureIR(
            stable_id="lm_1",
            osm_id=104,
            world_xy=(60.0, 15.0),
            z=1.5,
            category="landmark",
            name="Монумент",
            tags={"historic": "monument"},
        ),
        WorldFeatureIR(
            stable_id="pk_1",
            osm_id=105,
            world_xy=(20.0, -18.0),
            z=0.5,
            category="parking",
            name="Парковка у площади",
            tags={"amenity": "parking"},
        ),
        WorldFeatureIR(
            stable_id="sh_1",
            osm_id=106,
            world_xy=(-20.0, -14.0),
            z=1.0,
            category="shop",
            name="Магнит",
            address={"street": "ул. Ленина", "housenumber": "5"},
            tags={"shop": "supermarket"},
        ),
        WorldFeatureIR(
            stable_id="ind_1",
            osm_id=107,
            world_xy=(90.0, -20.0),
            z=0.0,
            category="industrial",
            name="Текстильный комбинат",
            tags={"landuse": "industrial"},
        ),
    ]


# --------------------------------------------------------------------------- #
# Wayfinding tests
# --------------------------------------------------------------------------- #


def test_wayfinding_formatting_helpers() -> None:
    assert format_river_label("Уводь") == "р. Уводь"
    assert format_river_label("р. Теза") == "р. Теза"
    assert format_river_label("Волга") == "р. Волга"
    assert format_river_label("") == ""
    assert format_address_plaque_lines({"street": "ул. Ленина", "housenumber": "12"}) == ("ул. Ленина", "д. 12")
    assert format_address_plaque_lines({"street": "ул. Мира"}) == ("ул. Мира",)


def test_wayfinding_boards_settlement_river_address_and_keepout(tmp_path: Path) -> None:
    net = _make_sample_network()
    features = _sample_world_features()
    reservations = SpatialReservationIndex(cell_size_m=16.0)
    plan = plan_wayfinding_boards(
        net,
        world_features=features,
        bridge_waterways={"seg_bridge_uvod": "Уводь"},
        reservations=reservations,
        min_keepout_m=1.25,
    )
    # Two crossings (-50 and +50), each with fwd + bwd => 4 settlement boards (5.23.1 / 5.24.1)
    assert len(plan.settlement_boards) == 4
    codes = {b.gost_code for b in plan.settlement_boards}
    assert codes == {"5.23.1", "5.24.1"}
    assert all(b.lines == ("КОХМА",) for b in plan.settlement_boards)
    assert all(b.lane_clearance_m >= 1.25 for b in plan.settlement_boards)

    # River plates for Uvod bridge (fwd + bwd)
    assert len(plan.river_plates) == 2
    assert all(p.lines == ("р. Уводь",) for p in plan.river_plates)
    assert all(p.gost_code == "river" for p in plan.river_plates)

    # Address plaques (3 features have address dicts)
    assert len(plan.address_plaques) == 3
    assert all(p.gost_code == "6.10.2" for p in plan.address_plaques)
    assert all(p.lane_clearance_m >= 1.25 for p in plan.address_plaques)

    # Export JSON & verify CyrillicBoardSpec conversion
    spec = plan.settlement_boards[0].to_cyrillic_board_spec()
    assert spec.gost_code in {"5.23.1", "5.24.1"}
    out = plan.export_json(tmp_path / "wayfinding.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["counts"]["total"] == 9

    # Determinism check
    plan2 = plan_wayfinding_boards(
        net,
        world_features=features,
        bridge_waterways={"seg_bridge_uvod": "Уводь"},
    )
    assert [b.content_key for b in plan2.settlement_boards] == [b.content_key for b in plan.settlement_boards]


# --------------------------------------------------------------------------- #
# BigMap tests
# --------------------------------------------------------------------------- #


def test_bigmap_categories_spawnspheres_and_info_merge() -> None:
    features = _sample_world_features()
    cats = [classify_world_feature_category(f) for f in features]
    assert set(cats) == {"azs", "station", "church", "landmark", "parking", "shop", "industrial"}

    bundle = build_bigmap_bundle(features, level_id="ivanovo_test")
    # All categories except "shop" get QuickTravel SpawnSpheres by default
    assert bundle.counts["pois"] == 7
    assert bundle.counts["spawn_spheres"] == 6
    assert bundle.counts["spawn_points"] == 6

    # Deterministic persistentIds across rebuilds
    bundle2 = build_bigmap_bundle(features, level_id="ivanovo_test")
    assert [s["persistentId"] for s in bundle.spawn_spheres] == [s["persistentId"] for s in bundle2.spawn_spheres]

    for sphere in bundle.spawn_spheres:
        assert sphere["class"] == "SpawnSphere"
        assert sphere["dataBlock"] == "SpawnSphereMarker"
        assert len(sphere["rotationMatrix"]) == 9
    for poi in bundle.pois:
        assert poi["class"] == "BeamNGPointOfInterest"
        assert poi["uiName"]

    info = {"title": "Test", "spawnPoints": [{"objectname": "spawn_default", "translationId": "t", "preview": "p.png"}]}
    merged = merge_spawn_points_into_info(info, bundle)
    assert len(merged["spawnPoints"]) == 7

    tree = SceneTree(level_id="ivanovo_test")
    apply_bigmap_to_scene_tree(tree, bundle)
    assert len(tree.objects[("PlayerDropPoints",)]) == 6
    assert len(tree.objects[("BigMap",)]) == 7


# --------------------------------------------------------------------------- #
# Companion A* Router & HTTP server tests
# --------------------------------------------------------------------------- #


def test_companion_astar_oneway_and_speed_limit() -> None:
    # A -> B (one-way, 100 m @ 10 m/s = 10 s)
    # A -> C -> B (one-way, 100+100 m @ 30 m/s = 6.67 s -> faster!)
    nav_v1 = {
        "schema_version": 1,
        "nodes": [
            {"id": "A", "position": [0.0, 0.0, 0.0], "segment_id": "s_lenin"},
            {"id": "B", "position": [100.0, 0.0, 0.0], "segment_id": "s_lenin"},
            {"id": "C", "position": [50.0, 50.0, 0.0], "segment_id": "s_fast"},
        ],
        "edges": [
            {"from": "A", "to": "B", "oneWay": True, "speedLimit": 10.0, "drivability": 1.0, "segment_id": "s_lenin"},
            {"from": "A", "to": "C", "oneWay": True, "speedLimit": 30.0, "drivability": 1.0, "segment_id": "s_fast"},
            {"from": "C", "to": "B", "oneWay": True, "speedLimit": 30.0, "drivability": 1.0, "segment_id": "s_fast"},
        ],
    }
    router = rusng_companion.CompanionRouter(
        nav_v1,
        street_names_by_segment={"s_lenin": "ул. Ленина", "s_fast": "Проспект Мира"},
    )
    fwd = router.route((0.0, 0.0), (100.0, 0.0))
    assert fwd["ok"] is True
    assert fwd["node_ids"] == ["A", "C", "B"]
    assert fwd["next_street"] == "Проспект Мира"
    assert fwd["eta_s"] < 10.0
    assert len(fwd["steps"]) >= 3

    # Reverse route MUST fail on strictly one-way graph
    rev = router.route((100.0, 0.0), (0.0, 0.0))
    assert rev["ok"] is False

    # Compact schema v2 smoke test
    nav_v2 = {
        "schema_version": 2,
        "sources": [[101, "primary", "arterial", 0]],
        "nodes": [
            [0.0, 0.0, 0.0, 3.5, 1],
            [80.0, 0.0, 0.0, 3.5, 1],
        ],
        "edges": [[1, 2, 16.7]],
    }
    router_v2 = rusng_companion.CompanionRouter(nav_v2)
    res_v2 = router_v2.route((0.0, 0.0), (80.0, 0.0))
    assert res_v2["ok"] is True
    assert res_v2["distance_m"] == pytest.approx(80.0, abs=0.5)
    assert router_v2.route((80.0, 0.0), (0.0, 0.0))["ok"] is False


def test_companion_http_server_routes_and_offline_html(tmp_path: Path) -> None:
    (tmp_path / "rusng_map_index.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "level": "ivanovo_demo",
                "settlements": [{"name": "Кохма", "kind": "town", "center_xy": [0, 0], "segment_count": 2}],
                "streets": [
                    {
                        "name": "ул. Ленина",
                        "road_ref": "Р-152",
                        "settlement": "Кохма",
                        "highways": ["primary"],
                        "segment_ids": ["s1"],
                        "center_xy": [50, 0],
                        "length_m": 100.0,
                    }
                ],
                "pois": [],
                "railway": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "railways_map.json").write_text(
        json.dumps(
            {
                "level": "ivanovo_demo",
                "tracks": [{"points": [[0, -20, 0], [100, -20, 0]]}],
                "stations": [{"name": "Кохма-Пасс.", "kind": "station", "position": [50, -20]}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "world_features.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "level_id": "ivanovo_demo",
                "features": [f.to_dict() for f in _sample_world_features()[:2]],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "rusng_navigation.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "level": "ivanovo_demo",
                "nodes": [
                    {"id": "n1", "position": [0.0, 0.0, 0.0], "segment_id": "s1"},
                    {"id": "n2", "position": [100.0, 0.0, 0.0], "segment_id": "s1"},
                ],
                "edges": [
                    {"from": "n1", "to": "n2", "oneWay": True, "speedLimit": 20.0, "drivability": 1.0, "segment_id": "s1"}
                ],
            }
        ),
        encoding="utf-8",
    )

    server, _ = rusng_companion.create_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "<canvas" in html
        assert "localStorage" in html
        assert "http://" not in html and "https://" not in html  # strictly offline

        health = json.loads(urllib.request.urlopen(f"{base}/api/health").read().decode("utf-8"))
        assert health == {"ok": True, "offline": True, "level": "ivanovo_demo"}

        search_q = urllib.parse.quote("Ленина")
        search = json.loads(urllib.request.urlopen(f"{base}/api/search?q={search_q}").read().decode("utf-8"))
        assert any(r["name"] == "ул. Ленина" for r in search["results"])

        route = json.loads(
            urllib.request.urlopen(f"{base}/api/route?from_x=0&from_y=0&to_x=100&to_y=0").read().decode("utf-8")
        )
        assert route["ok"] is True
        assert route["next_street"] == "ул. Ленина"

        req = urllib.request.Request(
            f"{base}/api/telemetry",
            data=json.dumps({"x": 42.5, "y": -5.0, "z": 1.0, "heading": 0.5, "speedMps": 15.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        post_resp = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
        assert post_resp["ok"] is True
        telem = json.loads(urllib.request.urlopen(f"{base}/api/telemetry").read().decode("utf-8"))
        assert telem["connected"] is True
        assert telem["x"] == pytest.approx(42.5)
    finally:
        server.shutdown()
        server.server_close()


def test_companion_lua_naming_contract(tmp_path: Path) -> None:
    ext = rusng_companion.companion_extension_name("ivanovo_shuya_v2")
    assert ext == "rusngIvanovoShuyaV2Companion"
    assert "_" not in ext

    lua_path = rusng_companion.write_companion_lua(tmp_path, "ivanovo_shuya_v2", host="127.0.0.1", port=8765)
    assert lua_path.name == "rusngIvanovoShuyaV2Companion.lua"
    content = lua_path.read_text(encoding="utf-8")
    assert "M.onExtensionLoaded = M.load" in content
    assert "M.onExtensionUnloaded = M.unload" in content
    assert "http://127.0.0.1:8765/api/telemetry" in content


def test_companion_router_preserves_zero_length_junction_connectors() -> None:
    nav = {
        "schema_version": 2,
        "nodes": [
            [0.0, 0.0, 0.0, 3.0, 1],
            [50.0, 0.0, 0.0, 3.0, 1],
            [50.0, 0.0, 0.0, 3.0, 1],  # zero-length collinear connector node
            [100.0, 0.0, 0.0, 3.0, 1],
        ],
        "edges": [
            [1, 2, 16.7],
            [2, 3, 16.7],  # zero-length junction connector
            [3, 4, 16.7],
        ],
        "sources": [[101, "secondary", "collector", 0]],
    }
    router = rusng_companion.CompanionRouter(nav)
    res = router.route((0.0, 0.0), (100.0, 0.0))
    assert res["ok"] is True
    assert res["distance_m"] == pytest.approx(100.0, abs=0.5)
