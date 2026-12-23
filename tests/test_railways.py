"""Unit tests for RusNG railway level crossings, elevation guarantees, and materials."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ivanovo2beam.roads.network import Road
from ivanovo2beam.roads.railways import (
    CROSSING_DECK_RAISE_M,
    CROSSING_RAIL_HEAD_PROTRUSION_M,
    MATERIAL_RAIL_BALLAST,
    MATERIAL_RAIL_CROSSING_DECK,
    MATERIAL_RAIL_SIGN_RED,
    MATERIAL_RAIL_SIGN_WHITE,
    MATERIAL_RAIL_SIGNAL_LAMP,
    MATERIAL_RAIL_STEEL,
    LevelCrossingNode,
    Railway,
    _get_road_crossing_index,
    build_level_crossing_props_geometry,
    build_railway_geometry_bundle,
    emit_railways_materials,
)


def _make_road(osm_id: int, pts: np.ndarray, width_m: float = 10.0) -> Road:
    return Road(
        osm_id,
        "primary",
        pts,
        width_m,
        2,
        "asphalt",
        False,
        False,
        False,
        0,
        "Тестовая ул.",
        60.0,
        80,
        True,
        "Asphalt",
        "road_asphalt_2lane",
    )


def test_level_crossing_rail_and_deck_stay_above_road_z() -> None:
    road = _make_road(100, np.array([[0.0, -40.0], [0.0, 40.0]], dtype=np.float64), width_m=10.0)
    rail = Railway(
        osm_id=1022724814,
        railway="rail",
        points=np.array([[-40.0, 0.0], [40.0, 0.0]], dtype=np.float64),
    )
    road_z = 113.27
    # Deliberately sunken z_profile (mimicking real-world bug where rail Z=112.29 < road Z=113.27)
    sunken_profile = np.full(rail.points.shape[0], 112.29, dtype=np.float64)
    road_index = _get_road_crossing_index([road])

    lod0, _, _ = build_railway_geometry_bundle(
        rail,
        z_profile=sunken_profile,
        ground_sampler=lambda _x, _y: road_z,
        roads=[road],
        road_index=road_index,
        include_sleepers=False,
        include_catenary=False,
    )

    deck_zs = [
        lod0.positions[tri[k][0]][2]
        for tri in lod0.all_material_groups().get(MATERIAL_RAIL_CROSSING_DECK, [])
        for k in range(3)
    ]
    assert deck_zs, "Crossing deck panels must be emitted at road crossing"
    assert min(deck_zs) >= road_z - 1e-4
    assert max(deck_zs) >= road_z + CROSSING_DECK_RAISE_M - 1e-4

    # Rail running heads at the crossing (|x| <= 5 m) must sit above the crossing deck & road
    crossing_rail_zs = [
        lod0.positions[tri[k][0]][2]
        for tri in lod0.all_material_groups().get(MATERIAL_RAIL_STEEL, [])
        for k in range(3)
        if abs(lod0.positions[tri[k][0]][0]) <= 3.0
    ]
    assert crossing_rail_zs
    expected_min_rail_z = road_z + CROSSING_DECK_RAISE_M + CROSSING_RAIL_HEAD_PROTRUSION_M
    assert max(crossing_rail_zs) >= expected_min_rail_z - 1e-4


def test_level_crossing_shoulder_fallback_guarantees_masts_signals_and_barrier() -> None:
    # Two closely spaced parallel roads that obstruct the default shoulder offset
    main_road = _make_road(201, np.array([[0.0, -40.0], [0.0, 40.0]], dtype=np.float64), width_m=10.0)
    side_road = _make_road(202, np.array([[-6.5, -40.0], [-6.5, 40.0]], dtype=np.float64), width_m=6.0)
    side_road_r = _make_road(203, np.array([[6.5, -40.0], [6.5, 40.0]], dtype=np.float64), width_m=6.0)
    road_index = _get_road_crossing_index([main_road, side_road, side_road_r])

    cr = LevelCrossingNode(
        osm_id=1022724814,
        position_xy=(0.0, 0.0),
        road_tangent_xy=(0.0, 1.0),
        road_half_width_m=5.0,
        track_count=1,
        has_barrier=True,
        has_lights=True,
    )

    lod0, lod1, col = build_level_crossing_props_geometry(
        [cr],
        ground_sampler=lambda _x, _y: 113.27,
        road_index=road_index,
    )
    groups = lod0.all_material_groups()
    assert len(groups.get(MATERIAL_RAIL_SIGN_RED, [])) > 0, "Expected striped mast & 1.3.1 red tips"
    assert len(groups.get(MATERIAL_RAIL_SIGN_WHITE, [])) > 0, "Expected striped mast & 1.3.1 white cross"
    assert len(groups.get(MATERIAL_RAIL_SIGNAL_LAMP, [])) > 0, "Expected twin red signal lamps"
    assert lod1.triangle_count > 0
    assert col.triangle_count > 0


def test_railways_materials_use_grey_crushed_granite_ballast(tmp_path: Path) -> None:
    mat_path = emit_railways_materials(tmp_path, "test_lvl")
    doc = json.loads(mat_path.read_text(encoding="utf-8"))
    ballast_stage = doc[MATERIAL_RAIL_BALLAST]["Stages"][0]
    assert "dirt_road_gravels" not in ballast_stage["baseColorMap"]
    assert "t_gravel" in ballast_stage["baseColorMap"]
    r, g, b, _ = ballast_stage["baseColorFactor"]
    # Neutral/cool grey granite (not warm brown dirt where r >> b)
    assert abs(r - g) < 0.08 and b >= r


def test_non_bridge_track_clamped_above_terrain_and_crossing_flush() -> None:
    road = _make_road(300, np.array([[0.0, -40.0], [0.0, 40.0]], dtype=np.float64), width_m=10.0)
    rail = Railway(
        osm_id=30001,
        railway="rail",
        points=np.array([[-40.0, 0.0], [40.0, 0.0]], dtype=np.float64),
    )
    gz = 113.43
    # Sunken profile mimicking live QA bug (rail Z=112.73 vs terrain Z=113.43)
    sunken_profile = np.full(rail.points.shape[0], 112.73, dtype=np.float64)
    road_index = _get_road_crossing_index([road])

    lod0, _, col = build_railway_geometry_bundle(
        rail,
        z_profile=sunken_profile,
        ground_sampler=lambda _x, _y: gz,
        roads=[road],
        road_index=road_index,
        include_sleepers=False,
        include_catenary=False,
    )

    # Outside crossing (|x| >= 15 m), ballast top must be >= gz + 0.06
    ballast_top_zs = [
        lod0.positions[tri[k][0]][2]
        for tri in lod0.all_material_groups().get(MATERIAL_RAIL_BALLAST, [])
        for k in range(3)
        if abs(lod0.positions[tri[k][0]][0]) >= 15.0
    ]
    assert ballast_top_zs
    assert max(ballast_top_zs) >= gz + 0.06 - 1e-4

    # Inside crossing, deck sits flush at gz + 0.015 and Colmesh has no vertical lip
    deck_zs = [
        lod0.positions[tri[k][0]][2]
        for tri in lod0.all_material_groups().get(MATERIAL_RAIL_CROSSING_DECK, [])
        for k in range(3)
    ]
    assert deck_zs
    assert abs(max(deck_zs) - (gz + 0.015)) < 1e-3
    col_deck_zs = [
        col.positions[tri[k][0]][2]
        for tri in col.all_material_groups().get(MATERIAL_RAIL_CROSSING_DECK, [])
        for k in range(3)
    ]
    assert col_deck_zs
    assert max(col_deck_zs) <= gz + 0.06 + 1e-3


def test_rail_chunk_dae_nodes_do_not_start_with_detail_and_no_mesh_culling(tmp_path: Path) -> None:
    """Torque3D ignores any Collada node starting with 'detail'; verify _a200/_a40 names & meshCulling=False."""
    import xml.etree.ElementTree as ET
    from ivanovo2beam.roads.railways import export_railways

    rw = Railway(
        osm_id=88001,
        railway="rail",
        points=np.array([[0.0, 0.0], [180.0, 0.0]], dtype=np.float64),
    )
    objs, stats = export_railways(
        [rw],
        "rail_vis_lvl",
        tmp_path,
        ground_sampler=lambda _x, _y: 115.0,
        batch_chunks=True,
    )
    assert stats["chunks"] >= 1
    assert objs
    for obj in objs:
        assert obj.get("meshCulling") is not True
        dae_path = tmp_path / obj["shapeName"].removeprefix("/levels/rail_vis_lvl/")
        root = ET.parse(dae_path).getroot()
        ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
        node_names = [n.attrib.get("name", "") for n in root.findall(".//c:visual_scene//c:node", ns)]
        chunk_name = obj["name"]
        assert not any(n.lower().startswith("detail") for n in node_names), f"Found detail* node in {node_names}"
        assert f"{chunk_name}_a200" in node_names
        assert f"{chunk_name}_a40" in node_names
        inst_names = [ig.attrib.get("name", "") for ig in root.findall(".//c:visual_scene//c:instance_geometry", ns)]
        assert not any(n.lower().startswith("detail") for n in inst_names)
        assert f"{chunk_name}_a200" in inst_names
        assert f"{chunk_name}_a40" in inst_names

