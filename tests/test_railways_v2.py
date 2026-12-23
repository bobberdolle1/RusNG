"""Comprehensive unit tests for RusNG Railway System V2 (1520mm broad gauge)."""

from __future__ import annotations

import json
import math
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from ivanovo2beam.gis.projection import BBox, RegionProjection, make_projection
from ivanovo2beam.osm.types import OsmData, OsmWay
from ivanovo2beam.roads.network import Road
from ivanovo2beam.roads.railways import (
    CROSSING_DECK_RAISE_M,
    CROSSING_RAIL_HEAD_PROTRUSION_M,
    DEFAULT_RAIL_CHUNK_SIZE_M,
    MATERIAL_RAIL_BALLAST,
    MATERIAL_RAIL_CONCRETE,
    MATERIAL_RAIL_CROSSING_DECK,
    MATERIAL_RAIL_SIGN_RED,
    MATERIAL_RAIL_SIGN_WHITE,
    MATERIAL_RAIL_SIGNAL_DARK,
    MATERIAL_RAIL_SIGNAL_LAMP,
    MATERIAL_RAIL_SLEEPER_CONCRETE,
    MATERIAL_RAIL_SLEEPER_WOOD,
    MATERIAL_RAIL_STEEL,
    MATERIAL_RAIL_STEEL_RUST,
    RAIL_HEIGHT_M,
    RUSSIAN_GAUGE_M,
    Railway,
    RoadCrossingIndex,
    build_level_crossing_props_geometry,
    build_platform_geometry,
    build_railway_geometry,
    build_railway_geometry_bundle,
    build_railway_signal_geometry,
    compute_network_rail_profiles,
    detect_level_crossings,
    detect_railway_switches,
    emit_railways_materials,
    export_railway_dae,
    export_railways,
    extract_railway_infrastructure,
    extract_railways,
    parse_gauge,
    railways_to_corridors,
)

COLLADA_NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


@pytest.fixture
def projection() -> RegionProjection:
    return make_projection(
        BBox(west=39.0, south=56.1, east=43.2, north=57.8),
        origin_lon=40.97393,
        origin_lat=56.99987,
    )


def _make_osm(
    projection: RegionProjection,
    ways: list[tuple[list[tuple[float, float]] | np.ndarray, dict[str, str], int]],
    tagged_nodes: list[tuple[tuple[float, float], dict[str, str], int]] | None = None,
) -> OsmData:
    osm = OsmData()
    next_nid = 10000
    for pts, tags, wid in ways:
        nids: list[int] = []
        pts_arr = np.asarray(pts, dtype=np.float64)
        closed = pts_arr.shape[0] >= 4 and np.allclose(pts_arr[0], pts_arr[-1])
        count = pts_arr.shape[0] - 1 if closed else pts_arr.shape[0]
        first_nid = next_nid
        for i in range(count):
            lon, lat = projection.world_to_geo(float(pts_arr[i, 0]), float(pts_arr[i, 1]))
            osm.nodes[next_nid] = (lon, lat)
            nids.append(next_nid)
            next_nid += 1
        if closed:
            nids.append(first_nid)
        osm.ways.append(OsmWay(id=wid, nodes=tuple(nids), tags=dict(tags)))

    for (wx, wy), tags, nid in tagged_nodes or ():
        lon, lat = projection.world_to_geo(float(wx), float(wy))
        osm.nodes[nid] = (lon, lat)
        osm.node_tags[nid] = dict(tags)

    return osm


def _make_road(
    pts: np.ndarray,
    *,
    osm_id: int = 9001,
    width_m: float = 10.0,
    highway: str = "primary",
) -> Road:
    return Road(
        osm_id=osm_id,
        highway=highway,
        points=pts,
        width_m=width_m,
        lanes=2,
        surface="asphalt",
        oneway=False,
        bridge=False,
        tunnel=False,
        layer=0,
        name="Test Road",
        maxspeed_kph=60.0,
        priority=80,
        drivable=True,
        material_key="Asphalt",
        decal_material="road_asphalt_2lane",
    )


def _assert_mesh_valid_and_outward(mesh) -> None:
    """Verify every vertex/normal is finite and every triangle has outward CCW winding."""
    for p in mesh.positions:
        assert all(math.isfinite(c) for c in p), f"Non-finite position: {p}"
    for n in mesh.normals:
        assert all(math.isfinite(c) for c in n), f"Non-finite normal: {n}"
        assert math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) == pytest.approx(1.0, abs=1e-3)

    for mat, tris in mesh.all_material_groups().items():
        for (vi0, ni0, _), (vi1, _, _), (vi2, _, _) in tris:
            p0 = np.asarray(mesh.positions[vi0], dtype=np.float64)
            p1 = np.asarray(mesh.positions[vi1], dtype=np.float64)
            p2 = np.asarray(mesh.positions[vi2], dtype=np.float64)
            n = np.asarray(mesh.normals[ni0], dtype=np.float64)
            cross = np.cross(p1 - p0, p2 - p0)
            assert float(np.linalg.norm(cross)) > 1e-10, f"Degenerate triangle in {mat}"
            assert float(np.dot(cross, n)) > 0.0, f"Inverted winding in {mat}"


class TestIssue7ZeroZGuardAndTerrainSampling:
    def test_nonzero_terrain_sampled_z_in_exported_dae(self, tmp_path: Path) -> None:
        rw = Railway(
            osm_id=1001,
            railway="rail",
            points=np.array([[0.0, 0.0], [150.0, 0.0], [300.0, 0.0]], dtype=np.float64),
        )

        def sampler(x: float, y: float) -> float:
            return 125.0 + 0.01 * x + 0.002 * y

        objs, stats = export_railways(
            [rw],
            "test_lvl",
            tmp_path,
            ground_sampler=sampler,
            chunk_size_m=DEFAULT_RAIL_CHUNK_SIZE_M,
        )
        assert len(objs) == 1
        assert stats["zero_z_warning"] is False
        assert stats["min_z"] >= 124.5
        assert stats["max_z"] <= 129.0

        # Parse DAE float positions and verify ZERO vertices sit near Z=0!
        rel = objs[0]["shapeName"].removeprefix("/levels/test_lvl/")
        root = ET.parse(tmp_path / rel).getroot()
        pos_arrays = root.findall(".//c:source/c:float_array", COLLADA_NS)
        checked_z = 0
        for fa in pos_arrays:
            if not fa.attrib.get("id", "").endswith("-positions-array"):
                continue
            vals = [float(v) for v in (fa.text or "").split()]
            zs = vals[2::3]
            assert len(zs) > 0
            assert min(zs) > 120.0, f"Found underground vertex Z={min(zs)}"
            checked_z += len(zs)
        assert checked_z > 100

    def test_missing_ground_sampler_emits_explicit_warning(self, tmp_path: Path) -> None:
        rw = Railway(
            osm_id=1002,
            railway="rail",
            points=np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64),
        )
        with pytest.warns(UserWarning, match="ground_sampler"):
            build_railway_geometry(rw)

        with pytest.warns(UserWarning, match="ground_sampler"):
            _, stats = export_railways([rw], "test_lvl", tmp_path)
        assert stats["zero_z_warning"] is True

        # allow_zero_z=True suppresses the warning cleanly for synthetic tests
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            build_railway_geometry(rw, allow_zero_z=True)
            export_railways([rw], "test_lvl", tmp_path, allow_zero_z=True)
        assert not any(issubclass(w.category, UserWarning) for w in caught)

    def test_chain_connected_ways_have_zero_seam_step_and_smooth_corridors(self) -> None:
        # Three contiguous OSM ways over a sharp terrain spike at the seam x=250
        rws = [
            Railway(osm_id=1, railway="rail", points=np.array([[0.0, 0.0], [250.0, 0.0]])),
            Railway(osm_id=2, railway="rail", points=np.array([[250.0, 0.0], [500.0, 0.0]])),
            Railway(osm_id=3, railway="rail", points=np.array([[500.0, 0.0], [750.0, 0.0]])),
        ]

        def bumpy_sampler(x: float, _y: float) -> float:
            # Sharp 25m terrain spike around x=250
            return 115.0 + 25.0 * math.exp(-((x - 250.0) / 30.0) ** 2)

        profiles = compute_network_rail_profiles(rws, ground_sampler=bumpy_sampler)
        assert set(profiles.keys()) == {1, 2, 3}
        # Adjacent ways must share exact seam Z (zero vertical step!)
        assert float(profiles[1][1][-1]) == pytest.approx(float(profiles[2][1][0]), abs=1e-6)
        assert float(profiles[2][1][-1]) == pytest.approx(float(profiles[3][1][0]), abs=1e-6)

        # Entire 750m chained mainline must obey preferred <= 2.5% longitudinal grade
        for wid in (1, 2, 3):
            pts, z = profiles[wid]
            ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
            grades = np.abs(np.diff(z) / ds)
            assert float(grades.max()) <= 0.0255

        # railways_to_corridors with ground_sampler populates smooth surface_z
        corridors = railways_to_corridors(rws, ground_sampler=bumpy_sampler)
        assert len(corridors) == 3
        assert all(c.surface_z is not None for c in corridors)
        assert float(corridors[0].surface_z[-1]) == pytest.approx(float(corridors[1].surface_z[0]), abs=1e-6)  # type: ignore[index]


class TestGaugeSleepersLODAndColmesh:
    def test_1520mm_and_custom_gauges(self) -> None:
        assert parse_gauge(None) == RUSSIAN_GAUGE_M
        assert parse_gauge("1520") == 1.520
        assert parse_gauge("1435") == 1.435
        assert parse_gauge("1000") == 1.000
        assert parse_gauge("1.524 m") == 1.524

        for gauge_m in (1.520, 1.435, 1.000):
            rw = Railway(
                osm_id=2001,
                railway="rail",
                points=np.array([[0.0, 0.0], [40.0, 0.0]]),
                gauge_m=gauge_m,
            )
            mesh = build_railway_geometry(rw, ground_sampler=lambda _x, _y: 110.0)
            # Extract steel top running surface vertices
            steel_ys = [
                mesh.positions[vi][1]
                for tri in mesh.steel_triangles
                for vi, _, _ in tri
            ]
            assert steel_ys
            # Mean of positive-Y rail vertices equals +gauge_m/2; negative-Y equals -gauge_m/2
            pos_ys = [y for y in steel_ys if y > 0.0]
            neg_ys = [y for y in steel_ys if y < 0.0]
            assert float(np.mean(pos_ys)) == pytest.approx(gauge_m * 0.5, abs=0.01)
            assert float(np.mean(neg_ys)) == pytest.approx(-gauge_m * 0.5, abs=0.01)

    def test_sleepers_r65_rails_lods_and_colmesh_in_dae(self, tmp_path: Path) -> None:
        rw_main = Railway(
            osm_id=2010,
            railway="rail",
            points=np.array([[0.0, 0.0], [120.0, 0.0]]),
            service="",
        )
        rw_siding = Railway(
            osm_id=2011,
            railway="rail",
            points=np.array([[0.0, 20.0], [120.0, 20.0]]),
            service="siding",
        )
        lod0_main, lod1_main, col_main = build_railway_geometry_bundle(
            rw_main, ground_sampler=lambda _x, _y: 112.0
        )
        lod0_sid, _, _ = build_railway_geometry_bundle(
            rw_siding, ground_sampler=lambda _x, _y: 112.0
        )

        # Outward winding & zero NaNs across all three meshes
        _assert_mesh_valid_and_outward(lod0_main)
        _assert_mesh_valid_and_outward(lod1_main)
        _assert_mesh_valid_and_outward(col_main)

        # Concrete sleepers on mainline, wooden sleepers on siding (LOD0 only)
        assert len(lod0_main.material_triangles.get(MATERIAL_RAIL_SLEEPER_CONCRETE, ())) > 1000
        assert len(lod0_sid.material_triangles.get(MATERIAL_RAIL_SLEEPER_WOOD, ())) > 1000
        # Rusted rail web/foot + polished rail top + ballast all present
        assert len(lod0_main.ballast_triangles) > 0
        assert len(lod0_main.steel_triangles) > 0
        assert len(lod0_main.material_triangles.get(MATERIAL_RAIL_STEEL_RUST, ())) > 0

        # LOD1 omits individual sleepers -> much lighter than LOD0; Colmesh-1 even lighter!
        assert MATERIAL_RAIL_SLEEPER_CONCRETE not in lod1_main.all_material_groups()
        assert lod1_main.triangle_count < lod0_main.triangle_count * 0.25
        assert col_main.triangle_count < lod0_main.triangle_count * 0.15

        # Export DAE and verify Torque3D base00/start01/detail_lod0/detail_lod1/Colmesh-1/collision-1
        objs, stats = export_railways(
            [rw_main, rw_siding],
            "test_lvl",
            tmp_path,
            ground_sampler=lambda _x, _y: 112.0,
        )
        assert len(objs) == 1
        assert objs[0]["collisionType"] == "Collision Mesh"
        assert stats["lod1_triangles"] < stats["triangles"]
        assert stats["colmesh_triangles"] < stats["triangles"]

        dae_path = tmp_path / objs[0]["shapeName"].removeprefix("/levels/test_lvl/")
        root = ET.parse(dae_path).getroot()
        node_names = {n.attrib.get("name", "") for n in root.findall(".//c:node", COLLADA_NS)}
        assert "base00" in node_names
        assert "start01" in node_names
        assert any(name.endswith("_a200") and not name.startswith("detail") for name in node_names)
        assert any(name.endswith("_a40") and not name.startswith("detail") for name in node_names)
        assert "Colmesh-1" in node_names
        assert "collision-1" in node_names
        assert any(name.startswith("nulldetail") for name in node_names)


class TestParallelTracksAndSwitches:
    def test_parallel_double_tracks_4_2m_apart_no_ballast_overlap(self) -> None:
        rw_a = Railway(osm_id=3001, railway="rail", points=np.array([[0.0, 0.0], [100.0, 0.0]]))
        rw_b = Railway(osm_id=3002, railway="rail", points=np.array([[0.0, 4.2], [100.0, 4.2]]))
        rws = [rw_a, rw_b]

        mesh_a, _, col_a = build_railway_geometry_bundle(
            rw_a, ground_sampler=lambda _x, _y: 118.0, all_railways=rws
        )
        mesh_b, _, col_b = build_railway_geometry_bundle(
            rw_b, ground_sampler=lambda _x, _y: 118.0, all_railways=rws
        )
        _assert_mesh_valid_and_outward(mesh_a)
        _assert_mesh_valid_and_outward(mesh_b)
        _assert_mesh_valid_and_outward(col_a)
        _assert_mesh_valid_and_outward(col_b)

        # Inner ballast toes between y=0 and y=4.2 must stop strictly before midpoint y=2.1!
        ballast_a_ys = [mesh_a.positions[vi][1] for tri in mesh_a.ballast_triangles for vi, _, _ in tri]
        ballast_b_ys = [mesh_b.positions[vi][1] for tri in mesh_b.ballast_triangles for vi, _, _ in tri]
        assert max(ballast_a_ys) <= 2.10
        assert min(ballast_b_ys) >= 2.10

    def test_switch_junction_detection_and_seam_locking(self) -> None:
        # Three ways meeting at Y-switch (100, 0)
        rws = [
            Railway(osm_id=3101, railway="rail", points=np.array([[0.0, 0.0], [100.0, 0.0]])),
            Railway(osm_id=3102, railway="rail", points=np.array([[100.0, 0.0], [200.0, 0.0]])),
            Railway(osm_id=3103, railway="rail", points=np.array([[100.0, 0.0], [200.0, 15.0]])),
        ]
        switches = detect_railway_switches(rws)
        assert len(switches) == 1
        assert switches[0].degree >= 3
        assert switches[0].position_xy[0] == pytest.approx(100.0, abs=0.5)

        profiles = compute_network_rail_profiles(rws, ground_sampler=lambda x, y: 120.0 + 0.01 * x + 0.05 * y)
        z_a = float(profiles[3101][1][-1])
        z_b = float(profiles[3102][1][0])
        z_c = float(profiles[3103][1][0])
        assert z_a == pytest.approx(z_b, abs=1e-4)
        assert z_a == pytest.approx(z_c, abs=1e-4)


class TestLevelCrossingsAndBridges:
    def test_flush_level_crossing_deck_and_gost_props_clear_of_road(self, tmp_path: Path) -> None:
        rw = Railway(osm_id=4001, railway="rail", points=np.array([[0.0, 0.0], [120.0, 0.0]]))
        road = _make_road(np.array([[60.0, -30.0], [60.0, 30.0]]), width_m=10.0, highway="primary")
        road_z = 115.0

        lod0, lod1, col = build_railway_geometry_bundle(
            rw, ground_sampler=lambda _x, _y: road_z, roads=[road]
        )
        _assert_mesh_valid_and_outward(lod0)
        _assert_mesh_valid_and_outward(lod1)
        _assert_mesh_valid_and_outward(col)

        # Crossing rubberized deck panels + flangeways must exist
        assert len(lod0.material_triangles.get(MATERIAL_RAIL_CROSSING_DECK, ())) > 0
        assert len(lod0.material_triangles.get(MATERIAL_RAIL_SIGNAL_DARK, ())) > 0

        # Raised deck + rail heads sit cleanly above road DecalRoad (+0.030-0.045 m)
        # while beveled Colmesh-1 ramps keep crossing drive smooth at 40-60 km/h.
        in_road_lod0 = [p for p in lod0.positions if 55.5 <= p[0] <= 64.5]
        in_road_col = [p for p in col.positions if 55.5 <= p[0] <= 64.5]
        assert in_road_lod0 and in_road_col
        expected_deck_z = road_z + CROSSING_DECK_RAISE_M
        expected_rail_z = expected_deck_z + CROSSING_RAIL_HEAD_PROTRUSION_M
        assert 0.010 <= CROSSING_DECK_RAISE_M <= 0.025
        assert max(p[2] for p in in_road_lod0) == pytest.approx(expected_rail_z, abs=1e-4)
        assert max(p[2] for p in in_road_col) == pytest.approx(expected_deck_z, abs=1e-4)
        assert min(p[2] for p in in_road_col) == pytest.approx(road_z, abs=1e-4)

        # High-contrast dark rubber deck + bright steel rail heads + dark flangeway grooves
        deck_zs = [
            lod0.positions[vi][2]
            for tri in lod0.material_triangles[MATERIAL_RAIL_CROSSING_DECK]
            for vi, _, _ in tri
        ]
        assert max(deck_zs) == pytest.approx(expected_deck_z, abs=1e-4)
        flange_zs = [
            lod0.positions[vi][2]
            for tri in lod0.material_triangles[MATERIAL_RAIL_SIGNAL_DARK]
            for vi, _, _ in tri
        ]
        assert min(flange_zs) <= expected_deck_z - 0.007
        assert min(flange_zs) > road_z

        # Away from crossing, ballast is raised +0.06 m above terrain so R65 rail heads stand cleanly visible
        far_pts = [p for p in lod0.positions if p[0] < 20.0]
        assert max(p[2] for p in far_pts) == pytest.approx(road_z + 0.06 + RAIL_HEIGHT_M, abs=1e-3)

        # Crossing props: GOST red/white St. Andrew's cross, signal lamp, raised shlagbaum, bollards
        r_idx = RoadCrossingIndex.from_roads([road])
        crossings = detect_level_crossings([rw], [road], road_index=r_idx)
        assert len(crossings) == 1
        assert crossings[0].has_barrier is True

        p0, p1, pc = build_level_crossing_props_geometry(
            crossings, ground_sampler=lambda _x, _y: road_z, road_index=r_idx
        )
        _assert_mesh_valid_and_outward(p0)
        _assert_mesh_valid_and_outward(p1)
        _assert_mesh_valid_and_outward(pc)
        assert len(p0.material_triangles.get(MATERIAL_RAIL_SIGN_RED, ())) > 0
        assert len(p0.material_triangles.get(MATERIAL_RAIL_SIGN_WHITE, ())) > 0
        assert len(p0.material_triangles.get(MATERIAL_RAIL_SIGNAL_LAMP, ())) > 0

        # Every collision vertex of crossing props sits strictly outside the 10m road lanes (|x - 60| >= 5.0m)!
        for px, _py, _pz in pc.positions:
            assert abs(px - 60.0) >= 5.0, f"Crossing prop intrudes into driving lane at x={px:.2f}"

        # GOST 1.3.1 St. Andrew's cross bounding box matches real ~1.20 m x 0.66 m proportions
        cross_pts = [
            p0.positions[vi]
            for mat in (MATERIAL_RAIL_SIGN_WHITE, MATERIAL_RAIL_SIGN_RED)
            for tri in p0.material_triangles.get(mat, ())
            for vi, _, _ in tri
            if road_z + 1.80 <= p0.positions[vi][2] <= road_z + 2.60 and p0.positions[vi][0] < 60.0
        ]
        assert cross_pts
        cross_w = max(p[0] for p in cross_pts) - min(p[0] for p in cross_pts)
        cross_h = max(p[2] for p in cross_pts) - min(p[2] for p in cross_pts)
        assert cross_w == pytest.approx(1.20, abs=0.05)
        assert cross_h == pytest.approx(0.66, abs=0.05)
        assert 1.65 <= (cross_w / cross_h) <= 1.95

    def test_railway_bridge_generates_deck_girders_piers_and_clears_river(self) -> None:
        @dataclass
        class _FakeRiver:
            points: np.ndarray
            width_m: float
            z_water: np.ndarray

        @dataclass
        class _FakeWaterNet:
            rivers: tuple[_FakeRiver, ...]
            water_bodies: tuple = ()

        rw_bridge = Railway(
            osm_id=4101,
            railway="rail",
            points=np.array([[0.0, 0.0], [60.0, 0.0]]),
            bridge=True,
            layer=1,
        )

        # Valley dips from 120m banks down to 105m river bed at x=30m, water surface at 112m
        def valley_sampler(x: float, _y: float) -> float:
            return 120.0 - 15.0 * math.exp(-((x - 30.0) / 14.0) ** 2)

        water = _FakeWaterNet(
            rivers=(
                _FakeRiver(
                    points=np.array([[30.0, -40.0], [30.0, 40.0]]),
                    width_m=18.0,
                    z_water=np.array([112.0, 112.0]),
                ),
            )
        )

        lod0, lod1, col = build_railway_geometry_bundle(
            rw_bridge, ground_sampler=valley_sampler, water_network=water
        )
        _assert_mesh_valid_and_outward(lod0)
        _assert_mesh_valid_and_outward(lod1)
        _assert_mesh_valid_and_outward(col)

        # Ballast-free bridge: concrete deck/piers + rusted steel girders/guard rails, NO gravel ballast!
        assert len(lod0.ballast_triangles) == 0
        assert len(lod0.material_triangles.get(MATERIAL_RAIL_CONCRETE, ())) > 40
        assert len(lod0.material_triangles.get(MATERIAL_RAIL_STEEL_RUST, ())) > 20
        assert len(lod0.steel_triangles) > 0

        # Piers & abutments extend down >= 1.5 m below the valley slope at pier positions (x=20m, 40m)
        assert min(p[2] for p in lod0.positions) < valley_sampler(20.0, 0.0) - 1.5
        # Deck & rails stay cleanly above river water surface (112 m + clearance -> >= 115 m)
        steel_zs = [lod0.positions[vi][2] for tri in lod0.steel_triangles for vi, _, _ in tri]
        assert min(steel_zs) >= 118.0


class TestCatenaryInfrastructureAndMapJson:
    def test_electrified_generates_catenary_and_nonelectrified_does_not(self) -> None:
        rw_elec = Railway(
            osm_id=5001,
            railway="rail",
            points=np.array([[0.0, 0.0], [150.0, 0.0]]),
            electrified=True,
        )
        rw_diesel = Railway(
            osm_id=5002,
            railway="rail",
            points=np.array([[0.0, 30.0], [150.0, 30.0]]),
            electrified=False,
        )

        elec_mesh = build_railway_geometry(rw_elec, ground_sampler=lambda _x, _y: 110.0)
        diesel_mesh = build_railway_geometry(rw_diesel, ground_sampler=lambda _x, _y: 110.0)
        _assert_mesh_valid_and_outward(elec_mesh)
        _assert_mesh_valid_and_outward(diesel_mesh)

        # Electrified track has concrete masts (~8.2m tall) and overhead wires (~6.0-6.8m)
        assert max(p[2] for p in elec_mesh.positions) >= 117.5
        assert len(elec_mesh.material_triangles.get(MATERIAL_RAIL_CONCRETE, ())) > 0
        assert len(elec_mesh.material_triangles.get(MATERIAL_RAIL_SIGNAL_DARK, ())) > 0

        # Non-electrified track has ZERO catenary poles or wires!
        assert max(p[2] for p in diesel_mesh.positions) <= 110.25
        assert len(diesel_mesh.material_triangles.get(MATERIAL_RAIL_CONCRETE, ())) == 0
        assert len(diesel_mesh.material_triangles.get(MATERIAL_RAIL_SIGNAL_DARK, ())) == 0

    def test_osm_infrastructure_extraction_and_railways_map_json(
        self, projection: RegionProjection, tmp_path: Path
    ) -> None:
        osm = _make_osm(
            projection,
            ways=[
                ([(0.0, 0.0), (200.0, 0.0)], {"railway": "rail", "gauge": "1520", "name": "Ivanovo-Shuya"}, 6001),
                ([(20.0, 4.0), (80.0, 4.0)], {"railway": "platform", "name": "Platform 1", "height": "0.55"}, 6002),
                # Closed polygon platform
                (
                    [(100.0, 4.0), (140.0, 4.0), (140.0, 8.0), (100.0, 8.0), (100.0, 4.0)],
                    {"public_transport": "platform", "train": "yes", "name": "Station Hall Platform"},
                    6003,
                ),
            ],
            tagged_nodes=[
                ((50.0, 8.0), {"railway": "station", "name": "Shuya"}, 7001),
                ((160.0, 0.0), {"railway": "signal"}, 7002),
                ((180.0, 0.0), {"railway": "level_crossing", "crossing:barrier": "full"}, 7003),
            ],
        )
        railways = extract_railways(osm, projection)
        assert len(railways) == 1

        infra = extract_railway_infrastructure(osm, projection, railways)
        assert len(infra.platforms) == 2
        assert len(infra.stations) == 1
        assert infra.stations[0].name == "Shuya"
        assert len(infra.signals) == 1
        assert len(infra.level_crossings) == 1
        assert infra.level_crossings[0].has_barrier is True

        # Check individual platform & signal geometry validity
        for pl in infra.platforms:
            p0, p1, pc = build_platform_geometry(pl, ground_sampler=lambda _x, _y: 114.0)
            _assert_mesh_valid_and_outward(p0)
            _assert_mesh_valid_and_outward(p1)
            _assert_mesh_valid_and_outward(pc)
            assert p0.triangle_count > 0

        s0, s1, sc = build_railway_signal_geometry(infra.signals[0], ground_sampler=lambda _x, _y: 114.0)
        _assert_mesh_valid_and_outward(s0)
        _assert_mesh_valid_and_outward(s1)
        _assert_mesh_valid_and_outward(sc)
        assert max(p[2] for p in s0.positions) >= 118.5

        # Full export_railways with osm_data + projection emits railways_map.json
        road = _make_road(np.array([[180.0, -25.0], [180.0, 25.0]]), width_m=8.0)
        objs, stats = export_railways(
            railways,
            "ivanovo_shuya_v2",
            tmp_path,
            roads=[road],
            ground_sampler=lambda _x, _y: 114.0,
            osm_data=osm,
            projection=projection,
        )
        assert len(objs) == 1
        assert stats["platforms"] == 2
        assert stats["signals"] == 1
        assert stats["level_crossings"] == 1

        map_json_path = tmp_path / "railways_map.json"
        assert map_json_path.is_file()
        doc = json.loads(map_json_path.read_text(encoding="utf-8"))
        assert doc["version"] == 2
        assert doc["level_id"] == "ivanovo_shuya_v2"
        assert doc["gauge_default_m"] == RUSSIAN_GAUGE_M
        assert doc["summary"]["tracks"] == 1
        assert doc["summary"]["stations"] == 1
        assert doc["summary"]["platforms"] == 2
        assert doc["summary"]["level_crossings"] == 1
        assert doc["summary"]["signals"] == 1
        assert doc["tracks"][0]["gauge_m"] == 1.520
        assert doc["tracks"][0]["electrified"] is False
        assert all(pt[2] >= 113.0 for pt in doc["tracks"][0]["points"])

    def test_materials_json_defines_all_pbr_materials_and_verifies_beamng_paths(self, tmp_path: Path) -> None:
        mat_path = emit_railways_materials(tmp_path, "ivanovo_shuya_v2")
        doc = json.loads(mat_path.read_text(encoding="utf-8"))
        expected = {
            MATERIAL_RAIL_BALLAST,
            MATERIAL_RAIL_STEEL,
            MATERIAL_RAIL_STEEL_RUST,
            MATERIAL_RAIL_SLEEPER_CONCRETE,
            MATERIAL_RAIL_SLEEPER_WOOD,
            MATERIAL_RAIL_CONCRETE,
            MATERIAL_RAIL_CROSSING_DECK,
            MATERIAL_RAIL_SIGN_RED,
            MATERIAL_RAIL_SIGN_WHITE,
            MATERIAL_RAIL_SIGNAL_DARK,
            MATERIAL_RAIL_SIGNAL_LAMP,
        }
        assert expected <= set(doc.keys())
        for mat_name in expected:
            stage = doc[mat_name]["Stages"][0]
            assert stage["baseColorMap"].startswith("/assets/materials/")

        # If BeamNG.drive is installed locally, verify every referenced .dds path exists in archives
        beamng_mats_root = Path(r"F:\SteamLibrary\steamapps\common\BeamNG.drive\content\assets\materials")
        if beamng_mats_root.is_dir():
            import zipfile

            available: set[str] = set()
            for zp in beamng_mats_root.rglob("*.zip"):
                with zipfile.ZipFile(zp) as zf:
                    for name in zf.namelist():
                        available.add("/" + name.lstrip("/"))
            for mat_name, entry in doc.items():
                stage = entry["Stages"][0]
                for key, val in stage.items():
                    if key.endswith("Map") and isinstance(val, str):
                        assert val in available, f"Missing BeamNG texture for {mat_name}.{key}: {val}"

    def test_corridor_scale_chunking_and_triangle_budget(self, tmp_path: Path) -> None:
        # Simulate a 4 km double-track corridor with 1 bridge and 1 level crossing at 800m chunks
        rws = [
            Railway(osm_id=8001, railway="rail", points=np.array([[0.0, 0.0], [1800.0, 0.0]])),
            Railway(osm_id=8002, railway="rail", points=np.array([[1800.0, 0.0], [1900.0, 0.0]]), bridge=True),
            Railway(osm_id=8003, railway="rail", points=np.array([[1900.0, 0.0], [4000.0, 0.0]])),
            Railway(osm_id=8004, railway="rail", points=np.array([[0.0, 4.2], [4000.0, 4.2]])),
        ]
        road = _make_road(np.array([[1000.0, -40.0], [1000.0, 40.0]]), width_m=10.0)
        objs, stats = export_railways(
            rws,
            "corridor_bench",
            tmp_path,
            roads=[road],
            ground_sampler=lambda x, _y: 115.0 + 3.0 * math.sin(x / 500.0),
            chunk_size_m=DEFAULT_RAIL_CHUNK_SIZE_M,
        )
        assert stats["chunks"] >= 5
        assert len(objs) == stats["chunks"]
        # Healthy RTX 3080 budget: LOD1 < 25% of LOD0, Colmesh-1 < 15% of LOD0
        assert stats["lod1_triangles"] < stats["triangles"] * 0.25
        assert stats["colmesh_triangles"] < stats["triangles"] * 0.15
