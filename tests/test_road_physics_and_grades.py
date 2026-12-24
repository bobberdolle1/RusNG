"""Comprehensive unit tests for Phase 1: road-edge physics, per-class grades,
way chaining, post-junction/post-bridge relaxation, cross-slope limits,
coarse-grid collision ribbons, and BeamNG 0.41 / seasonal terrain materials.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ivanovo2beam.beamng.materials import (
    BEAMNG_041_GROUNDMODELS,
    DEFAULT_MATERIAL_ORDER,
    MATERIAL_LIBRARY,
    SUPPORTED_SEASONS,
    VALID_GROUNDMODELS,
    build_materials_json,
    seasonal_groundmodel_for,
    write_terrain_base_textures,
)
from ivanovo2beam.config import RoadSettings
from ivanovo2beam.roads.bridges import (
    create_bridgehead_ramps,
    snap_bridge_profile_portals,
)
from ivanovo2beam.roads.network import Road
from ivanovo2beam.terrain.builder import (
    DEFAULT_CROSS_SLOPE_LIMIT,
    DEFAULT_MAX_GRADE_BY_CLASS,
    ROAD_COLLIDER_MATERIAL,
    RoadCorridor,
    build_terrain,
    chain_and_derive_road_profiles,
    derive_road_profile,
    export_road_collision_ribbons,
    grade_corridors,
    pin_junction_profiles,
    relax_network_grades,
    sample_terrain_bilinear,
    select_collision_ribbon_corridors,
    stamp_urban_hardscape_layers,
    suppress_road_groundcover,
)
from ivanovo2beam.water.extract import RiverChannel, WaterNetwork


def _mock_projection() -> SimpleNamespace:
    return SimpleNamespace(
        world_to_geo_array=lambda x, y: (
            41.0 + np.asarray(x, dtype=np.float64) * 1e-5,
            57.0 + np.asarray(y, dtype=np.float64) * 1e-5,
        ),
        geo_to_world_array=lambda lon, lat: (
            (np.asarray(lon, dtype=np.float64) - 41.0) / 1e-5,
            (np.asarray(lat, dtype=np.float64) - 57.0) / 1e-5,
        ),
    )


class _FlatDem:
    def __init__(self, elevation: float = 110.0) -> None:
        self.elevation = elevation

    def sample_array(self, lons, lats):
        return np.full(np.shape(lons), self.elevation, dtype=np.float64)


class _FuncDem:
    """World-space analytic DEM wrapper."""

    def __init__(self, fn) -> None:
        self._fn = fn

    def sample_array(self, lons, lats):
        xs = (np.asarray(lons, dtype=np.float64) - 41.0) / 1e-5
        ys = (np.asarray(lats, dtype=np.float64) - 57.0) / 1e-5
        return np.asarray(self._fn(xs, ys), dtype=np.float64)


def _beamng_sw_quad_lookup(
    layers: np.ndarray,
    materials: tuple[str, ...] | list[str],
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    wx: float,
    wy: float,
) -> tuple[str, str]:
    """Exact BeamNG TerrainBlock SW-corner quad lookup: returns (groundmodel, mat_key)."""
    col = math.floor((wx - origin_x) / cell_size_m)
    row = math.floor((wy - origin_y) / cell_size_m)
    assert 0 <= row < layers.shape[0] and 0 <= col < layers.shape[1], (
        f"point ({wx}, {wy}) mapped out of bounds ({row}, {col})"
    )
    mat_key = materials[int(layers[row, col])]
    return MATERIAL_LIBRARY[mat_key].groundmodel, mat_key


def _corridor_max_grade(corridor: RoadCorridor) -> float:
    assert corridor.surface_z is not None
    ds = np.hypot(np.diff(corridor.points[:, 0]), np.diff(corridor.points[:, 1]))
    valid = ds > 1e-4
    if not valid.any():
        return 0.0
    return float(np.max(np.abs(np.diff(corridor.surface_z)[valid]) / ds[valid]))


# ===========================================================================
# 1. Exact SW-Corner Quad Physics & Bounded RoadVerge (Zero Lawn Bloat)
# ===========================================================================


class TestRoadEdgePhysicsAndBoundedVerge:
    @pytest.mark.parametrize("cell_size_m", [1.0, 2.0, 4.0])
    @pytest.mark.parametrize(
        ("p0", "p1", "half_width_m"),
        [
            # Horizontal offset from grid lines (previously failed on +Y/-Y quad edges!)
            ((24.0, 98.4), (220.0, 98.4), 5.0),
            ((24.0, 101.7), (220.0, 101.7), 1.75),
            # Vertical offset from grid lines
            ((102.3, 24.0), (102.3, 220.0), 2.25),
            # 45-degree diagonal narrow street
            ((28.0, 30.0), (212.0, 214.0), 1.75),
            ((28.0, 28.7), (212.0, 212.7), 2.5),
            # 30-degree skewed urban street
            ((24.0, 40.0), (214.0, 150.0), 2.0),
        ],
    )
    def test_centerline_and_outer_wheel_tracks_resolve_to_asphalt_with_bounded_lawn(
        self,
        cell_size_m: float,
        p0: tuple[float, float],
        p1: tuple[float, float],
        half_width_m: float,
    ) -> None:
        """Every carriageway centerline & left/right wheel-track point resolves to ASPHALT,
        while adjacent lawn >1 quad away strictly remains GRASS."""
        n = 256 if cell_size_m == 1.0 else (128 if cell_size_m == 2.0 else 64)
        elevations = np.full((n, n), 110.0, dtype=np.float64)
        layers = np.zeros((n, n), dtype=np.uint8)
        mat_idx = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}

        corridor = RoadCorridor(
            points=np.array([p0, p1], dtype=np.float64),
            half_width_m=half_width_m,
            corridor_half_width_m=14.0,
            priority=50,
            surface_z=np.array([110.0, 110.0], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="edge_probe",
        )
        _, stats = grade_corridors(
            elevations,
            layers,
            mat_idx,
            [corridor],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell_size_m,
            min_blend_skirt_m=15.0,
            verge_policy="bounded_verge",
        )

        ax, ay = p0
        bx, by = p1
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        tx, ty = dx / length, dy / length
        nx, ny = -ty, tx

        # Probe densely along centerline + left/right wheel tracks + extreme carriageway rim
        lateral_offsets = (
            -(half_width_m - 0.05),
            -(half_width_m - 0.30),
            0.0,
            +(half_width_m - 0.30),
            +(half_width_m - 0.05),
        )
        n_along = max(40, int(length / 1.0))
        for s in np.linspace(4.0, length - 4.0, n_along):
            cx = ax + tx * float(s)
            cy = ay + ty * float(s)
            for lat in lateral_offsets:
                wx = cx + nx * lat
                wy = cy + ny * lat
                gm, mat_key = _beamng_sw_quad_lookup(
                    layers, DEFAULT_MATERIAL_ORDER, 0.0, 0.0, cell_size_m, wx, wy
                )
                assert gm == "ASPHALT", (
                    f"cell={cell_size_m} hw={half_width_m} ({wx:.2f},{wy:.2f}) lat={lat:.2f} "
                    f"resolved to {mat_key} ({gm}), expected ASPHALT"
                )

            # Adjacent lawn strictly > 1 quad diagonal past carriageway edge must remain GRASS!
            lawn_offset = half_width_m + math.sqrt(2.0) * cell_size_m + 0.15
            for sign in (-1.0, 1.0):
                lx = cx + nx * sign * lawn_offset
                ly = cy + ny * sign * lawn_offset
                if 2.0 <= lx <= (n - 2) * cell_size_m and 2.0 <= ly <= (n - 2) * cell_size_m:
                    gm_l, mat_l = _beamng_sw_quad_lookup(
                        layers, DEFAULT_MATERIAL_ORDER, 0.0, 0.0, cell_size_m, lx, ly
                    )
                    assert gm_l == "GRASS", (
                        f"Lawn bloat! cell={cell_size_m} hw={half_width_m} lawn ({lx:.2f},{ly:.2f}) "
                        f"got {mat_l} ({gm_l}), expected GRASS"
                    )
                    assert mat_l not in {"Asphalt", "RoadVerge"}

        # Verify bounded RoadVerge telemetry
        assert stats["road_verge_max_bleed_m"] <= cell_size_m + 1e-6
        assert 0.0 <= stats["road_verge_grass_bleed_pct"] <= 100.0

    def test_axis_aligned_exact_boundary_zero_false_verge_bleed(self) -> None:
        """When carriageway edges align exactly with grid lines (y in [124, 132] on 4 m grid),
        adjacent non-overlapping quads (row 30 and row 33) must NOT receive RoadVerge."""
        n, cell = 64, 4.0
        elevations = np.full((n, n), 100.0, dtype=np.float64)
        layers = np.zeros((n, n), dtype=np.uint8)
        mat_idx = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}

        corridor = RoadCorridor(
            points=np.array([[20.0, 128.0], [220.0, 128.0]], dtype=np.float64),
            half_width_m=4.0,
            corridor_half_width_m=14.0,
            priority=70,
            surface_z=np.array([100.0, 100.0], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="aligned_4m",
        )
        _, stats = grade_corridors(
            elevations,
            layers,
            mat_idx,
            [corridor],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell,
        )
        # Rows 31 (124..128) and 32 (128..132) cover [124, 132] completely -> Asphalt
        assert (layers[31:33, 8:50] == mat_idx["Asphalt"]).all()
        # Rows 30 (120..124) and 33 (132..136) have zero interior overlap -> NO RoadVerge!
        # Both endpoints of each shoulder blend interval keep GRASS physics
        # but cannot seed plants. The next interval retains living turf.
        assert (layers[[30, 33, 34], 8:50] == mat_idx["RoadsideTurf"]).all()
        assert (layers[[29, 35], 8:50] == mat_idx["Grass"]).all()
        assert stats["road_verge_grass_bleed_area_m2"] <= 32.0  # at most tiny end-cap quads

    def test_roadside_turf_material_and_hybrid_ribbon_suppression(self) -> None:
        """RoadsideTurf keeps GRASS physics, suppresses GroundCover on hybrid_ribbon
        suppressed boundary quads and tight coarse-grid rims, and never expands RoadVerge."""
        from ivanovo2beam.beamng.seasons import SEASON_PROFILES
        from ivanovo2beam.vegetation.groundcover import EXCLUDED_TERRAIN_LAYERS

        assert MATERIAL_LIBRARY["RoadsideTurf"].groundmodel == "GRASS"
        assert "RoadsideTurf" in EXCLUDED_TERRAIN_LAYERS
        assert SEASON_PROFILES["summer"].groundmodel_for("RoadsideTurf") == "GRASS"
        assert SEASON_PROFILES["autumn"].groundmodel_for("RoadsideTurf") == "GRASS"
        assert SEASON_PROFILES["spring"].groundmodel_for("RoadsideTurf") == "GRASS"
        assert SEASON_PROFILES["winter"].groundmodel_for("RoadsideTurf") == "SNOW"

        n, cell = 64, 4.0
        elev_with = np.full((n, n), 100.0, dtype=np.float64)
        elev_without = np.full((n, n), 100.0, dtype=np.float64)
        mat_idx_with = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}
        mat_idx_without = {k: i for k, i in mat_idx_with.items() if k != "RoadsideTurf"}
        layers_with = np.full((n, n), mat_idx_with["Meadow"], dtype=np.uint8)
        layers_without = np.full((n, n), mat_idx_with["Meadow"], dtype=np.uint8)

        # Narrow street + wide rural highway (both on 4 m grid under hybrid_ribbon)
        narrow = RoadCorridor(
            points=np.array([[24.0, 61.7], [220.0, 61.7]], dtype=np.float64),
            half_width_m=1.75,
            corridor_half_width_m=12.0,
            priority=45,
            highway="residential",
            surface_z=np.array([100.0, 100.0], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="narrow_street",
        )
        highway = RoadCorridor(
            points=np.array([[24.0, 148.0], [220.0, 148.0]], dtype=np.float64),
            half_width_m=4.0,
            corridor_half_width_m=14.0,
            priority=80,
            highway="primary",
            surface_z=np.array([100.0, 100.0], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="rural_r152",
        )
        _, stats_with = grade_corridors(
            elev_with,
            layers_with,
            mat_idx_with,
            [narrow, highway],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell,
            verge_policy="hybrid_ribbon",
        )
        _, stats_without = grade_corridors(
            elev_without,
            layers_without,
            mat_idx_without,
            [narrow, highway],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell,
            verge_policy="hybrid_ribbon",
        )
        # RoadVerge must NOT expand or increase grass bleed when RoadsideTurf is enabled
        assert stats_with["road_verge_cells"] == stats_without["road_verge_cells"]
        assert stats_with["road_verge_grass_bleed_area_m2"] == stats_without["road_verge_grass_bleed_area_m2"]
        assert stats_with["roadside_turf_cells"] > 0

        # Tight rim along highway edge (y = 152.0 -> row 38) is RoadsideTurf, NOT Meadow/RoadVerge
        assert (layers_with[38, 10:50] == mat_idx_with["RoadsideTurf"]).all()
        assert (layers_with[38, 10:50] != mat_idx_with["RoadVerge"]).all()
        # Far enough that even tall meadow clumps cannot reach the edge decal.
        assert (layers_with[41, 10:50] == mat_idx_with["Meadow"]).all()

        # Any suppressed narrow-street boundary quad became RoadsideTurf, NOT Meadow
        idx_rt = mat_idx_with["RoadsideTurf"]
        idx_rv = mat_idx_with["RoadVerge"]
        narrow_band = layers_with[14:17, 10:50]
        assert (narrow_band == idx_rt).any()
        assert not (narrow_band == idx_rv).any()

    @pytest.mark.parametrize("cell", [0.5, 1.0, 4.0])
    def test_divided_highway_has_no_grass_in_blend_or_transitions(self, cell: float) -> None:
        # Projected fragments of ways 1433152684 and 1247305289 around the
        # Ivanovo-Shuya drive at (11352, -10068). Keep the actual grid phase.
        xy = np.array([11352.0, -10068.0])
        origin = np.array([-4484.56945, -24791.42683])
        origin += (np.floor((xy - origin) / cell) - 128) * cell
        idx = {name: i for i, name in enumerate(DEFAULT_MATERIAL_ORDER)}
        layers = np.full((256, 256), idx["UrbanTurf"], dtype=np.uint8)
        kwargs = dict(origin_x=origin[0], origin_y=origin[1], cell_size_m=cell)
        roads = [
            RoadCorridor(
                points=np.asarray(pts), half_width_m=2.25, corridor_half_width_m=14,
                highway="secondary", surface_z=np.array([113.0, 113.0]),
            )
            for pts in (
                [[11368.8038, -10079.00433], [11333.75136, -10056.5107]],
                [[11336.94492, -10063.34162], [11367.19367, -10082.81066]],
            )
        ]
        grade_corridors(np.full(layers.shape, 113.0), layers, idx, roads, verge_policy="hybrid_ribbon", **kwargs)
        # Clear only the visual mask, as in a rebuild from the previous .ter.
        previous = layers.copy()
        previous[previous == idx["RoadsideTurf"]] = idx["UrbanTurf"]
        for road in roads:
            road.surface_z = None
        suppress_road_groundcover(previous, idx, roads, **kwargs)
        np.testing.assert_array_equal(previous, layers)
        for road in roads:
            a, b = road.points
            unit = (b - a) / np.linalg.norm(b - a)
            normal = np.array([-unit[1], unit[0]])
            # Include both rims, the outer shoulder, and points beyond the
            # endpoints where a straight segment transitions to the next.
            for offset in (-3.0, -2.20, 0.0, 2.20, 3.0):
                probes = np.linspace(a - unit, b + unit, 200) + offset * normal
                col, row = np.floor((probes - origin) / cell).astype(int).T
                for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    assert np.isin(layers[row + dr, col + dc], [idx["Asphalt"], idx["RoadVerge"], idx["RoadsideTurf"]]).all()
        assert layers[130 + round(20 / cell), 128] == idx["UrbanTurf"]

    def test_incremental_mask_preserves_dirt_water_bridges_and_short_grass(self) -> None:
        idx = {name: i for i, name in enumerate(DEFAULT_MATERIAL_ORDER)}
        layers = np.full((96, 96), idx["UrbanTurf"], dtype=np.uint8)
        layers[:, 48:] = idx["Meadow"]
        layers[48, 16:19] = [idx["Dirt"], idx["Pebbles"], idx["RoadVerge"]]
        road = RoadCorridor(
            points=np.array([[8, 48], [88, 48]]), half_width_m=4, corridor_half_width_m=12,
            material_key="Asphalt_worn", highway="secondary",
        )
        bridge = RoadCorridor(
            points=np.array([[8, 72], [88, 72]]), half_width_m=4, corridor_half_width_m=12,
            grade_terrain=False,
        )
        suppress_road_groundcover(layers, idx, [road, bridge], origin_x=0, origin_y=0, cell_size_m=1)
        assert list(layers[48, 16:19]) == [idx["Dirt"], idx["Pebbles"], idx["RoadVerge"]]
        assert layers[72, 60] == idx["Meadow"]
        assert layers[56, 22] == idx["UrbanTurf"]
        assert layers[56, 60] == idx["RoadsideTurf"]
        assert layers[58, 60] == idx["Meadow"]

    def test_hybrid_ribbon_policy_eliminates_high_grass_verge_and_exports_colmesh(self, tmp_path: Path) -> None:
        """On a 4 m grid, hybrid_ribbon suppresses RoadVerge on >50%-grass boundary quads
        of narrow urban streets and exports exact-width Colmesh-1 ASPHALT collision ribbons."""
        corridor = RoadCorridor(
            points=np.array([[24.0, 101.7], [220.0, 101.7]], dtype=np.float64),
            half_width_m=1.75,
            corridor_half_width_m=12.0,
            priority=45,
            highway="residential",
            surface_z=np.array([110.0, 110.0], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="narrow_urban",
        )
        build_bounded = build_terrain(
            _FlatDem(110.0),
            _mock_projection(),
            origin_x=0.0,
            origin_y=0.0,
            grid_size=128,
            cell_size_m=4.0,
            corridors=[corridor],
            verge_policy="bounded_verge",
        )
        build_hybrid = build_terrain(
            _FlatDem(110.0),
            _mock_projection(),
            origin_x=0.0,
            origin_y=0.0,
            grid_size=128,
            cell_size_m=4.0,
            corridors=[corridor],
            verge_policy="hybrid_ribbon",
        )
        # Hybrid ribbon drastically reduces grass-bleed area vs bounded_verge on narrow 4 m streets
        assert build_hybrid.stats["road_verge_grass_bleed_area_m2"] < build_bounded.stats[
            "road_verge_grass_bleed_area_m2"
        ]
        assert "narrow_urban" in build_hybrid.stats["collision_ribbon_corridor_keys"]

        # Select & export physical Colmesh-1 collision ribbon
        assert select_collision_ribbon_corridors([corridor], cell_size_m=1.0) == []
        selected = select_collision_ribbon_corridors([corridor], cell_size_m=4.0)
        assert len(selected) == 1

        objs, r_stats = export_road_collision_ribbons(
            [corridor],
            build_hybrid,
            "test_level",
            tmp_path,
        )
        assert len(objs) >= 1
        assert r_stats["triangles"] > 0
        for obj in objs:
            assert obj["class"] == "TSStatic"
            assert obj["collisionType"] == "Collision Mesh"
            assert obj["decalType"] == "None"
            rel = obj["shapeName"].removeprefix("/levels/test_level/")
            dae_path = tmp_path / rel
            assert dae_path.is_file()
            root = ET.parse(dae_path).getroot()
            ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
            node_ids = [el.attrib["id"] for el in root.findall(".//c:visual_scene//c:node", ns)]
            assert node_ids == ["base00", "start01", "nulldetail4", "Colmesh-1"]

        mat_path = tmp_path / "art" / "shapes" / "road_colliders" / "main.materials.json"
        mat_doc = json.loads(mat_path.read_text(encoding="utf-8"))
        assert ROAD_COLLIDER_MATERIAL in mat_doc
        assert mat_doc[ROAD_COLLIDER_MATERIAL]["groundType"] == "ASPHALT"
        assert mat_doc[ROAD_COLLIDER_MATERIAL]["Stages"][0]["opacityFactor"] == 0.0

        # Check sample_terrain_bilinear stays flush with graded elevation
        z_sampled = sample_terrain_bilinear(build_hybrid, [50.0, 100.0, 150.0], [101.7, 101.7, 101.7])
        np.testing.assert_allclose(z_sampled, 110.0, atol=0.02)

    def test_stamp_urban_hardscape_preserves_road_verge(self) -> None:
        from shapely.geometry import box

        mat_idx = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}
        layers = np.full((32, 32), mat_idx["Grass"], dtype=np.uint8)
        layers[10, 4:28] = mat_idx["Asphalt"]
        layers[11, 4:28] = mat_idx["RoadVerge"]

        plaza = box(0.0, 0.0, 120.0, 120.0)
        stamp_urban_hardscape_layers(
            layers,
            mat_idx,
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=2.0,
            concrete_polygons=[plaza],
        )
        assert (layers[10, 4:28] == mat_idx["Asphalt"]).all()
        assert (layers[11, 4:28] == mat_idx["RoadVerge"]).all()


# ===========================================================================
# 2. Per-Class Longitudinal Grades, Way Chaining & Post-Junction Relaxation
# ===========================================================================


class TestPerClassGradesAndWayChaining:
    def test_per_class_max_grade_limits_on_steep_cliff_and_gentle_hill_preservation(self) -> None:
        """Steep cliff is clamped to each class's configured max grade, while real 3% hill is preserved."""

        def cliff_fn(xs, ys):
            return np.where(xs >= 250.0, 160.0, 100.0)

        classes_expected = [
            ("motorway", 100, DEFAULT_MAX_GRADE_BY_CLASS["motorway"]),
            ("primary", 80, DEFAULT_MAX_GRADE_BY_CLASS["primary"]),
            ("secondary", 70, DEFAULT_MAX_GRADE_BY_CLASS["secondary"]),
            ("tertiary", 60, DEFAULT_MAX_GRADE_BY_CLASS["tertiary"]),
            ("residential", 45, DEFAULT_MAX_GRADE_BY_CLASS["residential"]),
            ("service", 30, DEFAULT_MAX_GRADE_BY_CLASS["service"]),
        ]
        corridors = [
            RoadCorridor(
                points=np.array([[20.0, 40.0 + idx * 50.0], [480.0, 40.0 + idx * 50.0]], dtype=np.float64),
                half_width_m=3.5,
                corridor_half_width_m=10.0,
                priority=prio,
                highway=hw,
                key=f"cliff_{hw}",
            )
            for idx, (hw, prio, _g) in enumerate(classes_expected)
        ]
        build_terrain(
            _FuncDem(cliff_fn),
            _mock_projection(),
            origin_x=0.0,
            origin_y=0.0,
            grid_size=128,
            cell_size_m=4.0,
            corridors=corridors,
        )
        for c, (hw, _prio, expected_g) in zip(corridors, classes_expected, strict=True):
            peak = _corridor_max_grade(c)
            assert peak <= expected_g + 1e-3, f"{hw} exceeded {expected_g}: got {peak:.4f}"

        # Custom max_grade_by_class override via road_settings attribute
        custom_cfg = SimpleNamespace(max_grade_by_class={"primary": 0.045})
        custom_road = RoadCorridor(
            points=np.array([[20.0, 200.0], [480.0, 200.0]], dtype=np.float64),
            half_width_m=5.0,
            corridor_half_width_m=14.0,
            priority=80,
            highway="primary",
            key="custom_primary",
        )
        build_terrain(
            _FuncDem(cliff_fn),
            _mock_projection(),
            origin_x=0.0,
            origin_y=0.0,
            grid_size=128,
            cell_size_m=4.0,
            corridors=[custom_road],
            road_settings=custom_cfg,
        )
        assert _corridor_max_grade(custom_road) <= 0.045 + 1e-3

        # Real 3% hill must NOT be over-flattened
        gentle_road = RoadCorridor(
            points=np.array([[20.0, 200.0], [420.0, 200.0]], dtype=np.float64),
            half_width_m=5.0,
            corridor_half_width_m=14.0,
            priority=80,
            highway="primary",
            key="gentle_hill",
        )
        build_terrain(
            _FuncDem(lambda xs, _ys: 100.0 + 0.03 * xs),
            _mock_projection(),
            origin_x=0.0,
            origin_y=0.0,
            grid_size=128,
            cell_size_m=4.0,
            corridors=[gentle_road],
        )
        assert gentle_road.surface_z is not None
        assert float(gentle_road.surface_z[-1] - gentle_road.surface_z[0]) == pytest.approx(12.0, abs=1.5)

    def test_short_corridor_variable_spacing_obeys_max_grade(self) -> None:
        """A short 10 m corridor resampled at 5 m (< sample_step_m=8 m) still strictly obeys max_grade."""
        _, z = derive_road_profile(
            _FuncDem(lambda xs, _ys: 100.0 + 0.5 * xs),
            _mock_projection(),
            np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float64),
            sample_step_m=8.0,
            smooth_window_m=20.0,
            max_grade=0.06,
        )
        # 10 m / 2 segments = 5 m each -> max delta <= 0.06 * 5 = 0.30 m
        assert float(np.max(np.abs(np.diff(z)))) <= 0.06 * 5.0 + 1e-6

    def test_way_chaining_eliminates_sawtooth_staircases_on_short_urban_ways(self) -> None:
        """8 consecutive 20 m OSM segments of the same street share exact seam Z & smooth slope."""

        def bumpy_hill(xs, _ys):
            # True 4% hill + noisy 1.8 m DEM staircase undulations every 20 m
            return 100.0 + 0.04 * xs + 1.8 * np.sin(2.0 * np.pi * xs / 20.0)

        def _make_ways() -> list[RoadCorridor]:
            return [
                RoadCorridor(
                    points=np.array([[20.0 + i * 20.0, 100.0], [40.0 + i * 20.0, 100.0]], dtype=np.float64),
                    half_width_m=3.5,
                    corridor_half_width_m=10.0,
                    priority=70,
                    highway="secondary",
                    name="проспект Ленина",
                    key=f"seg_{i}",
                )
                for i in range(8)
            ]

        chained = _make_ways()
        c_stats = chain_and_derive_road_profiles(
            _FuncDem(bumpy_hill),
            _mock_projection(),
            chained,
            sample_step_m=5.0,
            smooth_window_m=80.0,
            max_grade=0.12,
        )
        assert c_stats["chains"] == 1
        assert c_stats["chained_corridors"] == 8

        # Exact seam continuity & smooth slope across every way split
        seam_steps = []
        for i in range(7):
            z_end = float(chained[i].surface_z[-1])  # type: ignore[index]
            z_start = float(chained[i + 1].surface_z[0])  # type: ignore[index]
            seam_steps.append(abs(z_end - z_start))
            assert _corridor_max_grade(chained[i]) <= DEFAULT_MAX_GRADE_BY_CLASS["secondary"] + 1e-4
        assert max(seam_steps) < 1e-6

        # Compare slope roughness against unchained independent smoothing
        unchained = _make_ways()
        for c in unchained:
            c.points, c.surface_z = derive_road_profile(
                _FuncDem(bumpy_hill),
                _mock_projection(),
                c.points,
                sample_step_m=5.0,
                smooth_window_m=80.0,
                max_grade=DEFAULT_MAX_GRADE_BY_CLASS["secondary"],
            )
        unchained_seam_max = max(
            abs(float(unchained[i].surface_z[-1]) - float(unchained[i + 1].surface_z[0]))  # type: ignore[index]
            for i in range(7)
        )
        assert unchained_seam_max > 0.1  # unchained produces real staircase steps!

    def test_post_junction_relaxation_prevents_launch_ramps(self) -> None:
        """Junction pinning across a 6 m height mismatch relaxes outward across connected roads
        so zero >10% launch ramps remain while keeping junction endpoints unified."""
        main_a = RoadCorridor(
            points=np.array([[0.0, 100.0], [50.0, 100.0], [100.0, 100.0]], dtype=np.float64),
            half_width_m=5.0,
            corridor_half_width_m=14.0,
            priority=80,
            highway="primary",
            surface_z=np.array([112.0, 112.0, 112.0], dtype=np.float64),
            key="main_a",
        )
        main_b = RoadCorridor(
            points=np.array([[100.0, 100.0], [150.0, 100.0], [200.0, 100.0]], dtype=np.float64),
            half_width_m=5.0,
            corridor_half_width_m=14.0,
            priority=80,
            highway="primary",
            surface_z=np.array([112.0, 112.0, 112.0], dtype=np.float64),
            key="main_b",
        )
        # Short 25 m side street + 100 m continuation at Z = 106 m (6 m lower than main road!)
        side_short = RoadCorridor(
            points=np.linspace([100.0, 100.0], [100.0, 125.0], 6),
            half_width_m=3.0,
            corridor_half_width_m=10.0,
            priority=45,
            highway="residential",
            surface_z=np.full(6, 106.0, dtype=np.float64),
            key="side_short",
        )
        side_cont = RoadCorridor(
            points=np.linspace([100.0, 125.0], [100.0, 225.0], 21),
            half_width_m=3.0,
            corridor_half_width_m=10.0,
            priority=45,
            highway="residential",
            surface_z=np.full(21, 106.0, dtype=np.float64),
            key="side_cont",
        )

        pin_junction_profiles([main_a, main_b, side_short, side_cont])
        # Before relaxation, pin_junction_profiles creates a huge >25% ramp on side_short!
        assert _corridor_max_grade(side_short) > 0.20

        r_stats = relax_network_grades([main_a, main_b, side_short, side_cont])
        assert r_stats["clamped_corridors"] >= 1
        assert _corridor_max_grade(main_a) <= DEFAULT_MAX_GRADE_BY_CLASS["primary"] + 1e-3
        assert _corridor_max_grade(main_b) <= DEFAULT_MAX_GRADE_BY_CLASS["primary"] + 1e-3
        assert _corridor_max_grade(side_short) <= DEFAULT_MAX_GRADE_BY_CLASS["residential"] + 1e-3
        assert _corridor_max_grade(side_cont) <= DEFAULT_MAX_GRADE_BY_CLASS["residential"] + 1e-3
        # Junctions remain seamlessly joined (< 1 cm step)
        assert abs(float(side_short.surface_z[0]) - float(main_a.surface_z[-1])) < 0.01  # type: ignore[index]
        assert abs(float(side_short.surface_z[-1]) - float(side_cont.surface_z[0])) < 0.01  # type: ignore[index]


# ===========================================================================
# 3. Bridge Approaches, Zero-Step Portal Seams & Cross-Slope Safety
# ===========================================================================


class TestBridgeApproachesAndCrossSlope:
    def test_bridge_over_river_has_smooth_approaches_and_zero_step_portal(self) -> None:
        """Bridge lifted +4 m above a river valley relaxes approaches and side streets
        with zero >10% launch ramps and <= 2 cm deck-to-terrain portal step."""
        # West approach (140 m) + East approach (140 m) + Side street T-joining west approach 25 m before bridge
        approach_w = RoadCorridor(
            points=np.array([[40.0, 250.0], [220.0, 250.0]], dtype=np.float64),
            half_width_m=5.0,
            corridor_half_width_m=14.0,
            priority=80,
            highway="primary",
            key="way_w",
        )
        approach_e = RoadCorridor(
            points=np.array([[280.0, 250.0], [460.0, 250.0]], dtype=np.float64),
            half_width_m=5.0,
            corridor_half_width_m=14.0,
            priority=80,
            highway="primary",
            key="way_e",
        )
        side_street = RoadCorridor(
            points=np.array([[195.0, 250.0], [195.0, 390.0]], dtype=np.float64),
            half_width_m=3.0,
            corridor_half_width_m=10.0,
            priority=45,
            highway="residential",
            key="way_side",
        )
        bridge = Road(
            osm_id=9001,
            highway="primary",
            points=np.array([[220.0, 250.0], [280.0, 250.0]], dtype=np.float64),
            width_m=10.0,
            lanes=2,
            surface="asphalt",
            oneway=False,
            bridge=True,
            tunnel=False,
            layer=1,
            name="River Bridge",
            maxspeed_kph=60.0,
            priority=80,
            drivable=True,
            material_key="Asphalt",
            decal_material="road_asphalt_2lane",
        )
        river = RiverChannel(
            osm_id=9002,
            name="Uvod",
            waterway_type="river",
            points=np.array([[250.0, 50.0], [250.0, 450.0]], dtype=np.float64),
            width_m=30.0,
            depth_m=2.5,
            z_water=np.array([101.0, 101.0], dtype=np.float64),
        )
        build = build_terrain(
            _FlatDem(101.0),
            _mock_projection(),
            origin_x=0.0,
            origin_y=0.0,
            grid_size=256,
            cell_size_m=2.0,
            corridors=[approach_w, approach_e, side_street],
            water_network=WaterNetwork(rivers=[river]),
            bridge_roads=[bridge],
            road_settings=RoadSettings(),
            bridge_ramp_grade=0.05,
        )
        assert 9001 in build.bridge_profiles
        b_pts, b_z = build.bridge_profiles[9001]
        # Bridge mid-span clears 30 m river by water_clear_m(30) = 4.5 m -> >= 105.4 m
        assert float(b_z[b_z.size // 2]) >= 105.0

        # Approach roads and T-joining side street obey per-class grade limits (no launch ramps!)
        assert _corridor_max_grade(approach_w) <= DEFAULT_MAX_GRADE_BY_CLASS["primary"] + 0.005
        assert _corridor_max_grade(approach_e) <= DEFAULT_MAX_GRADE_BY_CLASS["primary"] + 0.005
        assert _corridor_max_grade(side_street) <= DEFAULT_MAX_GRADE_BY_CLASS["residential"] + 0.005

        # Portal deck-to-terrain step discontinuity is <= 2 cm after snapping to final terrain
        tz = sample_terrain_bilinear(
            build,
            [float(b_pts[0, 0]), float(b_pts[-1, 0])],
            [float(b_pts[0, 1]), float(b_pts[-1, 1])],
        )
        assert abs(float(b_z[0]) - float(tz[0])) <= 0.15
        snapped = snap_bridge_profile_portals(b_pts, b_z, float(tz[0]), float(tz[1]))
        assert abs(float(snapped[0]) - float(tz[0])) <= 0.02
        assert abs(float(snapped[-1]) - float(tz[1])) <= 0.02
        ds_b = np.hypot(np.diff(b_pts[:, 0]), np.diff(b_pts[:, 1]))
        assert float(np.max(np.abs(np.diff(snapped)) / ds_b)) <= 0.09

    def test_bridgehead_ramps_vertical_curve_no_overshoot_or_steep_launch(self) -> None:
        """create_bridgehead_ramps adapts length for C1 vertical curve and caps peak grade."""
        bridge = Road(
            osm_id=9100,
            highway="primary",
            points=np.array([[0.0, 0.0], [30.0, 0.0], [60.0, 0.0]], dtype=np.float64),
            width_m=10.0,
            lanes=2,
            surface="asphalt",
            oneway=False,
            bridge=True,
            tunnel=False,
            layer=1,
            name="High Bridge",
            maxspeed_kph=90.0,
            priority=80,
            drivable=True,
            material_key="Asphalt",
            decal_material="road_asphalt_2lane",
        )
        deck_z = np.array([105.0, 105.5, 105.0], dtype=np.float64)
        ramps = create_bridgehead_ramps(
            bridge,
            RoadSettings(),
            deck_z,
            ground_sampler=lambda _x, _y: 100.0,
            bridge_ramp_grade=0.05,
        )
        assert len(ramps) == 2
        for r in ramps:
            assert r.length_m >= 140.0  # 5 m lift * 1.55 / 0.05 = 155 m
            assert _corridor_max_grade(r) <= 0.058

        # Short bridge snapped by 0.8 m stays smooth without a >10% kink
        pts_short = np.column_stack((np.linspace(0.0, 20.0, 11), np.zeros(11)))
        z_short = np.full(11, 100.0, dtype=np.float64)
        snapped = snap_bridge_profile_portals(pts_short, z_short, 100.8, 100.0, max_grade=0.08)
        assert float(snapped[0]) == pytest.approx(100.8)
        assert float(snapped[-1]) == pytest.approx(100.0)
        assert float(np.max(np.abs(np.diff(snapped)) / 2.0)) <= 0.085

    @pytest.mark.parametrize("cell_size_m", [1.0, 2.0, 4.0])
    def test_cross_slope_limit_enforced_on_steep_hillside_road(self, cell_size_m: float) -> None:
        """Even on a 60% hillside with a tight corridor, carriageway cross-slope stays <= cross_slope_limit."""
        n = 128 if cell_size_m == 1.0 else 64
        center_y = (n * cell_size_m) * 0.5
        ys = np.arange(n, dtype=np.float64)[:, None] * cell_size_m
        # Very steep 60% cross-slope hillside
        elevations = np.broadcast_to(100.0 + 0.60 * (ys - center_y), (n, n)).copy()
        layers = np.zeros((n, n), dtype=np.uint8)
        mat_idx = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}

        corridor = RoadCorridor(
            points=np.array([[16.0, center_y + 0.7], [n * cell_size_m - 16.0, center_y + 0.7]], dtype=np.float64),
            half_width_m=2.0,
            corridor_half_width_m=6.0,
            priority=45,
            surface_z=np.array([100.0, 100.0], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="hillside_narrow",
        )
        _, stats = grade_corridors(
            elevations,
            layers,
            mat_idx,
            [corridor],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell_size_m,
            min_blend_skirt_m=0.0,
            cross_slope_limit=DEFAULT_CROSS_SLOPE_LIMIT,
        )
        assert stats["max_cross_slope"] <= DEFAULT_CROSS_SLOPE_LIMIT + 1e-4


# ===========================================================================
# 4. BeamNG 0.41 Groundmodels, RoadVerge / RoadShoulder & Season Hooks
# ===========================================================================


class TestBeamNG041MaterialsAndSeasons:
    def test_041_groundmodels_and_new_road_materials_present(self) -> None:
        required_041 = {
            "ASPHALT",
            "ASPHALT_OLD",
            "ASPHALT_WET",
            "GRAVEL",
            "GRAVEL_WET",
            "DIRT",
            "GRASS",
            "MUD",
            "ROCK",
            "SAND",
            "SNOW",
            "SNOW_PACKED",
            "SNOWBANK",
            "ICE",
            "SLUSH",
        }
        assert required_041 <= BEAMNG_041_GROUNDMODELS
        assert required_041 <= VALID_GROUNDMODELS

        assert "RoadShoulder" in MATERIAL_LIBRARY
        assert "RoadVerge" in MATERIAL_LIBRARY
        assert "RoadShoulder" in DEFAULT_MATERIAL_ORDER
        assert "RoadVerge" in DEFAULT_MATERIAL_ORDER

        assert MATERIAL_LIBRARY["RoadShoulder"].groundmodel == "GRAVEL"
        assert MATERIAL_LIBRARY["RoadVerge"].groundmodel == "ASPHALT"
        # RoadVerge must visually match turf (green channel dominant, NOT dark asphalt!)
        r, g, b = MATERIAL_LIBRARY["RoadVerge"].base_color
        assert g > r and g > b

    @pytest.mark.parametrize("season", sorted(SUPPORTED_SEASONS))
    def test_seasonal_materials_json_and_textures_snow_anywhere_compatible(
        self, season: str, tmp_path: Path
    ) -> None:
        doc = build_materials_json("rusng_test", season=season)
        for key in DEFAULT_MATERIAL_ORDER:
            mat = doc[key]
            assert isinstance(mat, dict)
            gm = mat["groundmodelName"]
            assert gm in VALID_GROUNDMODELS
            assert gm == seasonal_groundmodel_for(key, season)
            # Every macro/detail blend strength stays populated for PBR richness
            assert len(mat["baseColorMacroStrength"]) == 2
            assert mat["baseColorMacroStrength"][0] >= 0.18

        written = write_terrain_base_textures(tmp_path / season, size=64, season=season)
        assert len(written) == 4 + len(DEFAULT_MATERIAL_ORDER)

        if season == "winter":
            assert doc["Grass"]["groundmodelName"] == "SNOW"
            assert doc["RoadShoulder"]["groundmodelName"] == "SNOWBANK"
            assert doc["Asphalt"]["groundmodelName"] == "ASPHALT_WET"
        elif season == "summer":
            assert doc["Grass"]["groundmodelName"] == "GRASS"
            assert doc["RoadVerge"]["groundmodelName"] == "ASPHALT"
            assert doc["Asphalt"]["groundmodelName"] == "ASPHALT"
