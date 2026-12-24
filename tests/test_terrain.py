"""Regression tests for terrain road-edge physics, shoulder grading, and landcover grounding."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon

from ivanovo2beam.beamng.materials import (
    DEFAULT_MATERIAL_ORDER,
    MATERIAL_LIBRARY,
    build_materials_json,
)
from ivanovo2beam.terrain.builder import RoadCorridor, build_terrain, grade_corridors


def _mock_projection():
    return SimpleNamespace(
        world_to_geo_array=lambda x, y: (41.0 + np.asarray(x) * 1e-5, 57.0 + np.asarray(y) * 1e-5),
        geo_to_world_array=lambda lon, lat: (
            (np.asarray(lon) - 41.0) / 1e-5,
            (np.asarray(lat) - 57.0) / 1e-5,
        ),
    )


class _FlatDem:
    def __init__(self, elevation: float = 110.0) -> None:
        self.elevation = elevation

    def sample_array(self, lons, lats):
        return np.full(np.shape(lons), self.elevation, dtype=np.float64)


class TestRoadEdgePhysicsAndNoZipper:
    @pytest.mark.parametrize("material_key", ["Asphalt", "Asphalt_worn", "Concrete"])
    @pytest.mark.parametrize("half_width_m", [1.75, 3.5, 5.0])
    def test_4m_paved_carriageway_covers_edges_with_no_gravel_zipper(
        self, material_key: str, half_width_m: float
    ) -> None:
        """Every terrain vertex near the DecalRoad edge on a 4 m grid stays paved, with zero Gravel zipper teeth."""
        n, cell = 64, 4.0
        elevations = np.full((n, n), 100.0, dtype=np.float64)
        layers = np.zeros((n, n), dtype=np.uint8)
        mat_idx = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}

        # Diagonal road across the 4 m grid so vertices straddle both sides of +/- half_width_m
        corridor = RoadCorridor(
            points=np.array([[20.0, 22.0], [220.0, 222.0]], dtype=np.float64),
            half_width_m=half_width_m,
            corridor_half_width_m=16.0,
            priority=50,
            surface_z=np.array([100.0, 100.0], dtype=np.float64),
            material_key=material_key,
            shoulder_material_key="Grass",
            key="diag_paved",
        )
        grade_corridors(
            elevations,
            layers,
            mat_idx,
            [corridor],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell,
            min_blend_skirt_m=15.0,
        )

        # Every vertex within core carriageway max(half_width_m, 0.52 * cell_size_m)
        # carries the paved groundmodel material, while vertices outside the carriageway
        # (>= max(half_width_m, 0.52 * cell) + 0.5 m) must NOT get Asphalt sawtooth teeth.
        paved_id = mat_idx[material_key]
        xs = np.arange(n, dtype=np.float64) * cell
        ys = np.arange(n, dtype=np.float64) * cell
        gx, gy = np.meshgrid(xs, ys)
        # Distance to line y = x + 2.0 inside [40..200]
        dist_line = np.abs(gy - gx - 2.0) / np.sqrt(2.0)
        in_span = (gx >= 40.0) & (gx <= 200.0) & (gy >= 40.0) & (gy <= 200.0)
        cw_radius = max(half_width_m, 0.52 * cell)
        expected_paved = in_span & (dist_line <= cw_radius - 1e-6)
        assert expected_paved.any()
        assert (layers[expected_paved] == paved_id).all()
        outer_lawn = in_span & (dist_line >= cw_radius + 0.5)
        assert outer_lawn.any()
        assert not (layers[outer_lawn] == paved_id).any()

        # Zero Gravel or Sand teeth anywhere along a paved road with Grass shoulder.
        assert not (layers == mat_idx["Gravel"]).any()
        assert not (layers == mat_idx["Sand"]).any()

    def test_2m_grid_extends_paved_physics_beyond_half_width(self) -> None:
        n, cell = 64, 2.0
        elevations = np.full((n, n), 100.0, dtype=np.float64)
        layers = np.zeros((n, n), dtype=np.uint8)
        mat_idx = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}

        # The two rows either side of y=65 carry asphalt. Blended shoulder
        # vertices must not seed plants or extend asphalt tyre physics.
        corridor = RoadCorridor(
            points=np.array([[10.0, 65.0], [118.0, 65.0]], dtype=np.float64),
            half_width_m=1.75,
            corridor_half_width_m=12.0,
            priority=45,
            surface_z=np.array([100.0, 100.0], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="narrow_2m",
        )
        grade_corridors(
            elevations,
            layers,
            mat_idx,
            [corridor],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell,
            min_blend_skirt_m=15.0,
        )
        assert (layers[32:34, 15:45] == mat_idx["Asphalt"]).all()
        assert (layers[34:36, 15:45] == mat_idx["RoadsideTurf"]).all()
        assert MATERIAL_LIBRARY["RoadsideTurf"].groundmodel == "GRASS"
        assert (layers[36, 15:45] == mat_idx["Grass"]).all()
        assert not (layers == mat_idx["Gravel"]).any()
        assert not (layers == mat_idx["Sand"]).any()

    def test_grass_shoulder_suppresses_cover_only_near_the_road(self) -> None:
        n, cell = 64, 4.0
        elevations = np.full((n, n), 100.0, dtype=np.float64)
        mat_idx = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}
        layers = np.full((n, n), mat_idx["Meadow"], dtype=np.uint8)
        layers[:, 32:] = mat_idx["ForestFloor"]

        corridor = RoadCorridor(
            points=np.array([[16.0, 128.0], [240.0, 128.0]], dtype=np.float64),
            half_width_m=3.5,
            corridor_half_width_m=14.0,
            priority=60,
            surface_z=np.array([100.0, 100.0], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="meadow_and_forest",
        )
        grade_corridors(
            elevations,
            layers,
            mat_idx,
            [corridor],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell,
            min_blend_skirt_m=15.0,
        )
        # The last shared quad corners are plant-free on both sides of the
        # landcover boundary. The next row must retain the original biomes.
        assert (layers[34, 10:52] == mat_idx["RoadsideTurf"]).all()
        assert (layers[35, 10:32] == mat_idx["Meadow"]).all()
        assert (layers[35, 32:52] == mat_idx["ForestFloor"]).all()
        assert not (layers == mat_idx["Gravel"]).any()

    def test_unpaved_gravel_shoulder_road_still_paints_gravel(self) -> None:
        n, cell = 64, 4.0
        elevations = np.full((n, n), 100.0, dtype=np.float64)
        layers = np.zeros((n, n), dtype=np.uint8)
        mat_idx = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}

        track = RoadCorridor(
            points=np.array([[16.0, 128.0], [240.0, 128.0]], dtype=np.float64),
            half_width_m=2.0,
            corridor_half_width_m=10.0,
            priority=20,
            surface_z=np.array([100.0, 100.0], dtype=np.float64),
            material_key="Gravel",
            shoulder_material_key="Gravel",
            key="unpaved_track",
        )
        grade_corridors(
            elevations,
            layers,
            mat_idx,
            [track],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell,
        )
        assert (layers[32, 10:50] == mat_idx["Gravel"]).all()
        assert (layers[33, 10:50] == mat_idx["Gravel"]).all()


class TestSlopeAndCurveNoPokeThrough:
    @pytest.mark.parametrize("cell", [1.0, 4.0])
    def test_minor_paved_road_on_steep_cross_slope_keeps_wide_flat_top(self, cell: float) -> None:
        """Minor/tertiary roads keep flat top >= half_width + 1.0 m so hillside triangles never poke through."""
        n = 128 if cell == 1.0 else 64
        mat_idx = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}
        ys = np.arange(n, dtype=np.float64)[:, None] * cell
        center_y = (n * cell) * 0.5
        # Steep +0.5 m/m hillside across the road (+8 m uphill on north side, -8 m on south side)
        elevations = np.broadcast_to(100.0 + 0.5 * (ys - center_y), (n, n)).copy()
        layers = np.zeros((n, n), dtype=np.uint8)

        corridor = RoadCorridor(
            points=np.array([[20.0, center_y], [n * cell - 20.0, center_y]], dtype=np.float64),
            half_width_m=2.5,
            corridor_half_width_m=12.0,
            priority=45,
            surface_z=np.array([100.0, 100.0], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="minor_hillside",
        )
        grade_corridors(
            elevations,
            layers,
            mat_idx,
            [corridor],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell,
            min_blend_skirt_m=15.0,
        )

        xs = np.arange(n, dtype=np.float64) * cell
        mid_cols = (xs >= 50.0) & (xs <= n * cell - 50.0)
        flat_rows = np.abs(ys[:, 0] - center_y) <= corridor.half_width_m + 1.0 + 1e-6
        assert flat_rows.any()
        np.testing.assert_allclose(elevations[np.ix_(flat_rows, mid_cols)], 100.0, atol=1e-3)

    def test_seam_blur_does_not_pull_carriageway_into_steep_hillside(self) -> None:
        """At a height-mismatched junction on a hillside, seam blur must not pull carriageway cells toward raw DEM."""
        n, cell = 64, 4.0
        ys = np.arange(n, dtype=np.float64)[:, None] * cell
        # Hill rises steeply north of y=128
        elevations = np.broadcast_to(100.0 + np.maximum(0.0, ys - 128.0) * 0.4, (n, n)).copy()
        layers = np.zeros((n, n), dtype=np.uint8)
        mat_idx = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}

        main_road = RoadCorridor(
            points=np.array([[16.0, 128.0], [240.0, 128.0]], dtype=np.float64),
            half_width_m=3.5,
            corridor_half_width_m=14.0,
            priority=60,
            surface_z=np.array([100.0, 100.0], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="main",
        )
        # Crossing ramp with slight 0.4 m vertical mismatch to trigger seam_mask
        cross_road = RoadCorridor(
            points=np.array([[128.0, 16.0], [128.0, 240.0]], dtype=np.float64),
            half_width_m=3.0,
            corridor_half_width_m=14.0,
            priority=60,
            surface_z=np.array([100.4, 100.4], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="cross",
        )
        grade_corridors(
            elevations,
            layers,
            mat_idx,
            [main_road, cross_road],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell,
            min_blend_skirt_m=15.0,
        )
        # Main road at row 32 (y=128) far enough from seam or near seam must stay <= 100.4 (never dragged up to hillside 106m)
        assert float(elevations[32, 10:55].max()) <= 100.45

    def test_passing_gravel_shoulder_does_not_overwrite_asphalt_carriageway(self) -> None:
        n, cell = 64, 4.0
        elevations = np.full((n, n), 100.0, dtype=np.float64)
        layers = np.zeros((n, n), dtype=np.uint8)
        mat_idx = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}

        asphalt = RoadCorridor(
            points=np.array([[16.0, 128.0], [240.0, 128.0]], dtype=np.float64),
            half_width_m=3.5,
            corridor_half_width_m=14.0,
            priority=45,
            surface_z=np.array([100.0, 100.0], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="asphalt_street",
        )
        # Higher-priority gravel road running parallel 10 m south (its shoulder overlaps asphalt's carriageway edge)
        gravel_parallel = RoadCorridor(
            points=np.array([[16.0, 118.0], [240.0, 118.0]], dtype=np.float64),
            half_width_m=2.0,
            corridor_half_width_m=14.0,
            priority=80,
            surface_z=np.array([100.0, 100.0], dtype=np.float64),
            material_key="Gravel",
            shoulder_material_key="Gravel",
            key="gravel_parallel",
        )
        grade_corridors(
            elevations,
            layers,
            mat_idx,
            [asphalt, gravel_parallel],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell,
            min_blend_skirt_m=15.0,
        )
        # Row 32 (y=128) is on asphalt centerline -> must stay Asphalt, never overwritten by gravel_parallel's shoulder.
        assert (layers[32, 10:50] == mat_idx["Asphalt"]).all()


class TestLandcoverPaletteAndUrbanGrounding:
    def test_materials_preserve_existing_keys_and_soften_forest_floor(self) -> None:
        expected_prefix = (
            "Grass",
            "Meadow",
            "DryGrass",
            "Field",
            "ForestFloor",
            "Dirt",
            "RiverbankSoil",
            "Asphalt",
            "Asphalt_worn",
            "Concrete",
            "Gravel",
            "Rock",
            "Sand",
            "Pebbles",
        )
        assert DEFAULT_MATERIAL_ORDER[: len(expected_prefix)] == expected_prefix
        assert "UrbanTurf" in DEFAULT_MATERIAL_ORDER
        assert "UrbanTurf" in MATERIAL_LIBRARY

        ff = MATERIAL_LIBRARY["ForestFloor"]
        assert ff.groundmodel == "GRASS"
        assert ff.macro_set == "grass/macro_grass"
        # Softened mossy woodland tone: green channel closer to red than stark dark-brown mud (58, 50, 34)
        assert ff.base_color[1] >= 55
        assert ff.base_color[0] - ff.base_color[1] <= 5

        doc = build_materials_json("test_lvl")
        assert "UrbanTurf" in doc
        assert doc["UrbanTurf"]["groundmodelName"] == "GRASS"

    def test_remote_hills_far_from_corridors_do_not_get_bald_forest_floor(self) -> None:
        # 128 x 128 @ 4 m = 508 m x 508 m; road at y=60 m, remote forest polygon at y=380..480 m (> 260 m away)
        road = RoadCorridor(
            points=np.array([[20.0, 60.0], [480.0, 60.0]], dtype=np.float64),
            half_width_m=4.0,
            corridor_half_width_m=14.0,
            priority=70,
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="rural_hwy",
        )
        near_forest = Polygon([[80.0, 90.0], [200.0, 90.0], [200.0, 200.0], [80.0, 200.0], [80.0, 90.0]])
        remote_forest = Polygon([[80.0, 380.0], [380.0, 380.0], [380.0, 480.0], [80.0, 480.0], [80.0, 380.0]])

        build = build_terrain(
            _FlatDem(120.0),
            _mock_projection(),
            origin_x=0.0,
            origin_y=0.0,
            grid_size=128,
            cell_size_m=4.0,
            corridors=[road],
            forest_polygons=[near_forest, remote_forest],
            landcover_polygons={"ForestFloor": [near_forest, remote_forest]},
        )
        ff_idx = build.materials.index("ForestFloor")
        # Remote forest at rows 98..118 (y=392..472 m, > 330 m from road) has zero ForestFloor mud patches
        assert not (build.layers[98:118, 25:90] == ff_idx).any()
        # Near-corridor forest at rows 25..48 (y=100..192 m) retains mossy ForestFloor pockets
        assert (build.layers[25:48, 25:48] == ff_idx).any()

    def test_urban_grounding_paints_urban_turf_around_buildings_and_dense_streets(self) -> None:
        # 128 x 128 @ 4 m = 508 m x 508 m
        # Dense street grid in SW quadrant (x,y in 40..200) + apartment Concrete footprint in SE (x=320..360, y=80..120)
        corridors = []
        for idx, offset in enumerate((60.0, 110.0, 160.0)):
            corridors.append(
                RoadCorridor(
                    points=np.array([[30.0, offset], [210.0, offset]], dtype=np.float64),
                    half_width_m=3.0,
                    corridor_half_width_m=10.0,
                    priority=45,
                    material_key="Asphalt",
                    shoulder_material_key="Grass",
                    key=f"h_{idx}",
                )
            )
            corridors.append(
                RoadCorridor(
                    points=np.array([[offset, 30.0], [offset, 210.0]], dtype=np.float64),
                    half_width_m=3.0,
                    corridor_half_width_m=10.0,
                    priority=45,
                    material_key="Asphalt",
                    shoulder_material_key="Grass",
                    key=f"v_{idx}",
                )
            )

        building_footprint = Polygon([[320.0, 80.0], [360.0, 80.0], [360.0, 120.0], [320.0, 120.0], [320.0, 80.0]])
        build = build_terrain(
            _FlatDem(115.0),
            _mock_projection(),
            origin_x=0.0,
            origin_y=0.0,
            grid_size=128,
            cell_size_m=4.0,
            corridors=corridors,
            landcover_polygons={"Concrete": [building_footprint]},
        )
        urban_idx = build.materials.index("UrbanTurf")
        # Dense street courtyard between streets (e.g. x=84, y=84 -> row 21, col 21) gets UrbanTurf
        assert int(build.layers[21, 21]) == urban_idx
        # Yard adjacent to Concrete building (e.g. x=312, y=100 -> row 25, col 78) gets UrbanTurf / DryGrass / Dirt
        yard_slice = build.layers[18:32, 74:82]
        assert (yard_slice == urban_idx).any()
        # Far rural NE corner (rows 95..120, cols 95..120) stays rural Grass/Meadow/DryGrass, NOT UrbanTurf
        assert not (build.layers[95:120, 95:120] == urban_idx).any()

    def test_urban_hardscape_aprons_and_road_masking(self) -> None:
        # 128 x 128 @ 2 m = 254 m x 254 m
        class _DummyBld:
            def __init__(self, poly: Polygon, levels: int, archetype: str) -> None:
                self.polygon = poly
                self.levels = levels
                self.archetype = archetype
                self.building_tag = "apartments"
                self.tags = {"building": "apartments"}

        apt_poly = Polygon([[100.0, 100.0], [140.0, 100.0], [140.0, 120.0], [100.0, 120.0], [100.0, 100.0]])
        road = RoadCorridor(
            points=np.array([[20.0, 92.0], [220.0, 92.0]], dtype=np.float64),
            half_width_m=3.5,
            corridor_half_width_m=8.0,
            priority=50,
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="urban_st",
        )
        build = build_terrain(
            _FlatDem(115.0),
            _mock_projection(),
            origin_x=0.0,
            origin_y=0.0,
            grid_size=128,
            cell_size_m=2.0,
            corridors=[road],
            building_footprints=[_DummyBld(apt_poly, levels=5, archetype="apartment")],
        )
        idx_conc = build.materials.index("Concrete")
        idx_worn = build.materials.index("Asphalt_worn")
        idx_asph = build.materials.index("Asphalt")
        idx_urban = build.materials.index("UrbanTurf")
        hardscape_ids = {idx_conc, idx_worn, idx_asph}

        # Courtyard apron 6 m north of the apartment (y=126 -> row 63, x=120 -> col 60) is paved hardscape
        assert int(build.layers[63, 60]) in hardscape_ids
        # Weathered hardscape uses Concrete / Asphalt_worn / Asphalt mix
        apron_slice = build.layers[61:65, 50:70]
        assert np.isin(apron_slice, [idx_conc, idx_worn, idx_asph]).all()
        # Road carriageway at y=92 (row 46, col 60) remains Asphalt
        assert int(build.layers[46, 60]) == idx_asph
        # Green UrbanTurf lawn preserved outside the ~10 m apron (y=140 -> row 70, col 60)
        assert int(build.layers[70, 60]) == idx_urban

    def test_midway_t_junction_pins_smoothly_without_cliff(self) -> None:
        from ivanovo2beam.terrain.builder import pin_junction_profiles

        main_road = RoadCorridor(
            points=np.array([[0.0, 0.0], [50.0, 0.0], [100.0, 0.0]], dtype=np.float64),
            half_width_m=4.5,
            corridor_half_width_m=10.0,
            priority=70,
            surface_z=np.array([104.8, 104.8, 104.8], dtype=np.float64),
            key="way274670196",
        )
        side_street = RoadCorridor(
            points=np.array([[50.0, 0.2], [50.0, -15.0], [50.0, -30.0], [50.0, -60.0]], dtype=np.float64),
            half_width_m=3.5,
            corridor_half_width_m=8.0,
            priority=45,
            surface_z=np.array([103.8, 103.8, 103.8, 103.8], dtype=np.float64),
            key="way543253795",
        )
        pinned = pin_junction_profiles([main_road, side_street])
        assert pinned >= 1
        # Dangling T-stem start smoothly rises to match main_road interior Z (104.8)
        assert float(side_street.surface_z[0]) == pytest.approx(104.8, abs=1e-3)
        # Adjacent step 15 m away drops smoothly without a cliff (> 0.10 m/m)
        dz = abs(float(side_street.surface_z[1] - side_street.surface_z[0]))
        assert dz / 15.2 < 0.06
        # Far end remains near original ground elevation
        assert float(side_street.surface_z[-1]) == pytest.approx(103.8, abs=1e-3)

    def test_carriageway_top_beats_higher_priority_hillside_skirt(self) -> None:
        n, cell = 64, 1.0
        elevations = np.full((n, n), 103.8, dtype=np.float64)
        layers = np.zeros((n, n), dtype=np.uint8)
        mat_idx = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}

        # High-priority trunk along y=10 at Z=104.8 (15m skirt extends to y=25)
        main_road = RoadCorridor(
            points=np.array([[5.0, 10.0], [55.0, 10.0]], dtype=np.float64),
            half_width_m=4.5,
            corridor_half_width_m=10.0,
            priority=80,
            surface_z=np.array([104.8, 104.8], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="main_road",
        )
        # Side street perpendicular from T-junction (x=30, y=10) -> (x=30, y=55)
        side_street = RoadCorridor(
            points=np.array([[30.0, 10.0], [30.0, 55.0]], dtype=np.float64),
            half_width_m=3.5,
            corridor_half_width_m=8.0,
            priority=45,
            surface_z=np.array([104.8, 103.8], dtype=np.float64),
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="side_street",
        )
        grade_corridors(
            elevations,
            layers,
            mat_idx,
            [main_road, side_street],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell,
            min_blend_skirt_m=15.0,
        )
        # Along side_street centerline (col=30), every 1 m step between y=10..40 has smooth grade (< 0.08 m/m)
        profile = elevations[10:42, 30]
        max_step = float(np.max(np.abs(np.diff(profile))))
        assert max_step < 0.08
