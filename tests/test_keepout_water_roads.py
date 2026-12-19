"""Comprehensive tests for water/road/hardscape/AZS keepouts, flooded-bank guards,
GroundCover exclusions & anti-bleed, shared SpatialKeepoutIndex, and seasonal hooks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from ivanovo2beam.beamng.materials import DEFAULT_MATERIAL_ORDER
from ivanovo2beam.buildings.footprints import BuildingFootprint
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData, OsmNode, OsmRelation, OsmWay
from ivanovo2beam.vegetation.extract import TreePoint, VegetationArea
from ivanovo2beam.vegetation.forest import (
    _WATER_TERRAIN_LAYER_NAMES,
    VegetationExportStats,
    _build_riparian_woodland_areas,
    _iter_water_geoms,
    _KeepoutContext,
    build_forest_materials_json,
    build_keepout_mask,
    export_vegetation,
    resolve_forest_season_palette,
)
from ivanovo2beam.vegetation.groundcover import (
    EXCLUDED_TERRAIN_LAYERS,
    LINKED_GROUNDCOVER_SHAPES,
    VALID_SEASONS,
    build_groundcover_materials_json,
    build_groundcover_objects,
    export_groundcover,
    resolve_groundcover_season_profile,
)
from ivanovo2beam.water.export import (
    VERIFIED_WATER_TEXTURES,
    build_river_object,
    build_water_block_object,
    resolve_water_visual_profile,
)
from ivanovo2beam.water.extract import (
    RiverChannel,
    WaterBody,
    compute_lake_water_elevation,
    extract_water,
)
from ivanovo2beam.world_constraints import (
    KeepoutCategory,
    SpatialKeepoutIndex,
    WaterElevationGuard,
)

if TYPE_CHECKING:
    from pathlib import Path


def _rect_ring(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]],
        dtype=np.float64,
    )


def _read_all_forest_points(level_dir: Path) -> list[tuple[float, float, float, str]]:
    pts: list[tuple[float, float, float, str]] = []
    forest_dir = level_dir / "forest"
    if not forest_dir.is_dir():
        return pts
    for fp in sorted(forest_dir.glob("*.forest4.json")):
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            x, y, z = item["pos"]
            pts.append((float(x), float(y), float(z), str(item["type"])))
    return pts


def _make_build(
    *,
    size: int = 256,
    cell: float = 1.0,
    elevation: float = 110.0,
    layer_name: str = "Grass",
    materials: tuple[str, ...] = DEFAULT_MATERIAL_ORDER,
) -> SimpleNamespace:
    mat_idx = {name: i for i, name in enumerate(materials)}
    return SimpleNamespace(
        elevations=np.full((size, size), elevation, dtype=np.float64),
        layers=np.full((size, size), mat_idx[layer_name], dtype=np.uint8),
        materials=materials,
        origin_x=0.0,
        origin_y=0.0,
        cell_size_m=cell,
        grid_size=size,
    )


@dataclass
class _MockRoad:
    points: list[tuple[float, float]]
    width_m: float = 8.0
    highway: str = "residential"
    bridge: bool = False
    shoulder_width_m: float = 0.0
    sidewalk_width_m: float = 0.0


@dataclass
class _MockRail:
    points: list[tuple[float, float]]
    width_m: float = 4.0


class TestWaterBodyOuterAndInnerRingKeepout:
    """Verify WaterBody.outer_ring + inner_rings island keepout across all 5 forest.py sites."""

    def test_waterbody_outer_ring_and_dry_island_end_to_end(self, tmp_path: Path) -> None:
        """WaterBody with outer_ring + dry inner_rings island rejects 100% of water/bank trees
        while allowing trees on the elevated dry island interior."""
        build = _make_build(size=300, cell=1.0, elevation=105.0)
        # Lake spanning [60..240] x [60..240], water_z=100.0
        # Large dry island in the middle [115..185] x [115..185] at z=105.0 (> 100.35)
        outer = _rect_ring(60.0, 60.0, 240.0, 240.0)
        island = _rect_ring(115.0, 115.0, 185.0, 185.0)
        lake = WaterBody(
            osm_id=5001,
            name="TestLakeWithIsland",
            water_type="lake",
            outer_ring=outer,
            inner_rings=[island],
            depth_m=3.5,
            z_water=100.0,
        )

        # Verify _iter_water_geoms and _build_riparian_woodland_areas recognize outer_ring
        w_geoms = _iter_water_geoms([lake])
        assert len(w_geoms) == 1
        assert isinstance(w_geoms[0], Polygon)
        assert len(w_geoms[0].interiors) == 1

        riparian = _build_riparian_woodland_areas([lake], [], (0.0, 0.0, 300.0, 300.0))
        assert riparian, "Riparian strips must be generated from WaterBody.outer_ring"

        # Verify build_keepout_mask blocks lake water + bank margin but leaves dry island interior open
        mask, _, _, _ = build_keepout_mask(build, water=[lake], water_bank_margin_m=2.5)
        assert bool(mask[80, 80]) is True, "Lake water annulus must be masked"
        assert bool(mask[59, 150]) is True, "Outer bank within 2.5m margin must be masked"
        assert bool(mask[116, 150]) is True, "Island bank within 2.5m margin must be masked"
        assert bool(mask[150, 150]) is False, "Dry island center must remain open for trees"

        # Forest polygon covering the entire 280x280m map + explicit TreePoints
        forest_area = VegetationArea(
            osm_id=9001,
            ring=_rect_ring(10.0, 10.0, 290.0, 290.0),
            kind="forest",
            area_m2=280.0 * 280.0,
        )
        explicit_pts = [
            TreePoint(osm_id=1, xy=(80.0, 80.0)),    # deep in water -> REJECT
            TreePoint(osm_id=2, xy=(58.5, 150.0)),   # 1.5m from outer bank (< 2.5m) -> REJECT
            TreePoint(osm_id=3, xy=(116.0, 150.0)),  # 1.0m inside island shore (< 2.5m) -> REJECT
            TreePoint(osm_id=4, xy=(150.0, 150.0)),  # center of dry high island -> ALLOW
        ]

        _, stats = export_vegetation(
            [forest_area],
            build,
            level_id="test_island",
            level_dir=tmp_path,
            water=[lake],
            tree_points=explicit_pts,
            max_trees=3000,
            target_density_trees_per_ha=300.0,
            beamng_dir=False,
            include_groundcover=False,
            water_bank_margin_m=2.5,
        )
        assert stats.total_trees > 200
        assert stats.skipped_water > 0

        water_annulus_buf = Polygon(outer, holes=[island]).buffer(2.5)
        island_dry_interior = box(118.0, 118.0, 182.0, 182.0)

        placed_pts = _read_all_forest_points(tmp_path)
        assert placed_pts
        island_trees = 0
        for px, py, _, _ in placed_pts:
            pt = Point(px, py)
            assert not water_annulus_buf.contains(pt), (
                f"Tree at ({px:.2f}, {py:.2f}) violated water+bank keepout!"
            )
            if island_dry_interior.contains(pt):
                island_trees += 1

        assert island_trees >= 5, f"Expected trees on high dry island, got {island_trees}"

    def test_low_flooded_island_gets_zero_trees(self, tmp_path: Path) -> None:
        """An island inside a WaterBody whose elevation <= water_z + 0.35m gets zero trees."""
        build = _make_build(size=256, cell=2.0, elevation=108.0)  # 512m x 512m
        # Make island region [150..250] x [150..250] low/flooded (z = 100.20 <= 100.35)
        build.elevations[70:130, 70:130] = 100.20

        outer = _rect_ring(100.0, 100.0, 300.0, 300.0)
        low_island = _rect_ring(150.0, 150.0, 250.0, 250.0)
        lake = WaterBody(
            osm_id=5002,
            name="FloodedIslandLake",
            water_type="lake",
            outer_ring=outer,
            inner_rings=[low_island],
            z_water=100.0,
        )
        forest_area = VegetationArea(
            osm_id=9002,
            ring=_rect_ring(20.0, 20.0, 480.0, 480.0),
            kind="forest",
            area_m2=460.0 * 460.0,
        )
        _, stats = export_vegetation(
            [forest_area],
            build,
            level_id="test_low_island",
            level_dir=tmp_path,
            water=[lake],
            tree_points=[TreePoint(osm_id=10, xy=(200.0, 200.0))],
            max_trees=2500,
            beamng_dir=False,
            include_groundcover=False,
            flood_margin_m=0.35,
        )
        assert stats.skipped_flooded > 0
        island_poly = Polygon(low_island)
        for px, py, _, _ in _read_all_forest_points(tmp_path):
            assert not island_poly.contains(Point(px, py)), (
                f"Tree spawned on flooded island at ({px}, {py})"
            )


class TestFloodedBankAndWaterLayerGuards:
    """Verify flooded-bank elevation guard (z <= water_z + 0.35m) and RiverbankSoil blocking."""

    def test_flooded_bank_sagging_4m_dem_rejected_near_lake_and_river(self, tmp_path: Path) -> None:
        """Simulate a 4 m DEM sagging shoreline outside a lake and river: Z <= water_z + 0.35m rejected."""
        size = 128  # 512 m x 512 m at 4.0 m cell size
        cell = 4.0
        build = _make_build(size=size, cell=cell, elevation=105.0)
        # Lake at [100..200] x [100..200], z_water = 100.0
        # Sagging shoreline collar 0..8m outside lake ([92..208] -> cols/rows 23..52) at z = 100.25m
        build.elevations[23:53, 23:53] = 100.25
        # River running horizontally at y = 380m (x = 40..460), width=16m, z_water sloping 104->100
        # Make flooded bank strip y in [364..396] (rows 91..99) sit at z = 101.0m
        build.elevations[91:100, :] = 101.0

        lake = WaterBody(
            osm_id=6001,
            name="SagLake",
            water_type="pond",
            outer_ring=_rect_ring(100.0, 100.0, 200.0, 200.0),
            z_water=100.0,
        )
        river = RiverChannel(
            osm_id=6002,
            name="SagRiver",
            waterway_type="river",
            points=np.array([[40.0, 380.0], [460.0, 380.0]], dtype=np.float64),
            width_m=16.0,
            depth_m=2.5,
            z_water=np.array([104.0, 100.0], dtype=np.float64),
        )

        # Direct guard verification on river interpolated z_water
        guard = WaterElevationGuard([lake, river], flood_margin_m=0.35, search_radius_m=12.0)
        # At x=100 along river (s=60/420 -> z_water ~= 103.43), z=103.70 <= 103.78 -> flooded
        assert guard.is_flooded(100.0, 392.0, 103.70)
        assert not guard.is_flooded(100.0, 392.0, 105.0)
        # At lake sagging collar (x=95, y=150), z=100.35 -> flooded; z=100.36 -> dry
        assert guard.is_flooded(95.0, 150.0, 100.35)
        assert not guard.is_flooded(95.0, 150.0, 100.40)

        forest_area = VegetationArea(
            osm_id=9003,
            ring=_rect_ring(20.0, 20.0, 490.0, 490.0),
            kind="forest",
            area_m2=470.0 * 470.0,
        )
        _, stats = export_vegetation(
            [forest_area],
            build,
            level_id="test_flood",
            level_dir=tmp_path,
            rivers=[river],
            waterbodies=[lake],
            max_trees=2500,
            beamng_dir=False,
            include_groundcover=False,
            flood_margin_m=0.35,
        )
        assert stats.total_trees > 200
        assert stats.skipped_flooded > 0

        for px, py, pz, _ in _read_all_forest_points(tmp_path):
            assert not guard.is_flooded(px, py, pz), (
                f"Placed tree at ({px:.2f}, {py:.2f}, z={pz:.2f}) on flooded bank!"
            )

    def test_water_terrain_layer_names_match_default_material_order(self) -> None:
        """_WATER_TERRAIN_LAYER_NAMES matches RiverbankSoil from DEFAULT_MATERIAL_ORDER & blocks trees."""
        assert "riverbanksoil" in _WATER_TERRAIN_LAYER_NAMES
        assert "waterbed" in _WATER_TERRAIN_LAYER_NAMES
        assert "water" in _WATER_TERRAIN_LAYER_NAMES

        build = _make_build(size=64, cell=4.0, elevation=105.0)
        mat_idx = {k: i for i, k in enumerate(DEFAULT_MATERIAL_ORDER)}
        # Paint a RiverbankSoil strip at rows 20..25 (y = 80..100m)
        build.layers[20:26, :] = mat_idx["RiverbankSoil"]

        mask, ox, oy, cell = build_keepout_mask(build)
        assert bool(mask[22, 30]) is True

        ctx = _KeepoutContext(build, mask, ox, oy, cell, stats=VegetationExportStats())
        assert ctx.is_water_layer(120.0, 88.0) is True
        # Blocked even in urban_exact_mode on a 4m grid!
        assert ctx.check_point(120.0, 88.0, road_margin_m=2.0, urban_exact_mode=True) is False
        assert ctx.check_point(120.0, 140.0, road_margin_m=2.0, urban_exact_mode=True) is True


class TestRoadSidewalkBuildingAndExclusionKeepouts:
    """Verify strict geometric keepouts for roads, shoulders, sidewalks, bridges, rails, buildings, and AZS."""

    def test_trees_never_spawn_on_roads_sidewalks_buildings_railways_or_exclusion_polygons(
        self, tmp_path: Path
    ) -> None:
        build = _make_build(size=300, cell=1.0, elevation=115.0)
        road = _MockRoad(
            points=[(10.0, 80.0), (290.0, 80.0)],
            width_m=8.0,
            highway="primary",
            shoulder_width_m=1.5,
            sidewalk_width_m=2.0,
        )
        bridge = _MockRoad(
            points=[(10.0, 140.0), (290.0, 140.0)],
            width_m=10.0,
            highway="secondary",
            bridge=True,
        )
        rail = _MockRail(points=[(10.0, 210.0), (290.0, 210.0)], width_m=4.0)
        building = BuildingFootprint(
            osm_id=301,
            ring=_rect_ring(40.0, 20.0, 75.0, 50.0),
            klass="apartments",
            height_m=15.0,
            levels=5.0,
            name="House 1",
            area_m2=1050.0,
            height_source="default",
        )
        sidewalk = box(20.0, 92.0, 280.0, 95.0)
        azs_pad = box(110.0, 20.0, 155.0, 55.0)
        playground = box(175.0, 20.0, 210.0, 52.0)
        parking_lot = box(225.0, 20.0, 275.0, 55.0)

        forest_area = VegetationArea(
            osm_id=9100,
            ring=_rect_ring(10.0, 10.0, 290.0, 290.0),
            kind="forest",
            area_m2=280.0 * 280.0,
        )
        explicit_pts = [
            TreePoint(osm_id=1, xy=(130.0, 38.0)),  # inside AZS pad
            TreePoint(osm_id=2, xy=(190.0, 35.0)),  # inside playground
            TreePoint(osm_id=3, xy=(250.0, 38.0)),  # inside parking lot
            TreePoint(osm_id=4, xy=(150.0, 80.0)),  # road centerline
            TreePoint(osm_id=5, xy=(150.0, 86.5)),  # inside road shoulder+sidewalk (4+1.5+2=7.5m)
            TreePoint(osm_id=6, xy=(150.0, 93.5)),  # inside explicit sidewalk geom
            TreePoint(osm_id=7, xy=(55.0, 35.0)),   # inside building
            TreePoint(osm_id=8, xy=(150.0, 210.0)), # on railway
            TreePoint(osm_id=9, xy=(150.0, 265.0)), # clear forest upland
        ]

        _, stats = export_vegetation(
            [forest_area],
            build,
            level_id="test_keepout",
            level_dir=tmp_path,
            roads=[road, bridge],
            railways=[rail],
            buildings=[building],
            tree_points=explicit_pts,
            urban_hardscape_geoms=[sidewalk],
            exclusion_polygons=[azs_pad, playground, parking_lot],
            exclusion_margin_m=1.0,
            max_trees=2500,
            beamng_dir=False,
            include_groundcover=False,
        )
        assert stats.total_trees > 150
        assert stats.skipped_exclusion > 0

        road_line = LineString(road.points)
        bridge_line = LineString(bridge.points)
        rail_line = LineString(rail.points)
        bld_poly = Polygon(building.ring)

        for px, py, _, _ in _read_all_forest_points(tmp_path):
            pt = Point(px, py)
            # Must clear road carriageway (4m) + shoulder (1.5m) + sidewalk (2.0m) + margin
            assert pt.distance(road_line) >= 7.5 - 1e-6
            assert pt.distance(bridge_line) >= 5.0 + 6.0
            assert pt.distance(rail_line) >= 4.5 - 1e-6
            assert pt.distance(bld_poly) >= 2.0 - 1e-6
            assert pt.distance(sidewalk) >= 0.9 - 1e-6
            for excl in (azs_pad, playground, parking_lot):
                assert pt.distance(excl) >= 1.0 - 1e-6


class TestGroundCoverExclusionsAndAntiBleed:
    """Verify GroundCover excludes RiverbankSoil/hardscape/verge/water and prevents edge bleed."""

    def test_groundcover_excludes_riverbank_water_road_verge_and_hardscape(self) -> None:
        required_excluded = {
            "RiverbankSoil",
            "Asphalt",
            "Asphalt_worn",
            "Concrete",
            "Sidewalk",
            "RoadShoulder",
            "RoadVerge",
            "UrbanHardscape",
            "Gravel",
            "Water",
            "WaterBed",
            "Bridge",
            "AZS",
            "Parking",
        }
        assert required_excluded.issubset(EXCLUDED_TERRAIN_LAYERS)

        mats = [
            *DEFAULT_MATERIAL_ORDER,
            "Sidewalk",
            "RoadShoulder",
            "RoadVerge",
            "UrbanHardscape",
            "Water",
            "WaterBed",
            "AZS",
            "Parking",
        ]
        linked_shapes = {
            k: f"/levels/lvl/art/shapes/linked/east_coast_usa/{k}.dae"
            for k in LINKED_GROUNDCOVER_SHAPES
        }
        objs = build_groundcover_objects(
            "lvl",
            terrain_materials=mats,
            linked_shapes=linked_shapes,
            season="summer",
        )
        assert len(objs) == 8

        for obj in objs:
            for slot in obj["Types"]:
                lyr = slot.get("layer")
                if lyr is None:
                    continue
                assert lyr not in EXCLUDED_TERRAIN_LAYERS, (
                    f"Excluded layer {lyr!r} leaked into {obj['name']}"
                )
                assert lyr != "RiverbankSoil"
                if lyr == "UrbanTurf":
                    assert slot["clumpRadius"] <= 0.16
                    assert slot.get("clumpExponent", 1.0) >= 2.0
                    assert slot["maxSlope"] <= 30.0
                    assert slot["sizeMax"] <= 0.085
                elif lyr == "Grass":
                    assert slot["clumpRadius"] <= 0.18
                    assert slot.get("clumpExponent", 1.0) >= 1.8
                    assert slot["sizeMax"] <= 0.115


class TestSeasonalHooksAndBeamNG041Water:
    """Verify seasonal palettes across forest, groundcover, and BeamNG 0.41 water export."""

    @pytest.mark.parametrize("season", VALID_SEASONS)
    def test_all_four_seasons_resolve_cleanly(self, season: str, tmp_path: Path) -> None:
        f_pal = resolve_forest_season_palette(season)
        g_prof = resolve_groundcover_season_profile(season)
        w_prof = resolve_water_visual_profile(season)

        assert f_pal.season == season
        assert f_pal.snow_anywhere_compatible is True
        assert g_prof.season == season
        assert g_prof.snow_anywhere_compatible is True
        assert w_prof.season == season

        f_mats = build_forest_materials_json(season=season)
        assert "Birch_Leaves_01" in f_mats
        assert f_mats["Birch_Leaves_01"]["groundType"] == "LEAVES_THIN"
        assert f_mats["Birch_Bark_01"]["groundType"] == "WOOD"

        g_mats = build_groundcover_materials_json(season=season)
        assert "m_grass_green_short_01" in g_mats
        assert g_mats["m_grass_green_short_01"]["groundType"] == "GRASS"

        objs, stats = export_groundcover("lvl", tmp_path / season, season=season)
        assert stats.layers == len(objs)
        if season == "winter":
            names = {o["name"] for o in objs}
            assert "gc_wildflowers" not in names
            assert "gc_meadow_grass_close" not in names
            assert "gc_forest_undergrowth" not in names
        else:
            assert len(objs) >= 7

    def test_unknown_season_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unsupported"):
            resolve_forest_season_palette("monsoon")
        with pytest.raises(ValueError, match="Unsupported"):
            resolve_groundcover_season_profile("monsoon")
        with pytest.raises(ValueError, match="Unsupported"):
            resolve_water_visual_profile("monsoon")

    def test_autumn_and_winter_tint_foliage_materials_distinctly(self) -> None:
        summer = build_forest_materials_json(season="summer")
        autumn = build_forest_materials_json(season="autumn")
        winter = build_forest_materials_json(season="winter")

        s_birch = summer["Birch_Leaves_01"]["Stages"][0]["baseColorFactor"]
        a_birch = autumn["Birch_Leaves_01"]["Stages"][0]["baseColorFactor"]
        w_birch = winter["Birch_Leaves_01"]["Stages"][0]["baseColorFactor"]
        # Autumn birch shifts golden (much lower blue channel than summer)
        assert a_birch[2] < s_birch[2] * 0.6
        # Winter birch is cool/desaturated compared to summer
        assert w_birch[1] < s_birch[1] * 0.85

    def test_water_export_includes_verified_041_optical_fields(self) -> None:
        for path in VERIFIED_WATER_TEXTURES.values():
            assert path.startswith("/assets/materials/tileable/water/")

        ch = RiverChannel(
            osm_id=10,
            name="Uvod",
            waterway_type="river",
            points=np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64),
            width_m=25.0,
            depth_m=2.5,
            z_water=np.array([102.0, 101.5], dtype=np.float64),
        )
        river_obj = build_river_object("lvl", ch, season="summer")
        assert 0.1 <= river_obj["clarity"] <= 0.8
        assert river_obj["distortFullDepth"] > 0.0
        assert river_obj["viscosity"] > 0.0
        assert len(river_obj["underwaterColor"]) == 4

        wb = WaterBody(
            osm_id=20,
            name="Pond",
            water_type="pond",
            outer_ring=_rect_ring(0.0, 0.0, 50.0, 50.0),
            z_water=100.0,
        )
        block_winter = build_water_block_object("lvl", wb, season="winter")
        block_summer = build_water_block_object("lvl", wb, season="summer")
        assert block_winter["baseColor"] != block_summer["baseColor"]
        assert block_winter["reflectivity"] > block_summer["reflectivity"]


class TestSharedSpatialKeepoutIndexAndWaterExtract:
    """Verify world_constraints.SpatialKeepoutIndex and island-aware water extraction."""

    def test_spatial_keepout_index_all_categories(self) -> None:
        lake = WaterBody(
            osm_id=1,
            name="Lake",
            water_type="lake",
            outer_ring=_rect_ring(0.0, 0.0, 100.0, 100.0),
            inner_rings=[_rect_ring(30.0, 30.0, 70.0, 70.0)],
            z_water=100.0,
        )
        road = _MockRoad(points=[(150.0, 0.0), (150.0, 200.0)], width_m=8.0)
        bridge = _MockRoad(points=[(200.0, 0.0), (200.0, 200.0)], width_m=8.0, bridge=True)
        rail = _MockRail(points=[(250.0, 0.0), (250.0, 200.0)])
        azs = box(300.0, 20.0, 340.0, 60.0)
        playground = box(300.0, 80.0, 330.0, 110.0)
        parking = box(300.0, 130.0, 340.0, 160.0)
        sight = Polygon([(145.0, 100.0), (165.0, 100.0), (145.0, 120.0)])

        idx = SpatialKeepoutIndex.from_scene(
            water=[lake],
            roads=[road, bridge],
            railways=[rail],
            buildings=[_rect_ring(360.0, 20.0, 390.0, 50.0)],
            sidewalks=[box(156.0, 10.0, 160.0, 190.0)],
            azs_sites=[azs],
            playgrounds=[playground],
            parking_sites=[parking],
            sightlines=[sight],
            exclusion_polygons=[box(400.0, 20.0, 420.0, 40.0)],
        )

        assert idx.check_point(15.0, 50.0, z=105.0) == (False, KeepoutCategory.WATER)
        assert idx.check_point(50.0, 50.0, z=105.0) == (True, None)  # dry island center
        assert idx.check_point(50.0, 50.0, z=100.2) == (False, KeepoutCategory.FLOODED_BANK)
        assert idx.check_point(150.0, 50.0) == (False, KeepoutCategory.ROAD)
        assert idx.check_point(200.0, 50.0) == (False, KeepoutCategory.BRIDGE)
        assert idx.check_point(250.0, 50.0) == (False, KeepoutCategory.RAILWAY)
        assert idx.check_point(375.0, 35.0) == (False, KeepoutCategory.BUILDING)
        assert idx.check_point(320.0, 40.0) == (False, KeepoutCategory.AZS)
        assert idx.check_point(315.0, 95.0) == (False, KeepoutCategory.PLAYGROUND)
        assert idx.check_point(320.0, 145.0) == (False, KeepoutCategory.PARKING)
        assert idx.check_point(410.0, 30.0) == (False, KeepoutCategory.EXCLUSION)
        assert idx.check_point(480.0, 180.0, z=115.0) == (True, None)

        xs = np.array([15.0, 50.0, 50.0, 320.0, 480.0])
        ys = np.array([50.0, 50.0, 50.0, 40.0, 180.0])
        zs = np.array([105.0, 105.0, 100.2, 110.0, 115.0])
        assert idx.filter_points(xs, ys, zs=zs).tolist() == [False, True, False, False, True]

        violations = idx.find_violations(np.column_stack((xs, ys)), zs=zs)
        assert [v.category for v in violations] == [
            KeepoutCategory.WATER,
            KeepoutCategory.FLOODED_BANK,
            KeepoutCategory.AZS,
        ]
        assert idx.summary()["water"] >= 1

    def test_lake_elevation_excludes_high_island_and_extracts_riverbank_multipolygon(self) -> None:
        bbox = BBox(west=40.5, south=56.8, east=41.5, north=57.2)
        proj = make_projection(bbox, origin_lon=40.97, origin_lat=57.0)

        outer = _rect_ring(0.0, 0.0, 200.0, 200.0)
        island = _rect_ring(40.0, 40.0, 160.0, 160.0)

        class _IslandDem:
            def sample_world_array(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
                in_island = (xs >= 40.0) & (xs <= 160.0) & (ys >= 40.0) & (ys <= 160.0)
                return np.where(in_island, 150.0, 100.0)

        z_lake = compute_lake_water_elevation(outer, proj, _IslandDem(), inner_rings=[island])
        assert z_lake == pytest.approx(100.0, abs=0.5)

        # Also verify multipolygon waterway=riverbank extraction & dry filter
        world_pts = [
            (0.0, 0.0), (200.0, 0.0), (200.0, 200.0), (0.0, 200.0),
            (60.0, 60.0), (140.0, 60.0), (140.0, 140.0), (60.0, 140.0),
        ]
        xs = np.array([p[0] for p in world_pts])
        ys = np.array([p[1] for p in world_pts])
        lons, lats = proj.world_to_geo_array(xs, ys)
        nodes = {i + 1: OsmNode(i + 1, float(lons[i]), float(lats[i])) for i in range(len(world_pts))}
        ways = {
            1: OsmWay(1, (1, 2, 3, 4, 1), tags={}),
            2: OsmWay(2, (5, 6, 7, 8, 5), tags={}),
        }
        relations = {
            10: OsmRelation(
                10,
                members=(("way", 1, "outer"), ("way", 2, "inner")),
                tags={"type": "multipolygon", "waterway": "riverbank", "name": "WideUvod"},
            ),
            11: OsmRelation(
                11,
                members=(("way", 1, "outer"),),
                tags={"type": "multipolygon", "natural": "water", "intermittent": "yes"},
            ),
        }
        net = extract_water(OsmData(nodes=nodes, ways=ways, relations=relations), proj, _IslandDem())
        assert len(net.water_bodies) == 1
        wb = net.water_bodies[0]
        assert wb.name == "WideUvod"
        assert len(wb.inner_rings) == 1
        assert wb.water_z == pytest.approx(100.0, abs=0.5)
