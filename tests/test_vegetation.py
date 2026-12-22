"""Tests for vegetation extraction and BeamNG .forest4 export.

Verifies:
1. OpenStreetMap extraction of wood, scrub, and meadow (both closed ways and
   multipolygon relations with inner clearings);
2. Fast 2D keep-out mask rasterization against roads, rail, water, and buildings;
3. Deterministic tree placement with PCG64(osm_id);
4. Central Russian species mix referencing stock BeamNG meshes by path;
5. Valid managedItemData.json and art/forest/main.materials.json;
6. Scene integration (theForest and ForestWindEmitter objects).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from ivanovo2beam.buildings.footprints import BuildingFootprint
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData, OsmRelation, OsmWay
from ivanovo2beam.vegetation.extract import (
    SCRUB_TAGS,
    TreePoint,
    VegetationArea,
    extract_vegetation,
)
from ivanovo2beam.vegetation.forest import (
    LINKED_SPECIES_DATA,
    SPECIES_DATA,
    STOCK_TREE_MATERIALS,
    build_forest_materials_json,
    build_keepout_mask,
    build_managed_item_data_json,
    discover_beamng_dir,
    export_vegetation,
)
from ivanovo2beam.vegetation.worldcover import WC_CROPS, WC_TREES, worldcover_tile_name

BBOX = BBox(west=39.0, south=56.1, east=43.2, north=57.8)


@pytest.fixture(scope="module")
def projection():
    return make_projection(BBOX, origin_lon=40.97393, origin_lat=56.99987)


def rectangle(width: float, height: float, x: float = 0.0, y: float = 0.0) -> np.ndarray:
    """Return a closed, counter-clockwise rectangular ring."""
    return np.array(
        [
            [x, y],
            [x + width, y],
            [x + width, y + height],
            [x, y + height],
            [x, y],
        ],
        dtype=np.float64,
    )


def _make_osm(projection, shapes):
    """Build OsmData, sharing node ids between coincident coordinates."""
    nodes: dict[int, tuple[float, float]] = {}
    node_ids: dict[tuple[float, float], int] = {}
    ways: list[OsmWay] = []
    next_id = 1
    for osm_id, (coords, tags) in enumerate(shapes, start=1):
        refs = []
        for x, y in coords:
            key = (round(float(x), 6), round(float(y), 6))
            if key not in node_ids:
                lon, lat = projection.world_to_geo(x, y)
                nodes[next_id] = (lon, lat)
                node_ids[key] = next_id
                next_id += 1
            refs.append(node_ids[key])
        ways.append(OsmWay(id=osm_id, nodes=tuple(refs), tags=dict(tags)))
    return OsmData(nodes=nodes, node_tags={}, ways=ways, relations=[], source="test")


class _MockBuild:
    """Mock terrain build for ground elevation sampling."""

    def __init__(self, size: int = 512, elevation: float = 125.0) -> None:
        self.elevations = np.full((size, size), elevation, dtype=np.float32)
        self.origin_x = 0.0
        self.origin_y = 0.0
        self.cell_size_m = 2.0


class TestVegetationExtraction:
    def test_extract_wood_and_forest(self, projection) -> None:
        shapes = [
            (rectangle(200.0, 150.0, 0.0, 0.0).tolist(), {"natural": "wood", "name": "Beryozovaya Roshcha"}),
            (rectangle(300.0, 200.0, 500.0, 0.0).tolist(), {"landuse": "forest"}),
        ]
        osm = _make_osm(projection, shapes)
        areas, stats = extract_vegetation(osm, projection)

        assert len(areas) == 2
        assert stats.forest_areas == 2
        assert all(a.kind == "forest" for a in areas)
        assert areas[0].name == "Beryozovaya Roshcha"
        assert areas[0].area_m2 == pytest.approx(30000.0, rel=1e-2)

    def test_extract_scrub_and_meadow(self, projection) -> None:
        shapes = [
            (rectangle(80.0, 60.0, 0.0, 0.0).tolist(), {"natural": "scrub"}),
            (rectangle(120.0, 100.0, 200.0, 0.0).tolist(), {"landuse": "meadow"}),
            (rectangle(100.0, 80.0, 400.0, 0.0).tolist(), {"landuse": "grass"}),
        ]
        osm = _make_osm(projection, shapes)
        areas, stats = extract_vegetation(osm, projection)

        assert len(areas) == 3
        assert stats.scrub_areas == 1
        assert stats.meadow_areas == 2

    def test_multipolygon_with_inner_clearing(self, projection) -> None:
        outer = rectangle(400.0, 300.0, 0.0, 0.0).tolist()
        inner = rectangle(100.0, 100.0, 150.0, 100.0).tolist()

        osm = _make_osm(projection, [(outer, {}), (inner, {})])
        osm.relations.append(
            OsmRelation(
                id=55,
                members=(("way", 1, "outer"), ("way", 2, "inner")),
                tags={"type": "multipolygon", "natural": "wood"},
            )
        )
        areas, stats = extract_vegetation(osm, projection)

        assert stats.relations == 1
        assert len(areas) == 1
        a = areas[0]
        assert a.kind == "forest"
        assert len(a.holes) == 1
        # Net area: 400*300 - 100*100 = 120,000 - 10,000 = 110,000 m2
        assert a.area_m2 == pytest.approx(110000.0, rel=1e-2)

    def test_tiny_areas_are_skipped(self, projection) -> None:
        shapes = [(rectangle(5.0, 5.0).tolist(), {"natural": "wood"})]  # 25 m2 < 100 m2
        osm = _make_osm(projection, shapes)
        areas, stats = extract_vegetation(osm, projection, min_area_m2=100.0)

        assert len(areas) == 0
        assert stats.skipped_area == 1

    def test_clip_bounds_filter(self, projection) -> None:
        shapes = [
            (rectangle(100.0, 100.0, 50.0, 50.0).tolist(), {"natural": "wood"}),
            (rectangle(100.0, 100.0, 5000.0, 5000.0).tolist(), {"natural": "wood"}),
        ]
        osm = _make_osm(projection, shapes)
        areas, stats = extract_vegetation(
            osm, projection, clip_bounds=(0.0, 0.0, 500.0, 500.0)
        )

        assert len(areas) == 1
        assert stats.skipped_invalid == 0

    def test_clip_bounds_clips_straddling_polygon(self, projection) -> None:
        # Large forest from x=400..1200 (centroid x=800 is outside clip_bounds [0..500])
        shapes = [
            (rectangle(800.0, 200.0, 400.0, 50.0).tolist(), {"natural": "wood"}),
        ]
        osm = _make_osm(projection, shapes)
        areas, stats = extract_vegetation(
            osm, projection, clip_bounds=(0.0, 0.0, 500.0, 500.0)
        )

        assert len(areas) == 1
        assert stats.skipped_invalid == 0
        # Clipped overlap is [400..500] x [50..250] = 20,000 m2
        assert areas[0].area_m2 == pytest.approx(20000.0, rel=1e-2)
        assert areas[0].bounds[2] <= 500.0 + 1e-6

    def test_multipolygon_inner_clearing_tagged_meadow_extracted(self, projection) -> None:
        outer = rectangle(400.0, 300.0, 0.0, 0.0).tolist()
        inner = rectangle(100.0, 100.0, 150.0, 100.0).tolist()

        osm = _make_osm(projection, [(outer, {}), (inner, {"landuse": "meadow"})])
        osm.relations.append(
            OsmRelation(
                id=56,
                members=(("way", 1, "outer"), ("way", 2, "inner")),
                tags={"type": "multipolygon", "natural": "wood"},
            )
        )
        areas, stats = extract_vegetation(osm, projection)

        assert stats.forest_areas == 1
        assert stats.meadow_areas == 1
        forest = next(a for a in areas if a.kind == "forest")
        assert len(forest.holes) == 1
        # Hole ring must be clockwise (negative signed area)
        h = forest.holes[0]
        signed_area = float(0.5 * np.sum(h[:-1, 0] * h[1:, 1] - h[1:, 0] * h[:-1, 1]))
        assert signed_area < 0

    def test_multipolygon_nested_island_does_not_steal_clearing(self, projection) -> None:
        outer_big = rectangle(500.0, 500.0, 0.0, 0.0).tolist()
        inner_clearing = rectangle(300.0, 300.0, 100.0, 100.0).tolist()
        outer_island = rectangle(100.0, 100.0, 200.0, 200.0).tolist()

        osm = _make_osm(
            projection, [(outer_big, {}), (inner_clearing, {}), (outer_island, {})]
        )
        osm.relations.append(
            OsmRelation(
                id=57,
                members=(
                    ("way", 1, "outer"),
                    ("way", 2, "inner"),
                    ("way", 3, "outer"),
                ),
                tags={"type": "multipolygon", "natural": "wood"},
            )
        )
        areas, _ = extract_vegetation(osm, projection)

        assert len(areas) == 2
        total = sum(a.area_m2 for a in areas)
        # 500*500 - 300*300 + 100*100 = 170,000 m2
        assert total == pytest.approx(170000.0, rel=1e-2)

    def test_linear_tree_row_extracted_as_tree_row_not_scrub(self, projection) -> None:
        # Unclosed linear way with natural=tree_row must yield tree_rows, never scrub
        assert "tree_row" not in SCRUB_TAGS
        pts = [(0.0, 50.0), (100.0, 50.0)]
        osm = _make_osm(projection, [(pts, {"natural": "tree_row", "leaf_type": "broadleaved"})])
        areas, stats = extract_vegetation(osm, projection)

        assert len(areas) == 0
        assert stats.scrub_areas == 0
        assert stats.tree_rows == 1
        assert len(areas.tree_rows) == 1
        osm_id, pts_xy, leaf_type = areas.tree_rows[0]
        assert osm_id == 1
        assert leaf_type == "broadleaved"
        assert pts_xy.shape == (2, 2)
        assert pts_xy[0, 0] == pytest.approx(0.0, abs=1e-3)
        assert pts_xy[1, 0] == pytest.approx(100.0, abs=1e-3)

    def test_extract_tree_points_and_urban_green_polygons(self, projection) -> None:
        shapes = [
            (rectangle(80.0, 60.0, 20.0, 20.0).tolist(), {"leisure": "park", "name": "Skver"}),
            (rectangle(40.0, 40.0, 140.0, 20.0).tolist(), {"leisure": "garden"}),
            (rectangle(50.0, 50.0, 220.0, 20.0).tolist(), {"landuse": "village_green"}),
        ]
        osm = _make_osm(projection, shapes)
        # Add 3 natural=tree point nodes (one outside clip_bounds)
        tree_coords = [
            (9001, (50.0, 50.0), {"natural": "tree", "leaf_type": "broadleaved", "height": "14 m"}),
            (9002, (160.0, 50.0), {"natural": "tree", "leaf_cycle": "evergreen"}),
            (9003, (900.0, 900.0), {"natural": "tree"}),
        ]
        for nid, (wx, wy), tags in tree_coords:
            osm.nodes[nid] = projection.world_to_geo(wx, wy)
            osm.node_tags[nid] = tags

        areas, stats = extract_vegetation(
            osm, projection, clip_bounds=(0.0, 0.0, 400.0, 400.0)
        )

        assert len(areas) == 3
        assert stats.park_areas == 2
        assert stats.meadow_areas == 1
        assert stats.urban_green_areas == 3
        assert stats.tree_points == 2
        assert len(areas.tree_points) == 2

        parks = [a for a in areas if a.kind == "park"]
        assert len(parks) == 2
        assert all(p.is_urban_green for p in parks)
        vg = next(a for a in areas if a.kind == "meadow")
        assert vg.is_urban_green is True

        tp_by_id = {tp.osm_id: tp for tp in areas.tree_points}
        assert set(tp_by_id) == {9001, 9002}
        assert tp_by_id[9001].leaf_type == "broadleaved"
        assert tp_by_id[9001].height_m == pytest.approx(14.0)
        assert tp_by_id[9002].leaf_type == "needleleaved"
        assert tp_by_id[9002].height_m is None

    def test_extract_farmland_and_multipolygon_landuse_holes(self, projection) -> None:
        outer_farm = rectangle(500.0, 400.0, 0.0, 0.0).tolist()
        inner_copse = rectangle(100.0, 100.0, 200.0, 150.0).tolist()
        osm = _make_osm(projection, [(outer_farm, {}), (inner_copse, {"landuse": "forest"})])
        osm.relations.append(
            OsmRelation(
                id=88,
                members=(("way", 1, "outer"), ("way", 2, "inner")),
                tags={"type": "multipolygon", "landuse": "farmland"},
            )
        )
        areas, stats = extract_vegetation(osm, projection)

        assert stats.farmland_areas == 1
        assert stats.forest_areas == 1
        farm = next(a for a in areas if a.kind == "farmland")
        assert len(farm.holes) == 1
        poly = farm.to_polygon()
        assert poly.area == pytest.approx(500.0 * 400.0 - 100.0 * 100.0, rel=1e-2)


class TestKeepoutMask:
    @dataclass
    class _MockRoad:
        points: list[tuple[float, float]] = field(default_factory=list)
        width_m: float = 8.0

    def test_keepout_mask_burns_roads_and_buildings(self) -> None:
        build = _MockBuild(size=256, elevation=100.0)

        # Mock road across y = 100m
        road = self._MockRoad(points=[(0.0, 100.0), (500.0, 100.0)], width_m=8.0)

        # Mock building at (200, 200) to (250, 250)
        ring = rectangle(50.0, 50.0, 200.0, 200.0)
        bld = BuildingFootprint(
            osm_id=1,
            ring=ring,
            klass="house",
            height_m=6.0,
            levels=2.0,
            name="",
            area_m2=2500.0,
            height_source="default",
        )

        mask, ox, oy, cell = build_keepout_mask(
            build, roads=[road], buildings=[bld]
        )

        # Point on the road should be masked (True)
        road_col = round((100.0 - ox) / cell)
        road_row = round((100.0 - oy) / cell)
        assert bool(mask[road_row, road_col]) is True

        # Point inside building and 1.5m outside wall (2m buffer) should be masked (True)
        bld_col = round((225.0 - ox) / cell)
        bld_row = round((225.0 - oy) / cell)
        assert bool(mask[bld_row, bld_col]) is True
        eave_col = round((199.0 - ox) / cell)
        eave_row = round((225.0 - oy) / cell)
        assert bool(mask[eave_row, eave_col]) is True

        # Point in open meadow should NOT be masked (False)
        open_col = round((350.0 - ox) / cell)
        open_row = round((350.0 - oy) / cell)
        assert bool(mask[open_row, open_col]) is False

    def test_keepout_mask_handles_none_build_attrs(self) -> None:
        class _NullAttrBuild:
            elevations = np.zeros((128, 128), dtype=np.float32)
            origin_x = None
            origin_y = None
            cell_size_m = None

        mask, ox, oy, cell = build_keepout_mask(_NullAttrBuild())
        assert mask.shape == (128, 128)
        assert ox == 0.0
        assert oy == 0.0
        assert cell == 1.0

    @pytest.mark.parametrize("use_rasterio", [True, False])
    def test_keepout_mask_pure_numpy_fallback(
        self, monkeypatch: pytest.MonkeyPatch, use_rasterio: bool
    ) -> None:
        import ivanovo2beam.vegetation.forest as forest_mod

        monkeypatch.setattr(forest_mod, "_HAS_PIL", False)
        if not use_rasterio:
            monkeypatch.setattr(forest_mod, "_HAS_RASTERIO", False)
        build = _MockBuild(size=256, elevation=100.0)

        road = self._MockRoad(points=[(0.0, 100.0), (500.0, 100.0)], width_m=8.0)
        ring = rectangle(50.0, 50.0, 200.0, 200.0)
        bld = BuildingFootprint(
            osm_id=1,
            ring=ring,
            klass="house",
            height_m=6.0,
            levels=2.0,
            name="",
            area_m2=2500.0,
            height_source="default",
        )

        mask, ox, oy, cell = build_keepout_mask(
            build, roads=[road], buildings=[bld]
        )

        road_col = round((100.0 - ox) / cell)
        road_row = round((100.0 - oy) / cell)
        assert bool(mask[road_row, road_col]) is True

        bld_col = round((225.0 - ox) / cell)
        bld_row = round((225.0 - oy) / cell)
        assert bool(mask[bld_row, bld_col]) is True

        open_col = round((350.0 - ox) / cell)
        open_row = round((350.0 - oy) / cell)
        assert bool(mask[open_row, open_col]) is False


class TestForestExport:
    @dataclass
    class _MockRoad:
        points: list[tuple[float, float]] = field(default_factory=list)
        width_m: float = 7.0
        highway: str = ""

    def _vegetation_areas(self) -> list[VegetationArea]:
        return [
            VegetationArea(
                osm_id=1001,
                ring=rectangle(250.0, 200.0, 50.0, 50.0),
                kind="forest",
                area_m2=50000.0,
                name="Sosnovy Bor",
            ),
            VegetationArea(
                osm_id=1002,
                ring=rectangle(150.0, 100.0, 350.0, 50.0),
                kind="scrub",
                area_m2=15000.0,
            ),
        ]

    def test_deterministic_placement(self, tmp_path: Path) -> None:
        build = _MockBuild(size=512)
        areas = self._vegetation_areas()

        _, stats1 = export_vegetation(
            areas, build, level_id="lvl", level_dir=tmp_path / "run1"
        )
        _, stats2 = export_vegetation(
            areas, build, level_id="lvl", level_dir=tmp_path / "run2"
        )

        assert stats1.total_trees == stats2.total_trees
        assert stats1.by_species == stats2.by_species

        # Check identical content in generated .forest4.json files
        for sp_key in stats1.by_species:
            f1 = tmp_path / "run1" / "forest" / f"{sp_key}.forest4.json"
            f2 = tmp_path / "run2" / "forest" / f"{sp_key}.forest4.json"
            assert f1.read_bytes() == f2.read_bytes()

    def test_keepout_prevents_trees_on_roads(self, tmp_path: Path) -> None:
        build = _MockBuild(size=512)
        areas = [
            VegetationArea(
                osm_id=2001,
                ring=rectangle(200.0, 200.0, 50.0, 50.0),
                kind="forest",
                area_m2=40000.0,
            )
        ]
        # Road passing directly through the middle of the forest along y = 150
        road = self._MockRoad(points=[(0.0, 150.0), (300.0, 150.0)], width_m=8.0)

        export_vegetation(
            areas, build, level_id="lvl", level_dir=tmp_path, roads=[road]
        )

        forest_dir = tmp_path / "forest"
        for json_file in forest_dir.glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                pos = item["pos"]
                # Road corridor is along y = 150; trees must maintain clearance
                # Clearance: width (8) + shoulders (6) = 14m -> +/- 7m minimum
                dist_to_road = abs(pos[1] - 150.0)
                assert dist_to_road >= 4.0

    def test_species_mix_includes_central_russian_flora(self, tmp_path: Path) -> None:
        build = _MockBuild(size=512)
        areas = [
            VegetationArea(
                osm_id=3001,
                ring=rectangle(400.0, 400.0, 50.0, 50.0),
                kind="forest",
                area_m2=160000.0,
            )
        ]
        _, stats = export_vegetation(
            areas, build, level_id="lvl", level_dir=tmp_path, target_density_trees_per_ha=150.0
        )

        assert stats.total_trees > 50
        species = stats.by_species

        # Check Birch (aspen / birch meshes)
        birch_count = sum(species.get(k, 0) for k in species if "aspen" in k)
        assert birch_count > 0

        # Check Beech
        beech_count = sum(species.get(k, 0) for k in species if "beech" in k)
        assert beech_count > 0

    def test_corridor_proximity_prioritizes_roadside_forest(self, tmp_path: Path) -> None:
        build = _MockBuild(size=1024)  # 2048m extent at cell_size_m=2.0
        road = self._MockRoad(points=[(0.0, 100.0), (500.0, 100.0)], width_m=8.0)
        areas = [
            # Huge far-off forest (> 1km away from road)
            VegetationArea(
                osm_id=3101,
                ring=rectangle(600.0, 600.0, 1200.0, 1200.0),
                kind="forest",
                area_m2=360000.0,
            ),
            # Smaller roadside forest (borders y=100 road corridor)
            VegetationArea(
                osm_id=3102,
                ring=rectangle(200.0, 200.0, 100.0, 100.0),
                kind="forest",
                area_m2=40000.0,
            ),
        ]
        _, stats = export_vegetation(
            areas, build, level_id="lvl", level_dir=tmp_path, roads=[road], max_trees=300
        )
        assert stats.total_trees == 300
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                pos = json.loads(line)["pos"]
                assert 100.0 <= pos[0] <= 300.0
                assert 100.0 <= pos[1] <= 300.0

    def test_stale_forest4_files_removed(self, tmp_path: Path) -> None:
        forest_dir = tmp_path / "forest"
        forest_dir.mkdir(parents=True, exist_ok=True)
        stale_file = forest_dir / "scots_pine.forest4.json"
        stale_file.write_text('{"type":"scots_pine"}\n', encoding="utf-8")

        build = _MockBuild(size=512)
        areas = self._vegetation_areas()
        export_vegetation(areas, build, level_id="lvl", level_dir=tmp_path)

        assert not stale_file.exists()

    def test_priority_highways_ranked_ahead_of_tracks(self, tmp_path: Path) -> None:
        build = _MockBuild(size=1024)  # 2048m extent
        track = self._MockRoad(
            points=[(1100.0, 1200.0), (1900.0, 1200.0)], width_m=4.0, highway="track"
        )
        trunk = self._MockRoad(
            points=[(0.0, 100.0), (500.0, 100.0)], width_m=10.0, highway="trunk"
        )
        areas = [
            VegetationArea(
                osm_id=3201,
                ring=rectangle(600.0, 600.0, 1200.0, 1200.0),
                kind="forest",
                area_m2=360000.0,
            ),
            VegetationArea(
                osm_id=3202,
                ring=rectangle(200.0, 200.0, 100.0, 100.0),
                kind="forest",
                area_m2=40000.0,
            ),
        ]
        _, stats = export_vegetation(
            areas,
            build,
            level_id="lvl",
            level_dir=tmp_path,
            roads=[track, trunk],
            max_trees=250,
            include_shelterbelts=False,
        )
        assert stats.total_trees == 250
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                pos = json.loads(line)["pos"]
                assert 100.0 <= pos[0] <= 300.0
                assert 100.0 <= pos[1] <= 300.0

    def test_two_pass_allocation_avoids_mega_forest_starvation(self, tmp_path: Path) -> None:
        build = _MockBuild(size=1024)
        highway = self._MockRoad(
            points=[(0.0, 100.0), (1800.0, 100.0)], width_m=10.0, highway="primary"
        )
        areas = [
            # Mega forest along highway (> 4000 target trees)
            VegetationArea(
                osm_id=3301,
                ring=rectangle(600.0, 600.0, 100.0, 100.0),
                kind="forest",
                area_m2=360000.0,
            ),
            # Smaller roadside forest further down the same highway
            VegetationArea(
                osm_id=3302,
                ring=rectangle(200.0, 200.0, 1000.0, 100.0),
                kind="forest",
                area_m2=40000.0,
            ),
        ]
        _, stats = export_vegetation(
            areas,
            build,
            level_id="lvl",
            level_dir=tmp_path,
            roads=[highway],
            max_trees=500,
            include_shelterbelts=False,
        )
        assert stats.total_trees == 500
        mega_count = 0
        small_count = 0
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                pos = json.loads(line)["pos"]
                if pos[0] < 800.0:
                    mega_count += 1
                else:
                    small_count += 1
        assert mega_count == 300
        assert small_count == 200

    def test_forest_prioritized_over_meadow_in_budget(self, tmp_path: Path) -> None:
        build = _MockBuild(size=512)
        areas = [
            # Huge meadow listed first
            VegetationArea(
                osm_id=4001,
                ring=rectangle(500.0, 500.0, 50.0, 50.0),
                kind="meadow",
                area_m2=250000.0,
            ),
            # Smaller forest listed second
            VegetationArea(
                osm_id=4002,
                ring=rectangle(200.0, 200.0, 600.0, 50.0),
                kind="forest",
                area_m2=40000.0,
            ),
        ]
        _, stats = export_vegetation(
            areas, build, level_id="lvl", level_dir=tmp_path, max_trees=400
        )
        assert stats.total_trees == 400
        # All placed instances must be inside the forest [600..800] x [50..250]
        forest_dir = tmp_path / "forest"
        for json_file in forest_dir.glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                pos = json.loads(line)["pos"]
                assert 600.0 <= pos[0] <= 800.0
                assert 50.0 <= pos[1] <= 250.0

    def test_out_of_bounds_candidates_not_clamped(self, tmp_path: Path) -> None:
        # Terrain covers [0..256) with cell_size_m=2.0 -> 512m; polygon extends to x=800
        build = _MockBuild(size=256)
        areas = [
            VegetationArea(
                osm_id=5001,
                ring=rectangle(600.0, 200.0, 200.0, 50.0),
                kind="forest",
                area_m2=120000.0,
            )
        ]
        export_vegetation(areas, build, level_id="lvl", level_dir=tmp_path, max_trees=200)
        forest_dir = tmp_path / "forest"
        for json_file in forest_dir.glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                pos = json.loads(line)["pos"]
                assert 0.0 <= pos[0] < 512.0
                assert 0.0 <= pos[1] < 512.0

    def test_minimum_tree_spacing_enforced(self, tmp_path: Path) -> None:
        build = _MockBuild(size=512)
        areas = [
            VegetationArea(
                osm_id=6001,
                ring=rectangle(100.0, 100.0, 50.0, 50.0),
                kind="forest",
                area_m2=10000.0,
            )
        ]
        export_vegetation(
            areas,
            build,
            level_id="lvl",
            level_dir=tmp_path,
            target_density_trees_per_ha=200.0,
            beamng_dir=False,
        )
        pts: list[tuple[float, float]] = []
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                p = json.loads(line)["pos"]
                pts.append((p[0], p[1]))
        assert len(pts) > 50
        for i, (x1, y1) in enumerate(pts):
            for x2, y2 in pts[i + 1 :]:
                assert (x1 - x2) ** 2 + (y1 - y2) ** 2 >= 2.5**2 - 1e-6

    def test_managed_item_data_json_structure_and_no_collisions(self, tmp_path: Path) -> None:
        build = _MockBuild(size=512)
        areas = self._vegetation_areas()
        export_vegetation(
            areas, build, level_id="lvl", level_dir=tmp_path, beamng_dir=False
        )

        mid_path = tmp_path / "art" / "forest" / "managedItemData.json"
        assert mid_path.is_file()
        mid_data = json.loads(mid_path.read_text(encoding="utf-8"))

        mat_data = build_forest_materials_json()
        assert set(mid_data).isdisjoint(set(mat_data))
        assert len(SPECIES_DATA) == 10
        assert set(build_managed_item_data_json()) == set(SPECIES_DATA)

        for key in SPECIES_DATA:
            assert key in mid_data
            item = mid_data[key]
            assert item["class"] in {"TSForestItemData", "ForestItemData"}
            assert item["shapeFile"].startswith("/assets/")
            assert not item["shapeFile"].startswith("/levels/")
            assert item["lodReflectScalar"] == 0.0
            assert item["persistentId"]
            if item["class"] == "TSForestItemData":
                assert item["radius"] > 0
                assert item["mass"] > 0
        assert not (tmp_path / "art" / "shapes" / "linked").exists()

    def test_forest_materials_json_structure(self, tmp_path: Path) -> None:
        build = _MockBuild(size=512)
        areas = self._vegetation_areas()
        export_vegetation(
            areas, build, level_id="lvl", level_dir=tmp_path, beamng_dir=False
        )

        mat_path = tmp_path / "art" / "forest" / "main.materials.json"
        assert mat_path.is_file()
        mat_data = json.loads(mat_path.read_text(encoding="utf-8"))

        expected_mats = [
            "Birch_Bark_01",
            "Birch_Branch_01",
            "Birch_Leaves_01",
            "m_birch_leaves_distant",
            "m_ind_birch_leaves_01",
            "beech_trunk",
            "beech_branch_01",
            "beech_leaves",
            "beech_blocker",
            "m_beech_leaves_distant",
            "m_ind_beech_leaves",
            "m_ind_beech_blocker",
            "Oak_bark_01",
            "Oak_branch_01",
            "Oak_branch_02",
            "Moss_01",
            "m_oak_leaves_01",
            "m_oak_leaves_02",
            "oak_leaves_01",
            "oak_leaves_02",
            "m_oak_leaves_distant",
            "fir_bark",
            "fir_leaves",
            "fir_leaves_02",
            "fir_leaves_dead",
            "m_fir_leaves_distant",
            "m_fir_leaves_distant_02",
            "scots_pine_trunk",
            "scots_pine_branches",
            "scots_pine",
            "forest_vegetation",
            "leaves_strong",
            "leaves_thin",
        ]
        assert len(mat_data) == len(STOCK_TREE_MATERIALS) == len(expected_mats)
        for mat_key in expected_mats:
            assert mat_key in mat_data
            m = mat_data[mat_key]
            assert m["class"] == "Material"
            assert m["mapTo"] == mat_key
            assert m["persistentId"]
            assert len(m["Stages"]) == 4

        assert mat_data["m_ind_beech_leaves"]["Stages"] == mat_data["beech_leaves"]["Stages"]
        assert mat_data["m_ind_beech_blocker"]["Stages"] == mat_data["beech_blocker"]["Stages"]

        # Birch leaves must use summer green t_birch_leaves (never autumn/industrial _ind!)
        birch_leaves = mat_data["m_ind_birch_leaves_01"]
        assert (
            birch_leaves["Stages"][0]["baseColorMap"]
            == "/assets/materials/tree/birch/t_birch_leaves/t_birch_leaves_b.color.dds"
        )
        assert birch_leaves["subSurface"] is True
        assert birch_leaves["subSurfaceIntensity"] == pytest.approx(1.0)
        assert birch_leaves["Stages"][0]["pixelSpecular"] is True
        assert birch_leaves["Stages"][0]["baseColorFactor"] == pytest.approx(
            [0.996078491, 0.996078491, 0.996078491, 1.0]
        )

        # Every alphaTest material must define opacityMap and no cross-level /levels/ paths
        for m in mat_data.values():
            stage0 = m["Stages"][0]
            if m.get("alphaTest"):
                assert stage0.get("opacityMap"), f"{m['name']} missing opacityMap"
            for tex_val in stage0.values():
                if isinstance(tex_val, str):
                    assert tex_val.startswith("/assets/"), f"Unexpected path {tex_val}"
                    assert not tex_val.endswith(".link")

        branch = mat_data["Birch_Branch_01"]
        assert branch.get("alphaTest") is True
        assert branch.get("doubleSided") is True

    def test_linked_conifers_and_ferns_emit_link_pointers(self, tmp_path: Path) -> None:
        import zipfile

        beamng_root = tmp_path / "BeamNG"
        levels_dir = beamng_root / "content" / "levels"
        levels_dir.mkdir(parents=True)

        ecu_zip = levels_dir / "east_coast_usa.zip"
        with zipfile.ZipFile(ecu_zip, "w") as zf:
            for spec in LINKED_SPECIES_DATA.values():
                src = spec["sourceShape"]
                if not src.startswith("levels/east_coast_usa/"):
                    continue
                zf.writestr(src, "<dae/>")
                zf.writestr(src[:-4] + ".cdae", "cdae")
                zf.writestr(src + ".asset.json", "{}")
                zf.writestr(src + ".imposter.dds", "dds")
                zf.writestr(src + ".imposter_normals.dds", "dds")

        italy_zip = levels_dir / "italy.zip"
        with zipfile.ZipFile(italy_zip, "w") as zf:
            src = LINKED_SPECIES_DATA["scots_pine_tree"]["sourceShape"]
            zf.writestr(src, "<dae/>")
            zf.writestr(src[:-4] + ".cdae", "cdae")
            zf.writestr(src + ".asset.json", "{}")
            zf.writestr(src + ".imposter.dds", "dds")
            zf.writestr(src + ".imposter_normals.dds", "dds")

        assert discover_beamng_dir(beamng_root) == beamng_root

        level_dir = tmp_path / "built_lvl"
        build = _MockBuild(size=512)
        areas = [
            VegetationArea(
                osm_id=7001,
                ring=rectangle(300.0, 300.0, 50.0, 50.0),
                kind="forest",
                area_m2=90000.0,
            )
        ]
        _, stats = export_vegetation(
            areas,
            build,
            level_id="built_lvl",
            level_dir=level_dir,
            beamng_dir=beamng_root,
        )

        assert stats.total_trees > 500
        # Linked conifers and lush_ferns must be present in managedItemData and placed
        mid_data = json.loads(
            (level_dir / "art" / "forest" / "managedItemData.json").read_text(encoding="utf-8")
        )
        mat_data = json.loads(
            (level_dir / "art" / "forest" / "main.materials.json").read_text(encoding="utf-8")
        )
        assert set(mid_data).isdisjoint(set(mat_data))
        assert "scots_pine_tree" in mid_data
        assert "scots_pine" in mat_data
        assert "tree_douglasfir_large_a" in mid_data
        assert "lush_ferns_01_a" in mid_data
        # Birch/Beech/Oak shapes should also upgrade to east_coast_usa .link shapes + imposters
        assert mid_data["tree_aspen_forest_a"]["shapeFile"].startswith(
            "/levels/built_lvl/art/shapes/linked/east_coast_usa/"
        )
        aspen_imp_link = (
            level_dir
            / "art"
            / "shapes"
            / "linked"
            / "east_coast_usa"
            / "trees"
            / "trees_aspen"
            / "tree_aspen_forest_a.dae.imposter.dds.link"
        )
        assert aspen_imp_link.is_file()
        assert (
            level_dir
            / "art"
            / "shapes"
            / "linked"
            / "east_coast_usa"
            / "trees"
            / "trees_oak"
            / "tree_oak_forest_a.dae.imposter.dds.link"
        ).is_file()

        # Verify .link files + companions were generated as pure JSON pointers
        fir_link = (
            level_dir
            / "art"
            / "shapes"
            / "linked"
            / "east_coast_usa"
            / "trees"
            / "trees_douglasfir"
            / "tree_douglasfir_large_a.dae.link"
        )
        assert fir_link.is_file()
        link_doc = json.loads(fir_link.read_text(encoding="utf-8"))
        assert link_doc == {
            "path": "/levels/east_coast_usa/art/shapes/trees/trees_douglasfir/tree_douglasfir_large_a.dae",
            "type": "normal",
        }
        for comp in (
            "tree_douglasfir_large_a.cdae.link",
            "tree_douglasfir_large_a.dae.asset.json.link",
            "tree_douglasfir_large_a.dae.imposter.dds.link",
            "tree_douglasfir_large_a.dae.imposter_normals.dds.link",
        ):
            assert (fir_link.parent / comp).is_file()

        assert any("douglasfir" in k or "scots_pine" in k for k in stats.by_species)
        assert any("lush_ferns" in k for k in stats.by_species)

    def test_spatial_budget_zoning_and_farmland_exclusion(self, tmp_path: Path) -> None:
        import inspect

        assert inspect.signature(export_vegetation).parameters["max_trees"].default == 45000

        build = _MockBuild(size=1024)  # 2048m extent
        road = self._MockRoad(points=[(0.0, 20.0), (500.0, 20.0)], width_m=8.0, highway="primary")
        areas = [
            VegetationArea(
                osm_id=8001,
                ring=rectangle(200.0, 200.0, 50.0, 30.0),  # roadside/near forest (4 ha)
                kind="forest",
                area_m2=40000.0,
            ),
            VegetationArea(
                osm_id=8002,
                ring=rectangle(400.0, 400.0, 1200.0, 1200.0),  # >400m far backdrop (16 ha)
                kind="forest",
                area_m2=160000.0,
            ),
            VegetationArea(
                osm_id=8003,
                ring=rectangle(200.0, 200.0, 500.0, 50.0),  # arable farmland (0 trees)
                kind="farmland",
                area_m2=40000.0,
            ),
        ]
        export_vegetation(
            areas,
            build,
            level_id="lvl",
            level_dir=tmp_path,
            roads=[road],
            beamng_dir=False,
        )

        near_count = 0
        far_count = 0
        farm_count = 0
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                x, y, _ = json.loads(line)["pos"]
                if 50.0 <= x <= 250.0 and 30.0 <= y <= 230.0:
                    near_count += 1
                elif 1200.0 <= x <= 1600.0 and 1200.0 <= y <= 1600.0:
                    far_count += 1
                elif 500.0 <= x <= 700.0 and 50.0 <= y <= 250.0:
                    farm_count += 1

        assert farm_count == 0
        near_density_per_ha = near_count / 4.0
        far_density_per_ha = far_count / 16.0
        assert near_density_per_ha > far_density_per_ha * 1.8

    def test_scene_objects_emitted(self, tmp_path: Path) -> None:
        build = _MockBuild(size=512)
        areas = self._vegetation_areas()
        scene_objs, stats = export_vegetation(
            areas, build, level_id="lvl", level_dir=tmp_path, beamng_dir=False
        )

        classes = {o["class"] for o in scene_objs}
        assert classes == {"Forest", "ForestWindEmitter", "GroundCover"}
        assert stats.groundcover_layers >= 6
        assert stats.groundcover_max_elements > 0

        forest_obj = next(o for o in scene_objs if o["class"] == "Forest")
        assert forest_obj["name"] == "theForest"
        assert forest_obj["__parent"] == "vegetation"
        assert forest_obj["lodReflectScalar"] == 0.0

        wind_obj = next(o for o in scene_objs if o["class"] == "ForestWindEmitter")
        assert wind_obj["name"] == "windEmitter"
        assert wind_obj["__parent"] == "vegetation"
        assert wind_obj["strength"] > 0

        gc_objs = [o for o in scene_objs if o["class"] == "GroundCover"]
        assert len(gc_objs) == stats.groundcover_layers
        assert all(o["__parent"] == "vegetation" for o in gc_objs)

        no_gc_objs, no_gc_stats = export_vegetation(
            areas,
            build,
            level_id="lvl",
            level_dir=tmp_path / "no_gc",
            beamng_dir=False,
            include_groundcover=False,
        )
        assert len(no_gc_objs) == 2
        assert {o["class"] for o in no_gc_objs} == {"Forest", "ForestWindEmitter"}
        assert no_gc_stats.groundcover_layers == 0

    def test_riparian_woodland_frames_water_banks(self, tmp_path: Path) -> None:
        @dataclass
        class _MockRiver:
            points: list[tuple[float, float]]
            width_m: float = 12.0

        build = _MockBuild(size=512)
        river = _MockRiver(points=[(50.0, 250.0), (450.0, 250.0)], width_m=12.0)
        _, stats = export_vegetation(
            [],
            build,
            level_id="lvl",
            level_dir=tmp_path,
            water=[river],
            beamng_dir=False,
        )
        assert stats.total_trees > 20
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                x, y, _ = json.loads(line)["pos"]
                # Outside river channel (+2m water keepout => >=8m from centreline) and within 3-26m riparian band
                assert abs(y - 250.0) >= 6.0
                assert abs(y - 250.0) <= 33.0
                assert 30.0 <= x <= 470.0

    def test_worldcover_tile_naming_and_cached_extraction(
        self, tmp_path: Path, projection
    ) -> None:
        assert worldcover_tile_name(56.915, 41.125) == "ESA_WorldCover_10m_2021_v200_N54E039_Map.tif"

        # Create a small synthetic WorldCover .npz/.json cache over [0..400] x [0..400]
        corners = [projection.world_to_geo(x, y) for x in (0.0, 400.0) for y in (0.0, 400.0)]
        lon0 = min(c[0] for c in corners)
        lat0 = min(c[1] for c in corners)
        lon1 = max(c[0] for c in corners)
        lat1 = max(c[1] for c in corners)
        wc_grid = np.full((20, 20), WC_CROPS, dtype=np.uint8)
        # Put a forest canopy block in rows 2..10, cols 10..18 (east half, north half)
        wc_grid[2:10, 10:18] = WC_TREES
        np.savez_compressed(tmp_path / "test_wc.npz", grid=wc_grid)
        (tmp_path / "test_wc.json").write_text(
            json.dumps({"bbox": [lon0, lat0, lon1, lat1], "shape": [20, 20]}),
            encoding="utf-8",
        )

        # Put an explicit OSM farmland patch overlapping part of the west side only
        farm = rectangle(150.0, 400.0, 0.0, 0.0).tolist()
        osm = _make_osm(projection, [(farm, {"landuse": "farmland"})])
        areas, stats = extract_vegetation(
            osm,
            projection,
            clip_bounds=(0.0, 0.0, 400.0, 400.0),
            worldcover_dir=tmp_path,
        )
        assert stats.farmland_areas == 1
        assert stats.worldcover_areas >= 1
        wc_areas = [a for a in areas if a.name == "WorldCover Canopy"]
        assert wc_areas
        assert all(a.kind == "forest" for a in wc_areas)


class TestGroundCoverAndMultiTierForest:
    def test_groundcover_schema_and_excluded_layer_masking(self, tmp_path: Path) -> None:
        from ivanovo2beam.vegetation.groundcover import (
            EXCLUDED_TERRAIN_LAYERS,
            GROUNDCOVER_MATERIALS,
            MAX_COVERTYPES,
            export_groundcover,
        )

        mats = [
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
        ]
        objs, stats = export_groundcover(
            "lvl",
            tmp_path,
            center_pos=(100.0, 200.0, 115.0),
            terrain_materials=mats,
            beamng_dir=None,
        )
        assert stats.layers == len(objs)
        assert stats.layers >= 7
        assert stats.total_max_elements > 100_000

        mat_file = tmp_path / "art" / "shapes" / "groundcover" / "main.materials.json"
        assert mat_file.is_file()
        mat_doc = json.loads(mat_file.read_text(encoding="utf-8"))
        assert set(mat_doc) == set(GROUNDCOVER_MATERIALS)
        for m in mat_doc.values():
            assert m["class"] == "Material"
            assert m["alphaTest"] is True
            assert m["doubleSided"] is True
            assert m["subSurface"] is True
            for val in m["Stages"][0].values():
                if isinstance(val, str):
                    assert val.startswith("/assets/materials/foliage/")
                    assert val.endswith(".dds")

        active_layers: set[str] = set()
        for obj in objs:
            assert obj["class"] == "GroundCover"
            assert obj["__parent"] == "vegetation"
            assert obj["shapesCastShadows"] is False
            assert obj["radius"] >= obj["dissolveRadius"] > 0
            assert obj["maxElements"] > 0
            assert len(obj["Types"]) == MAX_COVERTYPES
            assert obj["material"] in mat_doc
            for t in obj["Types"]:
                lyr = t.get("layer")
                if lyr is not None:
                    assert lyr not in EXCLUDED_TERRAIN_LAYERS
                    assert lyr in mats
                    active_layers.add(lyr)
                    uvs = t.get("billboardUVs")
                    assert isinstance(uvs, list) and len(uvs) == 4

        assert {"Grass", "Meadow", "DryGrass", "Field", "ForestFloor"}.issubset(active_layers)
        assert 850_000 <= stats.total_max_elements <= 1_100_000
        close_gc = next(o for o in objs if o["name"] == "gc_meadow_grass_close")
        assert 95.0 <= close_gc["radius"] <= 120.0
        for t in close_gc["Types"]:
            if t.get("clumpRadius") is not None:
                assert t["clumpRadius"] <= 1.0

    def test_groundcover_links_3d_shapes_when_beamng_present(self, tmp_path: Path) -> None:
        import zipfile
        from ivanovo2beam.vegetation.groundcover import LINKED_GROUNDCOVER_SHAPES, export_groundcover

        beamng_root = tmp_path / "BeamNG"
        levels_dir = beamng_root / "content" / "levels"
        levels_dir.mkdir(parents=True)
        with zipfile.ZipFile(levels_dir / "east_coast_usa.zip", "w") as zf:
            for src in LINKED_GROUNDCOVER_SHAPES.values():
                zf.writestr(src, "<dae/>")
                zf.writestr(src[:-4] + ".cdae", "cdae")

        level_dir = tmp_path / "lvl"
        objs, stats = export_groundcover("lvl", level_dir, beamng_dir=beamng_root)
        assert stats.linked_shapes == len(LINKED_GROUNDCOVER_SHAPES)
        gc_3d = next((o for o in objs if o["name"] == "gc_3d_foliage_close"), None)
        assert gc_3d is not None
        assert gc_3d["shapeCullRadius"] <= 45.0
        shape_paths = [t["shapeFilename"] for t in gc_3d["Types"] if t.get("shapeFilename")]
        assert shape_paths
        for sp in shape_paths:
            assert sp.startswith("/levels/lvl/art/shapes/linked/east_coast_usa/")
            rel = sp.removeprefix("/levels/lvl/") + ".link"
            assert (level_dir / rel).is_file()

    def test_leaf_type_inferred_from_wood_and_leaf_cycle(self, projection) -> None:
        shapes = [
            (rectangle(150.0, 150.0, 0.0, 0.0).tolist(), {"natural": "wood", "wood": "coniferous"}),
            (rectangle(150.0, 150.0, 300.0, 0.0).tolist(), {"landuse": "forest", "leaf_cycle": "deciduous"}),
        ]
        osm = _make_osm(projection, shapes)
        areas, _ = extract_vegetation(osm, projection)
        assert areas[0].leaf_type == "needleleaved"
        assert areas[1].leaf_type == "broadleaved"

    def test_organic_edge_tapering_and_terrain_layer_keepout(self, tmp_path: Path) -> None:
        class _LayeredBuild(_MockBuild):
            def __init__(self) -> None:
                super().__init__(size=512, elevation=100.0)
                self.materials = ["Grass", "Asphalt", "Sand"]
                self.layers = np.zeros((512, 512), dtype=np.uint8)
                # Paint an asphalt strip along y = 250m (rows 120..130 at cell_size=2.0)
                self.layers[120:130, :] = 1
                # Paint a sand strip along x = 250m (cols 120..130)
                self.layers[:, 120:130] = 2

        build = _LayeredBuild()
        areas = [
            VegetationArea(
                osm_id=9101,
                ring=rectangle(300.0, 300.0, 100.0, 100.0),
                kind="forest",
                area_m2=90000.0,
            )
        ]
        _, stats = export_vegetation(
            areas,
            build,
            level_id="lvl",
            level_dir=tmp_path,
            beamng_dir=False,
            target_density_trees_per_ha=200.0,
        )
        assert stats.total_trees > 200
        # Verify multi-tier bushes/saplings are present alongside tall canopy
        assert any("bush" in k for k in stats.by_species)
        assert any("small" in k or "sml" in k for k in stats.by_species)
        # Verify zero trees spawn on Asphalt or Sand terrain layer cells
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                x, y, _ = json.loads(line)["pos"]
                col = round((x - build.origin_x) / build.cell_size_m)
                row = round((y - build.origin_y) / build.cell_size_m)
                assert int(build.layers[row, col]) == 0

    def test_corridor_first_allocation_prioritizes_visible_belts_and_parks(
        self, tmp_path: Path
    ) -> None:
        @dataclass
        class _Road:
            points: list[tuple[float, float]]
            width_m: float = 10.0
            highway: str = "primary"

        build = _MockBuild(size=1024)  # 2048m x 2048m at cell_size=2.0
        highway = _Road(points=[(0.0, 120.0), (2000.0, 120.0)])
        park_building = BuildingFootprint(
            osm_id=501,
            ring=rectangle(30.0, 20.0, 920.0, 640.0),
            klass="apartments",
            height_m=15.0,
            levels=5.0,
            name="",
            area_m2=600.0,
            height_source="default",
        )
        areas = [
            # Giant forest straddling from highway (y=130) deep into backdrop (y=1130)
            VegetationArea(
                osm_id=9201,
                ring=rectangle(500.0, 1000.0, 100.0, 130.0),
                kind="forest",
                area_m2=500000.0,
            ),
            # Urban park forest right next to apartments (>500m from highway, <=100m from building)
            VegetationArea(
                osm_id=9202,
                ring=rectangle(140.0, 140.0, 960.0, 620.0),
                kind="forest",
                area_m2=19600.0,
            ),
            # Invisible far-corner forest (>800m from highway and buildings)
            VegetationArea(
                osm_id=9203,
                ring=rectangle(400.0, 400.0, 1500.0, 1500.0),
                kind="forest",
                area_m2=160000.0,
            ),
            # Roadside scrub belt along highway (0..60m from road)
            VegetationArea(
                osm_id=9204,
                ring=rectangle(300.0, 60.0, 900.0, 130.0),
                kind="scrub",
                area_m2=18000.0,
            ),
        ]
        _, stats = export_vegetation(
            areas,
            build,
            level_id="lvl",
            level_dir=tmp_path,
            roads=[highway],
            buildings=[park_building],
            max_trees=6000,
            beamng_dir=False,
        )
        assert stats.total_trees == 6000

        belt0_road = 0
        park_count = 0
        scrub_count = 0
        far_corner_count = 0
        straddle_far_tail = 0
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                x, y, _ = json.loads(line)["pos"]
                if 100.0 <= x <= 600.0 and 130.0 <= y <= 370.0:
                    belt0_road += 1
                elif 100.0 <= x <= 600.0 and y > 630.0:
                    straddle_far_tail += 1
                if 960.0 <= x <= 1100.0 and 620.0 <= y <= 760.0:
                    park_count += 1
                if 900.0 <= x <= 1200.0 and 130.0 <= y <= 190.0:
                    scrub_count += 1
                if x >= 1500.0 and y >= 1500.0:
                    far_corner_count += 1

        assert belt0_road > 2500
        assert park_count > 400
        assert scrub_count > 50
        assert far_corner_count == 0
        assert straddle_far_tail == 0

    def test_groundcover_keeps_urban_grass_and_urbanturf_tidy(self, tmp_path: Path) -> None:
        from ivanovo2beam.beamng.materials import DEFAULT_MATERIAL_ORDER
        from ivanovo2beam.vegetation.groundcover import (
            EXCLUDED_TERRAIN_LAYERS,
            export_groundcover,
        )

        mats = list(DEFAULT_MATERIAL_ORDER)
        if "UrbanTurf" not in mats:
            mats.append("UrbanTurf")
        objs, _ = export_groundcover("lvl", tmp_path, terrain_materials=mats, beamng_dir=None)
        by_name = {o["name"]: o for o in objs}

        close_gc = by_name["gc_meadow_grass_close"]
        for t in close_gc["Types"]:
            lyr = t.get("layer")
            if lyr == "UrbanTurf":
                assert t["sizeMax"] <= 0.24
                assert t["clumpRadius"] <= 0.42
            elif lyr == "Grass":
                assert t["sizeMax"] <= 0.34
                assert t["clumpRadius"] <= 0.42

        # Tall grass, distant long grass, and wildflowers must stay in rural meadows/fields,
        # never sprouting on urban Grass or UrbanTurf when rural layers exist.
        for rural_only_name in ("gc_meadow_grass_distant", "gc_tall_roadside_grass", "gc_wildflowers"):
            layer_obj = by_name[rural_only_name]
            used = {t["layer"] for t in layer_obj["Types"] if t.get("layer") is not None}
            assert used
            assert "Grass" not in used
            assert "UrbanTurf" not in used
            assert used.isdisjoint(EXCLUDED_TERRAIN_LAYERS)

    def test_ivanovo_shuya_v2_config_lush_forest_budget(self) -> None:
        from ivanovo2beam.config import REPO_ROOT, ProjectConfig

        cfg = ProjectConfig.load(REPO_ROOT / "configs" / "ivanovo_shuya_v2.yaml")
        assert cfg.vegetation_max_trees == 320000
        assert cfg.level is not None
        assert cfg.level.time_of_day == pytest.approx(0.24)

    def test_golden_sector_config_time_and_vegetation_budget(self) -> None:
        from ivanovo2beam.config import REPO_ROOT, ProjectConfig

        cfg = ProjectConfig.load(REPO_ROOT / "configs" / "golden_sector.yaml")
        assert cfg.vegetation_max_trees == 140000
        assert cfg.level is not None
        assert cfg.level.time_of_day == pytest.approx(0.24)

    def test_riparian_belt_3_to_26m_along_river_and_waterbody(self, tmp_path: Path) -> None:
        @dataclass
        class _MockRiver:
            points: list[tuple[float, float]]
            width_m: float = 10.0

        @dataclass
        class _MockPond:
            ring: np.ndarray

        build = _MockBuild(size=512)
        river = _MockRiver(points=[(50.0, 200.0), (450.0, 200.0)], width_m=10.0)
        pond = _MockPond(ring=rectangle(80.0, 80.0, 220.0, 340.0))
        _, stats = export_vegetation(
            [],
            build,
            level_id="lvl",
            level_dir=tmp_path,
            rivers=[river],
            waterbodies=[pond],
            beamng_dir=False,
        )
        assert stats.total_trees > 40
        has_outer_band = False
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                x, y, _ = json.loads(line)["pos"]
                in_river_band = abs(y - 200.0) >= 7.0 and abs(y - 200.0) <= 32.0
                in_pond_band = (
                    not (218.0 <= x <= 302.0 and 338.0 <= y <= 422.0)
                    and (194.0 <= x <= 326.0 and 314.0 <= y <= 446.0)
                )
                assert in_river_band or in_pond_band
                if (24.0 <= abs(y - 200.0) <= 32.0) or (
                    in_pond_band and (x < 204.0 or x > 316.0 or y < 324.0 or y > 436.0)
                ):
                    has_outer_band = True
        assert has_outer_band

    def test_private_yard_and_urban_boulevard_respect_keepouts(self, tmp_path: Path) -> None:
        @dataclass
        class _Road:
            points: list[tuple[float, float]]
            width_m: float = 8.0
            highway: str = "residential"

        class _UrbanBuild(_MockBuild):
            def __init__(self) -> None:
                super().__init__(size=512, elevation=110.0)
                self.materials = ["Grass", "Asphalt", "Concrete"]
                self.layers = np.zeros((512, 512), dtype=np.uint8)
                # Paint Concrete sidewalk band along y = 190..192m (rows 95..96 at cell_size=2.0)
                self.layers[95:97, 20:230] = 2

        build = _UrbanBuild()
        street = _Road(points=[(40.0, 200.0), (460.0, 200.0)], width_m=8.0, highway="residential")
        houses = [
            BuildingFootprint(
                osm_id=701 + i,
                ring=rectangle(10.0, 10.0, 80.0 + i * 70.0, 230.0),
                klass="house",
                height_m=5.0,
                levels=1.0,
                name="",
                area_m2=100.0,
                height_source="default",
            )
            for i in range(4)
        ]
        apartments = BuildingFootprint(
            osm_id=801,
            ring=rectangle(40.0, 16.0, 200.0, 320.0),
            klass="apartments",
            height_m=18.0,
            levels=5.0,
            name="",
            area_m2=640.0,
            height_source="default",
        )
        _, stats = export_vegetation(
            [],
            build,
            level_id="lvl",
            level_dir=tmp_path,
            roads=[street],
            buildings=[*houses, apartments],
            beamng_dir=False,
        )
        assert stats.total_trees >= 10
        ave_count = 0
        yard_count = 0
        court_count = 0
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                x, y, _ = item["pos"]
                is_bush = "bush" in str(item.get("type", ""))
                # Never on Concrete sidewalk or Asphalt road
                col = round((x - build.origin_x) / build.cell_size_m)
                row = round((y - build.origin_y) / build.cell_size_m)
                assert int(build.layers[row, col]) == 0
                min_curb = 1.6 if is_bush else 2.6
                assert abs(y - 200.0) >= 4.0 + min_curb - 0.01
                if 185.0 <= y <= 215.0:
                    ave_count += 1
                if 215.0 <= y <= 260.0:
                    yard_count += 1
                if y >= 295.0:
                    court_count += 1
        assert ave_count >= 5
        assert yard_count >= 4
        assert court_count >= 3

    def test_osm_tree_points_and_tree_rows_placed_as_real_trees(
        self, tmp_path: Path, projection
    ) -> None:
        pts = [(40.0, 120.0), (140.0, 120.0)]  # 100m -> ~12 trees at ~8m spacing
        osm = _make_osm(projection, [(pts, {"natural": "tree_row", "leaf_type": "broadleaved"})])
        osm.nodes[5001] = projection.world_to_geo(200.0, 200.0)
        osm.node_tags[5001] = {"natural": "tree", "height": "15 m", "leaf_type": "broadleaved"}
        osm.nodes[5002] = projection.world_to_geo(220.0, 200.0)
        osm.node_tags[5002] = {"natural": "tree"}

        extracted, ex_stats = extract_vegetation(osm, projection)
        assert bool(extracted) is True
        assert ex_stats.tree_points == 2
        assert ex_stats.tree_rows == 1

        build = _MockBuild(size=512)
        _, stats = export_vegetation(
            extracted,
            build,
            level_id="lvl",
            level_dir=tmp_path,
            beamng_dir=False,
        )
        assert stats.osm_tree_points_placed == 2
        assert stats.tree_row_trees_placed >= 10
        assert stats.urban_trees_placed == stats.osm_tree_points_placed + stats.tree_row_trees_placed
        assert stats.total_trees == stats.urban_trees_placed
        # Tree rows and natural=tree must never become bush meshes
        assert not any("bush" in sp for sp in stats.by_species)

        # Verify height_m=15m tree scaled proportionally (~1.5)
        placed_items: list[dict] = []
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    placed_items.append(json.loads(line))
        tall = min(placed_items, key=lambda it: (it["pos"][0] - 200.0) ** 2 + (it["pos"][1] - 200.0) ** 2)
        assert tall["pos"][0] == pytest.approx(200.0, abs=1e-3)
        assert tall["scale"] == pytest.approx(1.5, abs=1e-3)

    def test_reserved_urban_greenery_budget_under_small_max_trees(self, tmp_path: Path) -> None:
        @dataclass
        class _Road:
            points: list[tuple[float, float]]
            width_m: float = 8.0
            highway: str = "residential"

        build = _MockBuild(size=1024)  # 2048m x 2048m
        road = _Road(points=[(60.0, 120.0), (460.0, 120.0)], width_m=8.0, highway="residential")
        houses = [
            BuildingFootprint(
                osm_id=810 + i,
                ring=rectangle(10.0, 10.0, 80.0 + i * 60.0, 150.0),
                klass="house",
                height_m=5.0,
                levels=1.0,
                name="",
                area_m2=100.0,
                height_source="default",
            )
            for i in range(5)
        ]
        # Huge rural forest along highway that would otherwise starve urban greenery
        rural_forest = VegetationArea(
            osm_id=9501,
            ring=rectangle(500.0, 500.0, 700.0, 50.0),
            kind="forest",
            area_m2=250000.0,
        )
        urban_park = VegetationArea(
            osm_id=9502,
            ring=rectangle(120.0, 120.0, 100.0, 260.0),
            kind="park",
            area_m2=14400.0,
            is_urban_green=True,
        )
        tree_points = [
            TreePoint(osm_id=1 + i, xy=(70.0 + i * 20.0, 95.0), leaf_type="broadleaved")
            for i in range(4)
        ]
        tree_rows = [
            (
                201,
                np.array([[100.0, 230.0], [180.0, 230.0]], dtype=np.float64),
                "broadleaved",
            )
        ]

        _, stats = export_vegetation(
            [rural_forest, urban_park],
            build,
            level_id="lvl",
            level_dir=tmp_path,
            roads=[road],
            buildings=houses,
            tree_points=tree_points,
            tree_rows=tree_rows,
            max_trees=80,
            min_urban_share=0.25,
            beamng_dir=False,
        )

        assert stats.total_trees == 80
        assert stats.osm_tree_points_placed == 4
        assert stats.tree_row_trees_placed >= 8
        assert stats.urban_trees_placed >= 20  # >= 25% reserved share
        assert stats.skipped_budget > 0

        # Confirm urban park actually received trees despite huge competing rural forest
        park_trees = 0
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                x, y, _ = json.loads(line)["pos"]
                if 100.0 <= x <= 220.0 and 260.0 <= y <= 380.0:
                    park_trees += 1
        assert park_trees >= 4

    def test_zero_encroachment_sightlines_and_rejection_counters(self, tmp_path: Path) -> None:
        @dataclass
        class _Road:
            points: list[tuple[float, float]]
            width_m: float = 8.0
            highway: str = "residential"

        @dataclass
        class _Pond:
            ring: np.ndarray

        build = _MockBuild(size=512)
        road_ew = _Road(points=[(40.0, 200.0), (360.0, 200.0)], width_m=8.0, highway="residential")
        road_ns = _Road(points=[(200.0, 40.0), (200.0, 360.0)], width_m=8.0, highway="residential")
        bld = BuildingFootprint(
            osm_id=990,
            ring=rectangle(30.0, 30.0, 250.0, 250.0),
            klass="apartments",
            height_m=15.0,
            levels=5.0,
            name="",
            area_m2=900.0,
            height_source="default",
        )
        pond = _Pond(ring=rectangle(40.0, 40.0, 100.0, 260.0))
        park = VegetationArea(
            osm_id=9601,
            ring=rectangle(240.0, 240.0, 80.0, 80.0),
            kind="park",
            area_m2=57600.0,
            is_urban_green=True,
        )
        tree_points = [
            TreePoint(osm_id=1, xy=(150.0, 200.0)),      # on road_ew -> skipped_road
            TreePoint(osm_id=2, xy=(265.0, 265.0)),      # inside building -> skipped_building
            TreePoint(osm_id=3, xy=(120.0, 280.0)),      # inside pond -> skipped_water
            TreePoint(osm_id=4, xy=(207.5, 207.5)),      # inside junction sight triangle -> skipped_sightline
            TreePoint(osm_id=5, xy=(120.0, 120.0)),      # valid clear spot
            TreePoint(osm_id=6, xy=(120.8, 120.0)),      # <2.5m from #5 -> skipped_spacing
        ]

        _, stats = export_vegetation(
            [park],
            build,
            level_id="lvl",
            level_dir=tmp_path,
            roads=[road_ew, road_ns],
            buildings=[bld],
            water=[pond],
            tree_points=tree_points,
            beamng_dir=False,
        )

        assert stats.osm_tree_points_placed == 1
        assert stats.skipped_road > 0
        assert stats.skipped_building > 0
        assert stats.skipped_water > 0
        assert stats.skipped_sightline > 0
        assert stats.skipped_spacing > 0

        d = stats.as_dict()
        for key in (
            "skipped_road",
            "skipped_building",
            "skipped_water",
            "skipped_sightline",
            "skipped_spacing",
            "skipped_budget",
            "urban_trees_placed",
            "osm_tree_points_placed",
            "tree_row_trees_placed",
        ):
            assert key in d

        # Verify zero encroachment across all placed trees
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                x, y, _ = item["pos"]
                is_bush = "bush" in str(item.get("type", ""))
                min_curb = 1.6 if is_bush else 2.6
                # Outside road carriageway + clearance
                assert abs(y - 200.0) >= 4.0 + min_curb - 1e-6 or (abs(x - 150.0) < 0.1 and False)
                assert abs(x - 200.0) >= 4.0 + min_curb - 1e-6
                # Outside building (+3.2m trees, +2.0m bushes)
                b_pad = 2.0 if is_bush else 3.2
                assert not (250.0 - b_pad < x < 280.0 + b_pad and 250.0 - b_pad < y < 280.0 + b_pad)
                # Outside pond (+2m)
                assert not (98.0 < x < 142.0 and 258.0 < y < 302.0)
                # Outside NE corner sight triangle [(200,200),(216,200),(200,216)]
                if x > 200.0 and y > 200.0:
                    assert (x - 200.0) + (y - 200.0) > 16.0 - 1e-3

    def test_narrow_urban_median_skips_insufficient_verge(self, tmp_path: Path) -> None:
        @dataclass
        class _Road:
            points: list[tuple[float, float]]
            width_m: float = 6.0
            highway: str = "residential"

        build = _MockBuild(size=512)
        # Parallel narrow streets 10m apart -> inner gap between curbs is only 4.0m (< 2 * 3.2m)
        r1 = _Road(points=[(40.0, 200.0), (400.0, 200.0)], width_m=6.0, highway="residential")
        r2 = _Road(points=[(40.0, 210.0), (400.0, 210.0)], width_m=6.0, highway="residential")
        # Nearby apartments trigger urban boulevard placement (outside [200..210] median)
        bld = BuildingFootprint(
            osm_id=301,
            ring=rectangle(20.0, 12.0, 180.0, 240.0),
            klass="apartments",
            height_m=12.0,
            levels=4.0,
            name="",
            area_m2=240.0,
            height_source="default",
        )
        _, stats = export_vegetation(
            [],
            build,
            level_id="lvl",
            level_dir=tmp_path,
            roads=[r1, r2],
            buildings=[bld],
            beamng_dir=False,
        )
        assert stats.skipped_road > 0
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                _, y, _ = item["pos"]
                is_bush = "bush" in str(item.get("type", ""))
                min_curb = 1.6 if is_bush else 2.6
                # Nothing placed in the tight 4m median strip between r1 and r2
                assert not (200.0 <= y <= 210.0)
                # Clear of both curbs (>= 3.0 + 2.6m trees / >= 3.0 + 1.6m bushes)
                assert abs(y - 200.0) >= 3.0 + min_curb - 1e-6
                assert abs(y - 210.0) >= 3.0 + min_curb - 1e-6


class TestUrbanCanopyInfillAndShelterbelts:
    @dataclass
    class _Road:
        points: list[tuple[float, float]]
        width_m: float = 8.0
        highway: str = "residential"
        osm_id: int = 1

    @dataclass
    class _Rail:
        points: list[tuple[float, float]]
        osm_id: int = 1

    def test_urban_broad_canopy_and_courtyard_species_ratios(self) -> None:
        from ivanovo2beam.vegetation.forest import (
            COURTYARD_SPECIES_DISTRIBUTION,
            URBAN_BOULEVARD_SPECIES_DISTRIBUTION,
            _DEFAULT_MIN_URBAN_SHARE,
        )

        assert _DEFAULT_MIN_URBAN_SHARE == pytest.approx(0.45)
        all_known = set(SPECIES_DATA) | set(LINKED_SPECIES_DATA)
        assert "tree_oak_large_a" in LINKED_SPECIES_DATA

        # Urban boulevard mix: ~70% broad oak/beech canopy, ~20% tall birch/aspen, ~10% understory bushes
        b_total = sum(w for _, w in URBAN_BOULEVARD_SPECIES_DISTRIBUTION)
        assert b_total == pytest.approx(1.0)
        for sp, _ in URBAN_BOULEVARD_SPECIES_DISTRIBUTION:
            assert sp in all_known
        b_broad = sum(
            w
            for sp, w in URBAN_BOULEVARD_SPECIES_DISTRIBUTION
            if ("oak" in sp or "beech" in sp) and "bush" not in sp
        )
        b_aspen = sum(
            w
            for sp, w in URBAN_BOULEVARD_SPECIES_DISTRIBUTION
            if "aspen" in sp and "bush" not in sp
        )
        b_bush = sum(w for sp, w in URBAN_BOULEVARD_SPECIES_DISTRIBUTION if "bush" in sp)
        assert b_broad == pytest.approx(0.70, abs=0.03)
        assert b_aspen == pytest.approx(0.20, abs=0.03)
        assert b_bush == pytest.approx(0.10, abs=0.03)

        # Courtyard mix: ~60% broad leafy trees + ~40% dense shrubs/bushes
        c_total = sum(w for _, w in COURTYARD_SPECIES_DISTRIBUTION)
        assert c_total == pytest.approx(1.0)
        for sp, _ in COURTYARD_SPECIES_DISTRIBUTION:
            assert sp in all_known
        c_trees = sum(w for sp, w in COURTYARD_SPECIES_DISTRIBUTION if "bush" not in sp)
        c_bushes = sum(w for sp, w in COURTYARD_SPECIES_DISTRIBUTION if "bush" in sp)
        assert c_trees == pytest.approx(0.60, abs=0.03)
        assert c_bushes == pytest.approx(0.40, abs=0.03)

    def test_synthetic_urban_block_density_species_and_zero_hardscape_overlap(
        self, tmp_path: Path
    ) -> None:
        from shapely.geometry import LineString, Point, Polygon, box

        # Simulate coarse 4.0 m terrain grid (like ivanovo_shuya_v2) with Concrete/Asphalt/Asphalt_worn
        # stamped across street corridors & courtyard edges (previously caused 80%+ false rejections!).
        n = 256  # 1024 m x 1024 m at 4.0 m cell_size
        layers = np.zeros((n, n), dtype=np.uint8)
        materials = ["Grass", "Asphalt", "Asphalt_worn", "Concrete", "Water"]
        # Stamp coarse 4 m road/sidewalk/courtyard cells heavily across the 400x400 m city block
        layers[45:155, 45:155] = 3  # Concrete across entire urban block!
        # Put a real Water terrain patch at [50..60, 50..60] (x,y in 200..240)
        layers[50:60, 50:60] = 4

        class _CoarseUrbanBuild:
            def __init__(self) -> None:
                self.elevations = np.full((n, n), 120.0, dtype=np.float32)
                self.layers = layers
                self.materials = materials
                self.origin_x = 0.0
                self.origin_y = 0.0
                self.cell_size_m = 4.0

        build = _CoarseUrbanBuild()

        # 400 x 400 m (16 ha) city core: [200..600] x [200..600]
        roads = [
            self._Road(points=[(180.0, 220.0), (620.0, 220.0)], width_m=10.0, highway="secondary", osm_id=11),
            self._Road(points=[(180.0, 400.0), (620.0, 400.0)], width_m=10.0, highway="residential", osm_id=12),
            self._Road(points=[(180.0, 580.0), (620.0, 580.0)], width_m=10.0, highway="secondary", osm_id=13),
            self._Road(points=[(220.0, 180.0), (220.0, 620.0)], width_m=10.0, highway="secondary", osm_id=14),
            self._Road(points=[(400.0, 180.0), (400.0, 620.0)], width_m=8.0, highway="residential", osm_id=15),
            self._Road(points=[(580.0, 180.0), (580.0, 620.0)], width_m=10.0, highway="secondary", osm_id=16),
        ]
        # Sidewalks, courtyard driveways, and an AZS apron
        hardscape_geoms = [
            box(228.0, 405.2, 572.0, 407.4),   # north sidewalk along y=400 street
            box(228.0, 392.6, 572.0, 394.8),   # south sidewalk along y=400 street
            box(280.0, 440.0, 310.0, 465.0),   # courtyard driveway / apron
            box(460.0, 260.0, 505.0, 290.0),   # AZS forecourt
        ]
        crosswalks = [(310.0, 400.0), (490.0, 400.0)]

        buildings: list[BuildingFootprint] = []
        bld_id = 1000
        # 12 multi-story apartment blocks across the 4 quadrants
        apt_positions = [
            (255.0, 260.0, 45.0, 14.0),
            (325.0, 290.0, 45.0, 14.0),
            (255.0, 340.0, 45.0, 14.0),
            (430.0, 315.0, 50.0, 14.0),
            (510.0, 345.0, 45.0, 14.0),
            (250.0, 430.0, 22.0, 45.0),
            (330.0, 485.0, 45.0, 14.0),
            (260.0, 525.0, 45.0, 14.0),
            (435.0, 435.0, 50.0, 14.0),
            (510.0, 465.0, 45.0, 14.0),
            (440.0, 520.0, 50.0, 14.0),
            (515.0, 530.0, 40.0, 14.0),
        ]
        for bx, by, bw, bh in apt_positions:
            buildings.append(
                BuildingFootprint(
                    osm_id=bld_id,
                    ring=rectangle(bw, bh, bx, by),
                    klass="apartments",
                    height_m=15.0,
                    levels=5.0,
                    name="",
                    area_m2=bw * bh,
                    height_source="default",
                )
            )
            bld_id += 1

        _, stats = export_vegetation(
            [],
            build,
            level_id="lvl",
            level_dir=tmp_path,
            roads=roads,
            buildings=buildings,
            crosswalks=crosswalks,
            urban_hardscape_geoms=hardscape_geoms,
            max_trees=5000,
            beamng_dir=False,
            include_groundcover=False,
            include_shelterbelts=False,
        )

        # Count placed stems inside the 400 x 400 m (16 ha) city block
        road_lines = [(LineString(r.points), r.width_m * 0.5) for r in roads]
        bld_polys = [Polygon(b.ring) for b in buildings]
        in_core = 0
        broad_trees = 0
        aspen_trees = 0
        bushes = 0

        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                px, py = float(item["pos"][0]), float(item["pos"][1])
                sp = str(item["type"])
                is_bush = "bush" in sp
                pt = Point(px, py)

                # Zero overlap with Water terrain cells
                col = round(px / 4.0)
                row = round(py / 4.0)
                assert int(layers[row, col]) != 4

                # Zero overlap with hardscape (>= 0.9 m)
                for hs in hardscape_geoms:
                    assert pt.distance(hs) >= 0.9 - 1e-6

                # Zero overlap with roads (>= 2.6 m trees, >= 1.6 m bushes from curb)
                req_road = 1.6 if is_bush else 2.6
                for rl, hw in road_lines:
                    assert pt.distance(rl) >= hw + req_road - 1e-6

                # Zero overlap with buildings (>= 3.2 m trees, >= 1.6 m bushes)
                req_bld = 1.6 if is_bush else 3.2
                for bp in bld_polys:
                    assert pt.distance(bp) >= req_bld - 1e-6

                # Zero overlap with crosswalk sightlines (>= 6.0 m)
                for cx, cy in crosswalks:
                    assert pt.distance(Point(cx, cy)) >= 6.0 - 1e-6

                if 200.0 <= px <= 600.0 and 200.0 <= py <= 600.0:
                    in_core += 1
                    if is_bush:
                        bushes += 1
                    elif "oak" in sp or "beech" in sp:
                        broad_trees += 1
                    elif "aspen" in sp:
                        aspen_trees += 1

        density_per_ha = in_core / 16.0
        assert density_per_ha >= 30.0, f"Expected >= 30 stems/ha on 4m urban block, got {density_per_ha:.1f}"
        assert stats.urban_infill_trees_placed > 0
        total_urban_trees = broad_trees + aspen_trees
        assert total_urban_trees > 0
        assert broad_trees / total_urban_trees >= 0.65
        assert aspen_trees / total_urban_trees <= 0.35
        assert bushes / in_core >= 0.15

    def test_rural_highway_shelterbelts_multi_row_with_clearings(self, tmp_path: Path) -> None:
        from shapely.geometry import Point, Polygon

        build = _MockBuild(size=1024)  # 2048 m x 2048 m at cell_size=2.0
        # 1800 m rural trunk highway (like R152) along y = 400 m
        highway = self._Road(
            points=[(100.0, 400.0), (1900.0, 400.0)],
            width_m=10.0,
            highway="trunk",
            osm_id=501,
        )
        # 1200 m rural railway along y = 1200 m
        railway = self._Rail(points=[(200.0, 1200.0), (1400.0, 1200.0)], osm_id=601)
        # Small village cluster near x = 100..220 m (shelterbelt must stay rural >= 65m from houses)
        village_house = BuildingFootprint(
            osm_id=701,
            ring=rectangle(12.0, 10.0, 150.0, 425.0),
            klass="house",
            height_m=5.0,
            levels=1.0,
            name="",
            area_m2=120.0,
            height_source="default",
        )
        # Plowed farmland beside highway x in [900..1150], y in [408..550] (must receive 0 stems)
        farmland = VegetationArea(
            osm_id=901,
            ring=rectangle(250.0, 142.0, 900.0, 408.0),
            kind="farmland",
            area_m2=250.0 * 142.0,
        )
        farm_poly = Polygon(farmland.ring)

        _, stats = export_vegetation(
            [farmland],
            build,
            level_id="lvl",
            level_dir=tmp_path,
            roads=[highway],
            railways=[railway],
            buildings=[village_house],
            max_trees=4000,
            beamng_dir=False,
            include_groundcover=False,
        )

        assert stats.shelterbelt_trees_placed >= 120

        north_xs: list[float] = []
        south_xs: list[float] = []
        edge_row = 0
        deep_row = 0
        rail_count = 0
        hwy_bushes = 0
        hwy_trees = 0

        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                px, py = float(item["pos"][0]), float(item["pos"][1])
                sp = str(item["type"])
                # Never inside farmland
                assert not farm_poly.contains(Point(px, py))

                # Highway corridor (excluding village vicinity x < 300)
                if px >= 300.0 and abs(py - 400.0) < 60.0:
                    dist_edge = abs(py - 400.0) - 5.0  # half_w = 5.0
                    assert dist_edge >= 8.5 - 1e-6
                    assert dist_edge <= 27.0
                    if py > 400.0:
                        north_xs.append(px)
                    else:
                        south_xs.append(px)
                    if dist_edge < 14.0:
                        edge_row += 1
                    else:
                        deep_row += 1
                    if "bush" in sp:
                        hwy_bushes += 1
                    else:
                        hwy_trees += 1

                if abs(py - 1200.0) < 40.0:
                    assert abs(py - 1200.0) >= 4.0 - 1e-6
                    rail_count += 1

        # Both sides populated, multi-row depth (near edge + deeper canopy), trees + shrubs, railway belt
        assert len(north_xs) >= 30
        assert len(south_xs) >= 30
        assert edge_row >= 15
        assert deep_row >= 25
        assert hwy_trees >= 30
        assert hwy_bushes >= 15
        assert rail_count >= 20

        # Verify organic periodic scenic clearings exist (>= 60 m gap along south side unaffected by farmland)
        south_xs.sort()
        max_gap = max(south_xs[i + 1] - south_xs[i] for i in range(len(south_xs) - 1))
        assert max_gap >= 60.0, f"Expected scenic clearing >= 60 m, max gap was {max_gap:.1f} m"

    def test_vacant_commercial_urban_envelope_gap_infill_and_hardscape_clearance(
        self, tmp_path: Path
    ) -> None:
        from shapely.geometry import Point, box

        # 1.0 m terrain grid (like ivanovo_city_slice): 700 x 700 m
        n = 700
        materials = ["UrbanTurf", "Concrete", "Asphalt", "Pebbles", "Sand", "Water"]
        layers = np.zeros((n, n), dtype=np.uint8)
        # Giant 300x200 m commercial/vacant landcover polygon painted Concrete at [200..500] x [200..400]
        layers[200:400, 200:500] = 1
        # River beach Pebbles/Sand strip at [200..240] x [200..400] (must stay strictly clear!)
        layers[200:400, 200:225] = 3
        layers[200:400, 225:235] = 4

        class _FineUrbanBuild:
            def __init__(self) -> None:
                self.elevations = np.full((n, n), 115.0, dtype=np.float32)
                self.layers = layers
                self.materials = materials
                self.origin_x = 0.0
                self.origin_y = 0.0
                self.cell_size_m = 1.0

        build = _FineUrbanBuild()

        # Surrounding ring of urban buildings on all 4 sides around the empty [200..500] x [200..400] gap
        buildings: list[BuildingFootprint] = []
        bid = 4000
        ring_coords = [
            (120.0, 250.0), (120.0, 350.0),  # west side
            (540.0, 250.0), (540.0, 350.0),  # east side
            (250.0, 120.0), (420.0, 120.0),  # south side
            (250.0, 450.0), (420.0, 450.0),  # north side
        ]
        for bx, by in ring_coords:
            buildings.append(
                BuildingFootprint(
                    osm_id=bid,
                    ring=rectangle(30.0, 16.0, bx, by),
                    klass="apartments",
                    height_m=15.0,
                    levels=5.0,
                    name="",
                    area_m2=480.0,
                    height_source="default",
                )
            )
            bid += 1

        # AZS concrete forecourt at the west edge of the commercial zone (must stay >= 0.9m clear!)
        azs_apron = box(250.0, 355.0, 295.0, 390.0)
        road = self._Road(points=[(50.0, 415.0), (650.0, 415.0)], width_m=10.0, highway="secondary", osm_id=41)

        _, stats = export_vegetation(
            [],
            build,
            level_id="lvl",
            level_dir=tmp_path,
            roads=[road],
            buildings=buildings,
            urban_hardscape_geoms=[azs_apron],
            max_trees=4000,
            beamng_dir=False,
            include_groundcover=False,
            include_shelterbelts=False,
        )

        # Count placed stems inside the vacant commercial gap [240..490] x [200..350] (3.75 ha)
        gap_stems = 0
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                px, py = float(item["pos"][0]), float(item["pos"][1])
                pt = Point(px, py)
                # Strictly outside AZS apron (>= 0.9 m)
                assert pt.distance(azs_apron) >= 0.9 - 1e-6
                # Strictly off Pebbles/Sand/Water terrain cells
                mat_i = int(layers[round(py), round(px)])
                assert mat_i not in {3, 4, 5}
                if 240.0 <= px <= 490.0 and 200.0 <= py <= 350.0:
                    gap_stems += 1

        gap_density = gap_stems / (250.0 * 150.0 / 10000.0)
        assert stats.urban_infill_trees_placed > 0
        assert gap_density >= 18.0, f"Expected >= 18 stems/ha on vacant commercial gap, got {gap_density:.1f}"

    def test_courtyard_edge_bushes_frame_apartment_near_curb(self, tmp_path: Path) -> None:
        from shapely.geometry import LineString, Point, Polygon, box

        # 1.0 m terrain grid with dilated Concrete apron halo around apartment (like Sheremetevsky 72)
        n = 256
        materials = ["UrbanTurf", "Concrete", "Asphalt"]
        layers = np.zeros((n, n), dtype=np.uint8)
        layers[90:145, 70:160] = 1  # dilated terrain Concrete around apartment [100..150] x [110..124]

        class _CourtBuild:
            def __init__(self) -> None:
                self.elevations = np.full((n, n), 110.0, dtype=np.float32)
                self.layers = layers
                self.materials = materials
                self.origin_x = 0.0
                self.origin_y = 0.0
                self.cell_size_m = 1.0

        build = _CourtBuild()
        apt = BuildingFootprint(
            osm_id=910,
            ring=rectangle(50.0, 14.0, 100.0, 110.0),
            klass="apartments",
            height_m=15.0,
            levels=5.0,
            name="",
            area_m2=700.0,
            height_source="default",
        )
        apt_poly = Polygon(apt.ring)
        # Actual 3D sidewalk apron hugs the south facade closely (y in [108.5..110.0]);
        # open courtyard verge sits between y=102..107.5, and service road runs at y=97.0 (half_w=3.0 -> curb y=100.0)
        apron_hardscape = box(99.0, 108.5, 151.0, 110.0)
        road = self._Road(points=[(40.0, 97.0), (210.0, 97.0)], width_m=6.0, highway="residential", osm_id=92)
        road_line = LineString(road.points)

        _, stats = export_vegetation(
            [],
            build,
            level_id="lvl",
            level_dir=tmp_path,
            roads=[road],
            buildings=[apt],
            urban_hardscape_geoms=[apron_hardscape],
            max_trees=500,
            beamng_dir=False,
            include_groundcover=False,
            include_shelterbelts=False,
        )

        edge_bushes = 0
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                px, py = float(item["pos"][0]), float(item["pos"][1])
                sp = str(item["type"])
                is_bush = "bush" in sp
                pt = Point(px, py)
                assert pt.distance(apron_hardscape) >= 0.9 - 1e-6
                assert pt.distance(road_line) >= 3.0 + (1.6 if is_bush else 2.6) - 1e-6
                assert pt.distance(apt_poly) >= (2.0 if is_bush else 3.2) - 1e-6
                if is_bush and sp in {"tree_beech_bush_a", "tree_beech_bush_b", "tree_oak_bush_a"}:
                    if 2.2 <= pt.distance(apt_poly) <= 10.0:
                        edge_bushes += 1

        assert stats.urban_trees_placed >= 10
        assert edge_bushes >= 3, f"Expected >= 3 framing courtyard edge bushes, got {edge_bushes}"

    def test_floor_area_core_priority_and_proportional_urban_budgets_on_large_map(
        self, tmp_path: Path
    ) -> None:
        from types import SimpleNamespace

        from ivanovo2beam.vegetation.forest import _build_urban_core_grid, _urban_core_score

        # 4096 m x 4096 m map @ 4.0 m cell_size (mirrors ivanovo_shuya_v2 coarse grid scaling)
        n = 1024
        build = SimpleNamespace(
            elevations=np.full((n, n), 120.0, dtype=np.float32),
            layers=np.zeros((n, n), dtype=np.uint8),
            materials=["Grass"],
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=4.0,
        )

        buildings: list[BuildingFootprint] = []
        roads: list[TestUrbanCanopyInfillAndShelterbelts._Road] = []
        bid = 1
        rid = 1

        # District A: Multi-storey downtown core at [400..700] x [400..700] (9 ha, 6x 9-storey apartments)
        for ix in range(3):
            for iy in range(2):
                bx = 425.0 + ix * 90.0
                by = 435.0 + iy * 130.0
                buildings.append(
                    BuildingFootprint(
                        osm_id=bid,
                        ring=rectangle(50.0, 16.0, bx, by),
                        klass="apartments",
                        height_m=28.0,
                        levels=9.0,
                        name="",
                        area_m2=800.0,
                        height_source="default",
                    )
                )
                bid += 1
        for k in range(3):
            y_r = 415.0 + k * 135.0
            roads.append(self._Road(points=[(380.0, y_r), (720.0, y_r)], width_m=10.0, highway="secondary", osm_id=rid))
            rid += 1

        # District B: Dense tiny-garage / dacha suburb at [2400..2700] x [2400..2700]
        # (42 tiny 25 m² sheds + 12 long suburban roads that would overwhelm naive 1-vs-3 counting & boulevard budgets!)
        for ix in range(7):
            for iy in range(6):
                bx = 2410.0 + ix * 42.0
                by = 2410.0 + iy * 46.0
                buildings.append(
                    BuildingFootprint(
                        osm_id=bid,
                        ring=rectangle(5.0, 5.0, bx, by),
                        klass="garage",
                        height_m=3.0,
                        levels=1.0,
                        name="",
                        area_m2=25.0,
                        height_source="default",
                    )
                )
                bid += 1
        # Add private houses in a nearby suburban strip to verify private-yard proportional slice
        for i in range(6):
            buildings.append(
                BuildingFootprint(
                    osm_id=bid,
                    ring=rectangle(10.0, 10.0, 420.0 + i * 45.0, 760.0),
                    klass="house",
                    height_m=5.0,
                    levels=1.0,
                    name="",
                    area_m2=100.0,
                    height_source="default",
                )
            )
            bid += 1
        for k in range(12):
            y_s = 2360.0 + k * 34.0
            roads.append(self._Road(points=[(2200.0, y_s), (3400.0, y_s)], width_m=7.0, highway="residential", osm_id=rid))
            rid += 1

        # Verify gross-floor-area urban core score strictly prioritizes 9-storey downtown over 42 tiny garages
        core_grid = _build_urban_core_grid(buildings)
        downtown_score = _urban_core_score(550.0, 550.0, core_grid)
        garage_suburb_score = _urban_core_score(2550.0, 2550.0, core_grid)
        assert downtown_score > garage_suburb_score * 4, (
            f"Expected multi-storey downtown ({downtown_score}) >> tiny-garage suburb ({garage_suburb_score})"
        )

        # Competing huge rural forest so reserved urban budget is tight (45% of 2000 = 900 urban stems)
        rural_forest = VegetationArea(
            osm_id=9801,
            ring=rectangle(1000.0, 1000.0, 2900.0, 200.0),
            kind="forest",
            area_m2=1_000_000.0,
        )
        downtown_park = VegetationArea(
            osm_id=9802,
            ring=rectangle(80.0, 80.0, 510.0, 500.0),
            kind="park",
            area_m2=6400.0,
            is_urban_green=True,
        )

        _, stats = export_vegetation(
            [rural_forest, downtown_park],
            build,
            level_id="lvl",
            level_dir=tmp_path,
            roads=roads,
            buildings=buildings,
            max_trees=2000,
            beamng_dir=False,
            include_groundcover=False,
            include_shelterbelts=False,
        )

        # Sightline infill MUST get its proportional share despite 12 km of suburban boulevard roads!
        assert stats.urban_trees_placed >= 880  # ~45% reserved of 2000
        assert stats.urban_infill_trees_placed >= 150, (
            f"Expected proportional sightline infill share >= 150, got {stats.urban_infill_trees_placed}"
        )

        downtown_count = 0
        suburb_count = 0
        for json_file in (tmp_path / "forest").glob("*.forest4.json"):
            for line in json_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                px, py, _ = json.loads(line)["pos"]
                if 400.0 <= px <= 700.0 and 400.0 <= py <= 700.0:
                    downtown_count += 1
                elif 2400.0 <= px <= 2700.0 and 2400.0 <= py <= 2700.0:
                    suburb_count += 1

        downtown_density = downtown_count / 9.0
        suburb_density = suburb_count / 9.0
        assert downtown_density >= 30.0, f"Expected downtown >= 30 stems/ha, got {downtown_density:.1f}"
        assert downtown_density > suburb_density * 1.5, (
            f"Expected downtown ({downtown_density:.1f}/ha) > 1.5x garage suburb ({suburb_density:.1f}/ha)"
        )
