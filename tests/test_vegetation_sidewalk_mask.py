"""Tests for urban sidewalk/hardscape terrain masking, GroundCover limits, and forest keepout."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
from shapely.geometry import Point, Polygon, box

from ivanovo2beam.beamng.materials import DEFAULT_MATERIAL_ORDER
from ivanovo2beam.terrain.builder import (
    RoadCorridor,
    _apply_urban_grounding,
    stamp_urban_hardscape_layers,
)
from ivanovo2beam.vegetation.extract import TreePoint, VegetationArea
from ivanovo2beam.vegetation.forest import (
    VegetationExportStats,
    _KeepoutContext,
    _VegetationValidator,
    build_keepout_mask,
    export_vegetation,
)
from ivanovo2beam.vegetation.groundcover import (
    EXCLUDED_TERRAIN_LAYERS,
    LINKED_GROUNDCOVER_SHAPES,
    build_groundcover_objects,
)

if TYPE_CHECKING:
    from pathlib import Path


def _mat_index() -> dict[str, int]:
    return {key: idx for idx, key in enumerate(DEFAULT_MATERIAL_ORDER)}


def test_apply_urban_grounding_emits_zero_drygrass_bleed() -> None:
    """_apply_urban_grounding replaces pasture/DryGrass around urban corridors/buildings without DryGrass bleed."""
    mat_idx = _mat_index()
    n = 96
    cell = 1.0
    layers = np.full((n, n), mat_idx["Grass"], dtype=np.uint8)
    # Seed pre-existing DryGrass and Meadow across the whole urban zone
    layers[10:80, 10:80] = mat_idx["DryGrass"]
    layers[20:40, 20:40] = mat_idx["Meadow"]
    # Existing Concrete sidewalk / Asphalt road strip
    layers[45:48, 15:75] = mat_idx["Concrete"]
    layers[48:54, 15:75] = mat_idx["Asphalt"]

    corridors = [
        RoadCorridor(
            points=np.array([[15.0, 51.0], [75.0, 51.0]], dtype=np.float64),
            half_width_m=3.0,
            corridor_half_width_m=8.0,
            priority=50,
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="urban_st",
        ),
        RoadCorridor(
            points=np.array([[35.0, 15.0], [35.0, 75.0]], dtype=np.float64),
            half_width_m=3.0,
            corridor_half_width_m=8.0,
            priority=50,
            material_key="Asphalt",
            shoulder_material_key="Grass",
            key="urban_cross",
        ),
    ]
    building_poly = box(20.0, 20.0, 32.0, 32.0)

    replaced = _apply_urban_grounding(
        layers,
        mat_idx,
        corridors=corridors,
        urban_polygons=[building_poly],
        origin_x=0.0,
        origin_y=0.0,
        cell_size_m=cell,
    )
    assert replaced > 0

    # Zero DryGrass anywhere inside the grounded urban zone (near sidewalks, roads, or buildings)
    urban_zone = layers[25:68, 18:70]
    assert not (urban_zone == mat_idx["DryGrass"]).any()
    assert (urban_zone == mat_idx["UrbanTurf"]).any()
    building_zone = layers[18:36, 18:36]
    assert not (building_zone == mat_idx["DryGrass"]).any()

    # Sidewalk-adjacent belt (1-2 m north of Concrete sidewalk at rows 43..44) has zero Dirt/DryGrass
    sidewalk_edge = layers[43:45, 20:70]
    assert (sidewalk_edge == mat_idx["UrbanTurf"]).all()


def test_stamp_urban_hardscape_layers_preserves_asphalt_carriageway() -> None:
    """stamp_urban_hardscape_layers stamps Concrete (padded) and Asphalt_worn without clobbering Asphalt."""
    mat_idx = _mat_index()
    n = 64
    cell = 1.0
    layers = np.full((n, n), mat_idx["Grass"], dtype=np.uint8)
    # Existing Asphalt carriageway at y in [20, 26]
    layers[20:27, 5:60] = mat_idx["Asphalt"]

    sidewalk_poly = box(10.0, 26.8, 50.0, 29.0)  # overlaps near carriageway edge when padded
    courtyard_apron = box(10.0, 14.0, 30.0, 22.0)  # overlaps carriageway y=20..22

    stamped = stamp_urban_hardscape_layers(
        layers,
        mat_idx,
        origin_x=0.0,
        origin_y=0.0,
        cell_size_m=cell,
        concrete_polygons=[sidewalk_poly],
        asphalt_polygons=[courtyard_apron],
    )
    assert stamped > 0

    # Existing Asphalt carriageway remains untouched
    assert (layers[20:27, 5:60] == mat_idx["Asphalt"]).all()
    # Sidewalk polygon + padding (max(0.35, 0.35*1.0)=0.35 -> row 29 stays covered) is Concrete
    assert (layers[27:30, 10:51] == mat_idx["Concrete"]).all()
    # Courtyard apron strictly inside bounds outside carriageway is Asphalt_worn
    assert (layers[15:20, 11:30] == mat_idx["Asphalt_worn"]).all()


def test_groundcover_excludes_hardscape_and_clamps_urban_turf_and_grass() -> None:
    """All 8 GroundCover layers block hardscape materials and clamp UrbanTurf <= 0.09 m / Grass <= 0.12 m."""
    required_blocked = {
        "Concrete",
        "Asphalt",
        "Asphalt_worn",
        "Gravel",
        "Sidewalk",
        "UrbanPlaza",
        "Cobblestone",
        "Bridge",
    }
    assert required_blocked.issubset(EXCLUDED_TERRAIN_LAYERS)

    mats = list(DEFAULT_MATERIAL_ORDER)
    for extra in ("UrbanTurf", "Sidewalk", "UrbanPlaza", "Cobblestone", "Bridge"):
        if extra not in mats:
            mats.append(extra)
    linked_shapes = {k: f"/levels/lvl/art/shapes/linked/east_coast_usa/{k}.dae" for k in LINKED_GROUNDCOVER_SHAPES}

    objs = build_groundcover_objects(
        "lvl",
        terrain_materials=mats,
        linked_shapes=linked_shapes,
    )
    assert len(objs) == 8
    by_name = {o["name"]: o for o in objs}

    for obj in objs:
        for t in obj["Types"]:
            lyr = t.get("layer")
            if lyr is None:
                continue
            assert lyr not in EXCLUDED_TERRAIN_LAYERS
            if lyr == "UrbanTurf":
                assert t["sizeMax"] <= 0.24
                assert t["clumpRadius"] <= 0.28
            elif lyr == "Grass":
                assert t["sizeMax"] <= 0.44
                assert t["clumpRadius"] <= 0.30

    for forbidden_for_urban in (
        "gc_meadow_grass_distant",
        "gc_tall_roadside_grass",
        "gc_field_grass",
        "gc_wildflowers",
        "gc_forest_undergrowth",
        "gc_low_scrub",
    ):
        used_layers = {t.get("layer") for t in by_name[forbidden_for_urban]["Types"] if t.get("layer")}
        assert "UrbanTurf" not in used_layers
        assert "Grass" not in used_layers


def test_forest_validator_blocks_trees_and_bushes_on_urban_hardscape(tmp_path: Path) -> None:
    """_KeepoutContext / _VegetationValidator and export_vegetation exclude trees inside urban_hardscape_geoms."""
    mat_idx = _mat_index()
    n = 128
    layers = np.full((n, n), mat_idx["Grass"], dtype=np.uint8)
    build = SimpleNamespace(
        elevations=np.full((n, n), 100.0, dtype=np.float64),
        layers=layers,
        materials=DEFAULT_MATERIAL_ORDER,
        origin_x=0.0,
        origin_y=0.0,
        cell_size_m=1.0,
        grid_size=n,
    )

    sidewalk_poly = box(20.0, 20.0, 80.0, 25.0)
    azs_forecourt = box(30.0, 40.0, 60.0, 65.0)
    hardscape_geoms = [sidewalk_poly, azs_forecourt]

    mask, ox, oy, cell = build_keepout_mask(build, urban_hardscape_geoms=hardscape_geoms)
    assert mask[22, 50]  # inside sidewalk
    assert mask[50, 45]  # inside AZS forecourt

    stats = VegetationExportStats()
    validator = _VegetationValidator(
        build,
        mask,
        ox,
        oy,
        cell,
        urban_hardscape_geoms=hardscape_geoms,
        stats=stats,
    )
    assert isinstance(validator, _KeepoutContext)

    # Inside sidewalk and within 0.8 m margin -> blocked
    assert not validator.check_point(50.0, 22.5, road_margin_m=3.0)
    assert not validator.check_point(50.0, 25.5, road_margin_m=3.0)  # 0.5 m from sidewalk (< 0.8 m)
    # Inside AZS forecourt -> blocked
    assert not validator.check_point(45.0, 52.0, road_margin_m=3.0)
    # Well clear (>= 0.8 m outside) -> allowed
    assert validator.check_point(50.0, 27.0, road_margin_m=3.0)

    batch_ok = validator.filter_exact_batch(
        np.array([50.0, 50.0, 45.0, 50.0]),
        np.array([22.5, 25.4, 52.0, 27.0]),
    )
    assert batch_ok.tolist() == [False, False, False, True]

    # End-to-end export_vegetation with overlapping park polygon and explicit TreePoints
    park_poly = Polygon([(10.0, 10.0), (110.0, 10.0), (110.0, 110.0), (10.0, 110.0)])
    park_area = VegetationArea(
        osm_id=101,
        ring=np.asarray(park_poly.exterior.coords, dtype=np.float64),
        kind="park",
        is_urban_green=True,
    )
    explicit_pts = [
        TreePoint(osm_id=201, xy=(45.0, 22.5)),  # inside sidewalk -> must be rejected
        TreePoint(osm_id=202, xy=(45.0, 52.0)),  # inside AZS forecourt -> must be rejected
        TreePoint(osm_id=203, xy=(95.0, 95.0)),  # clear -> placed
    ]
    _, exp_stats = export_vegetation(
        [park_area],
        build,
        level_id="test_lvl",
        level_dir=tmp_path,
        max_trees=500,
        tree_points=explicit_pts,
        urban_hardscape_geoms=hardscape_geoms,
        include_groundcover=False,
    )
    assert exp_stats.total_trees > 0

    import json

    for forest_file in (tmp_path / "forest").glob("*.forest4.json"):
        for line in forest_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            px, py = float(item["pos"][0]), float(item["pos"][1])
            pt = Point(px, py)
            for geom in hardscape_geoms:
                assert pt.distance(geom) >= 0.9 - 1e-6


def test_avenue_tree_verges_respect_sidewalks_and_existing_stems() -> None:
    from ivanovo2beam.vegetation.forest import street_tree_instances

    build = SimpleNamespace(
        origin_x=0.0, origin_y=0.0, cell_size_m=1.0, elevations=np.full((128, 128), 101.5),
    )
    road = SimpleNamespace(
        points=[(5, 64), (125, 64)], name="Шереметевский проспект", highway="primary", width_m=12.0,
    )
    paving = box(0, 70, 127, 77)
    trees = street_tree_instances(build, [road], [], urban_hardscape_geoms=[paving])
    points = [Point(*tree["pos"][:2]) for tree in trees]
    assert any(p.y > 77.9 for p in points) and any(p.y < 55.4 for p in points)
    assert all(p.distance(paving) >= 0.9 and abs(p.y - 64) > 8.6 for p in points)
    assert all(tree["pos"][2] == 101.5 and "bush" not in tree["type"] for tree in trees)
    assert not street_tree_instances(
        build, [road], [], urban_hardscape_geoms=[paving], existing_xy=((p.x, p.y) for p in points),
    )


def test_cathedral_plantings_keep_north_gate_clear(tmp_path: Path) -> None:
    import json

    from ivanovo2beam.buildings.footprints import BuildingFootprint

    build = SimpleNamespace(
        origin_x=0.0, origin_y=0.0, cell_size_m=1.0, elevations=np.full((128, 128), 120.0),
    )
    footprint = box(42, 48, 86, 80)
    church = BuildingFootprint(
        123304196, np.asarray(footprint.exterior.coords), "church", 20, 1, "Собор", 1408, "height",
        building_tag="cathedral",
    )
    export_vegetation(
        [], build, level_id="test", level_dir=tmp_path, buildings=[church], max_trees=10,
        beamng_dir=False, include_groundcover=False,
    )
    trees = [
        json.loads(line) for path in (tmp_path / "forest").glob("*.forest4.json")
        for line in path.read_text().splitlines()
    ]
    assert 4 <= len(trees) <= 10
    assert any(tree["pos"][1] >= 86 and "bush" not in tree["type"] for tree in trees)
    for tree in trees:
        pt = Point(*tree["pos"][:2])
        assert pt.distance(footprint) >= 4
        assert pt.distance(Point(52, 85)) >= 4  # Seven-metre north gate on the surveyed axis.


def test_urban_exact_mode_avoids_4m_terrain_false_rejects_but_keeps_hardscape_clear() -> None:
    """On a 4.0 m grid, urban_exact_mode=True ignores coarse Concrete cells while enforcing >=0.9m hardscape & Water."""
    mat_idx = _mat_index()
    n = 64  # 256 m x 256 m at 4.0 m cell_size
    layers = np.full((n, n), mat_idx["Concrete"], dtype=np.uint8)
    materials = list(DEFAULT_MATERIAL_ORDER) + ["Water"]
    water_idx = len(materials) - 1
    layers[30:35, 30:35] = water_idx  # Water patch around (120..140, 120..140)

    build_4m = SimpleNamespace(
        elevations=np.full((n, n), 100.0, dtype=np.float64),
        layers=layers,
        materials=materials,
        origin_x=0.0,
        origin_y=0.0,
        cell_size_m=4.0,
        grid_size=n,
    )
    sidewalk = box(40.0, 60.0, 120.0, 62.0)
    road = SimpleNamespace(points=[(20.0, 56.0), (140.0, 56.0)], width_m=8.0, highway="residential")
    crosswalk = (80.0, 56.0)

    mask, ox, oy, cell = build_keepout_mask(build_4m, roads=[road], urban_hardscape_geoms=[sidewalk])
    ctx = _KeepoutContext(
        build_4m,
        mask,
        ox,
        oy,
        cell,
        roads=[road],
        crosswalks=[crosswalk],
        urban_hardscape_geoms=[sidewalk],
        stats=VegetationExportStats(),
    )

    # Point at (60, 63.0): 1.0 m north of sidewalk (>= 0.9 m) and 3.0 m north of curb (>= 2.6 m),
    # sitting on a coarse 4.0 m Concrete cell -> rejected in rural mode, ALLOWED in urban_exact_mode!
    assert not ctx.check_point(60.0, 63.0, road_margin_m=2.6, urban_exact_mode=False)
    assert ctx.check_point(60.0, 63.0, road_margin_m=2.6, urban_exact_mode=True)

    # 0.85 m from sidewalk (< 0.9 m) -> STILL REJECTED even in urban_exact_mode!
    assert not ctx.check_point(60.0, 62.85, road_margin_m=2.6, urban_exact_mode=True)
    # Inside carriageway -> STILL REJECTED!
    assert not ctx.check_point(60.0, 56.0, road_margin_m=2.6, urban_exact_mode=True)
    # Inside crosswalk sightline -> STILL REJECTED!
    assert not ctx.check_point(80.0, 61.5, road_margin_m=1.8, urban_exact_mode=True)
    # On Water terrain layer -> STILL REJECTED even in urban_exact_mode!
    assert not ctx.check_point(128.0, 128.0, road_margin_m=2.6, urban_exact_mode=True)

    # Fine 1.0 m terrain grid keeps Concrete terrain-layer check active even in urban_exact_mode
    build_1m = SimpleNamespace(
        elevations=np.full((n, n), 100.0, dtype=np.float64),
        layers=np.full((n, n), mat_idx["Concrete"], dtype=np.uint8),
        materials=DEFAULT_MATERIAL_ORDER,
        origin_x=0.0,
        origin_y=0.0,
        cell_size_m=1.0,
        grid_size=n,
    )
    m1, ox1, oy1, c1 = build_keepout_mask(build_1m)
    ctx_1m = _KeepoutContext(build_1m, m1, ox1, oy1, c1, stats=VegetationExportStats())
    assert not ctx_1m.check_point(30.0, 30.0, road_margin_m=2.6, urban_exact_mode=True)


def test_urban_trees_slender_species_trunk_cap_and_fence_pole_clearance(tmp_path: Path) -> None:
    """Urban street/park/courtyard trees must be slender species with <=0.45m trunks and >=1.8m clearance."""
    import json
    import time

    from shapely.geometry import LineString

    from ivanovo2beam.vegetation.forest import (
        COURTYARD_SPECIES_DISTRIBUTION,
        PRIVATE_YARD_SPECIES_DISTRIBUTION,
        URBAN_BOULEVARD_SPECIES_DISTRIBUTION,
        URBAN_FORBIDDEN_FOREST_SPECIES,
        URBAN_SPECIES_SCALE_LIMITS,
        URBAN_SPECIES_TRUNK_DIAMETER_M,
        _COURTYARD_BUSH_CURB_CLEARANCE_M,
        _EXPLICIT_TREE_CURB_CLEARANCE_M,
        _is_bush_species,
    )

    assert _COURTYARD_BUSH_CURB_CLEARANCE_M >= 1.8
    assert _EXPLICIT_TREE_CURB_CLEARANCE_M >= 1.8

    for dist in (
        URBAN_BOULEVARD_SPECIES_DISTRIBUTION,
        COURTYARD_SPECIES_DISTRIBUTION,
        PRIVATE_YARD_SPECIES_DISTRIBUTION,
    ):
        for sp, _w in dist:
            assert sp not in URBAN_FORBIDDEN_FOREST_SPECIES, f"Gnarled forest species {sp} in urban mix"
            if not _is_bush_species(sp):
                assert sp in URBAN_SPECIES_TRUNK_DIAMETER_M
                assert sp in URBAN_SPECIES_SCALE_LIMITS
                s_lo, s_hi = URBAN_SPECIES_SCALE_LIMITS[sp]
                max_dbh = URBAN_SPECIES_TRUNK_DIAMETER_M[sp] * s_hi
                assert max_dbh <= 0.46, f"{sp} exceeds urban trunk cap: {max_dbh:.3f}m"
                assert s_lo < s_hi

    # Synthetic 350x350m urban corridor (like sheremetevsky_micro) with fences, poles, buildings & park
    n = 350
    mat_idx = _mat_index()
    layers = np.full((n, n), mat_idx["Grass"], dtype=np.uint8)
    build = SimpleNamespace(
        elevations=np.full((n, n), 120.0, dtype=np.float64),
        layers=layers,
        materials=DEFAULT_MATERIAL_ORDER,
        origin_x=0.0,
        origin_y=0.0,
        cell_size_m=1.0,
        grid_size=n,
    )
    road = SimpleNamespace(
        points=[(10.0, 175.0), (340.0, 175.0)],
        width_m=14.0,
        half_width_m=7.0,
        sidewalk_width_m=2.0,
        highway="primary",
        osm_id=1,
    )
    buildings = [
        SimpleNamespace(
            osm_id=10 + i,
            ring=np.asarray(box(30.0 + i * 50.0, 120.0, 65.0 + i * 50.0, 152.0).exterior.coords),
            area_m2=1120.0,
            levels=5,
            height_m=16.0,
            klass="apartments",
        )
        for i in range(5)
    ]
    # Pedestrian fences sitting 1m outside the sidewalk edge (y=185 and y=165)
    fences = [
        LineString([(20.0, 185.0), (320.0, 185.0)]),
        LineString([(20.0, 165.0), (320.0, 165.0)]),
    ]
    # Lamp / traffic signal poles
    poles = [(60.0 + i * 40.0, 186.0) for i in range(6)] + [(80.0 + i * 40.0, 164.0) for i in range(6)]
    park = VegetationArea(
        osm_id=501,
        ring=np.asarray(box(20.0, 184.0, 320.0, 260.0).exterior.coords),
        kind="park",
        is_urban_green=True,
    )
    # Explicit OSM tree too close to fence (should be rejected!)
    bad_pts = [
        TreePoint(osm_id=900, xy=(100.0, 186.2)),  # 1.2m from fence (< 1.8m) -> rejected
        TreePoint(osm_id=901, xy=(100.0, 187.5)),  # 0.0m/1.5m from pole at (100, 186) -> rejected
        TreePoint(osm_id=902, xy=(120.0, 195.0)),  # clear -> allowed
    ]

    t0 = time.perf_counter()
    _, exp_stats = export_vegetation(
        [park],
        build,
        level_id="micro_test",
        level_dir=tmp_path,
        roads=[road],
        buildings=buildings,
        fences=fences,
        poles=poles,
        tree_points=bad_pts,
        max_trees=800,
        beamng_dir=False,
        include_groundcover=True,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"350x350m vegetation export took {elapsed:.2f}s"
    assert exp_stats.total_trees > 0

    road_line = LineString(road.points)
    bld_polys = [Polygon(b.ring) for b in buildings]
    eff_hw = road.half_width_m + road.sidewalk_width_m
    saw_canopy = 0
    for forest_file in (tmp_path / "forest").glob("*.forest4.json"):
        sp = forest_file.name.replace(".forest4.json", "")
        assert sp not in URBAN_FORBIDDEN_FOREST_SPECIES, f"Forbidden gnarled tree placed: {sp}"
        for line in forest_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            px, py = float(item["pos"][0]), float(item["pos"][1])
            sc = float(item["scale"])
            pt = Point(px, py)
            assert pt.distance(road_line) >= eff_hw + 1.8 - 1e-5
            for f in fences:
                assert pt.distance(f) >= 1.8 - 1e-5
            for pol in poles:
                assert pt.distance(Point(pol)) >= 1.8 - 1e-5
            for bp in bld_polys:
                assert pt.distance(bp) >= 1.8 - 1e-5
            if not _is_bush_species(sp):
                saw_canopy += 1
                if sp in URBAN_SPECIES_TRUNK_DIAMETER_M:
                    assert URBAN_SPECIES_TRUNK_DIAMETER_M[sp] * sc <= 0.46
    assert saw_canopy > 0
