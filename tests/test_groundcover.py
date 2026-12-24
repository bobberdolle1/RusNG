"""Unit tests for upgraded GroundCover density/radius and strict paved exclusion."""

from __future__ import annotations

from ivanovo2beam.beamng.materials import DEFAULT_MATERIAL_ORDER
from ivanovo2beam.vegetation.groundcover import (
    EXCLUDED_TERRAIN_LAYERS,
    LINKED_GROUNDCOVER_SHAPES,
    VALID_SEASONS,
    build_groundcover_objects,
    groundcover_reach_by_layer,
)


def test_groundcover_density_and_radius_upgraded() -> None:
    layers = ["Grass", "UrbanTurf", "Meadow", "DryGrass", "Field", "Dirt", "ForestFloor"]
    objs = build_groundcover_objects("ivanovo_visual_lab", terrain_materials=layers)
    by_name = {o["name"]: o for o in objs}

    close = by_name["gc_meadow_grass_close"]
    assert close["maxElements"] >= 380000
    assert close["radius"] >= 95.0

    tall = by_name["gc_tall_roadside_grass"]
    assert tall["maxElements"] >= 260000
    assert tall["radius"] >= 95.0


def test_groundcover_strictly_excludes_all_paved_layers() -> None:
    required_excluded = {
        "UrbanHardscape",
        "UrbanPlaza",
        "Sidewalk",
        "Asphalt",
        "Asphalt_worn",
        "AZS",
        "Parking",
        "RoadVerge",
        "RoadsideTurf",
        "Dirt",
    }
    assert required_excluded.issubset(EXCLUDED_TERRAIN_LAYERS)

    all_layers = sorted(required_excluded) + ["Grass", "Meadow", "ForestFloor"]
    objs = build_groundcover_objects("ivanovo_visual_lab", terrain_materials=all_layers)
    assert len(objs) > 0
    for obj in objs:
        for t in obj.get("Types", []):
            lyr = t.get("layer", "")
            if lyr:
                assert lyr not in required_excluded, f"{obj['name']} leaked onto paved layer {lyr}"


def test_road_clearance_covers_every_seasonal_billboard_and_linked_shape() -> None:
    for layers in (DEFAULT_MATERIAL_ORDER, ("Grass",), ("Grass2", "Grass3", "GrassDry")):
        reach = groundcover_reach_by_layer(layers)
        for season in VALID_SEASONS:
            objects = build_groundcover_objects(
                "lvl", terrain_materials=layers, linked_shapes=LINKED_GROUNDCOVER_SHAPES, season=season
            )
            for obj in objects:
                for plant in obj["Types"]:
                    if plant.get("probability"):
                        assert plant["clumpRadius"] + plant["sizeMax"] <= reach[plant["layer"]]


def test_groundcover_multi_layer_noise_variation_and_tidy_urban_lawns() -> None:
    layers = ["Grass", "UrbanTurf", "Meadow", "DryGrass", "Field", "Dirt", "ForestFloor"]
    objs = build_groundcover_objects("ivanovo_visual_lab", terrain_materials=layers)
    by_name = {o["name"]: o for o in objs}

    close = by_name["gc_meadow_grass_close"]
    urban_grass = [t for t in close["Types"] if t.get("layer") == "Grass"]
    urban_turf = [t for t in close["Types"] if t.get("layer") == "UrbanTurf"]
    assert len(urban_grass) >= 2
    assert len(urban_turf) >= 2
    # Urban lawns must have varied heights and tight clump radii with sizeExponent variation
    assert max(t["sizeMax"] for t in urban_turf) <= 0.24
    assert max(t["clumpRadius"] for t in urban_turf) <= 0.24
    assert max(t["sizeMax"] for t in urban_grass) <= 0.34
    assert max(t["clumpRadius"] for t in urban_grass) <= 0.28
    assert len({t["clumpExponent"] for t in urban_grass}) >= 2
    assert all("sizeExponent" in t for t in urban_grass + urban_turf)

    # Rural meadows & wildflowers use larger varied clumpRadius + clumpExponent (non-uniform drifts)
    distant = [t for t in by_name["gc_meadow_grass_distant"]["Types"] if t.get("layer") == "Meadow"]
    flowers = [t for t in by_name["gc_wildflowers"]["Types"] if t.get("layer") == "Meadow"]
    assert len(distant) >= 2
    assert len(flowers) >= 2
    assert max(t["clumpRadius"] for t in distant) > max(t["clumpRadius"] for t in urban_grass) * 3
    assert len({t["clumpExponent"] for t in distant}) >= 2
    assert all(t["clumpExponent"] >= 2.0 for t in flowers)
    assert all(t["sizeMax"] > max(u["sizeMax"] for u in urban_grass) for t in distant)
