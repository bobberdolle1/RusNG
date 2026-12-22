"""Unit tests for upgraded GroundCover density/radius and strict paved exclusion."""

from __future__ import annotations

from ivanovo2beam.vegetation.groundcover import (
    EXCLUDED_TERRAIN_LAYERS,
    build_groundcover_objects,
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
