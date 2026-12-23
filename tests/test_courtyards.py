"""Unit tests for courtyard hardscape connectivity and residential yard framing."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from ivanovo2beam.urban.courtyards import OsmCourtyardFeatures, plan_courtyard_blocks


def _make_building(osm_id: int, ring: list[tuple[float, float]], klass: str = "apartments") -> SimpleNamespace:
    poly = Polygon(ring)
    return SimpleNamespace(
        osm_id=osm_id,
        ring=np.asarray(ring, dtype=np.float64),
        holes=(),
        polygon=poly,
        area_m2=float(poly.area),
        klass=klass,
        building_tag=klass,
        archetype="apartment",
        levels=5,
        tags={"building": klass},
    )


def test_courtyard_block_emits_cohesive_hardscape_polygons() -> None:
    b1 = _make_building(101, [(0.0, 0.0), (24.0, 0.0), (24.0, 10.0), (0.0, 10.0)])
    b2 = _make_building(102, [(0.0, 32.0), (24.0, 32.0), (24.0, 42.0), (0.0, 42.0)])
    road = SimpleNamespace(
        points=np.asarray([[-12.0, -6.0], [36.0, -6.0]], dtype=np.float64),
        highway="residential",
        width_m=6.0,
    )
    feats = OsmCourtyardFeatures(
        playgrounds=(),
        pitches=(),
        parking_lots=(),
        parks=(),
        school_yards=(),
        garages=(),
        footpaths=(),
        driveways=(LineString([(-12.0, -6.0), (36.0, -6.0)]),),
        entrances=(),
    )

    plan = plan_courtyard_blocks(
        level_id="ivanovo_visual_lab",
        buildings=[b1, b2],
        osm_features=feats,
        keepout=None,
        ground_z=lambda _x, _y: 120.0,
        roads=[road],
    )
    assert len(plan.blocks) >= 1
    block = plan.blocks[0]
    assert len(block.hardscape_polygons) >= 1
    total_hs_area = sum(p.area for p in block.hardscape_polygons)
    # Apron around two 24x10m buildings + courtyard drive/parking connectors > 250 m^2
    assert total_hs_area > 250.0
    # Building interiors must NOT be covered by the hardscape apron
    for b in (b1, b2):
        center = b.polygon.centroid
        for hp in block.hardscape_polygons:
            assert not hp.contains(center)


def test_visual_lab_config_loads_2048_at_1_5m() -> None:
    from pathlib import Path
    import yaml

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "ivanovo_visual_lab.yaml"
    assert cfg_path.is_file()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert raw["level"]["id"] == "ivanovo_visual_lab"
    assert raw["level"]["terrain"]["grid_size"] == 2048
    assert raw["level"]["terrain"]["square_size_m"] == pytest.approx(1.5)
    assert raw["level"]["center"] == pytest.approx([40.978027, 57.005263], abs=1e-5)
    assert raw["gameplay"]["driving_school_enabled"] is False
    assert raw["interactive"]["enabled"] is False
    assert raw["buildings"]["max_buildings"] == 8000
    assert raw["vegetation"]["max_trees"] == 50000
    assert raw["build"]["bake_procedural_dds"] is True


def test_religious_footprint_excluded_from_courtyard_playgrounds() -> None:
    from types import SimpleNamespace
    from ivanovo2beam.urban.courtyards import plan_courtyard_blocks

    church = SimpleNamespace(
        osm_id=9001,
        klass="church",
        levels=4.0,
        area_m2=400.0,
        part=False,
        min_height_m=0.0,
        ring=[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0), (0.0, 0.0)],
        holes=(),
        tags={"building": "church", "amenity": "place_of_worship"},
    )
    res = plan_courtyard_blocks(buildings=[church])
    assert res.blocks == []
    assert res.total_playgrounds == 0


def test_curbside_parking_spots_and_beamng_sites_json(tmp_path) -> None:
    import json
    from types import SimpleNamespace
    import numpy as np
    from ivanovo2beam.urban.courtyards import (
        build_parking_sites_payload,
        export_parking_sites,
        generate_curbside_parking_spots,
    )

    avenue = SimpleNamespace(
        osm_id=101,
        highway="primary",
        drivable=True,
        bridge=False,
        tunnel=False,
        width_m=14.0,
        points=np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64),
    )
    spots = generate_curbside_parking_spots(
        [avenue],
        ground_z=lambda _x, _y: 112.5,
        spacing_m=12.0,
        junction_clear_m=12.0,
    )
    assert len(spots) >= 4
    assert all(s.source == "curbside" for s in spots)
    # Clear of intersections (endpoints x=0 and x=100)
    assert all(12.0 <= s.x <= 88.0 for s in spots)
    assert all(s.z == 112.5 for s in spots)

    payload = build_parking_sites_payload(spots, name="test_parking")
    assert len(payload["parkingSpots"]) == len(spots)
    first = payload["parkingSpots"][0]
    assert len(first["pos"]) == 3 and len(first["rot"]) == 4 and len(first["scl"]) == 3
    assert first["isMultiSpot"] is False

    out_path = export_parking_sites(spots, tmp_path)
    assert out_path.name == "parking.sites.json"
    assert out_path.parent.name == "facilities"
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(loaded["parkingSpots"]) == len(spots)


def test_flush_non_black_crossing_deck_and_warm_sodium_colors() -> None:
    from ivanovo2beam.beamng.night_lighting import DEFAULT_LIGHT_CATEGORIES
    from ivanovo2beam.roads.props import _LAMP_COLOR_LED, _LAMP_COLOR_SODIUM
    from ivanovo2beam.roads.railways import (
        CROSSING_DECK_RAISE_M,
        MATERIAL_RAIL_CROSSING_DECK,
        emit_railways_materials,
    )
    import json, tempfile
    from pathlib import Path

    assert 0.010 <= CROSSING_DECK_RAISE_M <= 0.025
    with tempfile.TemporaryDirectory() as td:
        mp = emit_railways_materials(Path(td), "test_lvl")
        doc = json.loads(mp.read_text(encoding="utf-8"))
        st = doc[MATERIAL_RAIL_CROSSING_DECK]["Stages"][0]
        assert "t_concrete_precast1" in st["baseColorMap"]
        assert "t_rubber_used_01" not in st["baseColorMap"]
        r, g, b, _ = st["baseColorFactor"]
        assert (r + g + b) / 3.0 >= 0.50

    assert _LAMP_COLOR_SODIUM == [1.0, 0.72, 0.36, 1.0]
    assert _LAMP_COLOR_LED == [1.0, 0.88, 0.70, 1.0]
    by_role = {c.role: c.default_rgb for c in DEFAULT_LIGHT_CATEGORIES}
    assert by_role["sodium"] == (1.0, 0.72, 0.36)
    assert by_role["led"] == (1.0, 0.88, 0.70)
