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
