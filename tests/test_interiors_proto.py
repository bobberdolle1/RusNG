"""Unit tests for the Living Windows (Interior Mapping / room-box) prototype."""

from __future__ import annotations

import pytest

from ivanovo2beam.buildings.interiors_proto import (
    MAT_INTERIOR_ATLAS,
    MAT_INTERIOR_CURTAIN,
    MAT_INTERIOR_GLASS,
    ROOM_VARIANTS,
    generate_window_grid_interiors,
    pick_room_variant,
    resolve_quality,
)


def test_room_variant_library_complete() -> None:
    expected = {
        "soviet_apartment",
        "modern_apartment",
        "kitchen",
        "living_room",
        "stairwell",
        "office",
        "shop",
        "industrial",
    }
    assert expected.issubset(set(ROOM_VARIANTS.keys()))
    for variant in ROOM_VARIANTS.values():
        assert variant.depth_m > 0.5
        u0, v0, u1, v1 = variant.atlas_uv_rect()
        assert 0.0 <= u0 < u1 <= 1.0
        assert 0.0 <= v0 < v1 <= 1.0


def test_quality_fallback_shader_to_room_box() -> None:
    res = resolve_quality("shader")
    assert res.requested == "shader"
    assert res.effective == "room_box"
    assert res.fell_back is True
    assert res.reason is not None and "defaultMat.hlsl" in res.reason

    with pytest.raises(ValueError, match="Unknown living windows quality"):
        resolve_quality("raytraced_ultra")


def test_determinism_across_regenerations() -> None:
    a = generate_window_grid_interiors(
        osm_id=123456789,
        floors=5,
        cols=6,
        stairwell_col=2,
        quality="room_box",
    )
    b = generate_window_grid_interiors(
        osm_id=123456789,
        floors=5,
        cols=6,
        stairwell_col=2,
        quality="room_box",
    )
    assert a.mesh.positions == b.mesh.positions
    assert a.mesh.normals == b.mesh.normals
    assert a.mesh.uvs == b.mesh.uvs
    assert a.mesh.triangles == b.mesh.triangles
    assert a.mesh.triangle_materials == b.mesh.triangle_materials
    assert a.materials_json == b.materials_json
    assert [w.variant.key for w in a.windows] == [w.variant.key for w in b.windows]
    assert [w.is_lit_at_night for w in a.windows] == [w.is_lit_at_night for w in b.windows]


def test_variation_across_osm_ids() -> None:
    seq_a = [pick_room_variant(1001, i).key for i in range(24)]
    seq_b = [pick_room_variant(2002, i).key for i in range(24)]
    assert seq_a != seq_b
    assert len(set(seq_a)) >= 2


def test_quality_modes_geometry_and_materials() -> None:
    off = generate_window_grid_interiors(osm_id=42, floors=2, cols=3, quality="off")
    assert off.quality.effective == "off"
    assert off.mesh.triangle_count == 0
    assert off.materials_json == {}
    assert off.windows == ()

    basic = generate_window_grid_interiors(osm_id=42, floors=2, cols=3, quality="basic")
    assert basic.quality.effective == "basic"
    # 6 windows * 2 tris per flat quad
    assert basic.mesh.triangle_count == 12
    assert set(basic.materials_json.keys()) == {MAT_INTERIOR_ATLAS}

    box = generate_window_grid_interiors(osm_id=42, floors=2, cols=3, quality="room_box")
    assert box.quality.effective == "room_box"
    # 5 interior walls * 2 tris = 10 tris minimum per window, plus glass/curtains
    assert box.mesh.triangle_count > basic.mesh.triangle_count
    assert MAT_INTERIOR_ATLAS in box.materials_json
    assert MAT_INTERIOR_CURTAIN in box.materials_json
    assert MAT_INTERIOR_GLASS in box.materials_json
    # Room boxes extend into +Y behind facade plane y = 0.0
    assert max(p[1] for p in box.mesh.positions) > 1.0


def test_night_lighting_stage1_contract() -> None:
    res = generate_window_grid_interiors(osm_id=77, level_id="ivanovo_city_slice", quality="room_box")
    stage1 = res.materials_json[MAT_INTERIOR_ATLAS]["Stages"][1]
    assert stage1["emissive"] is True
    assert stage1["instanceEmissive"] is True
    assert stage1["instanceOpacity"] is True
    assert "/levels/ivanovo_city_slice/" in stage1["emissiveMap"]
