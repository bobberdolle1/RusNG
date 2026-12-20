"""Unit tests for the Living Windows (Interior Mapping / room-box) prototype."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from ivanovo2beam.buildings.export import export_buildings
from ivanovo2beam.buildings.footprints import BuildingFootprint
from ivanovo2beam.buildings.interiors_proto import (
    DEFAULT_INTERIOR_TEX_SIZE,
    INTERIOR_TEXTURE_FILES,
    MAT_INTERIOR_ATLAS,
    MAT_INTERIOR_CURTAIN,
    MAT_INTERIOR_GLASS,
    ROOM_VARIANTS,
    emit_building_room_boxes,
    generate_window_grid_interiors,
    pick_room_variant,
    resolve_quality,
    write_interior_textures,
)
from ivanovo2beam.buildings.mesh import MeshBuilder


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


def _png_size(path: Path) -> tuple[int, int]:
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert raw[12:16] == b"IHDR"
    w, h = struct.unpack(">II", raw[16:24])
    return (w, h)


def test_write_interior_textures_1024_deterministic_pngs(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    paths_a = write_interior_textures(dir_a, size=DEFAULT_INTERIOR_TEX_SIZE)
    paths_b = write_interior_textures(dir_b, size=DEFAULT_INTERIOR_TEX_SIZE)

    assert DEFAULT_INTERIOR_TEX_SIZE == 1024
    assert {p.name for p in paths_a} == set(INTERIOR_TEXTURE_FILES)
    for pa, pb in zip(paths_a, paths_b, strict=True):
        assert _png_size(pa) == (1024, 1024)
        assert pa.read_bytes() == pb.read_bytes()


def test_emit_building_room_boxes_cw_and_ccw() -> None:
    ccw = np.array([[0.0, 0.0], [16.0, 0.0], [16.0, 10.0], [0.0, 10.0], [0.0, 0.0]], dtype=np.float64)
    cw = ccw[::-1].copy()

    for ring in (ccw, cw):
        b = MeshBuilder()
        count = emit_building_room_boxes(
            b,
            ring,
            osm_id=9001,
            base_z=0.0,
            height_m=14.0,
            building_type="apartments",
        )
        assert count > 0
        mesh = b.build()
        assert mesh.triangle_count > 0
        # All room-box vertices stay strictly inside the footprint envelope.
        xs = [p[0] for p in mesh.positions]
        ys = [p[1] for p in mesh.positions]
        assert min(xs) >= 0.0 and max(xs) <= 16.0
        assert min(ys) >= 0.0 and max(ys) <= 10.0

    # Sheds and garages are skipped.
    shed_b = MeshBuilder()
    assert (
        emit_building_room_boxes(
            shed_b,
            ccw,
            osm_id=9002,
            base_z=0.0,
            height_m=6.0,
            building_type="shed",
        )
        == 0
    )


def test_export_buildings_living_windows_opt_in(tmp_path: Path) -> None:
    ring = np.array([[10.0, 10.0], [34.0, 10.0], [34.0, 22.0], [10.0, 22.0], [10.0, 10.0]], dtype=np.float64)
    fp = BuildingFootprint(
        osm_id=555001,
        ring=ring,
        klass="apartments",
        height_m=14.0,
        levels=5.0,
        name="Test Apt",
        area_m2=288.0,
        height_source="tag",
    )

    class _FlatBuild:
        elevations = np.zeros((16, 16), dtype=np.float32)
        origin_x = 0.0
        origin_y = 0.0
        cell_size_m = 4.0

    # Default (off): zero interior materials, zero interior PNGs.
    dir_off = tmp_path / "off"
    objs_off, stats_off = export_buildings(
        [fp],
        _FlatBuild(),
        level_id="test_lw",
        level_dir=dir_off,
        generate_fences=False,
        generate_textures=False,
    )
    assert len(objs_off) >= 1
    mats_off = json.loads((dir_off / "art/shapes/buildings/main.materials.json").read_text(encoding="utf-8"))
    assert MAT_INTERIOR_ATLAS not in mats_off
    assert MAT_INTERIOR_CURTAIN not in mats_off
    assert MAT_INTERIOR_GLASS not in mats_off
    for fname in INTERIOR_TEXTURE_FILES:
        assert not (dir_off / "art/shapes/buildings" / fname).exists()

    # Opt-in room_box: textures synthesized, materials merged, LOD0 expanded, LOD1/LOD2/colmesh unchanged.
    dir_on = tmp_path / "on"
    objs_on, stats_on = export_buildings(
        [fp],
        _FlatBuild(),
        level_id="test_lw",
        level_dir=dir_on,
        generate_fences=False,
        generate_textures=False,
        living_windows="room_box",
    )
    assert len(objs_on) >= 1
    shapes_on = dir_on / "art/shapes/buildings"
    mats_on = json.loads((shapes_on / "main.materials.json").read_text(encoding="utf-8"))
    for key in (MAT_INTERIOR_ATLAS, MAT_INTERIOR_CURTAIN, MAT_INTERIOR_GLASS):
        assert key in mats_on
        for stage in mats_on[key].get("Stages", ()):
            for map_field in ("baseColorMap", "emissiveMap", "opacityMap"):
                val = stage.get(map_field)
                if isinstance(val, str) and val.startswith("/levels/test_lw/art/shapes/buildings/"):
                    fname = val.rsplit("/", 1)[-1]
                    tex_path = shapes_on / fname
                    assert tex_path.is_file(), f"Missing interior texture {tex_path}"
                    assert _png_size(tex_path) == (1024, 1024)

    assert stats_on.lod0_triangles > stats_off.lod0_triangles
    assert stats_on.lod1_triangles == stats_off.lod1_triangles
    assert stats_on.lod2_triangles == stats_off.lod2_triangles
    assert stats_on.colmesh_triangles == stats_off.colmesh_triangles

    dae_name = objs_on[0]["shapeName"].rsplit("/", 1)[-1]
    dae_xml = (shapes_on / dae_name).read_text(encoding="utf-8")
    assert 'id="base00"' in dae_xml
    assert 'id="start01"' in dae_xml
    assert "nulldetail" in dae_xml
    assert MAT_INTERIOR_ATLAS in dae_xml
