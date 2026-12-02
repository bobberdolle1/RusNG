"""Offline unit tests for scripts/qa_arch_benchmark.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.qa_arch_benchmark import (
    VisualTestZone,
    _ensure_safe_output_path,
    assert_dae_budget,
    audit_level_coverage,
    build_zone_camera_poses,
    compare_reports,
    load_test_zones,
    summarize_frame_dts,
)


def test_build_zone_camera_poses_covers_all_required_angles() -> None:
    zone = VisualTestZone(
        zone_id="z_test",
        label="Test Zone",
        category="private_sector",
        level_ids=["ivanovo_shuya_v2"],
        focus_xy=(100.0, 200.0),
        road_xy=(80.0, 190.0),
        heading_deg=30.0,
    )
    poses = build_zone_camera_poses(zone)
    ids = {p.pose_id for p in poses}
    kinds = {p.kind for p in poses}
    assert {"driver_eye_fwd", "driver_eye_rev", "sidewalk", "facade_closeup", "aerial_oblique"} <= ids
    assert {"heading_000", "heading_090", "heading_180", "heading_270"} <= ids
    assert kinds == {"driver_eye", "sidewalk", "facade_closeup", "aerial", "multi_heading"}


def test_summarize_frame_dts_percentiles_and_histogram() -> None:
    dts = [6.0] * 50 + [10.0] * 30 + [15.0] * 15 + [28.0] * 4 + [40.0]
    stats = summarize_frame_dts(dts)
    assert stats["frames_total"] == 100
    assert stats["frametime_p50_ms"] == 6.0
    assert stats["frametime_p95_ms"] == 15.0
    assert stats["frametime_p99_ms"] == 28.0
    assert stats["frametime_max_ms"] == 40.0
    assert stats["hitches_gt_33ms"] == 1
    assert stats["hitches_gt_50ms"] == 0
    hist = stats["histogram"]
    assert hist["4_to_8ms"]["count"] == 50
    assert hist["8_to_12ms"]["count"] == 30
    assert hist["12_to_16_7ms"]["count"] == 15
    assert hist["25_to_33_3ms"]["count"] == 4
    assert hist["33_3_to_50ms"]["count"] == 1
    assert round(sum(v["pct"] for v in hist.values()), 1) == 100.0


def test_protected_checkpoint_guard() -> None:
    with pytest.raises(ValueError, match="protected checkpoint"):
        _ensure_safe_output_path(Path("docs/benchmarks/stabilization_after.json"))
    with pytest.raises(ValueError, match="protected checkpoint"):
        _ensure_safe_output_path(Path("docs/benchmarks/golden_sector_v2_regression.json"))
    _ensure_safe_output_path(Path("docs/benchmarks/phase2_after.json"))


def test_audit_level_coverage_parses_dae_and_materials(tmp_path: Path) -> None:
    lvl = tmp_path / "demo_lvl"
    art = lvl / "art" / "shapes" / "buildings"
    art.mkdir(parents=True)
    (art / "main.materials.json").write_text(
        json.dumps({"bld_wood_wall": {"name": "bld_wood_wall"}}),
        encoding="utf-8",
    )
    (art / "chunk_0_0.dae").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <library_geometries>
    <geometry id="demo_chunk_0_0-mesh"><mesh><triangles material="bld_wood_wall" count="12"/></mesh></geometry>
    <geometry id="demo_chunk_0_0-colmesh"><mesh><triangles count="6"/></mesh></geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene">
      <node id="Colmesh-1" name="Colmesh-1"/>
      <node id="nulldetail6" name="nulldetail6"/>
    </visual_scene>
  </library_visual_scenes>
</COLLADA>
""",
        encoding="utf-8",
    )
    items_dir = lvl / "main" / "MissionGroup" / "level_objects" / "buildings"
    items_dir.mkdir(parents=True)
    (items_dir / "items.level.json").write_text(
        json.dumps(
            {
                "class": "TSStatic",
                "__parent": "buildings",
                "position": [375.0, 375.0, 0.0],
                "shapeName": "/levels/demo_lvl/art/shapes/buildings/chunk_0_0.dae",
                "collisionType": "Collision Mesh",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    zone = VisualTestZone(
        zone_id="z0",
        label="Zone 0",
        category="private_sector",
        level_ids=["demo_lvl"],
        focus_xy=(350.0, 350.0),
        road_xy=(340.0, 340.0),
    )
    audit = audit_level_coverage("demo_lvl", lvl, [zone])
    assert audit["building_dae_count"] == 1
    assert audit["total_visual_tris"] == 12
    assert audit["total_colmesh_tris"] == 6
    assert audit["max_chunk_mat_batches"] == 1
    assert audit["chunks_with_colmesh"] == 1
    assert audit["used_materials"] == ["bld_wood_wall"]
    assert "nulldetail6" in audit["lod_nodes"]
    assert audit["zone_coverage"]["z0"]["nearby_chunks"] == 1
    assert_dae_budget(audit)
    with pytest.raises(ValueError, match="max_chunk_mat_batches"):
        assert_dae_budget({"max_chunk_mat_batches": 47, "total_visual_tris": 1000})
    with pytest.raises(ValueError, match="total_visual_tris"):
        assert_dae_budget({"max_chunk_mat_batches": 12, "total_visual_tris": 75_000_000})


def test_compare_reports_checks_fps_vram_hitches_and_errors(tmp_path: Path) -> None:
    base = {
        "level_id": "ivanovo_shuya_v2",
        "stabilization": {
            "regimes": {
                "urban_ivanovo": {"fps_avg": 100.0, "vram_peak_mib": 5300.0},
                "urban_shuya": {"fps_avg": 110.0, "vram_peak_mib": 5500.0},
                "rural_p152": {"fps_avg": 105.0, "vram_peak_mib": 5600.0},
            },
            "camera_spin_stress": [{"frame_dt_stats": {"hitches_gt_33ms": 0}}],
            "continuous_roundtrip_legs": [{"reached_target": True, "damage_sum": 0}],
            "roundtrip_perf_summary": {"fps_avg": 110.0, "vram_peak_mib": 6100.0},
        },
        "log_metrics": {"level_error_lines": 19, "decal_road_batch_errors": 19},
    }
    cand_pass = {
        "level_id": "ivanovo_shuya_v2",
        "stabilization": {
            "regimes": {
                "urban_ivanovo": {"fps_avg": 90.0, "vram_peak_mib": 6200.0},
                "urban_shuya": {"fps_avg": 98.0, "vram_peak_mib": 6400.0},
                "rural_p152": {"fps_avg": 95.0, "vram_peak_mib": 6300.0},
            },
            "camera_spin_stress": [{"frame_dt_stats": {"hitches_gt_33ms": 0}}],
            "continuous_roundtrip_legs": [{"reached_target": True, "damage_sum": 0}],
            "roundtrip_perf_summary": {"fps_avg": 98.0, "vram_peak_mib": 6800.0},
        },
        "log_metrics": {"level_error_lines": 0, "decal_road_batch_errors": 0},
    }
    bp = tmp_path / "base.json"
    cp = tmp_path / "cand.json"
    bp.write_text(json.dumps(base), encoding="utf-8")
    cp.write_text(json.dumps(cand_pass), encoding="utf-8")
    res = compare_reports(bp, cp)
    assert res["all_gates_passed"] is True

    cand_fail = json.loads(json.dumps(cand_pass))
    cand_fail["stabilization"]["regimes"]["urban_ivanovo"]["fps_avg"] = 70.0
    cp.write_text(json.dumps(cand_fail), encoding="utf-8")
    res_fail = compare_reports(bp, cp)
    assert res_fail["all_gates_passed"] is False


def test_load_test_zones_from_json(tmp_path: Path) -> None:
    zf = tmp_path / "zones.json"
    zf.write_text(
        json.dumps(
            {
                "zones": [
                    {
                        "zone_id": "custom_1",
                        "label": "Custom 1",
                        "category": "industrial",
                        "level_ids": ["ivanovo_shuya_v2"],
                        "focus_xy": [10.0, 20.0],
                        "road_xy": [0.0, 15.0],
                        "heading_deg": 90.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    zones = load_test_zones(zf)
    assert len(zones) == 1
    assert zones[0].zone_id == "custom_1"
    assert zones[0].heading_deg == 90.0
