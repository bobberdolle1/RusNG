"""Offline unit tests for scripts/qa_road_system.py."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from scripts.qa_road_system import (
    DEFAULT_P9_POLYGONS,
    PROTECTED_BASELINES,
    P9Polygon,
    _collect_polygon_ir_payload,
    compare_road_system_reports,
    ensure_safe_output_path,
    inspect_polygons_ir,
    inspect_road_system_static,
    load_p9_polygons,
    main,
    polygon_to_visual_zone,
    render_polygon_ir_svg,
)
from ivanovo2beam.roads.network import Road


def test_default_p9_polygons_complete_and_valid() -> None:
    expected_ids = {
        "p9_golden_sector",
        "p9_r152_highway",
        "p9_ivanovo_junction",
        "p9_kokhma_transition",
        "p9_shuya_historic",
        "p9_complex_split_roundabout",
    }
    assert {p.polygon_id for p in DEFAULT_P9_POLYGONS} == expected_ids
    for p in DEFAULT_P9_POLYGONS:
        x0, y0, x1, y1 = p.bounds_xy
        assert x1 > x0 and y1 > y0
        assert p.osm_way_ids
        assert p.contains_xy(p.focus_xy[0], p.focus_xy[1], pad_m=5.0)
        vz = polygon_to_visual_zone(p)
        assert vz.zone_id == p.polygon_id
        assert vz.zone_bounds == p.bounds_xy


def test_load_p9_polygons_from_json(tmp_path: Path) -> None:
    pj = tmp_path / "polys.json"
    pj.write_text(
        json.dumps(
            {
                "polygons": [
                    {
                        "polygon_id": "custom_poly",
                        "label": "Custom",
                        "bounds_xy": [0.0, 0.0, 200.0, 200.0],
                        "focus_xy": [100.0, 100.0],
                        "road_xy": [90.0, 100.0],
                        "osm_way_ids": [12345],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = load_p9_polygons(pj)
    assert len(loaded) == 1
    assert loaded[0].polygon_id == "custom_poly"
    assert loaded[0].osm_way_ids == [12345]


def test_protected_baselines_guard() -> None:
    for fname in PROTECTED_BASELINES:
        with pytest.raises(ValueError, match="protected baseline"):
            ensure_safe_output_path(Path("docs/benchmarks") / fname)
    ensure_safe_output_path(Path("docs/benchmarks/road_system_v1_after.json"))


def _make_synthetic_level(root: Path, *, bad_bridge_mark: bool = False) -> Path:
    lvl = root / "demo_level"
    rn = lvl / "main" / "MissionGroup" / "level_objects" / "road_network"
    rp = lvl / "main" / "MissionGroup" / "level_objects" / "road_props"
    mats = lvl / "art" / "shapes" / "road_props"
    rn.mkdir(parents=True)
    rp.mkdir(parents=True)
    mats.mkdir(parents=True)

    (mats / "main.materials.json").write_text(
        json.dumps({"m_guardrail": {"name": "m_guardrail"}, "m_sign_gost": {"name": "m_sign_gost"}}),
        encoding="utf-8",
    )

    decal_objs = [
        {
            "class": "DecalRoad",
            "name": "way55544193",
            "material": "road_asphalt_2lane",
            "oneWay": True,
            "lanesLeft": 0,
            "lanesRight": 1,
            "overObjects": False,
            "improvedSpline": True,
            "breakAngle": 1.5,
            "nodes": [[18187.0, -14342.0, 124.0, 10.0], [18150.0, -14344.0, 122.6, 10.0]],
        },
        {
            "class": "DecalRoad",
            "name": "way274102985_mark_1",
            "material": "m_line_white_discontinue",
            "oneWay": False,
            "overObjects": True,
            "improvedSpline": bool(bad_bridge_mark),
            "breakAngle": 1.0 if bad_bridge_mark else 0.5,
            "nodes": [[7910.0, -8304.0, 109.0, 0.15], [7944.0, -8306.0, 109.0, 0.15]],
        },
        {
            "class": "DecalRoad",
            "name": "way55544193_edge_left",
            "material": "m_road_asphalt_edge_grass",
            "overObjects": False,
            "nodes": [[18168.0, -14332.0, 123.0, 2.5], [18144.0, -14341.0, 122.6, 2.5]],
        },
    ]
    (rn / "items.level.json").write_text("\n".join(json.dumps(o) for o in decal_objs) + "\n", encoding="utf-8")

    prop_objs = [
        {
            "class": "TSStatic",
            "name": "guardrail_emb55544193_289",
            "shapeName": "/levels/demo_level/art/shapes/road_props/guardrail_emb55544193_289.dae",
            "position": [18156.08, -14336.77, 122.47],
        },
        {
            "class": "TSStatic",
            "name": "prop_sign_5_23_1",
            "shapeName": "/art/shapes/signs/sign_5_23_1.dae",
            "position": [8850.0, -8752.0, 112.0],
        },
    ]
    (rp / "items.level.json").write_text("\n".join(json.dumps(o) for o in prop_objs) + "\n", encoding="utf-8")
    return lvl


def test_inspect_road_system_static_detects_bridge_and_width_issues(tmp_path: Path) -> None:
    lvl_bad = _make_synthetic_level(tmp_path / "bad", bad_bridge_mark=True)
    res_bad = inspect_road_system_static(lvl_bad, DEFAULT_P9_POLYGONS)
    assert res_bad["bridge_marking_issue_count"] == 1
    assert res_bad["way55544193_static"]["width_m"] == 10.0
    assert res_bad["total_defined_materials"] == 2
    assert res_bad["road_prop_counts"] == {"guardrail": 1, "sign": 1}
    assert res_bad["polygons"]["p9_complex_split_roundabout"]["way_1lane_wide_warnings"]

    lvl_ok = _make_synthetic_level(tmp_path / "ok", bad_bridge_mark=False)
    res_ok = inspect_road_system_static(lvl_ok, DEFAULT_P9_POLYGONS)
    assert res_ok["bridge_marking_issue_count"] == 0


def test_ir_visualizer_renders_valid_svg_and_json_with_mock_ir_and_road_fallback(tmp_path: Path) -> None:
    poly = P9Polygon(
        polygon_id="p9_test",
        label="Test Polygon",
        category="test",
        level_ids=["demo_level"],
        bounds_xy=(0.0, 0.0, 300.0, 300.0),
        focus_xy=(150.0, 150.0),
        road_xy=(150.0, 150.0),
        osm_way_ids=[1],
    )

    road = Road(
        osm_id=1,
        highway="primary",
        points=np.array([[20.0, 150.0], [150.0, 150.0], [280.0, 150.0]], dtype=np.float64),
        width_m=7.0,
        lanes=2,
        oneway=False,
        bridge=False,
        tunnel=False,
        layer=0,
        drivable=True,
        surface="asphalt",
        material_key="asphalt",
        decal_material="road_asphalt_2lane",
        maxspeed_kph=60.0,
        priority=5,
        name="Test Road",
    )
    payload_fb = _collect_polygon_ir_payload(poly, roads=[road])
    assert payload_fb["counts"]["segments"] == 1
    svg_fb = render_polygon_ir_svg(payload_fb)
    ET.fromstring(svg_fb)

    @dataclass
    class _MockOvertake:
        s0_m: float = 0.0
        s1_m: float = 100.0
        center_marking: str = "1.1"
        allow_forward: bool = False
        allow_backward: bool = False

    @dataclass
    class _MockSeg:
        segment_id: str = "seg_1"
        osm_way_id: int = 1
        highway: str = "primary"
        role: str = "arterial"
        width_m: float = 7.0
        lanes_forward: int = 1
        lanes_backward: int = 1
        oneway: bool = False
        bridge: bool = False
        paved: bool = True
        speed_limit_kph: float = 60.0
        in_settlement: bool = True
        points_xy: tuple[tuple[float, float], ...] = ((20.0, 150.0), (280.0, 150.0))
        overtaking_zones: tuple[_MockOvertake, ...] = (_MockOvertake(),)
        marking_zones: tuple[object, ...] = ()

    @dataclass
    class _MockJunc:
        junction_id: str = "j_1"
        node_id: int = 10
        xy: tuple[float, float] = (150.0, 150.0)
        kind: str = "four_way"
        signalized: bool = True
        approaches: tuple[int, ...] = (1, 2, 3, 4)
        turn_restrictions: tuple[int, ...] = (1,)

    @dataclass
    class _MockIR:
        segments: tuple[_MockSeg, ...] = (_MockSeg(),)
        junctions: tuple[_MockJunc, ...] = (_MockJunc(),)
        crosswalks: tuple[object, ...] = ()
        bus_stops: tuple[object, ...] = ()

    payload_ir = _collect_polygon_ir_payload(poly, road_ir=_MockIR())
    assert payload_ir["counts"]["segments"] == 1
    assert payload_ir["counts"]["junctions"] == 1
    svg_ir = render_polygon_ir_svg(payload_ir)
    root = ET.fromstring(svg_ir)
    assert root.tag.endswith("svg")

    out_dir = tmp_path / "ir_vis"
    summary = inspect_polygons_ir([poly], out_dir=out_dir, with_osm=False)
    assert (out_dir / "p9_test_ir.svg").is_file()
    assert (out_dir / "p9_test_ir.json").is_file()
    assert "p9_test" in summary["polygons"]


def test_compare_road_system_reports_enforces_budgets(tmp_path: Path) -> None:
    base = {
        "level_id": "ivanovo_shuya_v2",
        "static_budget": {"decal_roads": 40607, "ts_statics": 12593},
        "stabilization": {
            "regimes": {
                "urban_ivanovo": {"fps_avg": 135.98},
                "urban_shuya": {"fps_avg": 138.82},
                "rural_p152": {"fps_avg": 125.81},
            },
            "camera_spin_stress": [{"frame_dt_stats": {"hitches_gt_33ms": 0}}],
        },
        "log_metrics": {
            "world_ready_s": 95.03,
            "static_collision_mb": 192.06,
            "physics_memory_mb": 160.73,
            "free_ram_at_spawn_gb": 13.76,
            "level_error_lines": 16,
            "decal_road_batch_errors": 16,
        },
    }
    cand_ok = {
        "level_id": "ivanovo_shuya_v2",
        "static_budget": {"decal_roads": 44000, "ts_statics": 14500},
        "road_system_static": {"bridge_marking_issue_count": 0, "total_defined_materials": 18},
        "stabilization": {
            "regimes": {
                "urban_ivanovo": {"fps_avg": 120.0},
                "urban_shuya": {"fps_avg": 122.0},
                "rural_p152": {"fps_avg": 112.0},
            },
            "camera_spin_stress": [{"frame_dt_stats": {"hitches_gt_33ms": 0}}],
        },
        "p9_zones_live": {
            "p9_ivanovo_junction": {
                "perf_summary": {"dxgi_vram_peak_mib": 4400.0},
                "frame_dt_stats": {"hitches_gt_33ms": 0},
                "camera_spin": {"frame_dt_stats": {"hitches_gt_33ms": 0}},
            }
        },
        "log_metrics": {
            "world_ready_s": 98.0,
            "static_collision_mb": 198.0,
            "physics_memory_mb": 165.0,
            "free_ram_at_spawn_gb": 13.2,
            "level_error_lines": 0,
            "decal_road_batch_errors": 0,
        },
    }
    bp = tmp_path / "base.json"
    cp = tmp_path / "cand.json"
    bp.write_text(json.dumps(base), encoding="utf-8")
    cp.write_text(json.dumps(cand_ok), encoding="utf-8")
    res_ok = compare_road_system_reports(bp, cp)
    assert res_ok["all_gates_passed"] is True
    assert res_ok["telemetry_deltas"]["decal_roads"]["candidate"] == 44000

    # Violate VRAM (> 8192 MiB) & spin hitch
    cand_bad = json.loads(json.dumps(cand_ok))
    cand_bad["p9_zones_live"]["p9_ivanovo_junction"]["perf_summary"]["dxgi_vram_peak_mib"] = 8500.0
    cand_bad["p9_zones_live"]["p9_ivanovo_junction"]["camera_spin"]["frame_dt_stats"]["hitches_gt_33ms"] = 2
    cp.write_text(json.dumps(cand_bad), encoding="utf-8")
    res_bad = compare_road_system_reports(bp, cp)
    assert res_bad["all_gates_passed"] is False
    failed = {c["gate"] for c in res_bad["checks"] if not c["passed"]}
    assert "vram_peak_le_8gib" in failed
    assert "zero_spin_hitches_gt_33ms" in failed


def test_cli_dry_run_and_inspect_ir(tmp_path: Path) -> None:
    lvl = _make_synthetic_level(tmp_path, bad_bridge_mark=False)
    out_json = tmp_path / "offline_report.json"
    ir_dir = tmp_path / "ir_out"
    rc = main(
        [
            "--dry-run",
            "--inspect-ir",
            "--level",
            "demo_level",
            "--level-dir",
            str(lvl),
            "--out",
            str(out_json),
            "--ir-out-dir",
            str(ir_dir),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["mode"] == "dry-run"
    assert len(report["p9_polygons"]) == 6
    assert report["road_system_static"]["bridge_marking_issue_count"] == 0
    assert (ir_dir / "p9_ir_summary.json").is_file()
    assert (ir_dir / "p9_complex_split_roundabout_ir.svg").is_file()
