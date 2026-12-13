"""Offline unit tests for scripts/qa_road_system.py."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

import scripts.qa_road_system as qa_rs
from scripts.qa_road_system import (
    DEFAULT_P9_POLYGONS,
    PROTECTED_BASELINES,
    P9Polygon,
    _collect_polygon_ir_payload,
    build_p9_camera_poses,
    build_shot_metadata,
    compare_road_system_reports,
    ensure_safe_output_path,
    inspect_asphalt_edge_groundmodels,
    inspect_polygons_ir,
    inspect_road_system_static,
    load_p9_polygons,
    main,
    polygon_to_visual_zone,
    probe_asphalt_edge_groundmodels,
    render_polygon_ir_svg,
    run_lod_proximity_check,
    run_night_lighting_test,
    run_p9_zone_visual_and_perf,
    run_signal_cycle_probe,
    run_stock_reference_capture,
    run_two_way_drive_check,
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


def test_p9_targeted_camera_poses_and_dynamic_sign_fallback() -> None:
    by_id = {p.polygon_id: p for p in DEFAULT_P9_POLYGONS}
    for pid, poly in by_id.items():
        poses = build_p9_camera_poses(poly)
        pose_ids = {cp.pose_id for cp in poses}
        assert {"driver_eye_fwd", "driver_eye_rev", "sign_closeup", "sidewalk", "aerial_oblique"} <= pose_ids, pid
        sw = next(cp for cp in poses if cp.pose_id == "sidewalk")
        assert sw.target_z_offset < sw.cam_z_offset

    r152_ids = {cp.pose_id for cp in build_p9_camera_poses(by_id["p9_r152_highway"])}
    assert {"bridge_seam", "bridge_seam_oblique"} <= r152_ids

    split_ids = {cp.pose_id for cp in build_p9_camera_poses(by_id["p9_complex_split_roundabout"])}
    assert "way55544193_split" in split_ids

    custom = P9Polygon(
        polygon_id="custom_sign_test",
        label="Custom Sign Test",
        category="test",
        level_ids=["demo_level"],
        bounds_xy=(0.0, 0.0, 200.0, 200.0),
        focus_xy=(120.0, 100.0),
        road_xy=(100.0, 100.0),
        heading_deg=0.0,
    )
    items = [
        (
            "road_props",
            {
                "class": "TSStatic",
                "name": "gost_dir_999",
                "shapeName": "/levels/demo_level/art/shapes/signage/p5_dir.dae",
                "position": [135.0, 94.0, 115.0],
            },
        )
    ]
    poses_dyn = build_p9_camera_poses(custom, level_items=items)
    sign_pose = next(cp for cp in poses_dyn if cp.pose_id == "sign_closeup")
    assert sign_pose.target_xy == (135.0, 94.0)


def test_inspect_road_system_static_accounts_for_chunked_signage_poles_urban(tmp_path: Path) -> None:
    lvl = _make_synthetic_level(tmp_path, bad_bridge_mark=False)
    signage_grp = lvl / "main" / "MissionGroup" / "level_objects" / "signage"
    urban_grp = lvl / "main" / "MissionGroup" / "level_objects" / "urban"
    signage_grp.mkdir(parents=True)
    urban_grp.mkdir(parents=True)

    (lvl / "art" / "shapes" / "signage").mkdir(parents=True)
    (lvl / "art" / "shapes" / "signage" / "signage_chunk_1_1.dae").write_text("<COLLADA/>", encoding="utf-8")
    (lvl / "art" / "shapes" / "urban").mkdir(parents=True)
    (lvl / "art" / "shapes" / "urban" / "urban_chunk_1_1.dae").write_text("<COLLADA/>", encoding="utf-8")
    (lvl / "art" / "shapes" / "urban" / "main.materials.json").write_text(
        json.dumps({"m_urban_sidewalk": {"name": "m_urban_sidewalk", "groundType": "CONCRETE"}}),
        encoding="utf-8",
    )
    (lvl / "art" / "road").mkdir(parents=True)
    (lvl / "art" / "road" / "main.materials.json").write_text(
        json.dumps(
            {
                "road_asphalt_2lane": {"name": "road_asphalt_2lane", "groundType": "ASPHALT_OLD"},
                "m_road_asphalt_edge_grass": {"name": "m_road_asphalt_edge_grass", "translucent": True},
            }
        ),
        encoding="utf-8",
    )

    # Place 500m chunk center 100m outside p9_ivanovo_junction bounds (790..1290, 440..940) -> overlaps via pad_m=260
    sign_chunk = {
        "class": "TSStatic",
        "name": "sign_chunk_2_1",
        "shapeName": "/levels/demo_level/art/shapes/signage/signage_chunk_1_1.dae",
        "position": [1350.0, 700.0, 120.0],
    }
    pole_chunk = {
        "class": "TSStatic",
        "name": "pole_chunk_2_1",
        "shapeName": "/levels/demo_level/art/shapes/props/pole_chunk_1_1.dae",
        "position": [1050.0, 700.0, 120.0],
    }
    (signage_grp / "items.level.json").write_text(
        json.dumps(sign_chunk) + "\n" + json.dumps(pole_chunk) + "\n",
        encoding="utf-8",
    )
    urban_chunk = {
        "class": "TSStatic",
        "name": "urban_dressing_chunk_2_1",
        "shapeName": "/levels/demo_level/art/shapes/urban/urban_chunk_1_1.dae",
        "position": [1050.0, 700.0, 120.0],
    }
    (urban_grp / "items.level.json").write_text(json.dumps(urban_chunk) + "\n", encoding="utf-8")

    res = inspect_road_system_static(lvl, DEFAULT_P9_POLYGONS)
    assert res["signage_chunk_count"] == 1
    assert res["pole_chunk_count"] == 1
    assert res["urban_mesh_count"] == 1
    assert res["chunked_ts_statics"] == {"signage_chunks": 1, "pole_chunks": 1, "urban_chunks": 1}
    assert res["road_prop_counts"]["signage_chunk"] == 1
    assert res["road_prop_counts"]["pole_chunk"] == 1
    assert res["road_prop_counts"]["urban"] == 1
    assert res["shape_dae_counts_by_folder"]["signage"] == 1
    assert res["shape_dae_counts_by_folder"]["urban"] == 1

    iv = res["polygons"]["p9_ivanovo_junction"]
    assert iv["signage_chunks"] == 1
    assert iv["pole_chunks"] == 1
    assert iv["urban_meshes"] == 1

    gm = inspect_asphalt_edge_groundmodels(lvl)
    assert gm["road_materials"]["road_asphalt_2lane"]["groundType"] == "ASPHALT_OLD"
    assert gm["urban_materials"]["m_urban_sidewalk"]["groundType"] == "CONCRETE"


def test_p9_zone_warmup_flushes_post_teleport_hitches_and_compare_uses_post_warmup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qa_rs.time, "sleep", lambda _s: None)
    monkeypatch.setattr(qa_rs, "_query_surface_z", lambda _mcp, _x, _y, fb: fb)
    monkeypatch.setattr(qa_rs, "look_at", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_rs, "_start_frame_dt_recorder", lambda _mcp: None)
    monkeypatch.setattr(qa_rs, "sample_live_telemetry", lambda _mcp, _t0: {"vram_usage": 2048 * 1024 * 1024})
    monkeypatch.setattr(qa_rs, "snap_screenshot", lambda _mcp, _d, fn, _s: str(_d / fn))
    monkeypatch.setattr(
        qa_rs,
        "run_camera_spin_stress",
        lambda _mcp, *, name, pos, t0: {"zone": name, "frame_dt_stats": {"hitches_gt_33ms": 0}},
    )

    dt_calls = iter(
        [
            {"frames_total": 60, "hitches_gt_33ms": 47},  # warmup burst flushed!
            {"frames_total": 180, "hitches_gt_33ms": 0},  # clean post-warmup!
        ]
    )
    monkeypatch.setattr(qa_rs, "stop_frame_dt_recorder_with_histogram", lambda _mcp: next(dt_calls))

    class _DummyMcp:
        def call_tool(self, _name: str, _args: dict[str, object]) -> str:
            return "{}"

    poly = next(p for p in DEFAULT_P9_POLYGONS if p.polygon_id == "p9_golden_sector")
    p9_res = run_p9_zone_visual_and_perf(
        _DummyMcp(),  # type: ignore[arg-type]
        level_id="ivanovo_shuya_v2",
        polygons=[poly],
        screenshot_dir=tmp_path / "shots",
        phase="test",
        t0=0.0,
        warmup_s=1.5,
    )
    gs = p9_res["p9_golden_sector"]
    assert gs["post_warmup_settled"] is True
    assert gs["warmup_s"] == 1.5
    assert gs["warmup_frame_dt_stats"]["hitches_gt_33ms"] == 47
    assert gs["frame_dt_stats"]["hitches_gt_33ms"] == 0

    base = {
        "level_id": "ivanovo_shuya_v2",
        "stabilization": {
            "regimes": {"urban_ivanovo": {"fps_avg": 130.0}},
            "camera_spin_stress": [{"frame_dt_stats": {"hitches_gt_33ms": 0}}],
        },
        "log_metrics": {"level_error_lines": 0, "decal_road_batch_errors": 0},
    }
    cand = {
        "level_id": "ivanovo_shuya_v2",
        "stabilization": {
            "regimes": {"urban_ivanovo": {"fps_avg": 125.0}},
            "camera_spin_stress": [{"frame_dt_stats": {"hitches_gt_33ms": 0}}],
        },
        "p9_zones_live": p9_res,
        "log_metrics": {"level_error_lines": 0, "decal_road_batch_errors": 0},
    }
    bp = tmp_path / "base.json"
    cp = tmp_path / "cand.json"
    bp.write_text(json.dumps(base), encoding="utf-8")
    cp.write_text(json.dumps(cand), encoding="utf-8")

    cmp_res = compare_road_system_reports(bp, cp)
    assert cmp_res["all_gates_passed"] is True
    assert cmp_res["candidate_metrics"]["p9_hitches_post_warmup"] == 0
    assert cmp_res["candidate_metrics"]["p9_warmup_hitches_gt_33ms"] == 47
    hitch_chk = next(c for c in cmp_res["checks"] if c["gate"] == "zero_spin_hitches_gt_33ms")
    assert hitch_chk["passed"] is True
    assert hitch_chk["breakdown"]["p9_hitches_post_warmup"] == 0


def test_probe_asphalt_edge_groundmodels_and_mode_live_without_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lvl = _make_synthetic_level(tmp_path, bad_bridge_mark=False)
    monkeypatch.setattr(qa_rs.time, "sleep", lambda _s: None)

    class _FakeMcp:
        def __init__(self, url: str = "", timeout: float = 15.0) -> None:
            self.url = url

        def initialize(self) -> bool:
            return True

        def call_tool(self, name: str, args: dict[str, object] | None = None) -> str:
            if name == "run_lua":
                code = str((args or {}).get("code", ""))
                if "polygon_id = p.poly" in code:
                    return json.dumps(
                        [
                            {
                                "polygon_id": "p9_ivanovo_junction",
                                "role": "center",
                                "x": 1053.3,
                                "y": 696.8,
                                "terrain_z": 120.0,
                                "ray1_hit_z": 120.005,
                                "ray2_hit_z": None,
                                "double_layer_gap_m": None,
                                "ray1_minus_terrain_m": 0.005,
                                "terrain_material": "asphalt",
                            },
                            {
                                "polygon_id": "p9_ivanovo_junction",
                                "role": "edge_left",
                                "x": 1053.7,
                                "y": 700.8,
                                "terrain_z": 119.98,
                                "ray1_hit_z": 119.98,
                                "ray2_hit_z": None,
                                "double_layer_gap_m": None,
                                "ray1_minus_terrain_m": 0.0,
                                "terrain_material": "grass",
                            },
                            {
                                "polygon_id": "p9_ivanovo_junction",
                                "role": "edge_right",
                                "x": 1052.9,
                                "y": 692.8,
                                "terrain_z": 119.97,
                                "ray1_hit_z": 119.97,
                                "ray2_hit_z": None,
                                "double_layer_gap_m": None,
                                "ray1_minus_terrain_m": -0.0,
                                "terrain_material": "grass",
                            },
                        ]
                    )
            return "{}"

    poly = next(p for p in DEFAULT_P9_POLYGONS if p.polygon_id == "p9_ivanovo_junction")
    edge_probe = probe_asphalt_edge_groundmodels(_FakeMcp(), [poly], level_dir=lvl)  # type: ignore[arg-type]
    assert edge_probe["probed_polygons"] == 1
    assert edge_probe["double_collision_edge_hits"] == 0
    assert edge_probe["max_shoulder_step_m"] == 0.035

    class _FakeBridge:
        def get(self, path: str, timeout: float = 5.0) -> dict[str, object]:
            if path == "/health":
                return {"ok": True}
            if path == "/status":
                return {"running": True, "mcp_ready": True, "current_level": "demo_level"}
            return {}

        def post(self, path: str, body: dict[str, object] | None = None, timeout: float = 20.0) -> dict[str, object]:
            return {"ok": True}

    @dataclass
    class _FakeStaticBudget:
        decal_roads: int = 3
        ts_statics: int = 2

    stab_calls: list[bool] = []

    def _fake_stab(_mcp: object, *, level_id: str, t0: float, run_roundtrip: bool = False) -> dict[str, object]:
        stab_calls.append(run_roundtrip)
        return {
            "regimes": {"urban_ivanovo": {"fps_avg": 125.0}},
            "camera_spin_stress": [{"frame_dt_stats": {"hitches_gt_33ms": 0}}],
        }

    monkeypatch.setattr(qa_rs, "BeamNgBridgeClient", _FakeBridge)
    monkeypatch.setattr(qa_rs, "BeamNgMcpClient", _FakeMcp)
    monkeypatch.setattr(qa_rs, "inspect_static_budget", lambda *_a, **_kw: _FakeStaticBudget())
    monkeypatch.setattr(qa_rs, "inspect_extended_static", lambda *_a, **_kw: {})
    monkeypatch.setattr(qa_rs, "inspect_settings", lambda *_a, **_kw: {})
    monkeypatch.setattr(qa_rs, "query_nvidia_smi", lambda: None)
    monkeypatch.setattr(qa_rs, "probe_scene_lua", lambda _mcp: {})
    monkeypatch.setattr(qa_rs, "probe_zfighting_and_materials", lambda _mcp: {})
    monkeypatch.setattr(qa_rs, "discover_p152_waypoints", lambda *_a: {"probe_points": [], "navgraph_anchors": []})
    monkeypatch.setattr(qa_rs, "probe_surface_and_double_collision", lambda *_a: [])
    monkeypatch.setattr(qa_rs, "probe_navgraph_points", lambda *_a: [])
    monkeypatch.setattr(qa_rs, "probe_end_to_end_nav_path", lambda *_a: {})
    monkeypatch.setattr(
        qa_rs,
        "run_p9_zone_visual_and_perf",
        lambda *_a, **_kw: {
            "p9_ivanovo_junction": {
                "post_warmup_settled": True,
                "frame_dt_stats": {"hitches_gt_33ms": 0},
                "camera_spin": {"frame_dt_stats": {"hitches_gt_33ms": 0}},
            }
        },
    )
    monkeypatch.setattr(qa_rs, "run_stabilization_suite", _fake_stab)
    monkeypatch.setattr(qa_rs, "classify_beamng_log", lambda *_a: {"level_error_lines": 0, "decal_road_batch_errors": 0})

    base_path = tmp_path / "baseline.json"
    base_path.write_text(
        json.dumps(
            {
                "level_id": "demo_level",
                "stabilization": {
                    "regimes": {"urban_ivanovo": {"fps_avg": 130.0}},
                    "camera_spin_stress": [{"frame_dt_stats": {"hitches_gt_33ms": 0}}],
                },
                "log_metrics": {"level_error_lines": 0, "decal_road_batch_errors": 0},
            }
        ),
        encoding="utf-8",
    )
    out_live = tmp_path / "live_report.json"
    rc = main(
        [
            "--mode",
            "live",
            "--no-restart",
            "--roundtrip",
            "--level",
            "demo_level",
            "--level-dir",
            str(lvl),
            "--polygon",
            "p9_ivanovo_junction",
            "--baseline",
            str(base_path),
            "--out",
            str(out_live),
        ]
    )
    assert rc == 0
    assert stab_calls == [False]
    live_data = json.loads(out_live.read_text(encoding="utf-8"))
    assert live_data["mode"] == "live"
    assert "asphalt_edge_probes" in live_data
    assert live_data["p9_zones_live"]["p9_ivanovo_junction"]["post_warmup_settled"] is True
    assert (tmp_path / "live_report_comparison.json").is_file()


def test_shot_metadata_complete_and_p9_zone_emits_full_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meta = build_shot_metadata(
        pose_id="driver_eye_fwd",
        kind="driver_eye",
        cam_pos=(1053.3, 696.8, 121.5),
        target_pos=(1010.0, 692.0, 121.45),
        heading_deg=264.0,
        fov=62.0,
        height_m=1.5,
        time_of_day=0.24,
        level_id="ivanovo_shuya_v2",
        commit="b1c6317",
        seed=42,
        screenshot="shot.png",
    )
    for k in ("coords", "heading_deg", "fov", "height_m", "time_of_day", "level_id", "commit", "seed"):
        assert k in meta
    assert meta["coords"] == [1053.3, 696.8, 121.5]
    assert meta["height_m"] == 1.5
    assert meta["time_of_day"] == 0.24
    assert meta["commit"] == "b1c6317"
    assert meta["seed"] == 42

    monkeypatch.setattr(qa_rs.time, "sleep", lambda _s: None)
    monkeypatch.setattr(qa_rs, "_query_surface_z", lambda _mcp, _x, _y, fb: fb)
    monkeypatch.setattr(qa_rs, "look_at", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_rs, "_start_frame_dt_recorder", lambda _mcp: None)
    monkeypatch.setattr(qa_rs, "stop_frame_dt_recorder_with_histogram", lambda _mcp: {"frames_total": 120, "hitches_gt_33ms": 0})
    monkeypatch.setattr(qa_rs, "sample_live_telemetry", lambda _mcp, _t0: {"vram_usage": 2048 * 1024 * 1024})
    monkeypatch.setattr(qa_rs, "snap_screenshot", lambda _mcp, _d, fn, _s: str(_d / fn))
    monkeypatch.setattr(
        qa_rs,
        "run_camera_spin_stress",
        lambda _mcp, *, name, pos, t0: {"zone": name, "frame_dt_stats": {"hitches_gt_33ms": 0}},
    )

    class _DummyMcp:
        def call_tool(self, _name: str, _args: dict[str, object]) -> str:
            return "{}"

    poly = next(p for p in DEFAULT_P9_POLYGONS if p.polygon_id == "p9_ivanovo_junction")
    res = run_p9_zone_visual_and_perf(
        _DummyMcp(),  # type: ignore[arg-type]
        level_id="ivanovo_shuya_v2",
        polygons=[poly],
        screenshot_dir=tmp_path / "shots",
        phase="test",
        t0=0.0,
        warmup_s=0.0,
        time_of_day=0.24,
        commit="deadbeef",
        seed=7,
    )
    first_pose = res["p9_ivanovo_junction"]["poses"][0]
    assert first_pose["level_id"] == "ivanovo_shuya_v2"
    assert first_pose["commit"] == "deadbeef"
    assert first_pose["seed"] == 7
    assert first_pose["time_of_day"] == 0.24
    assert "heading_deg" in first_pose and "height_m" in first_pose and "coords" in first_pose


def test_stock_reference_cli_captures_matched_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qa_rs.time, "sleep", lambda _s: None)
    monkeypatch.setattr(qa_rs, "_query_surface_z", lambda _mcp, _x, _y, fb: fb)
    monkeypatch.setattr(qa_rs, "look_at", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_rs, "sample_live_telemetry", lambda _mcp, _t0: {"fps_inst": 110.0})
    monkeypatch.setattr(qa_rs, "snap_screenshot", lambda _mcp, d, fn, _s: str(d / fn))
    monkeypatch.setattr(qa_rs, "_resolve_git_commit", lambda: "abc1234")

    restarted_levels: list[str] = []

    class _FakeBridge:
        def get(self, path: str, timeout: float = 5.0) -> dict[str, object]:
            if path == "/health":
                return {"ok": True}
            if path == "/status":
                return {"running": False, "mcp_ready": False}
            return {}

        def post(self, path: str, body: dict[str, object] | None = None, timeout: float = 20.0) -> dict[str, object]:
            if path == "/beamng/restart" and body:
                restarted_levels.append(str(body.get("level_id")))
                return {"ok": True, "start": {"world_ready_s": 12.5, "mcp_url": "http://127.0.0.1:29999"}}
            return {"ok": True}

    tod_requests: list[float] = []

    class _FakeMcp:
        def __init__(self, url: str = "", timeout: float = 15.0) -> None:
            self.url = url

        def initialize(self) -> bool:
            return True

        def call_tool(self, name: str, args: dict[str, object] | None = None) -> str:
            if name == "run_lua":
                code = str((args or {}).get("code", ""))
                if "core_environment.setTimeOfDay" in code:
                    tod_requests.append(0.24)
                    return json.dumps({"ok": True, "requested": 0.24, "actual": 0.24})
                if "push_scene" in code:
                    return json.dumps(
                        [
                            {"scene_id": "urban_street", "cam_xy": [10.0, 20.0], "target_xy": [50.0, 20.0], "z_hint": 35.0, "heading_deg": 0.0},
                            {"scene_id": "urban_junction", "cam_xy": [30.0, 40.0], "target_xy": [30.0, 80.0], "z_hint": 35.0, "heading_deg": 90.0},
                        ]
                    )
            return "{}"

    monkeypatch.setattr(qa_rs, "BeamNgBridgeClient", _FakeBridge)
    monkeypatch.setattr(qa_rs, "BeamNgMcpClient", _FakeMcp)

    out_json = tmp_path / "stock_ref.json"
    shots_dir = tmp_path / "shots"
    rc = main(
        [
            "--stock-reference",
            "--stock-levels",
            "east_coast_usa",
            "west_coast_usa",
            "--screenshot-dir",
            str(shots_dir),
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    assert restarted_levels == ["east_coast_usa", "west_coast_usa"]
    assert len(tod_requests) == 2
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["height_m"] == 1.5
    assert data["time_of_day"] == 0.24
    assert set(data["levels"].keys()) == {"east_coast_usa", "west_coast_usa"}
    ecu_shots = data["levels"]["east_coast_usa"]["shots"]
    assert len(ecu_shots) == 2
    assert ecu_shots[0]["height_m"] == 1.5
    assert ecu_shots[0]["fov"] == 62.0
    assert ecu_shots[0]["commit"] == "abc1234"


def test_signal_cycle_probe_records_5_frames_transitions_and_honest_ai_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(qa_rs.time, "sleep", lambda s: sleeps.append(float(s)))
    monkeypatch.setattr(qa_rs, "_query_surface_z", lambda _mcp, _x, _y, fb: fb)
    monkeypatch.setattr(qa_rs, "look_at", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_rs, "snap_screenshot", lambda _mcp, d, fn, _s: str(d / fn))
    monkeypatch.setattr(qa_rs, "_resolve_git_commit", lambda: "sig1234")

    phases = iter(
        [
            {"has_module": True, "active": True, "controller_count": 1, "instance_count": 2, "nearby_controllers": [{"id": "c1", "currPhase": 1}], "nearby_instances": [{"name": "s1", "state": "green"}, {"name": "s2", "state": "red"}]},
            {"has_module": True, "active": True, "controller_count": 1, "instance_count": 2, "nearby_controllers": [{"id": "c1", "currPhase": 1}], "nearby_instances": [{"name": "s1", "state": "yellow"}, {"name": "s2", "state": "red"}]},
            {"has_module": True, "active": True, "controller_count": 1, "instance_count": 2, "nearby_controllers": [{"id": "c1", "currPhase": 2}], "nearby_instances": [{"name": "s1", "state": "red"}, {"name": "s2", "state": "green"}]},
            {"has_module": True, "active": True, "controller_count": 1, "instance_count": 2, "nearby_controllers": [{"id": "c1", "currPhase": 2}], "nearby_instances": [{"name": "s1", "state": "red"}, {"name": "s2", "state": "yellow"}]},
            {"has_module": True, "active": True, "controller_count": 1, "instance_count": 2, "nearby_controllers": [{"id": "c1", "currPhase": 1}], "nearby_instances": [{"name": "s1", "state": "green"}, {"name": "s2", "state": "red"}]},
        ]
    )

    class _SigMcp:
        def call_tool(self, name: str, _args: dict[str, object] | None = None) -> str:
            if name == "run_lua":
                return json.dumps(next(phases))
            return "{}"

    poly = next(p for p in DEFAULT_P9_POLYGONS if p.polygon_id == "p9_ivanovo_junction")
    res = run_signal_cycle_probe(
        _SigMcp(),  # type: ignore[arg-type]
        poly=poly,
        level_id="ivanovo_shuya_v2",
        screenshot_dir=tmp_path,
    )
    assert len(res["frames"]) == 5
    assert res["offsets_s"] == [0.0, 4.0, 14.0, 22.0, 30.0]
    assert res["observed_state_transitions"] == 4
    assert res["core_trafficSignals_active"] is True
    assert res["ai_obedience_status"] == "controller_cycling_observed_ai_obedience_unverified_without_traffic_drive"
    assert res["frames"][2]["conflict_check"]["green_instances"] == ["s2"]
    assert res["frames"][0]["shot"]["commit"] == "sig1234"
    assert [s for s in sleeps if s >= 4.0] == [4.0, 10.0, 8.0, 8.0]


def test_night_test_sets_050_waits_2s_and_restores_024_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    tod_calls: list[float] = []

    monkeypatch.setattr(qa_rs.time, "sleep", lambda s: sleeps.append(float(s)))
    monkeypatch.setattr(qa_rs, "_query_surface_z", lambda _mcp, _x, _y, fb: fb)
    monkeypatch.setattr(qa_rs, "look_at", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_rs, "sample_live_telemetry", lambda _mcp, _t0: {"fps_inst": 98.5, "vram_usage": 3000 * 1024 * 1024})
    monkeypatch.setattr(qa_rs, "snap_screenshot", lambda _mcp, d, fn, _s: str(d / fn))
    monkeypatch.setattr(qa_rs, "_start_frame_dt_recorder", lambda _mcp: None)
    monkeypatch.setattr(qa_rs, "stop_frame_dt_recorder_with_histogram", lambda _mcp: {"frames_total": 200, "fps_avg_exact": 99.1, "hitches_gt_33ms": 0})
    monkeypatch.setattr(
        qa_rs,
        "run_drive_leg",
        lambda *_a, **_kw: {"distance_m": 155.0, "damage_sum": 0.0, "avg_speed_kmh": 38.0},
    )
    monkeypatch.setattr(
        qa_rs,
        "set_beamng_time_of_day",
        lambda _mcp, t, play=False: tod_calls.append(float(t)) or {"ok": True, "requested": float(t)},
    )

    class _NightMcp:
        def call_tool(self, _name: str, _args: dict[str, object] | None = None) -> str:
            return "{}"

    poly = next(p for p in DEFAULT_P9_POLYGONS if p.polygon_id == "p9_ivanovo_junction")
    res = run_night_lighting_test(
        _NightMcp(),  # type: ignore[arg-type]
        polygons=[poly],
        level_id="ivanovo_shuya_v2",
        screenshot_dir=tmp_path,
        t0=0.0,
        commit="nite123",
        seed=99,
    )
    assert tod_calls == [0.50, 0.24]
    assert 2.0 in sleeps
    assert len(res["shots"]) == 1
    assert res["shots"][0]["time_of_day"] == 0.50
    assert res["shots"][0]["height_m"] == 1.5
    assert res["short_drive"]["damage_sum"] == 0.0
    assert res["frame_dt_stats"]["fps_avg_exact"] == 99.1


def test_two_way_drive_and_lod_proximity_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qa_rs.time, "sleep", lambda _s: None)
    monkeypatch.setattr(qa_rs, "_query_surface_z", lambda _mcp, _x, _y, fb: fb)
    monkeypatch.setattr(qa_rs, "look_at", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_rs, "_start_frame_dt_recorder", lambda _mcp: None)
    monkeypatch.setattr(qa_rs, "stop_frame_dt_recorder_with_histogram", lambda _mcp: {"frames_total": 100, "hitches_gt_33ms": 0})
    monkeypatch.setattr(qa_rs, "sample_live_telemetry", lambda _mcp, _t0: {"fps_inst": 120.0, "terrain_draw_calls": 180})
    monkeypatch.setattr(qa_rs, "snap_screenshot", lambda _mcp, d, fn, _s: str(d / fn))
    monkeypatch.setattr(
        qa_rs,
        "run_drive_leg",
        lambda _mcp, *, name, start, target, speed_ms, max_time_s, perf_samples, t0, teleport_to_start=True: {
            "name": name,
            "start": list(start),
            "target": list(target),
            "damage_sum": 0.0,
        },
    )

    class _DummyMcp:
        def call_tool(self, _name: str, _args: dict[str, object] | None = None) -> str:
            return "{}"

    poly = next(p for p in DEFAULT_P9_POLYGONS if p.polygon_id == "p9_ivanovo_junction")
    tw = run_two_way_drive_check(_DummyMcp(), poly=poly, t0=0.0)  # type: ignore[arg-type]
    assert set(tw["legs"].keys()) == {"fwd", "rev"}
    assert tw["legs"]["fwd"]["drive"]["start"] == tw["legs"]["rev"]["drive"]["target"]
    assert tw["legs"]["fwd"]["drive"]["target"] == tw["legs"]["rev"]["drive"]["start"]
    assert tw["snapped_to_navgraph"] is False
    assert "all_reached_target" in tw
    assert "max_damage_sum" in tw

    class _NavSnapMcp:
        def call_tool(self, name: str, _args: dict[str, object] | None = None) -> str:
            if name == "run_lua":
                return json.dumps(
                    {
                        "source": "navgraph_walk",
                        "start": [7944.0, -8306.0, 108.5],
                        "target": [8127.9, -8348.0, 106.2],
                        "start_node": "n_a",
                        "target_node": "n_b",
                        "euclid_m": 188.64,
                    }
                )
            return "{}"

    monkeypatch.setattr(
        qa_rs,
        "run_drive_leg",
        lambda _mcp, *, name, start, target, speed_ms, max_time_s, perf_samples, t0, teleport_to_start=True: {
            "name": name,
            "start": list(start),
            "target": list(target),
            "max_time_s": max_time_s,
            "reached_target": name.endswith("_fwd"),
            "damage_sum": 12.5 if name.endswith("_rev") else 0.0,
        },
    )
    gs_poly = next(p for p in DEFAULT_P9_POLYGONS if p.polygon_id == "p9_golden_sector")
    tw_snap = run_two_way_drive_check(_NavSnapMcp(), poly=gs_poly, t0=0.0)  # type: ignore[arg-type]
    assert tw_snap["snapped_to_navgraph"] is True
    assert tw_snap["endpoint_source"] == "navgraph_walk"
    assert tw_snap["start_xy"] == [7944.0, -8306.0]
    assert tw_snap["target_xy"] == [8127.9, -8348.0]
    assert tw_snap["max_time_s"] >= 50.0
    assert tw_snap["legs"]["fwd"]["reached_target"] is True
    assert tw_snap["legs"]["fwd"]["damage_sum"] == 0.0
    assert tw_snap["legs"]["rev"]["reached_target"] is False
    assert tw_snap["legs"]["rev"]["damage_sum"] == 12.5
    assert tw_snap["all_reached_target"] is False
    assert tw_snap["max_damage_sum"] == 12.5
    assert tw_snap["zero_damage"] is False

    lod = run_lod_proximity_check(
        _DummyMcp(),  # type: ignore[arg-type]
        poly=poly,
        level_id="ivanovo_shuya_v2",
        screenshot_dir=tmp_path,
        t0=0.0,
        commit="lod123",
        seed=5,
    )
    assert lod["distances_m"] == [50.0, 150.0, 400.0]
    assert [s["distance_m"] for s in lod["steps"]] == [50.0, 150.0, 400.0]
    assert lod["steps"][1]["shot"]["pose_id"] == "lod_150m"
    assert lod["steps"][1]["shot"]["commit"] == "lod123"


def test_cli_targeted_live_flags_dispatch_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lvl = _make_synthetic_level(tmp_path, bad_bridge_mark=False)
    monkeypatch.setattr(qa_rs.time, "sleep", lambda _s: None)
    monkeypatch.setattr(qa_rs, "_query_surface_z", lambda _mcp, _x, _y, fb: fb)
    monkeypatch.setattr(qa_rs, "look_at", lambda *_a, **_kw: None)
    monkeypatch.setattr(qa_rs, "_start_frame_dt_recorder", lambda _mcp: None)
    monkeypatch.setattr(qa_rs, "stop_frame_dt_recorder_with_histogram", lambda _mcp: {"frames_total": 100, "hitches_gt_33ms": 0})
    monkeypatch.setattr(qa_rs, "sample_live_telemetry", lambda _mcp, _t0: {"fps_inst": 105.0})
    monkeypatch.setattr(qa_rs, "snap_screenshot", lambda _mcp, d, fn, _s: str(d / fn))
    monkeypatch.setattr(qa_rs, "run_drive_leg", lambda *_a, **_kw: {"distance_m": 150.0, "damage_sum": 0.0})
    monkeypatch.setattr(qa_rs, "inspect_settings", lambda *_a, **_kw: {})
    monkeypatch.setattr(qa_rs, "query_nvidia_smi", lambda: None)
    monkeypatch.setattr(qa_rs, "classify_beamng_log", lambda *_a: {"level_error_lines": 0})

    class _FakeBridge:
        def get(self, path: str, timeout: float = 5.0) -> dict[str, object]:
            if path == "/health":
                return {"ok": True}
            if path == "/status":
                return {"running": True, "mcp_ready": True, "current_level": "ivanovo_shuya_v2"}
            return {}

        def post(self, path: str, body: dict[str, object] | None = None, timeout: float = 20.0) -> dict[str, object]:
            return {"ok": True}

    class _FakeMcp:
        def __init__(self, url: str = "", timeout: float = 15.0) -> None:
            self.url = url

        def initialize(self) -> bool:
            return True

        def call_tool(self, name: str, _args: dict[str, object] | None = None) -> str:
            if name == "run_lua":
                return json.dumps({"has_module": True, "active": False, "controller_count": 0, "instance_count": 0, "nearby_controllers": [], "nearby_instances": []})
            return "{}"

    @dataclass
    class _FakeStaticBudget:
        decal_roads: int = 3
        ts_statics: int = 2

    monkeypatch.setattr(qa_rs, "BeamNgBridgeClient", _FakeBridge)
    monkeypatch.setattr(qa_rs, "BeamNgMcpClient", _FakeMcp)
    monkeypatch.setattr(qa_rs, "inspect_static_budget", lambda *_a, **_kw: _FakeStaticBudget())
    monkeypatch.setattr(qa_rs, "inspect_extended_static", lambda *_a, **_kw: {})

    out_json = tmp_path / "targeted_live.json"
    rc = main(
        [
            "--level",
            "ivanovo_shuya_v2",
            "--level-dir",
            str(lvl),
            "--polygon",
            "p9_ivanovo_junction",
            "--no-restart",
            "--signal-cycle",
            "--night-test",
            "--two-way-drive",
            "--lod-check",
            "--screenshot-dir",
            str(tmp_path / "shots"),
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["mode"] == "targeted-live"
    assert report["signal_cycle"]["ai_obedience_status"] == "inactive_or_unbound_in_core_trafficSignals"
    assert report["night_test"]["night_time"] == 0.5
    assert set(report["two_way_drive"]["legs"].keys()) == {"fwd", "rev"}
    assert len(report["lod_proximity"]["steps"]) == 3
