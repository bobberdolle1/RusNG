"""Phase 2 Architecture, Coverage & D3D12 Visual Benchmark QA Harness.

Provides:
1. Offline & live building/material/COLLADA coverage audit (``--mode offline-audit``),
   including optional OSM footprint census comparison per test zone.
2. Reproducible 4-zone multi-angle camera pose generation (driver-eye, sidewalk,
   facade closeup, aerial, multi-heading) + Before/After screenshot capture.
3. Per-frame ``dtReal`` frametime histogram & percentile collection
   (p50, p90, p95, p99, p99.9, max, 9-bin ms histogram, hitch counters).
4. Baseline comparison & gate verification against ``b8025a2`` checkpoints
   (``docs/benchmarks/stabilization_after.json`` and
   ``docs/benchmarks/golden_sector_v2_regression.json`` — preserved intact).

Controls BeamNG.drive strictly through ``scripts/beamng_host_bridge.py`` and
BeamNG HTTP MCP, never logs or stores bridge tokens, and anonymizes all local
paths in output JSON reports.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import shutil
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for _p in (SCRIPTS_DIR, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from beamng_host_bridge import BeamNgBridgeClient  # noqa: E402
from benchmark_level import (  # noqa: E402
    DEFAULT_BEAMNG_EXE,
    DEFAULT_MCP_URL,
    DEFAULT_USER_DIR,
    BeamNgMcpClient,
    inspect_settings,
    inspect_static_budget,
    query_nvidia_smi,
)
from qa_scaling_experiment import (  # noqa: E402
    _start_frame_dt_recorder,
    _stop_frame_dt_recorder,
    anonymize_obj,
    classify_beamng_log,
    inspect_extended_static,
    look_at,
    probe_end_to_end_nav_path,
    probe_navgraph_points,
    probe_scene_lua,
    probe_surface_and_double_collision,
    probe_zfighting_and_materials,
    run_camera_spin_stress,
    run_stabilization_suite,
    sample_live_telemetry,
    snap_screenshot,
    summarize_samples,
    discover_p152_waypoints,
)

PROTECTED_CHECKPOINTS = frozenset(
    {
        "stabilization_after.json",
        "stabilization_before.json",
        "golden_sector_v2_regression.json",
    }
)

DEFAULT_STABILIZATION_BASELINE = REPO_ROOT / "docs" / "benchmarks" / "stabilization_after.json"
DEFAULT_GOLDEN_BASELINE = REPO_ROOT / "docs" / "benchmarks" / "golden_sector_v2_regression.json"

#: Frametime histogram bucket upper bounds (ms). Final bucket is >= 100.0 ms.
FRAMETIME_HIST_EDGES_MS: tuple[tuple[str, float, float], ...] = (
    ("lt_4ms", 0.0, 4.0),
    ("4_to_8ms", 4.0, 8.0),
    ("8_to_12ms", 8.0, 12.0),
    ("12_to_16_7ms", 12.0, 16.67),
    ("16_7_to_25ms", 16.67, 25.0),
    ("25_to_33_3ms", 25.0, 33.33),
    ("33_3_to_50ms", 33.33, 50.0),
    ("50_to_100ms", 50.0, 100.0),
    ("ge_100ms", 100.0, float("inf")),
)

#: Acceptance gates relative to b8025a2 stabilization checkpoint.
MIN_FPS_RETENTION_RATIO = 0.85
MAX_VRAM_MIB = 8192.0
MAX_SPIN_HITCHES_GT_33MS = 0


@dataclass(slots=True)
class VisualTestZone:
    """Definition of one representative architectural QA test zone."""

    zone_id: str
    label: str
    category: str
    level_ids: list[str]
    focus_xy: tuple[float, float]
    road_xy: tuple[float, float]
    heading_deg: float = 0.0
    z_hint: float = 115.0
    facade_dist_m: float = 22.0
    facade_height_m: float = 4.5
    aerial_dist_m: float = 95.0
    aerial_height_m: float = 65.0
    audit_radius_m: float = 250.0
    zone_bounds: tuple[float, float, float, float] | None = None
    notes: str = ""


#: Verified 4 representative 500x500 m visual test zones (docs/research/russian_architecture.md).
DEFAULT_TEST_ZONES: list[VisualTestZone] = [
    VisualTestZone(
        zone_id="golden_sector_private",
        label="Zone 1: Golden Sector Private Sector (Kokhma SE)",
        category="private_sector",
        level_ids=["ivanovo_golden_sector", "ivanovo_shuya_v2"],
        focus_xy=(8745.72, -8373.03),
        road_xy=(8773.05, -8365.78),
        heading_deg=234.1,
        z_hint=115.0,
        facade_dist_m=22.0,
        facade_height_m=3.2,
        aerial_dist_m=110.0,
        aerial_height_m=75.0,
        audit_radius_m=250.0,
        zone_bounds=(8500.0, -8500.0, 9000.0, -8000.0),
        notes="198 OSM footprints (139 house, 59 yes); 196/198 dropped under b8025a2 max_buildings=12000.",
    ),
    VisualTestZone(
        zone_id="ivanovo_multistory",
        label="Zone 2: Ivanovo Multi-Story (Sovetskaya / Krasnogvardeyskaya)",
        category="multistory_apartment",
        level_ids=["ivanovo_shuya_v2"],
        focus_xy=(1363.88, -722.59),
        road_xy=(1338.38, -735.97),
        heading_deg=69.1,
        z_hint=125.0,
        facade_dist_m=26.0,
        facade_height_m=8.5,
        aerial_dist_m=125.0,
        aerial_height_m=85.0,
        audit_radius_m=250.0,
        zone_bounds=(1000.0, -1000.0, 1500.0, -500.0),
        notes="155 OSM footprints (95 apartments: 82x5F, 5x9F, 3x14F, 1x20F; 39/155 kept at 12k).",
    ),
    VisualTestZone(
        zone_id="shuya_historic_lowrise",
        label="Zone 3: Shuya Historic & Low-Rise (Lenin Sq / Gostiny Dvor)",
        category="historic_lowrise",
        level_ids=["ivanovo_shuya_v2"],
        focus_xy=(24811.84, -16258.66),
        road_xy=(24790.55, -16243.19),
        heading_deg=281.9,
        z_hint=106.8,
        facade_dist_m=22.0,
        facade_height_m=4.5,
        aerial_dist_m=115.0,
        aerial_height_m=75.0,
        audit_radius_m=250.0,
        zone_bounds=(24500.0, -16500.0, 25000.0, -16000.0),
        notes="156 OSM footprints (1-3F historic commercial/residential; 75/156 kept at 12k).",
    ),
    VisualTestZone(
        zone_id="industrial_textile_warehouse",
        label="Zone 4: Industrial Mill & Garage Zone (Gromoboya / Slesarny)",
        category="industrial",
        level_ids=["ivanovo_shuya_v2"],
        focus_xy=(-607.90, 1377.40),
        road_xy=(-646.27, 1355.10),
        heading_deg=305.1,
        z_hint=125.0,
        facade_dist_m=32.0,
        facade_height_m=6.5,
        aerial_dist_m=135.0,
        aerial_height_m=85.0,
        audit_radius_m=250.0,
        zone_bounds=(-1000.0, 1000.0, -500.0, 1500.0),
        notes="44 OSM footprints (11 industrial mills, 9 GSK garages, 23 yes, 1 commercial; 35/44 kept at 12k).",
    ),
]


@dataclass(slots=True)
class CameraPose:
    """Reproducible camera pose specification relative to grounded surface Z."""

    pose_id: str
    kind: str
    cam_xy: tuple[float, float]
    cam_z_offset: float
    target_xy: tuple[float, float]
    target_z_offset: float
    fov: float = 60.0
    heading_deg: float = 0.0


def load_test_zones(zones_json: Path | None) -> list[VisualTestZone]:
    """Load zone definitions from JSON or fall back to ``DEFAULT_TEST_ZONES``."""
    if zones_json is None:
        return list(DEFAULT_TEST_ZONES)
    payload = json.loads(zones_json.read_text(encoding="utf-8"))
    raw_list = payload.get("zones", payload) if isinstance(payload, dict) else payload
    zones: list[VisualTestZone] = []
    for item in raw_list:
        zones.append(
            VisualTestZone(
                zone_id=str(item["zone_id"]),
                label=str(item.get("label", item["zone_id"])),
                category=str(item.get("category", "general")),
                level_ids=list(item.get("level_ids") or ["ivanovo_shuya_v2"]),
                focus_xy=(float(item["focus_xy"][0]), float(item["focus_xy"][1])),
                road_xy=(float(item["road_xy"][0]), float(item["road_xy"][1])),
                heading_deg=float(item.get("heading_deg", 0.0)),
                z_hint=float(item.get("z_hint", 115.0)),
                facade_dist_m=float(item.get("facade_dist_m", 22.0)),
                facade_height_m=float(item.get("facade_height_m", 4.5)),
                aerial_dist_m=float(item.get("aerial_dist_m", 95.0)),
                aerial_height_m=float(item.get("aerial_height_m", 65.0)),
                audit_radius_m=float(item.get("audit_radius_m", 250.0)),
                zone_bounds=(
                    tuple(float(v) for v in item["zone_bounds"])  # type: ignore[arg-type]
                    if item.get("zone_bounds")
                    else None
                ),
                notes=str(item.get("notes", "")),
            )
        )
    return zones


def build_zone_camera_poses(zone: VisualTestZone) -> list[CameraPose]:
    """Build deterministic multi-angle camera poses for one test zone.

    Generates driver-eye (forward & reverse), sidewalk, facade close-up,
    aerial oblique, and 4 cardinal headings (0/90/180/270 deg).
    """
    rad = math.radians(zone.heading_deg)
    fwd_x, fwd_y = math.cos(rad), math.sin(rad)
    right_x, right_y = math.sin(rad), -math.cos(rad)

    rx, ry = zone.road_xy
    fx, fy = zone.focus_xy

    dx_rf = fx - rx
    dy_rf = fy - ry
    dist_rf = math.hypot(dx_rf, dy_rf)
    if dist_rf > 1.0:
        to_focus = (dx_rf / dist_rf, dy_rf / dist_rf)
    else:
        to_focus = (right_x, right_y)

    poses = [
        CameraPose(
            pose_id="driver_eye_fwd",
            kind="driver_eye",
            cam_xy=(rx, ry),
            cam_z_offset=1.35,
            target_xy=(rx + fwd_x * 45.0, ry + fwd_y * 45.0),
            target_z_offset=1.35,
            fov=65.0,
            heading_deg=zone.heading_deg % 360.0,
        ),
        CameraPose(
            pose_id="driver_eye_rev",
            kind="driver_eye",
            cam_xy=(rx + fwd_x * 20.0, ry + fwd_y * 20.0),
            cam_z_offset=1.35,
            target_xy=(rx - fwd_x * 35.0, ry - fwd_y * 35.0),
            target_z_offset=1.35,
            fov=65.0,
            heading_deg=(zone.heading_deg + 180.0) % 360.0,
        ),
        CameraPose(
            pose_id="sidewalk",
            kind="sidewalk",
            cam_xy=(rx + to_focus[0] * 6.5 - fwd_x * 10.0, ry + to_focus[1] * 6.5 - fwd_y * 10.0),
            cam_z_offset=1.70,
            target_xy=(fx, fy),
            target_z_offset=max(2.5, zone.facade_height_m * 0.7),
            fov=62.0,
            heading_deg=math.degrees(math.atan2(fy - (ry + to_focus[1] * 6.5), fx - (rx + to_focus[0] * 6.5))) % 360.0,
        ),
        CameraPose(
            pose_id="facade_closeup",
            kind="facade_closeup",
            cam_xy=(fx - to_focus[0] * zone.facade_dist_m, fy - to_focus[1] * zone.facade_dist_m),
            cam_z_offset=min(4.0, zone.facade_height_m * 0.65),
            target_xy=(fx, fy),
            target_z_offset=zone.facade_height_m * 0.65,
            fov=52.0,
            heading_deg=math.degrees(math.atan2(to_focus[1], to_focus[0])) % 360.0,
        ),
        CameraPose(
            pose_id="aerial_oblique",
            kind="aerial",
            cam_xy=(fx - to_focus[0] * zone.aerial_dist_m, fy - to_focus[1] * zone.aerial_dist_m),
            cam_z_offset=zone.aerial_height_m,
            target_xy=(fx, fy),
            target_z_offset=2.0,
            fov=62.0,
            heading_deg=math.degrees(math.atan2(to_focus[1], to_focus[0])) % 360.0,
        ),
    ]

    for h_deg in (0.0, 90.0, 180.0, 270.0):
        hr = math.radians(h_deg)
        poses.append(
            CameraPose(
                pose_id=f"heading_{int(h_deg):03d}",
                kind="multi_heading",
                cam_xy=(rx, ry),
                cam_z_offset=2.2,
                target_xy=(rx + math.cos(hr) * 45.0, ry + math.sin(hr) * 45.0),
                target_z_offset=2.2,
                fov=65.0,
                heading_deg=h_deg,
            )
        )
    return poses


def summarize_frame_dts(dts_ms: list[float]) -> dict[str, Any]:
    """Compute percentiles, hitch counts, and histogram bins from raw ``dtReal`` (ms) samples."""
    clean = [float(x) for x in dts_ms if isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) > 0.0]
    if not clean:
        return {"frames_total": 0, "histogram": {}}

    s_dts = sorted(clean)
    n = len(s_dts)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, int(math.ceil(n * p)) - 1))
        return s_dts[idx]

    avg_ms = statistics.mean(clean)
    p50_ms = _pct(0.50)
    p90_ms = _pct(0.90)
    p95_ms = _pct(0.95)
    p99_ms = _pct(0.99)
    p999_ms = _pct(0.999)

    histogram: dict[str, dict[str, Any]] = {}
    for label, lo, hi in FRAMETIME_HIST_EDGES_MS:
        cnt = sum(1 for x in clean if lo <= x < hi)
        histogram[label] = {
            "count": cnt,
            "pct": round(100.0 * cnt / n, 2),
        }

    return {
        "frames_total": n,
        "frametime_avg_ms": round(avg_ms, 2),
        "frametime_min_ms": round(s_dts[0], 2),
        "frametime_p50_ms": round(p50_ms, 2),
        "frametime_p90_ms": round(p90_ms, 2),
        "frametime_p95_ms": round(p95_ms, 2),
        "frametime_p99_ms": round(p99_ms, 2),
        "frametime_p999_ms": round(p999_ms, 2),
        "frametime_max_ms": round(s_dts[-1], 2),
        "fps_avg_exact": round(1000.0 / avg_ms, 2) if avg_ms > 0 else None,
        "fps_p50_exact": round(1000.0 / p50_ms, 2) if p50_ms > 0 else None,
        "fps_1pct_low_exact": round(1000.0 / p99_ms, 2) if p99_ms > 0 else None,
        "fps_0_1pct_low_exact": round(1000.0 / p999_ms, 2) if p999_ms > 0 else None,
        "hitches_gt_33ms": sum(1 for x in clean if x > 33.33),
        "hitches_gt_50ms": sum(1 for x in clean if x > 50.0),
        "hitches_gt_100ms": sum(1 for x in clean if x > 100.0),
        "histogram": histogram,
    }


def stop_frame_dt_recorder_with_histogram(mcp: BeamNgMcpClient) -> dict[str, Any]:
    """Stop the transient Lua ``dtReal`` recorder and return percentiles + histogram."""
    raw = mcp.call_tool(
        "run_lua",
        {
            "code": (
                "_G._qa_prof_active = false; "
                "local d = _G._qa_dts or {}; "
                "_G._qa_dts = {}; "
                "return jsonEncode(d)"
            )
        },
    )
    dts = json.loads(raw)
    if not isinstance(dts, list):
        return {"frames_total": 0, "histogram": {}}
    return summarize_frame_dts(dts)


_CHUNK_RE = re.compile(r"chunk_(-?\d+)_(-?\d+)\.dae$")


def _inspect_collada_file(dae_path: Path) -> dict[str, Any]:
    """Extract visual triangles, Colmesh triangles, material batch count, and LOD nodes."""
    visual_tris = 0
    colmesh_tris = 0
    mat_batches = 0
    materials: set[str] = set()
    has_colmesh = False
    lod_nodes: set[str] = set()

    try:
        tree = ET.parse(dae_path)
    except ET.ParseError:
        return {
            "parse_error": True,
            "visual_tris": 0,
            "colmesh_tris": 0,
            "mat_batches": 0,
            "materials": [],
            "has_colmesh": False,
            "lod_nodes": [],
        }

    root = tree.getroot()
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag[: root.tag.index("}") + 1]

    for geom in root.findall(f".//{ns}geometry"):
        gid = (geom.attrib.get("id") or geom.attrib.get("name") or "").lower()
        is_col = "colmesh" in gid
        for prim_tag in ("triangles", "polylist"):
            for elem in geom.findall(f".//{ns}{prim_tag}"):
                cnt = int(elem.attrib.get("count", "0") or 0)
                mat = elem.attrib.get("material")
                if is_col:
                    colmesh_tris += cnt
                    has_colmesh = True
                else:
                    visual_tris += cnt
                    mat_batches += 1
                    if mat:
                        materials.add(mat)

    for node in root.findall(f".//{ns}node"):
        nid = node.attrib.get("id") or node.attrib.get("name") or ""
        low = nid.lower()
        if "colmesh" in low:
            has_colmesh = True
        if low.startswith("detail") or low.startswith("nulldetail"):
            lod_nodes.add(nid)

    return {
        "parse_error": False,
        "visual_tris": visual_tris,
        "colmesh_tris": colmesh_tris,
        "mat_batches": mat_batches,
        "materials": sorted(materials),
        "has_colmesh": has_colmesh,
        "lod_nodes": sorted(lod_nodes),
    }


def _collect_level_building_items(level_dir: Path) -> list[dict[str, Any]]:
    """Collect building/landmark ``TSStatic`` entries from ``items.level.json``."""
    items: list[dict[str, Any]] = []
    bldg_items = level_dir / "main" / "MissionGroup" / "level_objects" / "buildings" / "items.level.json"
    scan_files = [bldg_items] if bldg_items.is_file() else list((level_dir / "main").rglob("items.level.json"))
    for fpath in scan_files:
        for line in fpath.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("class") != "TSStatic":
                continue
            shape = str(obj.get("shapeName") or "")
            if "/buildings/" in shape or "/landmarks/" in shape or obj.get("__parent") in ("buildings", "landmarks"):
                items.append(obj)
    return items


def _audit_osm_building_coverage(
    config_path: Path,
    zones: list[VisualTestZone],
    built_building_count: int | None = None,
) -> dict[str, Any]:
    """Compare cached OSM building footprints against level bounds and test zones."""
    from ivanovo2beam.buildings.footprints import extract_buildings
    from ivanovo2beam.config import ProjectConfig
    from ivanovo2beam.osm.pbf import parse_osm_pbf

    cfg = ProjectConfig.load(config_path)
    if cfg.level is None:
        return {"available": False, "reason": "config has no level section"}
    pbf_files = sorted(cfg.cache_path("osm").glob("*.osm.pbf"))
    if not pbf_files:
        return {"available": False, "reason": "no .osm.pbf in cache"}

    proj = cfg.projection
    half_extent = 0.5 * cfg.level.grid.extent_m
    cx, cy = cfg.level_grid_center()
    min_x, max_x = cx - half_extent, cx + half_extent
    min_y, max_y = cy - half_extent, cy + half_extent
    w, s = proj.world_to_geo(min_x, min_y)
    e, n = proj.world_to_geo(max_x, max_y)

    osm_data = parse_osm_pbf(pbf_files[0], bbox=(w, s, e, n))
    all_blds, _ = extract_buildings(osm_data, proj, clip_bounds=(min_x, min_y, max_x, max_y), max_buildings=None)

    def _centroid_xy(bld: Any) -> tuple[float, float]:
        ring = bld.ring
        return (float(ring[:, 0].mean()), float(ring[:, 1].mean()))

    in_bounds: list[tuple[Any, float, float]] = []
    for b in all_blds:
        bx, by = _centroid_xy(b)
        if min_x <= bx <= max_x and min_y <= by <= max_y:
            in_bounds.append((b, bx, by))

    capped_limit = cfg.buildings_max_buildings
    selected_count = (
        built_building_count
        if built_building_count is not None
        else (min(len(in_bounds), capped_limit) if capped_limit is not None else len(in_bounds))
    )

    by_class: dict[str, int] = {}
    for b, _, _ in in_bounds:
        by_class[b.klass] = by_class.get(b.klass, 0) + 1

    zone_counts: dict[str, Any] = {}
    for z in zones:
        if z.zone_bounds is not None:
            x0, y0, x1, y1 = z.zone_bounds
            in_z = [b for b, bx, by in in_bounds if x0 <= bx <= x1 and y0 <= by <= y1]
        else:
            zx, zy = z.focus_xy
            r2 = z.audit_radius_m * z.audit_radius_m
            in_z = [b for b, bx, by in in_bounds if (bx - zx) ** 2 + (by - zy) ** 2 <= r2]
        z_classes: dict[str, int] = {}
        for b in in_z:
            z_classes[b.klass] = z_classes.get(b.klass, 0) + 1
        zone_counts[z.zone_id] = {
            "zone_bounds": list(z.zone_bounds) if z.zone_bounds is not None else None,
            "radius_m": z.audit_radius_m,
            "osm_buildings_in_zone": len(in_z),
            "by_class": dict(sorted(z_classes.items(), key=lambda kv: (-kv[1], kv[0]))),
        }

    return {
        "available": True,
        "pbf_file": pbf_files[0].name,
        "osm_buildings_extracted": len(all_blds),
        "osm_buildings_in_terrain_bounds": len(in_bounds),
        "config_max_buildings": capped_limit,
        "estimated_selected_buildings": selected_count,
        "coverage_pct": round(100.0 * selected_count / max(1, len(in_bounds)), 2),
        "class_distribution": dict(sorted(by_class.items(), key=lambda kv: (-kv[1], kv[0]))),
        "zones": zone_counts,
    }


def audit_level_coverage(
    level_id: str,
    level_dir: Path,
    zones: list[VisualTestZone],
    *,
    config_path: Path | None = None,
    with_osm: bool = False,
) -> dict[str, Any]:
    """Audit built level building chunks, materials, COLLADA stats, and per-zone coverage."""
    if not level_dir.is_dir():
        raise FileNotFoundError(f"Level directory does not exist: {level_dir}")

    bldg_art_dir = level_dir / "art" / "shapes" / "buildings"
    mats_file = bldg_art_dir / "main.materials.json"
    materials_info: dict[str, Any] = {"present": mats_file.is_file(), "count": 0, "keys": []}
    if mats_file.is_file():
        mats = json.loads(mats_file.read_text(encoding="utf-8"))
        materials_info = {
            "present": True,
            "count": len(mats),
            "bytes": mats_file.stat().st_size,
            "keys": sorted(mats.keys()),
        }

    dae_files = sorted(bldg_art_dir.glob("*.dae")) if bldg_art_dir.is_dir() else []
    landmark_art_dir = level_dir / "art" / "shapes" / "landmarks"
    landmark_daes = sorted(landmark_art_dir.glob("*.dae")) if landmark_art_dir.is_dir() else []

    total_dae_bytes = 0
    total_visual_tris = 0
    total_colmesh_tris = 0
    total_mat_batches = 0
    max_chunk_mat_batches = 0
    max_chunk_visual_tris = 0
    max_chunk_bytes = 0
    chunks_with_colmesh = 0
    parse_errors = 0
    used_materials: set[str] = set()
    lod_node_names: set[str] = set()
    chunk_stats: dict[str, dict[str, Any]] = {}

    for dae in dae_files:
        sz = dae.stat().st_size
        total_dae_bytes += sz
        info = _inspect_collada_file(dae)
        if info["parse_error"]:
            parse_errors += 1
        total_visual_tris += info["visual_tris"]
        total_colmesh_tris += info["colmesh_tris"]
        total_mat_batches += info["mat_batches"]
        max_chunk_mat_batches = max(max_chunk_mat_batches, int(info["mat_batches"]))
        max_chunk_visual_tris = max(max_chunk_visual_tris, int(info["visual_tris"]))
        max_chunk_bytes = max(max_chunk_bytes, sz)
        if info["has_colmesh"]:
            chunks_with_colmesh += 1
        used_materials.update(info["materials"])
        lod_node_names.update(info["lod_nodes"])
        chunk_stats[dae.name] = {
            "bytes": sz,
            "visual_tris": info["visual_tris"],
            "colmesh_tris": info["colmesh_tris"],
            "mat_batches": info["mat_batches"],
        }

    ts_items = _collect_level_building_items(level_dir)
    chunk_positions: list[tuple[str, float, float, str]] = []
    collision_types: dict[str, int] = {}
    for obj in ts_items:
        pos = obj.get("position") or [0.0, 0.0, 0.0]
        shape = str(obj.get("shapeName") or "")
        fname = Path(shape).name
        ctype = str(obj.get("collisionType") or "unknown")
        collision_types[ctype] = collision_types.get(ctype, 0) + 1
        chunk_positions.append((fname, float(pos[0]), float(pos[1]), ctype))

    zone_coverage: dict[str, Any] = {}
    for z in zones:
        if level_id not in z.level_ids:
            continue
        zx, zy = z.focus_xy
        # Include chunks whose center is within audit_radius_m + 550m (half-diagonal of 750m chunk).
        max_r = z.audit_radius_m + 550.0
        nearby = []
        near_visual_tris = 0
        near_col_tris = 0
        for fname, px, py, ctype in chunk_positions:
            dist = math.hypot(px - zx, py - zy)
            if dist <= max_r:
                cs = chunk_stats.get(fname, {})
                near_visual_tris += int(cs.get("visual_tris", 0))
                near_col_tris += int(cs.get("colmesh_tris", 0))
                nearby.append({"dae": fname, "dist_m": round(dist, 1), "collisionType": ctype, **cs})
        zone_coverage[z.zone_id] = {
            "focus_xy": list(z.focus_xy),
            "audit_radius_m": z.audit_radius_m,
            "nearby_chunks": len(nearby),
            "nearby_visual_tris": near_visual_tris,
            "nearby_colmesh_tris": near_col_tris,
            "chunks": sorted(nearby, key=lambda c: c["dist_m"])[:8],
        }

    # Optional provenance / manifest summary if emitted by build.py
    prov_file = level_dir / "provenance.json"
    provenance_summary: dict[str, Any] = {}
    built_bldg_count: int | None = None
    if prov_file.is_file():
        with contextlib.suppress(Exception):
            prov = json.loads(prov_file.read_text(encoding="utf-8"))
            if isinstance(prov, dict):
                provenance_summary = {
                    k: prov[k]
                    for k in ("building_count", "buildings_exported", "landmarks_count", "fences_count")
                    if k in prov
                }
                if isinstance(prov.get("buildings_exported"), int):
                    built_bldg_count = prov["buildings_exported"]

    osm_audit: dict[str, Any] = {"available": False, "reason": "skipped (pass --with-osm)"}
    if with_osm and config_path is not None and config_path.is_file():
        osm_audit = _audit_osm_building_coverage(config_path, zones, built_building_count=built_bldg_count)

    return {
        "level_id": level_id,
        "materials": materials_info,
        "building_dae_count": len(dae_files),
        "landmark_dae_count": len(landmark_daes),
        "building_dae_mib": round(total_dae_bytes / (1024.0 * 1024.0), 2),
        "max_chunk_dae_mib": round(max_chunk_bytes / (1024.0 * 1024.0), 2),
        "total_visual_tris": total_visual_tris,
        "max_chunk_visual_tris": max_chunk_visual_tris,
        "total_colmesh_tris": total_colmesh_tris,
        "total_mat_batches": total_mat_batches,
        "max_chunk_mat_batches": max_chunk_mat_batches,
        "chunks_with_colmesh": chunks_with_colmesh,
        "dae_parse_errors": parse_errors,
        "used_materials": sorted(used_materials),
        "lod_nodes": sorted(lod_node_names),
        "ts_static_building_items": len(ts_items),
        "ts_static_collision_types": collision_types,
        "provenance": provenance_summary,
        "zone_coverage": zone_coverage,
        "osm_coverage": osm_audit,
    }


def assert_dae_budget(
    coverage_audit: dict[str, Any],
    *,
    max_batches_per_chunk: int = 24,
    max_total_visual_tris: int = 15_000_000,
) -> None:
    """Fail fast before live BeamNG launch if chunk batches or tris risk bindless OOM."""
    max_batches = int(coverage_audit.get("max_chunk_mat_batches") or 0)
    total_tris = int(coverage_audit.get("total_visual_tris") or 0)
    total_batches = int(coverage_audit.get("total_mat_batches") or 0)
    dae_mib = float(coverage_audit.get("building_dae_mib") or 0.0)
    errors: list[str] = []
    if max_batches > max_batches_per_chunk:
        errors.append(
            f"max_chunk_mat_batches={max_batches} exceeds <= {max_batches_per_chunk} (total_mat_batches={total_batches})"
        )
    if total_tris > max_total_visual_tris:
        errors.append(
            f"total_visual_tris={total_tris:,} exceeds <= {max_total_visual_tris:,} (building_dae_mib={dae_mib:.1f})"
        )
    if errors:
        raise ValueError(
            "Pre-launch DAE budget check failed (pass --skip-budget-check to override): " + "; ".join(errors)
        )


def _extract_corridor_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Normalize key KPI fields from a stabilization/benchmark JSON report."""
    stab = report.get("stabilization") or {}
    regimes = stab.get("regimes") or {}
    spins = stab.get("camera_spin_stress") or []
    legs = stab.get("continuous_roundtrip_legs") or report.get("drive_legs") or []
    rt_perf = stab.get("roundtrip_perf_summary") or {}
    log_m = report.get("log_metrics") or {}

    vram_candidates = [
        float(r["vram_peak_mib"])
        for r in list(regimes.values()) + ([rt_perf] if rt_perf else []) + ([report.get("perf_summary") or {}])
        if isinstance(r, dict) and isinstance(r.get("vram_peak_mib"), (int, float))
    ]
    dxgi_vram_candidates = []
    for sp in spins:
        for key in ("telemetry_pre", "telemetry_post"):
            snap = sp.get(key) or {}
            if isinstance(snap.get("nv_vram_used_mib"), (int, float)):
                vram_candidates.append(float(snap["nv_vram_used_mib"]))
            if isinstance(snap.get("vram_usage"), (int, float)) and snap["vram_usage"] > 0:
                dxgi_vram_candidates.append(float(snap["vram_usage"]) / (1024.0 * 1024.0))
    for z in (report.get("arch_zones") or {}).values():
        if not isinstance(z, dict):
            continue
        zp = z.get("perf_summary") or {}
        if isinstance(zp.get("vram_peak_mib"), (int, float)):
            vram_candidates.append(float(zp["vram_peak_mib"]))
        if isinstance(zp.get("dxgi_vram_peak_mib"), (int, float)):
            dxgi_vram_candidates.append(float(zp["dxgi_vram_peak_mib"]))
        zsp = z.get("camera_spin") or {}
        for key in ("telemetry_pre", "telemetry_post"):
            snap = zsp.get(key) or {}
            if isinstance(snap.get("nv_vram_used_mib"), (int, float)):
                vram_candidates.append(float(snap["nv_vram_used_mib"]))
            if isinstance(snap.get("vram_usage"), (int, float)) and snap["vram_usage"] > 0:
                dxgi_vram_candidates.append(float(snap["vram_usage"]) / (1024.0 * 1024.0))

    spin_hitches = sum(
        int((sp.get("frame_dt_stats") or {}).get("hitches_gt_33ms", 0))
        for sp in spins
    )
    zone_hitches = sum(
        int(((z.get("frame_dt_stats") or {}).get("hitches_gt_33ms", 0)))
        for z in (report.get("arch_zones") or {}).values()
        if isinstance(z, dict)
    )

    bounds_errors = 0
    for sample in log_m.get("level_error_samples") or []:
        if "Bounds" in str(sample):
            bounds_errors += 1

    return {
        "level_id": report.get("level_id"),
        "wall_load_to_ready_s": report.get("wall_load_to_ready_s"),
        "world_ready_s": log_m.get("world_ready_s"),
        "urban_ivanovo_fps": (regimes.get("urban_ivanovo") or {}).get("fps_avg"),
        "urban_ivanovo_1pct": (regimes.get("urban_ivanovo") or {}).get("fps_1pct_low"),
        "urban_shuya_fps": (regimes.get("urban_shuya") or {}).get("fps_avg"),
        "urban_shuya_1pct": (regimes.get("urban_shuya") or {}).get("fps_1pct_low"),
        "rural_p152_fps": (regimes.get("rural_p152") or {}).get("fps_avg"),
        "rural_p152_1pct": (regimes.get("rural_p152") or {}).get("fps_1pct_low"),
        "roundtrip_fps": rt_perf.get("fps_avg"),
        "roundtrip_1pct": rt_perf.get("fps_1pct_low"),
        "perf_summary_fps": (report.get("perf_summary") or {}).get("fps_avg"),
        "perf_summary_1pct": (report.get("perf_summary") or {}).get("fps_1pct_low"),
        "vram_peak_mib": round(max(vram_candidates), 1) if vram_candidates else None,
        "dxgi_vram_peak_mib": round(max(dxgi_vram_candidates), 1) if dxgi_vram_candidates else None,
        "spin_hitches_gt_33ms": spin_hitches,
        "zone_hitches_gt_33ms": zone_hitches,
        "level_error_lines": log_m.get("level_error_lines"),
        "decal_road_batch_errors": log_m.get("decal_road_batch_errors"),
        "bounds_errors": bounds_errors,
        "roundtrip_legs_total": len(legs),
        "roundtrip_legs_reached": sum(1 for l in legs if l.get("reached_target") is True),
        "roundtrip_max_damage": max(
            (int(l["damage_sum"]) for l in legs if isinstance(l.get("damage_sum"), (int, float))),
            default=0,
        ),
    }


def compare_reports(
    baseline_path: Path,
    candidate_path: Path,
    *,
    golden_baseline_path: Path | None = None,
    golden_candidate_path: Path | None = None,
) -> dict[str, Any]:
    """Compare candidate benchmark report(s) against ``b8025a2`` baselines and check gates."""
    base_raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    cand_raw = json.loads(candidate_path.read_text(encoding="utf-8"))
    base = _extract_corridor_metrics(base_raw)
    cand = _extract_corridor_metrics(cand_raw)

    checks: list[dict[str, Any]] = []

    def _check_fps_ratio(metric: str, label: str) -> None:
        bval = base.get(metric)
        cval = cand.get(metric)
        if bval and cval:
            ratio = cval / bval
            checks.append(
                {
                    "gate": label,
                    "baseline": bval,
                    "candidate": cval,
                    "ratio_pct": round(100.0 * ratio, 2),
                    "target": f">= {MIN_FPS_RETENTION_RATIO * 100:.0f}%",
                    "passed": ratio >= MIN_FPS_RETENTION_RATIO,
                }
            )

    for m_key, m_lbl in (
        ("urban_ivanovo_fps", "urban_ivanovo_fps_retention"),
        ("urban_shuya_fps", "urban_shuya_fps_retention"),
        ("rural_p152_fps", "rural_p152_fps_retention"),
        ("roundtrip_fps", "roundtrip_fps_retention"),
        ("perf_summary_fps", "perf_summary_fps_retention"),
    ):
        _check_fps_ratio(m_key, m_lbl)

    if cand.get("vram_peak_mib") is not None:
        checks.append(
            {
                "gate": "vram_peak_le_8gib",
                "baseline": base.get("vram_peak_mib"),
                "candidate": cand["vram_peak_mib"],
                "target": f"<= {MAX_VRAM_MIB:.0f} MiB",
                "passed": cand["vram_peak_mib"] <= MAX_VRAM_MIB,
            }
        )

    total_spin_hitches = int(cand.get("spin_hitches_gt_33ms") or 0) + int(cand.get("zone_hitches_gt_33ms") or 0)
    checks.append(
        {
            "gate": "zero_spin_hitches",
            "baseline": base.get("spin_hitches_gt_33ms"),
            "candidate": total_spin_hitches,
            "target": f"== {MAX_SPIN_HITCHES_GT_33MS}",
            "passed": total_spin_hitches <= MAX_SPIN_HITCHES_GT_33MS,
        }
    )

    if cand.get("level_error_lines") is not None:
        checks.append(
            {
                "gate": "zero_level_errors",
                "baseline": base.get("level_error_lines"),
                "candidate": cand["level_error_lines"],
                "target": "== 0",
                "passed": cand["level_error_lines"] == 0,
            }
        )

    if cand.get("decal_road_batch_errors") is not None:
        checks.append(
            {
                "gate": "zero_decal_road_batch_errors",
                "baseline": base.get("decal_road_batch_errors"),
                "candidate": cand["decal_road_batch_errors"],
                "target": "== 0",
                "passed": cand["decal_road_batch_errors"] == 0,
            }
        )

    if cand.get("roundtrip_legs_total"):
        checks.append(
            {
                "gate": "roundtrip_all_legs_reached",
                "baseline": f"{base.get('roundtrip_legs_reached')}/{base.get('roundtrip_legs_total')}",
                "candidate": f"{cand['roundtrip_legs_reached']}/{cand['roundtrip_legs_total']}",
                "target": "all reached",
                "passed": cand["roundtrip_legs_reached"] == cand["roundtrip_legs_total"],
            }
        )
        checks.append(
            {
                "gate": "roundtrip_zero_damage",
                "baseline": base.get("roundtrip_max_damage"),
                "candidate": cand.get("roundtrip_max_damage", 0),
                "target": "== 0",
                "passed": (cand.get("roundtrip_max_damage") or 0) == 0,
            }
        )

    golden_comparison: dict[str, Any] | None = None
    if golden_baseline_path and golden_baseline_path.is_file() and golden_candidate_path and golden_candidate_path.is_file():
        gb = _extract_corridor_metrics(json.loads(golden_baseline_path.read_text(encoding="utf-8")))
        gc = _extract_corridor_metrics(json.loads(golden_candidate_path.read_text(encoding="utf-8")))
        golden_ratio = (gc["perf_summary_fps"] / gb["perf_summary_fps"]) if (gb["perf_summary_fps"] and gc["perf_summary_fps"]) else None
        golden_pass = bool(
            golden_ratio is not None
            and golden_ratio >= MIN_FPS_RETENTION_RATIO
            and (gc["vram_peak_mib"] or 0.0) <= MAX_VRAM_MIB
            and (gc["level_error_lines"] or 0) == 0
        )
        checks.append(
            {
                "gate": "golden_sector_v2_fps_retention",
                "baseline": gb["perf_summary_fps"],
                "candidate": gc["perf_summary_fps"],
                "ratio_pct": round(100.0 * golden_ratio, 2) if golden_ratio is not None else None,
                "target": f">= {MIN_FPS_RETENTION_RATIO * 100:.0f}%",
                "passed": golden_pass,
            }
        )
        golden_comparison = {"baseline": gb, "candidate": gc}

    all_passed = all(c["passed"] for c in checks) if checks else False
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "baseline_metrics": base,
        "candidate_metrics": cand,
        "golden_comparison": golden_comparison,
        "checks": checks,
        "all_gates_passed": all_passed,
    }


def _query_surface_z(mcp: BeamNgMcpClient, x: float, y: float, fallback_z: float) -> float:
    raw = mcp.call_tool(
        "run_lua",
        {
            "code": (
                f"local d=castRayStatic(vec3({x},{y},500),vec3(0,0,-1),600); "
                f"return tostring((d and d>0 and d<599.9) and (500-d) or {fallback_z})"
            )
        },
    ).strip()
    try:
        return float(raw)
    except ValueError:
        return fallback_z


def run_zone_visual_and_perf(
    mcp: BeamNgMcpClient,
    *,
    level_id: str,
    zones: list[VisualTestZone],
    screenshot_dir: Path,
    phase: str,
    t0: float,
    spin_stress: bool = True,
    pose_settle_s: float = 0.85,
    artifact_screenshot_dir: Path | None = None,
) -> dict[str, Any]:
    """Capture multi-angle screenshots and per-frame ``dtReal`` stats across all active zones."""
    active_zones = [z for z in zones if level_id in z.level_ids]
    results: dict[str, Any] = {}
    phase_dir = screenshot_dir / phase / level_id
    phase_dir.mkdir(parents=True, exist_ok=True)
    if artifact_screenshot_dir is not None:
        try:
            artifact_screenshot_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"WARN: Skipping artifact_screenshot_dir ({exc})", flush=True)
            artifact_screenshot_dir = None

    with contextlib.suppress(Exception):
        mcp.call_tool("toggle_ui", {"show": False})
        time.sleep(0.3)

    for zone in active_zones:
        poses = build_zone_camera_poses(zone)
        pose_records: list[dict[str, Any]] = []
        telemetry_samples: list[dict[str, Any]] = []

        # Prime stream-in at zone center before recording frame-time histogram.
        z_focus = _query_surface_z(mcp, zone.focus_xy[0], zone.focus_xy[1], zone.z_hint)
        look_at(
            mcp,
            (zone.road_xy[0], zone.road_xy[1], z_focus + 3.0),
            (zone.focus_xy[0], zone.focus_xy[1], z_focus + 2.0),
            fov=62.0,
        )
        time.sleep(1.0)

        _start_frame_dt_recorder(mcp)
        for pose in poses:
            z_cam_gnd = _query_surface_z(mcp, pose.cam_xy[0], pose.cam_xy[1], z_focus)
            z_tgt_gnd = _query_surface_z(mcp, pose.target_xy[0], pose.target_xy[1], z_focus)
            cam_pos = (pose.cam_xy[0], pose.cam_xy[1], z_cam_gnd + pose.cam_z_offset)
            tgt_pos = (pose.target_xy[0], pose.target_xy[1], z_tgt_gnd + pose.target_z_offset)

            look_at(mcp, cam_pos, tgt_pos, fov=pose.fov)
            time.sleep(pose_settle_s)
            telemetry_samples.append(sample_live_telemetry(mcp, t0))

            fname = f"{zone.zone_id}_{pose.pose_id}.png"
            saved = snap_screenshot(
                mcp,
                phase_dir,
                fname,
                f"{level_id} [{phase}] {zone.label} - {pose.pose_id}",
            )
            if saved and artifact_screenshot_dir is not None and pose.kind in ("driver_eye", "facade_closeup", "aerial"):
                with contextlib.suppress(OSError):
                    shutil.copy2(saved, artifact_screenshot_dir / f"{level_id}_{phase}_{fname}")

            pose_records.append(
                {
                    "pose_id": pose.pose_id,
                    "kind": pose.kind,
                    "cam_pos": [round(cam_pos[0], 2), round(cam_pos[1], 2), round(cam_pos[2], 2)],
                    "target_pos": [round(tgt_pos[0], 2), round(tgt_pos[1], 2), round(tgt_pos[2], 2)],
                    "fov": pose.fov,
                    "screenshot": fname if saved else None,
                }
            )

        dt_stats = stop_frame_dt_recorder_with_histogram(mcp)
        spin_result: dict[str, Any] | None = None
        if spin_stress:
            spin_result = run_camera_spin_stress(
                mcp,
                name=f"spin_{zone.zone_id}",
                pos=(zone.road_xy[0], zone.road_xy[1], 16.0),
                t0=t0,
            )

        zone_perf = summarize_samples(telemetry_samples)
        dxgi_vals = [
            float(s["vram_usage"]) / (1024.0 * 1024.0)
            for s in telemetry_samples
            if isinstance(s.get("vram_usage"), (int, float)) and s["vram_usage"] > 0
        ]
        if dxgi_vals:
            zone_perf["dxgi_vram_peak_mib"] = round(max(dxgi_vals), 1)
            zone_perf["dxgi_vram_avg_mib"] = round(statistics.mean(dxgi_vals), 1)

        results[zone.zone_id] = {
            "label": zone.label,
            "category": zone.category,
            "focus_xy": list(zone.focus_xy),
            "road_xy": list(zone.road_xy),
            "poses": pose_records,
            "perf_summary": zone_perf,
            "frame_dt_stats": dt_stats,
            "camera_spin": spin_result,
        }

    with contextlib.suppress(Exception):
        mcp.call_tool("toggle_ui", {"show": True})
    with contextlib.suppress(Exception):
        mcp.call_tool("set_camera", {"name": "chase"})
        time.sleep(0.3)

    return results


def _ensure_safe_output_path(out_path: Path) -> None:
    if out_path.name in PROTECTED_CHECKPOINTS:
        raise ValueError(
            f"Refusing to overwrite protected checkpoint {out_path.name}; specify a different --out path."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 architecture, coverage & D3D12 benchmark QA.")
    parser.add_argument(
        "--mode",
        choices=("offline-audit", "compare", "zones-live", "full"),
        required=True,
        help="QA execution mode",
    )
    parser.add_argument("--level", default="ivanovo_shuya_v2", help="BeamNG level identifier")
    parser.add_argument("--config", type=Path, default=None, help="YAML config path for OSM audit")
    parser.add_argument("--zones-json", type=Path, default=None, help="Optional JSON defining 4 visual test zones")
    parser.add_argument("--with-osm", action="store_true", help="Include OSM PBF footprint census in offline audit")
    parser.add_argument("--phase", choices=("before", "after"), default="after", help="Screenshot phase directory")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    parser.add_argument("--before", type=Path, default=DEFAULT_STABILIZATION_BASELINE, help="Baseline JSON for compare")
    parser.add_argument("--after", type=Path, default=None, help="Candidate JSON for compare")
    parser.add_argument("--golden-before", type=Path, default=DEFAULT_GOLDEN_BASELINE)
    parser.add_argument("--golden-after", type=Path, default=None)
    parser.add_argument("--user-dir", type=Path, default=DEFAULT_USER_DIR)
    parser.add_argument("--beamng-exe", type=Path, default=DEFAULT_BEAMNG_EXE)
    parser.add_argument("--mcp-url", default=DEFAULT_MCP_URL)
    parser.add_argument("--vehicle", default="etk800")
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--no-restart", action="store_true")
    parser.add_argument("--roundtrip", action="store_true", help="Include full round-trip drive in --mode full")
    parser.add_argument("--no-spin", action="store_true", help="Skip 720-deg spin per zone in zones-live")
    parser.add_argument("--load-timeout", type=float, default=240.0)
    parser.add_argument(
        "--screenshot-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "benchmarks" / "screenshots",
    )
    parser.add_argument("--artifact-screenshot-dir", type=Path, default=None)
    parser.add_argument("--skip-budget-check", action="store_true", help="Skip pre-launch DAE batch/triangle check")
    parser.add_argument("--max-batches-per-chunk", type=int, default=24)
    parser.add_argument("--max-total-visual-tris", type=int, default=15_000_000)
    parser.add_argument("--keep-running", action="store_true")
    args = parser.parse_args(argv)

    zones = load_test_zones(args.zones_json)
    cfg_path = args.config
    if cfg_path is None:
        default_cfg = (
            REPO_ROOT / "configs" / ("golden_sector.yaml" if args.level == "ivanovo_golden_sector" else f"{args.level}.yaml")
        )
        if default_cfg.is_file():
            cfg_path = default_cfg

    if args.mode == "compare":
        if args.after is None:
            raise SystemExit("--after is required for --mode compare")
        cmp_report = compare_reports(
            args.before,
            args.after,
            golden_baseline_path=args.golden_before,
            golden_candidate_path=args.golden_after,
        )
        out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / "phase2_comparison.json")
        _ensure_safe_output_path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(cmp_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(cmp_report, indent=2, ensure_ascii=False))
        return 0 if cmp_report["all_gates_passed"] else 2

    build_level_dir = REPO_ROOT / "build" / "levels" / args.level
    installed_level_dir = args.user_dir / "levels" / args.level
    target_dir = build_level_dir if build_level_dir.is_dir() else installed_level_dir
    zip_path = REPO_ROOT / "build" / f"{args.level}.zip"
    if not zip_path.is_file():
        zip_path = args.user_dir / "mods" / f"{args.level}.zip"

    if args.mode == "offline-audit":
        static_budget = inspect_static_budget(args.level, target_dir, zip_path if zip_path.is_file() else None)
        ext_static = inspect_extended_static(target_dir)
        cov = audit_level_coverage(
            args.level,
            target_dir,
            zones,
            config_path=cfg_path,
            with_osm=bool(args.with_osm),
        )
        poses_preview = {
            z.zone_id: [asdict(p) for p in build_zone_camera_poses(z)]
            for z in zones
            if args.level in z.level_ids
        }
        report = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "level_id": args.level,
            "mode": "offline-audit",
            "static_budget": asdict(static_budget),
            "extended_static": ext_static,
            "coverage_audit": cov,
            "camera_poses": poses_preview,
        }
        out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / f"{args.level}_offline_audit.json")
        _ensure_safe_output_path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        anonymized = anonymize_obj(report, args.user_dir, args.beamng_exe)
        out_path.write_text(json.dumps(anonymized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"AUDIT_WRITTEN: {out_path}", flush=True)
        return 0

    # Live modes: zones-live / full
    out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / f"{args.level}_{args.mode}_{args.phase}.json")
    _ensure_safe_output_path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bridge = BeamNgBridgeClient()
    health = bridge.get("/health", timeout=5.0)
    if not health.get("ok"):
        raise RuntimeError("BeamNG Host Bridge is not healthy at http://127.0.0.1:29300")

    audit_dir = target_dir if args.install else (installed_level_dir if installed_level_dir.is_dir() else target_dir)
    static_budget = inspect_static_budget(args.level, audit_dir, zip_path if zip_path.is_file() else None)
    ext_static = inspect_extended_static(audit_dir)
    coverage_audit = audit_level_coverage(
        args.level,
        audit_dir,
        zones,
        config_path=cfg_path,
        with_osm=bool(args.with_osm),
    )
    if not args.skip_budget_check:
        assert_dae_budget(
            coverage_audit,
            max_batches_per_chunk=args.max_batches_per_chunk,
            max_total_visual_tris=args.max_total_visual_tris,
        )
    settings_info = inspect_settings(args.user_dir)
    nv_baseline = query_nvidia_smi()

    t0 = time.perf_counter()
    mcp_url = args.mcp_url
    status = bridge.get("/status", timeout=10.0)
    if args.no_restart and status.get("running") and status.get("mcp_ready") and status.get("current_level") == args.level:
        mcp_url = str(status.get("mcp_url") or mcp_url)
        wall_ready_s = 0.0
    else:
        rst_res = bridge.post(
            "/beamng/restart",
            {
                "level_id": args.level,
                "vehicle": args.vehicle,
                "install": bool(args.install),
                "clear_cache": bool(args.cold or args.install),
                "wait_ready": True,
                "timeout_s": args.load_timeout,
            },
            timeout=args.load_timeout + 45.0,
        )
        start_res = rst_res.get("start") or {}
        wall_ready_s = float(start_res.get("world_ready_s") or start_res.get("wall_ready_s") or 0.0)
        if start_res.get("mcp_url"):
            mcp_url = str(start_res["mcp_url"])

    mcp = BeamNgMcpClient(url=mcp_url, timeout=15.0)
    if not mcp.initialize():
        raise RuntimeError(f"Failed to connect to BeamNG MCP at {mcp_url}")

    time.sleep(2.5)
    with contextlib.suppress(Exception):
        mcp.call_tool("set_ui_state", {"route": "play"})
        time.sleep(0.5)

    vinfo = json.loads(
        mcp.call_tool("run_lua", {"code": "local v=be:getPlayerVehicle(0); return jsonEncode({has=v~=nil, jbeam=v and v.JBeam or nil})"})
    )
    if not vinfo.get("has") or vinfo.get("jbeam") != args.vehicle:
        with contextlib.suppress(Exception):
            mcp.call_tool("spawn", {"model": args.vehicle})
            time.sleep(2.5)

    limit_reason = None
    with contextlib.suppress(Exception):
        limit_reason = mcp.call_tool("get_fps_limit_reason")

    scene_info = probe_scene_lua(mcp)
    zfighting_audit = probe_zfighting_and_materials(mcp)
    plan_mode = "regression" if args.level == "ivanovo_golden_sector" else "p2"
    plan = discover_p152_waypoints(mcp, plan_mode, scene_info)
    surface_probes = probe_surface_and_double_collision(mcp, plan["probe_points"])
    navgraph_probes = probe_navgraph_points(mcp, plan["navgraph_anchors"])
    end_to_end_path = probe_end_to_end_nav_path(mcp, plan["navgraph_anchors"])

    arch_zones = run_zone_visual_and_perf(
        mcp,
        level_id=args.level,
        zones=zones,
        screenshot_dir=args.screenshot_dir,
        phase=args.phase,
        t0=t0,
        spin_stress=not args.no_spin,
        artifact_screenshot_dir=args.artifact_screenshot_dir,
    )

    stabilization_data: dict[str, Any] | None = None
    drive_legs: list[dict[str, Any]] = []
    if args.mode == "full":
        stabilization_data = run_stabilization_suite(
            mcp,
            level_id=args.level,
            t0=t0,
            run_roundtrip=bool(args.roundtrip),
        )
        drive_legs = stabilization_data.get("continuous_roundtrip_legs") or []

    if not args.keep_running:
        with contextlib.suppress(Exception):
            bridge.post("/beamng/stop", timeout=20.0)
        time.sleep(1.0)

    log_summary = classify_beamng_log(args.user_dir / "beamng.log", args.user_dir, args.beamng_exe)
    raw_report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "level_id": args.level,
        "mode": args.mode,
        "phase": args.phase,
        "vehicle": args.vehicle,
        "cold_cache": bool(args.cold or args.install),
        "wall_load_to_ready_s": wall_ready_s,
        "fps_limit_reason": limit_reason,
        "settings": settings_info,
        "nvidia_smi_baseline": nv_baseline,
        "static_budget": asdict(static_budget),
        "extended_static": ext_static,
        "coverage_audit": coverage_audit,
        "scene_probe": scene_info,
        "zfighting_and_materials": zfighting_audit,
        "surface_collision_probes": surface_probes,
        "navgraph_probes": navgraph_probes,
        "end_to_end_nav_path": end_to_end_path,
        "arch_zones": arch_zones,
        "drive_legs": drive_legs,
        "stabilization": stabilization_data,
        "log_metrics": log_summary,
    }

    anonymized = anonymize_obj(raw_report, args.user_dir, args.beamng_exe)
    out_path.write_text(json.dumps(anonymized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"REPORT_WRITTEN: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
