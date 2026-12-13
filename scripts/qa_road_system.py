"""Road System V1 P8/P9 Offline & Live D3D12 QA Harness and IR Visualizer.

Provides:
1. Pinpointed 6 representative P9 reference polygons inside ``ivanovo_shuya_v2``
   with real world coordinates, bounding boxes, and OSM IDs.
2. Offline static & road-system budget audit (``--dry-run`` / ``--mode offline-audit``):
   validates DecalRoad / marking / bridge spline flags (``a9f0b34``), ``TSStatic``
   road-prop counts, material counts, and per-polygon spatial density.
3. SVG + JSON IR / scene visualizer (``--inspect-ir``): consumes ``RoadNetworkIR``
   when ``ivanovo2beam.roads.semantics`` is available, or falls back cleanly to
   ``extract_roads`` + ``OsmData`` + built ``items.level.json``.
4. Live D3D12 runner (``--mode live`` / ``--mode all`` / ``--mode polygons-live``)
   via Host Bridge (``127.0.0.1:29300``) + BeamNG MCP, plus budget comparison
   against ``docs/benchmarks/arch_v1_after.json`` (85% FPS retention,
   <= 8,192 MiB VRAM, 0 post-warmup/spin hitches > 33.33 ms, 0 level /
   DecalRoad batch errors).

Never modifies protected baseline files:
``stabilization_after.json``, ``stabilization_before.json``,
``golden_sector_v2_regression.json``, ``arch_v1_after.json``,
or ``arch_v1_comparison.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import html
import json
import math
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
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
from qa_arch_benchmark import (  # noqa: E402
    MAX_SPIN_HITCHES_GT_33MS,
    MAX_VRAM_MIB,
    MIN_FPS_RETENTION_RATIO,
    CameraPose,
    VisualTestZone,
    _extract_corridor_metrics,
    _query_surface_z,
    audit_level_coverage,
    stop_frame_dt_recorder_with_histogram,
)
from qa_scaling_experiment import (  # noqa: E402
    _start_frame_dt_recorder,
    anonymize_obj,
    classify_beamng_log,
    discover_p152_waypoints,
    inspect_extended_static,
    look_at,
    probe_end_to_end_nav_path,
    probe_navgraph_points,
    probe_scene_lua,
    probe_surface_and_double_collision,
    probe_zfighting_and_materials,
    run_camera_spin_stress,
    run_drive_leg,
    run_stabilization_suite,
    sample_live_telemetry,
    snap_screenshot,
    summarize_samples,
)

PROTECTED_BASELINES = frozenset(
    {
        "stabilization_after.json",
        "stabilization_before.json",
        "golden_sector_v2_regression.json",
        "arch_v1_after.json",
        "arch_v1_comparison.json",
    }
)

DEFAULT_ARCH_V1_BASELINE = REPO_ROOT / "docs" / "benchmarks" / "arch_v1_after.json"
DEFAULT_STABILIZATION_BASELINE = REPO_ROOT / "docs" / "benchmarks" / "stabilization_after.json"


@dataclass(slots=True)
class P9Polygon:
    """Reference QA polygon inside ``ivanovo_shuya_v2`` for Road System V1."""

    polygon_id: str
    label: str
    category: str
    level_ids: list[str]
    bounds_xy: tuple[float, float, float, float]
    focus_xy: tuple[float, float]
    road_xy: tuple[float, float]
    heading_deg: float = 0.0
    z_hint: float = 115.0
    osm_way_ids: list[int] = field(default_factory=list)
    osm_node_ids: list[int] = field(default_factory=list)
    osm_relation_ids: list[int] = field(default_factory=list)
    features_expected: list[str] = field(default_factory=list)
    notes: str = ""
    sign_cam_xy: tuple[float, float] | None = None
    sign_target_xy: tuple[float, float] | None = None
    sidewalk_cam_xy: tuple[float, float] | None = None
    sidewalk_target_xy: tuple[float, float] | None = None
    extra_poses: list[dict[str, Any]] = field(default_factory=list)

    @property
    def center_xy(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bounds_xy
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    @property
    def span_xy(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bounds_xy
        return (x1 - x0, y1 - y0)

    def contains_xy(self, x: float, y: float, pad_m: float = 0.0) -> bool:
        x0, y0, x1, y1 = self.bounds_xy
        return (x0 - pad_m) <= x <= (x1 + pad_m) and (y0 - pad_m) <= y <= (y1 + pad_m)


#: 6 representative P9 reference polygons inside ``ivanovo_shuya_v2``.
DEFAULT_P9_POLYGONS: list[P9Polygon] = [
    P9Polygon(
        polygon_id="p9_golden_sector",
        label="P9-1: Kokhma SE / Р152 Bridge & Private Sector",
        category="bridge_highway_private",
        level_ids=["ivanovo_golden_sector", "ivanovo_shuya_v2"],
        bounds_xy=(7750.0, -8600.0, 9000.0, -8050.0),
        focus_xy=(8348.0, -8464.4),
        road_xy=(7944.0, -8306.0),
        heading_deg=339.0,
        z_hint=109.0,
        osm_way_ids=[274102985, 274670196, 183586213, 274670200, 118651329],
        osm_node_ids=[2807290288, 2791266352],
        features_expected=["bridge_markings", "priority_junction", "private_sector_access", "crosswalk"],
        notes="Uvod bridge way274102985, Kokhma SE junction (8348, -8464.4), private sector (8745.7, -8373.0).",
        sign_cam_xy=(7982.68, -8309.67),
        sign_target_xy=(7997.63, -8318.68),
        sidewalk_cam_xy=(8350.0, -8472.0),
        sidewalk_target_xy=(8320.0, -8452.0),
        extra_poses=[
            {
                "pose_id": "bridge_seam",
                "kind": "bridge_seam",
                "cam_xy": (7986.0, -8311.5),
                "cam_z_offset": 2.6,
                "target_xy": (7944.0, -8306.5),
                "target_z_offset": 0.8,
                "fov": 60.0,
            }
        ],
    ),
    P9Polygon(
        polygon_id="p9_r152_highway",
        label="P9-2: Р152 (24К-260) Overtaking, Ramps & Directional Signs",
        category="highway_overtaking_ramps",
        level_ids=["ivanovo_shuya_v2"],
        bounds_xy=(11500.0, -11050.0, 12450.0, -10150.0),
        focus_xy=(12242.0, -10794.0),
        road_xy=(11908.4, -10539.1),
        heading_deg=321.0,
        z_hint=115.0,
        osm_way_ids=[
            98706825,
            1247305286,
            1247305287,
            1247305288,
            206480267,
            206480270,
            206480278,
            206480272,
            206480275,
            206480266,
            206480268,
            206480273,
            206480274,
            206480277,
            206480280,
        ],
        osm_node_ids=[12757724629, 8583373996, 7510651795, 2164879707, 11595172267],
        features_expected=["overtaking_lane_split", "twin_bridges", "interchange_ramps", "directional_signs"],
        notes="Dual-carriageway 24K-260 1<->2 lane splits, twin bridges, interchange loops, maxspeed=70 sign.",
        sign_cam_xy=(11883.0, -10514.0),
        sign_target_xy=(11892.81, -10531.3),
        extra_poses=[
            {
                "pose_id": "bridge_seam",
                "kind": "bridge_seam",
                "cam_xy": (12182.0, -10751.0),
                "cam_z_offset": 3.2,
                "target_xy": (12224.0, -10782.0),
                "target_z_offset": 0.8,
                "fov": 60.0,
            },
            {
                "pose_id": "bridge_seam_oblique",
                "kind": "bridge_seam",
                "cam_xy": (12232.0, -10744.0),
                "cam_z_offset": 7.5,
                "target_xy": (12210.0, -10772.0),
                "target_z_offset": 1.0,
                "fov": 58.0,
            },
        ],
    ),
    P9Polygon(
        polygon_id="p9_ivanovo_junction",
        label="P9-3: Ivanovo Multi-Lane Signalized Urban Intersection",
        category="multilane_signalized_junction",
        level_ids=["ivanovo_shuya_v2"],
        bounds_xy=(790.0, 440.0, 1290.0, 940.0),
        focus_xy=(1041.3, 696.6),
        road_xy=(1053.3, 696.8),
        heading_deg=264.0,
        z_hint=120.0,
        osm_way_ids=[
            488311966,
            1218718488,
            477935830,
            477935831,
            1217995058,
            110404661,
            113155523,
            488311965,
            488311973,
            266287498,
        ],
        osm_node_ids=[506236214, 4806272275, 4724791984, 5369890919, 11271708194, 1157456847, 6561819730],
        osm_relation_ids=[18236969, 18236972, 16552187, 16552188, 16552189, 16552190, 16552191],
        features_expected=["turn_lanes", "asymmetric_lanes", "traffic_signals", "signalized_crosswalks", "restrictions"],
        notes="Sheremetevsky Pr / 8 Marta / Naberezhnaya: 5-lane + 3+2 asymmetric approaches, Sokovsky bridge.",
        sign_cam_xy=(1035.5, 746.0),
        sign_target_xy=(1028.8, 724.0),
        sidewalk_cam_xy=(1029.5, 742.0),
        sidewalk_target_xy=(1042.0, 702.0),
    ),
    P9Polygon(
        polygon_id="p9_kokhma_transition",
        label="P9-4: Kokhma Urban-to-Rural Threshold (5.23.1 / 5.24.1)",
        category="settlement_speed_transition",
        level_ids=["ivanovo_shuya_v2"],
        bounds_xy=(8750.0, -9150.0, 9400.0, -8600.0),
        focus_xy=(9018.4, -8847.1),
        road_xy=(8850.3, -8752.1),
        heading_deg=331.0,
        z_hint=112.0,
        osm_way_ids=[183586213, 1433152669, 1433223710, 1433152677, 1433152674, 1433152673, 438283442],
        osm_node_ids=[
            12757724624,
            12757724625,
            12757724626,
            12757724627,
            12757724628,
            13172605233,
            13172605234,
            13172605235,
        ],
        features_expected=["city_limit_5_23_5_24", "speed_transition_50_70_90", "signalized_crosswalk", "bus_stops"],
        notes="Kokhma/Bogdanikha 5.23.1/5.24.1 threshold, bus bay platforms, 50->70->RU:rural transition.",
        sign_cam_xy=(8897.92, -8783.95),
        sign_target_xy=(8888.32, -8769.5),
        sidewalk_cam_xy=(9005.0, -8830.0),
        sidewalk_target_xy=(9038.0, -8856.0),
    ),
    P9Polygon(
        polygon_id="p9_shuya_historic",
        label="P9-5: Shuya Historic Low-Rise & Narrow Oneway Fabric",
        category="historic_narrow_oneway",
        level_ids=["ivanovo_shuya_v2"],
        bounds_xy=(24400.0, -16550.0, 25050.0, -16000.0),
        focus_xy=(24811.84, -16258.66),
        road_xy=(24790.55, -16243.19),
        heading_deg=281.9,
        z_hint=106.8,
        osm_way_ids=[
            152417934,
            152417935,
            152417936,
            26995615,
            53793467,
            99184763,
            114445038,
            55677092,
            55350642,
            186039864,
        ],
        osm_node_ids=[12625229540, 12636191003, 1967360930, 5546574616, 7692930108, 1296198065],
        features_expected=["oneway_grid", "narrow_urban_streets", "crosswalks", "bus_stops"],
        notes="Shuya Lenin Sq / Gostiny Dvor historic low-rise, narrow one-way streets & pedestrian crossings.",
        sign_cam_xy=(25022.61, -16168.55),
        sign_target_xy=(25000.51, -16167.43),
        sidewalk_cam_xy=(24798.0, -16248.0),
        sidewalk_target_xy=(24816.0, -16262.0),
    ),
    P9Polygon(
        polygon_id="p9_complex_split_roundabout",
        label="P9-6: Complex One-Way Split Interchange (way55544193 / 24К-172)",
        category="complex_oneway_split",
        level_ids=["ivanovo_shuya_v2"],
        bounds_xy=(18000.0, -14560.0, 18420.0, -14220.0),
        focus_xy=(18170.75, -14331.42),
        road_xy=(18187.78, -14342.24),
        heading_deg=214.0,
        z_hint=124.0,
        osm_way_ids=[
            55544193,
            105513736,
            1247305283,
            49922863,
            49922862,
            54678807,
            55544190,
            55544192,
            55602060,
            214801540,
        ],
        osm_node_ids=[698074201, 698074200, 295895151, 295895134, 698074193, 698074194],
        osm_relation_ids=[3153758, 3153759],
        features_expected=["oneway_1lane_width", "gore_clearance", "guardrail_clearance", "only_straight_on_restriction"],
        notes="P0 way55544193 / way1247305283 1-lane one-way split from way105513736 into 24K-172.",
        sign_cam_xy=(18225.54, -14375.02),
        sign_target_xy=(18217.65, -14359.7),
        extra_poses=[
            {
                "pose_id": "way55544193_split",
                "kind": "split_closeup",
                "cam_xy": (18206.0, -14356.0),
                "cam_z_offset": 3.2,
                "target_xy": (18166.0, -14338.0),
                "target_z_offset": 0.8,
                "fov": 62.0,
            }
        ],
    ),
]


def ensure_safe_output_path(out_path: Path) -> None:
    """Guard protected baseline checkpoints from accidental overwrite."""
    if out_path.name in PROTECTED_BASELINES:
        raise ValueError(
            f"Refusing to overwrite protected baseline {out_path.name}; specify a different --out path."
        )


def _opt_xy(val: Any) -> tuple[float, float] | None:
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        return (float(val[0]), float(val[1]))
    return None


def load_p9_polygons(polygons_json: Path | None) -> list[P9Polygon]:
    """Load P9 polygon specs from JSON or return ``DEFAULT_P9_POLYGONS``."""
    if polygons_json is None:
        return list(DEFAULT_P9_POLYGONS)
    payload = json.loads(polygons_json.read_text(encoding="utf-8"))
    raw_list = payload.get("polygons", payload) if isinstance(payload, dict) else payload
    out: list[P9Polygon] = []
    for item in raw_list:
        bounds = tuple(float(v) for v in item["bounds_xy"])
        if len(bounds) != 4:
            raise ValueError(f"Polygon {item.get('polygon_id')} bounds_xy must have 4 numbers")
        out.append(
            P9Polygon(
                polygon_id=str(item["polygon_id"]),
                label=str(item.get("label", item["polygon_id"])),
                category=str(item.get("category", "general")),
                level_ids=list(item.get("level_ids") or ["ivanovo_shuya_v2"]),
                bounds_xy=(bounds[0], bounds[1], bounds[2], bounds[3]),
                focus_xy=(float(item["focus_xy"][0]), float(item["focus_xy"][1])),
                road_xy=(float(item["road_xy"][0]), float(item["road_xy"][1])),
                heading_deg=float(item.get("heading_deg", 0.0)),
                z_hint=float(item.get("z_hint", 115.0)),
                osm_way_ids=[int(x) for x in item.get("osm_way_ids", ())],
                osm_node_ids=[int(x) for x in item.get("osm_node_ids", ())],
                osm_relation_ids=[int(x) for x in item.get("osm_relation_ids", ())],
                features_expected=[str(x) for x in item.get("features_expected", ())],
                notes=str(item.get("notes", "")),
                sign_cam_xy=_opt_xy(item.get("sign_cam_xy")),
                sign_target_xy=_opt_xy(item.get("sign_target_xy")),
                sidewalk_cam_xy=_opt_xy(item.get("sidewalk_cam_xy")),
                sidewalk_target_xy=_opt_xy(item.get("sidewalk_target_xy")),
                extra_poses=[dict(ep) for ep in item.get("extra_poses", ()) if isinstance(ep, dict)],
            )
        )
    return out


def build_p9_camera_poses(
    poly: P9Polygon,
    *,
    level_items: list[tuple[str, dict[str, Any]]] | None = None,
    include_multi_heading: bool = False,
) -> list[CameraPose]:
    """Build deterministic verification camera poses for one P9 polygon.

    Includes:
    - ``driver_eye_fwd`` / ``driver_eye_rev`` along the polygon carriageway
    - ``sign_closeup`` aiming head-on at nearby P4/P5 GOST/Cyrillic signage
    - ``sidewalk`` framing urban curb/sidewalk/courtyard dressing
    - ``aerial_oblique`` overview
    - Any polygon-specific ``extra_poses`` (e.g. R152 ``bridge_seam``,
      ``way55544193_split``).
    """
    rad = math.radians(poly.heading_deg)
    fwd_x, fwd_y = math.cos(rad), math.sin(rad)
    right_x, right_y = math.sin(rad), -math.cos(rad)

    rx, ry = poly.road_xy
    fx, fy = poly.focus_xy
    dx_rf, dy_rf = fx - rx, fy - ry
    dist_rf = math.hypot(dx_rf, dy_rf)
    to_focus = (dx_rf / dist_rf, dy_rf / dist_rf) if dist_rf > 1.0 else (right_x, right_y)

    # Resolve sign_closeup target (explicit curated anchor -> unchunked sign TSStatic -> fallback)
    sign_tgt = poly.sign_target_xy
    sign_cam = poly.sign_cam_xy
    if sign_tgt is None and level_items:
        best_dist = 1e9
        for group, obj in level_items:
            if obj.get("class") != "TSStatic":
                continue
            if group not in ("road_props", "signage", "props"):
                continue
            if _classify_road_prop(obj, group=group) != "sign":
                continue
            pos = obj.get("position") or []
            if len(pos) < 2:
                continue
            sx, sy = float(pos[0]), float(pos[1])
            if not poly.contains_xy(sx, sy):
                continue
            d = math.hypot(sx - rx, sy - ry)
            if d < best_dist:
                best_dist = d
                sign_tgt = (sx, sy)
    if sign_tgt is None:
        sign_tgt = (rx + fwd_x * 18.0 + right_x * 4.5, ry + fwd_y * 18.0 + right_y * 4.5)
    if sign_cam is None:
        sign_cam = (sign_tgt[0] - fwd_x * 16.0 - right_x * 2.5, sign_tgt[1] - fwd_y * 16.0 - right_y * 2.5)
    sign_hdg = math.degrees(math.atan2(sign_tgt[1] - sign_cam[1], sign_tgt[0] - sign_cam[0])) % 360.0

    # Resolve sidewalk pose (explicit curated anchor -> lateral offset looking along curb & courtyard)
    sw_cam = poly.sidewalk_cam_xy or (
        rx + to_focus[0] * 6.0 - fwd_x * 10.0,
        ry + to_focus[1] * 6.0 - fwd_y * 10.0,
    )
    sw_tgt = poly.sidewalk_target_xy or (
        sw_cam[0] + fwd_x * 24.0 + to_focus[0] * 8.0,
        sw_cam[1] + fwd_y * 24.0 + to_focus[1] * 8.0,
    )
    sw_hdg = math.degrees(math.atan2(sw_tgt[1] - sw_cam[1], sw_tgt[0] - sw_cam[0])) % 360.0

    poses = [
        CameraPose(
            pose_id="driver_eye_fwd",
            kind="driver_eye",
            cam_xy=(rx, ry),
            cam_z_offset=1.35,
            target_xy=(rx + fwd_x * 45.0, ry + fwd_y * 45.0),
            target_z_offset=1.45,
            fov=62.0,
            heading_deg=poly.heading_deg % 360.0,
        ),
        CameraPose(
            pose_id="driver_eye_rev",
            kind="driver_eye",
            cam_xy=(rx + fwd_x * 20.0, ry + fwd_y * 20.0),
            cam_z_offset=1.35,
            target_xy=(rx - fwd_x * 35.0, ry - fwd_y * 35.0),
            target_z_offset=1.45,
            fov=62.0,
            heading_deg=(poly.heading_deg + 180.0) % 360.0,
        ),
        CameraPose(
            pose_id="sign_closeup",
            kind="sign_closeup",
            cam_xy=sign_cam,
            cam_z_offset=1.55,
            target_xy=sign_tgt,
            target_z_offset=2.1,
            fov=48.0,
            heading_deg=sign_hdg,
        ),
        CameraPose(
            pose_id="sidewalk",
            kind="sidewalk",
            cam_xy=sw_cam,
            cam_z_offset=1.65,
            target_xy=sw_tgt,
            target_z_offset=0.9,
            fov=64.0,
            heading_deg=sw_hdg,
        ),
        CameraPose(
            pose_id="aerial_oblique",
            kind="aerial",
            cam_xy=(fx - to_focus[0] * 120.0, fy - to_focus[1] * 120.0),
            cam_z_offset=80.0,
            target_xy=(fx, fy),
            target_z_offset=2.0,
            fov=62.0,
            heading_deg=math.degrees(math.atan2(to_focus[1], to_focus[0])) % 360.0,
        ),
    ]

    for ep in poly.extra_poses:
        ep_cam = _opt_xy(ep.get("cam_xy"))
        ep_tgt = _opt_xy(ep.get("target_xy"))
        if ep_cam is None or ep_tgt is None:
            continue
        ep_hdg = math.degrees(math.atan2(ep_tgt[1] - ep_cam[1], ep_tgt[0] - ep_cam[0])) % 360.0
        poses.append(
            CameraPose(
                pose_id=str(ep["pose_id"]),
                kind=str(ep.get("kind", "targeted")),
                cam_xy=ep_cam,
                cam_z_offset=float(ep.get("cam_z_offset", 2.5)),
                target_xy=ep_tgt,
                target_z_offset=float(ep.get("target_z_offset", 0.9)),
                fov=float(ep.get("fov", 60.0)),
                heading_deg=ep_hdg,
            )
        )

    if include_multi_heading:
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


def _resolve_git_commit() -> str:
    """Return current short git HEAD SHA or ``'unknown'``."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def _resolve_level_seed(config_path: Path | None, level_dir: Path | None) -> Any:
    """Extract deterministic build seed from config YAML or level ``attribution.json``."""
    if config_path is not None and config_path.is_file():
        with contextlib.suppress(Exception):
            import yaml

            raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            if isinstance(raw, dict):
                for key in ("seed", "random_seed"):
                    if key in raw:
                        return raw[key]
                for sec in ("buildings", "vegetation", "roads"):
                    sub = raw.get(sec)
                    if isinstance(sub, dict) and "seed" in sub:
                        return sub["seed"]
    if level_dir is not None and (level_dir / "attribution.json").is_file():
        with contextlib.suppress(Exception):
            attr = json.loads((level_dir / "attribution.json").read_text(encoding="utf-8"))
            if isinstance(attr, dict) and "seed" in attr:
                return attr["seed"]
    return "deterministic_default"


def build_shot_metadata(
    *,
    pose_id: str,
    kind: str,
    cam_pos: tuple[float, float, float],
    target_pos: tuple[float, float, float],
    heading_deg: float,
    fov: float,
    height_m: float,
    time_of_day: float,
    level_id: str,
    commit: str,
    seed: Any,
    screenshot: str | None,
) -> dict[str, Any]:
    """Build standardized per-shot metadata required by §12 visual proof."""
    coords = [round(float(cam_pos[0]), 2), round(float(cam_pos[1]), 2), round(float(cam_pos[2]), 2)]
    tgt = [round(float(target_pos[0]), 2), round(float(target_pos[1]), 2), round(float(target_pos[2]), 2)]
    return {
        "pose_id": pose_id,
        "kind": kind,
        "coords": coords,
        "cam_pos": coords,
        "target_pos": tgt,
        "heading_deg": round(float(heading_deg) % 360.0, 2),
        "fov": round(float(fov), 2),
        "height_m": round(float(height_m), 3),
        "time_of_day": round(float(time_of_day), 3),
        "level_id": level_id,
        "commit": commit,
        "seed": seed,
        "screenshot": screenshot,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


def set_beamng_time_of_day(mcp: BeamNgMcpClient, time_val: float, *, play: bool = False) -> dict[str, Any]:
    """Set BeamNG environment ``time_of_day`` via ``core_environment.setTimeOfDay``."""
    lua = f"""
    local ok, err = pcall(function()
        if core_environment and core_environment.setTimeOfDay then
            core_environment.setTimeOfDay({{time = {float(time_val):.4f}, play = {str(bool(play)).lower()}}})
        end
    end)
    local cur = nil
    pcall(function()
        if core_environment and core_environment.getTimeOfDay then
            local tod = core_environment.getTimeOfDay()
            if type(tod) == "table" then cur = tod.time else cur = tod end
        end
    end)
    return jsonEncode({{ok = ok, requested = {float(time_val):.4f}, actual = cur, err = err}})
    """
    try:
        raw = mcp.call_tool("run_lua", {"code": lua})
        parsed = json.loads(raw) if raw else {}
        return parsed if isinstance(parsed, dict) else {"ok": True, "requested": float(time_val)}
    except Exception as exc:
        return {"ok": False, "requested": float(time_val), "error": str(exc)}


def run_p9_zone_visual_and_perf(
    mcp: BeamNgMcpClient,
    *,
    level_id: str,
    polygons: list[P9Polygon],
    screenshot_dir: Path,
    phase: str,
    t0: float,
    spin_stress: bool = True,
    warmup_s: float = 2.5,
    pose_settle_s: float = 0.85,
    level_items: list[tuple[str, dict[str, Any]]] | None = None,
    include_multi_heading: bool = False,
    time_of_day: float = 0.24,
    commit: str | None = None,
    seed: Any = None,
) -> dict[str, Any]:
    """Capture targeted P9 screenshots and post-warmup ``dtReal`` stats per polygon.

    After each multi-kilometre camera teleport into a P9 polygon, runs a
    ``warmup_s`` (~2.5 s) settling window and flushes initial post-teleport
    streaming frames before starting the post-warmup ``frame_dt_stats`` recorder.
    """
    active_polys = [p for p in polygons if level_id in p.level_ids]
    results: dict[str, Any] = {}
    phase_dir = screenshot_dir / phase / level_id
    phase_dir.mkdir(parents=True, exist_ok=True)
    eff_commit = commit or _resolve_git_commit()

    with contextlib.suppress(Exception):
        mcp.call_tool("toggle_ui", {"show": False})
        time.sleep(0.3)

    for zone_idx, poly in enumerate(active_polys):
        poses = build_p9_camera_poses(
            poly,
            level_items=level_items,
            include_multi_heading=include_multi_heading,
        )
        pose_records: list[dict[str, Any]] = []
        telemetry_samples: list[dict[str, Any]] = []

        # Teleport to polygon and settle streaming before measuring post-warmup dtReal.
        z_road = _query_surface_z(mcp, poly.road_xy[0], poly.road_xy[1], poly.z_hint)
        z_focus = _query_surface_z(mcp, poly.focus_xy[0], poly.focus_xy[1], poly.z_hint)
        effective_warmup = max(float(warmup_s), 5.0) if zone_idx == 0 else max(0.0, float(warmup_s))
        _start_frame_dt_recorder(mcp)
        look_at(
            mcp,
            (poly.road_xy[0], poly.road_xy[1], z_road + 4.0),
            (poly.focus_xy[0], poly.focus_xy[1], z_focus + 2.0),
            fov=62.0,
        )
        if math.hypot(poly.focus_xy[0] - poly.road_xy[0], poly.focus_xy[1] - poly.road_xy[1]) > 150.0 and effective_warmup > 0.2:
            half_w = 0.5 * effective_warmup
            time.sleep(half_w)
            look_at(
                mcp,
                (poly.focus_xy[0], poly.focus_xy[1], z_focus + 8.0),
                (poly.road_xy[0], poly.road_xy[1], z_road + 2.0),
                fov=62.0,
            )
            time.sleep(effective_warmup - half_w)
        elif effective_warmup > 0.0:
            time.sleep(effective_warmup)
        # Flush initial post-teleport frames and keep warmup stats separately for transparency.
        warmup_dt_stats = stop_frame_dt_recorder_with_histogram(mcp)
        if warmup_dt_stats.get("hitches_gt_33ms", 0) > 0:
            time.sleep(2.5)

        # Measure steady-state post-warmup frame_dt on primary driver view BEFORE
        # taking PNG screenshots so disk readback/compression never pollutes dtReal.
        if poses:
            p0 = poses[0]
            p0_cam_gnd = _query_surface_z(mcp, p0.cam_xy[0], p0.cam_xy[1], z_focus)
            p0_tgt_gnd = _query_surface_z(mcp, p0.target_xy[0], p0.target_xy[1], z_focus)
            look_at(
                mcp,
                (p0.cam_xy[0], p0.cam_xy[1], p0_cam_gnd + p0.cam_z_offset),
                (p0.target_xy[0], p0.target_xy[1], p0_tgt_gnd + p0.target_z_offset),
                fov=p0.fov,
            )
            time.sleep(max(0.4, float(pose_settle_s)))
        _start_frame_dt_recorder(mcp)
        time.sleep(2.5)
        dt_stats = stop_frame_dt_recorder_with_histogram(mcp)

        for pose in poses:
            z_cam_gnd = _query_surface_z(mcp, pose.cam_xy[0], pose.cam_xy[1], z_focus)
            z_tgt_gnd = _query_surface_z(mcp, pose.target_xy[0], pose.target_xy[1], z_focus)
            cam_pos = (pose.cam_xy[0], pose.cam_xy[1], z_cam_gnd + pose.cam_z_offset)
            tgt_pos = (pose.target_xy[0], pose.target_xy[1], z_tgt_gnd + pose.target_z_offset)

            look_at(mcp, cam_pos, tgt_pos, fov=pose.fov)
            time.sleep(pose_settle_s)
            telemetry_samples.append(sample_live_telemetry(mcp, t0))

            fname = f"{poly.polygon_id}_{pose.pose_id}.png"
            saved = snap_screenshot(
                mcp,
                phase_dir,
                fname,
                f"{level_id} [{phase}] {poly.label} - {pose.pose_id}",
            )
            pose_records.append(
                build_shot_metadata(
                    pose_id=pose.pose_id,
                    kind=pose.kind,
                    cam_pos=cam_pos,
                    target_pos=tgt_pos,
                    heading_deg=pose.heading_deg,
                    fov=pose.fov,
                    height_m=pose.cam_z_offset,
                    time_of_day=time_of_day,
                    level_id=level_id,
                    commit=eff_commit,
                    seed=seed,
                    screenshot=fname if saved else None,
                )
            )
        spin_result: dict[str, Any] | None = None
        if spin_stress:
            spin_result = run_camera_spin_stress(
                mcp,
                name=f"spin_{poly.polygon_id}",
                pos=(poly.road_xy[0], poly.road_xy[1], 16.0),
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

        results[poly.polygon_id] = {
            "label": poly.label,
            "category": poly.category,
            "focus_xy": list(poly.focus_xy),
            "road_xy": list(poly.road_xy),
            "warmup_s": round(float(warmup_s), 2),
            "effective_warmup_s": round(effective_warmup, 2),
            "post_warmup_settled": True,
            "warmup_frame_dt_stats": warmup_dt_stats,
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


def inspect_asphalt_edge_groundmodels(level_dir: Path | None) -> dict[str, Any]:
    """Inspect ``groundType`` / ``groundmodelName`` on road & edge/urban materials."""
    out: dict[str, Any] = {"road_materials": {}, "urban_materials": {}}
    if level_dir is None or not level_dir.is_dir():
        return out
    candidates = [
        ("road_materials", level_dir / "art" / "road" / "main.materials.json"),
        ("urban_materials", level_dir / "art" / "shapes" / "urban" / "main.materials.json"),
    ]
    for bucket, mf in candidates:
        if not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict):
            for mname, mdef in sorted(data.items()):
                if not isinstance(mdef, dict):
                    continue
                gm = mdef.get("groundType") or mdef.get("groundmodelName")
                if gm or "edge" in mname or "asphalt" in mname or "sidewalk" in mname or "curb" in mname:
                    out[bucket][mname] = {
                        "groundType": gm,
                        "annotation": mdef.get("annotation"),
                        "translucent": mdef.get("translucent"),
                    }
    return out


def probe_asphalt_edge_groundmodels(
    mcp: BeamNgMcpClient,
    polygons: list[P9Polygon],
    *,
    level_dir: Path | None = None,
    shoulder_offset_m: float = 4.0,
) -> dict[str, Any]:
    """Quick live surface & groundmodel probe across P9 road centerlines and asphalt edges."""
    pts: list[tuple[str, str, float, float]] = []
    for poly in polygons:
        rad = math.radians(poly.heading_deg)
        right_x, right_y = math.sin(rad), -math.cos(rad)
        rx, ry = poly.road_xy
        pts.append((poly.polygon_id, "center", rx, ry))
        pts.append((poly.polygon_id, "edge_left", rx - right_x * shoulder_offset_m, ry - right_y * shoulder_offset_m))
        pts.append((poly.polygon_id, "edge_right", rx + right_x * shoulder_offset_m, ry + right_y * shoulder_offset_m))

    pts_lua = ", ".join(
        f'{{poly="{pid}", role="{role}", x={x:.3f}, y={y:.3f}}}'
        for pid, role, x, y in pts
    )
    lua = f"""
    local pts = {{ {pts_lua} }}
    local tb = nil
    pcall(function()
        if core_terrain and core_terrain.getTerrain then
            tb = core_terrain.getTerrain()
        end
        if not tb then
            local tbs = scenetree.findClassObjects("TerrainBlock") or {{}}
            if tbs[1] then tb = scenetree.findObject(tbs[1]) end
        end
    end)
    local out = {{}}
    for _, p in ipairs(pts) do
        local th = core_terrain and core_terrain.getTerrainHeight and core_terrain.getTerrainHeight(vec3(p.x, p.y, 500)) or nil
        local d1 = castRayStatic(vec3(p.x, p.y, 500), vec3(0, 0, -1), 600)
        local z1 = (d1 and d1 > 0 and d1 < 599.9) and (500 - d1) or nil
        local z2 = nil
        local gap = nil
        if z1 ~= nil then
            local d2 = castRayStatic(vec3(p.x, p.y, z1 - 0.05), vec3(0, 0, -1), 100)
            if d2 and d2 > 0 and d2 < 99.9 then
                z2 = (z1 - 0.05) - d2
                gap = z1 - z2
            end
        end
        local tmat = nil
        pcall(function()
            local qz = th or z1 or 0
            if tb and tb.getMaterialName then
                tmat = tb:getMaterialName(vec3(p.x, p.y, qz))
            elseif tb and tb.getTerrainMaterialName then
                tmat = tb:getTerrainMaterialName(vec3(p.x, p.y, qz))
            end
        end)
        table.insert(out, {{
            polygon_id = p.poly,
            role = p.role,
            x = p.x,
            y = p.y,
            terrain_z = th,
            ray1_hit_z = z1,
            ray2_hit_z = z2,
            double_layer_gap_m = gap,
            ray1_minus_terrain_m = (z1 and th) and (z1 - th) or nil,
            terrain_material = tmat
        }})
    end
    return jsonEncode(out)
    """
    rows = json.loads(mcp.call_tool("run_lua", {"code": lua}))
    by_poly: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        for k in ("terrain_z", "ray1_hit_z", "ray2_hit_z", "double_layer_gap_m", "ray1_minus_terrain_m"):
            if isinstance(r.get(k), (int, float)):
                r[k] = round(float(r[k]), 4)
        by_poly.setdefault(r["polygon_id"], {})[r["role"]] = r

    shoulder_steps: list[float] = []
    center_deltas: list[float] = []
    double_hits = 0
    for pid, roles in by_poly.items():
        c = roles.get("center") or {}
        cz = c.get("ray1_hit_z")
        if isinstance(c.get("ray1_minus_terrain_m"), (int, float)):
            center_deltas.append(abs(float(c["ray1_minus_terrain_m"])))
        for erole in ("edge_left", "edge_right"):
            er = roles.get(erole) or {}
            ez = er.get("ray1_hit_z")
            if isinstance(cz, (int, float)) and isinstance(ez, (int, float)):
                step = round(float(ez) - float(cz), 4)
                er["shoulder_step_m"] = step
                shoulder_steps.append(abs(step))
            gap = er.get("double_layer_gap_m")
            if isinstance(gap, (int, float)) and 0.05 <= float(gap) <= 2.0:
                double_hits += 1

    return {
        "shoulder_offset_m": shoulder_offset_m,
        "probed_polygons": len(by_poly),
        "max_center_terrain_delta_m": round(max(center_deltas), 4) if center_deltas else None,
        "max_shoulder_step_m": round(max(shoulder_steps), 4) if shoulder_steps else None,
        "double_collision_edge_hits": double_hits,
        "material_groundtypes": inspect_asphalt_edge_groundmodels(level_dir),
        "probes": rows,
    }


def polygon_to_visual_zone(poly: P9Polygon) -> VisualTestZone:
    """Convert a ``P9Polygon`` into a ``VisualTestZone`` for live camera/spin QA."""
    return VisualTestZone(
        zone_id=poly.polygon_id,
        label=poly.label,
        category=poly.category,
        level_ids=list(poly.level_ids),
        focus_xy=poly.focus_xy,
        road_xy=poly.road_xy,
        heading_deg=poly.heading_deg,
        z_hint=poly.z_hint,
        facade_dist_m=24.0,
        facade_height_m=5.0,
        aerial_dist_m=120.0,
        aerial_height_m=80.0,
        audit_radius_m=250.0,
        zone_bounds=poly.bounds_xy,
        notes=poly.notes,
    )


def _iter_level_items(level_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    """Read all ``items.level.json`` objects tagged by MissionGroup folder name."""
    items: list[tuple[str, dict[str, Any]]] = []
    main_dir = level_dir / "main"
    if not main_dir.is_dir():
        return items
    for fpath in sorted(main_dir.rglob("items.level.json")):
        group = fpath.parent.name
        for line in fpath.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                items.append((group, obj))
    return items


def _is_chunked_ts_static(obj: dict[str, Any], group: str = "") -> bool:
    """Return True when a TSStatic represents a spatially-chunked mesh."""
    name = str(obj.get("name") or "").lower()
    shape = str(obj.get("shapeName") or "").lower()
    grp = group.lower()
    return (
        "chunk" in name
        or "chunk" in shape
        or grp in ("urban", "urban_dressing")
    )


def _classify_road_prop(obj: dict[str, Any], group: str = "") -> str:
    """Classify a ``TSStatic`` into sign/signage_chunk/pole/pole_chunk/urban/guardrail/bus_stop/traffic_signal/other."""
    name = str(obj.get("name") or "").lower()
    shape = str(obj.get("shapeName") or "").lower()
    grp = group.lower()
    is_chunk = "chunk" in name or "chunk" in shape

    if grp in ("urban", "urban_dressing") or any(
        tok in name or tok in shape
        for tok in ("/urban/", "urban_", "sidewalk", "curb", "courtyard", "delineator")
    ):
        return "urban"
    if "guardrail" in name or "guardrail" in shape:
        return "guardrail"
    if (
        "signal" in name
        or "traffic_light" in name
        or "trafficlight" in shape
        or name.startswith("sig_")
        or name.startswith("ped_")
        or "/signals/" in shape
    ):
        return "traffic_signal"
    if "bus" in name or "shelter" in shape:
        return "bus_stop"
    if "pole" in name or "pole" in shape or "streetlight" in name or "streetlight" in shape:
        return "pole_chunk" if is_chunk else "pole"
    if (
        "sign" in name
        or "sign" in shape
        or "traf_" in shape
        or "gost" in name
        or "gost" in shape
        or "/signage/" in shape
    ):
        return "signage_chunk" if is_chunk else "sign"
    return "other"


def inspect_road_system_static(
    level_dir: Path,
    polygons: list[P9Polygon],
) -> dict[str, Any]:
    """Audit built DecalRoads, bridge markings (``a9f0b34``), TSStatics (incl. chunked), and materials."""
    if not level_dir.is_dir():
        raise FileNotFoundError(f"Level directory does not exist: {level_dir}")

    items = _iter_level_items(level_dir)
    decal_total = 0
    decal_nodes_total = 0
    decal_surfaces = 0
    decal_markings = 0
    decal_edges = 0
    bridge_surfaces = 0
    bridge_markings = 0
    bridge_marking_issues: list[dict[str, Any]] = []
    way55544193_audit: dict[str, Any] = {}

    ts_total = 0
    ts_by_group: dict[str, int] = {}
    road_prop_counts: dict[str, int] = {}
    chunked_ts_statics = {"signage_chunks": 0, "pole_chunks": 0, "urban_chunks": 0}
    decal_materials: dict[str, int] = {}

    per_poly: dict[str, dict[str, Any]] = {
        p.polygon_id: {
            "bounds_xy": list(p.bounds_xy),
            "decal_surfaces": 0,
            "decal_markings": 0,
            "decal_edges": 0,
            "bridge_markings": 0,
            "bridge_marking_issues": 0,
            "ts_statics": 0,
            "road_props": {},
            "signage_chunks": 0,
            "pole_chunks": 0,
            "urban_meshes": 0,
            "way_1lane_wide_warnings": [],
        }
        for p in polygons
    }

    for group, obj in items:
        cls = obj.get("class")
        name = str(obj.get("name") or "")
        if cls == "DecalRoad":
            decal_total += 1
            nodes = obj.get("nodes") or []
            decal_nodes_total += len(nodes)
            mat = str(obj.get("material") or "")
            if mat:
                decal_materials[mat] = decal_materials.get(mat, 0) + 1

            is_edge = "_edge_" in name
            is_mark = "_mark_" in name or "_line_" in name
            over_obj = bool(obj.get("overObjects"))
            if is_edge:
                decal_edges += 1
            elif is_mark:
                decal_markings += 1
            else:
                decal_surfaces += 1

            if over_obj:
                if is_mark:
                    bridge_markings += 1
                    imp_spline = obj.get("improvedSpline", True)
                    brk = float(obj.get("breakAngle", 99.0) or 99.0)
                    xs = [float(n[0]) for n in nodes] if nodes else [0.0]
                    ys = [float(n[1]) for n in nodes] if nodes else [0.0]
                    span = max(max(xs) - min(xs), max(ys) - min(ys))
                    if imp_spline is not False or brk > 0.5 or span > 180.0:
                        bridge_marking_issues.append(
                            {
                                "name": name,
                                "material": mat,
                                "improvedSpline": imp_spline,
                                "breakAngle": brk,
                                "bbox_span_m": round(span, 2),
                                "nodes": len(nodes),
                            }
                        )
                elif not is_edge:
                    bridge_surfaces += 1

            if name == "way55544193":
                widths = [round(float(n[3]), 2) for n in nodes if len(n) >= 4]
                way55544193_audit = {
                    "name": name,
                    "material": mat,
                    "oneWay": obj.get("oneWay"),
                    "lanesLeft": obj.get("lanesLeft"),
                    "lanesRight": obj.get("lanesRight"),
                    "width_m": widths[0] if widths else None,
                    "n_nodes": len(nodes),
                }

            if nodes:
                # Check polygon overlap via first/mid/last sample
                sample_pts = (nodes[0], nodes[len(nodes) // 2], nodes[-1])
                w0 = float(nodes[0][3]) if len(nodes[0]) >= 4 else 0.0
                oneway_1lane = bool(obj.get("oneWay")) and int(obj.get("lanesLeft") or 0) == 0 and int(obj.get("lanesRight") or 0) == 1
                for poly in polygons:
                    if any(poly.contains_xy(float(pt[0]), float(pt[1])) for pt in sample_pts):
                        pd = per_poly[poly.polygon_id]
                        if is_edge:
                            pd["decal_edges"] += 1
                        elif is_mark:
                            pd["decal_markings"] += 1
                            if over_obj:
                                pd["bridge_markings"] += 1
                                if obj.get("improvedSpline", True) is not False or float(obj.get("breakAngle", 99.0) or 99.0) > 0.5:
                                    pd["bridge_marking_issues"] += 1
                        else:
                            pd["decal_surfaces"] += 1
                            if oneway_1lane and w0 >= 8.0:
                                pd["way_1lane_wide_warnings"].append({"name": name, "width_m": w0})

        elif cls == "TSStatic":
            ts_total += 1
            ts_by_group[group] = ts_by_group.get(group, 0) + 1
            pos = obj.get("position") or []
            pcat_raw = _classify_road_prop(obj, group=group)
            is_road_prop_group = group in ("road_props", "signage", "props", "signals", "urban", "urban_dressing")
            pcat = pcat_raw if (is_road_prop_group or pcat_raw in ("signage_chunk", "pole_chunk", "urban")) else None
            if pcat is not None:
                road_prop_counts[pcat] = road_prop_counts.get(pcat, 0) + 1
                if pcat == "signage_chunk":
                    chunked_ts_statics["signage_chunks"] += 1
                elif pcat == "pole_chunk":
                    chunked_ts_statics["pole_chunks"] += 1
                elif pcat == "urban":
                    chunked_ts_statics["urban_chunks"] += 1

            if len(pos) >= 2:
                px, py = float(pos[0]), float(pos[1])
                pad_m = 260.0 if _is_chunked_ts_static(obj, group=group) else 0.0
                for poly in polygons:
                    if poly.contains_xy(px, py, pad_m=pad_m):
                        pd = per_poly[poly.polygon_id]
                        pd["ts_statics"] += 1
                        if pcat is not None:
                            rp = pd["road_props"]
                            rp[pcat] = rp.get(pcat, 0) + 1
                            if pcat == "signage_chunk":
                                pd["signage_chunks"] += 1
                            elif pcat == "pole_chunk":
                                pd["pole_chunks"] += 1
                            elif pcat == "urban":
                                pd["urban_meshes"] += 1

    # Count materials defined in art/shapes/**/main.materials.json and DAE meshes by folder
    mat_files: dict[str, int] = {}
    dae_counts: dict[str, int] = {}
    shapes_dir = level_dir / "art" / "shapes"
    if shapes_dir.is_dir():
        for mf in sorted(shapes_dir.rglob("main.materials.json")):
            try:
                mdata = json.loads(mf.read_text(encoding="utf-8"))
                if isinstance(mdata, dict):
                    rel = str(mf.relative_to(shapes_dir)).replace("\\", "/")
                    mat_files[rel] = len(mdata)
            except Exception:
                continue
        for sub in sorted(shapes_dir.iterdir()):
            if sub.is_dir():
                dae_counts[sub.name] = sum(1 for _ in sub.rglob("*.dae"))

    return {
        "decal_roads_total": decal_total,
        "decal_nodes_total": decal_nodes_total,
        "decal_surfaces": decal_surfaces,
        "decal_markings": decal_markings,
        "decal_edges": decal_edges,
        "decal_materials": dict(sorted(decal_materials.items())),
        "bridge_surfaces": bridge_surfaces,
        "bridge_markings": bridge_markings,
        "bridge_marking_issue_count": len(bridge_marking_issues),
        "bridge_marking_issue_samples": bridge_marking_issues[:16],
        "way55544193_static": way55544193_audit,
        "ts_statics_total": ts_total,
        "ts_statics_by_group": dict(sorted(ts_by_group.items())),
        "road_prop_counts": dict(sorted(road_prop_counts.items())),
        "chunked_ts_statics": chunked_ts_statics,
        "signage_chunk_count": chunked_ts_statics["signage_chunks"],
        "pole_chunk_count": chunked_ts_statics["pole_chunks"],
        "urban_mesh_count": chunked_ts_statics["urban_chunks"],
        "shape_dae_counts_by_folder": dae_counts,
        "material_definitions_by_file": mat_files,
        "total_defined_materials": sum(mat_files.values()),
        "polygons": per_poly,
    }


def _collect_polygon_ir_payload(
    poly: P9Polygon,
    *,
    osm_data: Any | None = None,
    projection: Any | None = None,
    road_ir: Any | None = None,
    roads: list[Any] | None = None,
    level_items: list[tuple[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Extract structured IR / road / marking / sign / junction geometry inside ``poly``."""
    x0, y0, x1, y1 = poly.bounds_xy
    segments_out: list[dict[str, Any]] = []
    junctions_out: list[dict[str, Any]] = []
    crosswalks_out: list[dict[str, Any]] = []
    bus_stops_out: list[dict[str, Any]] = []
    signs_out: list[dict[str, Any]] = []
    props_out: list[dict[str, Any]] = []
    decal_markings_out: list[dict[str, Any]] = []

    if road_ir is not None:
        # Consume RoadNetworkIR from ivanovo2beam.roads.semantics when present.
        for seg in getattr(road_ir, "segments", ()):
            pts_xy = [(float(p[0]), float(p[1])) for p in getattr(seg, "points_xy", ())]
            if not any(poly.contains_xy(px, py, pad_m=20.0) for px, py in pts_xy):
                continue
            role_val = getattr(seg.role, "value", str(seg.role))
            ozs = [
                {
                    "s0_m": float(z.s0_m),
                    "s1_m": float(z.s1_m),
                    "center_marking": str(z.center_marking),
                    "allow_forward": bool(z.allow_forward),
                    "allow_backward": bool(z.allow_backward),
                }
                for z in getattr(seg, "overtaking_zones", ())
            ]
            mzs = [
                {
                    "s0_m": float(m.s0_m),
                    "s1_m": float(m.s1_m),
                    "gost_code": str(m.gost_code),
                    "placement": str(m.placement),
                }
                for m in getattr(seg, "marking_zones", ())
            ]
            segments_out.append(
                {
                    "segment_id": str(seg.segment_id),
                    "osm_way_id": int(seg.osm_way_id),
                    "highway": str(seg.highway),
                    "role": role_val,
                    "width_m": float(seg.width_m),
                    "lanes_forward": int(seg.lanes_forward),
                    "lanes_backward": int(seg.lanes_backward),
                    "oneway": bool(seg.oneway),
                    "bridge": bool(seg.bridge),
                    "paved": bool(seg.paved),
                    "speed_limit_kph": float(seg.speed_limit_kph),
                    "in_settlement": bool(seg.in_settlement),
                    "points_xy": [[round(px, 2), round(py, 2)] for px, py in pts_xy],
                    "overtaking_zones": ozs,
                    "marking_zones": mzs,
                }
            )
        for junc in getattr(road_ir, "junctions", ()):
            jx, jy = float(junc.xy[0]), float(junc.xy[1])
            if not poly.contains_xy(jx, jy, pad_m=20.0):
                continue
            kind_val = getattr(junc.kind, "value", str(junc.kind))
            junctions_out.append(
                {
                    "junction_id": str(junc.junction_id),
                    "node_id": int(junc.node_id),
                    "xy": [round(jx, 2), round(jy, 2)],
                    "kind": kind_val,
                    "signalized": bool(junc.signalized),
                    "approaches": len(getattr(junc, "approaches", ())),
                    "turn_restrictions": len(getattr(junc, "turn_restrictions", ())),
                }
            )
        for cw in getattr(road_ir, "crosswalks", ()):
            cx, cy = float(cw.xy[0]), float(cw.xy[1])
            if poly.contains_xy(cx, cy, pad_m=20.0):
                crosswalks_out.append({"xy": [round(cx, 2), round(cy, 2)], "signalized": bool(getattr(cw, "signalized", False))})
        for bs in getattr(road_ir, "bus_stops", ()):
            bx, by = float(bs.xy[0]), float(bs.xy[1])
            if poly.contains_xy(bx, by, pad_m=20.0):
                bus_stops_out.append({"xy": [round(bx, 2), round(by, 2)], "name": str(getattr(bs, "name", ""))})
    elif roads:
        # Adapter fallback over extract_roads() before/without semantics.py
        node_degree: dict[tuple[int, int], int] = {}
        for r in roads:
            pts = [(float(p[0]), float(p[1])) for p in r.points]
            if not any(poly.contains_xy(px, py, pad_m=20.0) for px, py in pts):
                continue
            for pt in pts:
                k = (round(pt[0] * 2), round(pt[1] * 2))
                node_degree[k] = node_degree.get(k, 0) + 1
            segments_out.append(
                {
                    "segment_id": f"way{r.osm_id}",
                    "osm_way_id": int(r.osm_id),
                    "highway": str(r.highway),
                    "role": "bridge" if r.bridge else str(r.highway),
                    "width_m": float(r.width_m),
                    "lanes_forward": int(r.lanes) if r.oneway else max(1, int(r.lanes) // 2),
                    "lanes_backward": 0 if r.oneway else max(1, int(r.lanes) - int(r.lanes) // 2),
                    "oneway": bool(r.oneway),
                    "bridge": bool(r.bridge),
                    "paved": str(r.material_key) in ("asphalt", "concrete"),
                    "speed_limit_kph": float(r.maxspeed_kph),
                    "in_settlement": float(r.maxspeed_kph) <= 60.0,
                    "points_xy": [[round(px, 2), round(py, 2)] for px, py in pts],
                    "overtaking_zones": [],
                    "marking_zones": [],
                }
            )
        for k, deg in node_degree.items():
            if deg >= 3:
                jx, jy = k[0] * 0.5, k[1] * 0.5
                if poly.contains_xy(jx, jy):
                    junctions_out.append(
                        {
                            "junction_id": f"node_{k[0]}_{k[1]}",
                            "node_id": 0,
                            "xy": [round(jx, 2), round(jy, 2)],
                            "kind": "inferred_intersection",
                            "signalized": False,
                            "approaches": deg,
                            "turn_restrictions": 0,
                        }
                    )

    # Enrich with OSM tagged nodes (traffic_signals, crossing, bus_stop, city_limit, maxspeed, give_way)
    if osm_data is not None and projection is not None:
        for nid, tags in getattr(osm_data, "node_tags", {}).items():
            coord = osm_data.nodes.get(nid)
            if coord is None:
                continue
            wx, wy = projection.geo_to_world(coord[0], coord[1])
            if not poly.contains_xy(wx, wy, pad_m=15.0):
                continue
            hw = tags.get("highway", "")
            ts = tags.get("traffic_sign", "")
            if hw == "crossing":
                crosswalks_out.append(
                    {"node_id": int(nid), "xy": [round(wx, 2), round(wy, 2)], "signalized": tags.get("crossing") == "traffic_signals"}
                )
            elif hw == "bus_stop" or tags.get("public_transport") == "platform":
                bus_stops_out.append({"node_id": int(nid), "xy": [round(wx, 2), round(wy, 2)], "name": tags.get("name", "")})
            elif hw in ("traffic_signals", "give_way", "stop") or ts:
                signs_out.append(
                    {
                        "node_id": int(nid),
                        "xy": [round(wx, 2), round(wy, 2)],
                        "kind": ts or hw,
                        "label": tags.get("maxspeed") or tags.get("name") or ts or hw,
                    }
                )

    # Enrich with built level items if available
    if level_items:
        for group, obj in level_items:
            cls = obj.get("class")
            name = str(obj.get("name") or "")
            if cls == "TSStatic" and (
                group in ("road_props", "signage", "props", "signals", "urban", "urban_dressing")
                or _is_chunked_ts_static(obj, group=group)
            ):
                pos = obj.get("position") or []
                pad_m = 260.0 if _is_chunked_ts_static(obj, group=group) else 0.0
                if len(pos) >= 2 and poly.contains_xy(float(pos[0]), float(pos[1]), pad_m=pad_m):
                    props_out.append(
                        {
                            "name": name,
                            "kind": _classify_road_prop(obj, group=group),
                            "xy": [round(float(pos[0]), 2), round(float(pos[1]), 2)],
                        }
                    )
            elif cls == "DecalRoad" and ("_mark_" in name or "_line_" in name):
                nodes = obj.get("nodes") or []
                if nodes and any(poly.contains_xy(float(n[0]), float(n[1])) for n in nodes):
                    decal_markings_out.append(
                        {
                            "name": name,
                            "material": str(obj.get("material") or ""),
                            "pts": [[round(float(n[0]), 2), round(float(n[1]), 2)] for n in nodes],
                        }
                    )

    return {
        "polygon_id": poly.polygon_id,
        "label": poly.label,
        "category": poly.category,
        "bounds_xy": [x0, y0, x1, y1],
        "focus_xy": list(poly.focus_xy),
        "road_xy": list(poly.road_xy),
        "osm_way_ids": list(poly.osm_way_ids),
        "osm_node_ids": list(poly.osm_node_ids),
        "osm_relation_ids": list(poly.osm_relation_ids),
        "features_expected": list(poly.features_expected),
        "counts": {
            "segments": len(segments_out),
            "junctions": len(junctions_out),
            "crosswalks": len(crosswalks_out),
            "bus_stops": len(bus_stops_out),
            "signs_and_signals": len(signs_out),
            "built_road_props": len(props_out),
            "built_decal_markings": len(decal_markings_out),
        },
        "segments": segments_out,
        "junctions": junctions_out,
        "crosswalks": crosswalks_out,
        "bus_stops": bus_stops_out,
        "signs_and_signals": signs_out,
        "built_road_props": props_out,
        "built_decal_markings": decal_markings_out,
    }


def render_polygon_ir_svg(ir_payload: dict[str, Any], *, width_px: int = 960, height_px: int = 720) -> str:
    """Render an annotated top-down SVG visualization of one P9 polygon's road IR."""
    x0, y0, x1, y1 = (float(v) for v in ir_payload["bounds_xy"])
    pad_m = 20.0
    vx0, vy0 = x0 - pad_m, y0 - pad_m
    vx1, vy1 = x1 + pad_m, y1 + pad_m
    span_x = max(1.0, vx1 - vx0)
    span_y = max(1.0, vy1 - vy0)

    margin = 48.0
    draw_w = width_px - 2.0 * margin
    draw_h = height_px - 2.0 * margin - 24.0
    scale = min(draw_w / span_x, draw_h / span_y)
    ox = margin + 0.5 * (draw_w - span_x * scale)
    oy = margin + 24.0 + 0.5 * (draw_h - span_y * scale)

    def sx(wx: float) -> float:
        return ox + (wx - vx0) * scale

    def sy(wy: float) -> float:
        # Flip Y so North (+Y) is up in SVG
        return oy + (vy1 - wy) * scale

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" viewBox="0 0 {width_px} {height_px}">',
        '  <rect width="100%" height="100%" fill="#11161d"/>',
        f'  <text x="20" y="28" fill="#e6edf3" font-family="Consolas,monospace" font-size="16" font-weight="bold">{html.escape(ir_payload["label"])}</text>',
        f'  <text x="20" y="46" fill="#8b949e" font-family="Consolas,monospace" font-size="11">bounds=({x0:.0f},{y0:.0f})..({x1:.0f},{y1:.0f}) | segments={ir_payload["counts"]["segments"]} junctions={ir_payload["counts"]["junctions"]} crossings={ir_payload["counts"]["crosswalks"]} signs={ir_payload["counts"]["signs_and_signals"]}</text>',
    ]

    # Polygon bounding box
    bx0, by0 = sx(x0), sy(y1)
    bw, bh = (x1 - x0) * scale, (y1 - y0) * scale
    lines.append(
        f'  <rect x="{bx0:.1f}" y="{by0:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="#161d26" stroke="#30363d" stroke-width="1.5" stroke-dasharray="6,4"/>'
    )

    # 1) Road carriageways
    for seg in ir_payload["segments"]:
        pts = seg["points_xy"]
        if len(pts) < 2:
            continue
        pstr = " ".join(f"{sx(px):.1f},{sy(py):.1f}" for px, py in pts)
        w_px = max(2.0, float(seg["width_m"]) * scale)
        if not seg["paved"]:
            col = "#6e5638"
        elif seg["bridge"]:
            col = "#566a82"
        elif seg["highway"] in ("trunk", "primary", "motorway"):
            col = "#36414f"
        else:
            col = "#2a313b"
        lines.append(
            f'  <polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="{w_px:.2f}" stroke-linecap="round" stroke-linejoin="round" opacity="0.92"/>'
        )
        # Centerline / one-way accent
        accent = "#58a6ff" if seg["oneway"] else "#d29922"
        dash = ' stroke-dasharray="5,4"' if (seg["lanes_forward"] + seg["lanes_backward"] <= 2 and not seg["oneway"]) else ""
        lines.append(
            f'  <polyline points="{pstr}" fill="none" stroke="{accent}" stroke-width="1.2"{dash} opacity="0.85"/>'
        )

    # 2) Built DecalRoad markings overlay (if present)
    for mk in ir_payload.get("built_decal_markings", ()):
        pts = mk["pts"]
        if len(pts) < 2:
            continue
        pstr = " ".join(f"{sx(px):.1f},{sy(py):.1f}" for px, py in pts)
        dash = ' stroke-dasharray="3,3"' if "discontinue" in mk["material"] else ""
        lines.append(
            f'  <polyline points="{pstr}" fill="none" stroke="#f0f6fc" stroke-width="1.0"{dash} opacity="0.7"/>'
        )

    # 3) Built road props (guardrails, poles, signs, chunks, urban)
    prop_colors = {
        "guardrail": "#f85149",
        "pole": "#d2a8ff",
        "pole_chunk": "#d2a8ff",
        "sign": "#3fb950",
        "signage_chunk": "#3fb950",
        "urban": "#79c0ff",
        "bus_stop": "#ffa657",
        "traffic_signal": "#ff7b72",
    }
    for pr in ir_payload.get("built_road_props", ()):
        px, py = pr["xy"]
        col = prop_colors.get(pr["kind"], "#8b949e")
        lines.append(f'  <circle cx="{sx(px):.1f}" cy="{sy(py):.1f}" r="2.6" fill="{col}" opacity="0.85"/>')

    # 4) Crosswalks, bus stops, signs/signals, junctions, focus anchor
    for cw in ir_payload["crosswalks"]:
        cx, cy = cw["xy"]
        col = "#ff7b72" if cw.get("signalized") else "#f2cc60"
        lines.append(f'  <rect x="{sx(cx)-3.5:.1f}" y="{sy(cy)-3.5:.1f}" width="7" height="7" fill="{col}" stroke="#0d1117" stroke-width="1"/>')

    for bs in ir_payload["bus_stops"]:
        bx, by = bs["xy"]
        lines.append(f'  <circle cx="{sx(bx):.1f}" cy="{sy(by):.1f}" r="4.5" fill="#ffa657" stroke="#0d1117" stroke-width="1"/>')

    for sg in ir_payload["signs_and_signals"]:
        gx, gy = sg["xy"]
        lines.append(f'  <polygon points="{sx(gx):.1f},{sy(gy)-5:.1f} {sx(gx)+4.5:.1f},{sy(gy)+4:.1f} {sx(gx)-4.5:.1f},{sy(gy)+4:.1f}" fill="#3fb950" stroke="#0d1117" stroke-width="1"/>')

    for jc in ir_payload["junctions"]:
        jx, jy = jc["xy"]
        col = "#ff7b72" if jc.get("signalized") else "#a371f7"
        lines.append(f'  <circle cx="{sx(jx):.1f}" cy="{sy(jy):.1f}" r="5.5" fill="none" stroke="{col}" stroke-width="2"/>')

    fx, fy = ir_payload["focus_xy"]
    lines.append(f'  <circle cx="{sx(fx):.1f}" cy="{sy(fy):.1f}" r="6" fill="none" stroke="#ff4d4f" stroke-width="2"/>')
    lines.append(f'  <line x1="{sx(fx)-9:.1f}" y1="{sy(fy):.1f}" x2="{sx(fx)+9:.1f}" y2="{sy(fy):.1f}" stroke="#ff4d4f" stroke-width="1.5"/>')
    lines.append(f'  <line x1="{sx(fx):.1f}" y1="{sy(fy)-9:.1f}" x2="{sx(fx):.1f}" y2="{sy(fy)+9:.1f}" stroke="#ff4d4f" stroke-width="1.5"/>')

    # Scale bar (100 m)
    bar_m = 100.0 if span_x >= 350.0 else 50.0
    bar_px = bar_m * scale
    lines.append(f'  <line x1="20" y1="{height_px-18}" x2="{20+bar_px:.1f}" y2="{height_px-18}" stroke="#e6edf3" stroke-width="2"/>')
    lines.append(f'  <text x="{26+bar_px:.1f}" y="{height_px-14}" fill="#e6edf3" font-family="Consolas,monospace" font-size="11">{bar_m:.0f} m</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def inspect_polygons_ir(
    polygons: list[P9Polygon],
    *,
    out_dir: Path,
    config_path: Path | None = None,
    level_dir: Path | None = None,
    osm_pbf: Path | None = None,
    with_osm: bool = True,
) -> dict[str, Any]:
    """Generate per-polygon IR JSON + SVG visualizations into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    osm_data = None
    projection = None
    road_ir = None
    roads: list[Any] | None = None

    if with_osm and config_path is not None and config_path.is_file():
        from ivanovo2beam.config import ProjectConfig
        from ivanovo2beam.gis.projection import BBox
        from ivanovo2beam.osm.pbf import parse_osm_pbf
        from ivanovo2beam.roads.network import extract_roads

        cfg = ProjectConfig.load(config_path)
        projection = cfg.projection
        pbf_files = [osm_pbf] if (osm_pbf is not None and osm_pbf.is_file()) else sorted(cfg.cache_path("osm").glob("*.osm.pbf"))
        if pbf_files:
            xs = [v for p in polygons for v in (p.bounds_xy[0], p.bounds_xy[2])]
            ys = [v for p in polygons for v in (p.bounds_xy[1], p.bounds_xy[3])]
            w, s = projection.world_to_geo(min(xs) - 250.0, min(ys) - 250.0)
            e, n = projection.world_to_geo(max(xs) + 250.0, max(ys) + 250.0)
            osm_data = parse_osm_pbf(pbf_files[0], bbox=BBox(w, s, e, n))
            roads = extract_roads(osm_data, projection, cfg.roads)
            with contextlib.suppress(ImportError):
                from ivanovo2beam.roads.semantics import build_road_network_ir

                road_ir = build_road_network_ir(osm_data, projection, cfg.roads, roads=roads)

    level_items = _iter_level_items(level_dir) if (level_dir is not None and level_dir.is_dir()) else None

    summary: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "used_road_network_ir": road_ir is not None,
        "used_osm_pbf": osm_data is not None,
        "used_built_level": level_items is not None,
        "polygons": {},
    }

    for poly in polygons:
        payload = _collect_polygon_ir_payload(
            poly,
            osm_data=osm_data,
            projection=projection,
            road_ir=road_ir,
            roads=roads,
            level_items=level_items,
        )
        json_path = out_dir / f"{poly.polygon_id}_ir.json"
        svg_path = out_dir / f"{poly.polygon_id}_ir.svg"
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        svg_path.write_text(render_polygon_ir_svg(payload), encoding="utf-8")
        summary["polygons"][poly.polygon_id] = {
            "counts": payload["counts"],
            "json": json_path.name,
            "svg": svg_path.name,
        }

    (out_dir / "p9_ir_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def compare_road_system_reports(
    baseline_path: Path,
    candidate_path: Path,
) -> dict[str, Any]:
    """Compare candidate Road System V1 report against ``arch_v1_after.json`` budgets."""
    base_raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    cand_raw = json.loads(candidate_path.read_text(encoding="utf-8"))
    base = _extract_corridor_metrics(base_raw)
    cand = _extract_corridor_metrics(cand_raw)

    checks: list[dict[str, Any]] = []
    for metric, gate_name in (
        ("urban_ivanovo_fps", "urban_ivanovo_fps_retention"),
        ("urban_shuya_fps", "urban_shuya_fps_retention"),
        ("rural_p152_fps", "rural_p152_fps_retention"),
        ("roundtrip_fps", "roundtrip_fps_retention"),
        ("perf_summary_fps", "perf_summary_fps_retention"),
    ):
        bv, cv = base.get(metric), cand.get(metric)
        if bv and cv:
            ratio = cv / bv
            checks.append(
                {
                    "gate": gate_name,
                    "baseline": bv,
                    "candidate": cv,
                    "ratio_pct": round(100.0 * ratio, 2),
                    "target": f">= {MIN_FPS_RETENTION_RATIO * 100:.0f}%",
                    "passed": ratio >= MIN_FPS_RETENTION_RATIO,
                }
            )

    vram_candidates = [v for v in (cand.get("vram_peak_mib"), cand.get("dxgi_vram_peak_mib")) if isinstance(v, (int, float))]
    p9_zone_hitches_post_warmup = 0
    p9_spin_hitches = 0
    p9_warmup_hitches = 0
    for pz in (cand_raw.get("p9_zones_live") or {}).values():
        if not isinstance(pz, dict):
            continue
        pzp = pz.get("perf_summary") or {}
        if isinstance(pzp.get("vram_peak_mib"), (int, float)):
            vram_candidates.append(float(pzp["vram_peak_mib"]))
        if isinstance(pzp.get("dxgi_vram_peak_mib"), (int, float)):
            vram_candidates.append(float(pzp["dxgi_vram_peak_mib"]))
        p9_zone_hitches_post_warmup += int((pz.get("frame_dt_stats") or {}).get("hitches_gt_33ms", 0))
        p9_warmup_hitches += int((pz.get("warmup_frame_dt_stats") or {}).get("hitches_gt_33ms", 0))
        pz_spin = pz.get("camera_spin") or {}
        p9_spin_hitches += int((pz_spin.get("frame_dt_stats") or {}).get("hitches_gt_33ms", 0))
        for key in ("telemetry_pre", "telemetry_post"):
            snap = pz_spin.get(key) or {}
            if isinstance(snap.get("nv_vram_used_mib"), (int, float)):
                vram_candidates.append(float(snap["nv_vram_used_mib"]))
            if isinstance(snap.get("vram_usage"), (int, float)) and snap["vram_usage"] > 0:
                vram_candidates.append(float(snap["vram_usage"]) / (1024.0 * 1024.0))

    if vram_candidates:
        vram_peak = max(vram_candidates)
        checks.append(
            {
                "gate": "vram_peak_le_8gib",
                "baseline": base.get("dxgi_vram_peak_mib") or base.get("vram_peak_mib"),
                "candidate": round(vram_peak, 1),
                "target": f"<= {MAX_VRAM_MIB:.0f} MiB",
                "passed": vram_peak <= MAX_VRAM_MIB,
            }
        )

    base_spin_hitches = int(cand.get("spin_hitches_gt_33ms") or 0)
    zone_hitches = int(cand.get("zone_hitches_gt_33ms") or 0)
    p9_hitches_post_warmup = p9_zone_hitches_post_warmup + p9_spin_hitches
    cand["p9_zone_hitches_post_warmup"] = p9_zone_hitches_post_warmup
    cand["p9_spin_hitches_gt_33ms"] = p9_spin_hitches
    cand["p9_hitches_post_warmup"] = p9_hitches_post_warmup
    cand["p9_warmup_hitches_gt_33ms"] = p9_warmup_hitches

    spin_hitches = base_spin_hitches + zone_hitches + p9_hitches_post_warmup
    checks.append(
        {
            "gate": "zero_spin_hitches_gt_33ms",
            "baseline": int(base.get("spin_hitches_gt_33ms") or 0) + int(base.get("zone_hitches_gt_33ms") or 0),
            "candidate": spin_hitches,
            "breakdown": {
                "spin_hitches_gt_33ms": base_spin_hitches,
                "zone_hitches_gt_33ms": zone_hitches,
                "p9_hitches_post_warmup": p9_hitches_post_warmup,
                "p9_zone_hitches_post_warmup": p9_zone_hitches_post_warmup,
                "p9_spin_hitches_gt_33ms": p9_spin_hitches,
                "p9_warmup_hitches_gt_33ms": p9_warmup_hitches,
            },
            "target": f"== {MAX_SPIN_HITCHES_GT_33MS}",
            "passed": spin_hitches <= MAX_SPIN_HITCHES_GT_33MS,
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

    # Extra Road System V1 budget telemetry (DecalRoad, TSStatic, materials, collision, RAM, load time)
    b_stat = base_raw.get("static_budget") or {}
    c_stat = cand_raw.get("static_budget") or {}
    b_log = base_raw.get("log_metrics") or {}
    c_log = cand_raw.get("log_metrics") or {}
    c_road = cand_raw.get("road_system_static") or {}

    if c_road.get("bridge_marking_issue_count") is not None:
        checks.append(
            {
                "gate": "zero_static_bridge_marking_issues",
                "baseline": None,
                "candidate": c_road["bridge_marking_issue_count"],
                "target": "== 0",
                "passed": c_road["bridge_marking_issue_count"] == 0,
            }
        )

    telemetry_deltas = {
        "decal_roads": {"baseline": b_stat.get("decal_roads"), "candidate": c_stat.get("decal_roads")},
        "ts_statics": {"baseline": b_stat.get("ts_statics"), "candidate": c_stat.get("ts_statics")},
        "chunked_ts_statics": {"baseline": None, "candidate": c_road.get("chunked_ts_statics")},
        "defined_materials": {"baseline": None, "candidate": c_road.get("total_defined_materials")},
        "static_collision_mb": {"baseline": b_log.get("static_collision_mb"), "candidate": c_log.get("static_collision_mb")},
        "physics_memory_mb": {"baseline": b_log.get("physics_memory_mb"), "candidate": c_log.get("physics_memory_mb")},
        "free_ram_at_spawn_gb": {"baseline": b_log.get("free_ram_at_spawn_gb"), "candidate": c_log.get("free_ram_at_spawn_gb")},
        "world_ready_s": {"baseline": b_log.get("world_ready_s"), "candidate": c_log.get("world_ready_s")},
    }

    all_passed = all(c["passed"] for c in checks) if checks else False
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "baseline_metrics": base,
        "candidate_metrics": cand,
        "telemetry_deltas": telemetry_deltas,
        "checks": checks,
        "all_gates_passed": all_passed,
    }


def discover_stock_urban_scenes(mcp: BeamNgMcpClient, level_id: str) -> list[dict[str, Any]]:
    """Discover up to 3 representative driver-eye urban scenes on a stock BeamNG map.

    Selects: (1) ``urban_street`` (paved road near buildings),
    (2) ``urban_junction`` (multi-way paved intersection), and
    (3) ``residential_yard`` (secondary/side street or spawn fallback).
    """
    lua = """
    local out = {}
    local spawn = {0, 0, 100}
    local dir_x, dir_y = 1, 0
    pcall(function()
        local v = be:getPlayerVehicle(0)
        if v then
            local p = v:getPosition()
            spawn = {p.x, p.y, p.z}
            local fwd = v:getDirectionVector()
            if fwd then
                local len = math.sqrt(fwd.x * fwd.x + fwd.y * fwd.y)
                if len > 0.01 then dir_x, dir_y = fwd.x / len, fwd.y / len end
            end
        end
    end)

    local nodes = {}
    pcall(function()
        if map and map.getMap then
            local m = map.getMap()
            if m and m.nodes then nodes = m.nodes end
        end
    end)

    local best_junc, best_jdeg, best_jd = nil, 0, 1e9
    local best_street, best_sd = nil, 1e9
    local best_yard, best_yd = nil, 1e9

    for nid, nd in pairs(nodes) do
        local pos = nd.pos
        if pos then
            local deg = 0
            local target_n = nil
            local target_pos = nil
            if nd.links then
                for k, lk in pairs(nd.links) do
                    deg = deg + 1
                    if not target_n and nodes[k] and nodes[k].pos then
                        target_n = k
                        target_pos = nodes[k].pos
                    end
                end
            end
            if target_pos then
                local dx = pos.x - spawn[1]
                local dy = pos.y - spawn[2]
                local d = math.sqrt(dx * dx + dy * dy)
                if deg >= 3 and (deg > best_jdeg or (deg == best_jdeg and d < best_jd)) then
                    best_jdeg = deg
                    best_jd = d
                    best_junc = {x = pos.x, y = pos.y, z = pos.z, tx = target_pos.x, ty = target_pos.y, tz = target_pos.z}
                elseif deg == 2 and d > 25 and d < best_sd then
                    best_sd = d
                    best_street = {x = pos.x, y = pos.y, z = pos.z, tx = target_pos.x, ty = target_pos.y, tz = target_pos.z}
                elseif deg == 2 and d > 80 and d < best_yd then
                    best_yd = d
                    best_yard = {x = pos.x, y = pos.y, z = pos.z, tx = target_pos.x, ty = target_pos.y, tz = target_pos.z}
                end
            end
        end
    end

    local function push_scene(id, rec, fb_off)
        if rec then
            local vx = rec.tx - rec.x
            local vy = rec.ty - rec.y
            local vl = math.sqrt(vx * vx + vy * vy)
            if vl < 0.5 then vx, vy, vl = dir_x, dir_y, 1.0 end
            local ux, uy = vx / vl, vy / vl
            table.insert(out, {
                scene_id = id,
                cam_xy = {rec.x, rec.y},
                target_xy = {rec.x + ux * 40.0, rec.y + uy * 40.0},
                z_hint = rec.z,
                heading_deg = (math.deg(math.atan2(uy, ux)) % 360.0),
            })
        else
            local cx = spawn[1] + dir_x * fb_off
            local cy = spawn[2] + dir_y * fb_off
            table.insert(out, {
                scene_id = id,
                cam_xy = {cx, cy},
                target_xy = {cx + dir_x * 40.0, cy + dir_y * 40.0},
                z_hint = spawn[3],
                heading_deg = (math.deg(math.atan2(dir_y, dir_x)) % 360.0),
            })
        end
    end

    push_scene("urban_street", best_street, 0.0)
    push_scene("urban_junction", best_junc, 25.0)
    push_scene("residential_yard", best_yard, 55.0)
    return jsonEncode(out)
    """
    try:
        raw = mcp.call_tool("run_lua", {"code": lua})
        parsed = json.loads(raw) if raw else []
        if isinstance(parsed, list) and parsed:
            return parsed
    except Exception:
        pass
    return [
        {
            "scene_id": "urban_street",
            "cam_xy": [0.0, 0.0],
            "target_xy": [40.0, 0.0],
            "z_hint": 100.0,
            "heading_deg": 0.0,
            "fallback": True,
        }
    ]


def run_stock_reference_capture(
    bridge: BeamNgBridgeClient,
    *,
    stock_levels: Sequence[str] = ("east_coast_usa",),
    screenshot_dir: Path,
    mcp_url: str = DEFAULT_MCP_URL,
    vehicle: str = "etk800",
    load_timeout: float = 240.0,
    no_restart: bool = False,
    height_m: float = 1.5,
    fov: float = 62.0,
    time_of_day: float = 0.24,
    t0: float | None = None,
) -> dict[str, Any]:
    """Load stock BeamNG level(s) via Bridge+MCP and capture matched urban reference scenes."""
    t_base = t0 if t0 is not None else time.perf_counter()
    eff_commit = _resolve_git_commit()
    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "height_m": float(height_m),
        "fov": float(fov),
        "time_of_day": float(time_of_day),
        "levels": {},
    }

    for stock_lvl in stock_levels:
        status = bridge.get("/status", timeout=10.0)
        cur_mcp_url = mcp_url
        wall_ready_s = 0.0
        if no_restart and status.get("running") and status.get("mcp_ready") and status.get("current_level") == stock_lvl:
            cur_mcp_url = str(status.get("mcp_url") or mcp_url)
        else:
            rst = bridge.post(
                "/beamng/restart",
                {
                    "level_id": stock_lvl,
                    "vehicle": vehicle,
                    "install": False,
                    "clear_cache": False,
                    "wait_ready": True,
                    "timeout_s": load_timeout,
                },
                timeout=load_timeout + 45.0,
            )
            start_res = rst.get("start") or {}
            wall_ready_s = float(start_res.get("world_ready_s") or start_res.get("wall_ready_s") or 0.0)
            if start_res.get("mcp_url"):
                cur_mcp_url = str(start_res["mcp_url"])

        mcp = BeamNgMcpClient(url=cur_mcp_url, timeout=15.0)
        if not mcp.initialize():
            raise RuntimeError(f"Failed to connect to BeamNG MCP at {cur_mcp_url} for stock level {stock_lvl}")

        time.sleep(2.0)
        with contextlib.suppress(Exception):
            mcp.call_tool("set_ui_state", {"route": "play"})
            mcp.call_tool("toggle_ui", {"show": False})
            time.sleep(0.3)

        tod_res = set_beamng_time_of_day(mcp, time_of_day, play=False)
        time.sleep(0.8)

        scenes = discover_stock_urban_scenes(mcp, stock_lvl)
        out_dir = screenshot_dir / "stock_reference" / stock_lvl
        out_dir.mkdir(parents=True, exist_ok=True)

        shots: list[dict[str, Any]] = []
        telemetry: list[dict[str, Any]] = []
        for sc in scenes:
            cx, cy = float(sc["cam_xy"][0]), float(sc["cam_xy"][1])
            tx, ty = float(sc["target_xy"][0]), float(sc["target_xy"][1])
            z_hint = float(sc.get("z_hint", 100.0))
            gz_cam = _query_surface_z(mcp, cx, cy, z_hint)
            gz_tgt = _query_surface_z(mcp, tx, ty, z_hint)
            cam_pos = (cx, cy, gz_cam + height_m)
            tgt_pos = (tx, ty, gz_tgt + height_m)
            look_at(mcp, cam_pos, tgt_pos, fov=fov)
            time.sleep(0.85)
            telemetry.append(sample_live_telemetry(mcp, t_base))
            fname = f"{stock_lvl}_{sc['scene_id']}.png"
            saved = snap_screenshot(mcp, out_dir, fname, f"{stock_lvl} [stock_reference] {sc['scene_id']}")
            shots.append(
                build_shot_metadata(
                    pose_id=str(sc["scene_id"]),
                    kind="stock_driver_eye",
                    cam_pos=cam_pos,
                    target_pos=tgt_pos,
                    heading_deg=float(sc.get("heading_deg", 0.0)),
                    fov=fov,
                    height_m=height_m,
                    time_of_day=time_of_day,
                    level_id=stock_lvl,
                    commit=eff_commit,
                    seed="stock",
                    screenshot=fname if saved else None,
                )
            )

        with contextlib.suppress(Exception):
            mcp.call_tool("toggle_ui", {"show": True})
            mcp.call_tool("set_camera", {"name": "chase"})

        results["levels"][stock_lvl] = {
            "wall_load_to_ready_s": wall_ready_s,
            "time_of_day_result": tod_res,
            "screenshot_dir": str(out_dir),
            "shots": shots,
            "perf_summary": summarize_samples(telemetry),
        }
    return results


def poll_traffic_signals_state(
    mcp: BeamNgMcpClient,
    *,
    center_xy: tuple[float, float],
    radius_m: float = 160.0,
) -> dict[str, Any]:
    """Query live ``core_trafficSignals`` controllers and instances near ``center_xy``."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    lua = f"""
    local res = {{
        has_module = false,
        active = false,
        controller_count = 0,
        instance_count = 0,
        nearby_controllers = {{}},
        nearby_instances = {{}},
        err = nil,
    }}
    local ok, err = pcall(function()
        if not core_trafficSignals then return end
        res.has_module = true
        if core_trafficSignals.getData then
            local data = core_trafficSignals.getData()
            if data then
                res.active = data.active ~= false
                if data.controllers then
                    for cid, ctrl in pairs(data.controllers) do
                        res.controller_count = res.controller_count + 1
                        table.insert(res.nearby_controllers, {{
                            id = tostring(cid),
                            name = ctrl.name or tostring(cid),
                            currPhase = ctrl.currPhase or ctrl.phaseIndex,
                            timer = ctrl.timer,
                            isDynamic = ctrl.isDynamic,
                        }})
                    end
                end
                if data.instances then
                    for _, inst in ipairs(data.instances) do
                        res.instance_count = res.instance_count + 1
                        if inst.pos then
                            local dx = inst.pos.x - {cx:.3f}
                            local dy = inst.pos.y - {cy:.3f}
                            if math.sqrt(dx*dx + dy*dy) <= {float(radius_m):.1f} then
                                local stName = (inst.getState and inst:getState()) or inst.state
                                local ctrlObj = inst.getController and inst:getController()
                                local ctrlName = (ctrlObj and ctrlObj.name) or (inst.controller and (inst.controller.name or tostring(inst.controller))) or inst.controllerName
                                local linkedCnt = (inst.linkedObjects and #inst.linkedObjects) or 0
                                local linkedColor = nil
                                local linkedColor2 = nil
                                if linkedCnt > 0 then
                                    local so = scenetree.findObjectById(inst.linkedObjects[1])
                                    if so then
                                        linkedColor = so:getField('instanceColor', '0')
                                        linkedColor2 = so:getField('instanceColor2', '0')
                                    end
                                end
                                table.insert(res.nearby_instances, {{
                                    name = inst.name,
                                    controller = ctrlName,
                                    signal = inst.signal,
                                    state = stName,
                                    linked_objects = linkedCnt,
                                    linked_color = linkedColor,
                                    linked_color2 = linkedColor2,
                                    pos = {{inst.pos.x, inst.pos.y, inst.pos.z}},
                                    useCurrentLane = inst.useCurrentLane,
                                }})
                            end
                        end
                    end
                end
            end
        end
        if res.controller_count == 0 and core_trafficSignals.getControllers then
            local ctrls = core_trafficSignals.getControllers() or {{}}
            for cid, ctrl in pairs(ctrls) do
                res.controller_count = res.controller_count + 1
                table.insert(res.nearby_controllers, {{
                    id = tostring(cid),
                    currPhase = ctrl.currPhase or ctrl.phaseIndex,
                    timer = ctrl.timer,
                }})
            end
        end
        if res.instance_count == 0 and core_trafficSignals.getInstances then
            local insts = core_trafficSignals.getInstances() or {{}}
            for _, inst in pairs(insts) do
                res.instance_count = res.instance_count + 1
                if inst.pos then
                    local dx = inst.pos.x - {cx:.3f}
                    local dy = inst.pos.y - {cy:.3f}
                    if math.sqrt(dx*dx + dy*dy) <= {float(radius_m):.1f} then
                        table.insert(res.nearby_instances, {{
                            name = inst.name,
                            signal = inst.signal,
                            state = inst.state,
                            pos = {{inst.pos.x, inst.pos.y, inst.pos.z}},
                        }})
                    end
                end
            end
        end
    end)
    if not ok then res.err = tostring(err) end
    return jsonEncode(res)
    """
    try:
        raw = mcp.call_tool("run_lua", {"code": lua})
        parsed = json.loads(raw) if raw else {}
        return parsed if isinstance(parsed, dict) else {"has_module": False}
    except Exception as exc:
        return {"has_module": False, "error": str(exc)}


def _evaluate_signal_frame_conflict(state: dict[str, Any]) -> dict[str, Any]:
    """Inspect polled signal instance states for conflicting simultaneous greens or static stuck states."""
    instances = state.get("nearby_instances") or []
    green_names: list[str] = []
    states_seen: set[str] = set()
    for inst in instances:
        st = str(inst.get("state") or inst.get("signal") or "").lower()
        if st:
            states_seen.add(st)
        if "green" in st:
            green_names.append(str(inst.get("name") or "unknown"))
    return {
        "nearby_instance_count": len(instances),
        "states_seen": sorted(states_seen),
        "green_instances": green_names,
        "all_states_identical": len(states_seen) == 1 and len(instances) > 1,
    }


def run_signal_cycle_probe(
    mcp: BeamNgMcpClient,
    *,
    poly: P9Polygon,
    level_id: str,
    screenshot_dir: Path,
    phase: str = "signal_cycle",
    offsets_s: Sequence[float] = (0.0, 4.0, 14.0, 22.0, 30.0),
    time_of_day: float = 0.24,
    commit: str | None = None,
    seed: Any = None,
) -> dict[str, Any]:
    """Park at signalized junction, poll ``core_trafficSignals`` + snap 5 sequential frames across ~32 s."""
    eff_commit = commit or _resolve_git_commit()
    out_dir = screenshot_dir / phase / level_id
    out_dir.mkdir(parents=True, exist_ok=True)

    rad = math.radians(poly.heading_deg)
    fwd_x, fwd_y = math.cos(rad), math.sin(rad)
    cam_xy = (poly.focus_xy[0] - fwd_x * 26.0, poly.focus_xy[1] - fwd_y * 26.0)
    tgt_xy = poly.focus_xy
    gz_cam = _query_surface_z(mcp, cam_xy[0], cam_xy[1], poly.z_hint)
    gz_tgt = _query_surface_z(mcp, tgt_xy[0], tgt_xy[1], poly.z_hint)
    height_m = 3.2
    fov = 62.0
    cam_pos = (cam_xy[0], cam_xy[1], gz_cam + height_m)
    tgt_pos = (tgt_xy[0], tgt_xy[1], gz_tgt + 2.2)

    with contextlib.suppress(Exception):
        mcp.call_tool("toggle_ui", {"show": False})
    look_at(mcp, cam_pos, tgt_pos, fov=fov)
    time.sleep(0.9)

    frames: list[dict[str, Any]] = []
    observed_transitions = 0
    prev_signature: str | None = None
    prev_offset = 0.0
    t_cycle0 = time.perf_counter()

    for idx, target_off in enumerate(offsets_s):
        dt = max(0.0, float(target_off) - prev_offset)
        if dt > 0.0:
            time.sleep(dt)
        prev_offset = float(target_off)

        sig_state = poll_traffic_signals_state(mcp, center_xy=poly.focus_xy, radius_m=180.0)
        conflict = _evaluate_signal_frame_conflict(sig_state)
        sig_key = json.dumps(
            {
                "ctrls": [c.get("currPhase") for c in sig_state.get("nearby_controllers") or ()],
                "insts": [(i.get("name"), i.get("state") or i.get("signal")) for i in sig_state.get("nearby_instances") or ()],
            },
            sort_keys=True,
        )
        if prev_signature is not None and sig_key != prev_signature:
            observed_transitions += 1
        prev_signature = sig_key

        fname = f"{poly.polygon_id}_signal_t{int(round(target_off)):02d}.png"
        saved = snap_screenshot(
            mcp,
            out_dir,
            fname,
            f"{level_id} [signal_cycle] {poly.polygon_id} +{target_off:.0f}s",
        )
        meta = build_shot_metadata(
            pose_id=f"signal_t{int(round(target_off)):02d}",
            kind="signal_cycle",
            cam_pos=cam_pos,
            target_pos=tgt_pos,
            heading_deg=poly.heading_deg,
            fov=fov,
            height_m=height_m,
            time_of_day=time_of_day,
            level_id=level_id,
            commit=eff_commit,
            seed=seed,
            screenshot=fname if saved else None,
        )
        frames.append(
            {
                "frame_index": idx,
                "offset_s": float(target_off),
                "elapsed_s": round(time.perf_counter() - t_cycle0, 2),
                "shot": meta,
                "traffic_signals_state": sig_state,
                "conflict_check": conflict,
            }
        )

    with contextlib.suppress(Exception):
        mcp.call_tool("toggle_ui", {"show": True})

    has_instances = any((f["traffic_signals_state"].get("nearby_instances") or []) for f in frames)
    has_controllers = any((f["traffic_signals_state"].get("controller_count") or 0) > 0 for f in frames)
    # Honest AI obedience status: static camera / Lua state polling never proves AI obedience.
    if not has_instances and not has_controllers:
        ai_status = "inactive_or_unbound_in_core_trafficSignals"
    elif observed_transitions == 0:
        ai_status = "static_no_phase_transition_observed_ai_unverified"
    else:
        ai_status = "controller_cycling_observed_ai_obedience_unverified_without_traffic_drive"

    return {
        "polygon_id": poly.polygon_id,
        "level_id": level_id,
        "offsets_s": [float(x) for x in offsets_s],
        "duration_s": round(time.perf_counter() - t_cycle0, 2),
        "observed_state_transitions": observed_transitions,
        "core_trafficSignals_active": bool(has_instances or has_controllers),
        "ai_obedience_status": ai_status,
        "frames": frames,
    }


def run_night_lighting_test(
    mcp: BeamNgMcpClient,
    *,
    polygons: Sequence[P9Polygon],
    level_id: str,
    screenshot_dir: Path,
    t0: float,
    night_time: float = 0.50,
    restore_time: float = 0.24,
    settle_s: float = 2.0,
    commit: str | None = None,
    seed: Any = None,
) -> dict[str, Any]:
    """Switch to night (``0.50``), wait for ``nightLights``, snap frames + short drive + FPS, then restore ``0.24``."""
    eff_commit = commit or _resolve_git_commit()
    out_dir = screenshot_dir / "night_test" / level_id
    out_dir.mkdir(parents=True, exist_ok=True)
    active_polys = [p for p in polygons if level_id in p.level_ids] or list(polygons)

    night_shots: list[dict[str, Any]] = []
    night_telemetry: list[dict[str, Any]] = []
    night_dt_stats: dict[str, Any] = {}
    drive_result: dict[str, Any] | None = None
    tod_night_res: dict[str, Any] = {}
    tod_restore_res: dict[str, Any] = {}

    try:
        tod_night_res = set_beamng_time_of_day(mcp, night_time, play=False)
        if settle_s > 0.0:
            time.sleep(float(settle_s))

        with contextlib.suppress(Exception):
            mcp.call_tool("toggle_ui", {"show": False})

        for poly in active_polys:
            rad = math.radians(poly.heading_deg)
            fwd_x, fwd_y = math.cos(rad), math.sin(rad)
            rx, ry = poly.road_xy
            gz_cam = _query_surface_z(mcp, rx, ry, poly.z_hint)
            tx, ty = rx + fwd_x * 45.0, ry + fwd_y * 45.0
            gz_tgt = _query_surface_z(mcp, tx, ty, poly.z_hint)
            cam_pos = (rx, ry, gz_cam + 1.5)
            tgt_pos = (tx, ty, gz_tgt + 1.45)
            look_at(mcp, cam_pos, tgt_pos, fov=62.0)
            time.sleep(0.85)
            night_telemetry.append(sample_live_telemetry(mcp, t0))
            fname = f"{poly.polygon_id}_night_driver_eye.png"
            saved = snap_screenshot(mcp, out_dir, fname, f"{level_id} [night] {poly.polygon_id}")
            night_shots.append(
                build_shot_metadata(
                    pose_id="night_driver_eye",
                    kind="night_driver_eye",
                    cam_pos=cam_pos,
                    target_pos=tgt_pos,
                    heading_deg=poly.heading_deg,
                    fov=62.0,
                    height_m=1.5,
                    time_of_day=night_time,
                    level_id=level_id,
                    commit=eff_commit,
                    seed=seed,
                    screenshot=fname if saved else None,
                )
            )

        if active_polys:
            p0 = active_polys[0]
            rad = math.radians(p0.heading_deg)
            fwd_x, fwd_y = math.cos(rad), math.sin(rad)
            z0 = _query_surface_z(mcp, p0.road_xy[0], p0.road_xy[1], p0.z_hint)
            end_x = p0.road_xy[0] + fwd_x * 160.0
            end_y = p0.road_xy[1] + fwd_y * 160.0
            z1 = _query_surface_z(mcp, end_x, end_y, z0)
            _start_frame_dt_recorder(mcp)
            drive_perf: list[dict[str, Any]] = []
            with contextlib.suppress(Exception):
                drive_result = run_drive_leg(
                    mcp,
                    name=f"night_{p0.polygon_id}",
                    start=(p0.road_xy[0], p0.road_xy[1], z0),
                    target=(end_x, end_y, z1),
                    speed_ms=11.0,
                    max_time_s=22.0,
                    perf_samples=drive_perf,
                    t0=t0,
                    teleport_to_start=True,
                )
            night_dt_stats = stop_frame_dt_recorder_with_histogram(mcp)
            night_telemetry.extend(drive_perf)
    finally:
        with contextlib.suppress(Exception):
            mcp.call_tool("toggle_ui", {"show": True})
        tod_restore_res = set_beamng_time_of_day(mcp, restore_time, play=False)
        with contextlib.suppress(Exception):
            mcp.call_tool("set_camera", {"name": "chase"})

    return {
        "level_id": level_id,
        "night_time": float(night_time),
        "restore_time": float(restore_time),
        "settle_s": float(settle_s),
        "time_of_day_night": tod_night_res,
        "time_of_day_restored": tod_restore_res,
        "shots": night_shots,
        "short_drive": drive_result,
        "frame_dt_stats": night_dt_stats,
        "perf_summary": summarize_samples(night_telemetry),
    }


def _snap_two_way_corridor_endpoints(
    mcp: BeamNgMcpClient,
    poly: P9Polygon,
    *,
    distance_m: float = 180.0,
) -> dict[str, Any]:
    """Resolve on-road ``(start, target)`` waypoints ~``distance_m`` apart via live navgraph/DecalRoad.

    Walks connected ``map.getMap().nodes`` (falling back to ``DecalRoad`` nodes matching
    ``poly.osm_way_ids`` and finally straight projection if offline/mocked) so neither
    endpoint lands off-road or on a parallel street.
    """
    rad = math.radians(poly.heading_deg)
    fwd_x, fwd_y = math.cos(rad), math.sin(rad)
    rx, ry = float(poly.road_xy[0]), float(poly.road_xy[1])
    way_prefixes = [f"way{int(wid)}" for wid in poly.osm_way_ids]
    way_prefixes_lua = ", ".join(json.dumps(wp) for wp in way_prefixes)

    lua = f"""
    local function dist2d(ax, ay, bx, by)
        local dx, dy = ax - bx, ay - by
        return math.sqrt(dx * dx + dy * dy)
    end
    local rx, ry = {rx:.3f}, {ry:.3f}
    local fx, fy = {fwd_x:.6f}, {fwd_y:.6f}
    local target_dist = {float(distance_m):.2f}
    local out = {{source = "fallback"}}

    local prefixes = {{{way_prefixes_lua}}}
    if #prefixes > 0 then
        local pts = {{}}
        local drs = scenetree.findClassObjects("DecalRoad") or {{}}
        for _, name in ipairs(drs) do
            local match = false
            for _, pf in ipairs(prefixes) do
                if string.sub(name, 1, #pf) == pf and not string.find(name, "_mark") and not string.find(name, "_edge") then
                    match = true
                    break
                end
            end
            if match then
                local o = scenetree.findObject(name)
                local mat = o and tostring(o.material or "") or ""
                local is_surface = (string.sub(mat, 1, 5) == "road_" or string.sub(mat, 1, 7) == "m_dirt_")
                    and not string.find(mat, "edge")
                    and not string.find(mat, "line")
                    and not string.find(mat, "mark")
                if is_surface and o.getNodeCount then
                    local nc = o:getNodeCount()
                    for idx = 0, nc - 1 do
                        local np = o:getNodePosition(idx)
                        if np then
                            table.insert(pts, {{np.x, np.y, np.z}})
                        end
                    end
                end
            end
        end
        if #pts >= 2 then
            local s_pt, s_d = nil, 1e9
            for _, p in ipairs(pts) do
                local d = dist2d(p[1], p[2], rx, ry)
                if d < s_d then s_d = d; s_pt = p end
            end
            if s_pt and s_d <= 45.0 then
                local e_pt, e_err = nil, 1e9
                for _, p in ipairs(pts) do
                    local dx, dy = p[1] - s_pt[1], p[2] - s_pt[2]
                    local d = math.sqrt(dx * dx + dy * dy)
                    if d >= target_dist * 0.85 and d <= target_dist * 1.35 then
                        local dot = (dx / d) * fx + (dy / d) * fy
                        if dot > 0.45 then
                            local err = math.abs(d - target_dist)
                            if err < e_err then e_err = err; e_pt = p end
                        end
                    end
                end
                if e_pt then
                    out = {{
                        source = "decalroad_nodes",
                        start = s_pt,
                        target = e_pt,
                        euclid_m = dist2d(e_pt[1], e_pt[2], s_pt[1], s_pt[2]),
                    }}
                    return jsonEncode(out)
                end
            end
        end
    end

    local nodes = nil
    pcall(function()
        if map and map.getMap then
            local m = map.getMap()
            if m and m.nodes then nodes = m.nodes end
        end
    end)

    if nodes then
        local start_id, start_d = nil, 1e9
        for nid, nd in pairs(nodes) do
            if nd and nd.pos and nd.pos.z and nd.pos.z > 5.0 then
                local d = dist2d(nd.pos.x, nd.pos.y, rx, ry)
                if d < start_d and d <= 60.0 then
                    start_d = d
                    start_id = nid
                end
            end
        end
        if start_id then
            local cur_id = start_id
            local visited = {{[tostring(start_id)] = true}}
            local prev_dx, prev_dy = fx, fy
            local arc = 0.0
            local best_id = start_id
            local best_score = -1e9
            for _ = 1, 64 do
                local cur = nodes[cur_id]
                if not cur or not cur.links then break end
                local next_id, next_step, next_dot = nil, 0.0, -2.0
                for lid, _ in pairs(cur.links) do
                    local cand = nodes[lid]
                    if cand and cand.pos and cand.pos.z and cand.pos.z > 5.0 and not visited[tostring(lid)] then
                        local vx = cand.pos.x - cur.pos.x
                        local vy = cand.pos.y - cur.pos.y
                        local slen = math.sqrt(vx * vx + vy * vy)
                        if slen > 0.5 then
                            local dot = (vx / slen) * prev_dx + (vy / slen) * prev_dy
                            if dot > 0.25 and dot > next_dot then
                                next_dot = dot
                                next_id = lid
                                next_step = slen
                            end
                        end
                    end
                end
                if not next_id then break end
                local nxt = nodes[next_id]
                local vx = nxt.pos.x - cur.pos.x
                local vy = nxt.pos.y - cur.pos.y
                local slen = math.sqrt(vx * vx + vy * vy)
                if slen > 0.5 then
                    prev_dx, prev_dy = vx / slen, vy / slen
                end
                visited[tostring(next_id)] = true
                arc = arc + next_step
                cur_id = next_id
                local euclid = dist2d(nxt.pos.x, nxt.pos.y, nodes[start_id].pos.x, nodes[start_id].pos.y)
                local score = -math.abs(euclid - target_dist)
                if euclid >= target_dist * 0.80 and euclid <= target_dist * 1.35 and score > best_score then
                    best_score = score
                    best_id = next_id
                end
                if arc >= target_dist * 1.40 then break end
            end
            if best_id ~= start_id then
                local sp = nodes[start_id].pos
                local ep = nodes[best_id].pos
                out = {{
                    source = "navgraph_walk",
                    start = {{sp.x, sp.y, sp.z}},
                    target = {{ep.x, ep.y, ep.z}},
                    start_node = tostring(start_id),
                    target_node = tostring(best_id),
                    euclid_m = dist2d(ep.x, ep.y, sp.x, sp.y),
                }}
                return jsonEncode(out)
            end
        end
    end
    return jsonEncode(out)
    """
    with contextlib.suppress(Exception):
        raw = mcp.call_tool("run_lua", {"code": lua})
        parsed = json.loads(raw) if raw else {}
        if isinstance(parsed, dict) and parsed.get("start") and parsed.get("target"):
            sp = parsed["start"]
            tp = parsed["target"]
            p_a = (float(sp[0]), float(sp[1]), _query_surface_z(mcp, float(sp[0]), float(sp[1]), float(sp[2])))
            p_b = (float(tp[0]), float(tp[1]), _query_surface_z(mcp, float(tp[0]), float(tp[1]), float(tp[2])))
            return {
                "source": str(parsed.get("source", "navgraph")),
                "snapped_to_navgraph": True,
                "start": p_a,
                "target": p_b,
                "actual_distance_m": round(math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1]), 2),
                "start_node": parsed.get("start_node"),
                "target_node": parsed.get("target_node"),
            }

    p_a = (rx, ry, _query_surface_z(mcp, rx, ry, poly.z_hint))
    bx, by = rx + fwd_x * float(distance_m), ry + fwd_y * float(distance_m)
    p_b = (bx, by, _query_surface_z(mcp, bx, by, poly.z_hint))
    return {
        "source": "heading_projection_fallback",
        "snapped_to_navgraph": False,
        "start": p_a,
        "target": p_b,
        "actual_distance_m": round(math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1]), 2),
    }


def _place_vehicle_facing_target(
    mcp: BeamNgMcpClient,
    start: tuple[float, float, float],
    target: tuple[float, float, float],
) -> None:
    """Place vehicle on surface at ``start`` and verify ``getDirectionVector()`` points toward ``target``."""
    dx = float(target[0]) - float(start[0])
    dy = float(target[1]) - float(start[1])
    lua_place = f"""
    local d = castRayStatic(vec3({start[0]}, {start[1]}, 500), vec3(0, 0, -1), 600)
    local z = (d and d > 0) and (500 - d + 0.45) or {float(start[2]) + 0.5}
    local v = be:getPlayerVehicle(0)
    if v then
        local dir = vec3({dx}, {dy}, 0):normalized()
        local q = quatFromDir(dir, vec3(0,0,1))
        v:setPosRot({start[0]}, {start[1]}, z, q.x, q.y, q.z, q.w)
        v:resetBrokenFlexMesh()
    end
    return "ok"
    """
    lua_verify = f"""
    local v = be:getPlayerVehicle(0)
    if v then
        local dir = vec3({dx}, {dy}, 0):normalized()
        local fwd = v:getDirectionVector()
        if fwd and (fwd.x * dir.x + fwd.y * dir.y) < 0 then
            local p = v:getPosition()
            local q2 = quatFromDir(vec3(-dir.x, -dir.y, 0), vec3(0,0,1))
            v:setPosRot(p.x, p.y, p.z, q2.x, q2.y, q2.z, q2.w)
            v:resetBrokenFlexMesh()
            return "flipped"
        end
    end
    return "aligned"
    """
    with contextlib.suppress(Exception):
        mcp.call_tool("run_lua", {"code": lua_place})
        time.sleep(0.25)
        mcp.call_tool("run_lua", {"code": lua_verify})
        time.sleep(0.55)


def run_two_way_drive_check(
    mcp: BeamNgMcpClient,
    *,
    poly: P9Polygon,
    t0: float,
    distance_m: float = 180.0,
    speed_ms: float = 12.0,
    max_time_s: float = 60.0,
) -> dict[str, Any]:
    """Run clean forward (``fwd``) and reverse (``rev``) AI drives across a P9 corridor."""
    endpoints = _snap_two_way_corridor_endpoints(mcp, poly, distance_m=distance_m)
    p_a = endpoints["start"]
    p_b = endpoints["target"]
    actual_dist_m = float(endpoints["actual_distance_m"])
    eff_max_time_s = max(float(max_time_s), (actual_dist_m / max(4.0, float(speed_ms))) * 2.5 + 15.0)

    legs: dict[str, Any] = {}
    reached_flags: list[bool] = []
    damage_values: list[float] = []
    for direction, start, target in (("fwd", p_a, p_b), ("rev", p_b, p_a)):
        perf_samples: list[dict[str, Any]] = []
        _place_vehicle_facing_target(mcp, start, target)
        _start_frame_dt_recorder(mcp)
        leg_res = run_drive_leg(
            mcp,
            name=f"{poly.polygon_id}_{direction}",
            start=start,
            target=target,
            speed_ms=speed_ms,
            max_time_s=eff_max_time_s,
            perf_samples=perf_samples,
            t0=t0,
            teleport_to_start=False,
        )
        dt_stats = stop_frame_dt_recorder_with_histogram(mcp)
        leg_reached = bool(leg_res.get("reached_target"))
        raw_dmg = leg_res.get("damage_sum", 0.0)
        leg_dmg = float(raw_dmg) if isinstance(raw_dmg, (int, float)) else 0.0
        reached_flags.append(leg_reached)
        damage_values.append(leg_dmg)
        legs[direction] = {
            "drive": leg_res,
            "reached_target": leg_reached,
            "damage_sum": leg_dmg,
            "frame_dt_stats": dt_stats,
            "perf_summary": summarize_samples(perf_samples),
        }
    return {
        "polygon_id": poly.polygon_id,
        "distance_m": float(distance_m),
        "actual_distance_m": actual_dist_m,
        "speed_ms": float(speed_ms),
        "max_time_s": round(eff_max_time_s, 1),
        "endpoint_source": endpoints["source"],
        "snapped_to_navgraph": bool(endpoints["snapped_to_navgraph"]),
        "start_xy": [round(p_a[0], 2), round(p_a[1], 2)],
        "target_xy": [round(p_b[0], 2), round(p_b[1], 2)],
        "all_reached_target": all(reached_flags) if reached_flags else False,
        "max_damage_sum": round(max(damage_values), 2) if damage_values else 0.0,
        "zero_damage": all(d == 0.0 for d in damage_values),
        "legs": legs,
    }


def run_lod_proximity_check(
    mcp: BeamNgMcpClient,
    *,
    poly: P9Polygon,
    level_id: str,
    screenshot_dir: Path,
    t0: float,
    distances_m: Sequence[float] = (50.0, 150.0, 400.0),
    time_of_day: float = 0.24,
    commit: str | None = None,
    seed: Any = None,
) -> dict[str, Any]:
    """Step camera from near to far (50/150/400 m) to verify LOD stability & pop-in."""
    eff_commit = commit or _resolve_git_commit()
    out_dir = screenshot_dir / "lod_proximity" / level_id
    out_dir.mkdir(parents=True, exist_ok=True)
    rad = math.radians(poly.heading_deg)
    fwd_x, fwd_y = math.cos(rad), math.sin(rad)
    fx, fy = poly.focus_xy
    gz_tgt = _query_surface_z(mcp, fx, fy, poly.z_hint)

    steps: list[dict[str, Any]] = []
    with contextlib.suppress(Exception):
        mcp.call_tool("toggle_ui", {"show": False})
    for dist_m in distances_m:
        cx = fx - fwd_x * float(dist_m)
        cy = fy - fwd_y * float(dist_m)
        gz_cam = _query_surface_z(mcp, cx, cy, poly.z_hint)
        height_m = max(1.5, float(dist_m) * 0.08)
        cam_pos = (cx, cy, gz_cam + height_m)
        tgt_pos = (fx, fy, gz_tgt + 2.0)
        look_at(mcp, cam_pos, tgt_pos, fov=62.0)
        time.sleep(0.85)
        tel = sample_live_telemetry(mcp, t0)
        fname = f"{poly.polygon_id}_lod_{int(round(dist_m))}m.png"
        saved = snap_screenshot(mcp, out_dir, fname, f"{level_id} [lod] {poly.polygon_id} @ {dist_m:.0f}m")
        steps.append(
            {
                "distance_m": float(dist_m),
                "shot": build_shot_metadata(
                    pose_id=f"lod_{int(round(dist_m))}m",
                    kind="lod_proximity",
                    cam_pos=cam_pos,
                    target_pos=tgt_pos,
                    heading_deg=poly.heading_deg,
                    fov=62.0,
                    height_m=height_m,
                    time_of_day=time_of_day,
                    level_id=level_id,
                    commit=eff_commit,
                    seed=seed,
                    screenshot=fname if saved else None,
                ),
                "fps_inst": tel.get("fps_inst"),
                "terrain_draw_calls": tel.get("terrain_draw_calls"),
            }
        )
    with contextlib.suppress(Exception):
        mcp.call_tool("toggle_ui", {"show": True})
    return {
        "polygon_id": poly.polygon_id,
        "distances_m": [float(d) for d in distances_m],
        "steps": steps,
    }


def _resolve_level_paths(
    level_id: str,
    user_dir: Path,
    config_path: Path | None,
) -> tuple[Path | None, Path | None, Path | None]:
    build_dir = REPO_ROOT / "build" / "levels" / level_id
    installed_dir = user_dir / "levels" / level_id
    target_dir = build_dir if build_dir.is_dir() else (installed_dir if installed_dir.is_dir() else None)

    zip_path = REPO_ROOT / "build" / f"{level_id}.zip"
    if not zip_path.is_file():
        alt_zip = user_dir / "mods" / f"{level_id}.zip"
        zip_path = alt_zip if alt_zip.is_file() else None

    cfg_path = config_path
    if cfg_path is None:
        cand = REPO_ROOT / "configs" / ("golden_sector.yaml" if level_id == "ivanovo_golden_sector" else f"{level_id}.yaml")
        if cand.is_file():
            cfg_path = cand
    return target_dir, zip_path, cfg_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RusNG Road System V1 P8/P9 QA & IR visualizer.")
    parser.add_argument(
        "--mode",
        choices=("offline-audit", "inspect-ir", "polygons-live", "live", "all", "compare"),
        default="offline-audit",
        help="Execution mode (use --dry-run to validate offline without BeamNG, or --mode live for fast live check)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Alias for offline audit + IR inspection without BeamNG")
    parser.add_argument("--inspect-ir", action="store_true", help="Emit per-polygon SVG + JSON IR visualizations")
    parser.add_argument("--level", default="ivanovo_shuya_v2", help="Target BeamNG level ID")
    parser.add_argument("--level-dir", type=Path, default=None, help="Explicit path to built level directory")
    parser.add_argument("--config", type=Path, default=None, help="Project YAML config path")
    parser.add_argument("--polygons-json", type=Path, default=None, help="Optional JSON overriding P9 polygons")
    parser.add_argument("--polygon", action="append", default=[], help="Filter to specific polygon_id(s)")
    parser.add_argument("--with-osm", action="store_true", help="Include OSM PBF extraction during offline/IR audit")
    parser.add_argument("--osm-pbf", type=Path, default=None, help="Optional explicit .osm.pbf path")
    parser.add_argument("--out", type=Path, default=None, help="Output report JSON path")
    parser.add_argument("--ir-out-dir", type=Path, default=REPO_ROOT / "build" / "qa_road_system_ir")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_ARCH_V1_BASELINE, help="Baseline JSON for --mode compare")
    parser.add_argument("--after", type=Path, default=None, help="Candidate JSON for --mode compare")
    parser.add_argument("--user-dir", type=Path, default=DEFAULT_USER_DIR)
    parser.add_argument("--beamng-exe", type=Path, default=DEFAULT_BEAMNG_EXE)
    parser.add_argument("--mcp-url", default=DEFAULT_MCP_URL)
    parser.add_argument("--vehicle", default="etk800")
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--no-restart", action="store_true")
    parser.add_argument("--roundtrip", action="store_true")
    parser.add_argument("--no-spin", action="store_true")
    parser.add_argument("--no-stabilization", action="store_true", help="Skip 3-regime stabilization drives in live/all modes")
    parser.add_argument("--warmup-s", type=float, default=2.5, help="Post-teleport camera settling warmup seconds per P9 zone")
    parser.add_argument("--multi-heading", action="store_true", help="Include 4 cardinal heading poses per P9 polygon")
    parser.add_argument("--load-timeout", type=float, default=240.0)
    parser.add_argument("--screenshot-dir", type=Path, default=REPO_ROOT / "docs" / "benchmarks" / "screenshots")
    parser.add_argument("--keep-running", action="store_true")
    parser.add_argument(
        "--stock-reference",
        action="store_true",
        help="Capture matched driver-eye urban reference scenes on stock BeamNG level(s)",
    )
    parser.add_argument(
        "--stock-levels",
        nargs="+",
        default=["east_coast_usa"],
        help="Stock level ID(s) for --stock-reference (e.g. east_coast_usa west_coast_usa)",
    )
    parser.add_argument(
        "--signal-cycle",
        action="store_true",
        help="Poll core_trafficSignals state and snap 5 sequential frames across ~32s",
    )
    parser.add_argument(
        "--signal-target",
        default="p9_ivanovo_junction",
        help="Target polygon_id for --signal-cycle (default: p9_ivanovo_junction)",
    )
    parser.add_argument(
        "--night-test",
        action="store_true",
        help="Set time_of_day=0.50 (wait 2.0s for nightLights), snap frames + short drive + FPS, restore 0.24",
    )
    parser.add_argument(
        "--two-way-drive",
        action="store_true",
        help="Run two-way (fwd + rev) AI corridor drive check on first active P9 polygon",
    )
    parser.add_argument(
        "--lod-check",
        action="store_true",
        help="Run near-to-far (50/150/400 m) LOD proximity screenshot & draw-call check",
    )
    parser.add_argument(
        "--time-of-day",
        type=float,
        default=0.24,
        help="Target time_of_day metadata / environment setting (default: 0.24)",
    )
    args = parser.parse_args(argv)

    polygons = load_p9_polygons(args.polygons_json)
    if args.polygon:
        wanted = set(args.polygon)
        polygons = [p for p in polygons if p.polygon_id in wanted]
        if not polygons:
            raise SystemExit(f"No matching P9 polygons for {sorted(wanted)}")

    if args.mode == "compare":
        if args.after is None:
            raise SystemExit("--after is required for --mode compare")
        out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / "road_system_v1_comparison.json")
        ensure_safe_output_path(out_path)
        cmp_res = compare_road_system_reports(args.baseline, args.after)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(cmp_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(cmp_res, indent=2, ensure_ascii=False))
        return 0 if cmp_res["all_gates_passed"] else 2

    target_dir, zip_path, cfg_path = _resolve_level_paths(args.level, args.user_dir, args.config)
    if args.level_dir is not None:
        target_dir = args.level_dir

    has_targeted_live = bool(args.signal_cycle or args.night_test or args.two_way_drive or args.lod_check)
    if args.dry_run:
        effective_mode = "offline-audit"
    elif args.mode == "offline-audit" and args.stock_reference and not has_targeted_live:
        effective_mode = "stock-reference"
    elif args.mode == "offline-audit" and has_targeted_live:
        effective_mode = "targeted-live"
    else:
        effective_mode = args.mode

    if args.inspect_ir or effective_mode == "inspect-ir":
        ir_summary = inspect_polygons_ir(
            polygons,
            out_dir=args.ir_out_dir,
            config_path=cfg_path,
            level_dir=target_dir,
            osm_pbf=args.osm_pbf,
            with_osm=bool(args.with_osm or effective_mode == "inspect-ir"),
        )
        print(f"IR_VISUALS_WRITTEN: {args.ir_out_dir} ({len(ir_summary['polygons'])} polygons)", flush=True)
        if effective_mode == "inspect-ir" and not args.dry_run:
            return 0

    if effective_mode == "offline-audit":
        out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / f"{args.level}_road_system_offline.json")
        ensure_safe_output_path(out_path)
        static_budget = inspect_static_budget(args.level, target_dir, zip_path)
        ext_static = inspect_extended_static(target_dir)
        road_static = inspect_road_system_static(target_dir, polygons) if (target_dir and target_dir.is_dir()) else {}
        cov = (
            audit_level_coverage(
                args.level,
                target_dir,
                [polygon_to_visual_zone(p) for p in polygons],
                config_path=cfg_path,
                with_osm=bool(args.with_osm),
            )
            if (target_dir and target_dir.is_dir())
            else {}
        )
        level_items_preview = _iter_level_items(target_dir) if (target_dir and target_dir.is_dir()) else None
        poses_preview = {
            p.polygon_id: [
                asdict(cp)
                for cp in build_p9_camera_poses(
                    p,
                    level_items=level_items_preview,
                    include_multi_heading=bool(args.multi_heading),
                )
            ]
            for p in polygons
        }
        report = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "level_id": args.level,
            "mode": "dry-run" if args.dry_run else "offline-audit",
            "p9_polygons": [asdict(p) for p in polygons],
            "p9_camera_poses_preview": poses_preview,
            "asphalt_edge_materials": inspect_asphalt_edge_groundmodels(target_dir),
            "static_budget": asdict(static_budget),
            "extended_static": ext_static,
            "road_system_static": road_static,
            "coverage_audit": cov,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(anonymize_obj(report, args.user_dir, args.beamng_exe), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"OFFLINE_REPORT_WRITTEN: {out_path}", flush=True)
        return 0

    if effective_mode == "stock-reference":
        out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / "stock_reference.json")
        ensure_safe_output_path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        bridge = BeamNgBridgeClient()
        health = bridge.get("/health", timeout=5.0)
        if not health.get("ok"):
            raise RuntimeError(
                "BeamNG Host Bridge is offline at http://127.0.0.1:29300; "
                "start `scripts/beamng_host_bridge.py serve` on host."
            )
        stock_res = run_stock_reference_capture(
            bridge,
            stock_levels=args.stock_levels,
            screenshot_dir=args.screenshot_dir,
            mcp_url=args.mcp_url,
            vehicle=args.vehicle,
            load_timeout=args.load_timeout,
            no_restart=bool(args.no_restart),
            height_m=1.5,
            fov=62.0,
            time_of_day=float(args.time_of_day),
        )
        if not args.keep_running:
            with contextlib.suppress(Exception):
                bridge.post("/beamng/stop", timeout=20.0)
            time.sleep(1.0)
        out_path.write_text(
            json.dumps(anonymize_obj(stock_res, args.user_dir, args.beamng_exe), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"STOCK_REFERENCE_WRITTEN: {out_path}", flush=True)
        return 0

    # Live modes: polygons-live / live / all / targeted-live
    out_path = args.out or (REPO_ROOT / "docs" / "benchmarks" / f"{args.level}_road_system_live.json")
    ensure_safe_output_path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bridge = BeamNgBridgeClient()
    health = bridge.get("/health", timeout=5.0)
    if not health.get("ok"):
        raise RuntimeError(
            "BeamNG Host Bridge is offline at http://127.0.0.1:29300; "
            "start `scripts/beamng_host_bridge.py serve` on host or run `--dry-run`."
        )

    if target_dir is None or not target_dir.is_dir():
        raise FileNotFoundError(f"Level directory not found for {args.level}")

    eff_commit = _resolve_git_commit()
    eff_seed = _resolve_level_seed(cfg_path, target_dir)
    static_budget = inspect_static_budget(args.level, target_dir, zip_path)
    ext_static = inspect_extended_static(target_dir)
    road_static = inspect_road_system_static(target_dir, polygons)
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

    cold_settle_s = 12.0 if args.cold else 2.5
    time.sleep(cold_settle_s)
    with contextlib.suppress(Exception):
        mcp.call_tool("set_ui_state", {"route": "play"})
        time.sleep(0.5)

    active_polys = [p for p in polygons if args.level in p.level_ids] or polygons
    scene_info: dict[str, Any] = {}
    zfighting_audit: dict[str, Any] = {}
    surface_probes: list[Any] = []
    asphalt_edge_probes: dict[str, Any] = {}
    navgraph_probes: list[Any] = []
    end_to_end_path: dict[str, Any] = {}
    p9_zones: dict[str, Any] = {}
    stabilization_data: dict[str, Any] | None = None

    if effective_mode in ("polygons-live", "live", "all"):
        scene_info = probe_scene_lua(mcp)
        zfighting_audit = probe_zfighting_and_materials(mcp)
        plan = discover_p152_waypoints(mcp, "regression" if args.level == "ivanovo_golden_sector" else "p2", scene_info)
        surface_probes = probe_surface_and_double_collision(mcp, plan["probe_points"])
        asphalt_edge_probes = probe_asphalt_edge_groundmodels(mcp, active_polys, level_dir=target_dir)
        navgraph_probes = probe_navgraph_points(mcp, plan["navgraph_anchors"])
        end_to_end_path = probe_end_to_end_nav_path(mcp, plan["navgraph_anchors"])

        level_items = _iter_level_items(target_dir)
        p9_zones = run_p9_zone_visual_and_perf(
            mcp,
            level_id=args.level,
            polygons=polygons,
            screenshot_dir=args.screenshot_dir,
            phase="road_system_v1",
            t0=t0,
            spin_stress=not args.no_spin,
            warmup_s=args.warmup_s,
            level_items=level_items,
            include_multi_heading=bool(args.multi_heading),
            time_of_day=float(args.time_of_day),
            commit=eff_commit,
            seed=eff_seed,
        )

        if effective_mode in ("live", "all") and not args.no_stabilization:
            stabilization_data = run_stabilization_suite(
                mcp,
                level_id=args.level,
                t0=t0,
                run_roundtrip=bool(args.roundtrip) if effective_mode == "all" else False,
            )

    signal_cycle_data: dict[str, Any] | None = None
    if args.signal_cycle:
        sig_poly = next((p for p in polygons if p.polygon_id == args.signal_target), None)
        if sig_poly is None:
            all_polys = load_p9_polygons(args.polygons_json)
            sig_poly = next((p for p in all_polys if p.polygon_id == args.signal_target), active_polys[0])
        signal_cycle_data = run_signal_cycle_probe(
            mcp,
            poly=sig_poly,
            level_id=args.level,
            screenshot_dir=args.screenshot_dir,
            time_of_day=float(args.time_of_day),
            commit=eff_commit,
            seed=eff_seed,
        )

    night_test_data: dict[str, Any] | None = None
    if args.night_test:
        night_test_data = run_night_lighting_test(
            mcp,
            polygons=active_polys,
            level_id=args.level,
            screenshot_dir=args.screenshot_dir,
            t0=t0,
            restore_time=float(args.time_of_day),
            commit=eff_commit,
            seed=eff_seed,
        )

    two_way_drive_data: dict[str, Any] | None = None
    if args.two_way_drive and active_polys:
        two_way_drive_data = run_two_way_drive_check(
            mcp,
            poly=active_polys[0],
            t0=t0,
        )

    lod_proximity_data: dict[str, Any] | None = None
    if args.lod_check and active_polys:
        lod_proximity_data = run_lod_proximity_check(
            mcp,
            poly=active_polys[0],
            level_id=args.level,
            screenshot_dir=args.screenshot_dir,
            t0=t0,
            time_of_day=float(args.time_of_day),
            commit=eff_commit,
            seed=eff_seed,
        )

    stock_ref_data: dict[str, Any] | None = None
    if args.stock_reference:
        stock_ref_data = run_stock_reference_capture(
            bridge,
            stock_levels=args.stock_levels,
            screenshot_dir=args.screenshot_dir,
            mcp_url=args.mcp_url,
            vehicle=args.vehicle,
            load_timeout=args.load_timeout,
            no_restart=False,
            height_m=1.5,
            fov=62.0,
            time_of_day=float(args.time_of_day),
            t0=t0,
        )

    if not args.keep_running:
        with contextlib.suppress(Exception):
            bridge.post("/beamng/stop", timeout=20.0)
        time.sleep(1.0)

    log_summary = classify_beamng_log(args.user_dir / "beamng.log", args.user_dir, args.beamng_exe)
    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "level_id": args.level,
        "commit": eff_commit,
        "seed": eff_seed,
        "time_of_day": float(args.time_of_day),
        "mode": effective_mode,
        "vehicle": args.vehicle,
        "wall_load_to_ready_s": wall_ready_s,
        "cold_boot_settle_s": cold_settle_s,
        "settings": settings_info,
        "nvidia_smi_baseline": nv_baseline,
        "static_budget": asdict(static_budget),
        "extended_static": ext_static,
        "road_system_static": road_static,
        "p9_polygons": [asdict(p) for p in polygons],
        "scene_probe": scene_info,
        "zfighting_and_materials": zfighting_audit,
        "surface_collision_probes": surface_probes,
        "asphalt_edge_probes": asphalt_edge_probes,
        "navgraph_probes": navgraph_probes,
        "end_to_end_nav_path": end_to_end_path,
        "p9_zones_live": p9_zones,
        "stabilization": stabilization_data,
        "signal_cycle": signal_cycle_data,
        "night_test": night_test_data,
        "two_way_drive": two_way_drive_data,
        "lod_proximity": lod_proximity_data,
        "stock_reference": stock_ref_data,
        "log_metrics": log_summary,
    }
    out_path.write_text(
        json.dumps(anonymize_obj(report, args.user_dir, args.beamng_exe), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"LIVE_REPORT_WRITTEN: {out_path}", flush=True)

    if effective_mode in ("polygons-live", "live", "all") and args.baseline.is_file():
        cmp_res = compare_road_system_reports(args.baseline, out_path)
        cmp_out = out_path.with_name(out_path.stem + "_comparison.json")
        ensure_safe_output_path(cmp_out)
        cmp_out.write_text(json.dumps(cmp_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"COMPARISON_WRITTEN: {cmp_out} (passed={cmp_res['all_gates_passed']})", flush=True)
        return 0 if cmp_res["all_gates_passed"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
