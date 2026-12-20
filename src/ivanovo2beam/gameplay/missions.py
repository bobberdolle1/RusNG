"""Procedural BeamNG 0.41 missions & speed traps from ``WorldFeatureIR`` + ``RoadNetworkIR``.

Generates:
- Taxi routes between real-address ``WorldFeatureIR`` records.
- Cargo/shop delivery missions linking provider & receiver facilities.
- Rural gravel rally stages from unpaved ``RoadSegmentIR`` chains.
- Speed-camera and red-light-camera ``BeamNGTrigger`` records (with optional
  fine toggle) matching BeamNG 0.41 ``west_coast_usa.zip`` schemas.
"""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ivanovo2beam.beamng.level import stable_uuid
from ivanovo2beam.gameplay.facilities import classify_facility_kind

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ivanovo2beam.roads.semantics import RoadNetworkIR, RoadSegmentIR
    from ivanovo2beam.world_ir import WorldFeatureIR, WorldFeatureRegistry

__all__ = [
    "SPEED_TRAP_TRIGGER_GROUP",
    "build_delivery_routes",
    "build_rally_stages",
    "build_speed_traps",
    "build_taxi_routes",
    "export_gameplay_missions",
]

SPEED_TRAP_TRIGGER_GROUP = "rusng_speed_traps"

_UNPAVED_SURFACES = frozenset(
    {
        "compacted",
        "dirt",
        "earth",
        "fine_gravel",
        "grass",
        "gravel",
        "ground",
        "mud",
        "pebblestone",
        "sand",
        "unpaved",
    }
)
_MAJOR_HIGHWAYS = frozenset({"motorway", "trunk", "primary", "secondary", "tertiary"})


def _dist2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _rotation_matrix_from_heading(dx: float, dy: float) -> list[float]:
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    c = dx / length
    s = dy / length
    return [
        round(c, 6),
        round(-s, 6),
        0.0,
        round(s, 6),
        round(c, 6),
        0.0,
        0.0,
        0.0,
        1.0,
    ]


def _address_label(feat: WorldFeatureIR) -> str:
    if feat.address.get("label"):
        return feat.address["label"]
    street = feat.address.get("street", "").strip()
    house = feat.address.get("housenumber", "").strip() or feat.address.get("house", "").strip()
    if street and house:
        return f"{street}, {house}"
    if street:
        return street
    return feat.name.strip()


def _nearest_segment(road_ir: RoadNetworkIR | None, xy: tuple[float, float]) -> RoadSegmentIR | None:
    if road_ir is None or not road_ir.segments:
        return None
    best_seg: RoadSegmentIR | None = None
    best_d = float("inf")
    for seg in road_ir.segments:
        if not seg.drivable or len(seg.points_xy) == 0:
            continue
        p0 = seg.points_xy[0]
        p1 = seg.points_xy[-1]
        d = min(_dist2d(xy, (float(p0[0]), float(p0[1]))), _dist2d(xy, (float(p1[0]), float(p1[1]))))
        if d < best_d:
            best_d = d
            best_seg = seg
    return best_seg


def _shortest_path_length(
    road_ir: RoadNetworkIR | None,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
) -> tuple[float, str, list[str]]:
    """Estimate route distance using BFS over ``RoadNetworkIR.adjacency``.

    Falls back honestly to Euclidean distance with ``routing_mode="direct"`` if
    no connected road graph path exists.
    """
    direct = _dist2d(start_xy, end_xy)
    if road_ir is None or not road_ir.adjacency:
        return direct, "direct", []

    s_seg = _nearest_segment(road_ir, start_xy)
    e_seg = _nearest_segment(road_ir, end_xy)
    if s_seg is None or e_seg is None:
        return direct, "direct", []
    if s_seg.segment_id == e_seg.segment_id:
        return max(direct, s_seg.length_m * 0.5), "graph", [s_seg.segment_id]

    start_node = s_seg.start_node_id
    target_nodes = {e_seg.start_node_id, e_seg.end_node_id}
    queue: deque[tuple[int, list[str], float]] = deque([(start_node, [], 0.0)])
    visited = {start_node}
    expansions = 0
    while queue and expansions < 4000:
        node, path, dist_m = queue.popleft()
        expansions += 1
        if node in target_nodes:
            return max(dist_m, direct), "graph", path
        for seg_id in road_ir.adjacency.get(node, ()):
            seg = road_ir.segments_by_id.get(seg_id)
            if seg is None or not seg.drivable:
                continue
            nxt = seg.end_node_id if seg.start_node_id == node else seg.start_node_id
            if nxt in visited:
                continue
            visited.add(nxt)
            queue.append((nxt, [*path, seg_id], dist_m + seg.length_m))

    return direct, "direct", []


def _base_mission_info(
    *,
    level_id: str,
    mission_type: str,
    mission_id: str,
    title: str,
    description: str,
    start_pos: list[float],
    target_pos: list[float],
    gold_time: float,
    silver_time: float,
    bronze_time: float,
    extra_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mission_dir = f"/gameplay/missions/{level_id}/{mission_type}/{mission_id}/"
    mtd: dict[str, Any] = {
        "autoCouple": False,
        "availableTime": 60,
        "bronzeScore": 1,
        "bronzeTime": round(bronze_time, 1),
        "exactScore": 1,
        "goldScore": 1,
        "goldTime": round(gold_time, 1),
        "graceTime": 5,
        "graceTimeActive": False,
        "minSpeed": 20,
        "presetRouteActive": False,
        "routeDrivabilityCutoff": 0.8,
        "showDistance": True,
        "showRoute": True,
        "showTimer": True,
        "silverScore": 1,
        "silverTime": round(silver_time, 1),
        "targetPos": [round(v, 3) for v in target_pos],
        "targetRot": [0.0, 0.0, 0.0, 1.0],
        "targetScl": 4.5,
        "timeLimitActive": False,
        "visibleWaypoints": False,
    }
    if extra_data:
        mtd.update(extra_data)

    return {
        "id": mission_id,
        "author": "RusNG",
        "additionalAttributes": {"difficulty": "medium"},
        "careerSetup": {
            "defaultStarKeys": ["justFinishTimeSpare", "justFinishTime", "justFinish"],
            "showInFreeroam": True,
            "skill": "(none)",
            "starOutroTexts": {},
            "starRewards": {},
            "starsActive": {
                "justFinish": True,
                "justFinishTime": True,
                "justFinishTimeSpare": True,
            },
        },
        "customAdditionalAttributes": {},
        "description": description,
        "devMission": False,
        "grouping": {"id": "", "label": ""},
        "isAvailableAsScenario": True,
        "layers": [
            {
                "dir": mission_dir,
                "fixed": True,
                "isMissionFolderDir": True,
                "isMissionTypeDir": False,
            },
            {
                "dir": f"/gameplay/missionTypes/{mission_type}/",
                "fixed": True,
                "isMissionFolderDir": False,
                "isMissionTypeDir": True,
            },
        ],
        "missionType": mission_type,
        "missionTypeData": mtd,
        "name": title,
        "retryBehaviour": "infiniteRetries",
        "setupModules": {
            "environment": {"enabled": False},
            "traffic": {"enabled": True},
            "vehicles": {"enabled": False},
        },
        "startCondition": {"type": "automatic"},
        "startTrigger": {
            "level": level_id,
            "pos": [round(v, 3) for v in start_pos],
            "radius": 4.5,
            "rot": [0.0, 0.0, 0.0, 1.0],
            "type": "coordinates",
        },
    }


def build_taxi_routes(
    features: WorldFeatureRegistry | Iterable[WorldFeatureIR],
    *,
    road_ir: RoadNetworkIR | None = None,
    level_id: str = "rusng",
    min_distance_m: float = 200.0,
    max_routes: int = 12,
) -> list[dict[str, Any]]:
    """Build procedural taxi routes between real-address ``WorldFeatureIR`` records."""
    addressed = sorted(
        (f for f in features if _address_label(f)),
        key=lambda f: f.stable_id,
    )
    if len(addressed) < 2 or max_routes <= 0:
        return []

    routes: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for i, origin in enumerate(addressed):
        for dest in addressed[i + 1 :]:
            if len(routes) >= max_routes:
                return routes
            pair = (origin.stable_id, dest.stable_id)
            if pair in seen_pairs:
                continue
            straight = _dist2d(origin.world_xy, dest.world_xy)
            if straight < min_distance_m:
                continue
            seen_pairs.add(pair)
            dist_m, routing_mode, seg_ids = _shortest_path_length(
                road_ir, origin.world_xy, dest.world_xy
            )
            gold_t = max(30.0, dist_m / 12.5)  # ~45 km/h urban target
            origin_addr = _address_label(origin)
            dest_addr = _address_label(dest)
            mission_id = f"rusng-taxi-{len(routes) + 1:03d}"
            routes.append(
                _base_mission_info(
                    level_id=level_id,
                    mission_type="arrive",
                    mission_id=mission_id,
                    title=f"Taxi: {origin_addr} -> {dest_addr}",
                    description=f"Passenger pickup at {origin_addr} and drop-off at {dest_addr}.",
                    start_pos=[origin.world_xy[0], origin.world_xy[1], origin.z],
                    target_pos=[dest.world_xy[0], dest.world_xy[1], dest.z],
                    gold_time=gold_t,
                    silver_time=gold_t * 1.25,
                    bronze_time=gold_t * 1.6,
                    extra_data={
                        "originStableId": origin.stable_id,
                        "destinationStableId": dest.stable_id,
                        "originAddress": origin_addr,
                        "destinationAddress": dest_addr,
                        "distanceM": round(dist_m, 1),
                        "routingMode": routing_mode,
                        "routeSegmentIds": seg_ids,
                        "gameplayCategory": "taxi",
                    },
                )
            )
    return routes


def build_delivery_routes(
    features: WorldFeatureRegistry | Iterable[WorldFeatureIR],
    *,
    road_ir: RoadNetworkIR | None = None,
    level_id: str = "rusng",
    min_distance_m: float = 150.0,
    max_routes: int = 16,
) -> list[dict[str, Any]]:
    """Build cargo/shop/AZS delivery missions linking real ``WorldFeatureIR`` records."""
    all_feats = sorted(features, key=lambda f: f.stable_id)
    providers = [f for f in all_feats if classify_facility_kind(f) in {"warehouse", "industrial"}]
    receivers = [f for f in all_feats if classify_facility_kind(f) in {"shop", "fuel"}]
    if not providers or not receivers or max_routes <= 0:
        return []

    routes: list[dict[str, Any]] = []
    for origin in providers:
        for dest in receivers:
            if len(routes) >= max_routes:
                return routes
            if origin.stable_id == dest.stable_id:
                continue
            if _dist2d(origin.world_xy, dest.world_xy) < min_distance_m:
                continue
            dist_m, routing_mode, seg_ids = _shortest_path_length(
                road_ir, origin.world_xy, dest.world_xy
            )
            gold_t = max(45.0, dist_m / 11.0)
            cargo_type = "fuel" if classify_facility_kind(dest) == "fuel" else "shopSupplies"
            mission_id = f"rusng-delivery-{len(routes) + 1:03d}"
            routes.append(
                _base_mission_info(
                    level_id=level_id,
                    mission_type="delivery",
                    mission_id=mission_id,
                    title=f"Delivery: {origin.name or origin.stable_id} -> {dest.name or dest.stable_id}",
                    description=f"Deliver {cargo_type} from {origin.stable_id} to {dest.stable_id}.",
                    start_pos=[origin.world_xy[0], origin.world_xy[1], origin.z],
                    target_pos=[dest.world_xy[0], dest.world_xy[1], dest.z],
                    gold_time=gold_t,
                    silver_time=gold_t * 1.25,
                    bronze_time=gold_t * 1.55,
                    extra_data={
                        "originStableId": origin.stable_id,
                        "destinationStableId": dest.stable_id,
                        "cargoType": cargo_type,
                        "distanceM": round(dist_m, 1),
                        "routingMode": routing_mode,
                        "routeSegmentIds": seg_ids,
                        "showRouteToTrailer": True,
                    },
                )
            )
    return routes


def build_rally_stages(
    road_ir: RoadNetworkIR,
    *,
    level_id: str = "rusng",
    min_stage_length_m: float = 300.0,
    max_stages: int = 6,
) -> list[dict[str, Any]]:
    """Build rural gravel ``rallyStage`` mission definitions from ``RoadNetworkIR``."""
    gravel_segs = sorted(
        (
            s
            for s in road_ir.segments
            if s.drivable
            and (not s.paved or s.surface.lower() in _UNPAVED_SURFACES or s.highway == "track")
            and len(s.points_xy) >= 2
        ),
        key=lambda s: (-s.length_m, s.segment_id),
    )
    if not gravel_segs or max_stages <= 0:
        return []

    stages: list[dict[str, Any]] = []
    used: set[str] = set()
    for seed in gravel_segs:
        if len(stages) >= max_stages:
            break
        if seed.segment_id in used:
            continue
        chain = [seed]
        used.add(seed.segment_id)
        total_len = seed.length_m

        # Extend greedily forward from seed.end_node_id, then backward from seed.start_node_id
        for direction in ("forward", "backward"):
            cur_node = seed.end_node_id if direction == "forward" else seed.start_node_id
            while total_len < min_stage_length_m * 3.0:
                nxt_seg: RoadSegmentIR | None = None
                for cand_id in road_ir.adjacency.get(cur_node, ()):
                    if cand_id in used:
                        continue
                    cand = road_ir.segments_by_id.get(cand_id)
                    if cand is None or not cand.drivable:
                        continue
                    if cand.paved and cand.surface.lower() not in _UNPAVED_SURFACES and cand.highway != "track":
                        continue
                    nxt_seg = cand
                    break
                if nxt_seg is None:
                    break
                if direction == "forward":
                    chain.append(nxt_seg)
                else:
                    chain.insert(0, nxt_seg)
                used.add(nxt_seg.segment_id)
                total_len += nxt_seg.length_m
                cur_node = nxt_seg.end_node_id if nxt_seg.start_node_id == cur_node else nxt_seg.start_node_id

        if total_len < min_stage_length_m:
            continue

        start_pt = chain[0].points_xy[0]
        start_z = float(chain[0].points_z[0]) if chain[0].points_z is not None else 0.0
        end_pt = chain[-1].points_xy[-1]
        end_z = float(chain[-1].points_z[-1]) if chain[-1].points_z is not None else 0.0
        baseline_t = max(25.0, total_len / 16.0)  # ~58 km/h gravel rally pace
        stage_id = f"rusng-rally-{len(stages) + 1:03d}"
        waypoints = [
            [round(float(seg.points_xy[0][0]), 2), round(float(seg.points_xy[0][1]), 2)]
            for seg in chain
        ]
        waypoints.append([round(float(end_pt[0]), 2), round(float(end_pt[1]), 2)])

        stages.append(
            {
                "id": stage_id,
                "author": "RusNG",
                "additionalAttributes": {"surface": "gravel"},
                "careerSetup": {
                    "defaultStarKeys": ["bronzeTime", "silverTime", "goldTime"],
                    "showInFreeroam": True,
                    "skill": "(none)",
                    "starOutroTexts": {},
                    "starRewards": {},
                    "starsActive": {
                        "bronzePenalty": False,
                        "bronzeTime": True,
                        "goldTime": True,
                        "silverTime": True,
                    },
                },
                "customAdditionalAttributes": {},
                "description": f"Rural gravel rally stage ({round(total_len)} m).",
                "devMission": False,
                "grouping": {"id": "", "label": ""},
                "isAvailableAsScenario": True,
                "layers": [
                    {
                        "dir": f"/gameplay/missions/{level_id}/rallyStage/{stage_id}/",
                        "fixed": True,
                        "isMissionFolderDir": True,
                        "isMissionTypeDir": False,
                    },
                    {
                        "dir": "/gameplay/missionTypes/rallyStage/",
                        "fixed": True,
                        "isMissionFolderDir": False,
                        "isMissionTypeDir": True,
                    },
                ],
                "missionType": "rallyStage",
                "missionTypeData": {
                    "baselineTime": round(baseline_t, 1),
                    "bronzeTime": round(baseline_t * 1.55, 1),
                    "bronzeTimePenalty": 0,
                    "bronzeTimeTotal": round(baseline_t * 1.6, 1),
                    "endScreenText": "",
                    "goldTime": round(baseline_t * 1.05, 1),
                    "goldTimePenalty": 0,
                    "goldTimeTotal": round(baseline_t * 1.05, 1),
                    "justFinishPenalty": 30,
                    "outroTitleText": "missions.missions.rally.endScreen.stageTitle",
                    "silverTime": round(baseline_t * 1.28, 1),
                    "silverTimePenalty": 10,
                    "silverTimeTotal": round(baseline_t * 1.35, 1),
                    "startScreenText": f"Gravel Stage {len(stages) + 1}",
                    "distanceM": round(total_len, 1),
                    "segmentIds": [s.segment_id for s in chain],
                    "waypointsXy": waypoints,
                    "targetPos": [round(float(end_pt[0]), 3), round(float(end_pt[1]), 3), round(end_z, 3)],
                },
                "name": f"Rural Gravel Stage {len(stages) + 1}",
                "retryBehaviour": "infiniteRetries",
                "setupModules": {
                    "environment": {"enabled": False},
                    "traffic": {"enabled": False},
                    "vehicles": {"enabled": False},
                },
                "startCondition": {"type": "automatic"},
                "startTrigger": {
                    "level": level_id,
                    "pos": [round(float(start_pt[0]), 3), round(float(start_pt[1]), 3), round(start_z, 3)],
                    "radius": 5.0,
                    "rot": [0.0, 0.0, 0.0, 1.0],
                    "type": "coordinates",
                },
            }
        )
    return stages


def build_speed_traps(
    road_ir: RoadNetworkIR,
    *,
    level_id: str = "rusng",
    max_speed_cameras: int = 12,
    max_red_light_cameras: int = 8,
    min_spacing_m: float = 250.0,
    fines_enabled: bool = False,
    default_fine_rub: int = 500,
) -> list[dict[str, Any]]:
    """Build BeamNG 0.41 ``BeamNGTrigger`` speed and red-light camera records.

    Matches the exact trigger contract from ``west_coast_usa.zip``:
    - ``speedTrapType="speed"`` with ``speedLimit`` as string in m/s.
    - ``speedTrapType="redLight"`` with ``trafficSignalId`` and ``triggerSpeed="5"``.
    - Optional ``rusngFinesEnabled`` / ``rusngFineRub`` toggle (default ``False``).
    """
    triggers: list[dict[str, Any]] = []
    placed_xy: list[tuple[float, float]] = []

    def _far_enough(xy: tuple[float, float]) -> bool:
        return all(_dist2d(xy, p) >= min_spacing_m for p in placed_xy)

    candidates = sorted(
        (
            s
            for s in road_ir.segments
            if s.drivable and s.highway in _MAJOR_HIGHWAYS and len(s.points_xy) >= 2 and s.length_m >= 60.0
        ),
        key=lambda s: (-s.length_m, s.segment_id),
    )

    for seg in candidates:
        if len(triggers) >= max_speed_cameras:
            break
        if len(seg.points_xy) == 2:
            p_prev = seg.points_xy[0]
            p_next = seg.points_xy[1]
            xy = (
                0.5 * (float(p_prev[0]) + float(p_next[0])),
                0.5 * (float(p_prev[1]) + float(p_next[1])),
            )
            z = (
                0.5 * (float(seg.points_z[0]) + float(seg.points_z[1]))
                if seg.points_z is not None and len(seg.points_z) >= 2
                else 0.0
            )
        else:
            mid_idx = len(seg.points_xy) // 2
            p_mid = seg.points_xy[mid_idx]
            p_prev = seg.points_xy[max(0, mid_idx - 1)]
            p_next = seg.points_xy[min(len(seg.points_xy) - 1, mid_idx + 1)]
            xy = (float(p_mid[0]), float(p_mid[1]))
            z = float(seg.points_z[mid_idx]) if seg.points_z is not None else 0.0
        if not _far_enough(xy):
            continue
        placed_xy.append(xy)
        dx = float(p_next[0] - p_prev[0])
        dy = float(p_next[1] - p_prev[1])
        limit_mps = max(5.0, float(seg.speed_limit_kph or 60.0) / 3.6)
        idx = len(triggers) + 1
        name = f"speedTrapTrigger{idx}"
        triggers.append(
            {
                "name": name,
                "class": "BeamNGTrigger",
                "persistentId": stable_uuid(f"{level_id}:{name}:{seg.segment_id}"),
                "__parent": SPEED_TRAP_TRIGGER_GROUP,
                "position": [round(xy[0], 3), round(xy[1], 3), round(z, 3)],
                "luaFunction": "onBeamNGTrigger",
                "rotationMatrix": _rotation_matrix_from_heading(dx, dy),
                "scale": [round(max(8.0, seg.width_m + 2.0), 3), 9.5, 8.0],
                "speedLimit": f"{limit_mps:.4f}",
                "speedTrapLightName": f"speedTrapLight{idx}",
                "speedTrapType": "speed",
                "rusngSegmentId": seg.segment_id,
                "rusngSpeedLimitKph": round(float(seg.speed_limit_kph or 60.0), 1),
                "rusngFinesEnabled": bool(fines_enabled),
                "rusngFineRub": int(default_fine_rub) if fines_enabled else 0,
            }
        )

    signalized = sorted(
        (j for j in road_ir.junctions if j.signalized),
        key=lambda j: j.junction_id,
    )
    red_count = 0
    for junc in signalized:
        if red_count >= max_red_light_cameras:
            break
        if not _far_enough(junc.xy):
            continue
        placed_xy.append(junc.xy)
        red_count += 1
        name = f"redLightTrigger{red_count}"
        dx, dy = (1.0, 0.0)
        if junc.stop_lines:
            dx, dy = junc.stop_lines[0].heading_xy
        signal_id = junc.signal_groups[0].group_id if junc.signal_groups else junc.junction_id
        triggers.append(
            {
                "name": name,
                "class": "BeamNGTrigger",
                "persistentId": stable_uuid(f"{level_id}:{name}:{junc.junction_id}"),
                "__parent": SPEED_TRAP_TRIGGER_GROUP,
                "position": [round(junc.xy[0], 3), round(junc.xy[1], 3), round(junc.z, 3)],
                "luaFunction": "onBeamNGTrigger",
                "rotationMatrix": _rotation_matrix_from_heading(dx, dy),
                "scale": [12.0, 7.6, 7.6],
                "speedTrapLightName": f"redLightCamLight{red_count}",
                "speedTrapType": "redLight",
                "trafficSignalId": signal_id,
                "triggerSpeed": "5",
                "rusngJunctionId": junc.junction_id,
                "rusngFinesEnabled": bool(fines_enabled),
                "rusngFineRub": int(default_fine_rub) if fines_enabled else 0,
            }
        )

    return triggers


def export_gameplay_missions(
    features: WorldFeatureRegistry | Iterable[WorldFeatureIR],
    road_ir: RoadNetworkIR,
    level_dir: str | Path,
    *,
    level_id: str = "rusng",
    fines_enabled: bool = False,
) -> dict[str, Path]:
    """Write procedural missions summary and speed trap triggers under ``level_dir``."""
    out_dir = Path(level_dir)
    missions_dir = out_dir / "gameplay_missions"
    missions_dir.mkdir(parents=True, exist_ok=True)

    taxi = build_taxi_routes(features, road_ir=road_ir, level_id=level_id)
    delivery = build_delivery_routes(features, road_ir=road_ir, level_id=level_id)
    rally = build_rally_stages(road_ir, level_id=level_id)
    traps = build_speed_traps(road_ir, level_id=level_id, fines_enabled=fines_enabled)

    written: dict[str, Path] = {}
    for key, payload in (
        ("taxi", {"schemaVersion": 1, "levelId": level_id, "missions": taxi}),
        ("delivery", {"schemaVersion": 1, "levelId": level_id, "missions": delivery}),
        ("rally", {"schemaVersion": 1, "levelId": level_id, "missions": rally}),
    ):
        p = missions_dir / f"{key}.json"
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        written[key] = p

    traps_path = out_dir / "speed_traps.json"
    traps_path.write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "levelId": level_id,
                "finesEnabled": bool(fines_enabled),
                "triggers": traps,
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    written["speed_traps"] = traps_path
    return written
