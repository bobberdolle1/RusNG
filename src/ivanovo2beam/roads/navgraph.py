"""Directed lane-level navigation graph, BeamNG Lua runtime, and offline map index for RusNG."""
from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ivanovo2beam.roads.semantics import (
    ConfidenceLevel,
    LaneDirection,
    LaneSpec,
    RoadNetworkIR,
    RoadSegmentIR,
    RuleProvenance,
)

if TYPE_CHECKING:
    from ivanovo2beam.roads.junctions import IntersectionModelIR, PlacedSignalProp
    from ivanovo2beam.world_ir import WorldFeatureIR


def safe_level_slug(level_id: str) -> str:
    """Return a Lua-safe identifier slug for ``level_id``."""
    slug = re.sub(r"[^A-Za-z0-9_]", "_", level_id.strip())
    return slug or "ivanovo"


def _segment_drivability(seg: RoadSegmentIR) -> float:
    if not seg.drivable or seg.access == "no":
        return 0.0
    if seg.access in {"private", "restricted"} or seg.service in {"driveway", "parking_aisle"}:
        return 0.25 if seg.paved else 0.15
    if not seg.paved:
        return 0.5
    return 1.0


def _sample_polyline_3d(pts_xy: np.ndarray, pts_z: np.ndarray | None, spacing_m: float) -> np.ndarray:
    """Resample a 2D/3D polyline so consecutive points are at most ``spacing_m`` apart."""
    n = pts_xy.shape[0]
    zs = np.asarray(pts_z, dtype=np.float64) if pts_z is not None and len(pts_z) == n else np.zeros(n, dtype=np.float64)
    out: list[tuple[float, float, float]] = [(float(pts_xy[0, 0]), float(pts_xy[0, 1]), float(zs[0]))]
    step_max = max(2.0, float(spacing_m))
    for i in range(n - 1):
        x0, y0, z0 = float(pts_xy[i, 0]), float(pts_xy[i, 1]), float(zs[i])
        x1, y1, z1 = float(pts_xy[i + 1, 0]), float(pts_xy[i + 1, 1]), float(zs[i + 1])
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1e-4:
            continue
        k = max(1, math.ceil(dist / step_max))
        for s in range(1, k + 1):
            t = s / k
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, z0 + (z1 - z0) * t))
    if len(out) == 1:
        out.append((float(pts_xy[-1, 0]), float(pts_xy[-1, 1]), float(zs[-1])))
    return np.asarray(out, dtype=np.float64)


def _compute_left_normals_3d(pts: np.ndarray) -> np.ndarray:
    n = pts.shape[0]
    normals = np.zeros((n, 2), dtype=np.float64)
    for i in range(n):
        i0 = max(0, i - 1)
        i1 = min(n - 1, i + 1)
        dx = float(pts[i1, 0] - pts[i0, 0])
        dy = float(pts[i1, 1] - pts[i0, 1])
        length = math.hypot(dx, dy)
        if length > 1e-9:
            normals[i, 0] = -dy / length
            normals[i, 1] = dx / length
        else:
            normals[i, 0] = 0.0
            normals[i, 1] = 1.0
    return normals


def _lane_center_offsets(seg: RoadSegmentIR) -> dict[int, float]:
    """Return lateral offset along forward left-normal for each ``LaneSpec.index``."""
    lanes = sorted(seg.lanes, key=lambda ln: ln.index)
    if not lanes:
        return {0: 0.0}
    total_w = sum(max(0.5, float(ln.width_m)) for ln in lanes)
    cursor = total_w * 0.5
    offsets: dict[int, float] = {}
    for ln in lanes:
        w = max(0.5, float(ln.width_m))
        offsets[ln.index] = cursor - 0.5 * w
        cursor -= w
    return offsets


def build_navigation_graph(
    network: RoadNetworkIR,
    models: Sequence[IntersectionModelIR] = (),
    *,
    level_id: str = "ivanovo",
    spacing_m: float = 12.0,
    placed_signals: Sequence[PlacedSignalProp] = (),
) -> dict[str, Any]:
    """Build a compact directed lane-level navigation graph from ``RoadNetworkIR`` + ``IntersectionModelIR``."""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    seen_pairs: set[frozenset[str]] = set()

    # Map segment_id -> vehicle signal_id (exclude pedestrian P.1 signals)
    signal_by_seg: dict[str, str] = {}
    for sig in placed_signals:
        if getattr(sig, "signal_type", "") != "P.1" and sig.segment_id not in signal_by_seg:
            signal_by_seg[sig.segment_id] = sig.signal_id

    # Track entry/exit node IDs per (segment_id, direction, lane_index)
    # direction is "forward" (travels start->end) or "backward" (travels end->start)
    lane_endpoints: dict[tuple[str, str, int], tuple[str, str]] = {}
    lane_meta: dict[tuple[str, str, int], tuple[float, float, dict[str, Any]]] = {}

    def _add_edge(
        u: str,
        v: str,
        *,
        kind: str,
        speed_mps: float,
        drivability: float,
        segment_id: str,
        source: dict[str, Any],
        signal_id: str | None = None,
        maneuver_id: str | None = None,
    ) -> None:
        if u == v:
            return
        pair = frozenset((u, v))
        if pair in seen_pairs:
            return
        seen_pairs.add(pair)
        edge: dict[str, Any] = {
            "from": u,
            "to": v,
            "kind": kind,
            "oneWay": True,
            "speedLimit": round(max(1.0, speed_mps), 2),
            "drivability": round(drivability, 2),
            "segment_id": segment_id,
            "source": source,
        }
        if signal_id is not None:
            edge["signal_id"] = signal_id
        if maneuver_id is not None:
            edge["maneuver_id"] = maneuver_id
        edges.append(edge)

    for seg in network.segments:
        if not seg.drivable or seg.points_xy.shape[0] < 2:
            continue
        drivability = _segment_drivability(seg)
        if drivability <= 0.0:
            continue

        sampled = _sample_polyline_3d(seg.points_xy, seg.points_z, spacing_m)
        normals = _compute_left_normals_3d(sampled)
        offsets = _lane_center_offsets(seg)
        lanes: Sequence[LaneSpec] = seg.lanes or (
            LaneSpec(
                index=0,
                direction_index=0,
                direction=LaneDirection.FORWARD.value if seg.oneway else LaneDirection.BIDIRECTIONAL.value,
                turn_allowances=("through",),
                speed_limit_kph=seg.speed_limit_kph,
                width_m=max(2.5, seg.width_m),
                can_change_left=False,
                can_change_right=False,
                provenance=RuleProvenance("navgraph", ConfidenceLevel.INFERRED, "fallback_lane"),
            ),
        )
        sig_id = signal_by_seg.get(seg.segment_id)

        for lane in lanes:
            lat_off = offsets.get(lane.index, 0.0)
            lane_radius = round(max(0.75, float(lane.width_m) * 0.5), 3)
            speed_mps = max(1.0, float(lane.speed_limit_kph or seg.speed_limit_kph) / 3.6)
            src_meta = {
                "osm_way_id": seg.osm_way_id,
                "highway": seg.highway,
                "role": seg.role,
                "lane_index": lane.index,
            }

            if lane.direction == LaneDirection.FORWARD.value:
                dirs_to_emit = ("forward",)
            elif lane.direction == LaneDirection.BACKWARD.value:
                dirs_to_emit = ("backward",)
            else:
                # Bidirectional single lane: separate directed streams so BeamNG map.reset
                # never sees opposing edges on the same node pair.
                dirs_to_emit = ("forward", "backward")

            for d_name in dirs_to_emit:
                # Slight lateral separation for bidirectional virtual streams
                extra_off = 0.0 if len(dirs_to_emit) == 1 else (-0.35 if d_name == "forward" else 0.35)
                off_m = lat_off + extra_off
                pts_idx = range(sampled.shape[0]) if d_name == "forward" else range(sampled.shape[0] - 1, -1, -1)
                dir_tag = "fwd" if d_name == "forward" else "bwd"
                lane_node_ids: list[str] = []
                for step_i, pt_i in enumerate(pts_idx):
                    nid = f"{seg.segment_id}_L{lane.index}_{dir_tag}_{step_i}"
                    px = float(sampled[pt_i, 0] + off_m * normals[pt_i, 0])
                    py = float(sampled[pt_i, 1] + off_m * normals[pt_i, 1])
                    pz = float(sampled[pt_i, 2])
                    nodes.append(
                        {
                            "id": nid,
                            "position": [round(px, 2), round(py, 2), round(pz, 2)],
                            "radius": lane_radius,
                            "segment_id": seg.segment_id,
                            "lane_index": lane.index,
                            "direction": d_name,
                            "source": src_meta,
                        }
                    )
                    lane_node_ids.append(nid)

                if len(lane_node_ids) >= 2:
                    lane_endpoints[(seg.segment_id, d_name, lane.index)] = (lane_node_ids[0], lane_node_ids[-1])
                    lane_meta[(seg.segment_id, d_name, lane.index)] = (speed_mps, drivability, src_meta)
                    last_edge_idx = len(lane_node_ids) - 2
                    for e_idx in range(len(lane_node_ids) - 1):
                        _add_edge(
                            lane_node_ids[e_idx],
                            lane_node_ids[e_idx + 1],
                            kind="road_lane",
                            speed_mps=speed_mps,
                            drivability=drivability,
                            segment_id=seg.segment_id,
                            source=src_meta,
                            signal_id=sig_id if e_idx == last_edge_idx else None,
                        )

    def _seg_dir_at_node(seg: RoadSegmentIR, node_id: int, *, incoming: bool) -> str | None:
        at_end = seg.end_node_id == node_id
        at_start = seg.start_node_id == node_id
        if not at_end and not at_start:
            return None
        if incoming:
            return "forward" if at_end else "backward"
        return "forward" if at_start else "backward"

    def _lanes_for(seg_id: str, direction: str) -> list[int]:
        return sorted(idx for (sid, d, idx) in lane_endpoints if sid == seg_id and d == direction)

    # 1. Connect allowed maneuvers from IntersectionModelIR
    modeled_nodes: set[int] = set()
    for model in models:
        modeled_nodes.add(model.node_id)
        for man in model.maneuvers:
            if not man.allowed:
                continue
            from_seg = network.get_segment(man.from_segment_id)
            to_seg = network.get_segment(man.to_segment_id)
            if from_seg is None or to_seg is None:
                continue
            in_dir = _seg_dir_at_node(from_seg, model.node_id, incoming=True)
            out_dir = _seg_dir_at_node(to_seg, model.node_id, incoming=False)
            if in_dir is None or out_dir is None:
                continue
            avail_in = _lanes_for(from_seg.segment_id, in_dir)
            avail_out = _lanes_for(to_seg.segment_id, out_dir)
            if not avail_in or not avail_out:
                continue

            from_candidates = [idx for idx in man.from_lanes if idx in avail_in] or avail_in
            to_candidates = [idx for idx in man.to_lanes if idx in avail_out] or avail_out
            sig_id = signal_by_seg.get(from_seg.segment_id)

            for i_pos, f_idx in enumerate(from_candidates):
                t_idx = to_candidates[min(i_pos, len(to_candidates) - 1)]
                _, u_exit = lane_endpoints[(from_seg.segment_id, in_dir, f_idx)]
                v_entry, _ = lane_endpoints[(to_seg.segment_id, out_dir, t_idx)]
                sp_in, dr_in, src_in = lane_meta[(from_seg.segment_id, in_dir, f_idx)]
                sp_out, dr_out, _ = lane_meta[(to_seg.segment_id, out_dir, t_idx)]
                _add_edge(
                    u_exit,
                    v_entry,
                    kind="junction_connector",
                    speed_mps=min(sp_in, sp_out),
                    drivability=min(dr_in, dr_out),
                    segment_id=from_seg.segment_id,
                    source={**src_in, "junction_id": model.junction_id, "turn_kind": man.turn_kind},
                    signal_id=sig_id,
                    maneuver_id=man.maneuver_id,
                )

    # 2. Connect unmodeled simple junctions (2+ segments sharing a node_id)
    segs_by_node: dict[int, list[RoadSegmentIR]] = {}
    for seg in network.segments:
        if not seg.drivable:
            continue
        segs_by_node.setdefault(seg.start_node_id, []).append(seg)
        segs_by_node.setdefault(seg.end_node_id, []).append(seg)

    for node_id, inc_segs in segs_by_node.items():
        if node_id in modeled_nodes or len(inc_segs) < 2:
            continue
        for from_seg in inc_segs:
            in_dir = _seg_dir_at_node(from_seg, node_id, incoming=True)
            if in_dir is None:
                continue
            avail_in = _lanes_for(from_seg.segment_id, in_dir)
            if not avail_in:
                continue
            for to_seg in inc_segs:
                if to_seg.segment_id == from_seg.segment_id:
                    continue
                out_dir = _seg_dir_at_node(to_seg, node_id, incoming=False)
                if out_dir is None:
                    continue
                avail_out = _lanes_for(to_seg.segment_id, out_dir)
                if not avail_out:
                    continue
                for i_pos, f_idx in enumerate(avail_in):
                    t_idx = avail_out[min(i_pos, len(avail_out) - 1)]
                    _, u_exit = lane_endpoints[(from_seg.segment_id, in_dir, f_idx)]
                    v_entry, _ = lane_endpoints[(to_seg.segment_id, out_dir, t_idx)]
                    sp_in, dr_in, src_in = lane_meta[(from_seg.segment_id, in_dir, f_idx)]
                    sp_out, dr_out, _ = lane_meta[(to_seg.segment_id, out_dir, t_idx)]
                    _add_edge(
                        u_exit,
                        v_entry,
                        kind="junction_connector",
                        speed_mps=min(sp_in, sp_out),
                        drivability=min(dr_in, dr_out),
                        segment_id=from_seg.segment_id,
                        source={**src_in, "node_id": node_id},
                        signal_id=signal_by_seg.get(from_seg.segment_id),
                    )

    edge_kinds: dict[str, int] = {}
    signal_bound = 0
    for e in edges:
        edge_kinds[e["kind"]] = edge_kinds.get(e["kind"], 0) + 1
        if e.get("signal_id"):
            signal_bound += 1

    # Compact schema v2: integer 1-based node IDs, deduplicated source table,
    # 0.1 m quantized floats, and omitted default edge fields (~85% smaller JSON).
    sources: list[list[Any]] = []
    src_index_map: dict[tuple[Any, ...], int] = {}

    def _intern_source(src: dict[str, Any]) -> int:
        key = (src.get("osm_way_id"), src.get("highway"), src.get("role"), src.get("lane_index"))
        idx = src_index_map.get(key)
        if idx is None:
            idx = len(sources) + 1  # 1-based for direct Lua ipairs indexing
            src_index_map[key] = idx
            sources.append(list(key))
        return idx

    node_id_to_int: dict[str, int] = {}
    compact_nodes: list[list[Any]] = []
    for i, n in enumerate(nodes, start=1):
        node_id_to_int[n["id"]] = i
        px, py, pz = n["position"]
        compact_nodes.append([round(px, 1), round(py, 1), round(pz, 1), round(n["radius"], 1), _intern_source(n["source"])])

    compact_edges: list[list[Any]] = []
    for e in edges:
        u_int = node_id_to_int.get(e["from"])
        v_int = node_id_to_int.get(e["to"])
        if u_int is None or v_int is None:
            continue
        row: list[Any] = [u_int, v_int, round(e["speedLimit"], 1)]
        dr = round(e.get("drivability", 1.0), 2)
        kind = e.get("kind", "road_lane")
        sig = e.get("signal_id")
        man = e.get("maneuver_id")
        if dr != 1.0 or kind != "road_lane" or sig is not None or man is not None:
            opts: dict[str, Any] = {}
            if dr != 1.0:
                opts["d"] = dr
            if kind != "road_lane":
                opts["k"] = kind
            if sig is not None:
                opts["s"] = sig
            if man is not None:
                opts["m"] = man
            row.append(opts)
        compact_edges.append(row)

    return {
        "schema_version": 2,
        "coordinate_system": "BeamNG world coordinates",
        "level": level_id,
        "sources": sources,
        "nodes": compact_nodes,
        "edges": compact_edges,
        "counts": {
            "nodes": len(compact_nodes),
            "edges": len(compact_edges),
            "edge_kinds": edge_kinds,
            "signal_bound_edges": signal_bound,
        },
    }


def build_map_index(
    network: RoadNetworkIR,
    *,
    level_id: str = "ivanovo",
    world_features: Sequence[WorldFeatureIR] = (),
    railway_features: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Build lightweight offline map/POI/street/address index ``rusng_map_index.json``."""
    settlement_acc: dict[tuple[str, str], list[float]] = {}
    street_acc: dict[tuple[str, str, str], dict[str, Any]] = {}
    road_classes: dict[str, dict[str, Any]] = {}

    for seg in network.segments:
        rc = road_classes.setdefault(seg.highway, {"count": 0, "length_m": 0.0})
        rc["count"] += 1
        rc["length_m"] = round(rc["length_m"] + float(seg.length_m), 2)

        mid = seg.points_xy[seg.points_xy.shape[0] // 2]
        mx, my = float(mid[0]), float(mid[1])

        if seg.settlement_name:
            skey = (seg.settlement_name, seg.settlement_kind or "settlement")
            acc = settlement_acc.setdefault(skey, [0.0, 0.0, 0])
            acc[0] += mx
            acc[1] += my
            acc[2] += 1

        if seg.street_name or seg.road_ref:
            st_key = (seg.street_name or seg.road_ref, seg.road_ref, seg.settlement_name)
            entry = street_acc.get(st_key)
            if entry is None:
                entry = {
                    "name": seg.street_name or seg.road_ref,
                    "road_ref": seg.road_ref,
                    "settlement": seg.settlement_name,
                    "highways": set(),
                    "segment_ids": [],
                    "sum_x": 0.0,
                    "sum_y": 0.0,
                    "length_m": 0.0,
                }
                street_acc[st_key] = entry
            entry["highways"].add(seg.highway)
            entry["segment_ids"].append(seg.segment_id)
            entry["sum_x"] += mx
            entry["sum_y"] += my
            entry["length_m"] += float(seg.length_m)

    settlements = [
        {
            "name": name,
            "kind": kind,
            "center_xy": [round(acc[0] / acc[2], 2), round(acc[1] / acc[2], 2)],
            "segment_count": int(acc[2]),
        }
        for (name, kind), acc in sorted(settlement_acc.items())
    ]

    streets = []
    for st in street_acc.values():
        cnt = max(1, len(st["segment_ids"]))
        streets.append(
            {
                "name": st["name"],
                "road_ref": st["road_ref"],
                "settlement": st["settlement"],
                "highways": sorted(st["highways"]),
                "segment_ids": st["segment_ids"],
                "center_xy": [round(st["sum_x"] / cnt, 2), round(st["sum_y"] / cnt, 2)],
                "length_m": round(st["length_m"], 2),
            }
        )
    streets.sort(key=lambda r: (r["settlement"], r["name"], r["road_ref"]))

    pois = [feat.to_dict() for feat in world_features]
    return {
        "schema_version": 1,
        "level": level_id,
        "settlements": settlements,
        "streets": streets,
        "road_classes": road_classes,
        "pois": pois,
        "railway": list(railway_features),
    }


_NAVIGATION_LUA_TEMPLATE = r'''-- RusNG level-scoped directed lane navigation runtime.
-- Clean-room map.reset(nodes) publisher with safe native fallback and zero global setting mutations.
local M = {}
local config
local requested, pending, publishing, initialized = false, false, false, false
local ready, publishedNodes, buildSerial = false, nil, nil
local errors = {}
local levelPrefix = string.lower(__LEVEL_PREFIX__)

local function sameLevel()
  if not getMissionFilename then return false end
  local filename = getMissionFilename()
  if type(filename) ~= 'string' then return false end
  filename = ('/' .. filename:gsub('\\', '/'):gsub('^/+', '')):lower()
  return filename:sub(1, #levelPrefix) == levelPrefix
end

local function ownsGraph()
  if not publishedNodes or not map or not map.getMap then return false end
  local current = map.getMap()
  return current and current.nodes == publishedNodes and current.buildSerial == buildSerial
end

local function recordError(message)
  ready, pending = false, false
  errors[#errors + 1] = tostring(message)
  log('E', 'rusng.navigation', tostring(message))
end

local function invalidateLoadedHudRoads()
  local roads = rawget(_G, 'ui_apps_minimap_roads')
    or (extensions and rawget(extensions, 'ui_apps_minimap_roads'))
  if roads and type(roads.reset) == 'function' then
    pcall(roads.reset)
  end
end

local function decodeSource(rawSources, idx)
  if not rawSources or not idx then return nil end
  local s = rawSources[idx]
  if not s then return nil end
  return { osm_way_id = s[1], highway = s[2], role = s[3], lane_index = s[4] }
end

local function buildDetachedNodes()
  local nodes = {}
  if config.schema_version == 2 then
    local rawSources = config.sources
    for i, row in ipairs(config.nodes or {}) do
      nodes[i] = {
        pos = vec3(row[1], row[2], row[3]),
        radius = row[4],
        links = {},
        noMerge = true,
        source = decodeSource(rawSources, row[5])
      }
    end
    for _, row in ipairs(config.edges or {}) do
      local u, v = row[1], row[2]
      local first, last = nodes[u], nodes[v]
      if first and last then
        local opts = row[4]
        local edge = {
          inNode = u,
          outNode = v,
          inPos = first.pos,
          outPos = last.pos,
          inRadius = first.radius,
          outRadius = last.radius,
          oneWay = true,
          lanes = '+',
          drivability = (opts and opts.d) or 1,
          speedLimit = row[3] or 16.67,
          noMerge = true,
          signalId = opts and opts.s or nil,
          maneuverId = opts and opts.m or nil,
          source = first.source,
          sourceKind = (opts and opts.k) or 'road_lane'
        }
        first.links[v] = edge
        last.links[u] = edge
      end
    end
    return nodes
  end
  for _, row in ipairs(config.nodes or {}) do
    nodes[row.id] = {
      pos = vec3(row.position[1], row.position[2], row.position[3]),
      radius = row.radius,
      links = {},
      noMerge = true,
      source = row.source
    }
  end
  for _, row in ipairs(config.edges or {}) do
    local first, last = nodes[row.from], nodes[row.to]
    if first and last then
      local edge = {
        inNode = row.from,
        outNode = row.to,
        inPos = first.pos,
        outPos = last.pos,
        inRadius = first.radius,
        outRadius = last.radius,
        oneWay = true,
        lanes = '+',
        drivability = row.drivability or 1,
        speedLimit = row.speedLimit or 16.67,
        noMerge = true,
        signalId = row.signal_id,
        maneuverId = row.maneuver_id,
        source = row.source,
        sourceKind = row.kind
      }
      first.links[row.to] = edge
      last.links[row.from] = edge
    end
  end
  return nodes
end

local function publish()
  local nodes = buildDetachedNodes()
  publishing = true
  local ok, message = pcall(map.reset, nodes)
  publishing = false
  invalidateLoadedHudRoads()
  local current = map and map.getMap and map.getMap() or nil
  if not ok or not current or current.nodes ~= nodes or current.buildSerial == nil then
    publishing = true
    local restored, restoreError = pcall(map.reset)
    publishing = false
    invalidateLoadedHudRoads()
    publishedNodes, buildSerial = nil, nil
    recordError(ok and 'Native map.reset did not publish RusNG graph' or message)
    if not restored then
      recordError('Native map restoration failed: ' .. tostring(restoreError))
    end
    return
  end
  publishedNodes, buildSerial = nodes, current.buildSerial
  ready, pending = true, false
end

function M.load()
  local data = jsonReadFile(__CONFIG__)
  if type(data) ~= 'table' or (data.schema_version ~= 1 and data.schema_version ~= 2) then
    recordError('Invalid or missing RusNG navigation configuration')
    return M.getStatus()
  end
  config = data
  requested, pending, initialized, ready = true, true, false, false
  errors = {}
  return M.getStatus()
end

function M.onUpdate()
  if not requested or not config or not sameLevel() then return end
  if not scenetree or not scenetree.MissionGroup or not be or worldReadyState ~= 2 then return end
  if not map or not map.load or not map.reset or not map.getMap or not map.getGraphpath then return end
  if not initialized then
    publishing = true
    local ok, message = pcall(map.load)
    publishing = false
    initialized = true
    if not ok then
      recordError(message)
      return
    end
    return
  end
  local native = map.getMap()
  if not native or native.buildSerial == nil or not map.getGraphpath() then return end
  if ready and not ownsGraph() then ready, pending = false, true end
  if pending then publish() end
end

function M.onNavgraphReloaded()
  if publishing or not requested or not sameLevel() then return end
  ready, pending = false, true
end

function M.onMissionLoaded()
  if not requested then return end
  ready, pending, initialized = false, true, false
end

function M.onClientStartMission()
  if not requested then return end
  ready, pending, initialized = false, true, false
end

local function stop(restore)
  local shouldRestore = restore and sameLevel() and ownsGraph()
  requested, pending, ready, initialized = false, false, false, false
  publishedNodes, buildSerial = nil, nil
  if shouldRestore and map and map.reset then
    publishing = true
    local ok, message = pcall(map.reset)
    publishing = false
    invalidateLoadedHudRoads()
    if not ok then recordError(message) end
  end
end

M.onExtensionLoaded = M.load

function M.unload() stop(true) end
function M.onExtensionUnloaded() stop(true) end
function M.onClientEndMission() stop(false) end

function M.getStatus()
  local errorCopy = {}
  for i, message in ipairs(errors) do errorCopy[i] = message end
  return {
    loaded = requested,
    ready = ready and ownsGraph() and sameLevel(),
    pending = pending,
    level = config and config.level or nil,
    build_serial = buildSerial,
    errors = errorCopy
  }
end

return M
'''


def render_navigation_lua(level_id: str) -> str:
    """Render the level-scoped Lua GE extension for ``level_id``."""
    return (
        _NAVIGATION_LUA_TEMPLATE
        .replace("__CONFIG__", json.dumps(f"/levels/{level_id}/rusng_navigation.json"))
        .replace("__LEVEL_PREFIX__", json.dumps(f"/levels/{level_id}/"))
    )


def write_navigation_artifacts(
    output_dir: str | Path,
    network: RoadNetworkIR,
    models: Sequence[IntersectionModelIR] = (),
    *,
    level_id: str = "ivanovo",
    spacing_m: float = 12.0,
    placed_signals: Sequence[PlacedSignalProp] = (),
    world_features: Sequence[WorldFeatureIR] = (),
    railway_features: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Write ``rusng_navigation.json``, ``rusng_map_index.json``, and Lua runtime under ``output_dir``."""
    base_dir = Path(output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    graph = build_navigation_graph(
        network,
        models,
        level_id=level_id,
        spacing_m=spacing_m,
        placed_signals=placed_signals,
    )
    map_index = build_map_index(
        network,
        level_id=level_id,
        world_features=world_features,
        railway_features=railway_features,
    )

    nav_path = base_dir / "rusng_navigation.json"
    index_path = base_dir / "rusng_map_index.json"
    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", str(level_id or "level").strip()) if p]
    pascal = "".join(p.capitalize() for p in parts) or "Level"
    ext_name = f"rusng{pascal}Navigation"
    lua_rel = f"lua/ge/extensions/{ext_name}.lua"
    lua_path = base_dir / lua_rel
    lua_path.parent.mkdir(parents=True, exist_ok=True)

    nav_path.write_text(
        json.dumps(graph, separators=(",", ":"), ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    index_path.write_text(
        json.dumps(map_index, separators=(",", ":"), ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    lua_path.write_text(render_navigation_lua(level_id), encoding="utf-8")

    return {
        "extension_name": ext_name,
        "navigation_path": str(nav_path),
        "map_index_path": str(index_path),
        "lua_path": str(lua_path),
        "counts": graph["counts"],
    }
