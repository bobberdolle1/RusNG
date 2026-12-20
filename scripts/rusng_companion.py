#!/usr/bin/env python3
"""Offline RusNG Companion Map & Turn-by-Turn Navigation Web Server.

100% stdlib & 100% offline (zero external Python dependencies, zero online map
tiles or APIs). Serves an interactive HTML5 Canvas 2D + optional simplified
3D-extruded view directly from generated level JSON artifacts:
- ``rusng_map_index.json``
- ``railways_map.json``
- ``world_features.json``
- ``rusng_navigation.json`` (schema v1 or compact v2)

Also includes a generator for a lightweight camelCase underscore-free BeamNG
GE Lua telemetry bridge (``rusng<PascalLevel>Companion.lua``) with
``M.onExtensionLoaded = M.load``.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import re
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

# --------------------------------------------------------------------------- #
# Lua bridge naming & generator
# --------------------------------------------------------------------------- #


def companion_extension_name(level_id: str) -> str:
    """Return camelCase underscore-free extension name ``rusng<PascalLevel>Companion``."""
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", str(level_id or "level").strip()) if p]
    pascal = "".join(p[:1].upper() + p[1:] for p in parts) or "Level"
    return f"rusng{pascal}Companion"


_COMPANION_LUA_TEMPLATE = r'''-- RusNG lightweight offline telemetry bridge for Companion Map.
-- Underscore-free camelCase extension name: __EXT_NAME__
local M = {}
local running = false
local endpoint = "__ENDPOINT__"
local levelPrefix = string.lower("__LEVEL_PREFIX__")
local accumulator = 0
local intervalSec = 0.25
local lastStatus = { ok = false, updates = 0, lastError = nil }

local function sameLevel()
  if not getMissionFilename then return false end
  local fn = getMissionFilename()
  if type(fn) ~= 'string' then return false end
  local norm = ('/' .. fn:gsub('\\', '/'):gsub('^/+', '')):lower()
  return norm:sub(1, #levelPrefix) == levelPrefix
end

local function buildPayload()
  local veh = be and be:getPlayerVehicle(0) or nil
  if not veh then return nil end
  local pos = veh:getPosition()
  local vel = veh:getVelocity()
  local fwd = veh:getDirectionVector()
  local speed = vel and vel:length() or 0
  local heading = fwd and math.atan2(fwd.y, fwd.x) or 0
  return {
    level = "__LEVEL_ID__",
    x = pos and pos.x or 0,
    y = pos and pos.y or 0,
    z = pos and pos.z or 0,
    heading = heading,
    speedMps = speed,
    connected = true
  }
end

local function sendTelemetry(payload)
  local okHttp, http = pcall(require, 'socket.http')
  local okLtn, ltn12 = pcall(require, 'ltn12')
  if not okHttp or not okLtn or not http or not ltn12 then
    lastStatus.lastError = 'socket.http unavailable'
    return false
  end
  local body = jsonEncode(payload)
  local resp = {}
  local _, code = http.request({
    url = endpoint,
    method = 'POST',
    headers = {
      ['Content-Type'] = 'application/json',
      ['Content-Length'] = tostring(#body),
    },
    source = ltn12.source.string(body),
    sink = ltn12.sink.table(resp),
  })
  local ok = (tonumber(code) == 200)
  lastStatus.ok = ok
  if ok then
    lastStatus.updates = lastStatus.updates + 1
    lastStatus.lastError = nil
  else
    lastStatus.lastError = tostring(code)
  end
  return ok
end

function M.load()
  running = true
  accumulator = 0
  return M.getStatus()
end

function M.onUpdate(dt)
  if not running or not sameLevel() then return end
  accumulator = accumulator + (tonumber(dt) or 0)
  if accumulator < intervalSec then return end
  accumulator = 0
  local payload = buildPayload()
  if payload then
    pcall(sendTelemetry, payload)
  end
end

function M.unload()
  running = false
end

M.onExtensionLoaded = M.load
M.onExtensionUnloaded = M.unload

function M.getStatus()
  return {
    running = running,
    endpoint = endpoint,
    level = "__LEVEL_ID__",
    ok = lastStatus.ok,
    updates = lastStatus.updates,
    lastError = lastStatus.lastError,
  }
end

return M
'''


def render_companion_lua(
    level_id: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> str:
    """Render the lightweight underscore-free Lua bridge for ``level_id``."""
    ext_name = companion_extension_name(level_id)
    endpoint = f"http://{host}:{int(port)}/api/telemetry"
    return (
        _COMPANION_LUA_TEMPLATE
        .replace("__EXT_NAME__", ext_name)
        .replace("__LEVEL_ID__", str(level_id))
        .replace("__LEVEL_PREFIX__", f"/levels/{level_id}/")
        .replace("__ENDPOINT__", endpoint)
    )


def write_companion_lua(
    output_dir: str | Path,
    level_id: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> Path:
    """Write ``lua/ge/extensions/rusng<PascalLevel>Companion.lua`` under ``output_dir``."""
    ext_name = companion_extension_name(level_id)
    out_path = Path(output_dir) / "lua" / "ge" / "extensions" / f"{ext_name}.lua"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_companion_lua(level_id, host=host, port=port), encoding="utf-8")
    return out_path


# --------------------------------------------------------------------------- #
# Offline A* directed router
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class NavNode:
    node_id: str
    x: float
    y: float
    z: float
    segment_id: str = ""
    osm_way_id: int | None = None
    highway: str = ""


@dataclass(slots=True)
class NavEdge:
    to_id: str
    dist_m: float
    speed_mps: float
    cost_s: float
    drivability: float = 1.0
    segment_id: str = ""
    osm_way_id: int | None = None


def _turn_instruction(angle_diff_rad: float) -> tuple[str, str]:
    """Classify turn angle (left positive) into ``(code, ru_label)``."""
    deg = math.degrees(angle_diff_rad)
    ad = abs(deg)
    if ad < 22.0:
        return ("straight", "Двигайтесь прямо")
    if ad < 55.0:
        return ("slight_left", "Держитесь левее") if deg > 0 else ("slight_right", "Держитесь правее")
    if ad < 125.0:
        return ("left", "Поверните налево") if deg > 0 else ("right", "Поверните направо")
    if ad < 160.0:
        return ("sharp_left", "Резкий поворот налево") if deg > 0 else ("sharp_right", "Резкий поворот направо")
    return ("u_turn", "Развернитесь")


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


class CompanionRouter:
    """Offline directed A* router honoring ``oneWay`` directionality and ``speedLimit``."""

    def __init__(
        self,
        nav_data: Mapping[str, Any] | None = None,
        *,
        street_names_by_segment: Mapping[str, str] | None = None,
    ) -> None:
        self.nodes: dict[str, NavNode] = {}
        self.adj: dict[str, list[NavEdge]] = {}
        self.max_speed_mps: float = 30.0
        self.street_names_by_segment: dict[str, str] = dict(street_names_by_segment or {})
        self.node_list: list[NavNode] = []
        if nav_data:
            self._load_graph(nav_data)

    def _load_graph(self, data: Mapping[str, Any]) -> None:
        version = int(data.get("schema_version") or 1)
        raw_nodes = data.get("nodes") or ()
        raw_edges = data.get("edges") or ()

        if version == 2:
            raw_sources = data.get("sources") or ()
            for idx, row in enumerate(raw_nodes, start=1):
                nid = str(idx)
                px, py, pz = float(row[0]), float(row[1]), float(row[2])
                src_idx = int(row[4]) if len(row) > 4 and row[4] is not None else 0
                osm_way_id: int | None = None
                highway = ""
                if 1 <= src_idx <= len(raw_sources):
                    src = raw_sources[src_idx - 1]
                    if isinstance(src, list) and len(src) >= 2:
                        osm_way_id = int(src[0]) if src[0] is not None else None
                        highway = str(src[1] or "")
                node = NavNode(nid, px, py, pz, osm_way_id=osm_way_id, highway=highway)
                self.nodes[nid] = node
                self.adj[nid] = []

            for row in raw_edges:
                u, v = str(row[0]), str(row[1])
                if u not in self.nodes or v not in self.nodes:
                    continue
                speed_mps = max(1.0, float(row[2] if len(row) > 2 and row[2] else 13.9))
                opts = row[3] if len(row) > 3 and isinstance(row[3], Mapping) else {}
                drivability = float(opts.get("d", 1.0))
                if drivability <= 0.0:
                    continue
                one_way = bool(opts.get("oneWay", True))
                self._add_edge(u, v, speed_mps, drivability, one_way=one_way)
        else:
            for row in raw_nodes:
                nid = str(row["id"])
                pos = row.get("position") or (0.0, 0.0, 0.0)
                src = row.get("source") or {}
                node = NavNode(
                    nid,
                    float(pos[0]),
                    float(pos[1]),
                    float(pos[2]),
                    segment_id=str(row.get("segment_id") or ""),
                    osm_way_id=int(src["osm_way_id"]) if src.get("osm_way_id") is not None else None,
                    highway=str(src.get("highway") or ""),
                )
                self.nodes[nid] = node
                self.adj[nid] = []

            for row in raw_edges:
                u, v = str(row["from"]), str(row["to"])
                if u not in self.nodes or v not in self.nodes:
                    continue
                speed_mps = max(1.0, float(row.get("speedLimit") or 13.9))
                drivability = float(row.get("drivability", 1.0))
                if drivability <= 0.0:
                    continue
                one_way = bool(row.get("oneWay", True))
                seg_id = str(row.get("segment_id") or "")
                self._add_edge(u, v, speed_mps, drivability, one_way=one_way, segment_id=seg_id)

        self.node_list = list(self.nodes.values())
        max_sp = 10.0
        for edges in self.adj.values():
            for e in edges:
                if e.speed_mps > max_sp:
                    max_sp = e.speed_mps
        self.max_speed_mps = max_sp

    def _add_edge(
        self,
        u: str,
        v: str,
        speed_mps: float,
        drivability: float,
        *,
        one_way: bool,
        segment_id: str = "",
    ) -> None:
        nu, nv = self.nodes[u], self.nodes[v]
        if u == v:
            return
        dist = math.hypot(nv.x - nu.x, nv.y - nu.y)
        eff_speed = max(1.0, speed_mps * min(1.0, max(0.25, drivability)))
        cost_s = dist / eff_speed if dist > 1e-6 else 0.0
        seg = segment_id or nu.segment_id
        self.adj[u].append(NavEdge(v, dist, speed_mps, cost_s, drivability, seg, nu.osm_way_id))
        if not one_way:
            self.adj[v].append(NavEdge(u, dist, speed_mps, cost_s, drivability, seg, nv.osm_way_id))

    def nearest_nodes(
        self, x: float, y: float, *, max_dist_m: float = 80.0, limit: int = 8
    ) -> list[NavNode]:
        """Return up to ``limit`` closest nodes within ``max_dist_m`` sorted by distance."""
        max_d2 = max_dist_m * max_dist_m
        hits: list[tuple[float, NavNode]] = []
        for node in self.node_list:
            dx = node.x - x
            dy = node.y - y
            d2 = dx * dx + dy * dy
            if d2 <= max_d2:
                hits.append((d2, node))
        hits.sort(key=lambda item: item[0])
        return [node for _, node in hits[: max(1, limit)]]

    def nearest_node(self, x: float, y: float, *, max_dist_m: float = 500.0) -> NavNode | None:
        best: NavNode | None = None
        best_d2 = max_dist_m * max_dist_m
        for node in self.node_list:
            dx = node.x - x
            dy = node.y - y
            d2 = dx * dx + dy * dy
            if d2 <= best_d2:
                best_d2 = d2
                best = node
        return best

    def _edge_street_name(self, edge: NavEdge) -> str:
        if edge.segment_id and edge.segment_id in self.street_names_by_segment:
            return self.street_names_by_segment[edge.segment_id]
        if edge.osm_way_id is not None:
            key = f"way:{edge.osm_way_id}"
            if key in self.street_names_by_segment:
                return self.street_names_by_segment[key]
        return "Дорога"

    def route(
        self,
        from_xy: tuple[float, float],
        to_xy: tuple[float, float],
        *,
        max_snap_m: float = 500.0,
    ) -> dict[str, Any]:
        """Run directed A* from ``from_xy`` to ``to_xy``."""
        start = self.nearest_node(from_xy[0], from_xy[1], max_dist_m=max_snap_m)
        goal = self.nearest_node(to_xy[0], to_xy[1], max_dist_m=max_snap_m)
        if start is None or goal is None:
            return {
                "ok": False,
                "error": "No navigation node within snap radius",
                "distance_m": 0.0,
                "eta_s": 0.0,
                "next_street": "",
                "node_ids": [],
                "polyline": [],
                "steps": [],
            }
        def _run_astar(
            start_node: NavNode, goal_node: NavNode
        ) -> tuple[bool, float, list[str], list[NavEdge]]:
            if start_node.node_id == goal_node.node_id:
                return True, 0.0, [start_node.node_id], []
            gx, gy = goal_node.x, goal_node.y
            inv_max_speed = 1.0 / max(1.0, self.max_speed_mps)
            open_heap: list[tuple[float, float, str]] = []
            heapq.heappush(open_heap, (0.0, 0.0, start_node.node_id))
            g_score: dict[str, float] = {start_node.node_id: 0.0}
            came_from: dict[str, tuple[str, NavEdge]] = {}
            found = False
            while open_heap:
                _, cur_g, u = heapq.heappop(open_heap)
                if u == goal_node.node_id:
                    found = True
                    break
                if cur_g > g_score.get(u, math.inf) + 1e-9:
                    continue
                for edge in self.adj.get(u, ()):
                    tentative_g = cur_g + edge.cost_s
                    if tentative_g < g_score.get(edge.to_id, math.inf):
                        g_score[edge.to_id] = tentative_g
                        came_from[edge.to_id] = (u, edge)
                        nv = self.nodes[edge.to_id]
                        h = math.hypot(gx - nv.x, gy - nv.y) * inv_max_speed
                        heapq.heappush(open_heap, (tentative_g + h, tentative_g, edge.to_id))
            if not found:
                return False, math.inf, [], []
            p_ids: list[str] = [goal_node.node_id]
            p_edges: list[NavEdge] = []
            cur = goal_node.node_id
            while cur != start_node.node_id:
                prev, edge = came_from[cur]
                p_ids.append(prev)
                p_edges.append(edge)
                cur = prev
            p_ids.reverse()
            p_edges.reverse()
            return True, g_score[goal_node.node_id], p_ids, p_edges

        if start.node_id == goal.node_id:
            return {
                "ok": True,
                "distance_m": 0.0,
                "eta_s": 0.0,
                "next_street": "",
                "node_ids": [start.node_id],
                "polyline": [[round(start.x, 2), round(start.y, 2), round(start.z, 2)]],
                "steps": [{"maneuver": "arrive", "instruction": "Вы на месте", "street": "", "distance_m": 0.0}],
            }

        found, total_eta, path_ids, path_edges = _run_astar(start, goal)
        if not found:
            # Retry with nearby parallel/opposing lane candidates (<=18 m) strictly honoring oneWay.
            lane_snap_m = min(18.0, max_snap_m)
            start_cands = self.nearest_nodes(from_xy[0], from_xy[1], max_dist_m=lane_snap_m, limit=8)
            goal_cands = self.nearest_nodes(to_xy[0], to_xy[1], max_dist_m=lane_snap_m, limit=8)
            best_eta = math.inf
            best_pair: tuple[list[str], list[NavEdge]] | None = None
            for sc in start_cands:
                for gc in goal_cands:
                    if sc.node_id == gc.node_id:
                        continue
                    if sc.node_id == start.node_id and gc.node_id == goal.node_id:
                        continue
                    ok_pair, eta_pair, p_ids, p_edges = _run_astar(sc, gc)
                    if ok_pair and eta_pair < best_eta:
                        best_eta = eta_pair
                        best_pair = (p_ids, p_edges)
                        start, goal = sc, gc
                        break
                if best_pair is not None and best_eta < 120.0:
                    break
            if best_pair is not None:
                found = True
                total_eta = best_eta
                path_ids, path_edges = best_pair

        if not found:
            return {
                "ok": False,
                "error": "No directed route found (check oneway constraints)",
                "distance_m": 0.0,
                "eta_s": 0.0,
                "next_street": "",
                "node_ids": [],
                "polyline": [],
                "steps": [],
            }

        polyline = [[round(self.nodes[nid].x, 2), round(self.nodes[nid].y, 2), round(self.nodes[nid].z, 2)] for nid in path_ids]
        total_dist = sum(e.dist_m for e in path_edges)

        # Build turn-by-turn steps
        steps: list[dict[str, Any]] = []
        prev_heading: float | None = None
        for idx, edge in enumerate(path_edges):
            u_node = self.nodes[path_ids[idx]]
            v_node = self.nodes[path_ids[idx + 1]]
            heading = math.atan2(v_node.y - u_node.y, v_node.x - u_node.x)
            street = self._edge_street_name(edge)
            if prev_heading is None:
                steps.append({
                    "maneuver": "depart",
                    "instruction": f"Начните движение по «{street}»",
                    "street": street,
                    "distance_m": round(edge.dist_m, 1),
                    "position": [round(u_node.x, 2), round(u_node.y, 2)],
                })
            else:
                diff = _wrap_angle(heading - prev_heading)
                m_code, m_ru = _turn_instruction(diff)
                if m_code != "straight" or (steps and steps[-1]["street"] != street):
                    steps.append({
                        "maneuver": m_code,
                        "instruction": f"{m_ru} на «{street}»" if m_code != "straight" else f"Продолжайте по «{street}»",
                        "street": street,
                        "distance_m": round(edge.dist_m, 1),
                        "position": [round(u_node.x, 2), round(u_node.y, 2)],
                    })
                elif steps:
                    steps[-1]["distance_m"] = round(float(steps[-1]["distance_m"]) + edge.dist_m, 1)
            prev_heading = heading

        steps.append({
            "maneuver": "arrive",
            "instruction": "Вы прибыли в пункт назначения",
            "street": "",
            "distance_m": 0.0,
            "position": [round(goal.x, 2), round(goal.y, 2)],
        })
        next_street = self._edge_street_name(path_edges[0]) if path_edges else ""
        return {
            "ok": True,
            "distance_m": round(total_dist, 1),
            "eta_s": round(total_eta, 1),
            "next_street": next_street,
            "node_ids": path_ids,
            "polyline": polyline,
            "steps": steps,
        }


# --------------------------------------------------------------------------- #
# Dataset loader & search index
# --------------------------------------------------------------------------- #


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


@dataclass(slots=True)
class CompanionState:
    """In-memory offline dataset + live telemetry slot shared by HTTP handlers."""

    level_dir: Path
    level_id: str = "ivanovo"
    map_index: dict[str, Any] = field(default_factory=dict)
    railways_map: dict[str, Any] = field(default_factory=dict)
    world_features: list[dict[str, Any]] = field(default_factory=list)
    pois: list[dict[str, Any]] = field(default_factory=list)
    search_items: list[dict[str, Any]] = field(default_factory=list)
    bounds: dict[str, float] = field(default_factory=lambda: {"min_x": -500.0, "min_y": -500.0, "max_x": 500.0, "max_y": 500.0})
    router: CompanionRouter = field(default_factory=CompanionRouter)
    telemetry: dict[str, Any] = field(
        default_factory=lambda: {
            "connected": False,
            "level": "",
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "heading": 0.0,
            "speedMps": 0.0,
            "updatedAt": None,
        }
    )
    telemetry_lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def from_level_dir(cls, level_dir: str | Path) -> CompanionState:
        base = Path(level_dir)
        map_index = _read_json_if_exists(base / "rusng_map_index.json")
        railways_map = _read_json_if_exists(base / "railways_map.json")
        wf_raw = _read_json_if_exists(base / "world_features.json")
        nav_raw = _read_json_if_exists(base / "rusng_navigation.json")

        level_id = str(
            map_index.get("level")
            or railways_map.get("level")
            or wf_raw.get("level_id")
            or nav_raw.get("level")
            or base.name
            or "ivanovo"
        )
        world_features = list(wf_raw.get("features") or ())

        # Merge POIs uniquely by stable_id
        poi_by_id: dict[str, dict[str, Any]] = {}
        for row in (map_index.get("pois") or ()):
            if isinstance(row, dict):
                sid = str(row.get("stable_id") or f"idx_{len(poi_by_id)}")
                poi_by_id[sid] = row
        for row in world_features:
            if isinstance(row, dict):
                sid = str(row.get("stable_id") or f"wf_{len(poi_by_id)}")
                poi_by_id[sid] = row
        pois = list(poi_by_id.values())

        # Street lookup for turn-by-turn instructions
        street_by_seg: dict[str, str] = {}
        for st in (map_index.get("streets") or ()):
            st_name = str(st.get("name") or st.get("road_ref") or "").strip()
            if not st_name:
                continue
            for seg_id in (st.get("segment_ids") or ()):
                street_by_seg[str(seg_id)] = st_name

        router = CompanionRouter(nav_raw, street_names_by_segment=street_by_seg)

        # Build unified Russian search index
        search_items: list[dict[str, Any]] = []
        for s in (map_index.get("settlements") or ()):
            xy = s.get("center_xy") or [0.0, 0.0]
            name = str(s.get("name") or "").strip()
            if name:
                search_items.append({"name": name, "category": "settlement", "subtitle": str(s.get("kind") or "Населённый пункт"), "xy": [float(xy[0]), float(xy[1])]})
        for st in (map_index.get("streets") or ()):
            xy = st.get("center_xy") or [0.0, 0.0]
            name = str(st.get("name") or "").strip()
            if name:
                sub = str(st.get("settlement") or st.get("road_ref") or "Улица")
                search_items.append({"name": name, "category": "street", "subtitle": sub, "xy": [float(xy[0]), float(xy[1])]})
        for p in pois:
            xy = p.get("world_xy") or [0.0, 0.0]
            addr = p.get("address") if isinstance(p.get("address"), Mapping) else {}
            addr_text = " ".join(str(v) for v in addr.values() if v).strip()
            name = str(p.get("name") or addr_text or p.get("category") or "POI").strip()
            cat = str(p.get("category") or "landmark").strip().lower()
            search_items.append({"name": name, "category": cat, "subtitle": addr_text or cat, "xy": [float(xy[0]), float(xy[1])], "stable_id": str(p.get("stable_id") or "")})
        for rs in (railways_map.get("stations") or ()):
            pos = rs.get("position") or [0.0, 0.0]
            name = str(rs.get("name") or "Станция").strip()
            search_items.append({"name": name, "category": "station", "subtitle": str(rs.get("kind") or "Ж/д станция"), "xy": [float(pos[0]), float(pos[1])]})

        # Compute bounds from all geometry
        xs: list[float] = []
        ys: list[float] = []
        for n in router.node_list:
            xs.append(n.x)
            ys.append(n.y)
        for item in search_items:
            xs.append(item["xy"][0])
            ys.append(item["xy"][1])
        for tr in (railways_map.get("tracks") or ()):
            for pt in (tr.get("points") or ()):
                if len(pt) >= 2:
                    xs.append(float(pt[0]))
                    ys.append(float(pt[1]))
        if xs and ys:
            pad = 25.0
            bounds = {"min_x": min(xs) - pad, "min_y": min(ys) - pad, "max_x": max(xs) + pad, "max_y": max(ys) + pad}
        else:
            bounds = {"min_x": -500.0, "min_y": -500.0, "max_x": 500.0, "max_y": 500.0}

        return cls(
            level_dir=base,
            level_id=level_id,
            map_index=map_index,
            railways_map=railways_map,
            world_features=world_features,
            pois=pois,
            search_items=search_items,
            bounds=bounds,
            router=router,
        )

    def search(self, query: str, *, category: str = "", limit: int = 25) -> list[dict[str, Any]]:
        q = str(query or "").strip().lower()
        cat_filter = str(category or "").strip().lower()
        results: list[tuple[int, dict[str, Any]]] = []
        for item in self.search_items:
            if cat_filter and item.get("category", "").lower() != cat_filter:
                continue
            name_low = item.get("name", "").lower()
            sub_low = item.get("subtitle", "").lower()
            if not q:
                score = 2
            elif name_low.startswith(q):
                score = 0
            elif q in name_low:
                score = 1
            elif q in sub_low:
                score = 2
            else:
                continue
            results.append((score, item))
        results.sort(key=lambda pair: (pair[0], pair[1].get("name", "")))
        return [r[1] for r in results[: max(1, min(200, int(limit)))]]

    def map_payload(self) -> dict[str, Any]:
        # Lightweight edge preview polylines for Canvas 2D/3D rendering
        road_segments: list[list[list[float]]] = []
        for u_id, edges in self.router.adj.items():
            nu = self.router.nodes.get(u_id)
            if nu is None:
                continue
            for edge in edges:
                nv = self.router.nodes.get(edge.to_id)
                if nv is None:
                    continue
                road_segments.append([[round(nu.x, 1), round(nu.y, 1)], [round(nv.x, 1), round(nv.y, 1)]])
        return {
            "level": self.level_id,
            "bounds": self.bounds,
            "settlements": self.map_index.get("settlements") or [],
            "streets": self.map_index.get("streets") or [],
            "pois": self.pois,
            "railways": self.railways_map,
            "road_segments": road_segments,
        }

    def get_telemetry(self) -> dict[str, Any]:
        with self.telemetry_lock:
            return dict(self.telemetry)

    def update_telemetry(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        with self.telemetry_lock:
            self.telemetry = {
                "connected": bool(payload.get("connected", True)),
                "level": str(payload.get("level") or self.level_id),
                "x": float(payload.get("x", 0.0)),
                "y": float(payload.get("y", 0.0)),
                "z": float(payload.get("z", 0.0)),
                "heading": float(payload.get("heading", 0.0)),
                "speedMps": float(payload.get("speedMps", payload.get("speed_mps", 0.0))),
                "updatedAt": time.time(),
            }
            return dict(self.telemetry)


# --------------------------------------------------------------------------- #
# Self-contained offline HTML5 Canvas 2D + simplified 3D map UI
# --------------------------------------------------------------------------- #

_COMPANION_HTML = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RusNG Companion Map (Offline)</title>
<style>
  :root {
    --bg: #f4f6f9; --panel: #ffffff; --text: #1c2430; --muted: #5b6677;
    --border: #d5dce6; --accent: #005ca9; --road: #4b5563; --rail: #8b5cf6;
  }
  body.night {
    --bg: #0f172a; --panel: #1e293b; --text: #f1f5f9; --muted: #94a3b8;
    --border: #334155; --accent: #38bdf8; --road: #94a3b8; --rail: #c084fc;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); display: flex; height: 100vh; overflow: hidden; }
  #sidebar { width: 320px; background: var(--panel); border-right: 1px solid var(--border); padding: 12px; display: flex; flex-direction: column; gap: 10px; overflow-y: auto; }
  #mapWrap { flex: 1; position: relative; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  input[type="text"] { width: 100%; padding: 8px; border: 1px solid var(--border); border-radius: 6px; background: var(--bg); color: var(--text); }
  button { padding: 6px 10px; border: 1px solid var(--border); border-radius: 6px; background: var(--bg); color: var(--text); cursor: pointer; font-size: 12px; }
  button.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .card { border: 1px solid var(--border); border-radius: 6px; padding: 8px; font-size: 12px; }
  .item { padding: 6px; border-bottom: 1px solid var(--border); cursor: pointer; }
  .item:hover { background: var(--bg); }
  #hud { position: absolute; right: 12px; bottom: 12px; background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 12px; }
</style>
</head>
<body>
<div id="sidebar">
  <div class="row" style="justify-content:space-between;">
    <strong>RusNG Companion</strong>
    <span style="font-size:11px;color:var(--muted);">100% offline</span>
  </div>
  <div class="row">
    <button id="themeBtn">День / Ночь</button>
    <button id="modeBtn">2D / 3D</button>
    <button id="favBtn">+ Метка</button>
    <button id="clearRouteBtn">Сброс</button>
  </div>
  <input id="searchBox" type="text" placeholder="Поиск адреса, улицы, АЗС, станции...">
  <div id="searchResults" class="card" style="max-height:140px;overflow-y:auto;display:none;"></div>
  <div class="card">
    <div style="font-weight:600;margin-bottom:4px;">Слои</div>
    <div id="layerToggles" class="row"></div>
  </div>
  <div class="card">
    <div style="font-weight:600;margin-bottom:4px;">Маршрут (A* по направлению)</div>
    <div id="routeInfo" style="color:var(--muted);">Кликните на карте: старт → финиш</div>
    <div id="routeSteps" style="margin-top:6px;max-height:180px;overflow-y:auto;"></div>
  </div>
  <div class="card">
    <div style="font-weight:600;margin-bottom:4px;">Избранное (localStorage)</div>
    <div id="favList" style="color:var(--muted);">Нет меток</div>
  </div>
</div>
<div id="mapWrap">
  <canvas id="canvas"></canvas>
  <div id="hud">Телеметрия: ожидание…</div>
</div>
<script>
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
let mapData = { bounds: { min_x:-500, min_y:-500, max_x:500, max_y:500 }, road_segments:[], pois:[], railways:{}, settlements:[] };
let cam = { x:0, y:0, zoom:0.5, is3D:false };
let dragging = false, lastPt = null;
let routeStart = null, routeEnd = null, routePoly = [];
let telemetry = null;
let favorites = JSON.parse(localStorage.getItem('rusngFavorites') || '[]');
let layers = { roads:true, rail:true, azs:true, station:true, church:true, landmark:true, parking:true, shop:true, industrial:true, settlement:true, favorites:true };
const layerColors = { azs:'#ef4444', station:'#8b5cf6', church:'#d97706', landmark:'#0284c7', parking:'#2563eb', shop:'#10b981', industrial:'#64748b', settlement:'#111827' };

function saveFavs() { localStorage.setItem('rusngFavorites', JSON.stringify(favorites)); renderFavs(); }
function renderFavs() {
  const el = document.getElementById('favList');
  if (!favorites.length) { el.textContent = 'Нет меток'; return; }
  el.innerHTML = favorites.map((f,i) => `<div class="item" data-i="${i}">${f.name} (${f.x.toFixed(0)}, ${f.y.toFixed(0)})</div>`).join('');
  el.querySelectorAll('.item').forEach(node => node.onclick = () => {
    const f = favorites[+node.dataset.i]; cam.x = f.x; cam.y = f.y; draw();
  });
}

function buildToggles() {
  const wrap = document.getElementById('layerToggles');
  Object.keys(layers).forEach(k => {
    const b = document.createElement('button');
    b.textContent = k;
    if (layers[k]) b.classList.add('active');
    b.onclick = () => { layers[k] = !layers[k]; b.classList.toggle('active', layers[k]); draw(); };
    wrap.appendChild(b);
  });
}

function worldToScreen(wx, wy, wz=0) {
  const rect = canvas.getBoundingClientRect();
  const dx = (wx - cam.x) * cam.zoom;
  const dy = (wy - cam.y) * cam.zoom;
  if (!cam.is3D) return [rect.width/2 + dx, rect.height/2 - dy];
  // Simplified isometric 3D-extruded projection
  return [rect.width/2 + dx, rect.height/2 - dy * 0.62 - wz * cam.zoom * 0.8];
}

function screenToWorld(sx, sy) {
  const rect = canvas.getBoundingClientRect();
  const wx = cam.x + (sx - rect.width/2) / cam.zoom;
  const dyScale = cam.is3D ? 0.62 : 1.0;
  const wy = cam.y - (sy - rect.height/2) / (cam.zoom * dyScale);
  return [wx, wy];
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr; canvas.height = rect.height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const styles = getComputedStyle(document.body);
  ctx.fillStyle = styles.getPropertyValue('--bg');
  ctx.fillRect(0, 0, rect.width, rect.height);

  if (layers.roads) {
    ctx.strokeStyle = styles.getPropertyValue('--road');
    ctx.lineWidth = Math.max(1, cam.zoom * 2.2);
    ctx.beginPath();
    for (const seg of (mapData.road_segments || [])) {
      const a = worldToScreen(seg[0][0], seg[0][1]);
      const b = worldToScreen(seg[1][0], seg[1][1]);
      ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]);
    }
    ctx.stroke();
  }
  if (layers.rail && mapData.railways && mapData.railways.tracks) {
    ctx.strokeStyle = styles.getPropertyValue('--rail');
    ctx.lineWidth = 2; ctx.setLineDash([6,4]);
    ctx.beginPath();
    for (const tr of mapData.railways.tracks) {
      const pts = tr.points || [];
      for (let i=0; i<pts.length; i++) {
        const p = worldToScreen(pts[i][0], pts[i][1], pts[i][2]||0);
        if (i===0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
      }
    }
    ctx.stroke(); ctx.setLineDash([]);
  }
  if (routePoly.length > 1) {
    ctx.strokeStyle = '#0ea5e9'; ctx.lineWidth = 4;
    ctx.beginPath();
    routePoly.forEach((pt,i) => {
      const p = worldToScreen(pt[0], pt[1], pt[2]||0);
      if (i===0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
    });
    ctx.stroke();
  }
  for (const poi of (mapData.pois || [])) {
    const cat = (poi.category || 'landmark').toLowerCase();
    if (layers[cat] === false) continue;
    const xy = poi.world_xy || [0,0];
    const p = worldToScreen(xy[0], xy[1], poi.z||0);
    if (cam.is3D) {
      const top = worldToScreen(xy[0], xy[1], (poi.z||0) + 18);
      ctx.strokeStyle = layerColors[cat] || '#0284c7'; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(top[0], top[1]); ctx.stroke();
      ctx.fillStyle = layerColors[cat] || '#0284c7';
      ctx.beginPath(); ctx.arc(top[0], top[1], 4, 0, Math.PI*2); ctx.fill();
    } else {
      ctx.fillStyle = layerColors[cat] || '#0284c7';
      ctx.beginPath(); ctx.arc(p[0], p[1], 4.5, 0, Math.PI*2); ctx.fill();
    }
  }
  if (layers.favorites) {
    ctx.fillStyle = '#f59e0b';
    for (const f of favorites) {
      const p = worldToScreen(f.x, f.y);
      ctx.beginPath(); ctx.arc(p[0], p[1], 5.5, 0, Math.PI*2); ctx.fill();
    }
  }
  if (routeStart) {
    const p = worldToScreen(routeStart[0], routeStart[1]);
    ctx.fillStyle = '#22c55e'; ctx.beginPath(); ctx.arc(p[0], p[1], 6, 0, Math.PI*2); ctx.fill();
  }
  if (routeEnd) {
    const p = worldToScreen(routeEnd[0], routeEnd[1]);
    ctx.fillStyle = '#ef4444'; ctx.beginPath(); ctx.arc(p[0], p[1], 6, 0, Math.PI*2); ctx.fill();
  }
  if (telemetry && telemetry.connected) {
    const p = worldToScreen(telemetry.x, telemetry.y, telemetry.z||0);
    ctx.save(); ctx.translate(p[0], p[1]); ctx.rotate(-(telemetry.heading||0));
    ctx.fillStyle = '#e11d48'; ctx.beginPath(); ctx.moveTo(9,0); ctx.lineTo(-6,-5); ctx.lineTo(-6,5); ctx.closePath(); ctx.fill();
    ctx.restore();
  }
}

async function computeRoute() {
  if (!routeStart || !routeEnd) return;
  const url = `/api/route?from_x=${routeStart[0]}&from_y=${routeStart[1]}&to_x=${routeEnd[0]}&to_y=${routeEnd[1]}`;
  const res = await fetch(url).then(r => r.json());
  const info = document.getElementById('routeInfo');
  const steps = document.getElementById('routeSteps');
  if (!res.ok) { routePoly = []; info.textContent = res.error || 'Маршрут не найден'; steps.innerHTML = ''; draw(); return; }
  routePoly = res.polyline || [];
  info.textContent = `${(res.distance_m/1000).toFixed(2)} км · ETA ${(res.eta_s/60).toFixed(1)} мин · далее: ${res.next_street}`;
  steps.innerHTML = (res.steps||[]).map(s => `<div class="item">${s.instruction} (${s.distance_m} м)</div>`).join('');
  draw();
}

canvas.addEventListener('mousedown', e => { dragging = true; lastPt = [e.clientX, e.clientY]; });
window.addEventListener('mouseup', () => { dragging = false; });
canvas.addEventListener('mousemove', e => {
  if (!dragging || !lastPt) return;
  const dx = e.clientX - lastPt[0], dy = e.clientY - lastPt[1];
  lastPt = [e.clientX, e.clientY];
  cam.x -= dx / cam.zoom; cam.y += dy / (cam.zoom * (cam.is3D ? 0.62 : 1.0));
  draw();
});
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  cam.zoom *= e.deltaY < 0 ? 1.15 : 0.87;
  cam.zoom = Math.max(0.02, Math.min(20, cam.zoom));
  draw();
}, { passive:false });
canvas.addEventListener('click', e => {
  const rect = canvas.getBoundingClientRect();
  const w = screenToWorld(e.clientX - rect.left, e.clientY - rect.top);
  if (!routeStart || routeEnd) { routeStart = w; routeEnd = null; routePoly = []; }
  else { routeEnd = w; computeRoute(); }
  draw();
});

document.getElementById('themeBtn').onclick = () => { document.body.classList.toggle('night'); draw(); };
document.getElementById('modeBtn').onclick = () => { cam.is3D = !cam.is3D; draw(); };
document.getElementById('favBtn').onclick = () => {
  const name = prompt('Название метки:', 'Метка');
  if (!name) return;
  favorites.push({ name, x: cam.x, y: cam.y }); saveFavs(); draw();
};
document.getElementById('clearRouteBtn').onclick = () => { routeStart = null; routeEnd = null; routePoly = []; document.getElementById('routeInfo').textContent = 'Кликните на карте: старт → финиш'; document.getElementById('routeSteps').innerHTML = ''; draw(); };
document.getElementById('searchBox').addEventListener('input', async e => {
  const q = e.target.value.trim();
  const box = document.getElementById('searchResults');
  if (!q) { box.style.display = 'none'; return; }
  const data = await fetch('/api/search?q=' + encodeURIComponent(q)).then(r => r.json());
  const items = data.results || [];
  box.style.display = 'block';
  box.innerHTML = items.map((it,i) => `<div class="item" data-i="${i}"><strong>${it.name}</strong><br><span style="color:var(--muted)">${it.subtitle||it.category}</span></div>`).join('') || '<div class="item">Ничего не найдено</div>';
  box.querySelectorAll('.item[data-i]').forEach(node => node.onclick = () => {
    const it = items[+node.dataset.i]; cam.x = it.xy[0]; cam.y = it.xy[1]; cam.zoom = Math.max(cam.zoom, 1.2); draw();
  });
});

async function pollTelemetry() {
  try {
    telemetry = await fetch('/api/telemetry').then(r => r.json());
    const hud = document.getElementById('hud');
    if (telemetry.connected) {
      hud.textContent = `Игрок: (${telemetry.x.toFixed(0)}, ${telemetry.y.toFixed(0)}) · ${(telemetry.speedMps*3.6).toFixed(0)} км/ч`;
      draw();
    } else {
      hud.textContent = 'Телеметрия: ожидание BeamNG…';
    }
  } catch {}
}

window.addEventListener('resize', draw);
buildToggles(); renderFavs();
fetch('/api/map').then(r => r.json()).then(data => {
  mapData = data;
  const b = data.bounds;
  cam.x = (b.min_x + b.max_x) / 2; cam.y = (b.min_y + b.max_y) / 2;
  const span = Math.max(100, b.max_x - b.min_x, b.max_y - b.min_y);
  cam.zoom = Math.min(canvas.clientWidth, canvas.clientHeight) * 0.85 / span;
  draw();
});
setInterval(pollTelemetry, 1000);
</script>
</body>
</html>
"""


def make_handler(state: CompanionState) -> type[BaseHTTPRequestHandler]:
    """Create a thread-safe HTTP request handler bound to ``state``."""

    class CompanionHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Mapping[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: str, status: int = 200) -> None:
            raw = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path in {"/", "/index.html"}:
                self._send_html(_COMPANION_HTML)
                return
            if parsed.path == "/api/health":
                self._send_json({"ok": True, "offline": True, "level": state.level_id})
                return
            if parsed.path == "/api/map":
                self._send_json(state.map_payload())
                return
            if parsed.path == "/api/search":
                q = (qs.get("q") or [""])[0]
                cat = (qs.get("category") or [""])[0]
                limit = int((qs.get("limit") or ["25"])[0])
                self._send_json({"query": q, "results": state.search(q, category=cat, limit=limit)})
                return
            if parsed.path == "/api/route":
                try:
                    fx = float((qs.get("from_x") or [""])[0])
                    fy = float((qs.get("from_y") or [""])[0])
                    tx = float((qs.get("to_x") or [""])[0])
                    ty = float((qs.get("to_y") or [""])[0])
                except ValueError:
                    self._send_json({"ok": False, "error": "Invalid coordinates"}, status=400)
                    return
                res = state.router.route((fx, fy), (tx, ty))
                self._send_json(res, status=200)
                return
            if parsed.path == "/api/telemetry":
                self._send_json(state.get_telemetry())
                return
            self._send_json({"ok": False, "error": "Not found"}, status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/telemetry":
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("Expected JSON object")
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                    self._send_json({"ok": False, "error": "Invalid JSON body"}, status=400)
                    return
                updated = state.update_telemetry(payload)
                self._send_json({"ok": True, "telemetry": updated})
                return
            self._send_json({"ok": False, "error": "Not found"}, status=404)

    return CompanionHandler


def create_server(
    level_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, CompanionState]:
    """Create a configured ``ThreadingHTTPServer`` without starting the loop."""
    state = CompanionState.from_level_dir(level_dir)
    server = ThreadingHTTPServer((host, int(port)), make_handler(state))
    return server, state


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline RusNG Companion Map & Navigation Server")
    parser.add_argument("--level-dir", required=True, help="Path to built level directory")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--write-lua",
        action="store_true",
        help="Generate lightweight rusng<PascalLevel>Companion.lua inside --level-dir",
    )
    args = parser.parse_args(argv)

    state = CompanionState.from_level_dir(args.level_dir)
    if args.write_lua:
        lua_path = write_companion_lua(args.level_dir, state.level_id, host=args.host, port=args.port)
        print(f"Wrote Lua bridge: {lua_path}")

    server = ThreadingHTTPServer((args.host, int(args.port)), make_handler(state))
    print(f"RusNG Companion (offline) serving {state.level_id} at http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
