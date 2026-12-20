"""Russian PDD Driving School scenario generator, deterministic evaluator, and Lua emitter.

Sources scenarios strictly from ``RoadNetworkIR`` (stop lines, signalized
junctions, level crossings, speed limits) and ``WorldFeatureIR`` (parking POIs).

Lua naming contract (matches ``night_lighting.py`` and ``navgraph.py``):
- CamelCase, underscore-free GE extension stem:
  ``rusng<PascalLevel>DrivingSchool`` -> ``lua/ge/extensions/rusng<PascalLevel>DrivingSchool.lua``
- Exposes ``M.load``, ``M.unload``, ``M.onExtensionLoaded = M.load``,
  ``M.onExtensionUnloaded = M.unload``, ``M.evaluateTelemetry``, ``M.getScenarios``.
- Never mutates any global BeamNG user setting.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ivanovo2beam.roads.semantics import RoadNetworkIR
    from ivanovo2beam.world_ir import WorldFeatureIR, WorldFeatureRegistry

__all__ = [
    "DEFAULT_PENALTIES",
    "PddEvaluationResult",
    "PddScenarioSpec",
    "PddTelemetrySample",
    "build_pdd_scenarios",
    "driving_school_extension_name",
    "evaluate_pdd_run",
    "export_driving_school",
    "render_driving_school_lua",
]

DEFAULT_PENALTIES: dict[str, int] = {
    "speeding": 10,
    "red_light": 25,
    "stop_line": 15,
    "lane_keeping": 5,
    "rail_crossing_speed": 20,
    "parking_miss": 20,
    "parking_angle": 10,
    "parking_not_stopped": 10,
}

_MAX_SCORE = 100
_PASSING_SCORE = 75
_STOP_SPEED_KPH = 2.0
_MIN_STOP_S = 1.0
_SPEED_TOLERANCE_KPH = 2.0
_RAIL_SPEED_LIMIT_KPH = 40.0


def driving_school_extension_name(level_id: str) -> str:
    """Return underscore-free camelCase Lua GE extension stem for ``level_id``."""
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", str(level_id)) if p]
    pascal = "".join(p.capitalize() for p in parts) or "Level"
    return f"rusng{pascal}DrivingSchool"


@dataclass(frozen=True, slots=True)
class PddScenarioSpec:
    """Serializable Russian PDD Driving School scenario definition."""

    scenario_id: str
    title: str
    mode: str
    start_xy: tuple[float, float]
    target_xy: tuple[float, float]
    speed_limit_kph: float = 60.0
    lane_half_width_m: float = 1.75
    rail_speed_limit_kph: float = _RAIL_SPEED_LIMIT_KPH
    stop_lines: tuple[dict[str, Any], ...] = ()
    red_light_zones: tuple[dict[str, Any], ...] = ()
    rail_crossings: tuple[dict[str, Any], ...] = ()
    parking_box: dict[str, Any] | None = None
    passing_score: int = _PASSING_SCORE
    source_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenarioId": self.scenario_id,
            "title": self.title,
            "mode": self.mode,
            "startXy": [round(self.start_xy[0], 3), round(self.start_xy[1], 3)],
            "targetXy": [round(self.target_xy[0], 3), round(self.target_xy[1], 3)],
            "speedLimitKph": round(float(self.speed_limit_kph), 1),
            "laneHalfWidthM": round(float(self.lane_half_width_m), 2),
            "railSpeedLimitKph": round(float(self.rail_speed_limit_kph), 1),
            "stopLines": list(self.stop_lines),
            "redLightZones": list(self.red_light_zones),
            "railCrossings": list(self.rail_crossings),
            "parkingBox": dict(self.parking_box) if self.parking_box is not None else None,
            "passingScore": int(self.passing_score),
            "sourceIds": list(self.source_ids),
        }


@dataclass(frozen=True, slots=True)
class PddTelemetrySample:
    """Single deterministic telemetry frame for PDD scoring."""

    t_s: float
    x: float
    y: float
    speed_kph: float
    heading_deg: float = 0.0
    signal_state: str = "green"
    lateral_offset_m: float = 0.0


@dataclass(frozen=True, slots=True)
class PddEvaluationResult:
    """Deterministic result from :func:`evaluate_pdd_run`."""

    passed: bool
    score: int
    max_score: int
    violations: tuple[dict[str, Any], ...] = ()
    breakdown: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "score": self.score,
            "maxScore": self.max_score,
            "violations": list(self.violations),
            "breakdown": dict(self.breakdown),
        }


def _angle_diff_deg(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


def evaluate_pdd_run(
    scenario: PddScenarioSpec,
    samples: Sequence[PddTelemetrySample],
    *,
    penalties: dict[str, int] | None = None,
) -> PddEvaluationResult:
    """Deterministically evaluate telemetry samples against Russian PDD rules.

    Checks:
    1. Speed limits (with ``2.0 km/h`` exam tolerance).
    2. Red-light compliance inside ``red_light_zones``.
    3. Stop-line compliance (full stop ``<= 2.0 km/h`` for ``>= 1.0 s``).
    4. Lane keeping (``abs(lateral_offset_m) <= lane_half_width_m``).
    5. Rail crossing speed limit.
    6. Parking box position, heading alignment, and final stop.
    """
    pen = {**DEFAULT_PENALTIES, **(penalties or {})}
    if not samples:
        return PddEvaluationResult(
            passed=False,
            score=0,
            max_score=_MAX_SCORE,
            violations=({"rule": "no_telemetry", "t_s": 0.0, "penalty": _MAX_SCORE},),
            breakdown={"no_telemetry": _MAX_SCORE},
        )

    violations: list[dict[str, Any]] = []
    breakdown: dict[str, int] = {}

    def _add_violation(rule: str, t_s: float, detail: str) -> None:
        pts = int(pen.get(rule, 0))
        violations.append({"rule": rule, "t_s": round(t_s, 2), "penalty": pts, "detail": detail})
        breakdown[rule] = breakdown.get(rule, 0) + pts

    # Track one-shot violation flags per rule/zone so a single mistake is not
    # double-charged on every consecutive telemetry tick.
    speeding_active = False
    lane_active = False
    red_light_triggered: set[str] = set()
    rail_triggered: set[str] = set()
    stop_line_stopped_s: dict[str, float] = {str(sl["id"]): 0.0 for sl in scenario.stop_lines}
    stop_line_entered: set[str] = set()
    stop_line_penalized: set[str] = set()

    prev_t = samples[0].t_s
    for idx, s in enumerate(samples):
        dt = max(0.0, s.t_s - prev_t) if idx > 0 else 0.0
        prev_t = s.t_s

        # 1. Speed limit
        if s.speed_kph > scenario.speed_limit_kph + _SPEED_TOLERANCE_KPH:
            if not speeding_active:
                speeding_active = True
                _add_violation(
                    "speeding",
                    s.t_s,
                    f"{s.speed_kph:.1f} km/h > {scenario.speed_limit_kph:.1f} km/h",
                )
        else:
            speeding_active = False

        # 2. Lane keeping
        if abs(s.lateral_offset_m) > scenario.lane_half_width_m:
            if not lane_active:
                lane_active = True
                _add_violation(
                    "lane_keeping",
                    s.t_s,
                    f"offset {s.lateral_offset_m:.2f} m > {scenario.lane_half_width_m:.2f} m",
                )
        else:
            lane_active = False

        # 3. Red-light compliance
        for zone in scenario.red_light_zones:
            zid = str(zone["id"])
            zx, zy = float(zone["xy"][0]), float(zone["xy"][1])
            zr = float(zone.get("radius_m", 6.0))
            if (
                zid not in red_light_triggered
                and math.hypot(s.x - zx, s.y - zy) <= zr
                and s.signal_state.lower() == "red"
                and s.speed_kph > _STOP_SPEED_KPH
            ):
                red_light_triggered.add(zid)
                _add_violation("red_light", s.t_s, f"ran red light at {zid}")

        # 4. Stop-line compliance
        for sl in scenario.stop_lines:
            sl_id = str(sl["id"])
            sx, sy = float(sl["xy"][0]), float(sl["xy"][1])
            sr = float(sl.get("radius_m", 5.0))
            dist = math.hypot(s.x - sx, s.y - sy)
            if dist <= sr:
                stop_line_entered.add(sl_id)
                if s.speed_kph <= _STOP_SPEED_KPH:
                    stop_line_stopped_s[sl_id] = stop_line_stopped_s.get(sl_id, 0.0) + max(dt, 0.1 if idx == 0 else 0.0)
            elif sl_id in stop_line_entered and sl_id not in stop_line_penalized:
                if stop_line_stopped_s.get(sl_id, 0.0) < _MIN_STOP_S:
                    stop_line_penalized.add(sl_id)
                    _add_violation("stop_line", s.t_s, f"failed full stop at {sl_id}")

        # 5. Rail crossing speed
        for rc in scenario.rail_crossings:
            rc_id = str(rc["id"])
            rx, ry = float(rc["xy"][0]), float(rc["xy"][1])
            rr = float(rc.get("radius_m", 10.0))
            limit_kph = float(rc.get("speed_limit_kph", scenario.rail_speed_limit_kph))
            if (
                rc_id not in rail_triggered
                and math.hypot(s.x - rx, s.y - ry) <= rr
                and s.speed_kph > limit_kph
            ):
                rail_triggered.add(rc_id)
                _add_violation(
                    "rail_crossing_speed",
                    s.t_s,
                    f"{s.speed_kph:.1f} km/h > {limit_kph:.1f} km/h at {rc_id}",
                )

    # Check any stop lines entered where the run ended before leaving without stopping
    last = samples[-1]
    for sl_id in stop_line_entered:
        if sl_id not in stop_line_penalized and stop_line_stopped_s.get(sl_id, 0.0) < _MIN_STOP_S:
            stop_line_penalized.add(sl_id)
            _add_violation("stop_line", last.t_s, f"insufficient stop at {sl_id}")

    # 6. Parking box check on final sample
    if scenario.parking_box is not None:
        pb = scenario.parking_box
        px, py = float(pb["xy"][0]), float(pb["xy"][1])
        half_len = float(pb.get("half_length_m", 3.0))
        half_wid = float(pb.get("half_width_m", 1.5))
        target_heading = float(pb.get("heading_deg", 0.0))
        max_angle_err = float(pb.get("max_angle_err_deg", 12.0))

        dx = last.x - px
        dy = last.y - py
        rad = math.radians(-target_heading)
        local_x = dx * math.cos(rad) - dy * math.sin(rad)
        local_y = dx * math.sin(rad) + dy * math.cos(rad)
        if abs(local_x) > half_len or abs(local_y) > half_wid:
            _add_violation("parking_miss", last.t_s, "vehicle outside parking box")
        if _angle_diff_deg(last.heading_deg, target_heading) > max_angle_err:
            _add_violation("parking_angle", last.t_s, "parking heading misaligned")
        if last.speed_kph > 1.0:
            _add_violation("parking_not_stopped", last.t_s, f"final speed {last.speed_kph:.1f} km/h")

    total_penalty = sum(breakdown.values())
    score = max(0, _MAX_SCORE - total_penalty)
    return PddEvaluationResult(
        passed=score >= scenario.passing_score,
        score=score,
        max_score=_MAX_SCORE,
        violations=tuple(violations),
        breakdown=breakdown,
    )


def build_pdd_scenarios(
    road_ir: RoadNetworkIR,
    features: WorldFeatureRegistry | Iterable[WorldFeatureIR] = (),
    *,
    level_id: str = "rusng",
) -> list[PddScenarioSpec]:
    """Generate deterministic Russian PDD Driving School scenarios from IR."""
    scenarios: list[PddScenarioSpec] = []

    # 1. Urban speed & stop-line / red-light exam from signalized junction
    signalized = sorted((j for j in road_ir.junctions if j.signalized), key=lambda j: j.junction_id)
    if signalized:
        j = signalized[0]
        stop_lines = tuple(
            {
                "id": sl.stop_line_id,
                "xy": [round(sl.xy[0], 3), round(sl.xy[1], 3)],
                "radius_m": 5.0,
                "gostCode": sl.gost_code,
            }
            for sl in j.stop_lines
        )
        red_zones = (
            {
                "id": j.junction_id,
                "xy": [round(j.xy[0], 3), round(j.xy[1], 3)],
                "radius_m": 8.0,
            },
        )
        start_xy = stop_lines[0]["xy"] if stop_lines else j.xy
        scenarios.append(
            PddScenarioSpec(
                scenario_id=f"{level_id}-pdd-city-signals",
                title="PDD City Signals & Stop-Line Exam",
                mode="city_signals",
                start_xy=(float(start_xy[0]), float(start_xy[1])),
                target_xy=(float(j.xy[0]), float(j.xy[1])),
                speed_limit_kph=60.0,
                lane_half_width_m=1.75,
                stop_lines=stop_lines,
                red_light_zones=red_zones,
                source_ids=(j.junction_id,),
            )
        )

    # 2. Rail level crossing scenario
    if road_ir.level_crossings:
        rc = sorted(road_ir.level_crossings, key=lambda c: c.crossing_id)[0]
        scenarios.append(
            PddScenarioSpec(
                scenario_id=f"{level_id}-pdd-rail-crossing",
                title="PDD Level Crossing Safety Exam",
                mode="rail_crossing",
                start_xy=(float(rc.xy[0]) - 40.0, float(rc.xy[1])),
                target_xy=(float(rc.xy[0]) + 40.0, float(rc.xy[1])),
                speed_limit_kph=60.0,
                rail_speed_limit_kph=_RAIL_SPEED_LIMIT_KPH,
                rail_crossings=(
                    {
                        "id": rc.crossing_id,
                        "xy": [round(rc.xy[0], 3), round(rc.xy[1], 3)],
                        "radius_m": 12.0,
                        "speed_limit_kph": _RAIL_SPEED_LIMIT_KPH,
                        "hasBarrier": rc.has_barrier,
                    },
                ),
                source_ids=(rc.crossing_id, rc.segment_id),
            )
        )

    # 3. Parking precision scenario from first WorldFeatureIR with parking/shop/garage role
    feats = sorted(features, key=lambda f: f.stable_id)
    if feats:
        pf = next(
            (f for f in feats if f.category.lower() in {"parking", "garage", "shop"}),
            feats[0],
        )
        scenarios.append(
            PddScenarioSpec(
                scenario_id=f"{level_id}-pdd-parking",
                title="PDD Precision Parking Exam",
                mode="parking",
                start_xy=(float(pf.world_xy[0]) - 15.0, float(pf.world_xy[1])),
                target_xy=(float(pf.world_xy[0]), float(pf.world_xy[1])),
                speed_limit_kph=20.0,
                parking_box={
                    "xy": [round(pf.world_xy[0], 3), round(pf.world_xy[1], 3)],
                    "half_length_m": 3.0,
                    "half_width_m": 1.6,
                    "heading_deg": 0.0,
                    "max_angle_err_deg": 12.0,
                },
                source_ids=(pf.stable_id,),
            )
        )

    return scenarios


def render_driving_school_lua(level_id: str, data_rel_path: str) -> str:
    """Render underscore-free camelCase level-scoped BeamNG GE Lua extension."""
    ext_name = driving_school_extension_name(level_id)
    return f"""-- Auto-generated by ivanovo2beam.gameplay.driving_school
-- Level-scoped Russian PDD Driving School extension: {ext_name}
local M = {{}}

local DATA_PATH = "{data_rel_path}"
local state = {{
  loaded = false,
  scenarios = {{}},
  penalties = {{
    speeding = {DEFAULT_PENALTIES["speeding"]},
    red_light = {DEFAULT_PENALTIES["red_light"]},
    stop_line = {DEFAULT_PENALTIES["stop_line"]},
    lane_keeping = {DEFAULT_PENALTIES["lane_keeping"]},
    rail_crossing_speed = {DEFAULT_PENALTIES["rail_crossing_speed"]},
    parking_miss = {DEFAULT_PENALTIES["parking_miss"]},
    parking_angle = {DEFAULT_PENALTIES["parking_angle"]},
    parking_not_stopped = {DEFAULT_PENALTIES["parking_not_stopped"]},
  }},
}}

local function dist2d(ax, ay, bx, by)
  local dx = ax - bx
  local dy = ay - by
  return math.sqrt(dx * dx + dy * dy)
end

local function angleDiffDeg(a, b)
  local d = (a - b + 180.0) % 360.0 - 180.0
  return math.abs(d)
end

function M.getScenarios()
  return state.scenarios
end

function M.evaluateTelemetry(scenario, samples)
  if not samples or #samples == 0 then
    return {{ passed = false, score = 0, maxScore = 100, violations = {{}}, breakdown = {{ no_telemetry = 100 }} }}
  end
  local pen = state.penalties
  local violations = {{}}
  local breakdown = {{}}
  local function addViolation(rule, t_s, detail)
    local pts = pen[rule] or 0
    table.insert(violations, {{ rule = rule, t_s = t_s, penalty = pts, detail = detail }})
    breakdown[rule] = (breakdown[rule] or 0) + pts
  end

  local speedLimit = scenario.speedLimitKph or 60.0
  local laneHalf = scenario.laneHalfWidthM or 1.75
  local speedingActive = false
  local laneActive = false
  local redTriggered = {{}}
  local railTriggered = {{}}
  local stopStoppedS = {{}}
  local stopEntered = {{}}
  local stopPenalized = {{}}

  local prevT = samples[1].t_s or 0.0
  for idx, s in ipairs(samples) do
    local t = s.t_s or 0.0
    local dt = idx > 1 and math.max(0.0, t - prevT) or 0.0
    prevT = t
    local spd = s.speed_kph or 0.0
    if spd > speedLimit + 2.0 then
      if not speedingActive then
        speedingActive = true
        addViolation("speeding", t, string.format("%.1f > %.1f", spd, speedLimit))
      end
    else
      speedingActive = false
    end

    local lat = math.abs(s.lateral_offset_m or 0.0)
    if lat > laneHalf then
      if not laneActive then
        laneActive = true
        addViolation("lane_keeping", t, string.format("%.2f > %.2f", lat, laneHalf))
      end
    else
      laneActive = false
    end

    for _, z in ipairs(scenario.redLightZones or {{}}) do
      local zid = tostring(z.id)
      if not redTriggered[zid] and dist2d(s.x, s.y, z.xy[1], z.xy[2]) <= (z.radius_m or 6.0) then
        if tostring(s.signal_state or "green"):lower() == "red" and spd > 2.0 then
          redTriggered[zid] = true
          addViolation("red_light", t, zid)
        end
      end
    end

    for _, sl in ipairs(scenario.stopLines or {{}}) do
      local sid = tostring(sl.id)
      local d = dist2d(s.x, s.y, sl.xy[1], sl.xy[2])
      if d <= (sl.radius_m or 5.0) then
        stopEntered[sid] = true
        if spd <= 2.0 then
          stopStoppedS[sid] = (stopStoppedS[sid] or 0.0) + (idx == 1 and 0.1 or dt)
        end
      elseif stopEntered[sid] and not stopPenalized[sid] then
        if (stopStoppedS[sid] or 0.0) < 1.0 then
          stopPenalized[sid] = true
          addViolation("stop_line", t, sid)
        end
      end
    end

    for _, rc in ipairs(scenario.railCrossings or {{}}) do
      local rid = tostring(rc.id)
      if not railTriggered[rid] and dist2d(s.x, s.y, rc.xy[1], rc.xy[2]) <= (rc.radius_m or 10.0) then
        local lim = rc.speed_limit_kph or scenario.railSpeedLimitKph or 40.0
        if spd > lim then
          railTriggered[rid] = true
          addViolation("rail_crossing_speed", t, rid)
        end
      end
    end
  end

  local last = samples[#samples]
  for sid, _ in pairs(stopEntered) do
    if not stopPenalized[sid] and (stopStoppedS[sid] or 0.0) < 1.0 then
      stopPenalized[sid] = true
      addViolation("stop_line", last.t_s or 0.0, sid)
    end
  end

  if scenario.parkingBox then
    local pb = scenario.parkingBox
    local rad = math.rad(-(pb.heading_deg or 0.0))
    local dx = last.x - pb.xy[1]
    local dy = last.y - pb.xy[2]
    local lx = dx * math.cos(rad) - dy * math.sin(rad)
    local ly = dx * math.sin(rad) + dy * math.cos(rad)
    if math.abs(lx) > (pb.half_length_m or 3.0) or math.abs(ly) > (pb.half_width_m or 1.5) then
      addViolation("parking_miss", last.t_s or 0.0, "outside")
    end
    if angleDiffDeg(last.heading_deg or 0.0, pb.heading_deg or 0.0) > (pb.max_angle_err_deg or 12.0) then
      addViolation("parking_angle", last.t_s or 0.0, "heading")
    end
    if (last.speed_kph or 0.0) > 1.0 then
      addViolation("parking_not_stopped", last.t_s or 0.0, "speed")
    end
  end

  local total = 0
  for _, v in pairs(breakdown) do
    total = total + v
  end
  local score = math.max(0, 100 - total)
  return {{
    passed = score >= (scenario.passingScore or {_PASSING_SCORE}),
    score = score,
    maxScore = 100,
    violations = violations,
    breakdown = breakdown,
  }}
end

function M.load()
  if state.loaded then
    return
  end
  state.loaded = true
  if jsonReadFile then
    local data = jsonReadFile(DATA_PATH)
    if data and data.scenarios then
      state.scenarios = data.scenarios
    end
  end
end

function M.unload()
  state.loaded = false
  state.scenarios = {{}}
end

M.onExtensionLoaded = M.load
M.onExtensionUnloaded = M.unload

return M
"""


def export_driving_school(
    road_ir: RoadNetworkIR,
    features: WorldFeatureRegistry | Iterable[WorldFeatureIR],
    output_root: str | Path,
    *,
    level_id: str = "rusng",
) -> dict[str, Path]:
    """Write ``levels/<level_id>/driving_school.json`` and Lua GE extension."""
    root = Path(output_root)
    scenarios = build_pdd_scenarios(road_ir, features, level_id=level_id)

    data_rel = f"/levels/{level_id}/driving_school.json"
    data_path = root / "levels" / level_id / "driving_school.json"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "levelId": level_id,
                "extensionName": driving_school_extension_name(level_id),
                "penalties": dict(DEFAULT_PENALTIES),
                "scenarios": [s.to_dict() for s in scenarios],
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    ext_name = driving_school_extension_name(level_id)
    lua_path = root / "lua" / "ge" / "extensions" / f"{ext_name}.lua"
    lua_path.parent.mkdir(parents=True, exist_ok=True)
    lua_path.write_text(render_driving_school_lua(level_id, data_rel), encoding="utf-8")

    return {"data": data_path, "lua": lua_path}
