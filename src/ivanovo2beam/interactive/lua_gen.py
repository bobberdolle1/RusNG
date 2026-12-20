"""Generator for level-scoped camelCase BeamNG 0.41 Lua Physics LOD extension.

Emits ``lua/ge/extensions/rusng<PascalLevel>Interactive.lua`` (strictly
underscore-free camelCase stem) with ``M.onExtensionLoaded = M.load`` so
BeamNG 0.41 loads it cleanly via ``extensions.load("<stem>")``.

Runtime guarantees baked into the generated Lua:
- Completely inert (early return) when ``config.enabled`` is ``false``.
- Keeps props static afar; promotes inside ``activateRadiusM`` within strict
  ``maxSwapsPerFrame`` and ``maxActiveDynamic`` caps.
- Demotes beyond ``deactivateRadiusM`` (hysteresis margin).
- Persists displaced/damaged state across sleep/deactivation cycles.
- Sleeps/simplifies active dynamic props once ``velocity < settleVelocityEps``
  for ``settleTimeS`` seconds.
- Zero modifications to global BeamNG user settings.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ivanovo2beam.interactive.physics_lod import (
    InteractiveConfig,
    InteractivePropSpec,
    export_interactive_manifest,
)


def level_to_pascal_case(level_id: str) -> str:
    """Convert ``level_id`` (e.g. ``ivanovo_city_slice``) to ``IvanovoCitySlice``.

    Strips all non-alphanumeric separators so the resulting extension stem is
    guaranteed underscore-free.
    """
    tokens = [tok for tok in re.split(r"[^A-Za-z0-9]+", level_id.strip()) if tok]
    if not tokens:
        raise ValueError(f"Cannot derive PascalCase name from level_id={level_id!r}")
    return "".join(tok[:1].upper() + tok[1:].lower() for tok in tokens)


def interactive_extension_stem(level_id: str) -> str:
    """Return underscore-free camelCase stem ``rusng<PascalLevel>Interactive``."""
    return f"rusng{level_to_pascal_case(level_id)}Interactive"


_INTERACTIVE_LUA_TEMPLATE = r"""-- RusNG Interactive Roadside Prop Physics LOD Manager (BeamNG 0.41)
-- Auto-generated level-scoped GE extension: __EXT_STEM__.lua
-- Default opt-in (enabled = false). NEVER modifies global BeamNG user settings.

local M = {}

local LEVEL_ID = __LEVEL_ID__
local EXT_STEM = __EXT_STEM_STR__
local MANIFEST_PATH = __MANIFEST_VFS_PATH__
local STATE_SAVE_PATH = __STATE_SAVE_PATH__

local config = nil
local propsById = {}
local statesById = {}
local gridCells = {}
local activeDynamic = {}
local activeDynamicCount = 0
local loaded = false

local function cellKey(cx, cy)
  return tostring(cx) .. ':' .. tostring(cy)
end

local function worldToCell(x, y, cellSize)
  return math.floor(x / cellSize), math.floor(y / cellSize)
end

local function insertIntoGrid(propId, x, y)
  if not config then return end
  local cs = config.cellSizeM or 64.0
  local cx, cy = worldToCell(x, y, cs)
  local key = cellKey(cx, cy)
  local st = statesById[propId]
  if st and st.cellKey == key then return end
  if st and st.cellKey and gridCells[st.cellKey] then
    gridCells[st.cellKey][propId] = nil
  end
  if not gridCells[key] then
    gridCells[key] = {}
  end
  gridCells[key][propId] = true
  if st then
    st.cellKey = key
  end
end

local function categoryEnabled(category)
  if not config or not config.enabled then return false end
  local cats = config.categories or {}
  local c = cats[category]
  return c ~= nil and c.enabled == true
end

local function categoryConfig(category)
  if not config or not config.categories then return nil end
  return config.categories[category]
end

local function dist2D(x1, y1, x2, y2)
  local dx = x1 - x2
  local dy = y1 - y2
  return math.sqrt(dx * dx + dy * dy)
end

local function getPlayerPos()
  local veh = (be and be.getPlayerVehicle) and be:getPlayerVehicle(0) or nil
  if veh and veh.getPosition then
    local p = veh:getPosition()
    if p and p.x and p.y and p.z then return p.x, p.y, p.z end
  end
  if core_camera and core_camera.getPosition then
    local p = core_camera.getPosition()
    if p and p.x and p.y and p.z then return p.x, p.y, p.z end
  end
  return nil, nil, nil
end

local function getDynamicVelocity(obj)
  if not obj then return 0.0 end
  if obj.getVelocity then
    local v = obj:getVelocity()
    if v and v.x and v.y and v.z then
      return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
    end
  end
  return 0.0
end

local function applyStaticTransform(propId, state)
  local spec = propsById[propId]
  if not spec or not state or not scenetree or not scenetree.findObject then return end
  local obj = scenetree.findObject(spec.staticObjectName)
  if not obj then return end
  if obj.setPosition and state.pos and #state.pos == 3 and Point3F then
    obj:setPosition(Point3F(state.pos[1], state.pos[2], state.pos[3]))
  end
  if obj.setHidden then
    obj:setHidden(false)
  end
end

local function hideStaticForDynamic(propId)
  local spec = propsById[propId]
  if not spec or not scenetree or not scenetree.findObject then return end
  local obj = scenetree.findObject(spec.staticObjectName)
  if obj and obj.setHidden then
    obj:setHidden(true)
  end
end

local function sleepDynamicProp(propId, state)
  if activeDynamic[propId] then
    activeDynamic[propId] = nil
    if activeDynamicCount > 0 then
      activeDynamicCount = activeDynamicCount - 1
    end
  end
  local spec = propsById[propId]
  if state.dynObj then
    if state.dynObj.getPosition then
      local p = state.dynObj:getPosition()
      if p and p.x and p.y and p.z then
        state.pos = {p.x, p.y, p.z}
        if spec and spec.pos then
          local orig = spec.pos
          state.displaced = dist2D(p.x, p.y, orig[1], orig[2]) > 0.001
        end
        insertIntoGrid(propId, p.x, p.y)
      end
    end
    if state.dynObj.delete then
      state.dynObj:delete()
    end
    state.dynObj = nil
  end
  state.mode = 'settled'
  state.settleElapsed = 0.0
  applyStaticTransform(propId, state)
end

local function restoreStaticProp(propId, state)
  if activeDynamic[propId] then
    activeDynamic[propId] = nil
    if activeDynamicCount > 0 then
      activeDynamicCount = activeDynamicCount - 1
    end
  end
  if state.dynObj and state.dynObj.delete then
    state.dynObj:delete()
  end
  state.dynObj = nil
  if config and config.persistState and (state.displaced or state.damaged) then
    state.mode = 'settled'
    applyStaticTransform(propId, state)
  else
    local spec = propsById[propId]
    if spec and spec.pos then
      local orig = spec.pos
      state.pos = {orig[1], orig[2], orig[3]}
      insertIntoGrid(propId, orig[1], orig[2])
    end
    state.displaced = false
    state.damaged = false
    state.damageAmount = 0.0
    state.mode = 'static'
    applyStaticTransform(propId, state)
  end
end

local function activateDynamicProp(propId, state)
  local spec = propsById[propId]
  if not spec or not state then return false end
  local catCfg = categoryConfig(spec.category)
  if not catCfg or not catCfg.enabled then return false end
  hideStaticForDynamic(propId)
  state.mode = 'dynamic'
  state.settleElapsed = 0.0
  -- Dynamic jbeam vehicle spawning is gated by nativeJbeam availability so
  -- categories without a stock 0.41 jbeam remain safe no-ops until wired.
  if catCfg.nativeJbeam and core_vehicles and core_vehicles.spawnNewVehicle and vec3 then
    local spawnOpts = {
      pos = vec3(state.pos[1], state.pos[2], state.pos[3]),
      autoEnterVehicle = false,
      cling = false,
    }
    local ok, veh = pcall(core_vehicles.spawnNewVehicle, catCfg.nativeJbeam, spawnOpts)
    if ok and veh then
      state.dynObj = veh
    end
  end
  activeDynamic[propId] = true
  activeDynamicCount = activeDynamicCount + 1
  return true
end

function M.saveState()
  if not config or not config.persistState or type(jsonWriteFile) ~= 'function' then return false end
  local records = {}
  for pid, st in pairs(statesById) do
    if st.displaced or st.damaged or st.mode == 'settled' then
      records[#records + 1] = {
        id = pid,
        mode = st.mode,
        pos = st.pos,
        rot = st.rot,
        damaged = st.damaged,
        damageAmount = st.damageAmount,
        displaced = st.displaced,
      }
    end
  end
  return jsonWriteFile(STATE_SAVE_PATH, {
    levelId = LEVEL_ID,
    count = #records,
    props = records,
  }, true)
end

function M.loadState()
  if type(jsonReadFile) ~= 'function' then return 0 end
  local ok, data = pcall(jsonReadFile, STATE_SAVE_PATH)
  if not ok or type(data) ~= 'table' or type(data.props) ~= 'table' then return 0 end
  local restored = 0
  for _, rec in ipairs(data.props) do
    local st = statesById[rec.id]
    if st then
      if type(rec.pos) == 'table' and #rec.pos == 3 then
        st.pos = {rec.pos[1], rec.pos[2], rec.pos[3]}
        insertIntoGrid(rec.id, st.pos[1], st.pos[2])
      end
      if type(rec.rot) == 'table' and #rec.rot == 4 then
        st.rot = {rec.rot[1], rec.rot[2], rec.rot[3], rec.rot[4]}
      end
      st.damaged = rec.damaged == true
      st.damageAmount = tonumber(rec.damageAmount) or 0.0
      st.displaced = rec.displaced == true
      if rec.mode == 'settled' or rec.mode == 'dynamic' then
        st.mode = 'settled'
      else
        st.mode = 'static'
      end
      applyStaticTransform(rec.id, st)
      restored = restored + 1
    end
  end
  return restored
end

function M.resetAll()
  for pid, _ in pairs(activeDynamic) do
    local st = statesById[pid]
    if st and st.dynObj and st.dynObj.delete then
      st.dynObj:delete()
    end
  end
  activeDynamic = {}
  activeDynamicCount = 0
  for pid, spec in pairs(propsById) do
    local st = statesById[pid]
    if st then
      st.dynObj = nil
      st.pos = {spec.pos[1], spec.pos[2], spec.pos[3]}
      st.rot = {spec.rot[1], spec.rot[2], spec.rot[3], spec.rot[4]}
      st.mode = 'static'
      st.settleElapsed = 0.0
      st.damaged = false
      st.damageAmount = 0.0
      st.displaced = false
      insertIntoGrid(pid, spec.pos[1], spec.pos[2])
      applyStaticTransform(pid, st)
    end
  end
end

function M.load()
  loaded = false
  propsById = {}
  statesById = {}
  gridCells = {}
  activeDynamic = {}
  activeDynamicCount = 0
  if type(jsonReadFile) ~= 'function' then return end
  local ok, manifest = pcall(jsonReadFile, MANIFEST_PATH)
  if not ok or type(manifest) ~= 'table' or type(manifest.config) ~= 'table' then return end
  config = manifest.config
  if config.enabled ~= true then
    loaded = true
    return
  end
  local props = type(manifest.props) == 'table' and manifest.props or {}
  for _, spec in ipairs(props) do
    if type(spec) == 'table' and spec.id and spec.category and type(spec.pos) == 'table' and #spec.pos == 3 and categoryEnabled(spec.category) then
      local rot = (type(spec.rot) == 'table' and #spec.rot == 4) and spec.rot or {0.0, 0.0, 0.0, 1.0}
      propsById[spec.id] = spec
      statesById[spec.id] = {
        mode = 'static',
        pos = {spec.pos[1], spec.pos[2], spec.pos[3]},
        rot = {rot[1], rot[2], rot[3], rot[4]},
        settleElapsed = 0.0,
        damaged = false,
        damageAmount = 0.0,
        displaced = false,
        dynObj = nil,
        cellKey = nil,
      }
      insertIntoGrid(spec.id, spec.pos[1], spec.pos[2])
    end
  end
  if config.persistState then
    M.loadState()
  end
  loaded = true
end

function M.onUpdate(dt)
  if not loaded or not config or config.enabled ~= true then return end
  if next(propsById) == nil then return end
  local px, py = getPlayerPos()
  if not px or not py then return end

  local maxSwaps = config.maxSwapsPerFrame or 2
  local maxActive = config.maxActiveDynamic or 16
  local settleEps = config.settleVelocityEps or 0.15
  local settleTime = config.settleTimeS or 1.5
  local cellSize = config.cellSizeM or 64.0
  local swapsUsed = 0

  -- 1. Demote beyond deactivateRadiusM (hysteresis) or sleep settled props.
  local toCheck = {}
  for pid, _ in pairs(activeDynamic) do
    toCheck[#toCheck + 1] = pid
  end
  for _, pid in ipairs(toCheck) do
    local st = statesById[pid]
    local spec = propsById[pid]
    local catCfg = spec and categoryConfig(spec.category) or nil
    if st and spec and catCfg and catCfg.deactivateRadiusM then
      local d = dist2D(st.pos[1], st.pos[2], px, py)
      if d > catCfg.deactivateRadiusM then
        if swapsUsed < maxSwaps then
          restoreStaticProp(pid, st)
          swapsUsed = swapsUsed + 1
        end
      else
        local vel = getDynamicVelocity(st.dynObj)
        if vel < settleEps then
          st.settleElapsed = st.settleElapsed + (dt or 0.0)
          if st.settleElapsed >= settleTime then
            sleepDynamicProp(pid, st)
          end
        else
          st.settleElapsed = 0.0
        end
      end
    end
  end

  -- 2. Promote nearest static props inside activateRadiusM within swap budget.
  if swapsUsed >= maxSwaps or activeDynamicCount >= maxActive then return end
  local maxRadius = 0.0
  local cats = type(config.categories) == 'table' and config.categories or {}
  for _, c in pairs(cats) do
    if type(c) == 'table' and c.enabled and c.activateRadiusM and c.activateRadiusM > maxRadius then
      maxRadius = c.activateRadiusM
    end
  end
  if maxRadius <= 0.0 then return end

  local minCx, minCy = worldToCell(px - maxRadius, py - maxRadius, cellSize)
  local maxCx, maxCy = worldToCell(px + maxRadius, py + maxRadius, cellSize)
  local candidates = {}
  for cx = minCx, maxCx do
    for cy = minCy, maxCy do
      local bucket = gridCells[cellKey(cx, cy)]
      if bucket then
        for pid, _ in pairs(bucket) do
          if not activeDynamic[pid] then
            local st = statesById[pid]
            local spec = propsById[pid]
            if st and spec and st.mode == 'static' and categoryEnabled(spec.category) then
              local catCfg = categoryConfig(spec.category)
              local d = dist2D(st.pos[1], st.pos[2], px, py)
              if catCfg and catCfg.activateRadiusM and d <= catCfg.activateRadiusM then
                candidates[#candidates + 1] = {dist = d, id = pid}
              end
            end
          end
        end
      end
    end
  end

  table.sort(candidates, function(a, b)
    if a.dist ~= b.dist then return a.dist < b.dist end
    return a.id < b.id
  end)

  for _, item in ipairs(candidates) do
    if swapsUsed >= maxSwaps or activeDynamicCount >= maxActive then break end
    local st = statesById[item.id]
    if st and activateDynamicProp(item.id, st) then
      swapsUsed = swapsUsed + 1
    end
  end
end

function M.onClientEndMission()
  if config and config.persistState then
    M.saveState()
  end
  for pid, _ in pairs(activeDynamic) do
    local st = statesById[pid]
    if st and st.dynObj and st.dynObj.delete then
      st.dynObj:delete()
      st.dynObj = nil
    end
  end
  activeDynamic = {}
  activeDynamicCount = 0
  loaded = false
end

function M.getDebugStats()
  return {
    levelId = LEVEL_ID,
    extStem = EXT_STEM,
    loaded = loaded,
    enabled = config and config.enabled == true or false,
    activeDynamicCount = activeDynamicCount,
  }
end

M.onExtensionLoaded = M.load

return M
"""


def generate_interactive_lua(
    level_id: str,
    *,
    manifest_vfs_path: str | None = None,
    state_save_path: str | None = None,
) -> str:
    """Return the BeamNG 0.41 GE Lua source for ``rusng<PascalLevel>Interactive.lua``."""
    stem = interactive_extension_stem(level_id)
    vfs_manifest = manifest_vfs_path or f"/levels/{level_id}/interactive_props.json"
    vfs_state = state_save_path or f"/settings/rusng/{level_id}_interactive_state.json"
    return (
        _INTERACTIVE_LUA_TEMPLATE.replace("__EXT_STEM__", stem)
        .replace("__EXT_STEM_STR__", json.dumps(stem))
        .replace("__LEVEL_ID__", json.dumps(level_id))
        .replace("__MANIFEST_VFS_PATH__", json.dumps(vfs_manifest))
        .replace("__STATE_SAVE_PATH__", json.dumps(vfs_state))
    )


def export_interactive_extension(
    level_dir: Path | str,
    *,
    level_id: str,
    config: InteractiveConfig | None = None,
    props: list[InteractivePropSpec] | tuple[InteractivePropSpec, ...] = (),
) -> dict[str, Any]:
    """Export both ``interactive_props.json`` and ``lua/ge/extensions/<stem>.lua``.

    Returns a summary dict with exact output paths and extension stem for
    ``integrator-w5`` wiring.
    """
    root = Path(level_dir)
    stem = interactive_extension_stem(level_id)
    manifest_path = root / "interactive_props.json"
    lua_path = root / "lua" / "ge" / "extensions" / f"{stem}.lua"

    manifest = export_interactive_manifest(
        manifest_path,
        level_id=level_id,
        config=config,
        props=props,
    )
    lua_src = generate_interactive_lua(level_id)
    lua_path.parent.mkdir(parents=True, exist_ok=True)
    lua_path.write_text(lua_src, encoding="utf-8")

    return {
        "extensionStem": stem,
        "manifestPath": str(manifest_path),
        "luaPath": str(lua_path),
        "enabled": manifest["config"]["enabled"],
        "propCount": manifest["propCount"],
    }
