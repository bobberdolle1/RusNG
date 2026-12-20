"""Unit tests for the opt-in interactive prop Physics LOD prototype."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ivanovo2beam.interactive import (
    INTERACTIVE_SCHEMA_VERSION,
    PRIORITY_PROP_CATEGORIES,
    InteractiveConfig,
    InteractivePropSpec,
    PhysicsLODManager,
    PropCategoryConfig,
    SpatialGrid,
    build_default_category_configs,
    export_interactive_extension,
    export_interactive_manifest,
    generate_interactive_lua,
    interactive_extension_stem,
    level_to_pascal_case,
)


def _sample_props() -> list[InteractivePropSpec]:
    return [
        InteractivePropSpec("d1", "delineator", (10.0, 0.0, 0.0)),
        InteractivePropSpec("d2", "delineator", (20.0, 0.0, 0.0)),
        InteractivePropSpec("d3", "delineator", (30.0, 0.0, 0.0)),
        InteractivePropSpec("s1", "road_sign", (15.0, 0.0, 0.0)),
        InteractivePropSpec("b1", "bollard", (12.0, 0.0, 0.0)),
        InteractivePropSpec("t1", "trash_bin", (250.0, 0.0, 0.0)),
    ]


def test_default_config_is_disabled_and_covers_all_priority_categories() -> None:
    cfg = InteractiveConfig()
    assert cfg.enabled is False
    assert set(cfg.categories.keys()) == set(PRIORITY_PROP_CATEGORIES)
    assert len(PRIORITY_PROP_CATEGORIES) == 9
    for name in PRIORITY_PROP_CATEGORIES:
        cat = cfg.categories[name]
        assert cat.enabled is False
        assert cat.deactivate_radius_m > cat.activate_radius_m
        assert cfg.is_category_active(name) is False

    # Master disabled must still block even if a category toggle is enabled.
    cat_only = cfg.with_category_toggles(enabled=False, toggles={"delineator": True})
    assert cat_only.is_category_active("delineator") is False

    # Manager must be completely inert when disabled.
    mgr = PhysicsLODManager(cat_only, _sample_props())
    result = mgr.step((0.0, 0.0, 0.0), dt=0.016)
    assert result == {"activated": [], "deactivated": [], "settled": []}
    assert mgr.active_dynamic_count == 0


def test_per_category_toggles_and_manifest_export(tmp_path: Path) -> None:
    cfg_disabled = InteractiveConfig()
    out_disabled = tmp_path / "disabled.json"
    data_disabled = export_interactive_manifest(
        out_disabled,
        level_id="ivanovo_city_slice",
        config=cfg_disabled,
        props=_sample_props(),
    )
    assert data_disabled["schemaVersion"] == INTERACTIVE_SCHEMA_VERSION
    assert data_disabled["config"]["enabled"] is False
    assert data_disabled["propCount"] == 0
    assert data_disabled["props"] == []

    cfg_enabled = cfg_disabled.with_category_toggles(
        enabled=True,
        toggles={"delineator": True, "road_sign": True},
    )
    assert cfg_enabled.is_category_active("delineator") is True
    assert cfg_enabled.is_category_active("road_sign") is True
    assert cfg_enabled.is_category_active("bollard") is False

    out_enabled = tmp_path / "enabled.json"
    data_enabled = export_interactive_manifest(
        out_enabled,
        level_id="ivanovo_city_slice",
        config=cfg_enabled,
        props=_sample_props(),
    )
    assert data_enabled["config"]["enabled"] is True
    assert data_enabled["propCount"] == 4
    cats = {p["category"] for p in data_enabled["props"]}
    assert cats == {"delineator", "road_sign"}
    assert json.loads(out_enabled.read_text(encoding="utf-8")) == data_enabled


def test_hysteresis_validation_and_runtime_behaviour() -> None:
    with pytest.raises(ValueError, match="hysteresis"):
        PropCategoryConfig(
            category="delineator",
            activate_radius_m=80.0,
            deactivate_radius_m=80.0,
        )

    cfg = InteractiveConfig(
        enabled=True,
        max_swaps_per_frame=4,
        settle_time_s=10.0,
        categories=build_default_category_configs(),
    ).with_category_toggles(toggles={"delineator": True})
    # delineator: activate=80m, deactivate=110m
    mgr = PhysicsLODManager(cfg, [InteractivePropSpec("d1", "delineator", (0.0, 0.0, 0.0))])

    # Inside activate radius -> activates.
    r1 = mgr.step((50.0, 0.0, 0.0), dt=0.1)
    assert r1["activated"] == ["d1"]
    assert mgr.states["d1"].mode == "dynamic"

    # Between activate (80m) and deactivate (110m) -> stays dynamic (no thrashing).
    r2 = mgr.step((95.0, 0.0, 0.0), dt=0.1)
    assert r2["deactivated"] == []
    assert mgr.states["d1"].mode == "dynamic"

    # Beyond deactivate radius (110m) -> demotes cleanly to static.
    r3 = mgr.step((115.0, 0.0, 0.0), dt=0.1)
    assert r3["deactivated"] == ["d1"]
    assert mgr.states["d1"].mode == "static"


def test_spatial_grid_insert_move_and_query() -> None:
    grid = SpatialGrid(cell_size_m=32.0)
    grid.insert("a", 5.0, 5.0)
    grid.insert("b", 120.0, 0.0)
    assert len(grid) == 2
    assert "a" in grid.query_radius(0.0, 0.0, 20.0)
    assert "b" not in grid.query_radius(0.0, 0.0, 20.0)

    # Move "b" near origin and verify old bucket no longer returns it.
    grid.insert("b", 10.0, 10.0)
    near = set(grid.query_radius(0.0, 0.0, 20.0))
    assert near == {"a", "b"}
    assert grid.query_radius(120.0, 0.0, 10.0) == []


def test_per_frame_swap_cap_and_max_active_dynamic() -> None:
    cfg = InteractiveConfig(
        enabled=True,
        max_swaps_per_frame=2,
        max_active_dynamic=3,
        settle_time_s=99.0,
    ).with_category_toggles(toggles={"delineator": True})

    props = [
        InteractivePropSpec(f"d{i}", "delineator", (float(i * 5), 0.0, 0.0))
        for i in range(6)
    ]
    mgr = PhysicsLODManager(cfg, props)

    step1 = mgr.step((0.0, 0.0, 0.0), dt=0.016)
    assert len(step1["activated"]) == 2
    assert step1["activated"] == ["d0", "d1"]

    step2 = mgr.step((0.0, 0.0, 0.0), dt=0.016)
    assert len(step2["activated"]) == 1
    assert step2["activated"] == ["d2"]
    assert mgr.active_dynamic_count == 3

    # At max_active_dynamic ceiling -> no further activations.
    step3 = mgr.step((0.0, 0.0, 0.0), dt=0.016)
    assert step3["activated"] == []


def test_settle_sleep_and_state_persistence_roundtrip() -> None:
    cfg = InteractiveConfig(
        enabled=True,
        max_swaps_per_frame=4,
        settle_velocity_eps=0.15,
        settle_time_s=1.0,
        persist_state=True,
    ).with_category_toggles(toggles={"road_sign": True})

    spec = InteractivePropSpec("s1", "road_sign", (10.0, 0.0, 0.0))
    mgr = PhysicsLODManager(cfg, [spec])

    mgr.step((0.0, 0.0, 0.0), dt=0.1)
    assert mgr.states["s1"].mode == "dynamic"

    # Simulate vehicle impact moving & damaging the sign while still moving fast.
    mgr.apply_impact(
        "s1",
        new_pos=(14.5, 2.0, 0.0),
        new_rot=(0.0, 0.7071, 0.0, 0.7071),
        velocity=2.5,
        damage_delta=0.6,
    )
    r_moving = mgr.step((0.0, 0.0, 0.0), dt=1.2)
    assert r_moving["settled"] == []
    assert mgr.states["s1"].mode == "dynamic"

    # Drop velocity below epsilon; after settle_time_s it sleeps as 'settled'.
    mgr.apply_impact("s1", velocity=0.05)
    r_wait = mgr.step((0.0, 0.0, 0.0), dt=0.6)
    assert r_wait["settled"] == []
    r_settle = mgr.step((0.0, 0.0, 0.0), dt=0.5)
    assert r_settle["settled"] == ["s1"]
    assert mgr.states["s1"].mode == "settled"
    assert mgr.active_dynamic_count == 0

    # Export and reload into a fresh manager — displaced/damaged state persists.
    saved = mgr.export_state()
    assert saved["count"] == 1
    mgr2 = PhysicsLODManager(cfg, [spec])
    assert mgr2.import_state(saved) == 1
    st2 = mgr2.states["s1"]
    assert st2.mode == "settled"
    assert st2.displaced is True
    assert st2.damaged is True
    assert st2.pos == pytest.approx((14.5, 2.0, 0.0))

    # Explicit reset restores original transform and clears damage.
    mgr2.reset_all()
    assert mgr2.states["s1"].mode == "static"
    assert mgr2.states["s1"].pos == spec.pos
    assert mgr2.states["s1"].damaged is False


def test_lua_naming_and_extension_contract(tmp_path: Path) -> None:
    assert level_to_pascal_case("ivanovo_city_slice") == "IvanovoCitySlice"
    stem = interactive_extension_stem("ivanovo_shuya_v2")
    assert stem == "rusngIvanovoShuyaV2Interactive"
    assert "_" not in stem

    lua_src = generate_interactive_lua("ivanovo_shuya_v2")
    assert "M.onExtensionLoaded = M.load" in lua_src
    assert "maxSwapsPerFrame" in lua_src
    assert "maxActiveDynamic" in lua_src
    assert "deactivateRadiusM" in lua_src
    assert "activateRadiusM" in lua_src
    assert "settleVelocityEps" in lua_src
    assert "settleTimeS" in lua_src
    assert "persistState" in lua_src
    assert "function M.onUpdate(dt)" in lua_src
    assert "function M.saveState()" in lua_src
    assert "function M.loadState()" in lua_src
    assert "function M.resetAll()" in lua_src

    summary = export_interactive_extension(
        tmp_path,
        level_id="ivanovo_city_slice",
        config=InteractiveConfig(),
        props=_sample_props(),
    )
    assert summary["extensionStem"] == "rusngIvanovoCitySliceInteractive"
    assert summary["enabled"] is False
    assert summary["propCount"] == 0
    assert Path(summary["manifestPath"]).is_file()
    lua_path = Path(summary["luaPath"])
    assert lua_path.is_file()
    assert lua_path.name == "rusngIvanovoCitySliceInteractive.lua"
    assert "_" not in lua_path.stem


def test_lua_nil_safety_and_empty_props_guards() -> None:
    stem = interactive_extension_stem("ivanovo-city_slice.v2")
    assert stem == "rusngIvanovoCitySliceV2Interactive"
    assert "_" not in stem
    assert "-" not in stem
    assert "." not in stem

    lua_src = generate_interactive_lua("ivanovo-city_slice.v2")
    assert "M.onExtensionLoaded = M.load" in lua_src
    assert "(be and be.getPlayerVehicle) and be:getPlayerVehicle(0) or nil" in lua_src
    assert "core_camera and core_camera.getPosition" in lua_src
    assert "not scenetree or not scenetree.findObject" in lua_src
    assert "and Point3F then" in lua_src
    assert "and vec3 then" in lua_src
    assert "if type(jsonReadFile) ~= 'function' then return end" in lua_src
    assert "if config.enabled ~= true then" in lua_src
    assert "if next(propsById) == nil then return end" in lua_src
    assert "pcall(jsonReadFile, MANIFEST_PATH)" in lua_src
    assert "pcall(jsonReadFile, STATE_SAVE_PATH)" in lua_src
    assert "pcall(core_vehicles.spawnNewVehicle" in lua_src
