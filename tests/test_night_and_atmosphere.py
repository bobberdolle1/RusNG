"""Tests for BeamNG 0.41 atmosphere presets, multi-layer clouds, night lighting
solar controller, and seasonal / Snow Anywhere architecture."""

from __future__ import annotations

import json
import math
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from ivanovo2beam.beamng.level import (
    DEFAULT_SKY_GRADIENTS,
    HIGH_CLOUD_TEXTURE,
    PRIMARY_CLOUD_TEXTURE,
    VALID_CLOUD_LAYER_KEYS,
    WEATHER_PRESET_ALIASES,
    WEATHER_PRESETS,
    SceneTree,
    build_info_json,
    build_minimap_entry,
    build_sun_and_sky,
    get_weather_preset,
)
from ivanovo2beam.beamng.night_lighting import (
    DEFAULT_LIGHT_CATEGORIES,
    DEFAULT_LIGHT_ROLE_TUNING,
    DEFAULT_NIGHT_CHROME,
    DEFAULT_ROLE_SCHEDULES,
    DEFAULT_WINDOW_EMISSIVE_NITS,
    DEFAULT_WINDOW_MATERIALS,
    DEFAULT_WINDOW_PREFIXES,
    NightLightingSpec,
    apply_window_emissive_to_stage0,
    build_night_lighting_config,
    emit_night_lighting_runtime,
    make_lit_tsstatic_fields,
    make_night_light_object,
    make_window_emissive_stage,
    render_main_level_lua,
    render_night_lighting_lua,
    sanitize_level_id,
)
from ivanovo2beam.beamng.seasons import (
    BEAMNG_041_GROUNDMODELS,
    SNOW_ANYWHERE_SAFE_SUMMER_GROUNDMODELS,
    VALID_SEASONS,
    WINTER_SURFACE_GROUNDMODELS,
    get_season_profile,
    resolve_season_from_config,
    validate_snow_anywhere_groundmodels,
)

if TYPE_CHECKING:
    from pathlib import Path


# ---------------------------------------------------------------------------
# Lua lexical/block-balance validator (pure Python, Lua 5.1 / LuaJIT 2.1)
# ---------------------------------------------------------------------------


def _strip_lua_comments_and_strings(src: str) -> str:
    """Replace Lua comments and string literals with spaces for token counting."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        # Long comment --[[ ... ]] or line comment -- ...
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            if i + 3 < n and src[i + 2] == "[" and src[i + 3] == "[":
                end = src.find("]]", i + 4)
                i = n if end == -1 else end + 2
                out.append(" ")
            else:
                nl = src.find("\n", i + 2)
                i = n if nl == -1 else nl + 1
                out.append("\n")
            continue
        # Long string [[ ... ]]
        if ch == "[" and i + 1 < n and src[i + 1] == "[":
            end = src.find("]]", i + 2)
            i = n if end == -1 else end + 2
            out.append(" ")
            continue
        # Quoted string '...' or "..."
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == quote:
                    i += 1
                    break
                else:
                    i += 1
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _check_lua_balanced_blocks(src: str) -> tuple[int, int]:
    """Return ``(openers, closers)`` counts for Lua block keywords; asserts non-negative stack."""
    cleaned = _strip_lua_comments_and_strings(src)
    tokens = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", cleaned)

    stack: list[str] = []
    openers = 0
    closers = 0
    prev = ""
    for tok in tokens:
        if tok == "elseif":
            assert stack and stack[-1] == "if", "elseif outside if block"
        elif tok == "else":
            assert stack and stack[-1] == "if", "else outside if block"
        elif tok in ("function", "if", "repeat"):
            stack.append(tok)
            openers += 1
        elif tok == "do":
            # `for ... do`, `while ... do`, or standalone `do ... end`
            stack.append("do")
            openers += 1
        elif tok == "end":
            assert stack, f"unmatched 'end' after {prev!r}"
            top = stack.pop()
            assert top in ("function", "if", "do"), f"'end' closed unexpected {top!r}"
            closers += 1
        elif tok == "until":
            assert stack and stack[-1] == "repeat", "unmatched 'until'"
            stack.pop()
            closers += 1
        prev = tok

    assert not stack, f"unclosed Lua blocks remaining: {stack}"
    return openers, closers


# ---------------------------------------------------------------------------
# 1. Atmosphere, Sky, Multi-Layer Clouds, Fog & Wind Presets
# ---------------------------------------------------------------------------


class TestBeamNG041Atmosphere:
    @pytest.mark.parametrize("preset_name", sorted(WEATHER_PRESETS.keys()))
    def test_all_six_weather_presets_render_valid_beamng_041_objects(self, preset_name: str) -> None:
        tree = SceneTree(level_id="ivanovo_city_slice")
        build_sun_and_sky(
            tree,
            ("level_objects", "sky_and_sun"),
            latitude=56.997,
            longitude=40.971,
            elevation_m=125.0,
            weather_preset=preset_name,
        )

        files = tree.render()
        sky_json_text = files["main/MissionGroup/level_objects/sky_and_sun/items.level.json"]
        parsed = [json.loads(line) for line in sky_json_text.splitlines() if line.strip()]
        objs = {o["name"]: o for o in parsed}

        # Every preset emits ScatterSky, TimeOfDay, LevelInfo, primary+high CloudLayer, and ForestWindEmitter
        assert {"sunsky", "tod", "theLevelInfo", "clouds", "clouds_high", "forest_wind"}.issubset(objs)

        # ScatterSky: verified 0.41 night gradients, cubemap, moon & scattering
        sky = objs["sunsky"]
        assert sky["class"] == "ScatterSky"
        for grad_key, grad_path in DEFAULT_SKY_GRADIENTS.items():
            assert sky[grad_key] == grad_path
        assert sky["nightCubemap"] == "nightCubemap"
        assert sky["useNightCubemap"] is True
        assert sky["moonEnabled"] is True
        assert sky["moonMat"] == "Moon_Glow_Mat"
        assert sky["moonScale"] > 0.0
        assert sky["rayleighScattering"] > 0.0
        assert sky["mieScattering"] > 0.0
        assert sky["starLatitude"] == pytest.approx(math.radians(56.997), abs=1e-4)
        # Match all shipped BeamNG 0.41 levels: omit PSSM shadow overrides so
        # Torque3D uses engine defaults instead of stretching shadowDistance=1600m
        # (which caused concentric shadow-acne Moire stripes on vertical walls).
        assert "shadowDistance" not in sky
        assert "overDarkFactor" not in sky
        assert "logWeight" not in sky
        assert "shadowSoftness" not in sky
        assert sky["shadowDarkenColor"] == [0, 0, 0, 0]

        # CloudLayer(s): ONLY valid BeamNG 0.41 keys, verified textures
        for cloud_name in ("clouds", "clouds_high"):
            cl = objs[cloud_name]
            assert cl["class"] == "CloudLayer"
            unknown_keys = set(cl.keys()) - VALID_CLOUD_LAYER_KEYS
            assert not unknown_keys, f"{cloud_name} contains invalid CloudLayer keys: {unknown_keys}"
            assert cl["altitudeKm"] > 0.0
            assert cl["cirrusCoverage"] > 0.0
            assert cl["cirrusDensity"] > 0.0
            assert len(cl["windDirection"]) == 2
            assert cl["windSpeed"] > 0.0

        assert objs["clouds"]["texture"] == PRIMARY_CLOUD_TEXTURE
        assert objs["clouds_high"]["texture"] == HIGH_CLOUD_TEXTURE
        assert objs["clouds_high"]["altitudeKm"] > objs["clouds"]["altitudeKm"]
        assert objs["clouds_high"]["height"] > objs["clouds"]["height"]

        # LevelInfo fog & temperature
        info = objs["theLevelInfo"]
        assert info["class"] == "LevelInfo"
        assert info["fogDensity"] >= 0.0002
        assert info["fogDensityOffset"] > 0.0
        assert info["fogAtmosphereHeight"] >= 100.0
        assert len(info["temperatureCurveC"]) == 10

        # TimeOfDay v2
        tod = objs["tod"]
        assert tod["class"] == "TimeOfDay"
        assert tod["version"] == 2
        assert tod["month"] == 6
        assert tod["day"] == 20
        assert tod["utcOffset"] == "3"

        # ForestWindEmitter
        wind = objs["forest_wind"]
        assert wind["class"] == "ForestWindEmitter"
        assert wind["strength"] > 0.0
        assert wind["hasMount"] == "0"

    def test_russian_summer_partly_cloudy_preset_coverage_and_haze(self) -> None:
        tree = SceneTree(level_id="ivanovo_golden_sector")
        build_sun_and_sky(
            tree,
            ("level_objects", "sky_and_sun"),
            latitude=56.924,
            longitude=41.169,
            elevation_m=118.0,
            weather_preset="russian_summer_partly_cloudy",
        )
        objs = {o["name"]: o for o in tree.objects[("level_objects", "sky_and_sun")]}
        assert objs["clouds"]["coverage"] >= 0.78
        assert objs["clouds"]["coverage"] <= 0.92
        assert objs["clouds_high"]["coverage"] >= 0.60
        assert objs["theLevelInfo"]["fogDensity"] >= 0.00028
        assert objs["theLevelInfo"]["fogDensity"] < 0.0010  # aerial perspective, not pea-soup

    def test_weather_preset_aliases_and_config_getattr_hook(self) -> None:
        for alias, canonical in WEATHER_PRESET_ALIASES.items():
            assert get_weather_preset(alias).name == canonical

        with pytest.raises(ValueError, match="Unknown weather preset"):
            get_weather_preset("tropical_monsoon")

        fake_cfg = SimpleNamespace(
            season="autumn",
            level=SimpleNamespace(weather_preset="morning_fog"),
        )
        tree = SceneTree(level_id="ivanovo_shuya_v2")
        build_sun_and_sky(
            tree,
            ("level_objects", "sky_and_sun"),
            latitude=56.924,
            longitude=41.169,
            elevation_m=120.0,
            cfg=fake_cfg,
        )
        objs = {o["name"]: o for o in tree.objects[("level_objects", "sky_and_sun")]}
        assert objs["tod"]["month"] == 10
        assert objs["theLevelInfo"]["fogDensity"] > 0.0012
        assert objs["clouds"]["coverage"] >= 0.85

    def test_readable_moonlit_night_sky_and_no_pitch_black_void(self) -> None:
        night = get_weather_preset("night")
        # Must stay well above the old pitch-black (0.04, 0.05, 0.09) void.
        assert night.night_color[2] >= 0.30
        assert night.night_color[0] >= 0.14
        assert night.night_fog_color[2] >= 0.25
        assert night.moon_enabled is True
        assert night.moon_scale >= 0.20
        assert night.moon_light_color[2] > night.moon_light_color[0]

        for preset_name in ("clear_day", "partly_cloudy", "morning_fog", "sunset", "night"):
            p = get_weather_preset(preset_name)
            assert p.night_color[2] >= 0.25
            assert p.night_fog_color[2] >= 0.20
            assert p.moon_scale >= 0.12

    def test_info_json_default_plate_and_minimap_entry(self) -> None:
        tiles = build_minimap_entry(4095.0, origin_x=-2048.0, origin_y=-2048.0)
        assert isinstance(tiles, list)
        assert len(tiles) == 1
        assert tiles == [
            {
                "file": "minimap/terrain.png",
                "size": [4095, 4095],
                "offset": [-2048.0, 2047.0],
            }
        ]
        info = build_info_json(
            "ivanovo_city_slice",
            "Ivanovo",
            "desc",
            extent_m=4095.0,
            minimap=tiles,
        )
        assert info["defaultLicensePlate"] == "rusng_37"
        assert info["minimap"] == tiles
        # Bare dict input is normalized to a 1-element list for ui/uiNavi.lua:377
        info_from_dict = build_info_json(
            "ivanovo_city_slice",
            "Ivanovo",
            "desc",
            extent_m=4095.0,
            minimap=tiles[0],
        )
        assert info_from_dict["minimap"] == tiles


# ---------------------------------------------------------------------------
# 2. Night Lighting Solar Controller
# ---------------------------------------------------------------------------


class TestNightLightingController:
    def test_emit_runtime_files_and_valid_lua_syntax(self, tmp_path: Path) -> None:
        level_dir = tmp_path / "levels" / "ivanovo_city_slice"
        spec = NightLightingSpec(
            level_id="ivanovo_city_slice",
            season="summer",
            max_active_lights=48,
        )
        result = emit_night_lighting_runtime(level_dir, spec)

        assert result.extension_stem == "rusngIvanovoCitySliceNight"
        assert "_" not in result.extension_stem
        assert result.config_path.is_file()
        assert result.lua_extension_path.is_file()
        assert result.main_level_lua_path.is_file()
        assert result.lua_extension_path == (
            tmp_path / "lua" / "ge" / "extensions" / "rusngIvanovoCitySliceNight.lua"
        ).resolve()

        # Verify JSON config structure
        cfg = json.loads(result.config_path.read_text(encoding="utf-8"))
        assert cfg["schema_version"] == 1
        assert cfg["level_id"] == "ivanovo_city_slice"
        assert cfg["max_active_lights"] == 48
        assert set(DEFAULT_WINDOW_PREFIXES).issubset(cfg["window_prefixes"])
        assert set(DEFAULT_ROLE_SCHEDULES).issubset(cfg["role_schedules"])

        # Verify Lua block balance on BOTH extension & mainLevel.lua
        ext_lua = result.lua_extension_path.read_text(encoding="utf-8")
        main_lua = result.main_level_lua_path.read_text(encoding="utf-8")

        ext_open, ext_close = _check_lua_balanced_blocks(ext_lua)
        assert ext_open == ext_close and ext_open >= 20

        main_open, main_close = _check_lua_balanced_blocks(main_lua)
        assert main_open == main_close and main_open >= 6

        # Verify zero Lua 5.3-only integer division operator (outside strings/comments)
        assert "//" not in _strip_lua_comments_and_strings(ext_lua)

        # Verify zero global BeamNG user settings mutations
        for forbidden in (
            "settings.setValue",
            "settings.save",
            "core_settings",
            "userSettings",
            "TorqueScript.eval",
        ):
            assert forbidden not in ext_lua, f"Night Lua must not touch {forbidden}"
            assert forbidden not in main_lua, f"mainLevel.lua must not touch {forbidden}"

        # Verify key BeamNG 0.41 runtime mechanics exist
        assert "core_solarTimeOfDay" in ext_lua
        assert "updateInstanceRenderData" in ext_lua
        assert "instanceColor" in ext_lua
        assert "onExtensionUnloaded" in ext_lua
        assert "onClientEndMission" in ext_lua
        assert "resetMinimapRoadsOnce" in ext_lua
        assert "getMinimapRoads" in ext_lua
        assert "extensions.ui_apps_minimap_roads" in ext_lua
        assert "ui_apps_minimap_roads.reset()" in ext_lua
        assert "map.getMap" in ext_lua
        assert "rusngNight: minimap roads reset" in ext_lua
        assert "rusngNight: waiting for ui_apps_minimap_roads" in ext_lua
        assert "minimapRoadsReset = minimapRoadsReset" in ext_lua
        assert "minimapRoadsTimer >= 1.0" in ext_lua
        assert result.extension_stem in main_lua

    def test_staggered_schedules_and_azs_all_night_contract(self) -> None:
        spec = NightLightingSpec(level_id="ivanovo_shuya_v2")
        cfg = build_night_lighting_config(spec)
        schedules = cfg["role_schedules"]

        # Residential must stagger dusk turn-on across >= 60 minutes and partially dim late night
        res = schedules["residential"]
        assert res["turn_on_min"][1] - res["turn_on_min"][0] >= 60.0
        assert 0.35 <= res["late_off_fraction"] <= 0.45
        assert len(res["palette_rgb"]) >= 5  # warm amber + neutral LED + cool TV variety

        # AZS must turn on before sunset and NEVER turn off late at night
        azs = schedules["azs"]
        assert azs["turn_on_min"][1] < 0.0
        assert azs["late_off_fraction"] == 0.0
        assert azs["late_min_alpha"] == pytest.approx(1.0)

        # Commercial dims to showcase glow rather than going pitch-black
        com = schedules["commercial"]
        assert 0.15 <= com["late_min_alpha"] <= 0.40

        # Light categories prioritize AZS > arterial sodium/LED > courtyard
        priorities = {cat.role: cat.priority for cat in DEFAULT_LIGHT_CATEGORIES}
        assert priorities["azs"] > priorities["sodium"] == priorities["led"] > priorities["courtyard"]

    def test_authoring_helpers_match_material_and_tsstatic_contract(self) -> None:
        stage0 = {"baseColorMap": "/levels/ivanovo_city_slice/art/shapes/buildings/t_bld_atlas_facade_b.color.png", "instanceBaseColor": True}
        apply_window_emissive_to_stage0(
            stage0,
            emissive_map="/levels/ivanovo_city_slice/art/shapes/buildings/t_bld_atlas_facade_e.color.png",
        )
        assert stage0["emissive"] is True
        assert stage0["instanceEmissive"] is True
        assert "instanceBaseColor" not in stage0
        assert stage0["emissiveIntensityNits"] == pytest.approx(95.0)
        assert stage0["emissiveFactor"] == [1.0, 0.9, 0.72]

        stage1 = make_window_emissive_stage(
            emissive_map="/levels/ivanovo_city_slice/art/shapes/buildings/t_bld_atlas_facade_e.color.png",
            opacity_map="/levels/ivanovo_city_slice/art/shapes/buildings/t_bld_atlas_facade_eo.data.png",
        )
        assert stage1["emissive"] is True
        assert stage1["instanceOpacity"] is True
        assert stage1["instanceEmissive"] is True
        assert stage1["opacityFactor"] == pytest.approx(1.0)
        assert stage1["emissiveIntensityNits"] == pytest.approx(DEFAULT_WINDOW_EMISSIVE_NITS)
        assert stage1["emissiveIntensityNits"] == pytest.approx(95.0)
        assert "bld_interior_atlas" in DEFAULT_WINDOW_MATERIALS

        fields = make_lit_tsstatic_fields("residential", group_index=3, tint_rgb=(1.0, 0.74, 0.42))
        assert fields["useInstanceRenderData"] is True
        assert fields["instanceColor"] == [0.0, 0.0, 0.0, 1.0]  # zero daytime glow
        assert fields["rusngNightTint"] == "1.0000 0.7400 0.4200"
        assert fields["rusngNightRole"] == "residential"
        assert fields["rusngNightGroup"] == "3"

        azs_fields = make_lit_tsstatic_fields("azs")
        assert azs_fields["rusngAllNight"] == "1"

        lamp = make_night_light_object(
            "ivanovo_city_slice",
            key="lamp_001",
            name="001",
            parent="streetlights",
            position=(100.0, 200.0, 128.5),
            category="sodium",
        )
        assert lamp["name"] == "rusng_lamp_sodium_001"
        assert lamp["class"] == "SpotLight"
        assert lamp["isEnabled"] is False
        assert lamp["brightness"] >= 2.0
        assert lamp["radius"] >= 22.0
        assert "nightLight" not in lamp

        azs_light = make_night_light_object(
            "ivanovo_city_slice",
            key="azs_01",
            name="canopy_01",
            parent="azs_lights",
            position=(50.0, 60.0, 125.0),
            category="azs",
            light_class="PointLight",
        )
        assert azs_light["name"] == "rusng_azs_light_canopy_01"
        assert azs_light["class"] == "PointLight"

    def test_sanitize_level_id_and_render_determinism(self) -> None:
        assert sanitize_level_id("Ivanovo-Shuya V2") == "ivanovo_shuya_v2"
        assert sanitize_level_id("123_test") == "lvl_123_test"
        with pytest.raises(ValueError):
            sanitize_level_id("!!!")

        spec = NightLightingSpec(level_id="ivanovo_golden_sector")
        assert spec.max_active_lights == 96
        assert spec.min_window_emissive_nits == pytest.approx(95.0)
        assert spec.default_license_plate == "rusng_37"
        cfg = build_night_lighting_config(spec)
        assert cfg["max_active_lights"] == 96
        assert cfg["light_role_tuning"]["azs"]["max_brightness"] <= 0.80
        assert cfg["light_role_tuning"]["azs"]["brightness_scale"] <= 0.50
        assert cfg["min_window_emissive_nits"] == pytest.approx(DEFAULT_WINDOW_EMISSIVE_NITS)
        assert DEFAULT_WINDOW_EMISSIVE_NITS == pytest.approx(95.0)
        assert cfg["light_brightness_scale"] > 1.0
        assert cfg["light_radius_scale"] > 1.0
        assert cfg["light_role_tuning"]["azs"]["brightness_scale"] < 1.0
        assert cfg["light_role_tuning"]["azs"]["max_brightness"] <= 1.0
        assert cfg["light_role_tuning"]["sodium"]["brightness_scale"] > 1.0
        assert cfg["night_chrome"]["night_color"][2] >= 0.50
        assert cfg["night_chrome"]["moon_scale"] >= 0.25
        assert DEFAULT_LIGHT_ROLE_TUNING["azs"]["radius_scale"] == pytest.approx(1.0)
        assert DEFAULT_NIGHT_CHROME["night_fog_color"][2] >= 0.40
        assert cfg["default_license_plate"] == "rusng_37"
        ext_lua = render_night_lighting_lua(spec)
        assert ext_lua == render_night_lighting_lua(spec)
        assert "emissiveIntensityNits" in ext_lua
        assert "local targetNits = tonumber(config.min_window_emissive_nits) or 95.0" in ext_lua
        assert "math.abs(curNits - targetNits) > 1.0" in ext_lua
        assert "mat:setField('emissiveIntensityNits', st, backup.origNits)" in ext_lua
        assert "mat:getField('emissiveMap', 0)" in ext_lua
        assert "rusngNightTint" in ext_lua
        assert "%.5f %.5f %.5f 1.000000" in ext_lua
        assert "stage=0" in ext_lua
        assert "ensureReadableNightChrome" in ext_lua
        assert "rusngNight" in ext_lua
        assert "M.getState = M.snapshot" in ext_lua
        assert "light_role_tuning" in ext_lua
        assert "onVehicleSpawned" in ext_lua
        assert "setPlateText" in ext_lua
        assert "origRadius" in ext_lua
        assert "function M.onClientStartMission" in ext_lua
        assert "lastLoadError" in ext_lua
        assert render_main_level_lua(spec) == render_main_level_lua(spec)


# ---------------------------------------------------------------------------
# 3. Season Profiles & Snow Anywhere / SkyCycle Compatibility
# ---------------------------------------------------------------------------


class TestSeasonProfilesAndSnowAnywhere:
    @pytest.mark.parametrize("season", VALID_SEASONS)
    def test_all_four_seasons_resolve_and_pass_snow_anywhere_validation(self, season: str) -> None:
        profile = get_season_profile(season)
        assert profile.name == season
        assert profile.snow_anywhere_compatible is True
        assert profile.sky_cycle_compatible is True

        # Every terrain groundmodel must be an official BeamNG 0.41 groundmodel
        gms = profile.surfaces.terrain_groundmodels
        assert {"Asphalt", "Grass", "Dirt", "Gravel", "Sand", "RiverbankSoil"}.issubset(gms)
        for gm in gms.values():
            assert gm in BEAMNG_041_GROUNDMODELS

        violations = validate_snow_anywhere_groundmodels(gms, season=season)
        assert violations == []

        # Build atmosphere + info.json with each season cleanly
        info = build_info_json("ivanovo_city_slice", "Ivanovo", "desc", extent_m=4095.0, season=season)
        assert info["defaultDate"] == profile.default_date_dict()

        tree = SceneTree(level_id="ivanovo_city_slice")
        build_sun_and_sky(
            tree,
            ("level_objects", "sky_and_sun"),
            latitude=56.997,
            longitude=40.971,
            elevation_m=120.0,
            season=season,
        )
        objs = {o["name"]: o for o in tree.objects[("level_objects", "sky_and_sun")]}
        assert objs["tod"]["month"] == profile.atmosphere.default_date[1]
        assert objs["tod"]["axisTilt"] == pytest.approx(profile.atmosphere.axis_tilt)

    def test_summer_strictly_snow_anywhere_safe_and_winter_uses_041_snow_groundmodels(self) -> None:
        summer = get_season_profile("summer")
        for gm in summer.surfaces.terrain_groundmodels.values():
            assert gm in SNOW_ANYWHERE_SAFE_SUMMER_GROUNDMODELS
            assert gm not in WINTER_SURFACE_GROUNDMODELS

        winter = get_season_profile("winter")
        winter_gms = set(winter.surfaces.terrain_groundmodels.values())
        assert {"SNOW", "SNOW_PACKED", "SNOWBANK", "ICE", "SLUSH", "ASPHALT_WET"}.issubset(winter_gms)
        assert winter.foliage_and_buildings.building_roof_snow_blend > 0.5
        # Winter temperature curve stays below freezing
        winter_temps = winter.atmosphere.temperature_curve_c[1::2]
        assert all(t < 0 for t in winter_temps)

    def test_validator_catches_custom_groundmodels_and_invalid_season(self) -> None:
        bad = {"Asphalt": "CUSTOM_RUSNG_ASPHALT", "Grass": "SNOW"}
        violations = validate_snow_anywhere_groundmodels(bad, season="summer")
        assert len(violations) == 2

        with pytest.raises(ValueError, match="Unsupported season"):
            get_season_profile("monsoon")

        cfg = SimpleNamespace(level=SimpleNamespace(season="spring"))
        assert resolve_season_from_config(cfg).name == "spring"

    def test_partly_cloudy_sky_calibrated_for_russian_summer_blue(self) -> None:
        preset = get_weather_preset("partly_cloudy")
        assert preset.rayleigh_scattering >= 0.0045
        assert preset.sky_brightness <= 40.0
        assert preset.cloud_coverage == pytest.approx(0.84, abs=0.04)
        assert preset.colorize[0] < preset.colorize[1] < preset.colorize[2]
        assert preset.exposure < 1.0

    def test_azs_night_lights_warm_neutral_no_blowout(self) -> None:
        from ivanovo2beam.beamng.night_lighting import DEFAULT_LIGHT_CATEGORIES, DEFAULT_LIGHT_ROLE_TUNING
        azs_cat = next(c for c in DEFAULT_LIGHT_CATEGORIES if c.role == "azs")
        # Warm-neutral: red >= green >= blue (no harsh cool-white/cyan tint)
        assert azs_cat.default_rgb[0] >= azs_cat.default_rgb[1] >= azs_cat.default_rgb[2]
        assert DEFAULT_LIGHT_ROLE_TUNING["azs"]["max_brightness"] <= 0.80

    def test_dynamic_spotlight_pooling_config_lua_and_props(self, tmp_path: Path) -> None:
        import numpy as np

        from ivanovo2beam.beamng.level import SceneTree
        from ivanovo2beam.roads.network import Road
        from ivanovo2beam.roads.props import (
            DEFAULT_POOL_SPOTLIGHT_COUNT,
            POOL_SPOTLIGHT_PREFIX,
            ROAD_PROPS_GROUP,
            add_roadside_props_to_scene,
        )
        from ivanovo2beam.roads.semantics import (
            PedestrianCrossingIR,
            RoadNetworkIR,
            RoadRole,
            SpatialReservationIndex,
            UrbanExportIR,
        )
        from test_pdd_markings_overhead import _make_seg, _prov

        pts_res = np.array([[0.0, 0.0], [220.0, 0.0]], dtype=np.float64)
        pts_ter = np.array([[0.0, 80.0], [220.0, 80.0]], dtype=np.float64)
        seg_res = _make_seg(
            "res_1", 901, pts_res, highway="residential", role=RoadRole.RESIDENTIAL.value,
            in_settlement=True, lit=None, street_name="ул. Ленина",
        )
        seg_ter = _make_seg(
            "ter_1", 902, pts_ter, highway="tertiary", role=RoadRole.URBAN_STREET.value,
            in_settlement=True, lit=True, street_name="ул. Советская",
        )
        cw = PedestrianCrossingIR(
            "cw_1", 951, "ter_1", 110.0, (110.0, 80.0), (1.0, 0.0), 4.0,
            "uncontrolled", True, False, "1.14.1", ("5.19.1", "5.19.2"), (), _prov(),
        )
        ir = RoadNetworkIR(
            segments=(seg_res, seg_ter),
            junctions=(),
            crosswalks=(cw,),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        roads = [
            Road(901, "residential", pts_res, 7.0, 2, "asphalt", False, False, False, 0, "ул. Ленина", 40.0, 45, True, "Asphalt", "road_asphalt_2lane"),
            Road(902, "tertiary", pts_ter, 8.0, 2, "asphalt", False, False, False, 0, "ул. Советская", 60.0, 60, True, "Asphalt", "road_asphalt_2lane"),
        ]
        elev = np.full((32, 32), 100.0, dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-50.0, origin_y=-50.0, cell_size_m=20.0)
        tree = SceneTree(level_id="pool_lvl")

        pooled: list[list[float | int]] = []
        # Default urban_residential_spotlights=False still pools urban pole_wood_lit!
        counts = add_roadside_props_to_scene(
            tree,
            roads,
            build,
            level_dir=tmp_path,
            network_ir=ir,
            reservation_index=SpatialReservationIndex(),
            batch_chunks=True,
            max_spot_lights=1,  # Must NOT cap pooled luminaire collection
            pooled_lights_out=pooled,
        )
        assert len(pooled) >= 4
        assert counts["pooled_lights"] == len(pooled)
        # Includes both residential courtyard (role_code=2) and urban tertiary golden sodium (role_code=0)
        role_codes = {int(entry[3]) for entry in pooled}
        assert 0 in role_codes and 2 in role_codes

        spots = [o for o in tree.objects[ROAD_PROPS_GROUP] if o.get("class") == "SpotLight"]
        assert 1 <= len(spots) <= min(DEFAULT_POOL_SPOTLIGHT_COUNT, len(pooled))
        assert counts["pool_spot_lights"] == len(spots)
        for sp in spots:
            assert sp["name"].startswith(POOL_SPOTLIGHT_PREFIX)
            assert sp["castShadows"] is False
            assert sp["isEnabled"] is False
            assert "nightLight" not in sp

        spec = NightLightingSpec(
            level_id="pool_lvl",
            pooled_lights=tuple(tuple(e) for e in pooled),
        )
        cfg = build_night_lighting_config(spec)
        assert cfg["pooled_lights"] == pooled
        assert cfg["pooled_light_roles"] == ["sodium", "led", "courtyard", "generic"]
        assert cfg["pool_cell_size_m"] == pytest.approx(256.0)

        ext_lua = render_night_lighting_lua(spec)
        open_c, close_c = _check_lua_balanced_blocks(ext_lua)
        assert open_c == close_c and open_c >= 25
        assert "//" not in _strip_lua_comments_and_strings(ext_lua)
        assert "buildPoolSpatialGrid" in ext_lua
        assert "rusng_lamp_pool" in ext_lua
        assert "pooledLightTotal = pooledTotal" in ext_lua
        assert "pooledLightActive = pooledActive" in ext_lua
        assert "poolSlotCount = #poolSlots" in ext_lua
        assert "getLightReachField" in ext_lua
        assert "return 'range'" in ext_lua
        for forbidden in ("settings.setValue", "settings.save", "core_settings", "userSettings", "TorqueScript.eval"):
            assert forbidden not in ext_lua
