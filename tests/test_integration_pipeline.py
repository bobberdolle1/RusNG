"""Wave 3 integration tests for RusNG pipeline wiring."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import pytest

from ivanovo2beam.build import (
    package_level,
    render_unified_main_level_lua,
    write_unified_main_level_lua,
)
from ivanovo2beam.config import (
    QUALITY_PRESETS,
    ConfigError,
    ProjectConfig,
    RoadSettings,
    resolve_quality_settings,
)
from ivanovo2beam.gis.projection import RegionProjection
from ivanovo2beam.overrides import OverrideEntry, OverrideStore
from ivanovo2beam.roads.railways import Railway, railways_to_corridors

REPO_ROOT = Path(__file__).resolve().parents[1]


def _base_mapping(**extra: object) -> dict[str, object]:
    raw: dict[str, object] = {
        "region": {
            "id": "test_region",
            "title": "Test Region",
            "bbox": {"west": 40.9, "south": 56.9, "east": 41.1, "north": 57.1},
            "projection": {
                "central_meridian": 41.0,
                "latitude_of_origin": 57.0,
                "origin": [41.0, 57.0],
            },
        },
        "level": {
            "id": "test_lvl",
            "title": "Test Level",
            "center": [41.0, 57.0],
            "terrain": {"grid_size": 256, "square_size_m": 4.0},
        },
    }
    raw.update(extra)
    return raw


class TestConfigAndQualityPresets:
    def test_road_settings_defaults(self) -> None:
        rs = RoadSettings()
        assert rs.max_grade_by_class is None
        assert rs.cross_slope_limit == pytest.approx(0.06)
        assert rs.bridge_ramp_grade == pytest.approx(0.05)
        assert rs.verge_policy == "bounded_verge"
        assert rs.trolleybus_wires is True
        assert rs.overhead_gantries is True
        assert rs.streetlight_density == pytest.approx(1.0)
        assert rs.max_streetlight_spots == 800
        assert rs.urban_residential_spotlights is False
        assert rs.include_wear_overlays is True

    def test_project_config_new_defaults(self) -> None:
        cfg = ProjectConfig.from_mapping(_base_mapping())
        assert cfg.weather_preset == "partly_cloudy"
        assert cfg.season == "summer"
        assert cfg.night_lighting_enabled is True
        assert cfg.night_max_active_lights == 72
        assert cfg.railways_chunk_size_m == pytest.approx(800.0)
        assert cfg.enable_fuel_facilities is True
        assert cfg.enable_block_courtyards is True
        assert cfg.emit_navgraph is True
        assert cfg.navgraph_mode == "decalroad"
        assert cfg.navgraph_spacing_m == pytest.approx(12.0)
        assert cfg.quality_preset == "high"
        assert cfg.quality_settings == QUALITY_PRESETS["high"]

    @pytest.mark.parametrize("preset", ["performance", "balanced", "high", "ultra"])
    def test_quality_presets_and_yaml_override(self, preset: str) -> None:
        cfg = ProjectConfig.from_mapping(
            _base_mapping(
                quality_preset=preset,
                quality={"traffic_density": 0.42, "destructibles": False},
            )
        )
        assert cfg.quality_preset == preset
        assert cfg.quality_settings["traffic_density"] == pytest.approx(0.42)
        assert cfg.quality_settings["destructibles"] is False
        for key in (
            "interior_quality",
            "destructibles",
            "vegetation_density",
            "lighting_quality",
            "traffic_density",
            "lod_distance",
        ):
            assert key in cfg.quality_settings

    def test_invalid_quality_preset_raises(self) -> None:
        with pytest.raises(ConfigError):
            resolve_quality_settings("potato")

    def test_invalid_navgraph_mode_raises(self) -> None:
        with pytest.raises(ConfigError):
            ProjectConfig.from_mapping(_base_mapping(navgraph_mode="invalid"))

    def test_benchmark_yaml_configs(self) -> None:
        shuya = ProjectConfig.load(REPO_ROOT / "configs" / "ivanovo_shuya_v2.yaml", root=REPO_ROOT)
        assert shuya.roads.verge_policy == "hybrid_ribbon"
        assert shuya.level is not None and shuya.level.grid.square_size_m >= 2.0
        assert shuya.weather_preset == "partly_cloudy"
        assert shuya.season == "summer"

        golden = ProjectConfig.load(REPO_ROOT / "configs" / "golden_sector.yaml", root=REPO_ROOT)
        assert golden.roads.verge_policy == "bounded_verge"
        assert golden.weather_preset == "partly_cloudy"
        assert golden.season == "summer"

        city = ProjectConfig.load(REPO_ROOT / "configs" / "ivanovo_city_slice.yaml", root=REPO_ROOT)
        assert city.roads.verge_policy == "bounded_verge"
        assert city.weather_preset == "partly_cloudy"
        assert city.season == "summer"


class TestUnifiedMainLevelAndPackaging:
    def test_unified_main_level_lua_decalroad_vs_lane_graph(self, tmp_path: Path) -> None:
        stems_default = ["rusngDemoNight", "rusngDemoFuel"]
        lua_default = render_unified_main_level_lua(stems_default)
        assert '"rusngDemoNight"' in lua_default
        assert '"rusngDemoFuel"' in lua_default
        assert "Navigation" not in lua_default
        assert "settings.setValue" not in lua_default

        stems_lane = ["rusngDemoNight", "rusngDemoFuel", "rusngDemoNavigation", "rusngDemoNight"]
        out = write_unified_main_level_lua(tmp_path, stems_lane)
        text = out.read_text(encoding="utf-8")
        assert text.count('"rusngDemoNight"') == 1
        assert '"rusngDemoFuel"' in text
        assert '"rusngDemoNavigation"' in text
        assert "onClientStartMission" in text
        assert "onClientEndMission" in text

    def test_package_level_includes_lua_extensions(self, tmp_path: Path) -> None:
        level_id = "demo_level"
        level_dir = tmp_path / "levels" / level_id
        level_dir.mkdir(parents=True)
        (level_dir / "info.json").write_text("{}", encoding="utf-8")
        (level_dir / "mainLevel.lua").write_text("return {}", encoding="utf-8")

        lua_dir = tmp_path / "lua" / "ge" / "extensions"
        lua_dir.mkdir(parents=True)
        (lua_dir / "rusngDemoLevelNight.lua").write_text("return {}", encoding="utf-8")
        (lua_dir / "rusngDemoLevelFuel.lua").write_text("return {}", encoding="utf-8")
        (lua_dir / "rusngDemoLevelExtraNight.lua").write_text("return {}", encoding="utf-8")
        (lua_dir / "rusngOtherLevelNight.lua").write_text("return {}", encoding="utf-8")

        zip_path = package_level(tmp_path, level_id)
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
        assert f"levels/{level_id}/info.json" in names
        assert f"levels/{level_id}/mainLevel.lua" in names
        assert "lua/ge/extensions/rusngDemoLevelNight.lua" in names
        assert "lua/ge/extensions/rusngDemoLevelFuel.lua" in names
        assert "lua/ge/extensions/rusngDemoLevelExtraNight.lua" not in names
        assert "lua/ge/extensions/rusngOtherLevelNight.lua" not in names

    def test_deploy_py_copies_lua_extensions_and_no_double_mount(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        spec = importlib.util.spec_from_file_location("deploy_mod", REPO_ROOT / "scripts" / "deploy.py")
        assert spec and spec.loader
        deploy_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(deploy_mod)

        # User folder resolution respects env var and explicit arg
        monkeypatch.setenv("BEAMNG_USER_DIR", str(tmp_path / "env_user"))
        assert deploy_mod.resolve_beamng_user_dir() == tmp_path / "env_user"
        assert deploy_mod.resolve_beamng_user_dir(tmp_path / "arg_user") == tmp_path / "arg_user"

        level_id = "ivanovo_city_slice"
        build_dir = tmp_path / "build"
        (build_dir / "levels" / level_id).mkdir(parents=True)
        (build_dir / "levels" / level_id / "info.json").write_text("{}", encoding="utf-8")
        (build_dir / f"{level_id}.zip").write_text("fakezip", encoding="utf-8")

        src_lua = build_dir / "lua" / "ge" / "extensions"
        src_lua.mkdir(parents=True)
        (src_lua / "rusngIvanovoCitySliceNight.lua").write_text("night", encoding="utf-8")
        (src_lua / "rusngIvanovoCitySliceFuel.lua").write_text("fuel", encoding="utf-8")
        (src_lua / "rusngOtherNight.lua").write_text("other", encoding="utf-8")

        user_dir = tmp_path / "user"
        assert deploy_mod.deploy(level_id, user_dir=user_dir, build_dir=build_dir) is True
        dst_lua = user_dir / "lua" / "ge" / "extensions"
        assert (user_dir / "levels" / level_id / "info.json").is_file()
        assert (dst_lua / "rusngIvanovoCitySliceNight.lua").is_file()
        assert (dst_lua / "rusngIvanovoCitySliceFuel.lua").is_file()
        assert not (dst_lua / "rusngOtherNight.lua").exists()
        # No double-mount: zip must NOT be copied into mods/ by default
        assert not (user_dir / "mods" / f"{level_id}.zip").exists()


class TestRailwaysAndPipelineWiring:
    def test_railways_to_corridors_uses_nonzero_ground_sampler(self) -> None:
        rw = Railway(
            osm_id=1,
            railway="rail",
            points=np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]], dtype=np.float64),
            gauge_m=1.520,
            electrified=True,
            bridge=False,
            tunnel=False,
            name="Test Line",
        )
        corridors = railways_to_corridors([rw], ground_sampler=lambda x, y: 120.0 + 0.02 * x)
        assert len(corridors) == 1
        assert corridors[0].surface_z is not None
        assert float(np.min(corridors[0].surface_z)) > 100.0

    def test_build_and_sectors_wire_railways_ground_sampler(self) -> None:
        for rel in (
            "src/ivanovo2beam/build.py",
            "src/ivanovo2beam/sectors/hybrid.py",
            "src/ivanovo2beam/sectors/multiblock.py",
        ):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            assert "railways_to_corridors(" in src and "ground_sampler=" in src, rel
            assert "export_railways(" in src and "water_network=" in src, rel

    def test_azs_suppression_runs_before_export_buildings(self) -> None:
        src = (REPO_ROOT / "src" / "ivanovo2beam" / "build.py").read_text(encoding="utf-8")
        idx_extract = src.index("extract_fuel_station_sites(")
        idx_filter = src.index("filter_suppressed_azs_buildings(")
        idx_export = src.index("building_objects, building_export = export_buildings(")
        assert idx_extract < idx_filter < idx_export

    def test_build_wires_hybrid_ribbon_and_unified_main_level(self) -> None:
        src = (REPO_ROOT / "src" / "ivanovo2beam" / "build.py").read_text(encoding="utf-8")
        assert 'verge_policy == "hybrid_ribbon"' in src
        assert "export_road_collision_ribbons(" in src
        assert "write_unified_main_level_lua(" in src
        assert 'config.navgraph_mode == "lane_graph"' in src


class TestOverrideStoreRoundtrip:
    def test_save_load_for_level_and_attribution(self, tmp_path: Path) -> None:
        proj = RegionProjection.from_config(
            {
                "bbox": {"west": 40.9, "south": 56.9, "east": 41.1, "north": 57.1},
                "projection": {
                    "central_meridian": 41.0,
                    "latitude_of_origin": 57.0,
                    "origin": [41.0, 57.0],
                },
            }
        )
        store = OverrideStore(level_id="roundtrip_lvl")
        store.add(
            OverrideEntry(
                override_id="ov_1",
                action="suppress",
                target_kind="building",
                osm_id=123456,
                source="field_survey",
                license="CC0-1.0",
                notes="Remove overlapping canopy",
            )
        )
        out_dir = tmp_path / "configs" / "overrides"
        out_dir.mkdir(parents=True)
        store.save(out_dir / "roundtrip_lvl.json")

        loaded = OverrideStore.load_for_level(tmp_path, "roundtrip_lvl", projection=proj)
        assert len(loaded.entries) == 1
        assert loaded.lookup_by_osm_id(123456, target_kind="building")
        attr = loaded.build_attribution_source_entry()
        assert attr is not None
