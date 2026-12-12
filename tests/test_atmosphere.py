"""Tests for BeamNG atmosphere, ScatterSky, TimeOfDay, CloudLayer, and LevelInfo."""

from __future__ import annotations

import pytest

from ivanovo2beam.beamng.level import SceneTree, build_sun_and_sky
from ivanovo2beam.config import REPO_ROOT, ProjectConfig


class TestAtmosphereAndLighting:
    def test_build_sun_and_sky_golden_afternoon_defaults(self) -> None:
        tree = SceneTree(level_id="ivanovo_shuya_v2")
        build_sun_and_sky(
            tree,
            ("level_objects", "sky_and_sun"),
            latitude=56.92439,
            longitude=41.16958,
            elevation_m=120.0,
        )

        objs = {o["name"]: o for o in tree.objects[("level_objects", "sky_and_sun")]}
        assert set(objs) == {"sunsky", "tod", "theLevelInfo", "clouds"}

        sunsky = objs["sunsky"]
        assert sunsky["class"] == "ScatterSky"
        assert 15.0 <= sunsky["elevation"] <= 35.0
        assert sunsky["sunScale"][0] >= sunsky["sunScale"][1] > sunsky["sunScale"][2]
        assert sunsky["enableFogFallBack"] is False
        assert sunsky["mieScattering"] >= 0.0005

        tod = objs["tod"]
        assert tod["class"] == "TimeOfDay"
        assert tod["version"] == 2
        assert tod["utcOffset"] == "3"
        assert tod["dstRule"] == "none"
        assert tod["time"] == pytest.approx(0.24)
        assert tod["startTime"] == pytest.approx(0.24)
        assert tod["latitude"] == pytest.approx(56.92439)
        assert tod["longitude"] == pytest.approx(41.16958)

        info = objs["theLevelInfo"]
        assert info["class"] == "LevelInfo"
        assert info["canvasClearColor"] == "black"
        assert 150.0 <= info["fogAtmosphereHeight"] <= 350.0
        assert info["fogDensity"] == pytest.approx(0.00016)
        assert info["visibleDistance"] == pytest.approx(12000.0)

        clouds = objs["clouds"]
        assert clouds["class"] == "CloudLayer"
        assert 0.2 <= clouds["coverage"] <= 0.6
        assert clouds["cirrusCoverage"] > 0.0
        assert clouds["altitudeKm"] > 0.0

    def test_build_sun_and_sky_preserves_explicit_fog_and_is_deterministic(self) -> None:
        def _render() -> dict[str, str]:
            t = SceneTree(level_id="ivanovo_shuya_v2")
            build_sun_and_sky(
                t,
                ("level_objects", "sky_and_sun"),
                latitude=56.92439,
                longitude=41.16958,
                elevation_m=120.0,
                time_of_day=0.24,
                visible_distance_m=12000.0,
                fog_density=0.00018,
            )
            return t.render()

        r1 = _render()
        r2 = _render()
        assert r1 == r2

        sky_json = r1["main/MissionGroup/level_objects/sky_and_sun/items.level.json"]
        assert '"fogDensity":0.00018' in sky_json

    def test_ivanovo_shuya_v2_config_sets_golden_hour_time_of_day(self) -> None:
        cfg = ProjectConfig.load(REPO_ROOT / "configs" / "ivanovo_shuya_v2.yaml")
        assert cfg.level is not None
        assert cfg.level.time_of_day == pytest.approx(0.24)
