"""Offline integration tests for Wave 5 wiring (T3-1, T3-2, T3-3, T4-2)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from scripts import deploy as deploy_mod

from ivanovo2beam.beamng.audio import AudioConfig, export_spatial_audio
from ivanovo2beam.beamng.bigmap import (
    apply_bigmap_to_scene_tree,
    build_bigmap_bundle,
    merge_spawn_points_into_info,
)
from ivanovo2beam.beamng.level import SceneTree
from ivanovo2beam.build import (
    _LUA_EXTENSION_SUFFIXES,
    _level_lua_extension_names,
    package_level,
    render_unified_main_level_lua,
)
from ivanovo2beam.config import ProjectConfig
from ivanovo2beam.gameplay import (
    driving_school_extension_name,
    export_delivery_facilities,
    export_driving_school,
    export_gameplay_missions,
)
from ivanovo2beam.interactive import (
    InteractiveConfig,
    export_interactive_extension,
    interactive_extension_stem,
)
from ivanovo2beam.roads.semantics import RoadNetworkIR, RoadSegmentIR
from ivanovo2beam.roads.wayfinding import export_wayfinding_metadata, plan_wayfinding_boards
from ivanovo2beam.urban.living_world import LivingWorldConfig, export_living_world
from ivanovo2beam.world_ir import WorldFeatureIR, WorldFeatureRegistry


def _minimal_road_ir() -> RoadNetworkIR:
    import numpy as np

    from ivanovo2beam.roads.semantics import SpatialReservationIndex, UrbanExportIR

    seg = RoadSegmentIR(
        segment_id="seg_1",
        osm_way_id=101,
        start_node_id=1,
        end_node_id=2,
        node_ids=(1, 2),
        points_xy=np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]], dtype=np.float64),
        points_z=np.array([120.0, 120.0, 120.0], dtype=np.float64),
        length_m=200.0,
        highway="primary",
        role="arterial",
        surface="asphalt",
        paved=True,
        drivable=True,
        bridge=False,
        tunnel=False,
        layer=0,
        oneway=False,
        roundabout=False,
        divided=False,
        width_m=9.0,
        lanes_forward=1,
        lanes_backward=1,
        lanes=(),
        speed_limit_kph=60.0,
        overtaking_zones=(),
        marking_zones=(),
        in_settlement=True,
        settlement_name="Иваново",
        settlement_kind="city",
        road_ref="",
        street_name="ул. Ленина",
        priority_rank=80,
    )
    return RoadNetworkIR(
        segments=(seg,),
        junctions=(),
        crosswalks=(),
        bus_stops=(),
        level_crossings=(),
        settlements=(),
        rules=(),
        turn_restrictions=(),
        urban=UrbanExportIR(
            carriageway_edges=(),
            crosswalk_polys=(),
            junction_polys=(),
            island_polys=(),
            sidewalk_corridors=(),
            driveway_anchors=(),
            bus_bay_anchors=(),
            reservation_index=SpatialReservationIndex(),
        ),
        segments_by_id={seg.segment_id: seg},
        junctions_by_id={},
        junctions_by_node={},
        adjacency={1: (seg.segment_id,), 2: (seg.segment_id,)},
    )


def _minimal_registry() -> WorldFeatureRegistry:
    reg = WorldFeatureRegistry(level_id="test_slice")
    reg.add(
        WorldFeatureIR(
            stable_id="azs_1",
            category="fuel_station",
            world_xy=(50.0, 12.0),
            z=120.0,
            osm_id=1,
            name="АЗС Тест",
        )
    )
    reg.add(
        WorldFeatureIR(
            stable_id="settlement_1",
            category="settlement",
            world_xy=(100.0, 20.0),
            z=120.0,
            osm_id=2,
            name="Иваново",
        )
    )
    return reg


@pytest.mark.parametrize(
    "config_name",
    [
        "configs/golden_sector.yaml",
        "configs/ivanovo_city_slice.yaml",
        "configs/ivanovo_shuya_v2.yaml",
    ],
)
def test_wave5_config_safe_defaults(config_name: str) -> None:
    cfg = ProjectConfig.load(config_name)
    assert cfg.wayfinding_enabled is True
    assert cfg.bigmap_enabled is True
    assert cfg.companion_enabled is False
    assert cfg.audio_enabled is True
    assert cfg.living_world_enabled is True
    assert cfg.gameplay_enabled is True
    assert cfg.gameplay_fines_enabled is False
    assert cfg.driving_school_enabled is True
    assert cfg.interactive_enabled is False


def test_wave5_config_override_flags() -> None:
    raw = {
        "region": {
            "id": "test",
            "title": "Test",
            "bbox": {"west": 40.9, "south": 56.9, "east": 41.1, "north": 57.1},
        },
        "interactive": {"enabled": True},
        "companion": {"enabled": True},
        "gameplay": {"enabled": True, "fines_enabled": True, "driving_school_enabled": False},
        "audio": {"enabled": False},
    }
    cfg = ProjectConfig.from_mapping(raw)
    assert cfg.interactive_enabled is True
    assert cfg.companion_enabled is True
    assert cfg.gameplay_fines_enabled is True
    assert cfg.driving_school_enabled is False
    assert cfg.audio_enabled is False


def test_lua_extension_stems_underscore_free_and_synced() -> None:
    assert _LUA_EXTENSION_SUFFIXES == deploy_mod._LUA_EXTENSION_SUFFIXES
    for level_id in ("ivanovo_mvp", "ivanovo_shuya_v2", "ivanovo_golden_sector"):
        build_names = _level_lua_extension_names(level_id)
        deploy_names = deploy_mod._level_lua_extension_names(level_id)
        assert build_names == deploy_names
        for name in build_names:
            stem = Path(name).stem
            assert "_" not in stem, f"Lua extension stem must be underscore-free: {stem}"
    assert "_" not in driving_school_extension_name("ivanovo_shuya_v2")
    assert "_" not in interactive_extension_stem("ivanovo_shuya_v2")


def test_unified_main_level_lua_includes_wave5_safely() -> None:
    stems = [
        "rusngIvanovoShuyaV2Night",
        "rusngIvanovoShuyaV2Fuel",
        driving_school_extension_name("ivanovo_shuya_v2"),
        interactive_extension_stem("ivanovo_shuya_v2"),
    ]
    lua = render_unified_main_level_lua(stems)
    for stem in stems:
        assert f'"{stem}"' in lua
    assert "pcall(extensions.load, name)" in lua
    assert "pcall(ext.load)" in lua
    assert "pcall(extensions.unload, name)" in lua


def test_wave5_exports_and_package_level_zip_contents(tmp_path: Path) -> None:
    level_id = "test_slice"
    build_dir = tmp_path / "build"
    level_dir = build_dir / "levels" / level_id
    level_dir.mkdir(parents=True)

    road_ir = _minimal_road_ir()
    reg = _minimal_registry()

    # T3-1: wayfinding + bigmap
    wf_plan = plan_wayfinding_boards(road_ir, world_features=reg)
    wf_path = export_wayfinding_metadata(level_dir / "wayfinding.json", wf_plan)
    assert wf_path.is_file()

    bundle = build_bigmap_bundle(reg, level_id=level_id)
    tree = SceneTree(level_id)
    apply_bigmap_to_scene_tree(tree, bundle)
    merged_info = merge_spawn_points_into_info({"spawnPoints": []}, bundle)
    assert merged_info["spawnPoints"]
    bundle.export_json(level_dir / "bigmap_data.json")
    (level_dir / "info.json").write_text(json.dumps(merged_info), encoding="utf-8")

    # T3-2: spatial audio + living world
    export_spatial_audio(level_dir, config=AudioConfig(enabled=True))
    export_living_world(level_dir, level_id, config=LivingWorldConfig(enabled=True))

    # T3-3: facilities + missions + driving school
    export_delivery_facilities(reg, level_dir, level_id=level_id, road_ir=road_ir)
    export_gameplay_missions(reg, road_ir, level_dir, level_id=level_id, fines_enabled=False)
    ds_paths = export_driving_school(road_ir, reg, build_dir, level_id=level_id)
    assert ds_paths["lua"].is_file()

    # T4-2: interactive (opt-in disabled check + explicit enabled export check)
    int_res = export_interactive_extension(
        level_dir,
        level_id=level_id,
        config=InteractiveConfig(enabled=True),
    )
    lua_dst = build_dir / "lua" / "ge" / "extensions" / Path(int_res["luaPath"]).name
    lua_dst.parent.mkdir(parents=True, exist_ok=True)
    lua_dst.write_text(Path(int_res["luaPath"]).read_text(encoding="utf-8"), encoding="utf-8")

    # Package and verify every Wave 5 directory + extension is inside the mod zip
    zip_path = package_level(build_dir, level_id)
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())

    assert f"levels/{level_id}/wayfinding.json" in names
    assert f"levels/{level_id}/bigmap_data.json" in names
    assert f"levels/{level_id}/dynamicAudioEmitters/forestData.audioSFX.json" in names
    assert f"levels/{level_id}/dynamicAudioEmitters/ribbonData.audioSFX.json" in names
    assert f"levels/{level_id}/vehicles/common/licenseplates/rusng_37/licensePlate-default.sktemplate.json" in names
    assert f"levels/{level_id}/buslines/{level_id}.buslines.json" in names
    assert f"levels/{level_id}/buslines/{level_id}.busstops.json" in names
    assert f"levels/{level_id}/living_world.json" in names
    assert f"levels/{level_id}/facilities/rusng_deliveries.facilities.json" in names
    assert f"levels/{level_id}/facilities/rusng_deliveries.sites.json" in names
    assert f"levels/{level_id}/gameplay_missions/taxi.json" in names
    assert f"levels/{level_id}/gameplay_missions/delivery.json" in names
    assert f"levels/{level_id}/gameplay_missions/rally.json" in names
    assert f"levels/{level_id}/speed_traps.json" in names
    assert f"levels/{level_id}/driving_school.json" in names
    assert f"lua/ge/extensions/{driving_school_extension_name(level_id)}.lua" in names
    assert f"lua/ge/extensions/{interactive_extension_stem(level_id)}.lua" in names


def test_config_overlay_deep_merge_and_cli_flag(tmp_path: Path) -> None:
    from ivanovo2beam.cli import build_parser
    from ivanovo2beam.config import REPO_ROOT, ProjectConfig

    overlay = tmp_path / "ov.yaml"
    overlay.write_text(
        "external_assets:\n  enabled: true\n  manifest: assets_external/demo.yaml\n  allow_redistribute: false\n",
        encoding="utf-8",
    )
    cfg = ProjectConfig.load(REPO_ROOT / "configs" / "ivanovo_city_slice.yaml", overlays=[overlay])
    assert cfg.level.id == "ivanovo_city_slice"
    assert cfg.asset_manifest is not None
    assert cfg.asset_manifest.name == "demo.yaml"

    args = build_parser().parse_args(
        ["-c", "configs/ivanovo_city_slice.yaml", "--overlay", str(overlay), "info"]
    )
    assert args.overlay == [str(overlay)]


def test_gameplay_facilities_returns_path_handled_cleanly() -> None:
    from pathlib import Path as _P

    build_src = (_P(__file__).resolve().parents[1] / "src" / "ivanovo2beam" / "build.py").read_text(encoding="utf-8")
    assert "from collections.abc import Mapping" in build_src
    assert "isinstance(fac_paths, Mapping)" in build_src
    assert "isinstance(mission_paths, Mapping)" in build_src
