"""Wave 8 unit tests: CCD suppression, attribution, living_windows, benchmark dir, and DDS baking."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from shapely.geometry import Polygon

from ivanovo2beam.assets.manifest import (
    AssetExportStats,
    AssetManifest,
    ExternalAssetEntry,
    PlacementSpec,
    PropReplacementRule,
    ReplacementSpec,
    SuppressionPlan,
    compute_suppression_plan,
)
from ivanovo2beam.assets.provenance import (
    AssetProvenanceRecord,
    LicenseGateReport,
    augment_attribution_manifest,
)
from ivanovo2beam.assets.texture_cook import encode_png_rgba, is_ispc_texcomp_available
from ivanovo2beam.beamng.textures import (
    DXGI_FORMAT_BC5_UNORM,
    bake_procedural_textures_to_dds,
    is_procedural_texture_filename,
)
from ivanovo2beam.config import ProjectConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_benchmark_module():
    script_path = REPO_ROOT / "scripts" / "benchmark_level.py"
    spec = importlib.util.spec_from_file_location("benchmark_level", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_suppression_plan_dataclass_fields_and_non_destructive_merge() -> None:
    poly = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    manifest = AssetManifest(
        assets=[
            ExternalAssetEntry(
                id="ccd_sign_stop",
                source="dummy.n2",
                category="prop",
                placement=PlacementSpec(
                    mode="osm_tag_rule",
                    osm_selector={"highway": "stop"},
                    road_prop_role="stop_sign",
                    world_xy=(5.0, 5.0),
                ),
                replaces=ReplacementSpec(
                    osm_ids=("way/123", "relation/456"),
                    suppression_polygon_world=((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)),
                ),
            )
        ]
    )

    plan = compute_suppression_plan(manifest)
    assert isinstance(plan, SuppressionPlan)
    assert plan.osm_ids == {123, -456}
    assert len(plan.polygons) == 1
    assert len(plan.prop_rules) == 1
    assert isinstance(plan.prop_rules[0], PropReplacementRule)
    assert plan.prop_rules[0].road_prop_role == "stop_sign"

    # Mirror build.py merge pattern so fuel/prior suppressions are preserved
    suppressed_osm_ids: set[int] = {999}
    suppression_geoms: list[Polygon] = [poly]
    suppressed_osm_ids.update(plan.osm_ids)
    suppression_geoms.extend(plan.polygons)
    prop_rules = list(plan.prop_rules)

    assert suppressed_osm_ids == {999, 123, -456}
    assert len(suppression_geoms) == 2
    assert len(prop_rules) == 1


def test_build_py_uses_suppression_plan_and_inplace_attribution() -> None:
    src = (REPO_ROOT / "src" / "ivanovo2beam" / "build.py").read_text(encoding="utf-8")
    assert "plan = compute_suppression_plan(" in src
    assert "suppressed_osm_ids.update(plan.osm_ids)" in src
    assert "suppression_geoms.extend(plan.polygons)" in src
    assert "prop_rules = list(plan.prop_rules)" in src
    assert "suppressed_osm_ids, suppression_geoms, _prop_rules = compute_suppression_plan" not in src

    assert "manifest = augment_attribution_manifest(" not in src
    assert 'getattr(asset_export_stats_obj, "provenance_records", None)' in src
    assert "augment_attribution_manifest(manifest, records)" in src

    assert '"living_windows": getattr(config, "buildings_living_windows", "off")' in src
    assert "bake_procedural_textures_to_dds(" in src


def test_augment_attribution_manifest_mutates_inplace_from_stats_records() -> None:
    manifest: dict[str, object] = {
        "level_id": "test_level",
        "sources": [{"id": "osm", "name": "OpenStreetMap"}],
        "summary_notice": "Attribution notice",
    }
    stats = AssetExportStats(
        assets_loaded=1,
        provenance_records=[
            AssetProvenanceRecord(
                id="ccd_test_prop",
                source_path="assets_external/ccd/test.n2",
                format="ccd_n2",
                license="proprietary_local_only",
                redistributable=False,
                actual_sha256="a" * 64,
                placements=2,
            )
        ],
    )

    report = augment_attribution_manifest(manifest, stats.provenance_records)
    assert isinstance(report, LicenseGateReport)
    assert report.redistributable is False
    assert report.blocked_asset_ids == ("ccd_test_prop",)
    assert manifest["redistributable"] is False
    assert isinstance(manifest["external_assets"], list)
    assert len(manifest["external_assets"]) == 1
    assert "LOCAL PLAY ONLY" in str(manifest["summary_notice"])


def test_config_living_windows_default_and_override(tmp_path: Path) -> None:
    base_cfg = {
        "region": {
            "id": "test_reg",
            "title": "Test Region",
            "bbox": [40.95, 56.98, 41.00, 57.02],
            "projection": {"origin_lon": 40.975, "origin_lat": 57.00, "extent_m": 1000},
        },
        "terrain": {"source": "synthetic", "resolution_m": 10},
    }
    cfg_default = ProjectConfig.from_mapping(base_cfg, root=tmp_path)
    assert cfg_default.buildings_living_windows == "off"
    assert cfg_default.bake_procedural_dds is False

    lw_cfg = {
        **base_cfg,
        "buildings": {"living_windows": "room_box"},
        "build": {"bake_procedural_dds": True},
    }
    cfg_lw = ProjectConfig.from_mapping(lw_cfg, root=tmp_path)
    assert cfg_lw.buildings_living_windows == "room_box"
    assert cfg_lw.bake_procedural_dds is True


def test_benchmark_default_user_dir_and_texture_cooker_wait(tmp_path: Path) -> None:
    bm = _load_benchmark_module()
    assert str(bm._PRIMARY_USER_DIR).lower().endswith(
        r"appdata\local\beamng\beamng.drive\current"
    )
    assert bm.DEFAULT_USER_DIR == bm.resolve_default_user_dir()

    # Missing log returns immediately without blocking
    res_missing = bm.wait_for_texture_cooker_idle(tmp_path / "missing.log", idle_s=0.1, timeout_s=1.0)
    assert res_missing["saw_texture_cooker"] is False
    assert res_missing["timed_out"] is False

    # Existing log with TextureCooker lines settles cleanly when idle
    log_path = tmp_path / "beamng.log"
    log_path.write_text(
        "0.10|I|TextureCooker| Importing t_urb_sidewalk_paving_b.color.png\n"
        "0.25|I|TextureCooker| Finished importing t_urb_sidewalk_paving_b.color.png\n",
        encoding="utf-8",
    )
    res_idle = bm.wait_for_texture_cooker_idle(log_path, idle_s=0.15, timeout_s=2.0, poll_interval_s=0.05)
    assert res_idle["saw_texture_cooker"] is True
    assert res_idle["cooker_lines"] == 2
    assert res_idle["timed_out"] is False


def test_procedural_texture_filename_matching() -> None:
    assert is_procedural_texture_filename("t_urb_sidewalk_paving_b.color.png")
    assert is_procedural_texture_filename("t_bld_brick_nm.normal.png")
    assert is_procedural_texture_filename("t_urb_curb_concrete_r.data.png")
    assert is_procedural_texture_filename("t_bld_metal_m.data.png")
    assert is_procedural_texture_filename("t_bld_win_e.color.png")
    assert is_procedural_texture_filename("t_bld_interior_atlas_eo.data.png")
    assert is_procedural_texture_filename("t_bld_atlas_fence_o.data.png")
    assert is_procedural_texture_filename("rusng_signal_lenses_p.color.png")
    assert not is_procedural_texture_filename("preview.png")
    assert not is_procedural_texture_filename("t_terrain_base.png")


def test_bake_procedural_textures_fallback_when_unavailable(tmp_path: Path) -> None:
    tex_dir = tmp_path / "art" / "shapes" / "urban"
    tex_dir.mkdir(parents=True)
    png = tex_dir / "t_urb_sidewalk_paving_b.color.png"
    rgba = np.full((16, 16, 4), [140, 140, 140, 255], dtype=np.uint8)
    png.write_bytes(encode_png_rgba(rgba))
    mat_json = tex_dir / "main.materials.json"
    mat_json.write_text(
        json.dumps({"m_urb_sidewalk": {"Stages": [{"baseColorMap": "/levels/t/art/shapes/urban/t_urb_sidewalk_paving_b.color.png"}]}}),
        encoding="utf-8",
    )

    res_disabled = bake_procedural_textures_to_dds(tmp_path, enabled=False)
    assert res_disabled["enabled"] is False
    assert res_disabled["skipped_reason"] == "disabled"
    assert png.is_file()

    with patch("ivanovo2beam.beamng.textures.is_ispc_texcomp_available", return_value=False):
        res_unavail = bake_procedural_textures_to_dds(tmp_path, enabled=True)
    assert res_unavail["enabled"] is False
    assert res_unavail["skipped_reason"] == "ispc_texcomp_unavailable"
    assert png.is_file()
    assert ".png" in mat_json.read_text(encoding="utf-8")


@pytest.mark.skipif(not is_ispc_texcomp_available(), reason="ispc_texcomp not installed in this Python")
def test_bake_procedural_textures_bc7_and_bc5_real_encode(tmp_path: Path) -> None:
    import struct

    tex_dir = tmp_path / "art" / "shapes" / "urban"
    tex_dir.mkdir(parents=True)
    b_png = tex_dir / "t_urb_sidewalk_paving_b.color.png"
    nm_png = tex_dir / "t_urb_sidewalk_paving_nm.normal.png"
    r_png = tex_dir / "t_urb_sidewalk_paving_r.data.png"

    b_png.write_bytes(encode_png_rgba(np.full((16, 16, 4), [140, 140, 140, 255], dtype=np.uint8)))
    nm_png.write_bytes(encode_png_rgba(np.full((16, 16, 4), [128, 128, 255, 255], dtype=np.uint8)))
    r_png.write_bytes(encode_png_rgba(np.full((16, 16, 4), [200, 200, 200, 255], dtype=np.uint8)))

    mat_json = tex_dir / "main.materials.json"
    mat_json.write_text(
        json.dumps(
            {
                "m_urb_sidewalk": {
                    "Stages": [
                        {
                            "baseColorMap": "/levels/t/art/shapes/urban/t_urb_sidewalk_paving_b.color.png",
                            "normalMap": "/levels/t/art/shapes/urban/t_urb_sidewalk_paving_nm.normal.png",
                            "roughnessMap": "/levels/t/art/shapes/urban/t_urb_sidewalk_paving_r.data.png",
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    stats = bake_procedural_textures_to_dds(tmp_path, enabled=True, remove_png_after_bake=True)
    assert stats["baked"] == 3
    assert stats["bc7"] == 2
    assert stats["bc5"] == 1
    assert stats["failed"] == 0
    assert stats["materials_files_updated"] == 1
    assert stats["material_refs_updated"] == 3
    assert stats["pngs_removed"] == 3

    assert not b_png.exists() and not nm_png.exists() and not r_png.exists()
    b_dds = b_png.with_suffix(".dds")
    nm_dds = nm_png.with_suffix(".dds")
    r_dds = r_png.with_suffix(".dds")
    assert b_dds.is_file() and nm_dds.is_file() and r_dds.is_file()

    # Check DX10 header magic, LINEARSIZE flag, and DXGI format for BC5 normal map
    nm_bytes = nm_dds.read_bytes()
    assert nm_bytes[:4] == b"DDS "
    flags = struct.unpack_from("<I", nm_bytes, 8)[0]
    assert flags & 0x80000  # DDSD_LINEARSIZE required for BC5/BC7
    dxgi_fmt = struct.unpack_from("<I", nm_bytes, 128)[0]
    assert dxgi_fmt == DXGI_FORMAT_BC5_UNORM

    # Decode BC5 DDS and verify zero alternating-column [R, 255] corruption
    import io
    from PIL import Image
    from ivanovo2beam.beamng.textures import encode_bc5_dds_bytes

    nm_arr = np.asarray(Image.open(io.BytesIO(nm_bytes)))
    assert np.max(np.abs(nm_arr[:, :, 0].astype(int) - 128)) <= 2
    assert np.max(np.abs(nm_arr[:, :, 1].astype(int) - 128)) <= 2
    assert float(nm_arr[:, :, 0].mean(axis=0).std()) < 1.0

    # Verify asymmetric RG gradient survives BC5 packing without channel swap or half-width clip
    yy, xx = np.mgrid[0:16, 0:16]
    grad = np.zeros((16, 16, 4), dtype=np.uint8)
    grad[:, :, 0] = xx * 16
    grad[:, :, 1] = yy * 16
    grad[:, :, 2] = 255
    grad[:, :, 3] = 255
    grad_dds, _ = encode_bc5_dds_bytes(grad)
    grad_arr = np.asarray(Image.open(io.BytesIO(grad_dds)))
    assert int(np.max(np.abs(grad_arr[:, :, 0].astype(int) - grad[:, :, 0].astype(int)))) <= 4
    assert int(np.max(np.abs(grad_arr[:, :, 1].astype(int) - grad[:, :, 1].astype(int)))) <= 4

    updated = json.loads(mat_json.read_text(encoding="utf-8"))
    stage = updated["m_urb_sidewalk"]["Stages"][0]
    assert stage["baseColorMap"].endswith("t_urb_sidewalk_paving_b.color.dds")
    assert stage["normalMap"].endswith("t_urb_sidewalk_paving_nm.normal.dds")
    assert stage["roughnessMap"].endswith("t_urb_sidewalk_paving_r.data.dds")


def test_collect_hardscape_building_polygons_handles_building_footprint() -> None:
    from ivanovo2beam.buildings.footprints import BuildingFootprint
    from ivanovo2beam.terrain.builder import _collect_hardscape_building_polygons

    ring = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 15.0], [0.0, 15.0], [0.0, 0.0]], dtype=np.float64)
    fp = BuildingFootprint(
        osm_id=101,
        ring=ring,
        holes=(),
        area_m2=300.0,
        levels=5.0,
        height_m=15.0,
        height_source="levels",
        klass="apartments",
        building_tag="apartments",
        name="Test Apt",
        tags={"building": "apartments"},
    )
    raw_poly = Polygon([(50, 50), (60, 50), (60, 60), (50, 60)])
    out = _collect_hardscape_building_polygons([fp, raw_poly])
    assert len(out) == 2
    assert not isinstance(out[0], BuildingFootprint)
    assert isinstance(out[0], Polygon)
    assert out[0].area > fp.area_m2
    assert isinstance(out[1], Polygon)


def test_night_max_active_lights_default_72_and_plate_mirror_in_build_py(tmp_path: Path) -> None:
    base_cfg = {
        "region": {
            "id": "test_reg",
            "title": "Test Region",
            "bbox": [40.95, 56.98, 41.00, 57.02],
            "projection": {"origin_lon": 40.975, "origin_lat": 57.00, "extent_m": 1000},
        },
        "terrain": {"source": "synthetic", "resolution_m": 10},
    }
    cfg = ProjectConfig.from_mapping(base_cfg, root=tmp_path)
    assert cfg.night_max_active_lights == 72

    src = (REPO_ROOT / "src" / "ivanovo2beam" / "build.py").read_text(encoding="utf-8")
    assert 'getattr(config, "night_max_active_lights", 72)' in src
    assert 'getattr(config, "night_max_active_lights", 48)' not in src
    assert "licenseplates" in src and "licensePlate-default.sktemplate.json" in src
    assert "config.build_dir" in src
    assert "generate_minimap_png(" in src
    assert 'info_payload["minimap"] = minimap_entry if isinstance(minimap_entry, list) else [minimap_entry]' in src
    # Verify filter_suppressed_buildings 2-tuple is unpacked cleanly
    assert "buildings = list(_filt_res[0]) if isinstance(_filt_res, tuple) else _filt_res" in src
    # Verify plate mirror does not reference mod_root before assignment
    plate_idx = src.index("licensePlate-default.sktemplate.json")
    mod_root_idx = src.index("mod_root = config.build_dir")
    assert "mod_root" not in src[max(0, plate_idx - 250) : plate_idx]
    assert plate_idx < mod_root_idx


def test_real_configs_enable_procedural_dds_baking() -> None:
    city = ProjectConfig.load(REPO_ROOT / "configs" / "ivanovo_city_slice.yaml")
    shuya = ProjectConfig.load(REPO_ROOT / "configs" / "ivanovo_shuya_v2.yaml")
    assert city.bake_procedural_dds is True
    assert shuya.bake_procedural_dds is True


def test_generate_minimap_png_creates_valid_image(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from ivanovo2beam.beamng.textures import generate_minimap_png

    heights = np.linspace(100.0, 120.0, 64 * 64, dtype=np.float32).reshape((64, 64))
    roads = [
        SimpleNamespace(
            highway="primary",
            points=np.array([[100.0, 100.0], [900.0, 900.0]], dtype=np.float64),
        )
    ]
    water = [
        SimpleNamespace(
            points=np.array([[0.0, 500.0], [1000.0, 500.0]], dtype=np.float64),
        )
    ]
    out = generate_minimap_png(
        tmp_path,
        heights=heights,
        origin_x=0.0,
        origin_y=0.0,
        extent_m=1000.0,
        roads=roads,
        water=water,
        size=128,
        rel_path="minimap/terrain.png",
    )
    assert out.is_file()
    blob = out.read_bytes()
    assert blob[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(blob) > 500
