"""Offline unit tests for T5-4 real-GIS seamless Ivanovo Oblast sector pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ivanovo2beam.beamng.ter import read_ter
from ivanovo2beam.cli import main as cli_main
from ivanovo2beam.sectors import (
    DEFAULT_CORRIDOR_PRESETS,
    OblastSectorConfig,
    SectorId,
    build_oblast_sectors,
    check_disk_budget,
    load_oblast_config,
    make_oblast_grid,
    parse_sector_list,
    select_corridor_sectors,
    verify_oblast_manifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OBLAST_YAML = REPO_ROOT / "configs" / "ivanovo_oblast_sectors.yaml"


def _fast_cfg(tmp_path: Path, **overrides: object) -> OblastSectorConfig:
    kwargs: dict[str, object] = {
        "sector_size_m": 4096.0,
        "grid_size": 128,
        "subtiles_per_side": 4,
        "subtile_segments": 6,
        "road_step_m": 128.0,
        "nav_step_m": 512.0,
        "output_dir": tmp_path / "oblast_out",
        "cache_dir": tmp_path / "oblast_cache",
    }
    kwargs.update(overrides)
    return OblastSectorConfig(**kwargs)  # type: ignore[arg-type]


def test_load_oblast_config_and_grid_coordinates() -> None:
    cfg, presets = load_oblast_config(OBLAST_YAML)
    assert cfg.region_id == "ivanovo_oblast"
    assert cfg.sector_size_m == 4096.0
    assert cfg.subtiles_per_side == 4
    assert cfg.min_free_disk_gib == 10.0

    for name in (
        "ivanovo_shuya_2sector",
        "ivanovo_shuya",
        "ivanovo_plyos",
        "ivanovo_kineshma_yuryevets",
        "ivanovo_teikovo",
        "full_oblast",
    ):
        assert name in presets

    grid, proj = make_oblast_grid(cfg)
    ox, oy = proj.geo_to_world(40.97393, 56.99987)
    assert abs(ox) < 1e-2
    assert abs(oy) < 1e-2
    assert grid.sector_of(ox, oy) == SectorId(0, 0)

    bounds_00 = grid.bounds_of(SectorId(0, 0))
    bounds_10 = grid.bounds_of(SectorId(1, 0))
    assert bounds_00.x1 == pytest.approx(bounds_10.x0)
    assert bounds_00.width_m == pytest.approx(4096.0)


def test_corridor_sector_selection_all_presets() -> None:
    cfg, presets = load_oblast_config(OBLAST_YAML)
    grid, proj = make_oblast_grid(cfg)

    two = select_corridor_sectors("ivanovo_shuya_2sector", grid, proj, presets)
    assert two == [SectorId(0, 0), SectorId(1, 0)]

    shuya = select_corridor_sectors("ivanovo_shuya", grid, proj, presets)
    assert SectorId(0, 0) in shuya
    assert SectorId(5, -5) in shuya
    assert len(shuya) >= 6

    plyos = select_corridor_sectors("ivanovo_plyos", grid, proj, presets)
    assert SectorId(0, 0) in plyos
    assert len(plyos) >= 10

    ky = select_corridor_sectors("ivanovo_kineshma_yuryevets", grid, proj, presets)
    assert SectorId(0, 0) in ky
    assert len(ky) >= 25

    teikovo = select_corridor_sectors("ivanovo_teikovo", grid, proj, presets)
    assert SectorId(0, 0) in teikovo
    assert len(teikovo) >= 5

    full = select_corridor_sectors("full_oblast", grid, proj, presets)
    # ~220 x 145 km at 4096 m/sector spans > 1,500 sectors.
    assert len(full) > 1500
    assert SectorId(0, 0) in full

    with pytest.raises(ValueError, match="unknown corridor preset"):
        select_corridor_sectors("nonexistent_corridor", grid, proj, DEFAULT_CORRIDOR_PRESETS)


def test_parse_sector_list() -> None:
    parsed = parse_sector_list("sector_x0000_y0000, sector_x0001_y0000, sector_x0000_y0000")
    assert parsed == [SectorId(0, 0), SectorId(1, 0)]

    with pytest.raises(ValueError):
        parse_sector_list("   ,  ")


def test_disk_budget_preflight_check(tmp_path: Path) -> None:
    gib = 1024**3
    ok_report = check_disk_budget(
        tmp_path,
        sector_count=10,
        bytes_per_sector=4 * 1024 * 1024,
        min_free_gib=10.0,
        free_bytes_override=12 * gib,
    )
    assert ok_report.ok is True
    assert ok_report.warning is None
    assert ok_report.remaining_bytes > 10 * gib

    low_report = check_disk_budget(
        tmp_path,
        sector_count=10,
        bytes_per_sector=512 * 1024 * 1024,  # 5 GiB projected
        min_free_gib=10.0,
        free_bytes_override=12 * gib,  # leaves 7 GiB < 10 GiB
    )
    assert low_report.ok is False
    assert low_report.warning is not None
    assert "7.00 GiB" in low_report.warning

    cfg = _fast_cfg(tmp_path, estimated_bytes_per_sector=2 * gib, min_free_disk_gib=10.0)
    with pytest.raises(RuntimeError, match="Disk budget preflight failed"):
        build_oblast_sectors(
            [SectorId(0, 0), SectorId(1, 0)],
            cfg,
            free_bytes_override=12 * gib,
        )


def test_dry_run_does_not_write_files(tmp_path: Path) -> None:
    cfg = _fast_cfg(tmp_path)
    report = build_oblast_sectors(
        [SectorId(0, 0), SectorId(1, 0)],
        cfg,
        corridor="ivanovo_shuya_2sector",
        dry_run=True,
        free_bytes_override=50 * 1024**3,
    )
    assert report.dry_run is True
    assert report.selected_sectors == ("sector_x0000_y0000", "sector_x0001_y0000")
    assert report.built_sectors == ()
    assert not cfg.output_dir.exists()


def test_build_two_sector_seam_continuity_and_manifest(tmp_path: Path) -> None:
    cfg = _fast_cfg(tmp_path)
    report = build_oblast_sectors(
        [SectorId(0, 0), SectorId(1, 0)],
        cfg,
        corridor="ivanovo_shuya_2sector",
        free_bytes_override=50 * 1024**3,
    )
    assert report.failed_sectors == ()
    assert report.built_sectors == ("sector_x0000_y0000", "sector_x0001_y0000")
    assert report.max_seam_dz_m == 0.0

    # Shared runtime artifacts
    assert (cfg.output_dir / "anchor_terrain.ter").is_file()
    assert (cfg.output_dir / "floating_origin_config.json").is_file()
    assert (cfg.output_dir / "lua" / "ge" / "extensions" / "rusngStreamProto.lua").is_file()
    assert (cfg.output_dir / "art" / "shapes" / "stream_ground" / "main.materials.json").is_file()
    assert (cfg.output_dir / "art" / "shapes" / "stream_ground" / "stream_building.dae").is_file()

    # Exact TerrainBlock border parity
    ter_a = read_ter(cfg.output_dir / "sector_x0000_y0000" / "terrain.ter")
    ter_b = read_ter(cfg.output_dir / "sector_x0001_y0000" / "terrain.ter")
    assert np.array_equal(ter_a.heights[:, -1], ter_b.heights[:, 0])

    # Option B/C 4x4 ground tiles + 4 road ribbons + metadata JSONs
    for slot in ("sector_x0000_y0000", "sector_x0001_y0000"):
        sdir = cfg.output_dir / slot
        assert len(list((sdir / "ground_tiles").glob("*.dae"))) == 16
        assert len(list((sdir / "road_ribbons").glob("*.dae"))) == 4
        for fname in (
            "roads.json",
            "buildings.json",
            "railways.json",
            "azs.json",
            "night_meta.json",
            "forest_pivots.json",
            "navgraph.json",
            "sector_meta.json",
        ):
            assert (sdir / fname).is_file(), f"missing {slot}/{fname}"

    # Shared navgraph seam connector node ID
    nav_a = json.loads((cfg.output_dir / "sector_x0000_y0000" / "navgraph.json").read_text(encoding="utf-8"))
    nav_b = json.loads((cfg.output_dir / "sector_x0001_y0000" / "navgraph.json").read_text(encoding="utf-8"))
    shared = set(nav_a["nodes"]) & set(nav_b["nodes"])
    assert len(shared) == 1
    seam_id = next(iter(shared))
    assert nav_a["nodes"][seam_id]["pos"] == nav_b["nodes"][seam_id]["pos"]

    # Manifest SHA-256 verification and tamper detection
    ok, errs = verify_oblast_manifest(cfg.output_dir)
    assert ok is True
    assert errs == []

    tamper = cfg.output_dir / "sector_x0000_y0000" / "azs.json"
    tamper.write_text('{"tampered": true}', encoding="utf-8")
    ok_after, errs_after = verify_oblast_manifest(cfg.output_dir)
    assert ok_after is False
    assert any("azs.json" in e for e in errs_after)


def test_resumable_checkpoint_and_max_sectors(tmp_path: Path) -> None:
    cfg = _fast_cfg(tmp_path)
    first = build_oblast_sectors(
        [SectorId(0, 0), SectorId(1, 0)],
        cfg,
        max_sectors=1,
        free_bytes_override=50 * 1024**3,
    )
    assert first.built_sectors == ("sector_x0000_y0000",)
    assert first.skipped_sectors == ()

    second = build_oblast_sectors(
        [SectorId(0, 0), SectorId(1, 0)],
        cfg,
        resume=True,
        free_bytes_override=50 * 1024**3,
    )
    assert second.skipped_sectors == ("sector_x0000_y0000",)
    assert second.built_sectors == ("sector_x0001_y0000",)

    state = json.loads((cfg.output_dir / "sector_state.json").read_text(encoding="utf-8"))
    assert state["sectors"]["sector_x0000_y0000"]["status"] == "built"
    assert state["sectors"]["sector_x0001_y0000"]["status"] == "built"


def test_cli_build_oblast_sectors_dry_run_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(
        [
            "--json",
            "build-oblast-sectors",
            "--corridor",
            "ivanovo_shuya_2sector",
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["corridor"] == "ivanovo_shuya_2sector"
    assert payload["selected_sectors"] == ["sector_x0000_y0000", "sector_x0001_y0000"]
    assert payload["disk_budget"]["ok"] is True
