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


def test_make_dem_elevation_sampler_mock_and_real_boundary_identity(tmp_path: Path) -> None:
    """Mock GeoTIFF DEM guarantees bit-for-bit identical boundary elevations across adjacent sectors."""
    from ivanovo2beam.sectors.oblast import make_dem_elevation_sampler
    from ivanovo2beam.terrain._geotiff import FallbackAffine, FallbackGeoCRS, open_geotiff

    cfg = _fast_cfg(tmp_path)
    grid, proj = make_oblast_grid(cfg)
    # Build a synthetic WGS84 DEM covering both sector_x0000_y0000 and sector_x0001_y0000.
    dem_path = tmp_path / "mock_copernicus.tif"
    w, s, e, n = 40.95, 56.98, 41.15, 57.06
    h, wid = 40, 60
    xs = np.linspace(w, e, wid, dtype=np.float64)
    ys = np.linspace(n, s, h, dtype=np.float64)
    lon_g, lat_g = np.meshgrid(xs, ys)
    elev = (110.0 + 35.0 * (lon_g - w) + 20.0 * (lat_g - s)).astype(np.float32)
    step_x = (e - w) / wid
    step_y = (n - s) / h
    transform = FallbackAffine.translation(w, n) @ FallbackAffine.scale(step_x, -step_y)
    with open_geotiff(
        dem_path,
        "w",
        driver="GTiff",
        height=h,
        width=wid,
        count=1,
        dtype="float32",
        crs=FallbackGeoCRS.from_epsg(4326),
        transform=transform,
    ) as ds:
        ds.write(elev, 1)

    with make_dem_elevation_sampler(dem_path, proj) as sampler:
        b0 = grid.bounds_of(SectorId(0, 0))
        b1 = grid.bounds_of(SectorId(1, 0))
        seam_y = np.linspace(b0.y0, b0.y1, 33, dtype=np.float64)
        z_east = sampler(np.full_like(seam_y, b0.x1), seam_y)
        z_west = sampler(np.full_like(seam_y, b1.x0), seam_y)
        assert np.all(np.isfinite(z_east))
        assert np.array_equal(z_east, z_west)


def test_real_gis_cached_dem_sampler_if_available() -> None:
    """When main repo Copernicus DEM cache exists locally, verify exact seam identity on real raster."""
    from ivanovo2beam.sectors.oblast import make_dem_elevation_sampler

    candidates = [
        REPO_ROOT / ".cache" / "dem" / "34f3adefb3970dd54802d1598e69bd3294f56ab61598ae7b81b10f48e511b439.tif",
        Path(r"F:\Projects\ivanovobeamng\.cache\dem\34f3adefb3970dd54802d1598e69bd3294f56ab61598ae7b81b10f48e511b439.tif"),
    ]
    dem_path = next((p for p in candidates if p.is_file()), None)
    if dem_path is None:
        pytest.skip("cached Copernicus DEM not present in this environment")

    cfg, _ = load_oblast_config(OBLAST_YAML)
    grid, proj = make_oblast_grid(cfg)
    with make_dem_elevation_sampler(dem_path, proj) as sampler:
        b0 = grid.bounds_of(SectorId(0, 0))
        b1 = grid.bounds_of(SectorId(1, 0))
        ys = np.linspace(b0.y0, b0.y1, 65, dtype=np.float64)
        z_a = sampler(np.full_like(ys, b0.x1), ys)
        z_b = sampler(np.full_like(ys, b1.x0), ys)
        assert float(np.max(np.abs(z_a - z_b))) == 0.0
        assert 80.0 <= float(np.min(z_a)) <= float(np.max(z_a)) <= 180.0


def test_osm_feature_clipping_ribbons_buildings_and_level_emit(tmp_path: Path) -> None:
    """Real-GIS OSM path clips roads exactly on seam, emits DAE ribbons/buildings, navgraph, and playable level."""
    from ivanovo2beam.osm.types import OsmData, OsmWay
    from ivanovo2beam.sectors.oblast import extract_sector_osm_features

    cfg = _fast_cfg(
        tmp_path,
        real_gis_level_id="rusng_oblast_test_lvl",
        emit_level_dir=tmp_path / "levels" / "rusng_oblast_test_lvl",
    )
    grid, proj = make_oblast_grid(cfg)

    # Synthetic OSM extract spanning sector_x0000_y0000 | sector_x0001_y0000 seam (x = 4096 m).
    osm = OsmData(source="unit_test")
    coords_world = {
        1: (2500.0, 2048.0),
        2: (4096.0, 2048.0),
        3: (5600.0, 2048.0),
        4: (2000.0, 1500.0),
        5: (6200.0, 2500.0),  # diagonal road crossing seam x=4096!
        10: (3000.0, 2100.0),
        11: (3020.0, 2100.0),
        12: (3020.0, 2115.0),
        13: (3000.0, 2115.0),
        20: (4800.0, 2120.0),
        21: (4825.0, 2120.0),
        22: (4825.0, 2138.0),
        23: (4800.0, 2138.0),
        30: (3500.0, 2080.0),  # AZS fuel node
        31: (3400.0, 2055.0),  # streetlamp
        40: (2800.0, 1800.0),  # railway
        41: (5200.0, 1800.0),
    }
    for nid, (wx, wy) in coords_world.items():
        osm.nodes[nid] = proj.world_to_geo(wx, wy)
    osm.node_tags[30] = {"amenity": "fuel", "name": "Test AZS", "brand": "TestFuel"}
    osm.node_tags[31] = {"highway": "street_lamp"}
    osm.ways = [
        OsmWay(id=100, nodes=(1, 2, 3), tags={"highway": "primary", "ref": "Р-152", "lanes": "2"}),
        OsmWay(id=101, nodes=(4, 5), tags={"highway": "secondary", "name": "Diagonal"}),
        OsmWay(id=200, nodes=(10, 11, 12, 13, 10), tags={"building": "apartments", "building:levels": "5"}),
        OsmWay(id=201, nodes=(20, 21, 22, 23, 20), tags={"building": "house"}),
        OsmWay(id=300, nodes=(40, 41), tags={"railway": "rail", "name": "Main Line"}),
    ]

    b0 = grid.bounds_of(SectorId(0, 0))
    feats_0 = extract_sector_osm_features(osm, proj, b0.as_tuple(), max_buildings=50)
    assert len(feats_0["roads"]) == 2
    assert len(feats_0["buildings"]) == 1
    assert len(feats_0["railways"]) == 1
    assert len(feats_0["azs"]) == 1
    assert len(feats_0["streetlamps"]) == 1

    report = build_oblast_sectors(
        [SectorId(0, 0), SectorId(1, 0)],
        cfg,
        corridor="ivanovo_shuya_2sector",
        osm_data=osm,
        free_bytes_override=50 * 1024**3,
    )
    assert report.real_gis is True
    assert report.failed_sectors == (), f"errors={report.errors}"
    assert report.max_seam_dz_m == 0.0
    assert report.osm_stats is not None
    assert report.osm_stats["buildings"] == 2
    assert report.osm_stats["azs"] == 1
    assert report.osm_stats["railways"] == 2  # clipped into both sectors!

    # Both sectors emit 16 ground tiles + OSM road ribbons + extruded building chunks.
    for slot in ("sector_x0000_y0000", "sector_x0001_y0000"):
        sdir = cfg.output_dir / slot
        assert len(list((sdir / "ground_tiles").glob("*.dae"))) == 16
        assert len(list((sdir / "road_ribbons").glob("*.dae"))) >= 1
        assert len(list((sdir / "buildings").glob("*.dae"))) >= 1
        azs = json.loads((sdir / "azs.json").read_text(encoding="utf-8"))
        assert "stations" in azs
        rw = json.loads((sdir / "railways.json").read_text(encoding="utf-8"))
        assert len(rw["segments"]) == 1

    # Navgraph shares exact seam connector node IDs for BOTH roads crossing x = 4096 m!
    nav_a = json.loads((cfg.output_dir / "sector_x0000_y0000" / "navgraph.json").read_text(encoding="utf-8"))
    nav_b = json.loads((cfg.output_dir / "sector_x0001_y0000" / "navgraph.json").read_text(encoding="utf-8"))
    shared = set(nav_a["nodes"]) & set(nav_b["nodes"])
    assert len(shared) == 2
    for nid in shared:
        assert nav_a["nodes"][nid]["pos"] == nav_b["nodes"][nid]["pos"]

    # Complete playable BeamNG level directory emitted with zero missing texture refs.
    lvl = report.level_dir
    assert lvl is not None and lvl.is_dir()
    for rel in (
        "theTerrain.ter",
        "theTerrain.terrain.json",
        "info.json",
        "mainLevel.lua",
        "main/items.level.json",
        "lua/ge/extensions/rusngStreamProto.lua",
        "art/shapes/stream_ground/main.materials.json",
        "art/shapes/buildings/main.materials.json",
        "streamCache/sector_alias_map.json",
    ):
        assert (lvl / rel).is_file(), f"missing level artifact {rel}"

    # Verify fallback building materials have zero missing texture references.
    b_mats = json.loads((lvl / "art" / "shapes" / "buildings" / "main.materials.json").read_text(encoding="utf-8"))
    assert "bld_fallback_wall" in b_mats
    assert "baseColorMap" not in b_mats["bld_fallback_wall"]["Stages"][0]


def test_cli_real_gis_flags_and_synthetic_override(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(
        [
            "--json",
            "build-oblast-sectors",
            "--corridor",
            "ivanovo_shuya_2sector",
            "--real-gis",
            "--dem",
            ".cache/dem",
            "--osm-cache",
            ".cache/osm",
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["selected_sectors"] == ["sector_x0000_y0000", "sector_x0001_y0000"]

    rc_syn = cli_main(
        [
            "--json",
            "build-oblast-sectors",
            "--corridor",
            "ivanovo_shuya_2sector",
            "--real-gis",
            "--synthetic",
            "--dry-run",
        ]
    )
    assert rc_syn == 0
    payload_syn = json.loads(capsys.readouterr().out)
    assert payload_syn["dry_run"] is True
    assert payload_syn["real_gis"] is False


def test_visual_upgrade_roof_materials_950_nits_ground_and_spawn(tmp_path: Path) -> None:
    """Verify 950-nit windows, dedicated roof PBR materials, matte ground/asphalt, and centered spawn."""
    from ivanovo2beam.osm.types import OsmData, OsmWay
    from ivanovo2beam.sectors.oblast import _setup_building_materials
    from ivanovo2beam.streaming.lua_streamer import LuaStreamerConfig, generate_lua_streamer

    # 1. Mock atlas directory containing strips + roof + plinth DDS placeholders.
    atlas_dir = tmp_path / "atlas_src"
    atlas_dir.mkdir()
    for fname in (
        "t_bld_atlas_strips_b.color.dds",
        "t_bld_atlas_strips_e.color.dds",
        "t_bld_atlas_strips_nm.normal.dds",
        "t_bld_atlas_strips_r.data.dds",
        "t_bld_roof_tar_b.color.dds",
        "t_bld_roof_slate_b.color.dds",
        "t_bld_roof_metal_b.color.dds",
        "t_bld_plinth_stone_b.color.dds",
    ):
        (atlas_dir / fname).write_bytes(b"DDS ")

    lvl_probe = tmp_path / "mat_probe"
    wall_mat, roof_mat, has_atlas = _setup_building_materials(lvl_probe, "rusng_probe", atlas_dir)
    assert has_atlas is True
    assert wall_mat == "bld_atlas_strips"
    assert roof_mat == "bld_roof_tar"
    assert roof_mat not in ("bld_atlas_strips", "bld_atlas_facade")

    bmats = json.loads((lvl_probe / "art" / "shapes" / "buildings" / "main.materials.json").read_text(encoding="utf-8"))
    assert bmats["bld_atlas_strips"]["Stages"][0]["emissiveIntensityNits"] == 950.0
    for rm in ("bld_roof_tar", "bld_roof_slate", "bld_roof_metal", "bld_plinth_stone"):
        assert rm in bmats
        assert "emissive" not in bmats[rm]["Stages"][0]

    # 2. Full OSM emit with real atlas verifies roof materials != window atlas, instanceColor, ground/road PNGs, qa_spawn.json.
    cfg = _fast_cfg(
        tmp_path,
        building_atlas_dir=atlas_dir,
        real_gis_level_id="rusng_oblast_vis_lvl",
        emit_level_dir=tmp_path / "levels" / "rusng_oblast_vis_lvl",
    )
    _, proj = make_oblast_grid(cfg)
    osm = OsmData(source="vis_test")
    pts = {
        1: (2200.0, 2048.0),
        2: (4096.0, 2048.0),
        3: (5800.0, 2048.0),
        10: (3000.0, 2100.0),
        11: (3040.0, 2100.0),
        12: (3040.0, 2120.0),
        13: (3020.0, 2120.0),
        14: (3020.0, 2135.0),
        15: (3000.0, 2135.0),
        20: (3200.0, 2100.0),
        21: (3212.0, 2100.0),
        22: (3212.0, 2110.0),
        23: (3200.0, 2110.0),
    }
    for nid, (wx, wy) in pts.items():
        osm.nodes[nid] = proj.world_to_geo(wx, wy)
    osm.ways = [
        OsmWay(id=100, nodes=(1, 2, 3), tags={"highway": "primary", "lanes": "2"}),
        OsmWay(id=200, nodes=(10, 11, 12, 13, 14, 15, 10), tags={"building": "apartments", "building:levels": "9"}),
        OsmWay(id=201, nodes=(20, 21, 22, 23, 20), tags={"building": "house"}),
    ]
    report = build_oblast_sectors(
        [SectorId(0, 0), SectorId(1, 0)],
        cfg,
        osm_data=osm,
        building_atlas_dir=atlas_dir,
        free_bytes_override=50 * 1024**3,
    )
    assert report.failed_sectors == (), f"errors={report.errors}"
    lvl = report.level_dir
    assert lvl is not None

    # Check emitted building chunk materials never put atlas on roofs & include night metadata.
    sec0_meta = json.loads((lvl / "streamCache" / "sector_0_0" / "sector_meta.json").read_text(encoding="utf-8"))
    bldg_mats_seen = {m for bc in sec0_meta["building_chunks"] for m in bc["materials"]}
    assert "bld_atlas_strips" in bldg_mats_seen
    assert "bld_roof_tar" in bldg_mats_seen
    assert "bld_roof_slate" in bldg_mats_seen
    assert "bld_plinth_stone" in bldg_mats_seen

    items_text = (
        lvl / "main" / "MissionGroup" / "level_objects" / "stream_buildings" / "items.level.json"
    ).read_text(encoding="utf-8")
    assert '"instanceColor":[0.0,0.0,0.0,1.0]' in items_text or '"instanceColor"' in items_text
    assert '"rusngNightTint"' in items_text

    # Check night_meta only lists wall material as emissive.
    night0 = json.loads((lvl / "streamCache" / "sector_0_0" / "night_meta.json").read_text(encoding="utf-8"))
    assert night0["emissive_materials"] == ["bld_atlas_strips"]

    # Check ground/road polished materials exist with matte roughness & gentle normal strength.
    sg_dir = lvl / "art" / "shapes" / "stream_ground"
    sg_mats = json.loads((sg_dir / "main.materials.json").read_text(encoding="utf-8"))
    assert sg_mats["Grass"]["Stages"][0]["normalMapStrength"] == 0.35
    assert sg_mats["Grass"]["Stages"][0]["roughnessFactor"] == 0.90
    assert (sg_dir / "t_oblast_grass_b.color.png").is_file()
    assert (sg_dir / "t_oblast_gravel_b.color.png").is_file()
    assert (sg_dir / "t_oblast_asphalt_2lane_b.color.png").is_file()

    # Check ground tiles contain only Grass (no coarse 51 m jagged gravel triangles).
    assert all(gt["materials"] == ["Grass"] for gt in sec0_meta["ground_tiles"])

    # Check qa_spawn.json centers spawn strictly on the primary road segment centerline (y == 2048.0).
    qa_spawn = json.loads((lvl / "streamCache" / "qa_spawn.json").read_text(encoding="utf-8"))
    assert qa_spawn["highway"] == "primary"
    assert qa_spawn["spawn"][1] == pytest.approx(2048.0, abs=0.01)
    assert qa_spawn["waypoint_xy"][1] == pytest.approx(2048.0, abs=0.01)

    # 3. Verify lua_streamer fixes for nil position crash, swap batching, and real-GIS navgraph seam check.
    lua = generate_lua_streamer(LuaStreamerConfig(level_id="rusng_oblast_vis_lvl"))
    assert "if data.building_chunks and #data.building_chunks > 0 then" in lua
    assert 'if type(p) ~= "table" or p[1] == nil or p[2] == nil or p[3] == nil then' not in lua  # inverted form used
    assert 'if type(p) == "table" and p[1] ~= nil and p[2] ~= nil and p[3] ~= nil then' in lua
    assert "if spawned > 0 then" in lua
    assert "navSeamStart" in lua
    assert "sectorsById" in lua
    assert "seamProbes" in lua
    assert "normalizedLinks" in lua
    assert "M.enqueueSectorSwap = enqueueSectorSwap" in lua
    assert "M.drainCommitQueueOne = drainCommitQueueOne" in lua
    assert "M.isCommitQueueEmpty = isCommitQueueEmpty" in lua
    assert "M.resetPerfMetrics = resetPerfMetrics" in lua
    assert "warmupCommitMaxMs" in lua
    assert "steadyWorstCommitMs" in lua


def test_full_parity_pitched_roofs_churches_forest_props_plates_nav_and_budget(tmp_path: Path) -> None:
    """Verify full visual parity, BeamNG convertToSingleSided navgraph contract, and stratified disk budget."""
    from ivanovo2beam.osm.types import OsmData, OsmWay
    from ivanovo2beam.sectors.oblast import (
        _build_osm_sector_navgraph,
        compute_stratified_oblast_budget,
        extract_sector_osm_features,
    )
    from ivanovo2beam.streaming.ground_tiles import parse_dae_mesh_world

    # 1. Navgraph inNode == lid contract for both bidirectional and oneway=True edges.
    nav = _build_osm_sector_navgraph(
        [
            {"points": [[100.0, 100.0], [200.0, 100.0]], "width_m": 8.0, "maxspeed_kph": 60.0, "oneway": False},
            {"points": [[200.0, 100.0], [200.0, 200.0]], "width_m": 6.0, "maxspeed_kph": 40.0, "oneway": True},
        ],
        0.0,
        0.0,
        4096.0,
        4096.0,
        elev_sampler=lambda x, y: np.full_like(x, 120.0, dtype=np.float64),
        base_z=80.0,
        max_height=160.0,
    )
    for nid, nd in nav.items():
        for lid, ld in nd["links"].items():
            assert ld["inNode"] == lid, f"BeamNG convertToSingleSided drops link {nid}.links[{lid}] when inNode={ld['inNode']}"
            assert ld["outNode"] == nid

    # Verify oneway edge (200,100 -> 200,200) is stored under destination node with inNode=source.
    from ivanovo2beam.sectors.oblast import _nav_node_id_for_xy

    n_src = _nav_node_id_for_xy(200.0, 100.0)
    n_dst = _nav_node_id_for_xy(200.0, 200.0)
    assert n_src in nav[n_dst]["links"]
    assert nav[n_dst]["links"][n_src]["oneWay"] is True
    assert n_dst not in nav[n_src]["links"]

    # 2. Full real-GIS feature emit: pitched house, 9-storey apartments w/ balconies, Orthodox church,
    #    mosque (must NOT get Orthodox domes!), OSM forest + tree, AZS fuel station, and streetlamp.
    atlas_dir = tmp_path / "atlas_full"
    atlas_dir.mkdir()
    for fname in (
        "t_bld_atlas_strips_b.color.dds",
        "t_bld_atlas_facade_b.color.dds",
        "t_bld_roof_tar_b.color.dds",
        "t_bld_roof_slate_b.color.dds",
        "t_bld_roof_metal_b.color.dds",
        "t_bld_plinth_stone_b.color.dds",
    ):
        (atlas_dir / fname).write_bytes(b"DDS ")

    cfg = _fast_cfg(
        tmp_path,
        building_atlas_dir=atlas_dir,
        real_gis_level_id="rusng_oblast_full_lvl",
        emit_level_dir=tmp_path / "levels" / "rusng_oblast_full_lvl",
    )
    grid, proj = make_oblast_grid(cfg)
    osm = OsmData(source="full_parity_test")
    pts = {
        1: (2200.0, 2048.0),
        2: (4096.0, 2048.0),
        3: (5800.0, 2048.0),
        # 9-storey apartment (balconies + flat cornice/parapet)
        10: (2500.0, 2100.0), 11: (2550.0, 2100.0), 12: (2550.0, 2116.0), 13: (2500.0, 2116.0),
        # Private house (pitched gable/hip roof)
        20: (2650.0, 2100.0), 21: (2662.0, 2100.0), 22: (2662.0, 2109.0), 23: (2650.0, 2109.0),
        # Russian Orthodox cathedral (must get dome/drum/cross!)
        30: (2800.0, 2100.0), 31: (2818.0, 2100.0), 32: (2818.0, 2118.0), 33: (2800.0, 2118.0),
        # Mosque (must NOT get Orthodox domes!)
        40: (2950.0, 2100.0), 41: (2968.0, 2100.0), 42: (2968.0, 2118.0), 43: (2950.0, 2118.0),
        # OSM forest polygon (landuse=forest)
        50: (3200.0, 2300.0), 51: (3350.0, 2300.0), 52: (3350.0, 2450.0), 53: (3200.0, 2450.0),
        # Explicit natural=tree + AZS + streetlamp
        60: (3100.0, 2090.0),
        61: (3050.0, 2075.0),
        62: (3020.0, 2058.0),
    }
    for nid, (wx, wy) in pts.items():
        osm.nodes[nid] = proj.world_to_geo(wx, wy)
    osm.node_tags[60] = {"natural": "tree", "leaf_type": "broadleaved"}
    osm.node_tags[61] = {"amenity": "fuel", "name": "AZS Test"}
    osm.node_tags[62] = {"highway": "street_lamp"}
    osm.ways = [
        OsmWay(id=100, nodes=(1, 2, 3), tags={"highway": "primary", "lanes": "2"}),
        OsmWay(id=200, nodes=(10, 11, 12, 13, 10), tags={"building": "apartments", "building:levels": "9"}),
        OsmWay(id=201, nodes=(20, 21, 22, 23, 20), tags={"building": "house"}),
        OsmWay(
            id=202,
            nodes=(30, 31, 32, 33, 30),
            tags={
                "amenity": "place_of_worship",
                "building": "church",
                "religion": "christian",
                "denomination": "russian_orthodox",
                "height": "14",
            },
        ),
        OsmWay(
            id=203,
            nodes=(40, 41, 42, 43, 40),
            tags={
                "amenity": "place_of_worship",
                "building": "mosque",
                "religion": "muslim",
                "height": "12",
            },
        ),
        OsmWay(id=300, nodes=(50, 51, 52, 53, 50), tags={"landuse": "forest", "leaf_type": "mixed"}),
    ]

    b0 = grid.bounds_of(SectorId(0, 0))
    feats0 = extract_sector_osm_features(osm, proj, b0.as_tuple(), max_buildings=50)
    assert len(feats0["forests"]) == 1
    assert len(feats0["trees"]) == 1

    report = build_oblast_sectors(
        [SectorId(0, 0), SectorId(1, 0)],
        cfg,
        osm_data=osm,
        building_atlas_dir=atlas_dir,
        free_bytes_override=50 * 1024**3,
    )
    assert report.failed_sectors == (), f"errors={report.errors}"
    lvl = report.level_dir
    assert lvl is not None

    sec0_meta = json.loads((lvl / "streamCache" / "sector_0_0" / "sector_meta.json").read_text(encoding="utf-8"))
    bldg_mats = {m for bc in sec0_meta["building_chunks"] for m in bc["materials"]}
    # Orthodox church dome material present!
    assert any(m.startswith("bld_dome_") for m in bldg_mats)
    # Check mosque alone produces NO dome materials.
    from ivanovo2beam.sectors.oblast import _emit_sector_building_chunks

    mosque_only = [b for b in feats0["buildings"] if b.osm_id == 203]
    mosque_chunks, _ = _emit_sector_building_chunks(
        slot="mosque_chk",
        sector_dir=tmp_path / "mosque_out",
        cache_root=tmp_path,
        bounds=b0.as_tuple(),
        base_z=cfg.base_z,
        buildings=mosque_only,
        elevation_sampler=lambda x, y: np.full_like(x, 120.0, dtype=np.float64),
        wall_material="bld_atlas_strips",
        roof_material="bld_roof_tar",
    )
    mosque_mats = {m for c in mosque_chunks for m in c["materials"]}
    assert not any(m.startswith("bld_dome_") for m in mosque_mats)

    # Check pitched house peak Z rises > 1.0 m above its eave wall top!
    house_only = [b for b in feats0["buildings"] if b.osm_id == 201]
    house_chunks, _ = _emit_sector_building_chunks(
        slot="house_chk",
        sector_dir=tmp_path / "house_out",
        cache_root=tmp_path,
        bounds=b0.as_tuple(),
        base_z=cfg.base_z,
        buildings=house_only,
        elevation_sampler=lambda x, y: np.full_like(x, 120.0, dtype=np.float64),
        wall_material="bld_atlas_strips",
        roof_material="bld_roof_tar",
    )
    h_pts, _, _ = parse_dae_mesh_world(tmp_path / house_chunks[0]["path"], house_chunks[0]["origin"])
    house_wall_top = 120.0 - 0.5 + float(house_only[0].height_m)
    assert float(np.max(h_pts[:, 2])) > house_wall_top + 1.0

    # Check forest pivots + BeamNG .forest4.json + managedItemData.json emitted.
    pivots0 = json.loads((lvl / "streamCache" / "sector_0_0" / "forest_pivots.json").read_text(encoding="utf-8"))
    assert len(pivots0["pivots"]) >= 2
    assert list((lvl / "forest").glob("*.forest4.json"))
    assert (lvl / "art" / "forest" / "managedItemData.json").is_file()
    assert (lvl / "art" / "forest" / "main.materials.json").is_file()

    # Check AZS canopy + streetlamps props chunk emitted.
    assert len(sec0_meta.get("prop_chunks", [])) == 1
    pmats = set(sec0_meta["prop_chunks"][0]["materials"])
    assert {"bld_azs_canopy", "bld_azs_accent", "bld_lamp_pole", "bld_lamp_glow"} <= pmats

    # Check region-37 license plate templates emitted in both rusng_37/ and <level_id>/.
    p_rus = lvl / "vehicles" / "common" / "licenseplates" / "rusng_37" / "licensePlate-default.sktemplate.json"
    p_lvl = lvl / "vehicles" / "common" / "licenseplates" / "rusng_oblast_full_lvl" / "licensePlate-default.sktemplate.json"
    assert p_rus.is_file() and p_lvl.is_file()
    assert json.loads(p_rus.read_text(encoding="utf-8"))["name"].startswith("Russia 37")

    # 3. Stratified Oblast disk budget math (3% urban + 12% suburban + 85% rural vs raw linear).
    mib = 1024 * 1024
    budget = compute_stratified_oblast_budget(
        [
            {"slot": "sector_x0000_y0000", "total_bytes": int(60 * mib)},
            {"slot": "sector_x0001_y0000", "total_bytes": int(10 * mib)},
            {"slot": "sector_x0003_y0000", "total_bytes": int(2 * mib)},
        ],
        full_oblast_sector_count=3055,
        free_gib=60.0,
        min_free_gib=10.0,
    )
    assert budget["complete_tiers"] is True
    # Weighted avg = 0.03*60 + 0.12*10 + 0.85*2 = 1.8 + 1.2 + 1.7 = 4.7 MiB/sector
    assert budget["stratified_avg_sector_mib"] == pytest.approx(4.7, abs=0.01)
    assert budget["stratified_projected_gib"] == pytest.approx(4.7 * 3055 / 1024.0, abs=0.05)
    assert budget["raw_linear_projected_gib"] > budget["stratified_projected_gib"] * 4.0
    assert budget["fits_drive_stratified"] is True


def _write_mock_geotiff(
    path: Path,
    west: float,
    south: float,
    east: float,
    north: float,
    elev_fn: object,
    *,
    width: int = 40,
    height: int = 40,
    sidecar_source: str | None = None,
) -> None:
    from ivanovo2beam.terrain._geotiff import FallbackAffine, FallbackGeoCRS, open_geotiff

    xs = np.linspace(west, east, width, dtype=np.float64)
    ys = np.linspace(north, south, height, dtype=np.float64)
    lon_g, lat_g = np.meshgrid(xs, ys)
    elev = np.asarray(elev_fn(lon_g, lat_g), dtype=np.float32)  # type: ignore[operator]
    step_x = (east - west) / width
    step_y = (north - south) / height
    transform = FallbackAffine.translation(west, north) @ FallbackAffine.scale(step_x, -step_y)
    with open_geotiff(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=FallbackGeoCRS.from_epsg(4326),
        transform=transform,
    ) as ds:
        ds.write(elev, 1)
    if sidecar_source is not None:
        sidecar = {
            "source": sidecar_source,
            "bbox": {"west": west, "south": south, "east": east, "north": north},
            "elevation_min_m": float(np.min(elev)),
            "elevation_max_m": float(np.max(elev)),
            "elevation_mean_m": float(np.mean(elev)),
            "bytes": int(path.stat().st_size),
            "sha256": "mock",
        }
        path.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")


def test_composite_dem_elevation_sampler_priority_blend_and_seam_identity(tmp_path: Path) -> None:
    """CompositeDemElevationSampler seamlessly combines multiple DEMs with max_dz == 0.0."""
    from ivanovo2beam.gis.projection import BBox
    from ivanovo2beam.sectors.oblast import CompositeDemElevationSampler, make_dem_elevation_sampler

    cfg = _fast_cfg(tmp_path)
    grid, proj = make_oblast_grid(cfg)
    dem_dir = tmp_path / "dem_cache"
    dem_dir.mkdir()

    # Broad raster (higher priority: copernicus_glo30 + larger area) covering west/center.
    tif_a = dem_dir / "a_broad.tif"
    _write_mock_geotiff(
        tif_a,
        40.95,
        56.98,
        41.10,
        57.06,
        lambda lon, lat: np.full_like(lon, 130.0),
        sidecar_source="copernicus_glo30",
    )
    # Smaller overlapping eastern raster WITHOUT a sidecar (fallback priority, 110 m).
    tif_b = dem_dir / "b_east.tif"
    _write_mock_geotiff(
        tif_b,
        41.06,
        56.98,
        41.22,
        57.06,
        lambda lon, lat: np.full_like(lon, 110.0),
        sidecar_source=None,
    )

    union_bbox = BBox(west=40.96, south=56.99, east=41.20, north=57.05)

    # 1. make_dem_elevation_sampler on directory returns CompositeDemElevationSampler using both files.
    with make_dem_elevation_sampler(dem_dir, proj, target_bbox=union_bbox, blend_margin_deg=0.0) as comp_strict:
        assert isinstance(comp_strict, CompositeDemElevationSampler)
        assert len(comp_strict.source_paths) == 2
        assert comp_strict.source_path == tif_a  # broad copernicus_glo30 takes priority
        assert comp_strict.coverage_fraction(union_bbox) == pytest.approx(1.0)

        # In overlap interior (lon=41.08), strict priority returns A (130.0).
        wx_ov, wy_ov = proj.geo_to_world(41.08, 57.02)
        assert float(comp_strict(wx_ov, wy_ov)) == pytest.approx(130.0, abs=1e-4)
        # Strictly in B-only region (lon=41.18), returns B (110.0).
        wx_b, wy_b = proj.geo_to_world(41.18, 57.02)
        assert float(comp_strict(wx_b, wy_b)) == pytest.approx(110.0, abs=1e-4)

        # Exact seam identity across sector_x0000_y0000 | sector_x0001_y0000 boundary.
        b0 = grid.bounds_of(SectorId(0, 0))
        b1 = grid.bounds_of(SectorId(1, 0))
        seam_y = np.linspace(b0.y0, b0.y1, 41, dtype=np.float64)
        z_east = comp_strict(np.full_like(seam_y, b0.x1), seam_y)
        z_west = comp_strict(np.full_like(seam_y, b1.x0), seam_y)
        assert float(np.max(np.abs(z_east - z_west))) == 0.0

    # 2. With blend_margin_deg > 0, thin overlap border blends smoothly between 110 and 130 m.
    with CompositeDemElevationSampler([tif_a, tif_b], proj, blend_margin_deg=0.01) as comp_blend:
        wx_mid, wy_mid = proj.geo_to_world(41.095, 57.02)
        val_mid = float(comp_blend(wx_mid, wy_mid))
        assert 110.5 < val_mid < 129.5
        # Deep interior of A stays verbatim 130.0.
        wx_in, wy_in = proj.geo_to_world(41.00, 57.02)
        assert float(comp_blend(wx_in, wy_in)) == pytest.approx(130.0, abs=1e-4)


def test_ensure_corridor_dem_cache_hit_and_miss_offline(tmp_path: Path) -> None:
    """ensure_corridor_dem avoids fetcher on cache hit and invokes injected fetcher on miss."""
    from ivanovo2beam.gis.projection import BBox
    from ivanovo2beam.sectors.oblast import ensure_corridor_dem

    dem_dir = tmp_path / "dem_cache"
    dem_dir.mkdir()
    cached_tif = dem_dir / "existing.tif"
    _write_mock_geotiff(
        cached_tif,
        40.80,
        56.70,
        41.50,
        57.10,
        lambda lon, lat: np.full_like(lon, 125.0),
        sidecar_source="copernicus_glo30",
    )

    calls: list[dict[str, object]] = []

    def _fake_fetcher(bbox: BBox, cache_dir: Path, **kwargs: object) -> Path:
        calls.append({"bbox": bbox, "cache_dir": cache_dir, **kwargs})
        out = cache_dir / "fetched_mock.tif"
        out.write_bytes(b"MOCK")
        return out

    # Hit: completely covered -> zero fetcher calls!
    hit_path = ensure_corridor_dem(
        BBox(west=40.95, south=56.85, east=41.35, north=57.05),
        dem_dir,
        fetcher=_fake_fetcher,
    )
    assert hit_path == cached_tif
    assert calls == []

    # Miss: extends east of cache -> invokes fetcher once with copernicus_glo30!
    miss_path = ensure_corridor_dem(
        BBox(west=40.95, south=56.85, east=42.20, north=57.45),
        dem_dir,
        fetcher=_fake_fetcher,
    )
    assert miss_path == dem_dir / "fetched_mock.tif"
    assert len(calls) == 1
    assert calls[0]["source"] == "copernicus_glo30"


def test_derive_roadside_streetlamps_spacing_and_building_proximity() -> None:
    """Procedural streetlamps follow ~50 m spacing along urban roads near buildings only."""
    from types import SimpleNamespace

    from ivanovo2beam.sectors.oblast import derive_roadside_streetlamps

    bounds = (0.0, 0.0, 4096.0, 4096.0)
    roads = [
        # 500 m primary road passing near buildings around x=100..400
        {
            "id": "r_primary",
            "osm_id": 1,
            "highway": "primary",
            "width_m": 9.0,
            "points": [[100.0, 500.0], [600.0, 500.0]],
        },
        # 400 m residential road far from buildings -> must NOT spawn lamps!
        {
            "id": "r_rural",
            "osm_id": 2,
            "highway": "residential",
            "width_m": 5.5,
            "points": [[100.0, 2500.0], [500.0, 2500.0]],
        },
        # Service alley right next to buildings -> excluded highway class!
        {
            "id": "r_service",
            "osm_id": 3,
            "highway": "service",
            "width_m": 4.0,
            "points": [[100.0, 530.0], [400.0, 530.0]],
        },
    ]
    buildings = [SimpleNamespace(centroid=(x, 520.0)) for x in range(120, 460, 40)]
    existing_osm = [{"id": "osm_lamp_1", "pos_xy": [125.0, 506.3], "source": "osm"}]

    lamps = derive_roadside_streetlamps(roads, buildings, bounds, existing_osm, spacing_m=50.0)
    assert len(lamps) >= 6
    assert any(lp["source"] == "osm" for lp in lamps)
    proc = [lp for lp in lamps if lp["source"] == "procedural"]
    assert len(proc) >= 5
    # Every procedural lamp is along y~500 (near buildings), never y~2500 or y~530.
    assert all(485.0 <= lp["pos_xy"][1] <= 515.0 for lp in proc)
    # Alternating left/right sides with valid inward unit arm_xy vectors.
    y_sides = {lp["pos_xy"][1] > 500.0 for lp in proc}
    assert y_sides == {True, False}
    for lp in proc:
        ax, ay = lp["arm_xy"]
        assert (ax * ax + ay * ay) == pytest.approx(1.0, abs=1e-3)


def test_multi_corridor_selection_dedup_and_cli_flags(capsys: pytest.CaptureFixture[str]) -> None:
    """select_corridors_sectors unions and deduplicates priority corridors; CLI accepts --corridors & --fetch-dem."""
    from ivanovo2beam.sectors.oblast import select_corridors_sectors

    cfg, presets = load_oblast_config(OBLAST_YAML)
    grid, proj = make_oblast_grid(cfg)
    corridor_names = [
        "ivanovo_shuya",
        "ivanovo_teikovo",
        "ivanovo_plyos",
        "ivanovo_kineshma_yuryevets",
    ]
    individual_sum = sum(len(select_corridor_sectors(n, grid, proj, presets)) for n in corridor_names)
    combined = select_corridors_sectors(corridor_names, grid, proj, presets)
    assert len(combined) == len(set(combined))
    assert combined == sorted(combined)
    assert len(combined) < individual_sum  # overlap at Ivanovo origin deduplicated
    assert len(combined) >= 80
    assert combined == select_corridors_sectors(",".join(corridor_names), grid, proj, presets)

    rc = cli_main(
        [
            "--json",
            "build-oblast-sectors",
            "--corridors",
            ",".join(corridor_names),
            "--fetch-dem",
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["selected_count"] == len(combined)
    assert payload["corridor"] == ",".join(corridor_names)


def test_multi_sector_corridor_level_directory_and_lua_streamer(tmp_path: Path) -> None:
    """Multi-sector build (>2 sectors) writes sector_manifest.json, alias map, and activeRadius=1 Lua streamer."""
    cfg = _fast_cfg(
        tmp_path,
        real_gis_level_id="rusng_oblast_corridors_test",
        emit_level_dir=tmp_path / "levels" / "rusng_oblast_corridors_test",
    )
    sectors = [SectorId(0, 0), SectorId(1, 0), SectorId(2, 0), SectorId(3, 0)]
    report = build_oblast_sectors(
        sectors,
        cfg,
        corridor="multi_test_4",
        emit_level_dir=cfg.emit_level_dir,
        free_bytes_override=50 * 1024**3,
    )
    assert report.failed_sectors == ()
    assert len(report.built_sectors) == 4
    assert report.level_dir is not None

    lvl = report.level_dir
    sc = lvl / "streamCache"
    manifest = json.loads((sc / "sector_manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "multi_sector"
    assert manifest["active_radius"] == 1
    assert manifest["sector_count"] == 4
    assert manifest["origin_sector"] == "sector_x0000_y0000"
    for sid in sectors:
        assert str(sid) in manifest["sectors"]
        assert (sc / str(sid) / "sector_meta.json").is_file()

    alias_map = json.loads((sc / "sector_alias_map.json").read_text(encoding="utf-8"))
    assert set(alias_map) == {str(s) for s in sectors}

    lua_text = (lvl / "lua" / "ge" / "extensions" / "rusngStreamProto.lua").read_text(encoding="utf-8")
    assert "activeRadius = 1" in lua_text
    assert "autoStream = true" in lua_text
    assert "syncActiveWindow" in lua_text
    assert "applyOriginShift" in lua_text
    assert "setClusterPosRelRot" in lua_text

    # Initial 3x3 window around (0,0) mounts sectors (0,0) and (1,0), NOT (2,0) or (3,0).
    items_text = (
        lvl / "main" / "MissionGroup" / "level_objects" / "stream_ground" / "items.level.json"
    ).read_text(encoding="utf-8")
    assert "rusngGround_sector_x0000_y0000_" in items_text
    assert "rusngGround_sector_x0001_y0000_" in items_text
    assert "rusngGround_sector_x0002_y0000_" not in items_text
    assert "rusngGround_sector_x0003_y0000_" not in items_text


def test_deploy_license_plates_copies_rusng37_and_level_folder(tmp_path: Path) -> None:
    """deploy_license_plates copies both rusng_37/ and <level_id>/ templates into BeamNG UserDir."""
    import sys

    scripts_dir = REPO_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from qa_oblast_2sector_real_gis import _deploy_level, deploy_license_plates

    level_id = "rusng_oblast_plate_test"
    level_dir = tmp_path / "built" / level_id
    user_dir = tmp_path / "userdir"

    for folder in ("rusng_37", level_id):
        src = level_dir / "vehicles" / "common" / "licenseplates" / folder
        src.mkdir(parents=True)
        (src / "licensePlate-default.sktemplate.json").write_text(
            json.dumps({"name": f"Russia 37 ({folder})"}), encoding="utf-8"
        )
    (level_dir / "lua" / "ge" / "extensions").mkdir(parents=True)
    (level_dir / "lua" / "ge" / "extensions" / "rusngStreamProto.lua").write_text("return {}", encoding="utf-8")
    (level_dir / "info.json").write_text("{}", encoding="utf-8")

    copied = deploy_license_plates(level_dir, user_dir, level_id)
    assert len(copied) == 2
    for folder in ("rusng_37", level_id):
        dst_fp = user_dir / "vehicles" / "common" / "licenseplates" / folder / "licensePlate-default.sktemplate.json"
        assert dst_fp.is_file()

    # Also verify _deploy_level invokes deploy_license_plates cleanly.
    user_dir_2 = tmp_path / "userdir2"
    _deploy_level(level_dir, user_dir_2, level_id)
    assert (user_dir_2 / "levels" / level_id / "info.json").is_file()
    assert (user_dir_2 / "lua" / "ge" / "extensions" / "rusngStreamProto.lua").is_file()
    assert (
        user_dir_2 / "vehicles" / "common" / "licenseplates" / "rusng_37" / "licensePlate-default.sktemplate.json"
    ).is_file()
    assert (
        user_dir_2 / "vehicles" / "common" / "licenseplates" / level_id / "licensePlate-default.sktemplate.json"
    ).is_file()


def test_multi_sector_lua_streamer_navgraph_normalization_and_rebase_refresh() -> None:
    """Multi-sector Lua streamer normalizes BeamNG 0.41 navgraph links and refreshes on origin shift."""
    from ivanovo2beam.sectors.oblast import _generate_multi_sector_lua_streamer

    lua_text = _generate_multi_sector_lua_streamer(
        level_id="rusng_oblast_nav_test",
        sector_size_m=2000.0,
        grid_size=256,
        base_z=100.0,
        max_height=120.0,
        rebase_threshold_m=8000.0,
        snap_grid_m=4.0,
        origin_sector="sector_x0000_y0000",
        active_radius=1,
        night_extension_stem="rusngOblastNavTestNight",
    )

    for token in (
        "ld.inPos = inNd.pos",
        "ld.outPos = outNd.pos",
        "ld.inRadius =",
        "ld.outRadius =",
        "ld.inNode = inId",
        "normalizedLinks[outId][inId] = ld",
        "mapmgr.setMap(%d)",
        "navSeamConnected",
        "navProbeCount",
        "state.activeNavSectors = keys",
        "useInstanceRenderData",
        "rusngNightRole",
        "rusngOblastNavTestNight",
    ):
        assert token in lua_text, f"missing expected token {token!r} in multi-sector Lua streamer"

    # applyOriginShift must refresh navgraph for activeNavSectors after reloadStaticCollision.
    rebase_idx = lua_text.index("local function applyOriginShift(")
    on_update_idx = lua_text.index("local function onUpdate(", rebase_idx)
    rebase_body = lua_text[rebase_idx:on_update_idx]
    assert "be:reloadStaticCollision()" in rebase_body
    assert "updateNavgraphWindow(state.activeNavSectors)" in rebase_body
    assert rebase_body.index("updateNavgraphWindow(state.activeNavSectors)") > rebase_body.index(
        "be:reloadStaticCollision()"
    )


def test_build_oblast_derives_level_id_and_emits_night_lighting(tmp_path: Path) -> None:
    """build_oblast_sectors derives level_id from emit_level_dir.name and wires rusngNight cleanly."""
    from ivanovo2beam.beamng.night_lighting import NightLightingSpec
    from ivanovo2beam.sectors.oblast import OBLAST_WINDOW_EMISSIVE_NITS

    assert OBLAST_WINDOW_EMISSIVE_NITS == 950.0

    # Intentionally leave real_gis_level_id at default to verify derivation from emit_level_dir.name.
    derived_id = "rusng_oblast_corridor_v2"
    emit_dir = tmp_path / "levels" / derived_id
    cfg = _fast_cfg(tmp_path)
    sectors = [SectorId(0, 0), SectorId(1, 0), SectorId(2, 0)]

    report = build_oblast_sectors(
        sectors,
        cfg,
        corridor="corridor_v2_test",
        emit_level_dir=emit_dir,
        free_bytes_override=50 * 1024**3,
    )
    assert report.failed_sectors == ()
    assert report.level_dir == emit_dir

    info = json.loads((emit_dir / "info.json").read_text(encoding="utf-8"))
    assert derived_id in json.dumps(info)
    ter_desc = json.loads((emit_dir / "theTerrain.terrain.json").read_text(encoding="utf-8"))
    assert ter_desc["datafile"] == f"/levels/{derived_id}/theTerrain.ter"

    manifest = json.loads((emit_dir / "streamCache" / "sector_manifest.json").read_text(encoding="utf-8"))
    assert manifest["level_id"] == derived_id

    # Night lighting config & camelCase extension must be emitted.
    expected_ext = NightLightingSpec(level_id=derived_id).extension_stem
    assert "_" not in expected_ext
    assert (emit_dir / "night_lighting.json").is_file()
    night_cfg = json.loads((emit_dir / "night_lighting.json").read_text(encoding="utf-8"))
    assert night_cfg["level_id"] == derived_id
    assert night_cfg["extension_stem"] == expected_ext
    assert (emit_dir / "lua" / "ge" / "extensions" / f"{expected_ext}.lua").is_file()

    # mainLevel.lua must load BOTH rusngStreamProto and the camelCase night extension.
    main_lua = (emit_dir / "mainLevel.lua").read_text(encoding="utf-8")
    assert "extensions.load('rusngStreamProto')" in main_lua
    assert f"extensions.load('{expected_ext}')" in main_lua
    assert "onClientEndMission" in main_lua

    # Verify static rusngBldg_* chunks in stream_buildings carry native night fields.
    bldg_items_fp = emit_dir / "main" / "MissionGroup" / "level_objects" / "stream_buildings" / "items.level.json"
    if bldg_items_fp.is_file():
        bldg_lines = [json.loads(line) for line in bldg_items_fp.read_text(encoding="utf-8").splitlines() if line.strip()]
        bldg_objs = [o for o in bldg_lines if str(o.get("name", "")).startswith("rusngBldg_")]
        for obj in bldg_objs:
            assert obj.get("useInstanceRenderData") is True
            assert obj.get("instanceColor") == [0.0, 0.0, 0.0, 1.0]
            assert obj.get("rusngNightRole") == "residential"
            assert obj.get("rusngNightTint") == "1.0000 0.9000 0.7200"
            assert "rusngNightGroup" in obj


def test_derive_roadside_streetlamps_rejects_intersecting_road_clip() -> None:
    """derive_roadside_streetlamps offsets to half_w + 2.5 and rejects poles clipping crossing roads."""
    from ivanovo2beam.sectors.oblast import derive_roadside_streetlamps

    # Horizontal primary road at y=100 (width 10m -> half_w=5.0, offset=7.5 -> lamps at y=107.5 / y=92.5).
    # Vertical secondary crossing road at x=25 (width 8m -> half_w=4.0, clearance pad=5.8 -> x in [19.2, 30.8]).
    roads = [
        {
            "id": "r_ew",
            "osm_id": 1,
            "highway": "primary",
            "width_m": 10.0,
            "points": [[0.0, 100.0], [160.0, 100.0]],
        },
        {
            "id": "r_ns",
            "osm_id": 2,
            "highway": "secondary",
            "width_m": 8.0,
            "points": [[25.0, 0.0], [25.0, 200.0]],
        },
    ]
    buildings = [{"center_xy": [25.0, 120.0]}, {"center_xy": [100.0, 120.0]}]
    lamps = derive_roadside_streetlamps(
        roads,
        buildings,
        (0.0, 0.0, 200.0, 200.0),
        spacing_m=50.0,
        building_proximity_m=120.0,
    )
    assert len(lamps) >= 1
    for lp in lamps:
        lx, ly = float(lp["pos_xy"][0]), float(lp["pos_xy"][1])
        # Never inside crossing vertical road clearance band.
        assert abs(lx - 25.0) >= (4.0 + 1.8) - 1e-3, f"lamp {lp} clips vertical road"
        # Never inside horizontal road clearance band.
        assert abs(ly - 100.0) >= (5.0 + 1.8) - 1e-3, f"lamp {lp} clips horizontal road"
