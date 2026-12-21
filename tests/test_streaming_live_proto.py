"""Offline unit tests for the RusNG 2-sector seamless streaming live prototype."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from ivanovo2beam.beamng.ter import read_ter
from ivanovo2beam.streaming.ground_tiles import (
    ANCHOR_TERRAIN_SIZE,
    ANCHOR_Z_OFFSET_M,
    MAT_GRASS,
    MAT_GRAVEL,
    MAT_ROAD_ASPHALT,
    ROAD_RIBBON_Z_OFFSET_M,
    STREAM_BUILDING_DAE_REL,
    STREAM_GROUND_MATERIALS_REL,
    has_valid_detail_hierarchy,
    parse_dae_mesh_world,
    verify_ground_and_road_parity,
)
from ivanovo2beam.streaming.lua_streamer import (
    LUA_EXTENSION_FILENAME,
    REQUIRED_PROBE_KEYS,
    LuaStreamerConfig,
    generate_lua_streamer,
)
from ivanovo2beam.streaming.sector_pack import (
    SectorPackConfig,
    build_proto_level,
    pack_two_sectors,
    validate_sector_cache,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
QA_SCRIPT = REPO_ROOT / "scripts" / "qa_stream_2sector_proto.py"


class TestSectorPackAndIntegrity:
    @pytest.mark.parametrize("size_m", [2_000.0, 4_000.0])
    def test_two_sector_pack_has_exact_zero_seam_delta(self, tmp_path: Path, size_m: float) -> None:
        cfg = SectorPackConfig(size_m=size_m, grid_size=128)
        cache_dir = tmp_path / f"cache_{int(size_m)}"
        res = pack_two_sectors(cache_dir, cfg)

        assert res.slots == ("sector_0_0", "sector_1_0")
        assert res.seam.ok is True
        assert res.seam.max_dz_m == 0.0
        assert res.seam.max_du16 == 0
        assert res.seam.layer_mismatches == 0
        assert res.seam.road_endpoint_gap_m == pytest.approx(0.0, abs=1e-6)
        assert res.seam.nav_connected is True
        assert res.seam.nav_seam_node_id is not None

        assert res.manifest_path.is_file()
        assert res.sector_manifest_path.is_file()
        manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
        assert manifest["size_m"] == size_m
        assert manifest["seam_parity"]["max_dz_m"] == 0.0
        assert len(manifest["files"]) >= 16

        report = validate_sector_cache(cache_dir)
        assert report.ok is True
        assert report.missing_files == ()
        assert report.mismatched_files == ()
        assert report.errors == ()

        # Verify ground sub-tile & road ribbon parity + 68a510b hierarchy.
        assert report.ground_parity is not None
        assert report.ground_parity.ok is True
        assert report.ground_parity.ground_tile_count == 32  # 4x4 * 2 sectors
        assert report.ground_parity.road_ribbon_count == 8   # 4 * 2 sectors
        assert report.ground_parity.max_internal_dz_m == 0.0
        assert report.ground_parity.max_seam_dz_m == 0.0
        assert report.ground_parity.max_internal_normal_err <= 1e-5
        assert report.ground_parity.max_seam_normal_err <= 1e-5
        assert report.ground_parity.max_road_seam_gap_m <= 1e-4
        assert report.ground_parity.invalid_detail_hierarchies == ()

        # Verify both .ter files decode cleanly as BeamNG v9 terrains.
        ter_a = read_ter(cache_dir / "sector_0_0" / "terrain.ter")
        ter_b = read_ter(cache_dir / "sector_1_0" / "terrain.ter")
        assert ter_a.version == 9
        assert ter_b.version == 9
        assert ter_a.size == 128
        assert ter_b.size == 128
        assert int((ter_a.heights[:, -1] != ter_b.heights[:, 0]).sum()) == 0
        assert int((ter_a.layers[:, -1] != ter_b.layers[:, 0]).sum()) == 0

    def test_sha256_manifest_is_deterministic(self, tmp_path: Path) -> None:
        cfg = SectorPackConfig(size_m=4_000.0, grid_size=128)
        r1 = pack_two_sectors(tmp_path / "run1", cfg)
        r2 = pack_two_sectors(tmp_path / "run2", cfg)
        assert r1.manifest_path.read_text(encoding="utf-8") == r2.manifest_path.read_text(encoding="utf-8")
        assert r1.sector_manifest_path.read_text(encoding="utf-8") == r2.sector_manifest_path.read_text(encoding="utf-8")

    def test_sha256_validator_detects_tamper_and_missing_file(self, tmp_path: Path) -> None:
        cfg = SectorPackConfig(size_m=4_000.0, grid_size=128)
        cache_dir = tmp_path / "cache"
        pack_two_sectors(cache_dir, cfg)
        assert validate_sector_cache(cache_dir).ok is True

        # Flip 1 byte in sector_1_0/terrain.ter -> mismatch detected.
        ter_path = cache_dir / "sector_1_0" / "terrain.ter"
        raw = bytearray(ter_path.read_bytes())
        raw[-1] ^= 0x01
        ter_path.write_bytes(bytes(raw))
        tampered = validate_sector_cache(cache_dir)
        assert tampered.ok is False
        assert "sector_1_0/terrain.ter" in tampered.mismatched_files

        # Remove navgraph.json -> missing file detected.
        nav_path = cache_dir / "sector_0_0" / "navgraph.json"
        nav_path.unlink()
        missing = validate_sector_cache(cache_dir)
        assert missing.ok is False
        assert "sector_0_0/navgraph.json" in missing.missing_files

    def test_build_proto_level_emits_valid_beamng_layout(self, tmp_path: Path) -> None:
        cfg = SectorPackConfig(size_m=4_000.0, grid_size=128)
        lua_src = generate_lua_streamer(LuaStreamerConfig(level_id="rusng_stream_proto", sector_size_m=4_000.0, grid_size=128))
        level_dir = tmp_path / "rusng_stream_proto"
        info = build_proto_level(level_dir, lua_extension_source=lua_src, pack_config=cfg)

        assert info["seam_parity"]["max_dz_m"] == 0.0
        assert (level_dir / "info.json").is_file()
        assert (level_dir / "theTerrain.ter").is_file()
        assert (level_dir / "theTerrain.terrain.json").is_file()
        assert (level_dir / "art" / "terrains" / "main.materials.json").is_file()
        assert (level_dir / "art" / "road" / "main.materials.json").is_file()
        assert (level_dir / "streamCache" / "manifest.json").is_file()
        assert (level_dir / "lua" / "ge" / "extensions" / LUA_EXTENSION_FILENAME).is_file()
        assert validate_sector_cache(level_dir / "streamCache").ok is True

        # Ensure exactly one tiny buried 256x256 anchor TerrainBlock in the prototype SceneTree.
        tb_objs = []
        ts_objs = []
        for p in (level_dir / "main").rglob("items.level.json"):
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("class") == "TerrainBlock":
                    tb_objs.append(obj)
                elif obj.get("class") == "TSStatic":
                    ts_objs.append(obj)
        assert len(tb_objs) == 1
        assert tb_objs[0]["position"][2] == pytest.approx(cfg.base_z + ANCHOR_Z_OFFSET_M)
        anchor_ter = read_ter(level_dir / "theTerrain.ter")
        assert anchor_ter.size == ANCHOR_TERRAIN_SIZE
        # Initial sector_0_0 ground (16) + road ribbon (4) TSStatics mounted in SceneTree.
        assert len(ts_objs) == 20
        assert all(o["collisionType"] == "Collision Mesh" for o in ts_objs)

        # Verify art/shapes/stream_ground/main.materials.json defines ASPHALT, GRASS, GRAVEL.
        sg_mats_path = level_dir / STREAM_GROUND_MATERIALS_REL
        assert sg_mats_path.is_file()
        sg_mats = json.loads(sg_mats_path.read_text(encoding="utf-8"))
        assert sg_mats[MAT_ROAD_ASPHALT]["groundType"] == "ASPHALT"
        assert sg_mats[MAT_GRASS]["groundType"] == "GRASS"
        assert sg_mats[MAT_GRAVEL]["groundType"] == "GRAVEL"
        # No duplicate road_asphalt_2lane in art/road/main.materials.json.
        road_mats = json.loads((level_dir / "art" / "road" / "main.materials.json").read_text(encoding="utf-8"))
        assert MAT_ROAD_ASPHALT not in road_mats

        assert info["stream_mode"] == "chunked_mesh"
        assert info["anchor_terrain_size"] == ANCHOR_TERRAIN_SIZE
        assert info["anchor_terrain_z"] == pytest.approx(cfg.base_z + ANCHOR_Z_OFFSET_M)
        assert info["ground_tile_parity"]["ok"] is True

        # Verify stream_building.dae exists in both level dir and cache dir with valid 68a510b hierarchy.
        level_bldg = level_dir / STREAM_BUILDING_DAE_REL
        cache_bldg = level_dir / "streamCache" / STREAM_BUILDING_DAE_REL
        assert level_bldg.is_file()
        assert cache_bldg.is_file()
        _, _, bldg_nodes = parse_dae_mesh_world(level_bldg, (0.0, 0.0, 0.0))
        assert has_valid_detail_hierarchy(bldg_nodes)
        assert bldg_nodes == ["base00", "start01", "bldg_vis200", "nulldetail4", "Colmesh-1"]
        assert MAT_GRAVEL in level_bldg.read_text(encoding="utf-8")
        # Zero references to missing /core/art/shapes/cube.dae in buildings.json.
        for slot in ("sector_0_0", "sector_1_0"):
            btext = (level_dir / "streamCache" / slot / "buildings.json").read_text(encoding="utf-8")
            assert "cube.dae" not in btext
            assert f"/levels/rusng_stream_proto/{STREAM_BUILDING_DAE_REL}" in btext
        # Verify spawn_default sits +0.35 m above road ribbon (not +0.65 m).
        from ivanovo2beam.streaming.sector_pack import r152_elevation_m
        spawns = []
        for p in (level_dir / "main").rglob("items.level.json"):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    if obj.get("name") == "spawn_default":
                        spawns.append(obj)
        assert len(spawns) == 1
        sp = spawns[0]["position"]
        expected_sp_z = float(r152_elevation_m(sp[0], sp[1], base_z=cfg.base_z, size_m=cfg.size_m)) + cfg.road_z_offset_m + 0.35
        assert sp[2] == pytest.approx(expected_sp_z, abs=1e-3)

    def test_ground_and_road_dae_hierarchy_and_ribbon_clearance(self, tmp_path: Path) -> None:
        from ivanovo2beam.streaming.sector_pack import r152_centerline_y, r152_elevation_m

        cfg = SectorPackConfig(size_m=4_000.0, grid_size=128)
        cache_dir = tmp_path / "cache_optb"
        pack_two_sectors(cache_dir, cfg)
        meta_a = json.loads((cache_dir / "sector_0_0" / "sector_meta.json").read_text(encoding="utf-8"))
        meta_b = json.loads((cache_dir / "sector_1_0" / "sector_meta.json").read_text(encoding="utf-8"))
        parity = verify_ground_and_road_parity(cache_dir, meta_a, meta_b)
        assert parity.ok is True

        # Check every road ribbon sits +0.04 m proud of analytical terrain at centerline.
        for meta in (meta_a, meta_b):
            for rr in meta["road_ribbons"]:
                pts, _, node_ids = parse_dae_mesh_world(cache_dir / rr["path"], rr["origin"])
                assert has_valid_detail_hierarchy(node_ids)
                # Centerline station vertices lie within 0.25 m of r152_centerline_y.
                ry_expected = r152_centerline_y(pts[:, 0], cfg.size_m, cfg.origin_y)
                center_mask = abs(pts[:, 1] - ry_expected) < 0.05
                assert center_mask.sum() >= 4
                expected_z = r152_elevation_m(pts[center_mask, 0], pts[center_mask, 1], base_z=cfg.base_z, size_m=cfg.size_m) + ROAD_RIBBON_Z_OFFSET_M
                dz = abs(pts[center_mask, 2] - expected_z)
                assert float(dz.max()) < 1e-4

        # Tampering one .dae file fails SHA-256 cache validation.
        dae_path = cache_dir / meta_a["ground_tiles"][0]["path"]
        dae_path.write_text(dae_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        tampered = validate_sector_cache(cache_dir)
        assert tampered.ok is False
        assert meta_a["ground_tiles"][0]["path"] in tampered.mismatched_files


class TestLuaStreamerContracts:
    def test_filename_and_identifiers_are_camelcase_underscore_free(self) -> None:
        assert "_" not in LUA_EXTENSION_FILENAME
        assert LUA_EXTENSION_FILENAME == "rusngStreamProto.lua"

        src = generate_lua_streamer(LuaStreamerConfig())
        for fn in re.findall(r"local function ([A-Za-z0-9_]+)\s*\(", src):
            assert "_" not in fn, f"local function must be underscore-free camelCase: {fn}"
            assert fn[0].islower(), f"local function must start lowercase: {fn}"
        for pub in re.findall(r"M\.([A-Za-z0-9_]+)\s*=", src):
            assert "_" not in pub, f"exported M.{pub} must be underscore-free camelCase"
            assert pub[0].islower(), f"exported M.{pub} must start lowercase"

    def test_on_extension_loaded_and_api_probe_contracts(self) -> None:
        src = generate_lua_streamer(LuaStreamerConfig())
        assert "M.onExtensionLoaded = M.load" in src

        # Required JSON telemetry keys.
        for key in REQUIRED_PROBE_KEYS:
            assert f'["{key}"]' in src, f"missing required probe key: {key}"

        # Verified BeamNG 0.41 API symbols + safe fallbacks.
        for token in (
            "importMaps",
            "reloadCollision",
            "reloadStaticCollision",
            "setClusterPosRelRot",
            "setPositionNoPhysicsReset",
            "core_camera",
            "PrefabV2",
            "loadPrefabv2Template",
            "map.reset",
            "requestEnterLoadingScreen",
        ):
            assert token in src, f"missing expected 0.41 API reference: {token}"

        # Must never invoke zero-velocity reset during Floating Origin shift.
        assert "applyClusterVelocityScaleAdd(" not in src

        # Basic Lua block balance check (strip comments and double-quoted strings).
        code_lines = [ln.split("--", 1)[0] for ln in src.splitlines()]
        body = re.sub(r'"[^"]*"', '""', "\n".join(code_lines))
        opens = len(re.findall(r"\b(?:function|if|for|while)\b", body))
        ends = len(re.findall(r"\bend\b", body))
        assert opens == ends, f"Lua block imbalance: opens={opens} ends={ends}"


class TestQaStreamScriptCli:
    def test_cli_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(QA_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "--dry-run" in proc.stdout
        assert "--sector-size-m" in proc.stdout
        assert "--soak-cycles" in proc.stdout

    def test_cli_dry_run_offline_only(self, tmp_path: Path) -> None:
        out_json = tmp_path / "stream_2sector_proto.json"
        build_root = tmp_path / "build_levels"
        proc = subprocess.run(
            [
                sys.executable,
                str(QA_SCRIPT),
                "--dry-run",
                "--sector-size-m",
                "2000",
                "--grid-size",
                "128",
                "--build-root",
                str(build_root),
                "--out",
                str(out_json),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert out_json.is_file()
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["mode"] == "dry_run"
        assert data["beamng_launched"] is False
        assert data["host_bridge_contacted"] is False
        assert data["prep"]["validation"]["ok"] is True
        assert data["prep"]["validation"]["seam"]["max_dz_m"] == 0.0
        assert data["prep"]["validation"]["ground_parity"]["ok"] is True
        assert data["prep"]["validation"]["ground_parity"]["max_seam_dz_m"] == 0.0
        assert data["prep"]["validation"]["ground_parity"]["max_internal_dz_m"] == 0.0
        assert data["prep"]["validation"]["ground_parity"]["ground_tile_count"] == 32
        assert data["prep"]["validation"]["ground_parity"]["road_ribbon_count"] == 8
        assert data["stream_mode"] == "chunked_mesh"
        assert data["prep"]["build"]["anchor_terrain_size"] == 256
        assert data["prep"]["build"]["anchor_terrain_z"] == pytest.approx(20.0)
        assert len(data["questions_3_3"]) == 5
        assert "static_api_audit_041" in data


def test_lua_streamer_populates_041_map_reset_link_positions() -> None:
    from ivanovo2beam.streaming.lua_streamer import LuaStreamerConfig, generate_lua_streamer

    lua = generate_lua_streamer(LuaStreamerConfig(level_id="rusng_stream_proto"))
    assert "ld.inPos = inNd.pos" in lua
    assert "ld.outPos = outNd.pos" in lua
    assert "ld.inRadius =" in lua
    assert "ld.outRadius =" in lua
    assert 'ld.lanes = ld.lanes or "+"' in lua


def test_lua_streamer_chunked_mesh_contracts() -> None:
    lua = generate_lua_streamer(LuaStreamerConfig(level_id="rusng_stream_proto"))
    assert 'streamMode = "chunked_mesh"' in lua
    assert "maxCommitsPerFrame = 1" in lua
    assert "prefetchLeadM = 600.0000" in lua
    for sym in (
        "M.probeChunkCollision = probeChunkCollision",
        "M.swapChunkSector = swapChunkSector",
        "M.swapTerrainSector = swapTerrainSector",
        "M.prefetchSectorChunks = prefetchSectorChunks",
        "state.chunkHandles",
        "adoptInitialChunks",
        "reloadStaticCollision",
        "reloadCollision",
    ):
        assert sym in lua, f"missing chunked_mesh contract symbol: {sym}"


def test_lua_streamer_hptimer_rebase_cooldown_and_no_cube_dae() -> None:
    cfg = LuaStreamerConfig(level_id="rusng_stream_proto")
    assert cfg.rebase_threshold_m == 8_000.0
    lua = generate_lua_streamer(cfg)

    # Fix 1: hptimer():stop() returns milliseconds directly (no * 1000.0 inflation).
    assert "stopMs = function()" in lua
    assert "return hp:stop()" in lua
    assert "return (os.clock() - start) * 1000.0" in lua
    assert ":stop() * 1000.0" not in lua
    assert ":stopMs()" in lua

    # Fix 2: 8000 m default threshold, 1.0 s cooldown, async pendingRebaseCheck + isRebaseSettled().
    assert "rebaseThresholdM = 8000.0000" in lua
    assert "rebaseCooldownS = 0.0" in lua
    assert "state.rebaseCooldownS = 1.0" in lua
    assert "state.rebaseCooldownS <= 0.0" in lua
    assert "state.pendingRebaseCheck" in lua
    assert "waitFrames = 6" in lua
    assert "M.isRebaseSettled = isRebaseSettled" in lua
    assert "resolvePendingRebaseCheck" in lua

    # Fix 3: Zero references to /core/art/shapes/cube.dae.
    assert "cube.dae" not in lua
    assert f"/levels/rusng_stream_proto/{STREAM_BUILDING_DAE_REL}" in lua


def test_qa_script_rigor_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import qa_stream_2sector_proto as qa

    from ivanovo2beam.streaming.sector_pack import r152_centerline_y, r152_elevation_m

    # CLI defaults: rebase threshold 8000 m, stress shift separate flag at 2000 m.
    parser = qa.build_parser()
    args = parser.parse_args([])
    assert args.rebase_threshold_m == 8_000.0
    assert args.stress_shift_m == 2_000.0
    assert args.user_dir is None

    # resolve_user_dir prefers newer current/ beamng.log, still honors explicit --user-dir.
    cur_dir = tmp_path / "cur"
    def_dir = tmp_path / "def"
    cur_dir.mkdir()
    def_dir.mkdir()
    def_log = def_dir / "beamng.log"
    cur_log = cur_dir / "beamng.log"
    def_log.write_text("old", encoding="utf-8")
    cur_log.write_text("new", encoding="utf-8")
    import os
    os.utime(def_log, (1000, 1000))
    os.utime(cur_log, (2000, 2000))
    monkeypatch.setattr(qa, "CURRENT_USER_DIR", cur_dir)
    monkeypatch.setattr(qa, "DEFAULT_USER_DIR", def_dir)
    assert qa.resolve_user_dir(None) == cur_dir
    assert qa.resolve_user_dir(def_dir) == def_dir

    # Log check counts all required error categories.
    cur_log.write_text(
        "\n".join([
            "1.0|E|FS|missing resource: /foo/bar",
            "1.1|E|TSStatic|cannot load cube.dae",
            "1.2|E|GELua.mapmgr|mapmgr.lua:235 n1id nil",
            "1.3|E|SceneStaticManager|invalid detail node",
            "1.4|E|GFX|buffer budget exceeded",
            "1.5|E|rusngStreamProto|test err",
        ]),
        encoding="utf-8",
    )
    lc = qa._check_beamng_log_for_budget_errors(cur_dir)
    assert lc["missing_resource_errors"] == 1
    assert lc["cube_dae_errors"] == 1
    assert lc["mapmgr_errors"] == 1
    assert lc["invalid_detail_errors"] == 1
    assert lc["scene_static_manager_errors"] == 1
    assert lc["buffer_budget_errors"] == 1
    assert lc["error_lines"] == 6
    assert len(lc["rusng_stream_proto_errors"]) == 1

    # Strict crossed_seam_driving gates.
    good_samples = [{"wx": 3700.0 + i * 40.0, "z": 115.0} for i in range(11)]
    ok, details = qa.evaluate_crossed_seam_driving(good_samples, {"ASPHALT"}, seam_x=4000.0, base_z=100.0)
    assert ok is True
    assert details["ok"] is True

    # Too few samples -> fail.
    ok_few, _ = qa.evaluate_crossed_seam_driving(good_samples[:5], {"ASPHALT"}, seam_x=4000.0, base_z=100.0)
    assert ok_few is False
    # Falling below base_z -> fail.
    bad_z = [dict(s) for s in good_samples]
    bad_z[4]["z"] = 50.0
    ok_z, _ = qa.evaluate_crossed_seam_driving(bad_z, {"ASPHALT"}, seam_x=4000.0, base_z=100.0)
    assert ok_z is False
    # Missing ASPHALT -> fail.
    ok_gm, _ = qa.evaluate_crossed_seam_driving(good_samples, {"GRASS"}, seam_x=4000.0, base_z=100.0)
    assert ok_gm is False

    # probeChunkCollision hitZ validation (rejects 0 or far hit, accepts near expected road z).
    px = 4005.0
    py = float(r152_centerline_y(px, 4000.0, 0.0))
    exp_z = float(r152_elevation_m(px, py, base_z=100.0, size_m=4000.0)) + ROAD_RIBBON_Z_OFFSET_M
    v_ok = qa.validate_chunk_collision_probe(
        {"probeWorldPos": [px, py], "recommendedMethod": "immediate", "immediate": {"hit": True, "hitZ": exp_z + 0.1}},
        sector_size_m=4000.0,
        base_z=100.0,
    )
    assert v_ok["hit_z_valid"] is True
    v_zero = qa.validate_chunk_collision_probe(
        {"probeWorldPos": [px, py], "recommendedMethod": "immediate", "immediate": {"hit": True, "hitZ": 0.0}},
        sector_size_m=4000.0,
        base_z=100.0,
    )
    assert v_zero["hit_z_valid"] is False


def test_lua_streamer_raycast_and_mapmgr_sync_contracts() -> None:
    lua = generate_lua_streamer(LuaStreamerConfig(level_id="rusng_stream_proto"))
    # Raycast clamps maxDist above z=0 and falls back to castRay(..., true, false).
    assert "local minZ = state.baseZ - 20.0" in lua
    assert "local maxDist = math.max(10.0, startZ - minZ)" in lua
    assert "pcall(castRay, vec3(px, py, startZ), vec3(px, py, startZ - maxDist), true, false)" in lua
    # map.reset filters dangling links, syncs mapmgr.setMap to vehicles, refreshes minimap roads, and avoids redundant mid-drive reset.
    assert "if inNd and outNd and merged[lid] then" in lua
    assert 'vObj:queueLuaCommand(string.format("mapmgr.setMap(%d)", serial))' in lua
    assert "ui_apps_minimap_roads.reset" in lua
    assert 'if state.navLoadedKey ~= "sector_0_0|sector_1_0" then' in lua
    # QA script keeps traffic spawns from stealing player vehicle focus.
    qa_src = QA_SCRIPT.read_text(encoding="utf-8")
    assert "autoEnterVehicle=false" in qa_src
    assert "be:enterVehicle(0, orig)" in qa_src


def test_qa_script_stream_optb_v4_fixes() -> None:
    qa_src = QA_SCRIPT.read_text(encoding="utf-8")
    # Never pass nil material table to particles.getMaterialByID.
    assert "particles.getMaterialByID(nil," not in qa_src
    assert "particles.getMaterialsParticlesTable()" in qa_src
    assert "particles.getMaterialByID(mats, wd.contactMaterialID1)" in qa_src
    # Safe GE map.request sync instead of immediate mapmgr.setMap before mailbox population.
    assert "map.request(v:getID(), -1)" in qa_src
    assert "mapmgr.setMap(" not in qa_src
    # Align player vehicle along +X centerline tangent and drive forward through p152 centerline waypoints.
    assert "_align_vehicle_to_ribbon_tangent(" in qa_src
    assert "approach_node = f\"p152_{seam_node_idx - 2:04d}\"" in qa_src
    assert "ai.setSpeed(16)" in qa_src
    assert "ai.setSpeedMode('limit')" in qa_src
    assert "routeSpeed=16" in qa_src
    assert "driveInLane='off'" in qa_src
    assert "range(seam_node_idx - 3, seam_node_idx + 4)" in qa_src
    assert "stop_wx = seam_x + 65.0" in qa_src
    assert "setGearboxMode('arcade')" in qa_src
    assert "input.event('parkingbrake', 0, 1)" in qa_src


def test_lua_streamer_apply_origin_shift_reloads_collision_and_rebases_navgraph() -> None:
    lua = generate_lua_streamer(LuaStreamerConfig(level_id="rusng_stream_proto"))
    assert "activeNavSectors = {}" in lua
    assert "state.activeNavSectors = navSecCopy" in lua

    # Extract applyOriginShift function body.
    m = re.search(r"local function applyOriginShift\(.*?\nend", lua, flags=re.S)
    assert m is not None
    body = m.group(0)

    # Must NEVER skip be:reloadStaticCollision() when chunkCollisionMethod == "immediate".
    assert 'if state.streamMode == "chunked_mesh" and state.chunkCollisionMethod == "immediate"' not in body
    assert 'if state.streamMode == "chunked_mesh" and be and be.reloadStaticCollision then' in body
    assert "be:reloadStaticCollision()" in body
    assert "be:reloadCollision()" in body

    # Must rebase navgraph window when activeNavSectors is populated.
    assert "if state.activeNavSectors and #state.activeNavSectors > 0 then" in body
    assert "updateNavgraphWindow(state.activeNavSectors)" in body

    # Reload static collision and navgraph rebase must happen AFTER updating state.anchorX/Y/Z.
    idx_anchor = body.index("state.anchorX = state.anchorX + shiftX")
    idx_reload = body.index("be:reloadStaticCollision()")
    idx_nav = body.index("updateNavgraphWindow(state.activeNavSectors)")
    assert idx_anchor < idx_reload < idx_nav

    # QA script re-issues ai.driveUsingPath for remaining waypoints after mid-drive shift.
    qa_src = QA_SCRIPT.read_text(encoding="utf-8")
    assert "rem_wps = [wp for wp in centerline_waypoints if float(wp.split(\"_\")[1]) * 100.0 > wx + 10.0]" in qa_src
    assert "wpTargetList={{{rem_lua}}}" in qa_src
