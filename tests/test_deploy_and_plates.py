"""Unit tests for scripts/deploy.py: license plate copying, Lua extensions, and user dir resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import deploy as deploy_mod


def test_lua_extension_suffixes_include_required_five() -> None:
    required = {"Night", "Fuel", "Navigation", "DrivingSchool", "Interactive"}
    assert required.issubset(set(deploy_mod._LUA_EXTENSION_SUFFIXES))


def test_resolve_beamng_user_dir_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arg_dir = tmp_path / "arg_user"
    env_dir = tmp_path / "env_user"
    local_app = tmp_path / "local_app"
    local_current = local_app / "BeamNG" / "BeamNG.drive" / "current"
    fake_default = tmp_path / "default_current"

    monkeypatch.setattr(deploy_mod, "_DEFAULT_BEAMNG_USER_DIR", fake_default)
    monkeypatch.setenv("BEAMNG_USER_DIR", str(env_dir))
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))

    # Explicit arg wins over everything
    assert deploy_mod.resolve_beamng_user_dir(arg_dir) == arg_dir

    # BEAMNG_USER_DIR wins over LOCALAPPDATA and default
    assert deploy_mod.resolve_beamng_user_dir() == env_dir

    # Without BEAMNG_USER_DIR, prefer existing %LOCALAPPDATA%\BeamNG\BeamNG.drive\current
    monkeypatch.delenv("BEAMNG_USER_DIR", raising=False)
    fake_default.mkdir(parents=True)
    local_current.mkdir(parents=True)
    assert deploy_mod.resolve_beamng_user_dir() == local_current

    # If %LOCALAPPDATA% current does not exist, prefer existing default path
    local_current.rmdir()
    assert deploy_mod.resolve_beamng_user_dir() == fake_default

    # If neither exists, fall back to %LOCALAPPDATA%\BeamNG\BeamNG.drive\current
    fake_default.rmdir()
    assert deploy_mod.resolve_beamng_user_dir() == local_current

    # If LOCALAPPDATA is unset and default does not exist, fall back to Path.home()
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert deploy_mod.resolve_beamng_user_dir() == (
        Path.home() / "AppData" / "Local" / "BeamNG" / "BeamNG.drive" / "current"
    )


def test_default_beamng_user_dir_constant() -> None:
    assert deploy_mod._DEFAULT_BEAMNG_USER_DIR == Path(
        r"C:\Users\kiril\AppData\Local\BeamNG\BeamNG.drive\current"
    )


def test_deploy_license_plates_copies_rusng_37_and_level_dir(tmp_path: Path) -> None:
    level_id = "ivanovo_shuya_v2"
    build_dir = tmp_path / "build"
    user_dir = tmp_path / "user"

    plates_root = build_dir / "vehicles" / "common" / "licenseplates"
    (plates_root / "rusng_37").mkdir(parents=True)
    (plates_root / "rusng_37" / "licensePlate-default.sktemplate.json").write_text(
        '{"region": "37"}', encoding="utf-8"
    )
    (plates_root / "rusng_37" / "nested").mkdir()
    (plates_root / "rusng_37" / "nested" / "bg.png").write_bytes(b"pngdata")

    (plates_root / level_id).mkdir(parents=True)
    (plates_root / level_id / "licensePlate-default.sktemplate.json").write_text(
        '{"region": "37", "level": "ivanovo_shuya_v2"}', encoding="utf-8"
    )

    # Unrelated plate dir must NOT be copied
    (plates_root / "other_region").mkdir(parents=True)
    (plates_root / "other_region" / "ignore.json").write_text("{}", encoding="utf-8")

    # Stale file in destination should be cleaned up on redeploy
    stale = user_dir / "vehicles" / "common" / "licenseplates" / "rusng_37" / "stale.txt"
    stale.parent.mkdir(parents=True)
    stale.write_text("old", encoding="utf-8")

    copied = deploy_mod.deploy_license_plates(level_id, build_dir=build_dir, user_dir=user_dir)
    dst_root = user_dir / "vehicles" / "common" / "licenseplates"
    assert copied == [dst_root / "rusng_37", dst_root / level_id]

    assert (dst_root / "rusng_37" / "licensePlate-default.sktemplate.json").read_text(
        encoding="utf-8"
    ) == '{"region": "37"}'
    assert (dst_root / "rusng_37" / "nested" / "bg.png").read_bytes() == b"pngdata"
    assert (dst_root / level_id / "licensePlate-default.sktemplate.json").read_text(
        encoding="utf-8"
    ) == '{"region": "37", "level": "ivanovo_shuya_v2"}'
    assert not stale.exists()
    assert not (dst_root / "other_region").exists()


def test_deploy_license_plates_handles_missing_dirs_and_dedup(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    user_dir = tmp_path / "user"

    # Nothing built yet -> empty list, no error
    assert deploy_mod.deploy_license_plates("ivanovo_shuya_v2", build_dir, user_dir) == []

    # Only rusng_37 present and level_id == "rusng_37" -> copied once
    src = build_dir / "vehicles" / "common" / "licenseplates" / "rusng_37"
    src.mkdir(parents=True)
    (src / "plate.json").write_text("{}", encoding="utf-8")

    copied = deploy_mod.deploy_license_plates("rusng_37", build_dir, user_dir)
    assert copied == [user_dir / "vehicles" / "common" / "licenseplates" / "rusng_37"]
    assert (copied[0] / "plate.json").is_file()


def test_deploy_copies_level_all_lua_extensions_and_plates(tmp_path: Path) -> None:
    level_id = "ivanovo_shuya_v2"
    build_dir = tmp_path / "build"
    user_dir = tmp_path / "user"

    (build_dir / "levels" / level_id).mkdir(parents=True)
    (build_dir / "levels" / level_id / "info.json").write_text("{}", encoding="utf-8")

    src_lua = build_dir / "lua" / "ge" / "extensions"
    src_lua.mkdir(parents=True)
    for suffix in ("Night", "Fuel", "Navigation", "DrivingSchool", "Interactive"):
        (src_lua / f"rusngIvanovoShuyaV2{suffix}.lua").write_text(f"-- {suffix}", encoding="utf-8")
    (src_lua / "rusngOtherLevelNight.lua").write_text("-- other", encoding="utf-8")

    plates_root = build_dir / "vehicles" / "common" / "licenseplates"
    for plate_id in ("rusng_37", level_id):
        (plates_root / plate_id).mkdir(parents=True)
        (plates_root / plate_id / "licensePlate-default.sktemplate.json").write_text(
            f'{{"id": "{plate_id}"}}', encoding="utf-8"
        )

    assert deploy_mod.deploy(level_id, user_dir=user_dir, build_dir=build_dir) is True

    assert (user_dir / "levels" / level_id / "info.json").is_file()
    dst_lua = user_dir / "lua" / "ge" / "extensions"
    for suffix in ("Night", "Fuel", "Navigation", "DrivingSchool", "Interactive"):
        assert (dst_lua / f"rusngIvanovoShuyaV2{suffix}.lua").is_file()
    assert not (dst_lua / "rusngOtherLevelNight.lua").exists()

    dst_plates = user_dir / "vehicles" / "common" / "licenseplates"
    assert (dst_plates / "rusng_37" / "licensePlate-default.sktemplate.json").is_file()
    assert (dst_plates / level_id / "licensePlate-default.sktemplate.json").is_file()


def test_deploy_copies_level_local_night_and_streamer(tmp_path: Path) -> None:
    level_id = "rusng_oblast_corridors"
    build_dir = tmp_path / "build"
    user_dir = tmp_path / "user"

    lvl_ext_dir = build_dir / "levels" / level_id / "lua" / "ge" / "extensions"
    lvl_ext_dir.mkdir(parents=True)
    (lvl_ext_dir / "rusngRusngOblastCorridorsNight.lua").write_text("-- night", encoding="utf-8")
    (lvl_ext_dir / "rusngStreamProto.lua").write_text("-- multi-sector streamer", encoding="utf-8")
    (lvl_ext_dir / "unrelated.lua").write_text("-- skip", encoding="utf-8")

    # Simulate stale 2-sector rusngStreamProto.lua in user dir
    dst_lua = user_dir / "lua" / "ge" / "extensions"
    dst_lua.mkdir(parents=True)
    (dst_lua / "rusngStreamProto.lua").write_text("-- stale 2-sector", encoding="utf-8")

    assert deploy_mod.deploy(level_id, user_dir=user_dir, build_dir=build_dir) is True

    assert (dst_lua / "rusngRusngOblastCorridorsNight.lua").read_text(encoding="utf-8") == "-- night"
    assert (dst_lua / "rusngStreamProto.lua").read_text(encoding="utf-8") == "-- multi-sector streamer"
    assert not (dst_lua / "unrelated.lua").exists()
