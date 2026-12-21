"""Deploy built level and level-scoped Lua extensions to BeamNG user directory."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from pathlib import Path

_DEFAULT_BEAMNG_USER_DIR = Path(r"C:\Users\kiril\AppData\Local\BeamNG\BeamNG.drive\current")
SRC_LUA_DIR = Path("build/lua/ge/extensions")
_LUA_EXTENSION_SUFFIXES = (
    "Night",
    "Fuel",
    "Navigation",
    "DrivingSchool",
    "Companion",
    "Interactive",
)


def resolve_beamng_user_dir(user_dir: str | Path | None = None) -> Path:
    """Resolve the active BeamNG.drive 0.41 user folder.

    Precedence: explicit ``user_dir`` argument > ``BEAMNG_USER_DIR`` env var >
    existing ``%LOCALAPPDATA%\\BeamNG\\BeamNG.drive\\current`` >
    existing ``C:\\Users\\kiril\\AppData\\Local\\BeamNG\\BeamNG.drive\\current`` >
    default ``%LOCALAPPDATA%`` (or home) path.
    """
    if user_dir:
        return Path(user_dir)
    env_dir = os.environ.get("BEAMNG_USER_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        candidate = Path(local_app_data) / "BeamNG" / "BeamNG.drive" / "current"
        if candidate.is_dir():
            return candidate
    if _DEFAULT_BEAMNG_USER_DIR.is_dir():
        return _DEFAULT_BEAMNG_USER_DIR
    if local_app_data:
        return Path(local_app_data) / "BeamNG" / "BeamNG.drive" / "current"
    return Path.home() / "AppData" / "Local" / "BeamNG" / "BeamNG.drive" / "current"


def _lua_extension_prefix(level_id: str) -> str:
    """Return an underscore-free camelCase Lua extension prefix (``rusng<PascalLevel>``).

    BeamNG maps ``_`` in extension names to ``/`` directory separators, so flat
    ``lua/ge/extensions/*.lua`` files must not contain underscores.
    """
    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", str(level_id or "level").strip()) if p]
    pascal = "".join(p.capitalize() for p in parts) or "Level"
    return f"rusng{pascal}"


def _level_lua_extension_names(level_id: str) -> tuple[str, ...]:
    prefix = _lua_extension_prefix(level_id)
    return tuple(f"{prefix}{suffix}.lua" for suffix in _LUA_EXTENSION_SUFFIXES)


def deploy_lua_extensions(
    level_id: str,
    src_lua_dir: str | Path = SRC_LUA_DIR,
    dst_lua_dir: str | Path | None = None,
    *,
    include_streamer: bool = False,
) -> list[Path]:
    """Copy level-scoped ``rusng<PascalLevel><Suffix>.lua`` into BeamNG's Lua extensions folder."""
    src_dir = Path(src_lua_dir)
    if not src_dir.is_dir():
        return []
    expected = set(_level_lua_extension_names(level_id))
    if include_streamer:
        expected.add("rusngStreamProto.lua")
    matches = sorted(p for p in src_dir.iterdir() if p.is_file() and p.name in expected)
    if not matches:
        return []
    dst_dir = Path(dst_lua_dir) if dst_lua_dir is not None else (resolve_beamng_user_dir() / "lua" / "ge" / "extensions")
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for path in matches:
        target = dst_dir / path.name
        shutil.copy2(path, target)
        copied.append(target)
        print(f"Successfully deployed Lua extension to {target}")
    return copied


def deploy_license_plates(
    level_id: str,
    build_dir: str | Path = "build",
    user_dir: str | Path | None = None,
) -> list[Path]:
    """Copy ``rusng_37`` and ``<level_id>`` license plate folders into BeamNG's user directory.

    Copies ``<build_dir>/vehicles/common/licenseplates/rusng_37/`` and
    ``<build_dir>/vehicles/common/licenseplates/<level_id>/`` (when present) into
    ``<user_dir>/vehicles/common/licenseplates/``.
    """
    bdir = Path(build_dir)
    udir = resolve_beamng_user_dir(user_dir)
    src_root = bdir / "vehicles" / "common" / "licenseplates"
    dst_root = udir / "vehicles" / "common" / "licenseplates"

    plate_ids = list(dict.fromkeys(("rusng_37", level_id)))
    copied: list[Path] = []
    for plate_id in plate_ids:
        src = src_root / plate_id
        if not src.is_dir():
            continue
        dst = dst_root / plate_id
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        copied.append(dst)
        print(f"Successfully deployed license plates to {dst}")
    return copied


def deploy(
    level_id: str = "ivanovo_mvp",
    *,
    user_dir: str | Path | None = None,
    build_dir: str | Path = "build",
    copy_zip: bool = False,
) -> bool:
    """Deploy unpacked level, license plates, and level-scoped Lua extensions to BeamNG's user folder.

    By default, the mod zip is NOT copied into ``mods/`` when deploying the
    unpacked level folder to avoid double-mounting the same level in BeamNG.
    """
    bdir = Path(build_dir)
    udir = resolve_beamng_user_dir(user_dir)
    src_dir = bdir / "levels" / level_id
    dst_dir = udir / "levels" / level_id
    src_lua_dir = bdir / "lua" / "ge" / "extensions"
    dst_lua_dir = udir / "lua" / "ge" / "extensions"
    src_zip = bdir / f"{level_id}.zip"
    dst_zip = udir / "mods" / f"{level_id}.zip"

    if not src_dir.exists():
        print(f"Error: {src_dir} does not exist. Run build first.")
        return False

    print(f"Deploying unpacked level to {dst_dir} ...")
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir, dst_dir)
    print(f"Successfully deployed level folder to {dst_dir}")

    deploy_lua_extensions(level_id, src_lua_dir, dst_lua_dir)
    level_lua_dir = src_dir / "lua" / "ge" / "extensions"
    if level_lua_dir != src_lua_dir:
        deploy_lua_extensions(level_id, level_lua_dir, dst_lua_dir, include_streamer=True)
    deploy_license_plates(level_id, bdir, udir)

    if copy_zip and src_zip.exists():
        dst_zip.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_zip, dst_zip)
        print(f"Successfully copied mod archive to {dst_zip}")
    return True


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deploy RusNG level to BeamNG.drive user folder.")
    parser.add_argument("--level", default="ivanovo_mvp", help="Level ID under build/levels/<id>.")
    parser.add_argument(
        "--user-dir",
        default=None,
        help="Override BeamNG user folder (defaults to BEAMNG_USER_DIR or %%LOCALAPPDATA%%\\BeamNG\\BeamNG.drive\\current).",
    )
    parser.add_argument("--build-dir", default="build", help="Build directory containing levels/ and lua/.")
    parser.add_argument(
        "--copy-zip",
        action="store_true",
        help="Also copy build/<level>.zip into mods/ (disabled by default to avoid double-mounting).",
    )
    parser.add_argument("--wait", action="store_true", help="Retry while BeamNG holds file locks.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args(sys.argv[1:])
    max_retries = 300 if args.wait else 1
    for attempt in range(max_retries):
        try:
            if deploy(
                args.level,
                user_dir=args.user_dir,
                build_dir=args.build_dir,
                copy_zip=args.copy_zip,
            ):
                print("Deployment completed successfully!")
                sys.exit(0)
            sys.exit(1)
        except PermissionError as exc:
            if args.wait:
                print(f"BeamNG is running / file locked ({exc}). Waiting... ({attempt + 1}/{max_retries})")
                time.sleep(2)
            else:
                print(f"Permission denied: {exc}")
                print("Please close BeamNG.drive and run: python scripts/deploy.py")
                sys.exit(1)
        except Exception as exc:
            print(f"Deployment error: {exc}")
            sys.exit(1)
