"""Deploy built level and level-scoped Lua extensions to BeamNG user directory."""

import os
import re
import shutil
import sys
import time
from pathlib import Path

SRC_DIR = r"build/levels/ivanovo_mvp"
DST_DIR = r"F:/Games/BeamNG.drive/current/levels/ivanovo_mvp"
SRC_LUA_DIR = r"build/lua/ge/extensions"
DST_LUA_DIR = r"F:/Games/BeamNG.drive/current/lua/ge/extensions"
SRC_ZIP = r"build/ivanovo_mvp.zip"
DST_ZIP = r"F:/Games/BeamNG.drive/current/mods/ivanovo_mvp.zip"


def _safe_lua_slug(level_id: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", str(level_id or "level").strip().lower()).strip("_")
    return slug or "level"


def deploy_lua_extensions(
    level_id: str,
    src_lua_dir: str | Path = SRC_LUA_DIR,
    dst_lua_dir: str | Path = DST_LUA_DIR,
) -> list[Path]:
    """Copy ``rusng_<safe_slug>_*.lua`` extensions into BeamNG's Lua extensions folder."""
    src_dir = Path(src_lua_dir)
    if not src_dir.is_dir():
        return []
    safe_slug = _safe_lua_slug(level_id)
    matches = sorted(p for p in src_dir.glob(f"rusng_{safe_slug}_*.lua") if p.is_file())
    if not matches:
        return []
    dst_dir = Path(dst_lua_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for path in matches:
        target = dst_dir / path.name
        shutil.copy2(path, target)
        copied.append(target)
        print(f"Successfully deployed Lua extension to {target}")
    return copied


def deploy(level_id: str = "ivanovo_mvp") -> bool:
    src_dir = f"build/levels/{level_id}" if level_id != "ivanovo_mvp" else SRC_DIR
    dst_dir = f"F:/Games/BeamNG.drive/current/levels/{level_id}" if level_id != "ivanovo_mvp" else DST_DIR
    src_zip = f"build/{level_id}.zip" if level_id != "ivanovo_mvp" else SRC_ZIP
    dst_zip = f"F:/Games/BeamNG.drive/current/mods/{level_id}.zip" if level_id != "ivanovo_mvp" else DST_ZIP

    if not os.path.exists(src_dir):
        print(f"Error: {src_dir} does not exist. Run build first.")
        return False

    print("Deploying unpacked level...")
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)
    print(f"Successfully deployed level folder to {dst_dir}")

    deploy_lua_extensions(level_id, SRC_LUA_DIR, DST_LUA_DIR)

    if os.path.exists(src_zip):
        os.makedirs(os.path.dirname(dst_zip), exist_ok=True)
        shutil.copy2(src_zip, dst_zip)
        print(f"Successfully copied mod archive to {dst_zip}")
    return True


if __name__ == "__main__":
    wait = "--wait" in sys.argv
    level_arg = "ivanovo_mvp"
    for idx, arg in enumerate(sys.argv):
        if arg == "--level" and idx + 1 < len(sys.argv):
            level_arg = sys.argv[idx + 1]
    max_retries = 300 if wait else 1
    for attempt in range(max_retries):
        try:
            if deploy(level_arg):
                print("Deployment completed successfully!")
                sys.exit(0)
        except PermissionError as exc:
            if wait:
                print(f"BeamNG is running / file locked ({exc}). Waiting... ({attempt + 1}/{max_retries})")
                time.sleep(2)
            else:
                print(f"Permission denied: {exc}")
                print("Please close BeamNG.drive and run: python scripts/deploy.py")
                sys.exit(1)
        except Exception as exc:
            print(f"Deployment error: {exc}")
            sys.exit(1)
