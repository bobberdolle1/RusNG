"""Build-time procedural texture DDS pre-baking (BC7 / BC5 via ``ispc_texcomp``).

BeamNG 0.41's asynchronous ``TextureCooker`` imports raw procedural ``.png``
textures on cold level loads, which temporarily displays ``IMPORTING TEXTURE``
checkerboard strips in screenshots and gameplay. Pre-baking procedural PBR
maps (``_b.color.png``, ``_nm.normal.png``, ``_r.data.png``, ``_m.data.png``,
``_e.color.png``, ``_eo.data.png``) to full-mip DX10 DDS eliminates that import
pass while falling back cleanly to ``.png`` when ``ispc_texcomp`` is unavailable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ivanovo2beam.assets.texture_cook import (
    DXGI_FORMAT_BC7_UNORM,
    ArtifactCache,
    _pad_to_multiple_of_4,
    build_dds_dx10_header,
    decode_image_rgba,
    is_ispc_texcomp_available,
    mip_dimensions,
    next_mip_rgba,
)

DXGI_FORMAT_BC5_UNORM = 83

PROCEDURAL_TEXTURE_SUFFIXES: tuple[str, ...] = (
    "_b.color.png",
    "_nm.normal.png",
    "_r.data.png",
    "_m.data.png",
    "_e.color.png",
    "_eo.data.png",
)


def is_procedural_texture_filename(name: str) -> bool:
    """Return True if ``name`` matches a RusNG procedural PBR PNG suffix."""
    low = name.lower()
    return any(low.endswith(sfx) for sfx in PROCEDURAL_TEXTURE_SUFFIXES)


def _to_rgba_surface(ispc_mod: Any, rgba: np.ndarray) -> Any:
    padded = np.ascontiguousarray(_pad_to_multiple_of_4(rgba), dtype=np.uint8)
    ph, pw, _ = padded.shape
    return ispc_mod.RGBASurface(padded.tobytes(), int(pw), int(ph), int(pw) * 4)


def encode_bc7_dds_bytes(
    rgba: np.ndarray,
    *,
    normal: bool = False,
    profile: str | None = None,
) -> tuple[bytes, int]:
    """Encode full-mip ``BC7_UNORM`` DDS bytes via ``ispc_texcomp.RGBASurface``."""
    import ispc_texcomp  # type: ignore[import-not-found]

    if profile is None:
        has_alpha = bool(np.any(rgba[:, :, 3] < 255))
        profile = "alpha_ultrafast" if has_alpha else "ultrafast"
    settings = ispc_texcomp.BC7EncSettings.from_profile(profile)
    h, w, _ = rgba.shape
    dims = mip_dimensions(w, h)
    chunks = [build_dds_dx10_header(w, h, len(dims), dxgi_format=DXGI_FORMAT_BC7_UNORM)]
    cur = np.ascontiguousarray(rgba, dtype=np.uint8)
    for idx, (_mw, _mh) in enumerate(dims):
        surface = _to_rgba_surface(ispc_texcomp, cur)
        chunks.append(bytes(ispc_texcomp.compress_blocks_bc7(surface, settings)))
        if idx + 1 < len(dims):
            cur = next_mip_rgba(cur, normal=normal)
    return b"".join(chunks), len(dims)


def encode_bc5_dds_bytes(rgba: np.ndarray) -> tuple[bytes, int]:
    """Encode full-mip ``BC5_UNORM`` normal-map DDS bytes via ``ispc_texcomp.RGBASurface``."""
    import ispc_texcomp  # type: ignore[import-not-found]

    h, w, _ = rgba.shape
    dims = mip_dimensions(w, h)
    chunks = [build_dds_dx10_header(w, h, len(dims), dxgi_format=DXGI_FORMAT_BC5_UNORM)]
    cur = np.ascontiguousarray(rgba, dtype=np.uint8)
    for idx, (_mw, _mh) in enumerate(dims):
        surface = _to_rgba_surface(ispc_texcomp, cur)
        chunks.append(bytes(ispc_texcomp.compress_blocks_bc5(surface)))
        if idx + 1 < len(dims):
            cur = next_mip_rgba(cur, normal=True)
    return b"".join(chunks), len(dims)


def _rewrite_material_paths(obj: Any, replacements: dict[str, str]) -> tuple[Any, int]:
    """Recursively replace baked ``.png`` references in a parsed materials JSON object."""
    if isinstance(obj, str):
        # Fast-path: only touch strings ending in .png (case-insensitive)
        if not obj.lower().endswith(".png"):
            return obj, 0
        for old_name, new_name in replacements.items():
            if obj.endswith(old_name):
                return obj[: -len(old_name)] + new_name, 1
            if obj.lower().endswith(old_name.lower()):
                return obj[: -len(old_name)] + new_name, 1
        return obj, 0
    if isinstance(obj, list):
        total = 0
        out = []
        for item in obj:
            new_item, count = _rewrite_material_paths(item, replacements)
            out.append(new_item)
            total += count
        return out, total
    if isinstance(obj, dict):
        total = 0
        out_d: dict[str, Any] = {}
        for k, v in obj.items():
            new_v, count = _rewrite_material_paths(v, replacements)
            out_d[k] = new_v
            total += count
        return out_d, total
    return obj, 0


def _collect_referenced_pngs(obj: Any, found: set[str]) -> None:
    if isinstance(obj, str):
        if obj.lower().endswith(".png"):
            found.add(Path(obj.replace("\\", "/")).name.lower())
    elif isinstance(obj, list):
        for item in obj:
            _collect_referenced_pngs(item, found)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_referenced_pngs(v, found)


def bake_procedural_textures_to_dds(
    level_dir: Path,
    *,
    enabled: bool = True,
    remove_png_after_bake: bool = True,
    prefer_bc5_normals: bool = True,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Pre-bake emitted procedural PBR PNG textures under ``level_dir/art`` to DDS.

    When ``enabled`` is False or ``ispc_texcomp`` is not importable, leaves all
    ``.png`` textures and ``*.materials.json`` files untouched and returns a
    descriptive status dict.
    """
    stats: dict[str, Any] = {
        "enabled": bool(enabled),
        "baked": 0,
        "bc7": 0,
        "bc5": 0,
        "failed": 0,
        "cache_hits": 0,
        "materials_files_updated": 0,
        "material_refs_updated": 0,
        "pngs_removed": 0,
        "bytes_png": 0,
        "bytes_dds": 0,
        "skipped_reason": None,
        "errors": [],
    }
    if not enabled:
        stats["skipped_reason"] = "disabled"
        return stats
    if not is_ispc_texcomp_available():
        stats["enabled"] = False
        stats["skipped_reason"] = "ispc_texcomp_unavailable"
        return stats

    art_dir = Path(level_dir) / "art"
    if not art_dir.is_dir():
        stats["skipped_reason"] = "no_art_dir"
        return stats

    candidates = sorted(
        p for p in art_dir.rglob("*.png") if p.is_file() and is_procedural_texture_filename(p.name)
    )
    if not candidates:
        stats["skipped_reason"] = "no_procedural_pngs"
        return stats

    cache = ArtifactCache(Path(cache_dir) / "procedural_dds") if cache_dir is not None else None
    baked_map: dict[str, str] = {}
    baked_paths: list[Path] = []

    for png_path in candidates:
        dds_path = png_path.with_suffix(".dds")
        is_normal = png_path.name.lower().endswith("_nm.normal.png")
        use_bc5 = bool(is_normal and prefer_bc5_normals)
        codec = "bc5_ispc" if use_bc5 else "bc7_ispc"

        def _produce(tmp_dest: Path, _src: Path = png_path, _norm: bool = is_normal, _bc5: bool = use_bc5) -> dict[str, Any]:
            rgba = decode_image_rgba(_src)
            h, w, _ = rgba.shape
            if _bc5:
                try:
                    blob, mips = encode_bc5_dds_bytes(rgba)
                    actual_codec = "bc5_ispc"
                except Exception:
                    blob, mips = encode_bc7_dds_bytes(rgba, normal=True)
                    actual_codec = "bc7_ispc"
            else:
                blob, mips = encode_bc7_dds_bytes(rgba, normal=_norm)
                actual_codec = "bc7_ispc"
            tmp_dest.write_bytes(blob)
            return {"codec": actual_codec, "width": int(w), "height": int(h), "mip_count": int(mips)}

        try:
            png_bytes = png_path.stat().st_size
            if cache is not None:
                hit, meta, _ = cache.get_or_produce(
                    sources={"texture": png_path},
                    parameters={"codec": codec, "normal": is_normal, "schema": 1},
                    destination=dds_path,
                    producer=_produce,
                )
                if hit:
                    stats["cache_hits"] += 1
            else:
                tmp_path = dds_path.with_name(f".{dds_path.name}.{os.getpid()}.tmp")
                try:
                    meta = _produce(tmp_path)
                    tmp_path.replace(dds_path)
                except Exception:
                    tmp_path.unlink(missing_ok=True)
                    raise

            actual_codec = str(meta.get("codec", codec))
            dds_bytes = dds_path.stat().st_size
            stats["baked"] += 1
            if actual_codec == "bc5_ispc":
                stats["bc5"] += 1
            else:
                stats["bc7"] += 1
            stats["bytes_png"] += png_bytes
            stats["bytes_dds"] += dds_bytes
            baked_map[png_path.name] = dds_path.name
            baked_paths.append(png_path)
        except Exception as exc:
            stats["failed"] += 1
            stats["errors"].append(f"{png_path.name}: {exc}")

    if baked_map:
        still_referenced: set[str] = set()
        for mat_path in sorted(art_dir.rglob("*.materials.json")):
            try:
                raw_text = mat_path.read_text(encoding="utf-8")
                data = json.loads(raw_text)
            except Exception as exc:
                stats["errors"].append(f"{mat_path.name}: {exc}")
                continue
            updated, ref_count = _rewrite_material_paths(data, baked_map)
            if ref_count > 0:
                tmp_mat = mat_path.with_name(f".{mat_path.name}.{os.getpid()}.tmp")
                tmp_mat.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
                tmp_mat.replace(mat_path)
                stats["materials_files_updated"] += 1
                stats["material_refs_updated"] += ref_count
                _collect_referenced_pngs(updated, still_referenced)
            else:
                _collect_referenced_pngs(data, still_referenced)

        if remove_png_after_bake:
            for png_path in baked_paths:
                if png_path.name.lower() in still_referenced:
                    continue
                if png_path.with_suffix(".dds").is_file():
                    png_path.unlink(missing_ok=True)
                    stats["pngs_removed"] += 1

    return stats
