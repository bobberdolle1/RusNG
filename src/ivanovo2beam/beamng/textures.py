"""Build-time procedural texture DDS pre-baking (BC7 / BC5 via ``ispc_texcomp``).

BeamNG 0.41's asynchronous ``TextureCooker`` imports raw procedural ``.png``
textures on cold level loads, which temporarily displays ``IMPORTING TEXTURE``
checkerboard strips in screenshots and gameplay. Pre-baking procedural PBR
maps (``_b.color.png``, ``_nm.normal.png``, ``_r.data.png``, ``_m.data.png``,
``_e.color.png``, ``_eo.data.png``, ``_o.data.png``, ``_p.color.png``)
to full-mip DX10 DDS eliminates that import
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
    "_o.data.png",
    "_p.color.png",
)


def is_procedural_texture_filename(name: str) -> bool:
    """Return True if ``name`` matches a RusNG procedural PBR PNG suffix."""
    low = name.lower()
    return any(low.endswith(sfx) for sfx in PROCEDURAL_TEXTURE_SUFFIXES)


def _to_rgba_surface(ispc_mod: Any, rgba: np.ndarray) -> Any:
    padded = np.ascontiguousarray(_pad_to_multiple_of_4(rgba), dtype=np.uint8)
    ph, pw, _ = padded.shape
    return ispc_mod.RGBASurface(padded.tobytes(), int(pw), int(ph), int(pw) * 4)


def _to_rg_surface(ispc_mod: Any, rgba: np.ndarray) -> Any:
    """Pack RG channels tightly (stride ``pw * 2``) for ``ispc_texcomp.compress_blocks_bc5``."""
    padded = np.ascontiguousarray(_pad_to_multiple_of_4(rgba[:, :, :2]), dtype=np.uint8)
    ph, pw, _ = padded.shape
    return ispc_mod.RGBASurface(padded.tobytes(), int(pw), int(ph), int(pw) * 2)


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
    """Encode full-mip ``BC5_UNORM`` normal-map DDS bytes via ``ispc_texcomp``.

    ``ispc_texcomp.compress_blocks_bc5`` consumes tightly packed 2-channel RG
    pixels (row stride ``width * 2``) despite accepting an ``RGBASurface`` struct.
    Passing a 4-channel RGBA buffer interleaves B/A (255, 255) into every odd
    column, turning every normal map into alternating vertical pinstripes.
    """
    import ispc_texcomp  # type: ignore[import-not-found]

    h, w, _ = rgba.shape
    dims = mip_dimensions(w, h)
    chunks = [build_dds_dx10_header(w, h, len(dims), dxgi_format=DXGI_FORMAT_BC5_UNORM)]
    cur = np.ascontiguousarray(rgba, dtype=np.uint8)
    for idx, (_mw, _mh) in enumerate(dims):
        surface = _to_rg_surface(ispc_texcomp, cur)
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
                    parameters={"codec": codec, "normal": is_normal, "schema": 2},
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


def _draw_polyline_on_rgb(
    canvas: np.ndarray,
    pts_xy: np.ndarray,
    *,
    origin_x: float,
    origin_y: float,
    extent_m: float,
    color: tuple[int, int, int],
    radius_px: int = 1,
) -> None:
    """Rasterize a metric world-XY polyline onto a north-up ``(H, W, 3)`` canvas."""
    if pts_xy.ndim != 2 or pts_xy.shape[0] < 2 or extent_m <= 0.0:
        return
    h, w, _ = canvas.shape
    scale_x = (w - 1) / extent_m
    scale_y = (h - 1) / extent_m
    xs = (pts_xy[:, 0] - origin_x) * scale_x
    ys = (h - 1) - (pts_xy[:, 1] - origin_y) * scale_y

    r = max(0, int(radius_px))
    offsets = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dx * dx + dy * dy <= r * r]
    col = np.array(color, dtype=np.uint8)

    for i in range(len(xs) - 1):
        x0, y0 = float(xs[i]), float(ys[i])
        x1, y1 = float(xs[i + 1]), float(ys[i + 1])
        dist = max(abs(x1 - x0), abs(y1 - y0))
        steps = max(1, int(dist) + 1)
        t = np.linspace(0.0, 1.0, steps)
        px = np.rint(x0 + (x1 - x0) * t).astype(np.int32)
        py = np.rint(y0 + (y1 - y0) * t).astype(np.int32)
        for dy, dx in offsets:
            yy = py + dy
            xx = px + dx
            mask = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            if np.any(mask):
                canvas[yy[mask], xx[mask]] = col


def _road_minimap_style(highway: str) -> tuple[tuple[int, int, int], int]:
    hw = (highway or "").strip().lower()
    if hw in {"motorway", "motorway_link", "trunk", "trunk_link"}:
        return (235, 198, 128), 3
    if hw in {"primary", "primary_link"}:
        return (242, 234, 214), 2
    if hw in {"secondary", "secondary_link", "tertiary", "tertiary_link"}:
        return (226, 224, 218), 2
    return (176, 178, 182), 1


def generate_minimap_png(
    level_dir: Path,
    *,
    heights: np.ndarray | None = None,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
    extent_m: float = 1000.0,
    roads: Any = (),
    water: Any = (),
    railways: Any = (),
    size: int = 1024,
    rel_path: str = "minimap/terrain.png",
) -> Path:
    """Render a north-up shaded minimap PNG (terrain + water + railways + roads)."""
    from ivanovo2beam.assets.texture_cook import encode_png_rgba

    dim = max(64, int(size))
    canvas = np.full((dim, dim, 3), (96, 114, 88), dtype=np.uint8)

    if heights is not None and heights.ndim == 2 and heights.size > 0:
        sh, sw = heights.shape
        # Flip vertically so row 0 corresponds to max Y (north)
        h_north = np.flipud(np.asarray(heights, dtype=np.float32))
        iy = np.linspace(0, sh - 1, dim).astype(np.int32)
        ix = np.linspace(0, sw - 1, dim).astype(np.int32)
        h_img = h_north[np.ix_(iy, ix)]
        h_min = float(np.nanmin(h_img))
        h_max = float(np.nanmax(h_img))
        span = max(1.0, h_max - h_min)
        elev = np.clip((h_img - h_min) / span, 0.0, 1.0)

        cell_m = max(0.5, float(extent_m) / float(dim))
        gy, gx = np.gradient(h_img, cell_m)
        # NW directional light
        nx, ny, nz = -gx, -gy, np.ones_like(gx)
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
        shade = np.clip((-0.45 * nx - 0.55 * ny + 0.70 * nz) / nlen, 0.55, 1.25)

        r = np.clip((76.0 + 46.0 * elev) * shade, 0, 255)
        g = np.clip((98.0 + 40.0 * elev) * shade, 0, 255)
        b = np.clip((70.0 + 30.0 * elev) * shade, 0, 255)
        canvas[:, :, 0] = r.astype(np.uint8)
        canvas[:, :, 1] = g.astype(np.uint8)
        canvas[:, :, 2] = b.astype(np.uint8)

    # Water bodies (centerlines / outlines)
    for wb in water or ():
        pts = getattr(wb, "points", None)
        if pts is None:
            pts = getattr(wb, "ring", None)
        if pts is None:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] >= 2:
            _draw_polyline_on_rgb(
                canvas,
                arr[:, :2],
                origin_x=origin_x,
                origin_y=origin_y,
                extent_m=extent_m,
                color=(66, 124, 174),
                radius_px=3,
            )

    # Railways
    for rw in railways or ():
        pts = getattr(rw, "points", None)
        if pts is None:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] >= 2:
            _draw_polyline_on_rgb(
                canvas,
                arr[:, :2],
                origin_x=origin_x,
                origin_y=origin_y,
                extent_m=extent_m,
                color=(72, 66, 62),
                radius_px=1,
            )

    # Road casing then fill (minor first so major roads sit on top)
    road_list = list(roads or ())
    road_rank = {
        "motorway": 5, "motorway_link": 5, "trunk": 5, "trunk_link": 5,
        "primary": 4, "primary_link": 4,
        "secondary": 3, "secondary_link": 3,
        "tertiary": 2, "tertiary_link": 2,
    }
    road_list.sort(key=lambda rd: road_rank.get(str(getattr(rd, "highway", "") or "").lower(), 1))
    for rd in road_list:
        pts = getattr(rd, "points", None)
        if pts is None:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            continue
        color, rad = _road_minimap_style(str(getattr(rd, "highway", "") or ""))
        _draw_polyline_on_rgb(
            canvas,
            arr[:, :2],
            origin_x=origin_x,
            origin_y=origin_y,
            extent_m=extent_m,
            color=(54, 56, 60),
            radius_px=rad + 1,
        )
        _draw_polyline_on_rgb(
            canvas,
            arr[:, :2],
            origin_x=origin_x,
            origin_y=origin_y,
            extent_m=extent_m,
            color=color,
            radius_px=rad,
        )

    rgba = np.empty((dim, dim, 4), dtype=np.uint8)
    rgba[:, :, :3] = canvas
    rgba[:, :, 3] = 255

    out_path = Path(level_dir) / rel_path.lstrip("/")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    tmp_path.write_bytes(encode_png_rgba(rgba))
    tmp_path.replace(out_path)
    return out_path
