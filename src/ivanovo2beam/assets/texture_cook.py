"""Texture cooking, mipmapping, BC7 DDS encoding, and SHA-256 ArtifactCache.

Design
------
- **ArtifactCache**: SHA-256 content-addressed staging cache (reusing the
  ``ccd2beam`` clean-room pattern: hashes source file bytes, parameters, and
  converter version; writes completion records atomically outside packaging).
- **BC7 DDS Cooking**: Uses ``ispc-texcomp`` when installed to encode
  ``BC7_UNORM`` (``DXGI_FORMAT = 98``) DDS textures with complete mip chains
  (partition-box filtering + unit-vector re-normalization on normal maps).
- **Safe Fallback**: When ``ispc-texcomp`` or ``PIL._imaging`` is unavailable
  (e.g. CI or restricted sandboxes), cleanly falls back to either mipmapped
  uncompressed ``R8G8B8A8_UNORM`` (``DXGI_FORMAT = 28``) DDS or deterministic
  PNG staging using pure NumPy + ``zlib``.
"""

from __future__ import annotations

import binascii
import hashlib
import json
import os
import shutil
import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DXGI_FORMAT_R8G8B8A8_UNORM = 28
DXGI_FORMAT_BC5_UNORM = 83
DXGI_FORMAT_BC7_UNORM = 98

_CACHE_SCHEMA_VERSION = 1
_CHUNK_BYTES = 1024 * 1024


class TextureCookError(RuntimeError):
    """Raised when texture decoding or cooking fails."""


@dataclass(frozen=True, slots=True)
class CookedTextureResult:
    """Outcome of staging/cooking a single texture."""

    source_path: Path
    output_path: Path
    codec: str
    width: int
    height: int
    mip_count: int
    reused_from_cache: bool
    source_sha256: str
    output_sha256: str


# ---------------------------------------------------------------------------
# SHA-256 Content-Addressed ArtifactCache
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of ``path`` in streaming 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


class ArtifactCache:
    """Content-addressed SHA-256 staging cache for deterministic builds."""

    def __init__(self, cache_dir: str | Path, stats: dict[str, int] | None = None) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        self.records_dir = self.cache_dir / "records"
        self.blobs_dir = self.cache_dir / "blobs"
        self.records_dir.mkdir(parents=True, exist_ok=True)
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.stats = stats if stats is not None else {}
        for k in ("hits", "misses", "bytes_reused", "bytes_written"):
            self.stats.setdefault(f"artifact_cache_{k}", 0)

    def _bump(self, name: str, delta: int = 1) -> None:
        key = f"artifact_cache_{name}"
        self.stats[key] = self.stats.get(key, 0) + delta

    def cache_key(
        self,
        sources: dict[str, Path],
        parameters: dict[str, Any],
        output_name: str,
    ) -> tuple[str, dict[str, str]]:
        src_hashes = {name: sha256_file(Path(p)) for name, p in sorted(sources.items())}
        payload = {
            "schema": _CACHE_SCHEMA_VERSION,
            "sources": src_hashes,
            "parameters": parameters,
            "output_name": output_name,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest(), src_hashes

    def get_or_produce(
        self,
        *,
        sources: dict[str, Path],
        parameters: dict[str, Any],
        destination: Path,
        producer: Callable[[Path], dict[str, Any] | None],
    ) -> tuple[bool, dict[str, Any], str]:
        """Return ``(cache_hit, metadata, output_sha256)`` for ``destination``."""
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        key, src_hashes = self.cache_key(sources, parameters, destination.name)
        record_path = self.records_dir / f"{key}.json"
        blob_path = self.blobs_dir / f"{key}{destination.suffix.lower()}"

        if record_path.is_file() and blob_path.is_file():
            try:
                rec = json.loads(record_path.read_text(encoding="utf-8"))
                expected_sha = rec.get("output_sha256", "")
                if expected_sha and sha256_file(blob_path) == expected_sha:
                    shutil.copyfile(blob_path, destination)
                    self._bump("hits", 1)
                    self._bump("bytes_reused", blob_path.stat().st_size)
                    return True, rec.get("meta") or {}, expected_sha
            except (OSError, ValueError):
                pass

        tmp_dest = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
        try:
            meta = producer(tmp_dest) or {}
            if not tmp_dest.is_file() or tmp_dest.stat().st_size == 0:
                raise TextureCookError(f"producer failed to write non-empty output: {destination}")
            out_sha = sha256_file(tmp_dest)
            out_size = tmp_dest.stat().st_size
            tmp_blob = blob_path.with_name(f".{blob_path.name}.{os.getpid()}.tmp")
            shutil.copyfile(tmp_dest, tmp_blob)
            tmp_blob.replace(blob_path)
            tmp_dest.replace(destination)
        except Exception:
            if tmp_dest.exists():
                tmp_dest.unlink(missing_ok=True)
            raise

        record = {
            "schema": _CACHE_SCHEMA_VERSION,
            "sources": src_hashes,
            "parameters": parameters,
            "output_sha256": out_sha,
            "meta": meta,
        }
        tmp_rec = record_path.with_name(f".{record_path.name}.{os.getpid()}.tmp")
        tmp_rec.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
        tmp_rec.replace(record_path)

        self._bump("misses", 1)
        self._bump("bytes_written", out_size)
        return False, meta, out_sha


# ---------------------------------------------------------------------------
# Pure-NumPy PNG Codec & Mip Chain Filtering
# ---------------------------------------------------------------------------


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def read_png_rgba(path: Path) -> np.ndarray:
    """Decode an 8-bit PNG into an ``(H, W, 4)`` uint8 RGBA array (pure NumPy)."""
    blob = path.read_bytes()
    if blob[:8] != b"\x89PNG\r\n\x1a\n":
        raise TextureCookError(f"{path}: invalid PNG signature")

    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_parts: list[bytes] = []
    palette: np.ndarray | None = None
    trns: bytes | None = None

    while pos + 8 <= len(blob):
        length = struct.unpack_from(">I", blob, pos)[0]
        ctype = blob[pos + 4 : pos + 8]
        data = blob[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _comp, _flt, interlace = struct.unpack(">IIBBBBB", data)
        elif ctype == b"PLTE":
            palette = np.frombuffer(data, dtype=np.uint8).reshape((-1, 3))
        elif ctype == b"tRNS":
            trns = data
        elif ctype == b"IDAT":
            idat_parts.append(data)
        elif ctype == b"IEND":
            break

    if bit_depth != 8 or interlace != 0:
        raise TextureCookError(f"{path}: unsupported PNG bit_depth={bit_depth}, interlace={interlace}")
    spp = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type)
    if spp is None:
        raise TextureCookError(f"{path}: unsupported PNG color_type={color_type}")

    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * spp
    expected_len = height * (stride + 1)
    if len(raw) < expected_len:
        raise TextureCookError(f"{path}: truncated PNG IDAT stream")

    buf = np.frombuffer(raw[:expected_len], dtype=np.uint8).reshape((height, stride + 1))
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)

    for y in range(height):
        ftype = int(buf[y, 0])
        scan = buf[y, 1:].astype(np.int32)
        if ftype == 0:
            row = scan
        elif ftype == 1:
            row = scan.copy()
            for x in range(spp, stride):
                row[x] = (row[x] + row[x - spp]) & 0xFF
        elif ftype == 2:
            row = (scan + prev.astype(np.int32)) & 0xFF
        elif ftype == 3:
            row = scan.copy()
            prev_i = prev.astype(np.int32)
            for x in range(stride):
                left = int(row[x - spp]) if x >= spp else 0
                row[x] = (row[x] + ((left + int(prev_i[x])) >> 1)) & 0xFF
        elif ftype == 4:
            row = scan.copy()
            prev_i = prev.astype(np.int32)
            for x in range(stride):
                a = int(row[x - spp]) if x >= spp else 0
                b = int(prev_i[x])
                c = int(prev_i[x - spp]) if x >= spp else 0
                row[x] = (row[x] + _paeth_predictor(a, b, c)) & 0xFF
        else:
            raise TextureCookError(f"{path}: unknown PNG filter {ftype}")
        out_row = row.astype(np.uint8)
        out[y] = out_row
        prev = out_row

    if color_type == 6:
        return out.reshape((height, width, 4))
    if color_type == 2:
        rgb = out.reshape((height, width, 3))
        alpha = np.full((height, width, 1), 255, dtype=np.uint8)
        return np.concatenate((rgb, alpha), axis=-1)
    if color_type == 0:
        g = out.reshape((height, width, 1))
        return np.concatenate((g, g, g, np.full((height, width, 1), 255, dtype=np.uint8)), axis=-1)
    if color_type == 4:
        ga = out.reshape((height, width, 2))
        g = ga[..., :1]
        a = ga[..., 1:2]
        return np.concatenate((g, g, g, a), axis=-1)
    # Indexed color_type == 3
    assert palette is not None
    idx = out.reshape((height, width))
    rgb = palette[idx]
    if trns is not None:
        a_lut = np.full(len(palette), 255, dtype=np.uint8)
        a_lut[: len(trns)] = np.frombuffer(trns[: len(palette)], dtype=np.uint8)
        alpha = a_lut[idx][..., None]
    else:
        alpha = np.full((height, width, 1), 255, dtype=np.uint8)
    return np.concatenate((rgb, alpha), axis=-1)


def encode_png_rgba(rgba: np.ndarray) -> bytes:
    """Encode an ``(H, W, 4)`` uint8 RGBA array as deterministic PNG bytes."""
    arr = np.asarray(rgba, dtype=np.uint8)
    height, width, channels = arr.shape
    if channels != 4:
        raise ValueError(f"expected (H, W, 4), got {arr.shape}")
    scanlines = np.empty((height, width * 4 + 1), dtype=np.uint8)
    scanlines[:, 0] = 0
    scanlines[:, 1:] = arr.reshape((height, width * 4))

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = binascii.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(scanlines.tobytes(), level=6))
        + _chunk(b"IEND", b"")
    )


def decode_image_rgba(path: Path) -> np.ndarray:
    """Load an image into ``(H, W, 4)`` uint8 RGBA using Pillow or pure-NumPy PNG."""
    if path.suffix.lower() == ".png":
        try:
            return read_png_rgba(path)
        except Exception:
            pass
    try:
        from PIL import Image

        with Image.open(path) as img:
            return np.asarray(img.convert("RGBA"), dtype=np.uint8)
    except Exception as exc:
        raise TextureCookError(f"cannot decode texture {path}: {exc}") from exc


def mip_dimensions(width: int, height: int) -> list[tuple[int, int]]:
    """Return full mip chain dimensions down to ``1x1``."""
    if width < 1 or height < 1:
        raise ValueError("texture dimensions must be positive")
    dims = [(width, height)]
    while width > 1 or height > 1:
        width = max(1, width // 2)
        height = max(1, height // 2)
        dims.append((width, height))
    return dims


def _unit_vectors(rgb: np.ndarray) -> np.ndarray:
    vectors = rgb.astype(np.float32) * (2.0 / 255.0) - 1.0
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    safe = lengths > 1e-8
    return np.where(safe, vectors / np.where(safe, lengths, 1.0), np.array([0.0, 0.0, 1.0], dtype=np.float32))


def next_mip_rgba(rgba: np.ndarray, *, normal: bool = False) -> np.ndarray:
    """Partition-box downsample ``rgba`` by 2x, renormalizing normal map vectors."""
    height, width, _ = rgba.shape
    out_w = max(1, width // 2)
    out_h = max(1, height // 2)
    x_edges = np.arange(out_w + 1, dtype=np.int64) * width // out_w
    y_edges = np.arange(out_h + 1, dtype=np.int64) * height // out_h

    values = rgba.astype(np.float32)
    if normal:
        values[..., :3] = _unit_vectors(rgba[..., :3])

    sums = np.add.reduceat(values, y_edges[:-1], axis=0)
    sums = np.add.reduceat(sums, x_edges[:-1], axis=1)
    weights = (np.diff(y_edges)[:, None] * np.diff(x_edges)[None, :])[..., None].astype(np.float32)
    avg = sums / weights

    if normal:
        vecs = avg[..., :3]
        lengths = np.linalg.norm(vecs, axis=-1, keepdims=True)
        safe = lengths > 1e-8
        vecs = np.where(safe, vecs / np.where(safe, lengths, 1.0), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        avg[..., :3] = (vecs + 1.0) * 127.5

    return np.clip(np.rint(avg), 0, 255).astype(np.uint8)


def build_dds_dx10_header(
    width: int,
    height: int,
    mip_count: int,
    *,
    dxgi_format: int,
) -> bytes:
    """Construct a DDS + DX10 header (``DDS_ALPHA_MODE_STRAIGHT``)."""
    if dxgi_format in (DXGI_FORMAT_BC5_UNORM, DXGI_FORMAT_BC7_UNORM):
        pitch_or_linear = ((width + 3) // 4) * ((height + 3) // 4) * 16
        flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000  # LINEARSIZE
    else:
        pitch_or_linear = width * 4
        flags = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000  # PITCH
    caps = 0x1000
    if mip_count > 1:
        flags |= 0x20000
        caps |= 0x8 | 0x400000
    words = [124, flags, height, width, pitch_or_linear, 0, mip_count]
    words += [0] * 11
    words += [32, 0x4, int.from_bytes(b"DX10", "little"), 0, 0, 0, 0, 0]
    words += [caps, 0, 0, 0, 0]
    # DX10: dxgiFormat, resourceDimension=TEXTURE2D(3), miscFlag=0, arraySize=1, miscFlags2=STRAIGHT(1)
    return b"DDS " + struct.pack("<31I", *words) + struct.pack("<5I", dxgi_format, 3, 0, 1, 1)


def _pad_to_multiple_of_4(rgba: np.ndarray) -> np.ndarray:
    h, w, _ = rgba.shape
    pad_h = (4 - (h % 4)) % 4
    pad_w = (4 - (w % 4)) % 4
    if pad_h == 0 and pad_w == 0:
        return rgba
    return np.pad(rgba, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")


def encode_bc7_dds_bytes(
    rgba: np.ndarray,
    *,
    normal: bool = False,
) -> tuple[bytes, int]:
    """Encode full-mip ``BC7_UNORM`` DDS bytes via ``ispc-texcomp``."""
    import ispc_texcomp  # type: ignore[import-not-found]

    settings = ispc_texcomp.BC7EncSettings.from_profile("alpha_basic")
    h, w, _ = rgba.shape
    dims = mip_dimensions(w, h)
    chunks = [build_dds_dx10_header(w, h, len(dims), dxgi_format=DXGI_FORMAT_BC7_UNORM)]
    cur = np.ascontiguousarray(rgba, dtype=np.uint8)
    for idx, (_mw, _mh) in enumerate(dims):
        padded = np.ascontiguousarray(_pad_to_multiple_of_4(cur), dtype=np.uint8)
        ph, pw, _ = padded.shape
        surface = ispc_texcomp.RGBASurface(padded.tobytes(), int(pw), int(ph), int(pw) * 4)
        chunks.append(bytes(ispc_texcomp.compress_blocks_bc7(surface, settings)))
        if idx + 1 < len(dims):
            cur = next_mip_rgba(cur, normal=normal)
    return b"".join(chunks), len(dims)


def encode_rgba8_dds_bytes(
    rgba: np.ndarray,
    *,
    normal: bool = False,
) -> tuple[bytes, int]:
    """Encode full-mip uncompressed ``R8G8B8A8_UNORM`` DDS bytes (pure NumPy fallback)."""
    h, w, _ = rgba.shape
    dims = mip_dimensions(w, h)
    chunks = [build_dds_dx10_header(w, h, len(dims), dxgi_format=DXGI_FORMAT_R8G8B8A8_UNORM)]
    cur = np.ascontiguousarray(rgba, dtype=np.uint8)
    for idx, (_mw, _mh) in enumerate(dims):
        chunks.append(cur.tobytes())
        if idx + 1 < len(dims):
            cur = next_mip_rgba(cur, normal=normal)
    return b"".join(chunks), len(dims)


def is_ispc_texcomp_available() -> bool:
    """Return True when ``ispc-texcomp`` can be imported and initialized."""
    try:
        import ispc_texcomp  # type: ignore[import-not-found]

        _ = ispc_texcomp.BC7EncSettings.from_profile("alpha_basic")
        return True
    except Exception:
        return False


def resolve_seasonal_texture_path(src_path: Path, season: str | None) -> Path:
    """Resolve an optional seasonal DDS override without mutating summer assets.

    Supports both CCD's ``(season)_<filename>`` sibling convention and
    subdirectory overlays ``<parent>/<season>/<filename>``. Falls back cleanly
    to ``src_path`` when ``season`` is ``None``/``"summer"`` or no override exists.
    """
    src = Path(src_path)
    if not season:
        return src
    s_low = season.strip().lower()
    if not s_low or s_low == "summer":
        return src

    for cand in (
        src.with_name(f"({s_low})_{src.name}"),
        src.parent / s_low / src.name,
    ):
        if cand.is_file():
            return cand
        parent = cand.parent
        if parent.is_dir():
            target_low = cand.name.lower()
            try:
                for child in parent.iterdir():
                    if child.name.lower() == target_low and child.is_file():
                        return child
            except OSError:
                continue
    return src


def cook_texture(
    src_path: Path,
    dest_dir: Path,
    *,
    cook_bc7_dds: bool = True,
    normal: bool = False,
    fallback: str = "png",
    cache: ArtifactCache | None = None,
    season: str | None = None,
) -> CookedTextureResult:
    """Stage or cook ``src_path`` into ``dest_dir``.

    - Existing ``.dds`` sources are copied verbatim (never lossily re-encoded).
    - Non-DDS sources use ``ispc-texcomp`` BC7_UNORM DDS when available and
      ``cook_bc7_dds=True``, or fall back safely to ``rgba8_dds`` or ``png``.
    - When ``season`` is provided (``autumn``/``winter``/``spring``), uses a
      matching seasonal texture override if present.
    """
    src = resolve_seasonal_texture_path(Path(src_path), season)
    if not src.is_file():
        raise FileNotFoundError(f"source texture not found: {src}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_file(src)

    if src.suffix.lower() == ".dds":
        out_path = dest_dir / src.name
        if cache is not None:
            def _copy_dds(tmp: Path) -> dict[str, Any]:
                shutil.copyfile(src, tmp)
                return {"codec": "dds_passthrough"}

            hit, _, out_sha = cache.get_or_produce(
                sources={"texture": src},
                parameters={"mode": "dds_passthrough"},
                destination=out_path,
                producer=_copy_dds,
            )
        else:
            shutil.copyfile(src, out_path)
            hit = False
            out_sha = src_sha
        return CookedTextureResult(
            source_path=src,
            output_path=out_path,
            codec="dds_passthrough",
            width=0,
            height=0,
            mip_count=1,
            reused_from_cache=hit,
            source_sha256=src_sha,
            output_sha256=out_sha,
        )

    use_bc7 = bool(cook_bc7_dds and is_ispc_texcomp_available())
    if use_bc7:
        target_ext = ".dds"
        mode = "bc7_ispc"
    elif cook_bc7_dds and fallback == "rgba8_dds":
        target_ext = ".dds"
        mode = "rgba8_dds_fallback"
    else:
        target_ext = ".png"
        mode = "png_fallback"

    out_path = dest_dir / f"{src.stem}{target_ext}"
    params = {"mode": mode, "normal": bool(normal)}

    def _png_dimensions(path: Path) -> tuple[int, int]:
        with path.open("rb") as fh:
            hdr = fh.read(24)
        if len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR":
            w, h = struct.unpack(">II", hdr[16:24])
            return int(w), int(h)
        return 0, 0

    def _produce(tmp: Path) -> dict[str, Any]:
        if mode == "png_fallback":
            if src.suffix.lower() == ".png":
                shutil.copyfile(src, tmp)
                w, h = _png_dimensions(src)
                return {"codec": mode, "width": w, "height": h, "mip_count": 1}
            rgba = decode_image_rgba(src)
            h, w, _ = rgba.shape
            tmp.write_bytes(encode_png_rgba(rgba))
            return {"codec": mode, "width": w, "height": h, "mip_count": 1}

        rgba = decode_image_rgba(src)
        h, w, _ = rgba.shape
        if mode == "bc7_ispc":
            blob, mips = encode_bc7_dds_bytes(rgba, normal=normal)
        else:
            blob, mips = encode_rgba8_dds_bytes(rgba, normal=normal)
        tmp.write_bytes(blob)
        return {"codec": mode, "width": w, "height": h, "mip_count": mips}

    if cache is not None:
        hit, meta, out_sha = cache.get_or_produce(
            sources={"texture": src},
            parameters=params,
            destination=out_path,
            producer=_produce,
        )
    else:
        meta = _produce(out_path)
        hit = False
        out_sha = sha256_file(out_path)

    return CookedTextureResult(
        source_path=src,
        output_path=out_path,
        codec=str(meta.get("codec", mode)),
        width=int(meta.get("width", 0)),
        height=int(meta.get("height", 0)),
        mip_count=int(meta.get("mip_count", 1)),
        reused_from_cache=hit,
        source_sha256=src_sha,
        output_sha256=out_sha,
    )
