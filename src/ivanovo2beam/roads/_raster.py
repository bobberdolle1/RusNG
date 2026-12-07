"""Safe Pillow facade with pure-NumPy/zlib PNG + Cyrillic bitmap fallback.

Provides drop-in ``Image``, ``ImageDraw``, and ``ImageFont`` adapters that
delegate directly to Pillow when ``PIL._imaging`` is importable, and fall back
deterministically to pure-NumPy rasterization when restricted environments
(such as Windows AppContainer venv stubs) block ``_imaging``.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from PIL import Image as _PilImage
    from PIL import ImageDraw as _PilImageDraw
    from PIL import ImageFont as _PilImageFont

    _HAS_PIL = True
except (ImportError, OSError):  # pragma: no cover - exercised under AppContainer venv
    _PilImage = None  # type: ignore[assignment]
    _PilImageDraw = None  # type: ignore[assignment]
    _PilImageFont = None  # type: ignore[assignment]
    _HAS_PIL = False


def has_pillow() -> bool:
    """Return ``True`` when the native Pillow C extension is usable."""
    return _HAS_PIL


# Compact 5x7 pixel font for ASCII + Cyrillic capital/common letters used when PIL._imagingft is unavailable.
_GLYPHS_5X7: dict[str, tuple[str, ...]] = {
    " ": (".....", ".....", ".....", ".....", ".....", ".....", "....."),
    "-": (".....", ".....", ".....", ".###.", ".....", ".....", "....."),
    ".": (".....", ".....", ".....", ".....", ".....", "..##.", "..##."),
    ",": (".....", ".....", ".....", ".....", ".....", "..#..", ".#..."),
    ":": (".....", "..#..", "..#..", ".....", "..#..", "..#..", "....."),
    "/": ("....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."),
    "+": (".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."),
    "(": ("...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."),
    ")": (".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."),
    "№": ("#.#.#", "##.##", "#.###", "#.#.#", "#.#..", "#.#.#", "#.#.#"),
    "0": (".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."),
    "1": ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": (".###.", "#...#", "....#", "..##.", ".#...", "#....", "#####"),
    "3": ("####.", "....#", "....#", ".###.", "....#", "....#", "####."),
    "4": ("#...#", "#...#", "#...#", "#####", "....#", "....#", "....#"),
    "5": ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": (".###.", "#....", "####.", "#...#", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."),
    "A": ("..#..", ".#.#.", "#...#", "#####", "#...#", "#...#", "#...#"),
    "B": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": (".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "F": ("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "M": ("#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "X": ("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "А": ("..#..", ".#.#.", "#...#", "#####", "#...#", "#...#", "#...#"),
    "Б": ("#####", "#....", "#....", "####.", "#...#", "#...#", "####."),
    "В": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "Г": ("#####", "#....", "#....", "#....", "#....", "#....", "#...."),
    "Д": ("..##.", ".#..#", ".#..#", ".#..#", "#####", "#...#", "#...#"),
    "Е": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "Ё": ("#...#", "#####", "#....", "####.", "#....", "#....", "#####"),
    "Ж": ("#.#.#", "#.#.#", ".###.", "..#..", ".###.", "#.#.#", "#.#.#"),
    "З": ("####.", "....#", "...#.", "..##.", "....#", "#...#", ".###."),
    "И": ("#...#", "#...#", "#..##", "#.#.#", "##..#", "#...#", "#...#"),
    "Й": (".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", "#...#"),
    "К": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "Л": ("..###", ".#..#", ".#..#", ".#..#", ".#..#", "#...#", "#...#"),
    "М": ("#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"),
    "Н": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "О": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "П": ("#####", "#...#", "#...#", "#...#", "#...#", "#...#", "#...#"),
    "Р": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "С": (".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."),
    "Т": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "У": ("#...#", "#...#", "#...#", ".####", "....#", "#...#", ".###."),
    "Ф": ("..#..", ".###.", "#.#.#", "#.#.#", ".###.", "..#..", "..#.."),
    "Х": ("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "Ц": ("#..#.", "#..#.", "#..#.", "#..#.", "#..#.", "#####", "....#"),
    "Ч": ("#...#", "#...#", "#...#", ".####", "....#", "....#", "....#"),
    "Ш": ("#.#.#", "#.#.#", "#.#.#", "#.#.#", "#.#.#", "#.#.#", "#####"),
    "Щ": ("#.#.#", "#.#.#", "#.#.#", "#.#.#", "#.#.#", "#####", "....#"),
    "Ъ": ("##...", ".#...", ".#...", ".###.", ".#..#", ".#..#", ".###."),
    "Ы": ("#...#", "#...#", "###.#", "#..##", "#...#", "#...#", "###.#"),
    "Ь": ("#....", "#....", "#....", "####.", "#...#", "#...#", "####."),
    "Э": ("####.", "....#", "....#", "..###", "....#", "....#", "####."),
    "Ю": ("#.##.", "#.#.#", "###.#", "#.#.#", "#.#.#", "#.#.#", "#.##."),
    "Я": (".####", "#...#", "#...#", ".####", "..#.#", ".#..#", "#...#"),
}


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _encode_png(arr: np.ndarray, mode: str) -> bytes:
    if mode == "L":
        arr_u8 = np.ascontiguousarray(arr.reshape(arr.shape[0], arr.shape[1]), dtype=np.uint8)
        color_type = 0
    elif mode == "RGB":
        arr_u8 = np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
        color_type = 2
    else:
        arr_u8 = np.ascontiguousarray(arr[..., :4], dtype=np.uint8)
        color_type = 6
    h, w = arr_u8.shape[0], arr_u8.shape[1]
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    raw = b"".join(b"\x00" + arr_u8[row].tobytes() for row in range(h))
    idat = zlib.compress(raw, level=6)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def _normalize_fill(fill: Any, mode: str) -> np.ndarray:
    if fill is None:
        return np.zeros(4 if mode == "RGBA" else (3 if mode == "RGB" else 1), dtype=np.uint8)
    if isinstance(fill, (int, float)):
        v = int(np.clip(fill, 0, 255))
        if mode == "L":
            return np.array([v], dtype=np.uint8)
        if mode == "RGB":
            return np.array([v, v, v], dtype=np.uint8)
        return np.array([v, v, v, 255], dtype=np.uint8)
    seq = [int(np.clip(c, 0, 255)) for c in fill]
    if mode == "L":
        return np.array([seq[0]], dtype=np.uint8)
    if mode == "RGB":
        return np.array(seq[:3], dtype=np.uint8)
    if len(seq) == 3:
        seq.append(255)
    return np.array(seq[:4], dtype=np.uint8)


class _CompatResampling:
    NEAREST = 0
    BILINEAR = 2
    LANCZOS = 1


@dataclass(slots=True)
class CompatFont:
    """Minimal fallback font carrying pixel height."""

    size: int = 16


class CompatImage:
    """Pure-NumPy drop-in subset of ``PIL.Image.Image``."""

    def __init__(self, mode: str, size: tuple[int, int], data: np.ndarray) -> None:
        self.mode = mode
        self.size = (int(size[0]), int(size[1]))
        self._data = data

    def __enter__(self) -> CompatImage:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        arr = self._data
        if dtype is not None:
            arr = arr.astype(dtype)
        return arr.copy() if copy else arr

    def convert(self, mode: str) -> CompatImage:
        if mode == self.mode:
            return CompatImage(mode, self.size, self._data.copy())
        h, w = self._data.shape[:2]
        if mode == "RGBA":
            if self.mode == "RGB":
                out = np.dstack((self._data, np.full((h, w), 255, dtype=np.uint8)))
            else:
                out = np.dstack((self._data, self._data, self._data, np.full((h, w), 255, dtype=np.uint8)))
            return CompatImage("RGBA", (w, h), out)
        if mode == "RGB":
            if self.mode == "RGBA":
                return CompatImage("RGB", (w, h), self._data[..., :3].copy())
            out = np.dstack((self._data, self._data, self._data))
            return CompatImage("RGB", (w, h), out)
        if self.mode in {"RGB", "RGBA"}:
            lum = (0.299 * self._data[..., 0] + 0.587 * self._data[..., 1] + 0.114 * self._data[..., 2]).astype(np.uint8)
            return CompatImage("L", (w, h), lum)
        return CompatImage("L", (w, h), self._data.copy())

    def resize(self, size: tuple[int, int], resample: Any = None) -> CompatImage:  # noqa: ARG002
        new_w, new_h = max(1, int(size[0])), max(1, int(size[1]))
        old_h, old_w = self._data.shape[:2]
        ys = np.clip((np.arange(new_h) + 0.5) * (old_h / new_h) - 0.5, 0.0, max(0, old_h - 1))
        xs = np.clip((np.arange(new_w) + 0.5) * (old_w / new_w) - 0.5, 0.0, max(0, old_w - 1))
        y0 = np.floor(ys).astype(np.int32)
        x0 = np.floor(xs).astype(np.int32)
        y1 = np.minimum(y0 + 1, old_h - 1)
        x1 = np.minimum(x0 + 1, old_w - 1)
        wy = (ys - y0).astype(np.float32)[:, None]
        wx = (xs - x0).astype(np.float32)[None, :]
        src = self._data.astype(np.float32)
        if src.ndim == 2:
            v = (
                src[np.ix_(y0, x0)] * (1.0 - wy) * (1.0 - wx)
                + src[np.ix_(y0, x1)] * (1.0 - wy) * wx
                + src[np.ix_(y1, x0)] * wy * (1.0 - wx)
                + src[np.ix_(y1, x1)] * wy * wx
            )
            return CompatImage(self.mode, (new_w, new_h), np.clip(np.rint(v), 0, 255).astype(np.uint8))
        wy3 = wy[..., None]
        wx3 = wx[..., None]
        v = (
            src[y0[:, None], x0[None, :], :] * (1.0 - wy3) * (1.0 - wx3)
            + src[y0[:, None], x1[None, :], :] * (1.0 - wy3) * wx3
            + src[y1[:, None], x0[None, :], :] * wy3 * (1.0 - wx3)
            + src[y1[:, None], x1[None, :], :] * wy3 * wx3
        )
        return CompatImage(self.mode, (new_w, new_h), np.clip(np.rint(v), 0, 255).astype(np.uint8))

    def paste(self, im: CompatImage, box: tuple[int, int] = (0, 0)) -> None:
        x0, y0 = int(box[0]), int(box[1])
        src_img = im.convert(self.mode) if im.mode != self.mode else im
        sh, sw = src_img._data.shape[:2]
        dh, dw = self._data.shape[:2]
        x1 = min(dw, x0 + sw)
        y1 = min(dh, y0 + sh)
        sx0 = max(0, -x0)
        sy0 = max(0, -y0)
        dx0 = max(0, x0)
        dy0 = max(0, y0)
        if x1 > dx0 and y1 > dy0:
            self._data[dy0:y1, dx0:x1] = src_img._data[sy0 : sy0 + (y1 - dy0), sx0 : sx0 + (x1 - dx0)]

    def getpixel(self, xy: tuple[int, int]) -> Any:
        x, y = int(xy[0]), int(xy[1])
        val = self._data[y, x]
        return int(val) if self.mode == "L" else tuple(int(c) for c in val)

    def save(self, fp: str | Path, format: str | None = None, **kwargs: Any) -> None:  # noqa: A002, ARG002
        out = Path(fp)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(_encode_png(self._data, self.mode))


class CompatDraw:
    """Vectorized pure-NumPy subset of ``PIL.ImageDraw.ImageDraw``."""

    def __init__(self, image: CompatImage) -> None:
        self.image = image

    def _paint_mask(self, x0: int, y0: int, x1: int, y1: int, mask: np.ndarray, color: np.ndarray) -> None:
        if not mask.any():
            return
        if self.image.mode == "L":
            region = self.image._data[y0:y1, x0:x1]
            region[mask] = color[0]
        else:
            region = self.image._data[y0:y1, x0:x1]
            region[mask] = color

    def rectangle(self, xy: Any, fill: Any = None, outline: Any = None, width: int = 1) -> None:
        if len(xy) == 2:
            (ax, ay), (bx, by) = xy
        else:
            ax, ay, bx, by = xy
        h, w = self.image._data.shape[:2]
        x0 = max(0, int(math.floor(min(ax, bx))))
        x1 = min(w, int(math.ceil(max(ax, bx))) + 1)
        y0 = max(0, int(math.floor(min(ay, by))))
        y1 = min(h, int(math.ceil(max(ay, by))) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        if fill is not None:
            col = _normalize_fill(fill, self.image.mode)
            if self.image.mode == "L":
                self.image._data[y0:y1, x0:x1] = col[0]
            else:
                self.image._data[y0:y1, x0:x1] = col
        if outline is not None and width > 0:
            oc = _normalize_fill(outline, self.image.mode)
            bw = int(width)
            for rx0, ry0, rx1, ry1 in (
                (x0, y0, x1, min(y1, y0 + bw)),
                (x0, max(y0, y1 - bw), x1, y1),
                (x0, y0, min(x1, x0 + bw), y1),
                (max(x0, x1 - bw), y0, x1, y1),
            ):
                if rx1 > rx0 and ry1 > ry0:
                    self.image._data[ry0:ry1, rx0:rx1] = oc[0] if self.image.mode == "L" else oc

    def rounded_rectangle(
        self,
        xy: Any,
        radius: float = 0.0,
        fill: Any = None,
        outline: Any = None,
        width: int = 1,
    ) -> None:
        self.rectangle(xy, fill=fill, outline=outline, width=width)

    def ellipse(self, xy: Any, fill: Any = None, outline: Any = None, width: int = 1) -> None:
        if len(xy) == 2:
            (ax, ay), (bx, by) = xy
        else:
            ax, ay, bx, by = xy
        h, w = self.image._data.shape[:2]
        cx, cy = 0.5 * (ax + bx), 0.5 * (ay + by)
        rx = max(0.5, 0.5 * abs(bx - ax))
        ry = max(0.5, 0.5 * abs(by - ay))
        x0 = max(0, int(math.floor(min(ax, bx))) - 1)
        x1 = min(w, int(math.ceil(max(ax, bx))) + 2)
        y0 = max(0, int(math.floor(min(ay, by))) - 1)
        y1 = min(h, int(math.ceil(max(ay, by))) + 2)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        norm = ((xx + 0.5 - cx) / rx) ** 2 + ((yy + 0.5 - cy) / ry) ** 2
        if fill is not None:
            self._paint_mask(x0, y0, x1, y1, norm <= 1.0, _normalize_fill(fill, self.image.mode))
        if outline is not None and width > 0:
            irx = max(0.1, rx - width)
            iry = max(0.1, ry - width)
            inner = ((xx + 0.5 - cx) / irx) ** 2 + ((yy + 0.5 - cy) / iry) ** 2
            self._paint_mask(x0, y0, x1, y1, (norm <= 1.0) & (inner >= 1.0), _normalize_fill(outline, self.image.mode))

    def polygon(self, xy: Any, fill: Any = None, outline: Any = None, width: int = 1) -> None:
        pts = [(float(p[0]), float(p[1])) for p in xy]
        if len(pts) < 3:
            return
        h, w = self.image._data.shape[:2]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0 = max(0, int(math.floor(min(xs))) - 1)
        x1 = min(w, int(math.ceil(max(xs))) + 2)
        y0 = max(0, int(math.floor(min(ys))) - 1)
        y1 = min(h, int(math.ceil(max(ys))) + 2)
        if x1 <= x0 or y1 <= y0:
            return
        if fill is not None:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            px = xx.astype(np.float64) + 0.5
            py = yy.astype(np.float64) + 0.5
            inside = np.zeros(px.shape, dtype=bool)
            j = len(pts) - 1
            for i in range(len(pts)):
                xi, yi = pts[i]
                xj, yj = pts[j]
                cond = (yi > py) != (yj > py)
                denom = (yj - yi) if abs(yj - yi) > 1e-12 else 1e-12
                x_int = (xj - xi) * (py - yi) / denom + xi
                inside ^= cond & (px < x_int)
                j = i
            self._paint_mask(x0, y0, x1, y1, inside, _normalize_fill(fill, self.image.mode))
        if outline is not None:
            self.line(pts + [pts[0]], fill=outline, width=width)

    def line(self, xy: Any, fill: Any = None, width: int = 1) -> None:
        pts = [(float(p[0]), float(p[1])) for p in xy]
        if len(pts) < 2 or fill is None:
            return
        h, w = self.image._data.shape[:2]
        col = _normalize_fill(fill, self.image.mode)
        r = max(0.5, 0.5 * float(width))
        r2 = r * r
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            x0 = max(0, int(math.floor(min(ax, bx) - r - 1)))
            x1 = min(w, int(math.ceil(max(ax, bx) + r + 1)))
            y0 = max(0, int(math.floor(min(ay, by) - r - 1)))
            y1 = min(h, int(math.ceil(max(ay, by) + r + 1)))
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            dx, dy = bx - ax, by - ay
            len2 = dx * dx + dy * dy
            if len2 <= 1e-9:
                dist2 = (xx + 0.5 - ax) ** 2 + (yy + 0.5 - ay) ** 2
            else:
                t = np.clip(((xx + 0.5 - ax) * dx + (yy + 0.5 - ay) * dy) / len2, 0.0, 1.0)
                dist2 = (xx + 0.5 - (ax + t * dx)) ** 2 + (yy + 0.5 - (ay + t * dy)) ** 2
            self._paint_mask(x0, y0, x1, y1, dist2 <= r2, col)

    def textbbox(self, xy: tuple[float, float], text: str, font: Any = None) -> tuple[int, int, int, int]:
        sz = max(8, int(getattr(font, "size", 16)))
        scale = max(1.0, sz / 7.0)
        n = max(1, len(text))
        w = int(round((n * 6 - 1) * scale))
        h = int(round(7 * scale))
        x0, y0 = int(round(xy[0])), int(round(xy[1]))
        return (x0, y0, x0 + w, y0 + h)

    def text(self, xy: tuple[float, float], text: str, font: Any = None, fill: Any = None) -> None:
        sz = max(8, int(getattr(font, "size", 16)))
        scale = max(1, int(round(sz / 7.0)))
        col = _normalize_fill(fill, self.image.mode)
        h_img, w_img = self.image._data.shape[:2]
        cx = int(round(xy[0]))
        cy = int(round(xy[1]))
        for ch in text:
            rows = _GLYPHS_5X7.get(ch.upper(), _GLYPHS_5X7.get(ch, ("#####", "#...#", "#...#", "#...#", "#...#", "#...#", "#####")))
            for r_idx, row_str in enumerate(rows):
                py0 = cy + r_idx * scale
                py1 = min(h_img, py0 + scale)
                if py1 <= 0 or py0 >= h_img:
                    continue
                for c_idx, cell in enumerate(row_str):
                    if cell != "#":
                        continue
                    px0 = cx + c_idx * scale
                    px1 = min(w_img, px0 + scale)
                    if px1 <= 0 or px0 >= w_img:
                        continue
                    self.image._data[max(0, py0) : py1, max(0, px0) : px1] = (
                        col[0] if self.image.mode == "L" else col
                    )
            cx += 6 * scale


import math  # noqa: E402


class _ImageNamespace:
    Image = _PilImage.Image if _HAS_PIL else CompatImage
    Resampling = _PilImage.Resampling if _HAS_PIL else _CompatResampling

    @staticmethod
    def new(mode: str, size: tuple[int, int], color: Any = 0) -> Any:
        if _HAS_PIL:
            return _PilImage.new(mode, size, color)
        w, h = int(size[0]), int(size[1])
        c = _normalize_fill(color, mode)
        if mode == "L":
            arr = np.full((h, w), c[0], dtype=np.uint8)
        else:
            arr = np.broadcast_to(c, (h, w, len(c))).copy()
        return CompatImage(mode, (w, h), arr)

    @staticmethod
    def fromarray(obj: np.ndarray, mode: str | None = None) -> Any:
        if _HAS_PIL:
            return _PilImage.fromarray(obj, mode=mode)
        arr = np.asarray(obj, dtype=np.uint8)
        inferred = mode or ("L" if arr.ndim == 2 else ("RGB" if arr.shape[-1] == 3 else "RGBA"))
        return CompatImage(inferred, (arr.shape[1], arr.shape[0]), arr.copy())

    @staticmethod
    def open(fp: str | Path) -> Any:
        if _HAS_PIL:
            return _PilImage.open(fp)
        from ivanovo2beam.assets.texture_cook import read_png_rgba

        p = Path(fp)
        arr = read_png_rgba(p)
        # Preserve native mode ("L" vs "RGBA") matching PNG IHDR color_type when PIL is absent.
        raw_head = p.read_bytes()[:26]
        if len(raw_head) >= 26 and raw_head[:8] == b"\x89PNG\r\n\x1a\n" and raw_head[25] == 0:
            return CompatImage("L", (arr.shape[1], arr.shape[0]), arr[..., 0].copy())
        return CompatImage("RGBA", (arr.shape[1], arr.shape[0]), arr)


class _ImageDrawNamespace:
    ImageDraw = _PilImageDraw.ImageDraw if _HAS_PIL else CompatDraw

    @staticmethod
    def Draw(im: Any) -> Any:  # noqa: N802 - Pillow API parity
        if _HAS_PIL:
            return _PilImageDraw.Draw(im)
        return CompatDraw(im)


class _ImageFontNamespace:
    ImageFont = _PilImageFont.ImageFont if _HAS_PIL else CompatFont
    FreeTypeFont = _PilImageFont.FreeTypeFont if _HAS_PIL else CompatFont

    @staticmethod
    def truetype(font: str, size: int = 10) -> Any:
        if _HAS_PIL:
            return _PilImageFont.truetype(font, size=size)
        return CompatFont(size=size)

    @staticmethod
    def load_default(size: int | None = None) -> Any:
        if _HAS_PIL:
            return _PilImageFont.load_default() if size is None else _PilImageFont.load_default(size=size)
        return CompatFont(size=size or 16)


Image = _ImageNamespace
ImageDraw = _ImageDrawNamespace
ImageFont = _ImageFontNamespace
