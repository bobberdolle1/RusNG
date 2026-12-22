"""Procedural Russian GOST R 52290 road signage (P4) and dynamic Cyrillic plates (P5).

Clean-room implementation synthesizing:
1. **P4 GOST R 52290 Sign Library:**
   - Single shared ``2048x2048`` PBR icon atlas (baseColor, roughness, metallic)
     covering priority (``2.1``, ``2.3.1..2.3.3``, ``2.4``, ``2.5``), speed &
     prohibition (``3.1``, ``3.20``, ``3.21``, ``3.22``, ``3.24`` ``20..90``,
     ``3.25``, ``3.27``), mandatory & roundabout (``4.1.1..4.1.6``, ``4.2.1/4.2.2``,
     ``4.3``), special regulations (``5.5``, ``5.6``, ``5.15.1/5.15.2``, ``5.16``,
     ``5.19.1/5.19.2`` with authentic yellow-green fluorescent frames, ``5.21``,
     ``5.23.1/5.24.1`` white, ``5.23.2/5.24.2`` blue), warning (``1.1``, ``1.2``,
     ``1.3.1/1.3.2``, ``1.4.1..1.4.3``, ``1.11.1/1.11.2``, ``1.15``, ``1.20``,
     ``1.22``), and ``6.16`` STOP line plate, plus a galvanized steel patch.
   - Lightweight shared COLLADA 1.4.1 ``.dae`` templates with ``LOD0``/``LOD1``,
     ``nulldetail4``, and a ``Colmesh-1`` box pole collider (12 tris <= 24 tris).

2. **P5 Dynamic Cyrillic Directional & Naming System:**
   - Shelf-packed ``2048x1024`` Cyrillic texture atlases (``4 px`` gutters,
     Windows Cyrillic TTF with crisp PIL fallback) packing unique ``6.10.1``
     intercity blue boards, ``6.10.2`` urban white street boards, ``6.13`` km
     markers, bridge river plates, and named ``5.23/5.24`` settlement boards
     into ``<= 4`` shared materials/atlases total.
   - Shortest-path (Dijkstra) distance calculation on ``RoadNetworkIR`` to
     ``SettlementZoneIR`` centroids, with strict zero-hallucination guarantees.
   - ``extract_signage_poi_metadata`` export for Phase 5 BigMap / POI / street
     labels.
"""

from __future__ import annotations

import hashlib
import heapq
import io
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

import numpy as np

from ivanovo2beam.beamng.level import stable_uuid
from ivanovo2beam.roads._raster import Image, ImageDraw, ImageFont
from ivanovo2beam.roads.build import CarriagewayIndex, sample_points_z
from ivanovo2beam.roads.semantics import (
    ConfidenceLevel,
    JunctionIR,
    JunctionKind,
    ReservationKind,
    RoadNetworkIR,
    RoadRole,
    RoadSegmentIR,
    SettlementZoneIR,
    SpatialReservationIndex,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ivanovo2beam.gis.projection import RegionProjection
    from ivanovo2beam.osm.types import OsmData

__all__ = [
    "DEFAULT_SIGNAGE_CHUNK_SIZE_M",
    "GOST_ATLAS_CELL_PX",
    "GOST_ATLAS_GRID",
    "GOST_ATLAS_GUTTER_PX",
    "GOST_ATLAS_SIZE",
    "GOST_P4_MATERIAL",
    "GOST_SIGN_CATALOG",
    "MAX_P5_ATLAS_PAGES",
    "OVERHEAD_MIN_CLEARANCE_M",
    "P5_ATLAS_GUTTER_PX",
    "P5_ATLAS_HEIGHT",
    "P5_ATLAS_WIDTH",
    "SIGN_NULLDETAIL_PX",
    "CyrillicBoardSpec",
    "GostSignSpec",
    "OverheadGantryPlan",
    "OverheadSignMount",
    "PackedBoardSlot",
    "PackedCyrillicAtlasResult",
    "PlacedOverheadGantry",
    "PlacedSign",
    "build_dynamic_515_1_board",
    "build_dynamic_515_2_boards",
    "build_gost_p4_atlas_images",
    "build_overhead_gantry_xml",
    "build_sign_chunk_xml",
    "build_sign_mesh_xml",
    "compute_settlement_distances",
    "emit_p4_sign_assets",
    "emit_p5_cyrillic_atlases",
    "extract_signage_poi_metadata",
    "extract_waterway_names_for_bridges",
    "pack_cyrillic_boards",
    "place_gost_signage_for_network",
    "plan_gost_signage",
    "plan_overhead_gantries",
]

# --------------------------------------------------------------------------- #
# Constants & Palette (Muted Daytime GOST R 52290-2004)
# --------------------------------------------------------------------------- #

_FIXED_TIMESTAMP = "2026-01-01T00:00:00Z"

GOST_ATLAS_SIZE = 2048
GOST_ATLAS_GRID = 8
GOST_ATLAS_CELL_PX = GOST_ATLAS_SIZE // GOST_ATLAS_GRID  # 256 px
GOST_ATLAS_GUTTER_PX = 4
GOST_P4_MATERIAL = "gost_p4_sign_atlas"

P5_ATLAS_WIDTH = 2048
P5_ATLAS_HEIGHT = 2048
P5_ATLAS_GUTTER_PX = 4
MAX_P5_ATLAS_PAGES = 4
P5_MATERIAL_PREFIX = "gost_p5_cyrillic_"
DEFAULT_SIGNAGE_CHUNK_SIZE_M = 750.0
SIGN_NULLDETAIL_PX = 2
OVERHEAD_MIN_CLEARANCE_M = 5.2

# Muted realistic daytime GOST colors (RGBA)
_COL_WHITE = (234, 236, 232, 255)
_COL_RED = (188, 36, 34, 255)
_COL_BLUE = (0, 92, 169, 255)
_COL_YELLOW = (224, 172, 30, 255)
_COL_FLUO_YG = (200, 223, 36, 255)  # 5.19.1/5.19.2 yellow-green fluorescent frame
_COL_BLACK = (30, 32, 34, 255)
_COL_GREY = (130, 134, 138, 255)
# Realistic bright zinc-coated galvanized steel for sign backs, mounting brackets, posts & gantries
_COL_GALV = (198, 204, 210, 255)
_COL_TRANSPARENT = (0, 0, 0, 0)

_GALV_CELL = (7, 7)
_DARK_WIRE_CELL = (6, 7)
_POLE_CONCRETE_CELL = (5, 7)
_SIGNAL_HEAD_CELL = (4, 7)
_COL_DARK_WIRE = (36, 39, 43, 255)
_COL_POLE_CONCRETE = (142, 145, 146, 255)

_BLOCKED_SIGN_KINDS: tuple[str, ...] = (
    ReservationKind.CARRIAGEWAY.value,
    ReservationKind.BRIDGE.value,
    ReservationKind.GUARDRAIL.value,
    ReservationKind.BUILDING.value,
    ReservationKind.FENCE.value,
    ReservationKind.POLE.value,
    ReservationKind.SIGN.value,
    ReservationKind.SIGNAL.value,
    ReservationKind.GANTRY.value,
    ReservationKind.BUS_STOP.value,
    ReservationKind.CROSSWALK.value,
    ReservationKind.ISLAND.value,
    ReservationKind.RAIL_CROSSING.value,
)

_SPEED_BUCKETS: tuple[int, ...] = (20, 30, 40, 50, 60, 70, 80, 90)


@dataclass(frozen=True, slots=True)
class GostSignSpec:
    """Metadata for a single GOST R 52290 sign in the shared P4 atlas."""

    code: str
    shape: str  # triangle | inverted_triangle | diamond | octagon | circle | square | rect_wide | rect_tall | crossbuck
    width_m: float
    height_m: float
    grid_col: int
    grid_row: int
    description: str = ""

    @property
    def slug(self) -> str:
        return self.code.replace(".", "_").replace("/", "_").replace("-", "_")

    @property
    def uv_rect(self) -> tuple[float, float, float, float]:
        """Return ``(u0, v_bot, u1, v_top)`` in COLLADA UV space (V=0 bottom)."""
        return _cell_uv_rect(self.grid_col, self.grid_row)


def _cell_uv_rect(col: int, row: int) -> tuple[float, float, float, float]:
    pad = GOST_ATLAS_GUTTER_PX
    cs = GOST_ATLAS_CELL_PX
    x0 = col * cs + pad
    y0 = row * cs + pad
    x1 = (col + 1) * cs - pad
    y1 = (row + 1) * cs - pad
    u0 = x0 / GOST_ATLAS_SIZE
    u1 = x1 / GOST_ATLAS_SIZE
    v_top = 1.0 - (y0 / GOST_ATLAS_SIZE)
    v_bot = 1.0 - (y1 / GOST_ATLAS_SIZE)
    return (u0, v_bot, u1, v_top)


GOST_SIGN_CATALOG: dict[str, GostSignSpec] = {
    # Row 0: Priority (2.x) + Warning Rail (1.1..1.4.3)
    "2.1": GostSignSpec("2.1", "diamond", 0.70, 0.70, 0, 0, "Главная дорога"),
    "2.2": GostSignSpec("2.2", "diamond", 0.70, 0.70, 1, 0, "Конец главной дороги"),
    "2.3.1": GostSignSpec("2.3.1", "triangle", 0.90, 0.78, 2, 0, "Пересечение со второстепенной дорогой"),
    "2.3.2": GostSignSpec("2.3.2", "triangle", 0.90, 0.78, 3, 0, "Примыкание второстепенной дороги справа"),
    "2.3.3": GostSignSpec("2.3.3", "triangle", 0.90, 0.78, 4, 0, "Примыкание второстепенной дороги слева"),
    "2.4": GostSignSpec("2.4", "inverted_triangle", 0.90, 0.78, 5, 0, "Уступите дорогу"),
    "2.5": GostSignSpec("2.5", "octagon", 0.70, 0.70, 6, 0, "Движение без остановки запрещено"),
    "1.1": GostSignSpec("1.1", "triangle", 0.90, 0.78, 7, 0, "Ж/д переезд со шлагбаумом"),
    # Row 1: Warning (1.x)
    "1.2": GostSignSpec("1.2", "triangle", 0.90, 0.78, 0, 1, "Ж/д переезд без шлагбаума"),
    "1.3.1": GostSignSpec("1.3.1", "crossbuck", 1.20, 0.70, 1, 1, "Однопутная железная дорога"),
    "1.3.2": GostSignSpec("1.3.2", "crossbuck", 1.20, 0.85, 2, 1, "Многопутная железная дорога"),
    "1.4.1": GostSignSpec("1.4.1", "rect_tall", 0.35, 0.95, 3, 1, "Приближение к ж/д переезду (3 полосы)"),
    "1.4.2": GostSignSpec("1.4.2", "rect_tall", 0.35, 0.95, 4, 1, "Приближение к ж/д переезду (2 полосы)"),
    "1.4.3": GostSignSpec("1.4.3", "rect_tall", 0.35, 0.95, 5, 1, "Приближение к ж/д переезду (1 полоса)"),
    "1.11.1": GostSignSpec("1.11.1", "triangle", 0.90, 0.78, 6, 1, "Опасный поворот направо"),
    "1.11.2": GostSignSpec("1.11.2", "triangle", 0.90, 0.78, 7, 1, "Опасный поворот налево"),
    # Row 2: More Warning + Speed Limits
    "1.15": GostSignSpec("1.15", "triangle", 0.90, 0.78, 0, 2, "Скользкая дорога"),
    "1.20": GostSignSpec("1.20", "triangle", 0.90, 0.78, 1, 2, "Сужение дороги"),
    "1.22": GostSignSpec("1.22", "triangle", 0.90, 0.78, 2, 2, "Пешеходный переход"),
    "3.1": GostSignSpec("3.1", "circle", 0.70, 0.70, 3, 2, "Въезд запрещён"),
    "3.20": GostSignSpec("3.20", "circle", 0.70, 0.70, 4, 2, "Обгон запрещён"),
    "3.21": GostSignSpec("3.21", "circle", 0.70, 0.70, 5, 2, "Конец зоны запрещения обгона"),
    "3.22": GostSignSpec("3.22", "circle", 0.70, 0.70, 6, 2, "Обгон грузовым автомобилям запрещён"),
    "3.27": GostSignSpec("3.27", "circle", 0.70, 0.70, 7, 2, "Остановка запрещена"),
    # Row 3: Speed Limits (3.24_xx, 3.25)
    "3.24_20": GostSignSpec("3.24_20", "circle", 0.70, 0.70, 0, 3, "Ограничение 20 км/ч"),
    "3.24_30": GostSignSpec("3.24_30", "circle", 0.70, 0.70, 1, 3, "Ограничение 30 км/ч"),
    "3.24_40": GostSignSpec("3.24_40", "circle", 0.70, 0.70, 2, 3, "Ограничение 40 км/ч"),
    "3.24_50": GostSignSpec("3.24_50", "circle", 0.70, 0.70, 3, 3, "Ограничение 50 км/ч"),
    "3.24_60": GostSignSpec("3.24_60", "circle", 0.70, 0.70, 4, 3, "Ограничение 60 км/ч"),
    "3.24_70": GostSignSpec("3.24_70", "circle", 0.70, 0.70, 5, 3, "Ограничение 70 км/ч"),
    "3.24_80": GostSignSpec("3.24_80", "circle", 0.70, 0.70, 6, 3, "Ограничение 80 км/ч"),
    "3.24_90": GostSignSpec("3.24_90", "circle", 0.70, 0.70, 7, 3, "Ограничение 90 км/ч"),
    # Row 4: End Speed + Mandatory (4.x)
    "3.25": GostSignSpec("3.25", "circle", 0.70, 0.70, 0, 4, "Конец зоны ограничения скорости"),
    "4.1.1": GostSignSpec("4.1.1", "circle", 0.70, 0.70, 1, 4, "Движение прямо"),
    "4.1.2": GostSignSpec("4.1.2", "circle", 0.70, 0.70, 2, 4, "Движение направо"),
    "4.1.3": GostSignSpec("4.1.3", "circle", 0.70, 0.70, 3, 4, "Движение налево"),
    "4.1.4": GostSignSpec("4.1.4", "circle", 0.70, 0.70, 4, 4, "Движение прямо или направо"),
    "4.1.5": GostSignSpec("4.1.5", "circle", 0.70, 0.70, 5, 4, "Движение прямо или налево"),
    "4.1.6": GostSignSpec("4.1.6", "circle", 0.70, 0.70, 6, 4, "Движение направо или налево"),
    "4.2.1": GostSignSpec("4.2.1", "circle", 0.70, 0.70, 7, 4, "Объезд препятствия справа"),
    # Row 5: Mandatory + Special (5.x)
    "4.2.2": GostSignSpec("4.2.2", "circle", 0.70, 0.70, 0, 5, "Объезд препятствия слева"),
    "4.3": GostSignSpec("4.3", "circle", 0.70, 0.70, 1, 5, "Круговое движение"),
    "5.5": GostSignSpec("5.5", "square", 0.70, 0.70, 2, 5, "Дорога с односторонним движением"),
    "5.6": GostSignSpec("5.6", "square", 0.70, 0.70, 3, 5, "Конец дороги с односторонним движением"),
    "5.15.1": GostSignSpec("5.15.1", "rect_wide", 1.15, 0.70, 4, 5, "Направления движения по полосам"),
    "5.15.2": GostSignSpec("5.15.2", "square", 0.70, 0.70, 5, 5, "Направление движения по полосе"),
    "5.16": GostSignSpec("5.16", "rect_tall", 0.65, 0.90, 6, 5, "Место остановки автобуса"),
    "5.21": GostSignSpec("5.21", "square", 0.70, 0.70, 7, 5, "Жилая зона"),
    # Row 6: Crosswalks (5.19.1/5.19.2) + Settlement generics + 6.16
    "5.19.1": GostSignSpec("5.19.1", "square", 0.85, 0.85, 0, 6, "Пешеходный переход (справа)"),
    "5.19.2": GostSignSpec("5.19.2", "square", 0.85, 0.85, 1, 6, "Пешеходный переход (слева)"),
    "5.23.1": GostSignSpec("5.23.1", "rect_wide", 1.40, 0.65, 2, 6, "Начало населённого пункта (белый)"),
    "5.24.1": GostSignSpec("5.24.1", "rect_wide", 1.40, 0.65, 3, 6, "Конец населённого пункта (белый)"),
    "5.23.2": GostSignSpec("5.23.2", "rect_wide", 1.40, 0.65, 4, 6, "Начало населённого пункта (синий)"),
    "5.24.2": GostSignSpec("5.24.2", "rect_wide", 1.40, 0.65, 5, 6, "Конец населённого пункта (синий)"),
    "6.16": GostSignSpec("6.16", "rect_wide", 0.80, 0.40, 6, 6, "Стоп-линия"),
    "1.34.1": GostSignSpec("1.34.1", "rect_wide", 0.75, 0.50, 7, 6, "Направление поворота направо"),
    # Row 7: Chevrons (1.34.2, 1.34.3), Delineator C1/C3, Bridge/Guardrail Reflector (2.1.1)
    "1.34.2": GostSignSpec("1.34.2", "rect_wide", 0.75, 0.50, 0, 7, "Направление поворота налево"),
    "1.34.3": GostSignSpec("1.34.3", "rect_wide", 1.80, 0.50, 1, 7, "Направление поворота (Т-перекрёсток)"),
    "delineator_c1": GostSignSpec("delineator_c1", "rect_tall", 0.14, 0.90, 2, 7, "Сигнальный столбик С1/С3"),
    "bridge_reflector": GostSignSpec("bridge_reflector", "rect_tall", 0.22, 0.75, 3, 7, "Вертикальная разметка 2.1.1 / катафот"),
}


# --------------------------------------------------------------------------- #
# Font Loading & Vector Drawing Helpers
# --------------------------------------------------------------------------- #


def _load_cyrillic_font(size_px: int, *, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp Cyrillic TrueType font (Windows or Linux), with PIL fallback."""
    candidates = (
        [
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\tahomabd.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\tahoma.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=max(10, int(size_px)))
            except OSError:
                continue
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont | ImageFont.FreeTypeFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((cx - tw * 0.5 - bbox[0], cy - th * 0.5 - bbox[1]), text, font=font, fill=fill)


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    width: float,
    head_len: float,
    head_w: float,
    fill: tuple[int, int, int, int],
) -> None:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    sb = (p1[0] - ux * head_len, p1[1] - uy * head_len)
    hw = width * 0.5
    shaft = [
        (p0[0] - nx * hw, p0[1] - ny * hw),
        (sb[0] - nx * hw, sb[1] - ny * hw),
        (sb[0] + nx * hw, sb[1] + ny * hw),
        (p0[0] + nx * hw, p0[1] + ny * hw),
    ]
    head = [
        p1,
        (sb[0] - nx * head_w * 0.5, sb[1] - ny * head_w * 0.5),
        (sb[0] + nx * head_w * 0.5, sb[1] + ny * head_w * 0.5),
    ]
    draw.polygon(shaft, fill=fill)
    draw.polygon(head, fill=fill)


def _draw_pedestrian(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    scale: float,
    *,
    facing_right: bool = True,
    fill: tuple[int, int, int, int] = _COL_BLACK,
) -> None:
    s = scale
    dir_s = 1.0 if facing_right else -1.0
    r_head = 5.5 * s
    hx, hy = cx + dir_s * 2.0 * s, cy - 22.0 * s
    draw.ellipse((hx - r_head, hy - r_head, hx + r_head, hy + r_head), fill=fill)
    # Torso
    draw.line(
        [(cx + dir_s * 1.0 * s, cy - 15.0 * s), (cx - dir_s * 2.0 * s, cy + 4.0 * s)],
        fill=fill,
        width=max(2, int(round(7.0 * s))),
    )
    # Arms
    draw.line(
        [(cx + dir_s * 1.0 * s, cy - 12.0 * s), (cx + dir_s * 12.0 * s, cy - 2.0 * s)],
        fill=fill,
        width=max(2, int(round(4.5 * s))),
    )
    draw.line(
        [(cx - dir_s * 1.0 * s, cy - 12.0 * s), (cx - dir_s * 11.0 * s, cy - 1.0 * s)],
        fill=fill,
        width=max(2, int(round(4.5 * s))),
    )
    # Striding legs
    draw.line(
        [(cx - dir_s * 1.0 * s, cy + 2.0 * s), (cx + dir_s * 11.0 * s, cy + 25.0 * s)],
        fill=fill,
        width=max(2, int(round(5.5 * s))),
    )
    draw.line(
        [(cx - dir_s * 2.0 * s, cy + 2.0 * s), (cx - dir_s * 12.0 * s, cy + 25.0 * s)],
        fill=fill,
        width=max(2, int(round(5.5 * s))),
    )


def _draw_car_silhouette(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    scale: float,
    fill: tuple[int, int, int, int],
) -> None:
    s = scale
    # Lower body
    draw.rounded_rectangle(
        (cx - 22 * s, cy - 6 * s, cx + 22 * s, cy + 12 * s),
        radius=4 * s,
        fill=fill,
    )
    # Cabin
    draw.polygon(
        [
            (cx - 15 * s, cy - 6 * s),
            (cx - 10 * s, cy - 18 * s),
            (cx + 10 * s, cy - 18 * s),
            (cx + 15 * s, cy - 6 * s),
        ],
        fill=fill,
    )
    # Wheels
    draw.rectangle((cx - 18 * s, cy + 11 * s, cx - 10 * s, cy + 18 * s), fill=fill)
    draw.rectangle((cx + 10 * s, cy + 11 * s, cx + 18 * s, cy + 18 * s), fill=fill)


# --------------------------------------------------------------------------- #
# P4 GOST Atlas Renderer (2048x2048 Shared PBR Maps)
# --------------------------------------------------------------------------- #


def _draw_triangle_base(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    *,
    inverted: bool = False,
) -> tuple[float, float, float]:
    pad = 8.0
    if not inverted:
        pts = [(x0 + w * 0.5, y0 + pad), (x0 + w - pad, y0 + h - pad), (x0 + pad, y0 + h - pad)]
        cy = y0 + h * 0.62
    else:
        pts = [(x0 + pad, y0 + pad), (x0 + w - pad, y0 + pad), (x0 + w * 0.5, y0 + h - pad)]
        cy = y0 + h * 0.38
    draw.polygon(pts, fill=_COL_RED)
    # Inner white triangle
    cx = x0 + w * 0.5
    scale = 0.72
    inner = [(cx + (px - cx) * scale, cy + (py - cy) * scale) for px, py in pts]
    draw.polygon(inner, fill=_COL_WHITE)
    return cx, cy, min(w, h) * 0.35


def _draw_circle_base(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    *,
    fill: tuple[int, int, int, int] = _COL_WHITE,
    border_col: tuple[int, int, int, int] = _COL_RED,
    border_ratio: float = 0.12,
) -> tuple[float, float, float]:
    pad = 6
    cx, cy = x0 + w * 0.5, y0 + h * 0.5
    r = min(w, h) * 0.5 - pad
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=_COL_WHITE)
    draw.ellipse((cx - r + 2, cy - r + 2, cx + r - 2, cy + r - 2), fill=border_col)
    ir = r * (1.0 - border_ratio)
    draw.ellipse((cx - ir, cy - ir, cx + ir, cy + ir), fill=fill)
    return cx, cy, ir


def _draw_diamond_base(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    *,
    inner_fill: tuple[int, int, int, int] = _COL_YELLOW,
) -> tuple[float, float, float]:
    cx, cy = x0 + w * 0.5, y0 + h * 0.5
    r = min(w, h) * 0.46
    outer = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
    draw.polygon(outer, fill=_COL_BLACK)
    r_w = r - 4
    white_d = [(cx, cy - r_w), (cx + r_w, cy), (cx, cy + r_w), (cx - r_w, cy)]
    draw.polygon(white_d, fill=_COL_WHITE)
    r_in = r * 0.62
    in_d = [(cx, cy - r_in), (cx + r_in, cy), (cx, cy + r_in), (cx - r_in, cy)]
    draw.polygon(in_d, fill=inner_fill)
    draw.line(in_d + [in_d[0]], fill=_COL_BLACK, width=3)
    return cx, cy, r


def _render_gost_cell(
    draw: ImageDraw.ImageDraw,
    r_draw: ImageDraw.ImageDraw,
    spec: GostSignSpec,
) -> None:
    cs = GOST_ATLAS_CELL_PX
    pad = GOST_ATLAS_GUTTER_PX
    x0 = spec.grid_col * cs + pad
    y0 = spec.grid_row * cs + pad
    w = cs - 2 * pad
    h = cs - 2 * pad
    cx, cy = x0 + w * 0.5, y0 + h * 0.5
    code = spec.code

    # Roughness mask: retroreflective face (~76/255 = 0.30, crisp headlight response)
    r_draw.rectangle((x0, y0, x0 + w, y0 + h), fill=76)

    if code == "2.1":
        _draw_diamond_base(draw, x0, y0, w, h)
    elif code == "2.2":
        _, _, r = _draw_diamond_base(draw, x0, y0, w, h)
        for off in (-22, -11, 0, 11, 22):
            draw.line([(cx - r * 0.45 + off, cy + r * 0.45 + off * 0.2), (cx + r * 0.45 + off, cy - r * 0.45 + off * 0.2)], fill=_COL_BLACK, width=6)
    elif code in {"2.3.1", "2.3.2", "2.3.3"}:
        tx, ty, _ = _draw_triangle_base(draw, x0, y0, w, h)
        draw.line([(tx, ty - 42), (tx, ty + 38)], fill=_COL_BLACK, width=14)
        if code == "2.3.1":
            draw.line([(tx - 38, ty + 2), (tx + 38, ty + 2)], fill=_COL_BLACK, width=8)
        elif code == "2.3.2":
            draw.line([(tx, ty + 2), (tx + 38, ty - 14)], fill=_COL_BLACK, width=8)
        else:
            draw.line([(tx, ty + 2), (tx - 38, ty - 14)], fill=_COL_BLACK, width=8)
    elif code == "2.4":
        _draw_triangle_base(draw, x0, y0, w, h, inverted=True)
    elif code == "2.5":
        r = min(w, h) * 0.46
        pts = [(cx + r * math.cos(math.radians(22.5 + 45 * k)), cy + r * math.sin(math.radians(22.5 + 45 * k))) for k in range(8)]
        draw.polygon(pts, fill=_COL_WHITE)
        r_in = r - 10
        pts_in = [(cx + r_in * math.cos(math.radians(22.5 + 45 * k)), cy + r_in * math.sin(math.radians(22.5 + 45 * k))) for k in range(8)]
        draw.polygon(pts_in, fill=_COL_RED)
        font = _load_cyrillic_font(62, bold=True)
        _draw_centered_text(draw, cx, cy, "STOP", font, _COL_WHITE)
    elif code == "1.1":
        tx, ty, _ = _draw_triangle_base(draw, x0, y0, w, h)
        draw.line([(tx - 46, ty + 4), (tx + 46, ty + 4)], fill=_COL_BLACK, width=7)
        draw.line([(tx - 46, ty + 22), (tx + 46, ty + 22)], fill=_COL_BLACK, width=7)
        for bx in (-36, -18, 0, 18, 36):
            draw.line([(tx + bx, ty - 8), (tx + bx, ty + 30)], fill=_COL_BLACK, width=6)
    elif code == "1.2":
        tx, ty, _ = _draw_triangle_base(draw, x0, y0, w, h)
        draw.rectangle((tx - 38, ty + 4, tx + 34, ty + 24), fill=_COL_BLACK)
        draw.rectangle((tx - 38, ty - 14, tx - 14, ty + 4), fill=_COL_BLACK)
        draw.rectangle((tx + 14, ty - 16, tx + 24, ty + 4), fill=_COL_BLACK)
        for wx in (-26, -6, 14, 28):
            draw.ellipse((tx + wx - 6, ty + 22, tx + wx + 6, ty + 34), fill=_COL_BLACK)
    elif code in {"1.3.1", "1.3.2"}:
        # Clean horizontal blade strip UV region (zero white-background bleed):
        # Upper band [y=40..136]: crisp white center + bright red outer tips + thin black border.
        # Lower band [y=164..220]: red chevron strip with thin black border (for 1.3.2 lower ^ bar).
        draw.rectangle((x0, y0, x0 + w, y0 + h), fill=(0, 0, 0, 0))
        bx0, bx1 = x0 + 8, x0 + w - 8
        by0, by1 = y0 + 40, y0 + 136
        draw.rectangle((bx0, by0, bx1, by1), fill=_COL_WHITE, outline=_COL_BLACK, width=6)
        tip_w = 50
        draw.rectangle((bx0 + 6, by0 + 6, bx0 + 6 + tip_w, by1 - 6), fill=_COL_RED)
        draw.rectangle((bx1 - 6 - tip_w, by0 + 6, bx1 - 6, by1 - 6), fill=_COL_RED)
        if code == "1.3.2":
            cy0, cy1 = y0 + 164, y0 + 220
            draw.rectangle((bx0, cy0, bx1, cy1), fill=_COL_WHITE, outline=_COL_BLACK, width=6)
            draw.rectangle((bx0 + 6, cy0 + 6, bx1 - 6, cy1 - 6), fill=_COL_RED)
    elif code in {"1.4.1", "1.4.2", "1.4.3"}:
        draw.rectangle((x0 + 48, y0 + 8, x0 + w - 48, y0 + h - 8), fill=_COL_WHITE, outline=_COL_RED, width=6)
        bars = {"1.4.1": (-48, 0, 48), "1.4.2": (-24, 24), "1.4.3": (0,)}[code]
        for by in bars:
            draw.polygon([(x0 + 52, cy + by + 16), (x0 + w - 52, cy + by - 16), (x0 + w - 52, cy + by - 2), (x0 + 52, cy + by + 30)], fill=_COL_RED)
    elif code in {"1.11.1", "1.11.2"}:
        tx, ty, _ = _draw_triangle_base(draw, x0, y0, w, h)
        sgn = 1.0 if code == "1.11.1" else -1.0
        draw.line([(tx - sgn * 14, ty + 38), (tx - sgn * 14, ty - 2), (tx + sgn * 22, ty - 22)], fill=_COL_BLACK, width=11)
        _draw_arrow(draw, (tx + sgn * 4, ty - 12), (tx + sgn * 34, ty - 28), width=11, head_len=20, head_w=26, fill=_COL_BLACK)
    elif code == "1.15":
        tx, ty, _ = _draw_triangle_base(draw, x0, y0, w, h)
        _draw_car_silhouette(draw, tx, ty - 12, 0.9, _COL_BLACK)
        draw.line([(tx - 16, ty + 10), (tx - 24, ty + 32), (tx - 12, ty + 42)], fill=_COL_BLACK, width=6)
        draw.line([(tx + 16, ty + 10), (tx + 24, ty + 32), (tx + 12, ty + 42)], fill=_COL_BLACK, width=6)
    elif code == "1.20":
        tx, ty, _ = _draw_triangle_base(draw, x0, y0, w, h)
        draw.line([(tx - 24, ty + 36), (tx - 24, ty + 6), (tx - 12, ty - 14), (tx - 12, ty - 34)], fill=_COL_BLACK, width=9)
        draw.line([(tx + 24, ty + 36), (tx + 24, ty + 6), (tx + 12, ty - 14), (tx + 12, ty - 34)], fill=_COL_BLACK, width=9)
    elif code == "1.22":
        tx, ty, _ = _draw_triangle_base(draw, x0, y0, w, h)
        _draw_pedestrian(draw, tx, ty + 2, 1.0, facing_right=True, fill=_COL_BLACK)
        for bx in (-36, -12, 12, 36):
            draw.rectangle((tx + bx - 5, ty + 28, tx + bx + 5, ty + 38), fill=_COL_BLACK)
    elif code == "3.1":
        _, _, ir = _draw_circle_base(draw, x0, y0, w, h, fill=_COL_RED, border_col=_COL_RED)
        draw.rectangle((cx - ir * 0.72, cy - 18, cx + ir * 0.72, cy + 18), fill=_COL_WHITE)
    elif code == "3.20":
        _draw_circle_base(draw, x0, y0, w, h)
        _draw_car_silhouette(draw, cx - 34, cy + 4, 1.05, _COL_RED)
        _draw_car_silhouette(draw, cx + 34, cy + 4, 1.05, _COL_BLACK)
    elif code == "3.21":
        _draw_circle_base(draw, x0, y0, w, h, border_col=_COL_BLACK, border_ratio=0.04)
        _draw_car_silhouette(draw, cx - 30, cy + 4, 0.95, _COL_GREY)
        _draw_car_silhouette(draw, cx + 30, cy + 4, 0.95, _COL_GREY)
        for off in (-20, -10, 0, 10, 20):
            draw.line([(cx - 58 + off, cy + 58 + off * 0.4), (cx + 58 + off, cy - 58 + off * 0.4)], fill=_COL_BLACK, width=6)
    elif code == "3.22":
        _draw_circle_base(draw, x0, y0, w, h)
        draw.rectangle((cx - 58, cy - 22, cx - 10, cy + 16), fill=_COL_RED)
        draw.rectangle((cx - 24, cy - 12, cx - 4, cy + 16), fill=_COL_RED)
        _draw_car_silhouette(draw, cx + 34, cy + 4, 1.0, _COL_BLACK)
    elif code == "3.27":
        _, _, ir = _draw_circle_base(draw, x0, y0, w, h, fill=_COL_BLUE, border_col=_COL_RED, border_ratio=0.14)
        d = ir * 0.76
        draw.line([(cx - d, cy - d), (cx + d, cy + d)], fill=_COL_RED, width=22)
        draw.line([(cx - d, cy + d), (cx + d, cy - d)], fill=_COL_RED, width=22)
    elif code.startswith("3.24_"):
        spd = code.split("_", 1)[1]
        _draw_circle_base(draw, x0, y0, w, h, border_ratio=0.14)
        font = _load_cyrillic_font(104, bold=True)
        _draw_centered_text(draw, cx, cy, spd, font, _COL_BLACK)
    elif code == "3.25":
        _draw_circle_base(draw, x0, y0, w, h, border_col=_COL_BLACK, border_ratio=0.04)
        font = _load_cyrillic_font(96, bold=True)
        _draw_centered_text(draw, cx, cy, "60", font, _COL_GREY)
        for off in (-20, -10, 0, 10, 20):
            draw.line([(cx - 58 + off, cy + 58 + off * 0.4), (cx + 58 + off, cy - 58 + off * 0.4)], fill=_COL_BLACK, width=6)
    elif code in {"4.1.1", "4.1.2", "4.1.3", "4.1.4", "4.1.5", "4.1.6", "4.2.1", "4.2.2"}:
        _draw_circle_base(draw, x0, y0, w, h, fill=_COL_BLUE, border_col=_COL_WHITE, border_ratio=0.05)
        if code == "4.1.1":
            _draw_arrow(draw, (cx, cy + 68), (cx, cy - 68), width=22, head_len=44, head_w=58, fill=_COL_WHITE)
        elif code == "4.1.2":
            _draw_arrow(draw, (cx - 64, cy), (cx + 68, cy), width=22, head_len=44, head_w=58, fill=_COL_WHITE)
        elif code == "4.1.3":
            _draw_arrow(draw, (cx + 64, cy), (cx - 68, cy), width=22, head_len=44, head_w=58, fill=_COL_WHITE)
        elif code == "4.1.4":
            _draw_arrow(draw, (cx - 18, cy + 64), (cx - 18, cy - 64), width=18, head_len=36, head_w=46, fill=_COL_WHITE)
            _draw_arrow(draw, (cx - 18, cy + 12), (cx + 64, cy + 12), width=18, head_len=34, head_w=44, fill=_COL_WHITE)
        elif code == "4.1.5":
            _draw_arrow(draw, (cx + 18, cy + 64), (cx + 18, cy - 64), width=18, head_len=36, head_w=46, fill=_COL_WHITE)
            _draw_arrow(draw, (cx + 18, cy + 12), (cx - 64, cy + 12), width=18, head_len=34, head_w=44, fill=_COL_WHITE)
        elif code == "4.1.6":
            _draw_arrow(draw, (cx, cy + 12), (cx - 68, cy + 12), width=18, head_len=32, head_w=42, fill=_COL_WHITE)
            _draw_arrow(draw, (cx, cy + 12), (cx + 68, cy + 12), width=18, head_len=32, head_w=42, fill=_COL_WHITE)
            draw.line([(cx, cy + 60), (cx, cy + 4)], fill=_COL_WHITE, width=18)
        elif code == "4.2.1":
            _draw_arrow(draw, (cx - 48, cy - 48), (cx + 50, cy + 50), width=22, head_len=42, head_w=54, fill=_COL_WHITE)
        elif code == "4.2.2":
            _draw_arrow(draw, (cx + 48, cy - 48), (cx - 50, cy + 50), width=22, head_len=42, head_w=54, fill=_COL_WHITE)
    elif code == "4.3":
        _draw_circle_base(draw, x0, y0, w, h, fill=_COL_BLUE, border_col=_COL_WHITE, border_ratio=0.05)
        ring_r = 56.0
        for deg0 in (30, 150, 270):
            pts = []
            for step in range(9):
                a = math.radians(deg0 + step * 10)
                pts.append((cx + ring_r * math.cos(a), cy + ring_r * math.sin(a)))
            draw.line(pts, fill=_COL_WHITE, width=16)
            _draw_arrow(draw, pts[-3], pts[-1], width=16, head_len=24, head_w=36, fill=_COL_WHITE)
    elif code in {"5.5", "5.6"}:
        draw.rectangle((x0 + 8, y0 + 8, x0 + w - 8, y0 + h - 8), fill=_COL_WHITE, outline=_COL_BLACK, width=2)
        draw.rectangle((x0 + 16, y0 + 16, x0 + w - 16, y0 + h - 16), fill=_COL_BLUE)
        _draw_arrow(draw, (cx, cy + 72), (cx, cy - 72), width=32, head_len=52, head_w=76, fill=_COL_WHITE)
        if code == "5.6":
            draw.line([(x0 + 20, y0 + h - 20), (x0 + w - 20, y0 + 20)], fill=_COL_RED, width=22)
    elif code == "5.15.1":
        draw.rectangle((x0 + 6, y0 + 36, x0 + w - 6, y0 + h - 36), fill=_COL_WHITE, outline=_COL_BLACK, width=2)
        draw.rectangle((x0 + 14, y0 + 44, x0 + w - 14, y0 + h - 44), fill=_COL_BLUE)
        _draw_arrow(draw, (cx - 52, cy + 44), (cx - 52, cy - 42), width=14, head_len=26, head_w=34, fill=_COL_WHITE)
        _draw_arrow(draw, (cx - 52, cy + 10), (cx - 88, cy - 16), width=12, head_len=22, head_w=28, fill=_COL_WHITE)
        _draw_arrow(draw, (cx, cy + 44), (cx, cy - 42), width=14, head_len=26, head_w=34, fill=_COL_WHITE)
        _draw_arrow(draw, (cx + 52, cy + 44), (cx + 52, cy - 42), width=14, head_len=26, head_w=34, fill=_COL_WHITE)
        _draw_arrow(draw, (cx + 52, cy + 10), (cx + 88, cy - 16), width=12, head_len=22, head_w=28, fill=_COL_WHITE)
    elif code == "5.15.2":
        draw.rectangle((x0 + 8, y0 + 8, x0 + w - 8, y0 + h - 8), fill=_COL_WHITE, outline=_COL_BLACK, width=2)
        draw.rectangle((x0 + 16, y0 + 16, x0 + w - 16, y0 + h - 16), fill=_COL_BLUE)
        _draw_arrow(draw, (cx, cy + 72), (cx, cy - 72), width=26, head_len=46, head_w=64, fill=_COL_WHITE)
    elif code == "5.16":
        draw.rectangle((x0 + 32, y0 + 8, x0 + w - 32, y0 + h - 8), fill=_COL_WHITE, outline=_COL_BLACK, width=2)
        draw.rectangle((x0 + 40, y0 + 16, x0 + w - 40, y0 + h - 16), fill=_COL_BLUE)
        draw.rounded_rectangle((x0 + 54, y0 + 36, x0 + w - 54, y0 + h - 68), radius=8, fill=_COL_WHITE)
        draw.rounded_rectangle((x0 + 66, y0 + 56, x0 + w - 66, y0 + h - 98), radius=6, fill=_COL_BLUE)
        draw.rectangle((x0 + 74, y0 + 66, x0 + w - 74, y0 + 96), fill=_COL_WHITE)
        draw.ellipse((x0 + 74, y0 + h - 92, x0 + 88, y0 + h - 78), fill=_COL_BLACK)
        draw.ellipse((x0 + w - 88, y0 + h - 92, x0 + w - 74, y0 + h - 78), fill=_COL_BLACK)
    elif code == "5.21":
        draw.rectangle((x0 + 8, y0 + 8, x0 + w - 8, y0 + h - 8), fill=_COL_WHITE, outline=_COL_BLACK, width=2)
        draw.rectangle((x0 + 16, y0 + 16, x0 + w - 16, y0 + h - 16), fill=_COL_BLUE)
        draw.polygon([(x0 + 36, cy), (x0 + 74, cy - 34), (x0 + 112, cy)], fill=_COL_WHITE)
        draw.rectangle((x0 + 44, cy, x0 + 104, cy + 48), fill=_COL_WHITE)
        _draw_pedestrian(draw, cx + 38, cy + 16, 0.85, facing_right=False, fill=_COL_WHITE)
    elif code in {"5.19.1", "5.19.2"}:
        # Authentic Russian fluorescent yellow-green safety shield around 5.19.1 / 5.19.2
        draw.rectangle((x0 + 4, y0 + 4, x0 + w - 4, y0 + h - 4), fill=_COL_FLUO_YG, outline=_COL_BLACK, width=3)
        draw.rectangle((x0 + 22, y0 + 22, x0 + w - 22, y0 + h - 22), fill=_COL_WHITE)
        draw.rectangle((x0 + 28, y0 + 28, x0 + w - 28, y0 + h - 28), fill=_COL_BLUE)
        tri = [(cx, y0 + 42), (x0 + w - 42, y0 + h - 42), (x0 + 42, y0 + h - 42)]
        draw.polygon(tri, fill=_COL_WHITE)
        _draw_pedestrian(draw, cx, cy + 16, 0.95, facing_right=(code == "5.19.1"), fill=_COL_BLACK)
        for bx in (-36, -12, 12, 36):
            draw.rectangle((cx + bx - 5, y0 + h - 56, cx + bx + 5, y0 + h - 44), fill=_COL_BLACK)
    elif code in {"5.23.1", "5.24.1", "5.23.2", "5.24.2"}:
        is_white = code.endswith(".1")
        bg = _COL_WHITE if is_white else _COL_BLUE
        fg = _COL_BLACK if is_white else _COL_WHITE
        draw.rectangle((x0 + 6, y0 + 52, x0 + w - 6, y0 + h - 52), fill=bg, outline=fg, width=6)
        # City skyline silhouette for generic non-text settlement sign
        draw.rectangle((cx - 72, cy + 12, cx - 44, cy + 38), fill=fg)
        draw.rectangle((cx - 40, cy - 18, cx - 8, cy + 38), fill=fg)
        draw.rectangle((cx - 4, cy - 6, cx + 26, cy + 38), fill=fg)
        draw.rectangle((cx + 30, cy - 28, cx + 68, cy + 38), fill=fg)
        if code.startswith("5.24"):
            draw.line([(x0 + 18, y0 + h - 56), (x0 + w - 18, y0 + 56)], fill=_COL_RED, width=18)
    elif code == "6.16":
        draw.rectangle((x0 + 8, y0 + 58, x0 + w - 8, y0 + h - 58), fill=_COL_WHITE, outline=_COL_BLACK, width=6)
        font = _load_cyrillic_font(60, bold=True)
        _draw_centered_text(draw, cx, cy, "СТОП", font, _COL_BLACK)
    elif code in {"1.34.1", "1.34.2"}:
        # GOST 1.34.1 (right chevron >>>) and 1.34.2 (left chevron <<<), high-visibility retroreflective
        r_draw.rectangle((x0, y0, x0 + w, y0 + h), fill=58)
        y_top, y_bot = y0 + 34, y0 + h - 34
        draw.rectangle((x0 + 4, y_top, x0 + w - 4, y_bot), fill=_COL_WHITE, outline=_COL_BLACK, width=3)
        band_h = y_bot - y_top
        sgn = 1.0 if code == "1.34.1" else -1.0
        for cx_off in (-72.0, 0.0, 72.0):
            base_x = cx + cx_off
            tip_x = base_x + sgn * 32.0
            back_x = base_x - sgn * 18.0
            wing_w = 24.0
            poly = [
                (back_x, y_top + 4),
                (back_x + sgn * wing_w, y_top + 4),
                (tip_x, y_top + band_h * 0.5),
                (back_x + sgn * wing_w, y_bot - 4),
                (back_x, y_bot - 4),
                (tip_x - sgn * wing_w, y_top + band_h * 0.5),
            ]
            draw.polygon(poly, fill=_COL_RED)
    elif code == "1.34.3":
        # GOST 1.34.3 T-junction bidirectional split chevron (<<< >>>)
        r_draw.rectangle((x0, y0, x0 + w, y0 + h), fill=58)
        y_top, y_bot = y0 + 44, y0 + h - 44
        draw.rectangle((x0 + 4, y_top, x0 + w - 4, y_bot), fill=_COL_WHITE, outline=_COL_BLACK, width=3)
        band_h = y_bot - y_top
        for sgn in (-1.0, 1.0):
            for step in (28.0, 76.0):
                base_x = cx + sgn * step
                tip_x = base_x + sgn * 28.0
                back_x = base_x - sgn * 12.0
                wing_w = 20.0
                poly = [
                    (back_x, y_top + 4),
                    (back_x + sgn * wing_w, y_top + 4),
                    (tip_x, y_top + band_h * 0.5),
                    (back_x + sgn * wing_w, y_bot - 4),
                    (back_x, y_bot - 4),
                    (tip_x - sgn * wing_w, y_top + band_h * 0.5),
                ]
                draw.polygon(poly, fill=_COL_RED)
    elif code == "delineator_c1":
        # GOST R 50970 / 52289 roadside delineator post C1/C3: white body, diagonal black band, red reflector
        r_draw.rectangle((x0, y0, x0 + w, y0 + h), fill=62)
        draw.rectangle((x0 + 72, y0 + 6, x0 + w - 72, y0 + h - 6), fill=_COL_WHITE, outline=_COL_BLACK, width=3)
        draw.polygon(
            [
                (x0 + 74, y0 + 52),
                (x0 + w - 74, y0 + 24),
                (x0 + w - 74, y0 + 74),
                (x0 + 74, y0 + 102),
            ],
            fill=_COL_BLACK,
        )
        draw.rectangle((x0 + 88, y0 + 44, x0 + w - 88, y0 + 82), fill=_COL_RED)
    elif code == "bridge_reflector":
        # GOST 2.1.1 / 2.1.3 vertical hazard marker stripes (black/white retroreflective)
        r_draw.rectangle((x0, y0, x0 + w, y0 + h), fill=60)
        draw.rectangle((x0 + 56, y0 + 8, x0 + w - 56, y0 + h - 8), fill=_COL_WHITE, outline=_COL_BLACK, width=3)
        for sy in range(y0 + 12, y0 + h - 18, 48):
            draw.polygon(
                [
                    (x0 + 58, sy + 22),
                    (x0 + w - 58, sy),
                    (x0 + w - 58, sy + 22),
                    (x0 + 58, sy + 44),
                ],
                fill=_COL_BLACK,
            )


def build_gost_p4_atlas_images() -> tuple[Image.Image, Image.Image, Image.Image]:
    """Synthesize shared ``2048x2048`` P4 GOST PBR atlas maps (base, roughness, metallic)."""
    base = Image.new("RGBA", (GOST_ATLAS_SIZE, GOST_ATLAS_SIZE), _COL_TRANSPARENT)
    rough = Image.new("L", (GOST_ATLAS_SIZE, GOST_ATLAS_SIZE), 90)
    metal = Image.new("L", (GOST_ATLAS_SIZE, GOST_ATLAS_SIZE), 0)

    draw = ImageDraw.Draw(base)
    r_draw = ImageDraw.Draw(rough)
    m_draw = ImageDraw.Draw(metal)

    for spec in GOST_SIGN_CATALOG.values():
        _render_gost_cell(draw, r_draw, spec)

    # Light galvanized zinc-coated steel pole, bracket & backplate cell (7, 7)
    gx0 = _GALV_CELL[0] * GOST_ATLAS_CELL_PX
    gy0 = _GALV_CELL[1] * GOST_ATLAS_CELL_PX
    gx1 = gx0 + GOST_ATLAS_CELL_PX
    gy1 = gy0 + GOST_ATLAS_CELL_PX
    draw.rectangle((gx0, gy0, gx1, gy1), fill=_COL_GALV)
    for px in range(gx0, gx1, 4):
        shade = 190 + ((px * 13) % 18)
        draw.line([(px, gy0), (px, gy1)], fill=(shade, shade + 4, shade + 8, 255), width=2)
    r_draw.rectangle((gx0, gy0, gx1, gy1), fill=164)  # ~0.64 matte galvanized roughness (prevents sun glare blowout)
    m_draw.rectangle((gx0, gy0, gx1, gy1), fill=122)  # ~0.48 metallic zinc steel

    # Dark weathered steel cable / wire-span hanger / signal housing cell (6, 7)
    wx0 = _DARK_WIRE_CELL[0] * GOST_ATLAS_CELL_PX
    wy0 = _DARK_WIRE_CELL[1] * GOST_ATLAS_CELL_PX
    wx1 = wx0 + GOST_ATLAS_CELL_PX
    wy1 = wy0 + GOST_ATLAS_CELL_PX
    draw.rectangle((wx0, wy0, wx1, wy1), fill=_COL_DARK_WIRE)
    r_draw.rectangle((wx0, wy0, wx1, wy1), fill=186)  # ~0.73 matte dark steel wire
    m_draw.rectangle((wx0, wy0, wx1, wy1), fill=130)  # ~0.51 steel

    # Weathered matte concrete / painted urban wire-span pole cell (5, 7)
    px0 = _POLE_CONCRETE_CELL[0] * GOST_ATLAS_CELL_PX
    py0 = _POLE_CONCRETE_CELL[1] * GOST_ATLAS_CELL_PX
    px1 = px0 + GOST_ATLAS_CELL_PX
    py1 = py0 + GOST_ATLAS_CELL_PX
    draw.rectangle((px0, py0, px1, py1), fill=_COL_POLE_CONCRETE)
    for px in range(px0, px1, 6):
        shade = 134 + ((px * 17) % 16)
        draw.line([(px, py0), (px, py1)], fill=(shade, shade + 2, shade + 3, 255), width=2)
    r_draw.rectangle((px0, py0, px1, py1), fill=214)  # ~0.84 matte concrete
    m_draw.rectangle((px0, py0, px1, py1), fill=26)   # ~0.10 low metallic

    # Compact horizontal 3-aspect traffic signal face for wire-span crosswalks cell (4, 7)
    sx0 = _SIGNAL_HEAD_CELL[0] * GOST_ATLAS_CELL_PX
    sy0 = _SIGNAL_HEAD_CELL[1] * GOST_ATLAS_CELL_PX
    sx1 = sx0 + GOST_ATLAS_CELL_PX
    sy1 = sy0 + GOST_ATLAS_CELL_PX
    draw.rectangle((sx0, sy0, sx1, sy1), fill=(30, 32, 36, 255))
    r_draw.rectangle((sx0, sy0, sx1, sy1), fill=160)
    m_draw.rectangle((sx0, sy0, sx1, sy1), fill=60)
    sc_y = (sy0 + sy1) * 0.5
    lens_r = 28
    for frac, lens_col in (
        (0.22, (165, 42, 36, 255)),
        (0.50, (176, 138, 38, 255)),
        (0.78, (46, 148, 86, 255)),
    ):
        lcx = sx0 + (sx1 - sx0) * frac
        draw.ellipse((lcx - lens_r - 5, sc_y - lens_r - 5, lcx + lens_r + 5, sc_y + lens_r + 5), fill=(18, 20, 22, 255))
        draw.ellipse((lcx - lens_r, sc_y - lens_r, lcx + lens_r, sc_y + lens_r), fill=lens_col)
        r_draw.ellipse((lcx - lens_r, sc_y - lens_r, lcx + lens_r, sc_y + lens_r), fill=70)

    return base, rough, metal


# --------------------------------------------------------------------------- #
# COLLADA 1.4.1 Shared Sign Template Builder (LOD0 / LOD1 / nulldetail / Colmesh-1)
# --------------------------------------------------------------------------- #


def _fmt_floats(vals: Sequence[float], prec: int = 4) -> str:
    return " ".join(f"{v:.{prec}f}".rstrip("0").rstrip(".") or "0" for v in vals)


def _shape_outline_xz(shape: str, w: float, h: float) -> list[tuple[float, float]]:
    """Return CCW outline in ``(ox, oz)`` so front face at ``-Y`` winds toward ``(0, -1, 0)``."""
    hw = w * 0.5
    hh = h * 0.5
    if shape == "triangle":
        return [(-hw, -hh), (hw, -hh), (0.0, hh)]
    if shape == "inverted_triangle":
        return [(0.0, -hh), (hw, hh), (-hw, hh)]
    if shape == "diamond":
        return [(0.0, -hh), (hw, 0.0), (0.0, hh), (-hw, 0.0)]
    if shape == "octagon":
        return [
            (hw * math.cos(math.radians(22.5 + 45 * k)), hh * math.sin(math.radians(22.5 + 45 * k)))
            for k in range(8)
        ]
    if shape == "circle":
        return [
            (hw * math.cos(math.radians(30 * k)), hh * math.sin(math.radians(30 * k)))
            for k in range(12)
        ]
    # square / rect_wide / rect_tall / crossbuck
    return [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]


def _append_poly_fan(
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    tris: list[tuple[int, int, int]],
    pts_3d: Sequence[tuple[float, float, float]],
    uv_pts: Sequence[tuple[float, float]],
    normal: tuple[float, float, float],
) -> None:
    if len(pts_3d) < 3:
        return
    base = len(positions)
    for p, uv in zip(pts_3d, uv_pts, strict=True):
        positions.append(p)
        normals.append(normal)
        uvs.append(uv)
    for i in range(1, len(pts_3d) - 1):
        tris.append((base, base + i, base + i + 1))


def _append_box(
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    tris: list[tuple[int, int, int]],
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    hx: float,
    hy: float,
    uv_rect: tuple[float, float, float, float],
) -> None:
    u0, v0, u1, v1 = uv_rect
    faces = [
        # (verts, normal)
        ([(cx - hx, cy - hy, z0), (cx + hx, cy - hy, z0), (cx + hx, cy - hy, z1), (cx - hx, cy - hy, z1)], (0.0, -1.0, 0.0)),
        ([(cx + hx, cy + hy, z0), (cx - hx, cy + hy, z0), (cx - hx, cy + hy, z1), (cx + hx, cy + hy, z1)], (0.0, 1.0, 0.0)),
        ([(cx - hx, cy + hy, z0), (cx - hx, cy - hy, z0), (cx - hx, cy - hy, z1), (cx - hx, cy + hy, z1)], (-1.0, 0.0, 0.0)),
        ([(cx + hx, cy - hy, z0), (cx + hx, cy + hy, z0), (cx + hx, cy + hy, z1), (cx + hx, cy - hy, z1)], (1.0, 0.0, 0.0)),
        ([(cx - hx, cy - hy, z1), (cx + hx, cy - hy, z1), (cx + hx, cy + hy, z1), (cx - hx, cy + hy, z1)], (0.0, 0.0, 1.0)),
        ([(cx - hx, cy + hy, z0), (cx + hx, cy + hy, z0), (cx + hx, cy - hy, z0), (cx - hx, cy - hy, z0)], (0.0, 0.0, -1.0)),
    ]
    for verts, norm in faces:
        _append_poly_fan(positions, normals, uvs, tris, verts, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], norm)


def _append_prism_pole(
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    tris: list[tuple[int, int, int]],
    z0: float,
    z1: float,
    radius: float,
    sides: int,
    uv_rect: tuple[float, float, float, float],
) -> None:
    u0, v0, u1, v1 = uv_rect
    for i in range(sides):
        a0 = 2.0 * math.pi * i / sides
        a1 = 2.0 * math.pi * (i + 1) / sides
        x0, y0 = radius * math.cos(a0), radius * math.sin(a0)
        x1, y1 = radius * math.cos(a1), radius * math.sin(a1)
        am = 0.5 * (a0 + a1)
        norm = (math.cos(am), math.sin(am), 0.0)
        _append_poly_fan(
            positions,
            normals,
            uvs,
            tris,
            [(x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1)],
            [(u0, v0), (u1, v0), (u1, v1), (u0, v1)],
            norm,
        )


def _append_crossbuck_blade(
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    tris: list[tuple[int, int, int]],
    *,
    p0: tuple[float, float],
    p1: tuple[float, float],
    blade_width: float,
    front_y: float,
    back_y: float,
    front_uv: tuple[float, float, float, float],
    steel_uv: tuple[float, float, float, float],
) -> None:
    """Emit one 3D diagonal crossbuck blade (front, galvanized back, and 4 side depth edges)."""
    dx = p1[0] - p0[0]
    dz = p1[1] - p0[1]
    length = math.hypot(dx, dz)
    if length <= 1e-6:
        return
    tx, tz = dx / length, dz / length
    # Left-hand perpendicular in XZ so (p0 -> p1) with +offset winds CCW facing (0, -1, 0).
    nx, nz = -tz, tx
    hw = blade_width * 0.5
    ox, oz = nx * hw, nz * hw

    # 4 blade corners in (x, z): bottom-left, bottom-right, top-right, top-left
    c_bl = (p0[0] - ox, p0[1] - oz)
    c_br = (p1[0] - ox, p1[1] - oz)
    c_tr = (p1[0] + ox, p1[1] + oz)
    c_tl = (p0[0] + ox, p0[1] + oz)

    u0, v0, u1, v1 = front_uv
    su0, sv0, su1, sv1 = steel_uv

    # Front face facing -Y
    _append_poly_fan(
        positions,
        normals,
        uvs,
        tris,
        [(c_bl[0], front_y, c_bl[1]), (c_br[0], front_y, c_br[1]), (c_tr[0], front_y, c_tr[1]), (c_tl[0], front_y, c_tl[1])],
        [(u0, v0), (u1, v0), (u1, v1), (u0, v1)],
        (0.0, -1.0, 0.0),
    )
    # Back face facing +Y (galvanized steel)
    _append_poly_fan(
        positions,
        normals,
        uvs,
        tris,
        [(c_br[0], back_y, c_br[1]), (c_bl[0], back_y, c_bl[1]), (c_tl[0], back_y, c_tl[1]), (c_tr[0], back_y, c_tr[1])],
        [(su0, sv0), (su1, sv0), (su1, sv1), (su0, sv1)],
        (0.0, 1.0, 0.0),
    )
    # Thin side depth edges (galvanized steel)
    edge_uv = [(su0, sv0), (su1, sv0), (su1, sv1), (su0, sv1)]
    edges = [
        (c_tl, c_tr, (nx, 0.0, nz)),
        (c_br, c_bl, (-nx, 0.0, -nz)),
        (c_bl, c_tl, (-tx, 0.0, -tz)),
        (c_tr, c_br, (tx, 0.0, tz)),
    ]
    for a, b, norm in edges:
        _append_poly_fan(
            positions,
            normals,
            uvs,
            tris,
            [(a[0], front_y, a[1]), (b[0], front_y, b[1]), (b[0], back_y, b[1]), (a[0], back_y, a[1])],
            edge_uv,
            norm,
        )


def _append_crossbuck_geometry(
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    tris: list[tuple[int, int, int]],
    *,
    width_m: float,
    height_m: float,
    center_z: float,
    front_y: float,
    back_y: float,
    front_uv_rect: tuple[float, float, float, float],
    steel_uv_rect: tuple[float, float, float, float],
) -> None:
    """Emit GOST 1.3.1 (X-blades) or 1.3.2 (X-blades + lower ^ chevron) 3D geometry."""
    u0, v0, u1, v1 = front_uv_rect
    du = u1 - u0
    dv = v1 - v0
    # Cell-relative UV bounds matching the horizontal strips drawn for 1.3.1 / 1.3.2 (256px cell):
    # Note: v0 = bottom of cell, v1 = top of cell.
    blade_uv = (
        u0 + (10.0 / 256.0) * du,
        v1 - (134.0 / 256.0) * dv,
        u0 + (246.0 / 256.0) * du,
        v1 - (42.0 / 256.0) * dv,
    )
    chev_uv = (
        u0 + (12.0 / 256.0) * du,
        v1 - (216.0 / 256.0) * dv,
        u0 + (244.0 / 256.0) * du,
        v1 - (168.0 / 256.0) * dv,
    )

    is_multi = height_m > 0.75
    cross_cz = center_z + (0.10 if is_multi else 0.0)
    ang = math.radians(24.0)
    hl = max(0.30, (width_m * 0.5) / math.cos(ang) - 0.04)
    dx = hl * math.cos(ang)
    dz = hl * math.sin(ang)
    blade_w = 0.15

    # Two X-blades, offset 2 mm in Y to eliminate Z-fighting at the crossing.
    _append_crossbuck_blade(
        positions,
        normals,
        uvs,
        tris,
        p0=(-dx, cross_cz - dz),
        p1=(dx, cross_cz + dz),
        blade_width=blade_w,
        front_y=front_y - 0.002,
        back_y=back_y - 0.002,
        front_uv=blade_uv,
        steel_uv=steel_uv_rect,
    )
    _append_crossbuck_blade(
        positions,
        normals,
        uvs,
        tris,
        p0=(-dx, cross_cz + dz),
        p1=(dx, cross_cz - dz),
        blade_width=blade_w,
        front_y=front_y,
        back_y=back_y,
        front_uv=blade_uv,
        steel_uv=steel_uv_rect,
    )

    if is_multi:
        # Lower ^ chevron bar for GOST 1.3.2 (multi-track railway crossing).
        ch_hw = width_m * 0.38
        apex_z = center_z - 0.17
        wing_z = center_z - 0.34
        chev_w = 0.11
        _append_crossbuck_blade(
            positions,
            normals,
            uvs,
            tris,
            p0=(-ch_hw, wing_z),
            p1=(0.0, apex_z),
            blade_width=chev_w,
            front_y=front_y,
            back_y=back_y,
            front_uv=chev_uv,
            steel_uv=steel_uv_rect,
        )
        _append_crossbuck_blade(
            positions,
            normals,
            uvs,
            tris,
            p0=(0.0, apex_z),
            p1=(ch_hw, wing_z),
            blade_width=chev_w,
            front_y=front_y,
            back_y=back_y,
            front_uv=chev_uv,
            steel_uv=steel_uv_rect,
        )


def _append_sign_geometry(
    *,
    shape: str,
    width_m: float,
    height_m: float,
    mount_z_m: float,
    front_uv_rect: tuple[float, float, float, float],
    steel_uv_rect: tuple[float, float, float, float],
    double_post: bool,
    lod0_pos: list[tuple[float, float, float]],
    lod0_nrm: list[tuple[float, float, float]],
    lod0_uv: list[tuple[float, float]],
    lod0_tris: list[tuple[int, int, int]],
    lod1_pos: list[tuple[float, float, float]],
    lod1_nrm: list[tuple[float, float, float]],
    lod1_uv: list[tuple[float, float]],
    lod1_tris: list[tuple[int, int, int]],
    col_pos: list[tuple[float, float, float]],
    col_nrm: list[tuple[float, float, float]],
    col_uv: list[tuple[float, float]],
    col_tris: list[tuple[int, int, int]],
    offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_rad: float = 0.0,
) -> None:
    """Append one sign's LOD0, LOD1, and Colmesh-1 geometry, rotated by ``yaw_rad`` and translated."""
    pole_top_z = mount_z_m + height_m * 0.48
    pole_bot_z = -0.25
    front_y = -0.042
    back_y = -0.032
    center_z = mount_z_m

    u0, v0, u1, v1 = front_uv_rect
    su0, sv0, su1, sv1 = steel_uv_rect
    hw = max(width_m * 0.5, 1e-4)
    hh = max(height_m * 0.5, 1e-4)
    post_xs = (-width_m * 0.28, width_m * 0.28) if double_post else (0.0,)

    l0_p: list[tuple[float, float, float]] = []
    l0_n: list[tuple[float, float, float]] = []
    l0_u: list[tuple[float, float]] = []
    l0_t: list[tuple[int, int, int]] = []
    for px in post_xs:
        b = len(l0_p)
        _append_prism_pole(l0_p, l0_n, l0_u, l0_t, pole_bot_z, pole_top_z, 0.032, 6, steel_uv_rect)
        if px != 0.0:
            for k in range(b, len(l0_p)):
                x, y, z = l0_p[k]
                l0_p[k] = (x + px, y, z)

    if shape == "crossbuck":
        _append_crossbuck_geometry(
            l0_p,
            l0_n,
            l0_u,
            l0_t,
            width_m=width_m,
            height_m=height_m,
            center_z=center_z,
            front_y=front_y,
            back_y=back_y,
            front_uv_rect=front_uv_rect,
            steel_uv_rect=steel_uv_rect,
        )
    else:
        outline = _shape_outline_xz(shape, width_m, height_m)
        front_pts = [(ox, front_y, center_z + oz) for ox, oz in outline]
        front_uvs = [
            (u0 + ((ox / hw) * 0.5 + 0.5) * (u1 - u0), v0 + ((oz / hh) * 0.5 + 0.5) * (v1 - v0))
            for ox, oz in outline
        ]
        _append_poly_fan(l0_p, l0_n, l0_u, l0_t, front_pts, front_uvs, (0.0, -1.0, 0.0))

        back_outline = list(reversed(outline))
        back_pts = [(ox, back_y, center_z + oz) for ox, oz in back_outline]
        back_uvs = [
            (su0 + ((ox / hw) * 0.5 + 0.5) * (su1 - su0), sv0 + ((oz / hh) * 0.5 + 0.5) * (sv1 - sv0))
            for ox, oz in back_outline
        ]
        _append_poly_fan(l0_p, l0_n, l0_u, l0_t, back_pts, back_uvs, (0.0, 1.0, 0.0))

        # Galvanized C-channel mounting brackets & pole clamps behind the sign plate
        if width_m >= 0.30 and height_m >= 0.30:
            br_hw = min(hw * 0.72, max(0.12, hw - 0.05))
            for bz_off in (-hh * 0.42, hh * 0.42):
                _append_box(
                    l0_p,
                    l0_n,
                    l0_u,
                    l0_t,
                    0.0,
                    -0.016,
                    center_z + bz_off - 0.016,
                    center_z + bz_off + 0.016,
                    br_hw,
                    0.016,
                    steel_uv_rect,
                )

    l1_p: list[tuple[float, float, float]] = []
    l1_n: list[tuple[float, float, float]] = []
    l1_u: list[tuple[float, float]] = []
    l1_t: list[tuple[int, int, int]] = []
    for px in post_xs:
        b = len(l1_p)
        _append_prism_pole(l1_p, l1_n, l1_u, l1_t, pole_bot_z, pole_top_z, 0.032, 4, steel_uv_rect)
        if px != 0.0:
            for k in range(b, len(l1_p)):
                x, y, z = l1_p[k]
                l1_p[k] = (x + px, y, z)
    if shape == "crossbuck":
        _append_crossbuck_geometry(
            l1_p,
            l1_n,
            l1_u,
            l1_t,
            width_m=width_m,
            height_m=height_m,
            center_z=center_z,
            front_y=front_y,
            back_y=back_y,
            front_uv_rect=front_uv_rect,
            steel_uv_rect=steel_uv_rect,
        )
    else:
        q_front = [
            (-hw, front_y, center_z - hh),
            (hw, front_y, center_z - hh),
            (hw, front_y, center_z + hh),
            (-hw, front_y, center_z + hh),
        ]
        q_uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        _append_poly_fan(l1_p, l1_n, l1_u, l1_t, q_front, q_uv, (0.0, -1.0, 0.0))
        q_back = [
            (-hw, back_y, center_z + hh),
            (hw, back_y, center_z + hh),
            (hw, back_y, center_z - hh),
            (-hw, back_y, center_z - hh),
        ]
        _append_poly_fan(
            l1_p,
            l1_n,
            l1_u,
            l1_t,
            q_back,
            [(su0, sv1), (su1, sv1), (su1, sv0), (su0, sv0)],
            (0.0, 1.0, 0.0),
        )

    c_p: list[tuple[float, float, float]] = []
    c_n: list[tuple[float, float, float]] = []
    c_u: list[tuple[float, float]] = []
    c_t: list[tuple[int, int, int]] = []
    for px in post_xs:
        _append_box(c_p, c_n, c_u, c_t, px, 0.0, 0.0, pole_top_z, 0.045, 0.045, steel_uv_rect)

    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)
    ox_t, oy_t, oz_t = offset_xyz

    def _merge(
        src_p: list[tuple[float, float, float]],
        src_n: list[tuple[float, float, float]],
        src_u: list[tuple[float, float]],
        src_t: list[tuple[int, int, int]],
        dst_p: list[tuple[float, float, float]],
        dst_n: list[tuple[float, float, float]],
        dst_u: list[tuple[float, float]],
        dst_t: list[tuple[int, int, int]],
    ) -> None:
        base = len(dst_p)
        if yaw_rad == 0.0 and ox_t == 0.0 and oy_t == 0.0 and oz_t == 0.0:
            dst_p.extend(src_p)
            dst_n.extend(src_n)
        else:
            for lx, ly, lz in src_p:
                dst_p.append((ox_t + cos_y * lx - sin_y * ly, oy_t + sin_y * lx + cos_y * ly, oz_t + lz))
            for nx, ny, nz in src_n:
                dst_n.append((cos_y * nx - sin_y * ny, sin_y * nx + cos_y * ny, nz))
        dst_u.extend(src_u)
        for a, b, c in src_t:
            dst_t.append((base + a, base + b, base + c))

    _merge(l0_p, l0_n, l0_u, l0_t, lod0_pos, lod0_nrm, lod0_uv, lod0_tris)
    _merge(l1_p, l1_n, l1_u, l1_t, lod1_pos, lod1_nrm, lod1_uv, lod1_tris)
    _merge(c_p, c_n, c_u, c_t, col_pos, col_nrm, col_uv, col_tris)


def _build_sign_collada_xml(
    mesh_id: str,
    *,
    lod0_pos: list[tuple[float, float, float]],
    lod0_nrm: list[tuple[float, float, float]],
    lod0_uv: list[tuple[float, float]],
    lod0_tris_by_mat: dict[str, list[tuple[int, int, int]]],
    lod1_pos: list[tuple[float, float, float]],
    lod1_nrm: list[tuple[float, float, float]],
    lod1_uv: list[tuple[float, float]],
    lod1_tris_by_mat: dict[str, list[tuple[int, int, int]]],
    col_pos: list[tuple[float, float, float]],
    col_nrm: list[tuple[float, float, float]],
    col_tri: list[tuple[int, int, int]],
    nulldetail_px: int = SIGN_NULLDETAIL_PX,
) -> str:
    """Serialize multi-material sign LOD0/LOD1/Colmesh-1/nulldetail COLLADA 1.4.1 XML."""
    mats_ordered = sorted(set(lod0_tris_by_mat.keys()) | set(lod1_tris_by_mat.keys()))

    def _geom_xml(
        gid: str,
        pos: list[tuple[float, float, float]],
        nrm: list[tuple[float, float, float]],
        uv: list[tuple[float, float]],
        tris_by_mat: dict[str, list[tuple[int, int, int]]] | None,
        flat_tris: list[tuple[int, int, int]] | None,
    ) -> str:
        p_txt = _fmt_floats([c for p in pos for c in p])
        n_txt = _fmt_floats([c for n in nrm for c in n])
        with_uv = tris_by_mat is not None
        uv_src = ""
        uv_inp = ""
        tri_blocks: list[str] = []
        if with_uv and tris_by_mat is not None:
            uv_txt = _fmt_floats([c for t in uv for c in t], prec=6)
            uv_src = f"""
        <source id="{gid}-map1">
          <float_array id="{gid}-map1-array" count="{len(uv) * 2}">{uv_txt}</float_array>
          <technique_common><accessor source="#{gid}-map1-array" count="{len(uv)}" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common>
        </source>"""
            uv_inp = f'\n          <input semantic="TEXCOORD" source="#{gid}-map1" offset="2" set="0"/>'
            for mname in mats_ordered:
                mtris = tris_by_mat.get(mname, ())
                if not mtris:
                    continue
                p_str = " ".join(f"{a} {a} {a} {b} {b} {b} {c} {c} {c}" for a, b, c in mtris)
                smat = escape(mname)
                tri_blocks.append(
                    f"""        <triangles material="{smat}" count="{len(mtris)}">
          <input semantic="VERTEX" source="#{gid}-vtx" offset="0"/>
          <input semantic="NORMAL" source="#{gid}-nrm" offset="1"/>{uv_inp}
          <p>{p_str}</p>
        </triangles>"""
                )
        elif flat_tris is not None:
            p_str = " ".join(f"{a} {a} {b} {b} {c} {c}" for a, b, c in flat_tris)
            tri_blocks.append(
                f"""        <triangles count="{len(flat_tris)}">
          <input semantic="VERTEX" source="#{gid}-vtx" offset="0"/>
          <input semantic="NORMAL" source="#{gid}-nrm" offset="1"/>
          <p>{p_str}</p>
        </triangles>"""
            )
        tris_xml = "\n".join(tri_blocks)
        return f"""    <geometry id="{gid}" name="{gid}">
      <mesh>
        <source id="{gid}-pos">
          <float_array id="{gid}-pos-array" count="{len(pos) * 3}">{p_txt}</float_array>
          <technique_common><accessor source="#{gid}-pos-array" count="{len(pos)}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
        </source>
        <source id="{gid}-nrm">
          <float_array id="{gid}-nrm-array" count="{len(nrm) * 3}">{n_txt}</float_array>
          <technique_common><accessor source="#{gid}-nrm-array" count="{len(nrm)}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
        </source>{uv_src}
        <vertices id="{gid}-vtx"><input semantic="POSITION" source="#{gid}-pos"/></vertices>
{tris_xml}
      </mesh>
    </geometry>"""

    effects_xml = "\n".join(
        f"""    <effect id="{escape(m)}-effect">
      <profile_COMMON>
        <technique sid="common"><lambert><diffuse><color>0.85 0.85 0.85 1</color></diffuse></lambert></technique>
      </profile_COMMON>
    </effect>"""
        for m in mats_ordered
    )
    materials_xml = "\n".join(
        f'    <material id="{escape(m)}" name="{escape(m)}"><instance_effect url="#{escape(m)}-effect"/></material>'
        for m in mats_ordered
    )
    bind_mats_xml = "".join(
        f'<instance_material symbol="{escape(m)}" target="#{escape(m)}"><bind_vertex_input semantic="CHANNEL1" input_semantic="TEXCOORD" input_set="0"/></instance_material>'
        for m in mats_ordered
    )

    smid = escape(mesh_id)
    g0_id = f"{smid}_a40-mesh"
    g1_id = f"{smid}_a12-mesh"
    gc_id = f"{smid}-colmesh"

    return f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor><author>ivanovo2beam</author></contributor>
    <created>{_FIXED_TIMESTAMP}</created>
    <modified>{_FIXED_TIMESTAMP}</modified>
    <unit name="meter" meter="1"/>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_effects>
{effects_xml}
  </library_effects>
  <library_materials>
{materials_xml}
  </library_materials>
  <library_geometries>
{_geom_xml(g0_id, lod0_pos, lod0_nrm, lod0_uv, lod0_tris_by_mat, None)}
{_geom_xml(g1_id, lod1_pos, lod1_nrm, lod1_uv, lod1_tris_by_mat, None)}
{_geom_xml(gc_id, col_pos, col_nrm, [], None, col_tri)}
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="base00" name="base00" type="NODE">
        <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        <node id="start01" name="start01" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
          <node id="{smid}_a40" name="{smid}_a40" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{g0_id}" name="{smid}_a40">
              <bind_material><technique_common>{bind_mats_xml}</technique_common></bind_material>
            </instance_geometry>
          </node>
          <node id="{smid}_a12" name="{smid}_a12" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{g1_id}" name="{smid}_a12">
              <bind_material><technique_common>{bind_mats_xml}</technique_common></bind_material>
            </instance_geometry>
          </node>
          <node id="Colmesh-1" name="Colmesh-1" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{gc_id}" name="Colmesh-1"/>
          </node>
        </node>
        <node id="collision-1" name="collision-1" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>
        <node id="nulldetail{int(nulldetail_px)}" name="nulldetail{int(nulldetail_px)}" type="NODE">
          <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
"""


def build_sign_mesh_xml(
    mesh_id: str,
    *,
    shape: str,
    width_m: float,
    height_m: float,
    mount_z_m: float,
    front_uv_rect: tuple[float, float, float, float],
    steel_uv_rect: tuple[float, float, float, float],
    material_name: str,
    double_post: bool = False,
    nulldetail_px: int = SIGN_NULLDETAIL_PX,
) -> str:
    """Build a BeamNG COLLADA 1.4.1 sign ``.dae`` XML string.

    Geometry faces local ``-Y`` so :func:`_sign_yaw_for_travel` aims the sign
    directly at approaching vehicles. Includes ``LOD0`` (detail 40), ``LOD1``
    (detail 12), ``nulldetail2``, and a lightweight ``Colmesh-1`` pole box.
    """
    lod0_pos: list[tuple[float, float, float]] = []
    lod0_nrm: list[tuple[float, float, float]] = []
    lod0_uv: list[tuple[float, float]] = []
    lod0_tri: list[tuple[int, int, int]] = []
    lod1_pos: list[tuple[float, float, float]] = []
    lod1_nrm: list[tuple[float, float, float]] = []
    lod1_uv: list[tuple[float, float]] = []
    lod1_tri: list[tuple[int, int, int]] = []
    col_pos: list[tuple[float, float, float]] = []
    col_nrm: list[tuple[float, float, float]] = []
    col_uv: list[tuple[float, float]] = []
    col_tri: list[tuple[int, int, int]] = []

    _append_sign_geometry(
        shape=shape,
        width_m=width_m,
        height_m=height_m,
        mount_z_m=mount_z_m,
        front_uv_rect=front_uv_rect,
        steel_uv_rect=steel_uv_rect,
        double_post=double_post,
        lod0_pos=lod0_pos,
        lod0_nrm=lod0_nrm,
        lod0_uv=lod0_uv,
        lod0_tris=lod0_tri,
        lod1_pos=lod1_pos,
        lod1_nrm=lod1_nrm,
        lod1_uv=lod1_uv,
        lod1_tris=lod1_tri,
        col_pos=col_pos,
        col_nrm=col_nrm,
        col_uv=col_uv,
        col_tris=col_tri,
    )
    return _build_sign_collada_xml(
        mesh_id,
        lod0_pos=lod0_pos,
        lod0_nrm=lod0_nrm,
        lod0_uv=lod0_uv,
        lod0_tris_by_mat={material_name: lod0_tri},
        lod1_pos=lod1_pos,
        lod1_nrm=lod1_nrm,
        lod1_uv=lod1_uv,
        lod1_tris_by_mat={material_name: lod1_tri},
        col_pos=col_pos,
        col_nrm=col_nrm,
        col_tri=col_tri,
        nulldetail_px=nulldetail_px,
    )


def build_sign_chunk_xml(
    chunk_id: str,
    items: Sequence[dict[str, Any]],
    *,
    chunk_origin: tuple[float, float, float],
    nulldetail_px: int = SIGN_NULLDETAIL_PX,
) -> str:
    """Build a spatially chunked multi-material COLLADA 1.4.1 ``.dae`` for signs."""
    lod0_pos: list[tuple[float, float, float]] = []
    lod0_nrm: list[tuple[float, float, float]] = []
    lod0_uv: list[tuple[float, float]] = []
    lod0_tris_by_mat: dict[str, list[tuple[int, int, int]]] = {}
    lod1_pos: list[tuple[float, float, float]] = []
    lod1_nrm: list[tuple[float, float, float]] = []
    lod1_uv: list[tuple[float, float]] = []
    lod1_tris_by_mat: dict[str, list[tuple[int, int, int]]] = {}
    col_pos: list[tuple[float, float, float]] = []
    col_nrm: list[tuple[float, float, float]] = []
    col_uv: list[tuple[float, float]] = []
    col_tri: list[tuple[int, int, int]] = []

    ox, oy, oz = chunk_origin
    for item in items:
        if item.get("is_overhead_gantry"):
            _append_overhead_gantry_geometry(
                plan=item["gantry_plan"],
                mounts_uv=item["mounts_uv"],
                steel_uv_rect=item["steel_uv_rect"],
                lod0_pos=lod0_pos,
                lod0_nrm=lod0_nrm,
                lod0_uv=lod0_uv,
                lod0_tris_by_mat=lod0_tris_by_mat,
                lod1_pos=lod1_pos,
                lod1_nrm=lod1_nrm,
                lod1_uv=lod1_uv,
                lod1_tris_by_mat=lod1_tris_by_mat,
                col_pos=col_pos,
                col_nrm=col_nrm,
                col_uv=col_uv,
                col_tris=col_tri,
                offset_xyz=(float(item["x"]) - ox, float(item["y"]) - oy, float(item["z"]) - oz),
                yaw_rad=float(item["yaw_rad"]),
            )
            continue
        mat_name = str(item["material_name"])
        l0_t = lod0_tris_by_mat.setdefault(mat_name, [])
        l1_t = lod1_tris_by_mat.setdefault(mat_name, [])
        _append_sign_geometry(
            shape=str(item["shape"]),
            width_m=float(item["width_m"]),
            height_m=float(item["height_m"]),
            mount_z_m=float(item["mount_z_m"]),
            front_uv_rect=item["front_uv_rect"],
            steel_uv_rect=item["steel_uv_rect"],
            double_post=bool(item["double_post"]),
            lod0_pos=lod0_pos,
            lod0_nrm=lod0_nrm,
            lod0_uv=lod0_uv,
            lod0_tris=l0_t,
            lod1_pos=lod1_pos,
            lod1_nrm=lod1_nrm,
            lod1_uv=lod1_uv,
            lod1_tris=l1_t,
            col_pos=col_pos,
            col_nrm=col_nrm,
            col_uv=col_uv,
            col_tris=col_tri,
            offset_xyz=(float(item["x"]) - ox, float(item["y"]) - oy, float(item["z"]) - oz),
            yaw_rad=float(item["yaw_rad"]),
        )

    return _build_sign_collada_xml(
        chunk_id,
        lod0_pos=lod0_pos,
        lod0_nrm=lod0_nrm,
        lod0_uv=lod0_uv,
        lod0_tris_by_mat=lod0_tris_by_mat,
        lod1_pos=lod1_pos,
        lod1_nrm=lod1_nrm,
        lod1_uv=lod1_uv,
        lod1_tris_by_mat=lod1_tris_by_mat,
        col_pos=col_pos,
        col_nrm=col_nrm,
        col_tri=col_tri,
        nulldetail_px=nulldetail_px,
    )


@lru_cache(maxsize=1)
def _cached_p4_atlas_png_bytes() -> tuple[bytes, bytes, bytes]:
    """Rasterize and cache deterministic P4 atlas PNG bytes for repeated builds."""
    from ivanovo2beam.roads._raster import CompatImage, _encode_png

    base_img, rough_img, metal_img = build_gost_p4_atlas_images()
    out: list[bytes] = []
    for img in (base_img, rough_img, metal_img):
        if isinstance(img, CompatImage):
            out.append(_encode_png(img._data, img.mode))
        else:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            out.append(buf.getvalue())
    return (out[0], out[1], out[2])


def _p4_mount_z(code: str) -> float:
    if code in {"1.34.1", "1.34.2", "1.34.3"}:
        return 1.45
    if code == "delineator_c1":
        return 0.50
    if code == "bridge_reflector":
        return 0.95
    return 2.15 if code.startswith("5.") else (0.95 if code in {"4.2.1", "4.2.2"} else 1.95)


def _p5_mount_z(gost_code: str) -> float:
    if gost_code == "5.15.1":
        return 2.25
    return 1.35 if gost_code == "6.13" else (2.35 if gost_code in {"6.10.1", "6.10.2"} else 2.25)


def emit_p4_sign_assets(
    level_dir: Path,
    level_id: str,
    *,
    write_templates: bool = True,
) -> tuple[dict[str, Path], Path]:
    """Emit shared P4 GOST atlas textures, ``main.materials.json``, and optional ``.dae`` templates."""
    sign_dir = level_dir / "art" / "shapes" / "signage"
    sign_dir.mkdir(parents=True, exist_ok=True)

    base_bytes, rough_bytes, metal_bytes = _cached_p4_atlas_png_bytes()
    base_name = "gost_signs_atlas_b.color.png"
    rough_name = "gost_signs_atlas_r.data.png"
    metal_name = "gost_signs_atlas_m.data.png"
    (sign_dir / base_name).write_bytes(base_bytes)
    (sign_dir / rough_name).write_bytes(rough_bytes)
    (sign_dir / metal_name).write_bytes(metal_bytes)

    steel_uv = _cell_uv_rect(*_GALV_CELL)
    templates: dict[str, Path] = {}
    if write_templates:
        for code, spec in GOST_SIGN_CATALOG.items():
            mount_z = _p4_mount_z(code)
            dae_name = f"sign_{spec.slug}.dae"
            dae_path = sign_dir / dae_name
            xml = build_sign_mesh_xml(
                f"gost_{spec.slug}",
                shape=spec.shape,
                width_m=spec.width_m,
                height_m=spec.height_m,
                mount_z_m=mount_z,
                front_uv_rect=spec.uv_rect,
                steel_uv_rect=steel_uv,
                material_name=GOST_P4_MATERIAL,
                double_post=spec.width_m >= 1.25,
            )
            dae_path.write_text(xml, encoding="utf-8")
            templates[code] = dae_path

    mat_path = _write_signage_materials(
        sign_dir,
        level_id,
        {
            GOST_P4_MATERIAL: {
                "name": GOST_P4_MATERIAL,
                "mapTo": GOST_P4_MATERIAL,
                "class": "Material",
                "persistentId": stable_uuid(level_id, "Material", GOST_P4_MATERIAL),
                "Stages": [
                    {
                        "baseColorMap": f"/levels/{level_id}/art/shapes/signage/{base_name}",
                        "roughnessMap": f"/levels/{level_id}/art/shapes/signage/{rough_name}",
                        "metallicMap": f"/levels/{level_id}/art/shapes/signage/{metal_name}",
                        "roughnessFactor": 1.0,
                        "metallicFactor": 1.0,
                    },
                    {},
                    {},
                    {},
                ],
                "version": 1.5,
            }
        },
    )
    return templates, mat_path


def _write_signage_materials(sign_dir: Path, level_id: str, new_entries: dict[str, Any]) -> Path:
    _ = level_id
    mat_path = sign_dir / "main.materials.json"
    doc: dict[str, Any] = {}
    if mat_path.is_file():
        try:
            existing = json.loads(mat_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                doc.update(existing)
        except (OSError, ValueError):
            pass
    doc.update(new_entries)
    mat_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return mat_path


# --------------------------------------------------------------------------- #
# P5 Dynamic Cyrillic Atlas Baker (2048x1024, 4 px gutters, <= 4 materials)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class CyrillicBoardSpec:
    """Specification of a unique P5 Cyrillic directional, settlement, river, or km plate."""

    board_id: str
    gost_code: str  # "6.10.1", "6.10.2", "6.13", "river", "5.23.1", "5.24.1", "5.23.2", "5.24.2"
    lines: tuple[str, ...]
    width_m: float
    height_m: float
    is_blue: bool = True
    arrow: str = ""  # "", "left", "right", "straight", "slight_left", "slight_right"
    road_ref: str = ""
    distances_km: tuple[int | None, ...] = ()
    has_end_slash: bool = False
    px_width: int = 256
    px_height: int = 128
    lane_turns: tuple[tuple[str, ...], ...] = ()

    @property
    def content_key(self) -> str:
        raw = json.dumps(
            {
                "gost": self.gost_code,
                "lines": self.lines,
                "blue": self.is_blue,
                "arrow": self.arrow,
                "ref": self.road_ref,
                "km": self.distances_km,
                "slash": self.has_end_slash,
                "lanes": [list(t) for t in self.lane_turns],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True, slots=True)
class PackedBoardSlot:
    """Atlas placement and UV rect for one unique P5 board."""

    board: CyrillicBoardSpec
    page_index: int
    material_name: str
    pixel_box: tuple[int, int, int, int]
    uv_rect: tuple[float, float, float, float]
    steel_uv_rect: tuple[float, float, float, float]


@dataclass(slots=True)
class PackedCyrillicAtlasResult:
    """Output of packing unique P5 boards into ``<= 4`` ``2048x1024`` atlases."""

    pages: list[Image.Image] = field(default_factory=list)
    material_names: list[str] = field(default_factory=list)
    slots_by_key: dict[str, PackedBoardSlot] = field(default_factory=dict)


def _normalize_lane_turn_set(allowances: Sequence[str]) -> set[str]:
    dirs: set[str] = set()
    for tok in allowances:
        t = tok.strip().lower()
        if t == "through":
            dirs.add("through")
        elif t in {"left", "slight_left", "sharp_left"}:
            dirs.add("left")
        elif t in {"right", "slight_right", "sharp_right"}:
            dirs.add("right")
        elif t == "reverse":
            dirs.add("reverse")
    return dirs or {"through"}


def _draw_lane_turn_glyph(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    col_w: float,
    h: float,
    allowances: Sequence[str],
) -> None:
    """Draw authentic Russian GOST 5.15.1 / 5.15.2 white lane arrow glyph inside one lane column."""
    dirs = _normalize_lane_turn_set(allowances)
    scale = min(col_w, h)
    aw = max(4.0, scale * 0.10)
    hl = max(10.0, scale * 0.22)
    hw = max(14.0, scale * 0.30)
    y_bot = cy + h * 0.36
    y_top = cy - h * 0.34
    y_split = cy + h * 0.04
    dx_turn = min(col_w * 0.36, h * 0.34)

    has_through = "through" in dirs
    has_left = "left" in dirs
    has_right = "right" in dirs
    has_rev = "reverse" in dirs

    if has_through:
        _draw_arrow(draw, (cx, y_bot), (cx, y_top), width=aw, head_len=hl, head_w=hw, fill=_COL_WHITE)
    else:
        # Vertical trunk rising from bottom up to turn branch elbow
        hw_s = aw * 0.5
        draw.rectangle((cx - hw_s, y_split - hw_s, cx + hw_s, y_bot), fill=_COL_WHITE)

    if has_left:
        _draw_arrow(
            draw,
            (cx, y_split),
            (cx - dx_turn, y_split - (h * 0.14 if has_through else h * 0.18)),
            width=aw * 0.92,
            head_len=hl * 0.85,
            head_w=hw * 0.88,
            fill=_COL_WHITE,
        )
    if has_right:
        _draw_arrow(
            draw,
            (cx, y_split),
            (cx + dx_turn, y_split - (h * 0.14 if has_through else h * 0.18)),
            width=aw * 0.92,
            head_len=hl * 0.85,
            head_w=hw * 0.88,
            fill=_COL_WHITE,
        )
    if has_rev:
        # U-turn arc to the left & downward
        arc_x = cx - dx_turn * 0.72
        draw.line([(cx, y_split), (arc_x, y_split)], fill=_COL_WHITE, width=max(2, int(round(aw * 0.85))))
        _draw_arrow(
            draw,
            (arc_x, y_split),
            (arc_x, y_bot - h * 0.06),
            width=aw * 0.85,
            head_len=hl * 0.75,
            head_w=hw * 0.78,
            fill=_COL_WHITE,
        )


def _render_cyrillic_board_image(board: CyrillicBoardSpec, px_w: int, px_h: int) -> Image.Image:
    """Render one crisp Cyrillic or dynamic GOST 5.15.1 / 5.15.2 board onto a ``(px_w, px_h)`` RGBA image."""
    bg = _COL_BLUE if board.is_blue else _COL_WHITE
    fg = _COL_WHITE if board.is_blue else _COL_BLACK
    img = Image.new("RGBA", (px_w, px_h), bg)
    draw = ImageDraw.Draw(img)

    # Outer border
    draw.rectangle((0, 0, px_w - 1, px_h - 1), outline=fg, width=max(3, px_h // 24))

    if board.gost_code in {"5.15.1", "5.15.2"}:
        # Authentic Russian GOST blue lane-direction board with crisp white frame & lane arrows
        pad = max(4, min(px_w, px_h) // 18)
        draw.rectangle((0, 0, px_w - 1, px_h - 1), fill=_COL_WHITE, outline=_COL_BLACK, width=2)
        draw.rectangle((pad, pad, px_w - pad - 1, px_h - pad - 1), fill=_COL_BLUE)
        lanes = board.lane_turns if board.lane_turns else (("through",),)
        n_lanes = max(1, len(lanes))
        inner_w = max(16.0, float(px_w - 2 * pad))
        inner_h = max(16.0, float(px_h - 2 * pad))
        col_w = inner_w / float(n_lanes)
        for li, allowances in enumerate(lanes):
            lx = pad + (li + 0.5) * col_w
            _draw_lane_turn_glyph(draw, lx, pad + inner_h * 0.5, col_w * 0.90, inner_h * 0.88, allowances)
            if board.gost_code == "5.15.1" and li < n_lanes - 1:
                sep_x = int(round(pad + (li + 1) * col_w))
                dash_step = max(8, int(inner_h / 6))
                for dy in range(pad + 6, px_h - pad - 6, dash_step):
                    draw.line(
                        [(sep_x, dy), (sep_x, min(px_h - pad - 6, dy + dash_step // 2))],
                        fill=_COL_WHITE,
                        width=max(2, px_h // 44),
                    )
        return img

    if board.gost_code == "6.13":
        # Kilometer marker: bold integer number
        label = board.lines[0] if board.lines else "0"
        font = _load_cyrillic_font(int(px_h * 0.56), bold=True)
        _draw_centered_text(draw, px_w * 0.5, px_h * 0.5, label, font, fg)
        return img

    if board.gost_code in {"5.23.1", "5.24.1", "5.23.2", "5.24.2"}:
        name = (board.lines[0] if board.lines else "").upper()
        fsize = max(14, int(px_h * 0.44))
        font = _load_cyrillic_font(fsize, bold=True)
        tw, _ = _text_size(draw, name, font)
        while tw > px_w * 0.86 and fsize > 12:
            fsize -= 2
            font = _load_cyrillic_font(fsize, bold=True)
            tw, _ = _text_size(draw, name, font)
        _draw_centered_text(draw, px_w * 0.5, px_h * 0.5, name, font, fg)
        if board.has_end_slash or board.gost_code.startswith("5.24"):
            draw.line([(8, px_h - 8), (px_w - 8, 8)], fill=_COL_RED, width=max(4, px_h // 10))
        return img

    if board.gost_code == "river":
        label = board.lines[0] if board.lines else ""
        fsize = max(14, int(px_h * 0.46))
        font = _load_cyrillic_font(fsize, bold=True)
        tw, _ = _text_size(draw, label, font)
        while tw > px_w * 0.88 and fsize > 12:
            fsize -= 2
            font = _load_cyrillic_font(fsize, bold=True)
            tw, _ = _text_size(draw, label, font)
        _draw_centered_text(draw, px_w * 0.5, px_h * 0.5, label, font, fg)
        return img

    # 6.10.1 / 6.10.2 directional boards with optional arrow & km column
    pad_x = max(8, int(px_w * 0.05))
    text_x0 = pad_x
    text_x1 = px_w - pad_x
    arrow_cx: float | None = None
    if board.arrow == "left":
        arrow_cx = pad_x + px_h * 0.25
        text_x0 = int(arrow_cx + px_h * 0.24)
    elif board.arrow == "right":
        arrow_cx = px_w - pad_x - px_h * 0.25
        text_x1 = int(arrow_cx - px_h * 0.24)
    elif board.arrow in {"straight", "slight_left", "slight_right"}:
        arrow_cx = pad_x + px_h * 0.25
        text_x0 = int(arrow_cx + px_h * 0.24)

    if arrow_cx is not None:
        acy = px_h * 0.5
        alen = min(px_h * 0.30, 64.0)
        aw = max(4.0, px_h * 0.065)
        if board.arrow == "left":
            _draw_arrow(draw, (arrow_cx + alen * 0.6, acy), (arrow_cx - alen * 0.6, acy), width=aw, head_len=alen * 0.55, head_w=aw * 2.5, fill=fg)
        elif board.arrow == "right":
            _draw_arrow(draw, (arrow_cx - alen * 0.6, acy), (arrow_cx + alen * 0.6, acy), width=aw, head_len=alen * 0.55, head_w=aw * 2.5, fill=fg)
        elif board.arrow == "slight_left":
            _draw_arrow(draw, (arrow_cx + alen * 0.4, acy + alen * 0.5), (arrow_cx - alen * 0.4, acy - alen * 0.5), width=aw, head_len=alen * 0.55, head_w=aw * 2.5, fill=fg)
        elif board.arrow == "slight_right":
            _draw_arrow(draw, (arrow_cx - alen * 0.4, acy + alen * 0.5), (arrow_cx + alen * 0.4, acy - alen * 0.5), width=aw, head_len=alen * 0.55, head_w=aw * 2.5, fill=fg)
        else:
            _draw_arrow(draw, (arrow_cx, acy + alen * 0.65), (arrow_cx, acy - alen * 0.65), width=aw, head_len=alen * 0.55, head_w=aw * 2.5, fill=fg)

    lines = list(board.lines) or ([board.road_ref] if board.road_ref else [])
    n_lines = max(1, len(lines))
    avail_w = max(24, text_x1 - text_x0)
    row_h = (px_h - 12) / n_lines
    fsize = max(14, int(row_h * 0.62))
    font = _load_cyrillic_font(fsize, bold=True)

    for idx, line in enumerate(lines):
        km_val = board.distances_km[idx] if idx < len(board.distances_km) else None
        full_txt = f"{line}  {km_val}" if km_val is not None else line
        cur_fs = fsize
        cur_font = font
        tw, _ = _text_size(draw, full_txt, cur_font)
        while tw > avail_w and cur_fs > 10:
            cur_fs -= 2
            cur_font = _load_cyrillic_font(cur_fs, bold=True)
            tw, _ = _text_size(draw, full_txt, cur_font)
        ly = 6 + (idx + 0.5) * row_h
        if km_val is not None:
            bbox_n = draw.textbbox((0, 0), line, font=cur_font)
            bbox_k = draw.textbbox((0, 0), str(km_val), font=cur_font)
            th = bbox_n[3] - bbox_n[1]
            draw.text((text_x0 - bbox_n[0], ly - th * 0.5 - bbox_n[1]), line, font=cur_font, fill=fg)
            kw = bbox_k[2] - bbox_k[0]
            draw.text((text_x1 - kw - bbox_k[0], ly - th * 0.5 - bbox_k[1]), str(km_val), font=cur_font, fill=fg)
        else:
            _draw_centered_text(draw, 0.5 * (text_x0 + text_x1), ly, full_txt, cur_font, fg)

    return img


def _pack_boards_pass(
    items: Sequence[CyrillicBoardSpec],
    *,
    atlas_width: int,
    atlas_height: int,
    gutter_px: int,
    sw_x0: int,
    sw_y0: int,
    swatch_size: int,
    sw_uv: tuple[float, float, float, float],
    scale: float,
    max_pages: int | None,
) -> tuple[PackedCyrillicAtlasResult, bool]:
    """Shelf-pack ``items`` at ``scale``; returns ``(result, overflowed)``."""
    pages_imgs: list[Image.Image] = []
    mat_names: list[str] = []
    slots: dict[str, PackedBoardSlot] = {}

    cur_page = 0
    cur_img = Image.new("RGBA", (atlas_width, atlas_height), _COL_GALV)
    cur_x = gutter_px
    cur_y = gutter_px
    shelf_h = 0

    for b in items:
        pw = max(32, int(round(b.px_width * scale)))
        ph = max(24, int(round(b.px_height * scale)))
        max_x_limit = atlas_width - gutter_px
        if cur_y + ph >= sw_y0 - gutter_px:
            max_x_limit = min(max_x_limit, sw_x0 - gutter_px)

        if cur_x + pw > max_x_limit:
            cur_x = gutter_px
            cur_y += shelf_h + gutter_px
            shelf_h = 0

        if cur_y + ph > atlas_height - gutter_px:
            pages_imgs.append(cur_img)
            mat_names.append(f"{P5_MATERIAL_PREFIX}{cur_page}")
            cur_page += 1
            if max_pages is not None and cur_page >= max_pages:
                return PackedCyrillicAtlasResult(pages=pages_imgs, material_names=mat_names, slots_by_key=slots), True
            cur_img = Image.new("RGBA", (atlas_width, atlas_height), _COL_GALV)
            cur_x = gutter_px
            cur_y = gutter_px
            shelf_h = 0

        board_img = _render_cyrillic_board_image(b, pw, ph)
        cur_img.paste(board_img, (cur_x, cur_y))
        box = (cur_x, cur_y, cur_x + pw, cur_y + ph)
        uv_rect = (
            cur_x / atlas_width,
            1.0 - (cur_y + ph) / atlas_height,
            (cur_x + pw) / atlas_width,
            1.0 - cur_y / atlas_height,
        )
        mat_name = f"{P5_MATERIAL_PREFIX}{cur_page}"
        slots[b.content_key] = PackedBoardSlot(
            board=b,
            page_index=cur_page,
            material_name=mat_name,
            pixel_box=box,
            uv_rect=uv_rect,
            steel_uv_rect=sw_uv,
        )
        cur_x += pw + gutter_px
        shelf_h = max(shelf_h, ph)

    pages_imgs.append(cur_img)
    mat_names.append(f"{P5_MATERIAL_PREFIX}{cur_page}")
    for page_img in pages_imgs:
        pdraw = ImageDraw.Draw(page_img)
        pdraw.rectangle((sw_x0, sw_y0, sw_x0 + swatch_size, sw_y0 + swatch_size), fill=_COL_GALV)
        for px in range(sw_x0, sw_x0 + swatch_size, 3):
            shade = 190 + ((px * 11) % 18)
            pdraw.line([(px, sw_y0), (px, sw_y0 + swatch_size)], fill=(shade, shade + 4, shade + 8, 255), width=1)
    return PackedCyrillicAtlasResult(pages=pages_imgs, material_names=mat_names, slots_by_key=slots), False


def pack_cyrillic_boards(
    boards: Sequence[CyrillicBoardSpec],
    *,
    atlas_width: int = P5_ATLAS_WIDTH,
    atlas_height: int = P5_ATLAS_HEIGHT,
    gutter_px: int = P5_ATLAS_GUTTER_PX,
    max_pages: int = MAX_P5_ATLAS_PAGES,
) -> PackedCyrillicAtlasResult:
    """Shelf-pack unique P5 Cyrillic boards into ``2048x2048`` atlases without dropping boards.

    Steps down raster scale up to 4 times to fit inside ``max_pages`` material
    slots, then spills onto additional atlas pages if a very large region
    still exceeds ``max_pages`` so every referenced board gets a valid slot.
    """
    unique_by_key: dict[str, CyrillicBoardSpec] = {}
    for b in boards:
        unique_by_key.setdefault(b.content_key, b)
    if not unique_by_key:
        return PackedCyrillicAtlasResult()

    # Reserve bottom-right corner (32x32 + gutter) for galvanized swatch
    swatch_size = 32
    sw_x0 = atlas_width - gutter_px - swatch_size
    sw_y0 = atlas_height - gutter_px - swatch_size
    sw_uv = (
        sw_x0 / atlas_width,
        1.0 - (sw_y0 + swatch_size) / atlas_height,
        (sw_x0 + swatch_size) / atlas_width,
        1.0 - sw_y0 / atlas_height,
    )

    items = sorted(unique_by_key.values(), key=lambda b: (-b.px_height, -b.px_width, b.content_key))

    scale = 1.0
    for _ in range(4):
        result, overflow = _pack_boards_pass(
            items,
            atlas_width=atlas_width,
            atlas_height=atlas_height,
            gutter_px=gutter_px,
            sw_x0=sw_x0,
            sw_y0=sw_y0,
            swatch_size=swatch_size,
            sw_uv=sw_uv,
            scale=scale,
            max_pages=max_pages,
        )
        if not overflow:
            return result
        scale *= 0.78

    # Never drop boards on dense corridor builds: spill onto extra pages at crisp ~0.78x scale.
    result, _ = _pack_boards_pass(
        items,
        atlas_width=atlas_width,
        atlas_height=atlas_height,
        gutter_px=gutter_px,
        sw_x0=sw_x0,
        sw_y0=sw_y0,
        swatch_size=swatch_size,
        sw_uv=sw_uv,
        scale=0.78,
        max_pages=None,
    )
    return result


def emit_p5_cyrillic_atlases(
    boards: Sequence[CyrillicBoardSpec],
    level_dir: Path,
    level_id: str,
    *,
    write_daes: bool = True,
) -> tuple[PackedCyrillicAtlasResult, dict[str, Path]]:
    """Bake P5 Cyrillic atlases, update ``main.materials.json``, and optionally write plate ``.dae`` files."""
    packed = pack_cyrillic_boards(boards)
    if not packed.pages:
        return packed, {}

    sign_dir = level_dir / "art" / "shapes" / "signage"
    sign_dir.mkdir(parents=True, exist_ok=True)

    mat_entries: dict[str, Any] = {}
    for page_idx, (page_img, mat_name) in enumerate(zip(packed.pages, packed.material_names, strict=True)):
        tex_name = f"gost_p5_cyrillic_{page_idx}_b.color.png"
        page_img.save(sign_dir / tex_name, format="PNG")
        mat_entries[mat_name] = {
            "name": mat_name,
            "mapTo": mat_name,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", mat_name),
            "Stages": [
                {
                    "baseColorMap": f"/levels/{level_id}/art/shapes/signage/{tex_name}",
                    "roughnessFactor": 0.58,
                    "metallicFactor": 0.05,
                },
                {},
                {},
                {},
            ],
            "version": 1.5,
        }
    _write_signage_materials(sign_dir, level_id, mat_entries)

    dae_paths: dict[str, Path] = {}
    if write_daes:
        for ckey, slot in packed.slots_by_key.items():
            b = slot.board
            dae_name = f"p5_{b.gost_code.replace('.', '_')}_{ckey}.dae"
            dae_path = sign_dir / dae_name
            mount_z = _p5_mount_z(b.gost_code)
            xml = build_sign_mesh_xml(
                f"p5_{ckey}",
                shape="rect_wide",
                width_m=b.width_m,
                height_m=b.height_m,
                mount_z_m=mount_z,
                front_uv_rect=slot.uv_rect,
                steel_uv_rect=slot.steel_uv_rect,
                material_name=slot.material_name,
                double_post=b.width_m >= 1.75,
            )
            dae_path.write_text(xml, encoding="utf-8")
            dae_paths[ckey] = dae_path

    return packed, dae_paths


def _incoming_lanes_for_approach(
    seg: RoadSegmentIR,
    *,
    at_end: bool,
) -> list[tuple[int, float, Any]]:
    """Return ``[(dir_idx, x_right_of_travel_m, LaneSpec), ...]`` for incoming lanes of ``seg``."""
    from ivanovo2beam.roads.semantics import LaneDirection

    target_dir = LaneDirection.FORWARD.value if at_end else LaneDirection.BACKWARD.value
    in_lanes = [ln for ln in seg.lanes if ln.direction == target_dir]
    if not in_lanes and seg.oneway and at_end:
        in_lanes = [ln for ln in seg.lanes if ln.direction != LaneDirection.BACKWARD.value]
    if not in_lanes:
        return []
    in_lanes.sort(key=lambda ln: ln.direction_index)

    n_fwd = max(0, int(seg.lanes_forward))
    n_bwd = max(0, int(seg.lanes_backward))
    total = max(1, n_fwd + n_bwd)
    lane_w = seg.width_m / float(total)
    center_off_left = seg.half_width_m - n_bwd * lane_w
    x_centerline = (-center_off_left) if at_end else center_off_left

    out: list[tuple[int, float, Any]] = []
    for ln in in_lanes:
        x_right = x_centerline + (ln.direction_index + 0.5) * lane_w
        out.append((ln.direction_index, x_right, ln))
    return out


def build_dynamic_515_1_board(
    seg: RoadSegmentIR,
    *,
    at_end: bool,
    board_id: str | None = None,
) -> CyrillicBoardSpec | None:
    """Build a dynamically rendered GOST ``5.15.1`` multi-lane arrow board from ``RoadSegmentIR``."""
    in_lanes = _incoming_lanes_for_approach(seg, at_end=at_end)
    if len(in_lanes) < 2:
        return None
    lane_turns = tuple(
        tuple(ln.turn_allowances) if ln.turn_allowances else ("through",)
        for _, _, ln in in_lanes
    )
    n = len(lane_turns)
    w_m = round(min(2.60, max(1.15, 0.52 * n + 0.20)), 2)
    h_m = 0.72 if n <= 3 else 0.80
    px_w = min(512, max(220, n * 112))
    px_h = 148 if n <= 3 else 160
    bid = board_id or f"b5151_{seg.segment_id}_{'end' if at_end else 'start'}"
    return CyrillicBoardSpec(
        board_id=bid,
        gost_code="5.15.1",
        lines=(),
        width_m=w_m,
        height_m=h_m,
        is_blue=True,
        px_width=px_w,
        px_height=px_h,
        lane_turns=lane_turns,
    )


def build_dynamic_515_2_boards(
    seg: RoadSegmentIR,
    *,
    at_end: bool,
    board_prefix: str = "",
) -> list[tuple[int, float, CyrillicBoardSpec]]:
    """Build per-lane GOST ``5.15.2`` arrow plates ``[(dir_idx, x_right_m, spec), ...]``."""
    in_lanes = _incoming_lanes_for_approach(seg, at_end=at_end)
    if not in_lanes:
        return []
    pref = board_prefix or f"b5152_{seg.segment_id}_{'end' if at_end else 'start'}"
    out: list[tuple[int, float, CyrillicBoardSpec]] = []
    for di, x_right, ln in in_lanes:
        turns = tuple(ln.turn_allowances) if ln.turn_allowances else ("through",)
        spec = CyrillicBoardSpec(
            board_id=f"{pref}_l{di}",
            gost_code="5.15.2",
            lines=(),
            width_m=0.80,
            height_m=0.80,
            is_blue=True,
            px_width=160,
            px_height=160,
            lane_turns=(turns,),
        )
        out.append((di, x_right, spec))
    return out


# --------------------------------------------------------------------------- #
# Overhead Gantries (Г-shaped Cantilevers & П-shaped Portals, Clearance >= 5.2 m)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class OverheadSignMount:
    """Single sign plate mounted along an overhead gantry horizontal beam."""

    lateral_x_m: float  # Position along local +X (right of travel) relative to road centerline
    gost_code: str
    width_m: float
    height_m: float
    board: CyrillicBoardSpec | None = None
    is_fluorescent_yg: bool = False


@dataclass(frozen=True, slots=True)
class OverheadGantryPlan:
    """Planned 3D overhead Г-cantilever, П-portal, or Russian wire span (растяжка)."""

    gantry_id: str
    kind: str  # "g_cantilever" | "p_portal" | "wire_span"
    segment_id: str
    category: str  # "crosswalk" | "lane_direction" | "directional"
    anchor_xy: tuple[float, float]  # Road centerline beneath gantry
    travel_xy: tuple[float, float]  # Direction of oncoming traffic passing beneath gantry
    road_half_width_m: float
    verge_margin_m: float
    clearance_z_m: float
    mounts: tuple[OverheadSignMount, ...]
    has_signal: bool = False
    reuse_left_pole: bool = False
    reuse_right_pole: bool = False
    left_pole_local_xy: tuple[float, float] | None = None
    right_pole_local_xy: tuple[float, float] | None = None

    @property
    def right_column_local_x(self) -> float:
        return self.road_half_width_m + self.verge_margin_m

    @property
    def left_column_local_x(self) -> float:
        return -(self.road_half_width_m + self.verge_margin_m)

    @property
    def beam_z_m(self) -> float:
        max_h = max((m.height_m for m in self.mounts), default=0.85)
        min_clear = max(OVERHEAD_MIN_CLEARANCE_M + 0.15, float(self.clearance_z_m))
        return round(max(min_clear + max_h * 0.5, 5.95), 3)

    @property
    def min_sign_bottom_z_m(self) -> float:
        bz = self.beam_z_m
        return min((bz - m.height_m * 0.5 for m in self.mounts), default=bz - 0.45)

    def column_world_xy(self) -> list[tuple[float, float]]:
        """Return world XY coordinates of every vertical support column."""
        tx, ty = self.travel_xy
        # Local +X = right of travel = (ty, -tx)
        rx, ry = ty, -tx
        cx, cy = self.anchor_xy
        cols = [(cx + rx * self.right_column_local_x, cy + ry * self.right_column_local_x)]
        if self.kind in {"p_portal", "wire_span"}:
            cols.append((cx + rx * self.left_column_local_x, cy + ry * self.left_column_local_x))
        return cols

    def new_column_world_xy(self) -> list[tuple[float, float]]:
        """Return world XY coordinates of support columns that must be newly emitted."""
        tx, ty = self.travel_xy
        rx, ry = ty, -tx
        cx, cy = self.anchor_xy
        cols: list[tuple[float, float]] = []
        if not self.reuse_right_pole:
            cols.append((cx + rx * self.right_column_local_x, cy + ry * self.right_column_local_x))
        if self.kind in {"p_portal", "wire_span"} and not self.reuse_left_pole:
            cols.append((cx + rx * self.left_column_local_x, cy + ry * self.left_column_local_x))
        return cols


@dataclass(frozen=True, slots=True)
class PlacedOverheadGantry:
    """Final placed overhead gantry descriptor."""

    gantry_id: str
    kind: str
    category: str
    segment_id: str
    x: float
    y: float
    z: float
    yaw_rad: float
    clearance_m: float
    shape_name: str
    mount_codes: tuple[str, ...]


def _append_wire_cable_span(
    pos: list[tuple[float, float, float]],
    nrm: list[tuple[float, float, float]],
    uv: list[tuple[float, float]],
    tri: list[tuple[int, int, int]],
    p_start: tuple[float, float, float],
    p_end: tuple[float, float, float],
    sag_m: float,
    half_width_m: float,
    segments: int,
    uv_rect: tuple[float, float, float, float],
    *,
    crossed: bool = True,
) -> None:
    """Append a thin sagging overhead steel cable using crossed ribbons (trolleybus pattern)."""
    sx, sy, sz = p_start
    ex, ey, ez = p_end
    dx, dy, dz = ex - sx, ey - sy, ez - sz
    horiz = math.hypot(dx, dy)
    if horiz < 0.05:
        return
    # Horizontal perpendicular normal in XY
    lx, ly = (-dy / horiz) * half_width_m, (dx / horiz) * half_width_m
    u0, v0, u1, v1 = uv_rect
    q_uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    n_seg = max(1, segments)
    pts: list[tuple[float, float, float]] = [
        (sx + dx * (i / n_seg), sy + dy * (i / n_seg), sz + dz * (i / n_seg) - 4.0 * sag_m * (i / n_seg) * (1.0 - i / n_seg))
        for i in range(n_seg + 1)
    ]
    for i in range(n_seg):
        a0, a1 = pts[i], pts[i + 1]
        # Horizontal ribbon (top & bottom faces for overhead/underneath visibility)
        h0 = (a0[0] - lx, a0[1] - ly, a0[2])
        h1 = (a0[0] + lx, a0[1] + ly, a0[2])
        h2 = (a1[0] + lx, a1[1] + ly, a1[2])
        h3 = (a1[0] - lx, a1[1] - ly, a1[2])
        _append_poly_fan(pos, nrm, uv, tri, [h0, h1, h2, h3], q_uvs, (0.0, 0.0, 1.0))
        _append_poly_fan(pos, nrm, uv, tri, [h3, h2, h1, h0], q_uvs, (0.0, 0.0, -1.0))
        if crossed:
            # Vertical ribbon perpendicular to travel/span so thin 12-16mm cable reads from eye level
            v_q0 = (a0[0], a0[1], a0[2] - half_width_m)
            v_q1 = (a0[0], a0[1], a0[2] + half_width_m)
            v_q2 = (a1[0], a1[1], a1[2] + half_width_m)
            v_q3 = (a1[0], a1[1], a1[2] - half_width_m)
            nx_v, ny_v = -dy / horiz, dx / horiz
            _append_poly_fan(pos, nrm, uv, tri, [v_q0, v_q1, v_q2, v_q3], q_uvs, (nx_v, ny_v, 0.0))
            _append_poly_fan(pos, nrm, uv, tri, [v_q3, v_q2, v_q1, v_q0], q_uvs, (-nx_v, -ny_v, 0.0))


def _append_wire_span_geometry(
    *,
    plan: OverheadGantryPlan,
    mounts_uv: Sequence[tuple[str, tuple[float, float, float, float], tuple[float, float, float, float]]],
    l0_p: list[tuple[float, float, float]],
    l0_n: list[tuple[float, float, float]],
    l0_u: list[tuple[float, float]],
    l0_t_by_mat: dict[str, list[tuple[int, int, int]]],
    l1_p: list[tuple[float, float, float]],
    l1_n: list[tuple[float, float, float]],
    l1_u: list[tuple[float, float]],
    l1_t_by_mat: dict[str, list[tuple[int, int, int]]],
    c_p: list[tuple[float, float, float]],
    c_n: list[tuple[float, float, float]],
    c_u: list[tuple[float, float]],
    c_t: list[tuple[int, int, int]],
) -> None:
    """Append an authentic Russian urban overhead wire span (тросовая растяжка).

    Uses two thin dark steel cables (~16 mm upper messenger, ~12 mm lower stabilizer)
    strung with a gentle parabolic sag between two slender 8-9 m concrete/steel poles
    (reusing nearby streetlight/trolley poles when flagged on ``plan``).
    """
    bz = plan.beam_z_m
    r_col_x = plan.right_column_local_x
    l_col_x = plan.left_column_local_x
    lp_xy = plan.left_pole_local_xy if plan.left_pole_local_xy is not None else (l_col_x, 0.0)
    rp_xy = plan.right_pole_local_xy if plan.right_pole_local_xy is not None else (r_col_x, 0.0)
    max_h = max((m.height_m for m in plan.mounts), default=0.85)
    span_len = max(2.0, math.hypot(rp_xy[0] - lp_xy[0], rp_xy[1] - lp_xy[1]))
    sag_m = min(0.32, max(0.14, 0.018 * span_len))
    # Raise anchor slightly above the sign top so the lowest sagged point still respects clearance
    cable_top_z = bz + max_h * 0.5 + 0.42 + sag_m * 0.85
    cable_bot_z = bz - max_h * 0.5 - 0.10 + sag_m * 0.50
    pole_top = max(8.2, min(9.0, cable_top_z + 0.55))
    pole_bot = -0.35

    wire_uv = _cell_uv_rect(*_DARK_WIRE_CELL)
    pole_uv = _cell_uv_rect(*_POLE_CONCRETE_CELL)
    sig_uv = _cell_uv_rect(*_SIGNAL_HEAD_CELL)
    p4_l0 = l0_t_by_mat.setdefault(GOST_P4_MATERIAL, [])
    p4_l1 = l1_t_by_mat.setdefault(GOST_P4_MATERIAL, [])

    # 1. Slender 8-9 m weathered grey urban poles (skip any pole reused from nearby streetlight/trolley pole)
    pole_specs: list[tuple[tuple[float, float], bool]] = [
        (lp_xy, plan.reuse_left_pole),
        (rp_xy, plan.reuse_right_pole),
    ]
    for (px_col, py_col), is_reused in pole_specs:
        if is_reused:
            # Tiny dark steel clamp ring only — actual mast already exists in the scene
            continue
        r_bot = 0.098
        r_top = 0.062
        b0 = len(l0_p)
        _append_prism_pole(l0_p, l0_n, l0_u, p4_l0, pole_bot, pole_top, r_bot, 8, pole_uv)
        # Taper upper shaft smoothly toward r_top and shift to (px_col, py_col)
        for k in range(b0, len(l0_p)):
            vx, vy, vz = l0_p[k]
            t_h = max(0.0, min(1.0, (vz - pole_bot) / max(0.1, pole_top - pole_bot)))
            scale_r = 1.0 + t_h * (r_top / r_bot - 1.0)
            l0_p[k] = (px_col + vx * scale_r, py_col + vy * scale_r, vz)
        # Slim ground sleeve collar (no chunky highway concrete pedestal box!)
        _append_box(l0_p, l0_n, l0_u, p4_l0, px_col, py_col, pole_bot, 0.14, 0.125, 0.125, pole_uv)
        # Dark steel anchor bands at messenger/stabilizer cable attachments
        for az in (cable_top_z, cable_bot_z):
            t_h = max(0.0, min(1.0, (az - pole_bot) / max(0.1, pole_top - pole_bot)))
            ar = r_bot * (1.0 + t_h * (r_top / r_bot - 1.0)) + 0.015
            _append_box(l0_p, l0_n, l0_u, p4_l0, px_col, py_col, az - 0.035, az + 0.035, ar, ar, wire_uv)
        # Small weather cap at pole top
        _append_box(l0_p, l0_n, l0_u, p4_l0, px_col, py_col, pole_top, pole_top + 0.03, r_top + 0.012, r_top + 0.012, wire_uv)

        b1 = len(l1_p)
        _append_prism_pole(l1_p, l1_n, l1_u, p4_l1, pole_bot, pole_top, 0.085, 4, pole_uv)
        for k in range(b1, len(l1_p)):
            vx, vy, vz = l1_p[k]
            l1_p[k] = (px_col + vx, py_col + vy, vz)
        _append_box(c_p, c_n, c_u, c_t, px_col, py_col, 0.0, pole_top, 0.095, 0.095, pole_uv)

    # 2. Thin dark steel cables (~16 mm upper messenger, ~12 mm lower stabilizer) with gentle parabolic sag
    _append_wire_cable_span(
        l0_p, l0_n, l0_u, p4_l0,
        (lp_xy[0], lp_xy[1], cable_top_z),
        (rp_xy[0], rp_xy[1], cable_top_z),
        sag_m, 0.008, 12, wire_uv, crossed=True,
    )
    _append_wire_cable_span(
        l0_p, l0_n, l0_u, p4_l0,
        (lp_xy[0], lp_xy[1], cable_bot_z),
        (rp_xy[0], rp_xy[1], cable_bot_z),
        sag_m * 0.65, 0.006, 12, wire_uv, crossed=True,
    )
    # Lightweight LOD1 cable ribbon (2 segments, dark wire UV)
    _append_wire_cable_span(
        l1_p, l1_n, l1_u, p4_l1,
        (lp_xy[0], lp_xy[1], cable_top_z),
        (rp_xy[0], rp_xy[1], cable_top_z),
        sag_m, 0.012, 2, wire_uv, crossed=False,
    )

    def _wire_pt(t_param: float, z_base: float, sag_val: float) -> tuple[float, float, float]:
        t_c = max(0.0, min(1.0, t_param))
        return (
            lp_xy[0] + (rp_xy[0] - lp_xy[0]) * t_c,
            lp_xy[1] + (rp_xy[1] - lp_xy[1]) * t_c,
            z_base - 4.0 * sag_val * t_c * (1.0 - t_c),
        )

    span_dx = rp_xy[0] - lp_xy[0]
    if abs(span_dx) < 1e-3:
        span_dx = 1.0

    # 3. Mounted signs hanging from the sagging dark wire facing local -Y
    for mount, (mat_name, f_uv, b_uv) in zip(plan.mounts, mounts_uv, strict=True):
        hw = mount.width_m * 0.5
        hh = mount.height_m * 0.5
        mx = mount.lateral_x_m
        tm = max(0.0, min(1.0, (mx - lp_xy[0]) / span_dx))
        wx, wy, wz_top = _wire_pt(tm, cable_top_z, sag_m)
        _, _, wz_bot = _wire_pt(tm, cable_bot_z, sag_m * 0.65)
        sign_cy = wy
        front_y = sign_cy - 0.025
        back_y = sign_cy + 0.005
        # Hang sign cleanly below the upper messenger cable
        sign_cz = min(bz, wz_top - hh - 0.14)
        sign_cz = max(sign_cz, plan.min_sign_bottom_z_m + hh - 0.05)

        for rx_off in (-mount.width_m * 0.30, mount.width_m * 0.30):
            tm_r = max(0.0, min(1.0, (mx + rx_off - lp_xy[0]) / span_dx))
            _, _, wz_r_top = _wire_pt(tm_r, cable_top_z, sag_m)
            # Slim dark steel drop-hanger rod
            _append_box(
                l0_p, l0_n, l0_u, p4_l0,
                mx + rx_off, sign_cy,
                sign_cz + hh * 0.85, wz_r_top,
                0.007, 0.007, wire_uv,
            )
        # Lower stabilizer clip tie if lower wire sits close to sign bottom
        if wz_bot < sign_cz - hh * 0.3:
            _append_box(
                l0_p, l0_n, l0_u, p4_l0,
                mx, sign_cy,
                min(wz_bot, sign_cz - hh * 0.9), max(wz_bot, sign_cz - hh * 0.9) + 0.03,
                0.007, 0.007, wire_uv,
            )

        u0, v0, u1, v1 = f_uv
        bsu0, bsv0, bsu1, bsv1 = b_uv
        m_l0 = l0_t_by_mat.setdefault(mat_name, [])
        m_l1 = l1_t_by_mat.setdefault(mat_name, [])
        q_front = [(mx - hw, front_y, sign_cz - hh), (mx + hw, front_y, sign_cz - hh), (mx + hw, front_y, sign_cz + hh), (mx - hw, front_y, sign_cz + hh)]
        q_back = [(mx - hw, back_y, sign_cz + hh), (mx + hw, back_y, sign_cz + hh), (mx + hw, back_y, sign_cz - hh), (mx - hw, back_y, sign_cz - hh)]
        _append_poly_fan(l0_p, l0_n, l0_u, m_l0, q_front, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], (0.0, -1.0, 0.0))
        _append_poly_fan(l0_p, l0_n, l0_u, m_l0, q_back, [(bsu0, bsv1), (bsu1, bsv1), (bsu1, bsv0), (bsu0, bsv0)], (0.0, 1.0, 0.0))
        _append_poly_fan(l1_p, l1_n, l1_u, m_l1, q_front, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], (0.0, -1.0, 0.0))
        _append_poly_fan(l1_p, l1_n, l1_u, m_l1, q_back, [(bsu0, bsv1), (bsu1, bsv1), (bsu1, bsv0), (bsu0, bsv0)], (0.0, 1.0, 0.0))

    # 4. Optional compact horizontal 3-aspect traffic signal hanging beside crosswalk sign
    if plan.has_signal:
        ref_m = plan.mounts[0] if plan.mounts else None
        ref_x = ref_m.lateral_x_m if ref_m is not None else 0.0
        ref_hw = (ref_m.width_m * 0.5) if ref_m is not None else 0.5
        sig_w, sig_h, sig_d = 0.88, 0.30, 0.24
        # Place on the side closer to road center so it hangs clearly over the approach lane
        dir_s = -1.0 if ref_x >= 0.0 else 1.0
        sig_x = ref_x + dir_s * (ref_hw + 0.55 + sig_w * 0.5)
        sig_x = max(lp_xy[0] + 1.4, min(rp_xy[0] - 1.4, sig_x))
        tm_s = max(0.0, min(1.0, (sig_x - lp_xy[0]) / span_dx))
        _, wy_s, wz_s_top = _wire_pt(tm_s, cable_top_z, sag_m)
        sig_cz = max(plan.min_sign_bottom_z_m + sig_h * 0.5, min(bz, wz_s_top - sig_h * 0.5 - 0.18))
        _append_box(
            l0_p, l0_n, l0_u, p4_l0,
            sig_x, wy_s,
            sig_cz - sig_h * 0.5, sig_cz + sig_h * 0.5,
            sig_w * 0.5, sig_d * 0.5, wire_uv,
        )
        for rx_s in (-sig_w * 0.30, sig_w * 0.30):
            _append_box(
                l0_p, l0_n, l0_u, p4_l0,
                sig_x + rx_s, wy_s,
                sig_cz + sig_h * 0.48, wz_s_top,
                0.007, 0.007, wire_uv,
            )
        su0, sv0, su1, sv1 = sig_uv
        sf_y = wy_s - sig_d * 0.5 - 0.005
        q_sig = [
            (sig_x - sig_w * 0.48, sf_y, sig_cz - sig_h * 0.46),
            (sig_x + sig_w * 0.48, sf_y, sig_cz - sig_h * 0.46),
            (sig_x + sig_w * 0.48, sf_y, sig_cz + sig_h * 0.46),
            (sig_x - sig_w * 0.48, sf_y, sig_cz + sig_h * 0.46),
        ]
        _append_poly_fan(l0_p, l0_n, l0_u, p4_l0, q_sig, [(su0, sv0), (su1, sv0), (su1, sv1), (su0, sv1)], (0.0, -1.0, 0.0))


def _append_overhead_gantry_geometry(
    *,
    plan: OverheadGantryPlan,
    mounts_uv: Sequence[tuple[str, tuple[float, float, float, float], tuple[float, float, float, float]]],
    steel_uv_rect: tuple[float, float, float, float],
    lod0_pos: list[tuple[float, float, float]],
    lod0_nrm: list[tuple[float, float, float]],
    lod0_uv: list[tuple[float, float]],
    lod0_tris_by_mat: dict[str, list[tuple[int, int, int]]],
    lod1_pos: list[tuple[float, float, float]],
    lod1_nrm: list[tuple[float, float, float]],
    lod1_uv: list[tuple[float, float]],
    lod1_tris_by_mat: dict[str, list[tuple[int, int, int]]],
    col_pos: list[tuple[float, float, float]],
    col_nrm: list[tuple[float, float, float]],
    col_uv: list[tuple[float, float]],
    col_tris: list[tuple[int, int, int]],
    offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_rad: float = 0.0,
) -> None:
    """Append procedural galvanized steel Г-cantilever, П-portal, or Russian wire span geometry + mounted signs."""
    if plan.kind == "wire_span":
        l0_p: list[tuple[float, float, float]] = []
        l0_n: list[tuple[float, float, float]] = []
        l0_u: list[tuple[float, float]] = []
        l0_t_by_mat: dict[str, list[tuple[int, int, int]]] = {}
        l1_p: list[tuple[float, float, float]] = []
        l1_n: list[tuple[float, float, float]] = []
        l1_u: list[tuple[float, float]] = []
        l1_t_by_mat: dict[str, list[tuple[int, int, int]]] = {}
        c_p: list[tuple[float, float, float]] = []
        c_n: list[tuple[float, float, float]] = []
        c_u: list[tuple[float, float]] = []
        c_t: list[tuple[int, int, int]] = []
        _append_wire_span_geometry(
            plan=plan,
            mounts_uv=mounts_uv,
            l0_p=l0_p, l0_n=l0_n, l0_u=l0_u, l0_t_by_mat=l0_t_by_mat,
            l1_p=l1_p, l1_n=l1_n, l1_u=l1_u, l1_t_by_mat=l1_t_by_mat,
            c_p=c_p, c_n=c_n, c_u=c_u, c_t=c_t,
        )
        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)
        ox_t, oy_t, oz_t = offset_xyz

        def _merge_ws(
            src_p: list[tuple[float, float, float]],
            src_n: list[tuple[float, float, float]],
            src_u: list[tuple[float, float]],
            src_t_map: dict[str, list[tuple[int, int, int]]],
            dst_p: list[tuple[float, float, float]],
            dst_n: list[tuple[float, float, float]],
            dst_u: list[tuple[float, float]],
            dst_t_map: dict[str, list[tuple[int, int, int]]],
        ) -> None:
            base = len(dst_p)
            if yaw_rad == 0.0 and ox_t == 0.0 and oy_t == 0.0 and oz_t == 0.0:
                dst_p.extend(src_p)
                dst_n.extend(src_n)
            else:
                for lx, ly, lz in src_p:
                    dst_p.append((ox_t + cos_y * lx - sin_y * ly, oy_t + sin_y * lx + cos_y * ly, oz_t + lz))
                for nx, ny, nz in src_n:
                    dst_n.append((cos_y * nx - sin_y * ny, sin_y * nx + cos_y * ny, nz))
            dst_u.extend(src_u)
            for mname, tlist in src_t_map.items():
                dt = dst_t_map.setdefault(mname, [])
                for a, b, c in tlist:
                    dt.append((base + a, base + b, base + c))

        _merge_ws(l0_p, l0_n, l0_u, l0_t_by_mat, lod0_pos, lod0_nrm, lod0_uv, lod0_tris_by_mat)
        _merge_ws(l1_p, l1_n, l1_u, l1_t_by_mat, lod1_pos, lod1_nrm, lod1_uv, lod1_tris_by_mat)
        c_base = len(col_pos)
        for lx, ly, lz in c_p:
            col_pos.append((ox_t + cos_y * lx - sin_y * ly, oy_t + sin_y * lx + cos_y * ly, oz_t + lz))
        for nx, ny, nz in c_n:
            col_nrm.append((cos_y * nx - sin_y * ny, sin_y * nx + cos_y * ny, nz))
        col_uv.extend(c_u)
        for a, b, c in c_t:
            col_tris.append((c_base + a, c_base + b, c_base + c))
        return

    bz = plan.beam_z_m
    r_col_x = plan.right_column_local_x
    l_col_x = plan.left_column_local_x
    pole_bot = -0.35
    truss_h = 0.42 if plan.kind == "p_portal" else 0.28
    pole_top = bz + truss_h * 0.5 + 0.18

    if plan.kind == "p_portal":
        boom_x0 = l_col_x
        boom_x1 = r_col_x
        col_xs = (l_col_x, r_col_x)
    else:
        min_mount_x = min((m.lateral_x_m - m.width_m * 0.5 for m in plan.mounts), default=-0.5)
        boom_x0 = min(-0.6, min_mount_x - 0.35)
        boom_x1 = r_col_x
        col_xs = (r_col_x,)

    l0_p = []
    l0_n = []
    l0_u = []
    l0_t_by_mat = {}
    l1_p = []
    l1_n = []
    l1_u = []
    l1_t_by_mat = {}
    c_p = []
    c_n = []
    c_u = []
    c_t = []

    steel_l0 = l0_t_by_mat.setdefault(GOST_P4_MATERIAL, [])
    steel_l1 = l1_t_by_mat.setdefault(GOST_P4_MATERIAL, [])

    # 1. Vertical galvanized tubular support column(s), concrete plinth bases, bolted collars & Colmesh-1
    col_r = 0.16 if plan.kind == "p_portal" else 0.13
    plinth_h = 0.44
    for cx_col in col_xs:
        b0 = len(l0_p)
        _append_prism_pole(l0_p, l0_n, l0_u, steel_l0, pole_bot, pole_top, col_r, 8, steel_uv_rect)
        for k in range(b0, len(l0_p)):
            x, y, z = l0_p[k]
            l0_p[k] = (x + cx_col, y, z)
        # Stepped concrete plinth footing & bolted steel base flange plate at ground
        _append_box(
            l0_p, l0_n, l0_u, steel_l0, cx_col, 0.0, pole_bot, plinth_h, col_r + 0.17, col_r + 0.17, steel_uv_rect
        )
        _append_box(
            l0_p, l0_n, l0_u, steel_l0, cx_col, 0.0, plinth_h, plinth_h + 0.06, col_r + 0.12, col_r + 0.12, steel_uv_rect
        )
        # Bolted steel gusset collar where truss joins column + weather cap at top
        _append_box(
            l0_p, l0_n, l0_u, steel_l0, cx_col, 0.0, bz - truss_h * 0.5 - 0.10, bz + truss_h * 0.5 + 0.10,
            col_r + 0.06, col_r + 0.06, steel_uv_rect,
        )
        _append_box(
            l0_p, l0_n, l0_u, steel_l0, cx_col, 0.0, pole_top, pole_top + 0.05, col_r + 0.04, col_r + 0.04, steel_uv_rect
        )

        b1 = len(l1_p)
        _append_prism_pole(l1_p, l1_n, l1_u, steel_l1, pole_bot, pole_top, col_r, 4, steel_uv_rect)
        for k in range(b1, len(l1_p)):
            x, y, z = l1_p[k]
            l1_p[k] = (x + cx_col, y, z)
        _append_box(
            l1_p, l1_n, l1_u, steel_l1, cx_col, 0.0, pole_bot, plinth_h, col_r + 0.16, col_r + 0.16, steel_uv_rect
        )

        _append_box(c_p, c_n, c_u, c_t, cx_col, 0.0, 0.0, pole_top, col_r + 0.04, col_r + 0.04, steel_uv_rect)

    # 2. Horizontal galvanized 3D lattice/tubular truss beam (upper & lower paired chords + vertical posts + diagonals)
    beam_cx = 0.5 * (boom_x0 + boom_x1)
    beam_hx = max(0.25, 0.5 * (boom_x1 - boom_x0))
    chord_r = 0.058 if plan.kind == "p_portal" else 0.050
    truss_hy = 0.18 if plan.kind == "p_portal" else 0.12
    z_lo = bz - truss_h * 0.5
    z_hi = bz + truss_h * 0.5
    # Four corner longitudinal chords (gives authentic boxy tubular truss depth instead of a flat bare bar!)
    for cy_off in (-truss_hy, truss_hy):
        _append_box(
            l0_p, l0_n, l0_u, steel_l0, beam_cx, cy_off, z_lo - chord_r, z_lo + chord_r,
            beam_hx, chord_r, steel_uv_rect,
        )
        _append_box(
            l0_p, l0_n, l0_u, steel_l0, beam_cx, cy_off, z_hi - chord_r, z_hi + chord_r,
            beam_hx, chord_r, steel_uv_rect,
        )

    def _append_diag_strut(
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        half_w: float,
    ) -> None:
        vx, vy, vz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vlen = math.sqrt(vx * vx + vy * vy + vz * vz)
        if vlen < 1e-4:
            return
        tx_s, ty_s, tz_s = vx / vlen, vy / vlen, vz / vlen
        # Build orthonormal cross basis perpendicular to strut
        ref = (0.0, 1.0, 0.0) if abs(ty_s) < 0.8 else (1.0, 0.0, 0.0)
        nx_s = ty_s * ref[2] - tz_s * ref[1]
        ny_s = tz_s * ref[0] - tx_s * ref[2]
        nz_s = tx_s * ref[1] - ty_s * ref[0]
        nl = max(1e-6, math.sqrt(nx_s * nx_s + ny_s * ny_s + nz_s * nz_s))
        nx_s, ny_s, nz_s = (nx_s / nl) * half_w, (ny_s / nl) * half_w, (nz_s / nl) * half_w
        bx_s = (ty_s * nz_s - tz_s * ny_s)
        by_s = (tz_s * nx_s - tx_s * nz_s)
        bz_s = (tx_s * ny_s - ty_s * nx_s)
        su0_s, sv0_s, su1_s, sv1_s = steel_uv_rect
        for s_vec in ((nx_s, ny_s, nz_s), (-nx_s, -ny_s, -nz_s), (bx_s, by_s, bz_s), (-bx_s, -by_s, -bz_s)):
            q_s = [
                (p0[0] + s_vec[0] - bx_s * 0.6, p0[1] + s_vec[1] - by_s * 0.6, p0[2] + s_vec[2] - bz_s * 0.6),
                (p1[0] + s_vec[0] - bx_s * 0.6, p1[1] + s_vec[1] - by_s * 0.6, p1[2] + s_vec[2] - bz_s * 0.6),
                (p1[0] + s_vec[0] + bx_s * 0.6, p1[1] + s_vec[1] + by_s * 0.6, p1[2] + s_vec[2] + bz_s * 0.6),
                (p0[0] + s_vec[0] + bx_s * 0.6, p0[1] + s_vec[1] + by_s * 0.6, p0[2] + s_vec[2] + bz_s * 0.6),
            ]
            # Approximate outward normal along s_vec
            sl_n = max(1e-6, math.sqrt(s_vec[0] ** 2 + s_vec[1] ** 2 + s_vec[2] ** 2))
            _append_poly_fan(
                l0_p, l0_n, l0_u, steel_l0, q_s,
                [(su0_s, sv0_s), (su1_s, sv0_s), (su1_s, sv1_s), (su0_s, sv1_s)],
                (s_vec[0] / sl_n, s_vec[1] / sl_n, s_vec[2] / sl_n),
            )

    # Vertical posts, cross-ties, and Warren diagonal lattice lacing along the truss bays
    span_len = boom_x1 - boom_x0
    n_bays = max(2, int(round(span_len / 1.15)))
    for bi in range(n_bays + 1):
        sx = boom_x0 + (span_len * bi) / n_bays
        for cy_off in (-truss_hy, truss_hy):
            _append_box(l0_p, l0_n, l0_u, steel_l0, sx, cy_off, z_lo, z_hi, 0.026, 0.026, steel_uv_rect)
        # Transverse tie bars connecting front & back chords
        for tz_bar in (z_lo, z_hi):
            _append_box(l0_p, l0_n, l0_u, steel_l0, sx, 0.0, tz_bar - 0.022, tz_bar + 0.022, 0.022, truss_hy, steel_uv_rect)
        if bi < n_bays:
            sx_nxt = boom_x0 + (span_len * (bi + 1)) / n_bays
            z_a, z_b = (z_lo, z_hi) if (bi % 2 == 0) else (z_hi, z_lo)
            for cy_off in (-truss_hy, truss_hy):
                _append_diag_strut((sx, cy_off, z_a), (sx_nxt, cy_off, z_b), 0.024)
            # Top horizontal plan bracing zig-zag
            ya, yb = (-truss_hy, truss_hy) if (bi % 2 == 0) else (truss_hy, -truss_hy)
            _append_diag_strut((sx, ya, z_hi), (sx_nxt, yb, z_hi), 0.018)

    # End cap diagonal gussets on cantilever/portal shoulders
    for cx_col in col_xs:
        brace_dir = -1.0 if cx_col >= beam_cx else 1.0
        _append_diag_strut((cx_col, 0.0, z_lo - 0.65), (cx_col + brace_dir * 0.85, 0.0, z_lo), 0.038)

    # LOD1 simplified boxy galvanized truss envelope
    _append_box(l1_p, l1_n, l1_u, steel_l1, beam_cx, 0.0, z_lo, z_hi, beam_hx, truss_hy, steel_uv_rect)

    # 3. Mounted overhead sign plates facing local -Y (oncoming traffic), with twin C-channel brackets & clamps
    front_y = -(truss_hy + chord_r + 0.075)
    back_y = -(truss_hy + chord_r + 0.042)
    su0, sv0, su1, sv1 = steel_uv_rect
    for mount, (mat_name, f_uv, b_uv) in zip(plan.mounts, mounts_uv, strict=True):
        hw = mount.width_m * 0.5
        hh = mount.height_m * 0.5
        mx = mount.lateral_x_m
        u0, v0, u1, v1 = f_uv
        bsu0, bsv0, bsu1, bsv1 = b_uv

        m_l0 = l0_t_by_mat.setdefault(mat_name, [])
        m_l1 = l1_t_by_mat.setdefault(mat_name, [])

        q_front = [
            (mx - hw, front_y, bz - hh),
            (mx + hw, front_y, bz - hh),
            (mx + hw, front_y, bz + hh),
            (mx - hw, front_y, bz + hh),
        ]
        q_back = [
            (mx - hw, back_y, bz + hh),
            (mx + hw, back_y, bz + hh),
            (mx + hw, back_y, bz - hh),
            (mx - hw, back_y, bz - hh),
        ]
        _append_poly_fan(l0_p, l0_n, l0_u, m_l0, q_front, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], (0.0, -1.0, 0.0))
        _append_poly_fan(l0_p, l0_n, l0_u, m_l0, q_back, [(bsu0, bsv1), (bsu1, bsv1), (bsu1, bsv0), (bsu0, bsv0)], (0.0, 1.0, 0.0))
        # Twin vertical mounting rails + horizontal C-channels + clamp collars tying plate to front truss chord
        rail_xs = (mx - hw * 0.55, mx + hw * 0.55) if mount.width_m >= 1.1 else (mx,)
        for rx_m in rail_xs:
            _append_box(
                l0_p, l0_n, l0_u, steel_l0, rx_m, 0.5 * (back_y - truss_hy),
                bz - hh * 0.72, bz + hh * 0.72, 0.028, abs(back_y - (-truss_hy)) * 0.52, steel_uv_rect,
            )
        for rz_m in (bz - hh * 0.52, bz + hh * 0.52):
            _append_box(
                l0_p, l0_n, l0_u, steel_l0, mx, back_y + 0.022,
                rz_m - 0.028, rz_m + 0.028, hw * 0.90, 0.024, steel_uv_rect,
            )

        _append_poly_fan(l1_p, l1_n, l1_u, m_l1, q_front, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], (0.0, -1.0, 0.0))
        _append_poly_fan(l1_p, l1_n, l1_u, m_l1, q_back, [(bsu0, bsv1), (bsu1, bsv1), (bsu1, bsv0), (bsu0, bsv0)], (0.0, 1.0, 0.0))

    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)
    ox_t, oy_t, oz_t = offset_xyz

    def _merge_multi(
        src_p: list[tuple[float, float, float]],
        src_n: list[tuple[float, float, float]],
        src_u: list[tuple[float, float]],
        src_t_map: dict[str, list[tuple[int, int, int]]],
        dst_p: list[tuple[float, float, float]],
        dst_n: list[tuple[float, float, float]],
        dst_u: list[tuple[float, float]],
        dst_t_map: dict[str, list[tuple[int, int, int]]],
    ) -> None:
        base = len(dst_p)
        if yaw_rad == 0.0 and ox_t == 0.0 and oy_t == 0.0 and oz_t == 0.0:
            dst_p.extend(src_p)
            dst_n.extend(src_n)
        else:
            for lx, ly, lz in src_p:
                dst_p.append((ox_t + cos_y * lx - sin_y * ly, oy_t + sin_y * lx + cos_y * ly, oz_t + lz))
            for nx, ny, nz in src_n:
                dst_n.append((cos_y * nx - sin_y * ny, sin_y * nx + cos_y * ny, nz))
        dst_u.extend(src_u)
        for mname, tlist in src_t_map.items():
            dt = dst_t_map.setdefault(mname, [])
            for a, b, c in tlist:
                dt.append((base + a, base + b, base + c))

    _merge_multi(l0_p, l0_n, l0_u, l0_t_by_mat, lod0_pos, lod0_nrm, lod0_uv, lod0_tris_by_mat)
    _merge_multi(l1_p, l1_n, l1_u, l1_t_by_mat, lod1_pos, lod1_nrm, lod1_uv, lod1_tris_by_mat)

    c_base = len(col_pos)
    for lx, ly, lz in c_p:
        col_pos.append((ox_t + cos_y * lx - sin_y * ly, oy_t + sin_y * lx + cos_y * ly, oz_t + lz))
    for nx, ny, nz in c_n:
        col_nrm.append((cos_y * nx - sin_y * ny, sin_y * nx + cos_y * ny, nz))
    col_uv.extend(c_u)
    for a, b, c in c_t:
        col_tris.append((c_base + a, c_base + b, c_base + c))


def build_overhead_gantry_xml(
    mesh_id: str,
    plan: OverheadGantryPlan,
    *,
    mounts_uv: Sequence[tuple[str, tuple[float, float, float, float], tuple[float, float, float, float]]],
    steel_uv_rect: tuple[float, float, float, float] | None = None,
    nulldetail_px: int = SIGN_NULLDETAIL_PX,
) -> str:
    """Build a standalone COLLADA 1.4.1 ``.dae`` for an overhead Г-cantilever or П-portal."""
    st_uv = steel_uv_rect if steel_uv_rect is not None else _cell_uv_rect(*_GALV_CELL)
    lod0_pos: list[tuple[float, float, float]] = []
    lod0_nrm: list[tuple[float, float, float]] = []
    lod0_uv: list[tuple[float, float]] = []
    lod0_tris_by_mat: dict[str, list[tuple[int, int, int]]] = {}
    lod1_pos: list[tuple[float, float, float]] = []
    lod1_nrm: list[tuple[float, float, float]] = []
    lod1_uv: list[tuple[float, float]] = []
    lod1_tris_by_mat: dict[str, list[tuple[int, int, int]]] = {}
    col_pos: list[tuple[float, float, float]] = []
    col_nrm: list[tuple[float, float, float]] = []
    col_uv: list[tuple[float, float]] = []
    col_tri: list[tuple[int, int, int]] = []

    _append_overhead_gantry_geometry(
        plan=plan,
        mounts_uv=mounts_uv,
        steel_uv_rect=st_uv,
        lod0_pos=lod0_pos,
        lod0_nrm=lod0_nrm,
        lod0_uv=lod0_uv,
        lod0_tris_by_mat=lod0_tris_by_mat,
        lod1_pos=lod1_pos,
        lod1_nrm=lod1_nrm,
        lod1_uv=lod1_uv,
        lod1_tris_by_mat=lod1_tris_by_mat,
        col_pos=col_pos,
        col_nrm=col_nrm,
        col_uv=col_uv,
        col_tris=col_tri,
    )
    return _build_sign_collada_xml(
        mesh_id,
        lod0_pos=lod0_pos,
        lod0_nrm=lod0_nrm,
        lod0_uv=lod0_uv,
        lod0_tris_by_mat=lod0_tris_by_mat,
        lod1_pos=lod1_pos,
        lod1_nrm=lod1_nrm,
        lod1_uv=lod1_uv,
        lod1_tris_by_mat=lod1_tris_by_mat,
        col_pos=col_pos,
        col_nrm=col_nrm,
        col_tri=col_tri,
        nulldetail_px=nulldetail_px,
    )


def _uses_heavy_truss_gantry(seg: RoadSegmentIR) -> bool:
    """Reserve heavy steel truss gantries strictly for high-speed rural motorway/trunk approaches."""
    hw = str(seg.highway or "").lower()
    if hw not in {"motorway", "motorway_link", "trunk", "trunk_link"}:
        return False
    if seg.in_settlement:
        return False
    spd = float(seg.speed_limit_kph or 0.0)
    if 0.0 < spd <= 60.0:
        return False
    return True


def _uses_urban_wire_span(seg: RoadSegmentIR) -> bool:
    """Use Russian overhead wire spans (растяжки) on urban avenues/arterials/collectors."""
    if _uses_heavy_truss_gantry(seg):
        return False
    hw = str(seg.highway or "").lower()
    urban_hw = {
        "motorway", "motorway_link", "trunk", "trunk_link",
        "primary", "primary_link", "secondary", "secondary_link",
        "tertiary", "tertiary_link",
    }
    if hw not in urban_hw and seg.role not in {
        RoadRole.ARTERIAL.value, RoadRole.COLLECTOR.value, RoadRole.HIGHWAY.value,
    }:
        return False
    spd = float(seg.speed_limit_kph or 0.0)
    return bool(seg.in_settlement or (0.0 < spd <= 60.0))


def plan_overhead_gantries(
    network_ir: RoadNetworkIR,
    *,
    settlement_dists: dict[str, dict[int, float]] | None = None,
    enable_overhead_gantries: bool = True,
) -> list[OverheadGantryPlan]:
    """Plan heavy truss gantries (rural motorway/trunk) and wire spans (urban avenues)."""
    if not enable_overhead_gantries:
        return []
    s_dists = settlement_dists if settlement_dists is not None else compute_settlement_distances(network_ir)
    seg_cum: dict[str, np.ndarray] = {
        seg.segment_id: _polyline_cum_len(seg.points_xy)[1]
        for seg in network_ir.segments
        if seg.points_xy.shape[0] >= 2
    }
    plans: list[OverheadGantryPlan] = []
    seq = 0

    # 1. Overhead 5.19.1 yellow-green crosswalk signs (wire span in cities, truss cantilever on rural trunk/motorway)
    for cw in network_ir.crosswalks:
        if not (cw.has_zebra or cw.has_signals):
            continue
        seg = network_ir.get_segment(cw.segment_id)
        if seg is None or seg.bridge or seg.tunnel or not seg.drivable:
            continue
        if seg.total_lanes < 2 or seg.width_m < 7.0:
            continue
        if not (seg.in_settlement or seg.role in {RoadRole.ARTERIAL.value, RoadRole.COLLECTOR.value, RoadRole.HIGHWAY.value}):
            continue
        if _uses_heavy_truss_gantry(seg):
            g_kind = "g_cantilever"
        elif _uses_urban_wire_span(seg):
            g_kind = "wire_span"
        else:
            continue
        tx, ty = cw.heading_xy
        seq += 1
        mount_x = 0.0 if seg.oneway else max(0.5, seg.half_width_m * 0.45)
        plans.append(
            OverheadGantryPlan(
                gantry_id=f"gantry_cw_{seq}",
                kind=g_kind,
                segment_id=seg.segment_id,
                category="crosswalk",
                anchor_xy=(float(cw.xy[0]), float(cw.xy[1])),
                travel_xy=(float(tx), float(ty)),
                road_half_width_m=seg.half_width_m,
                verge_margin_m=1.25,
                clearance_z_m=OVERHEAD_MIN_CLEARANCE_M + 0.25,
                mounts=(
                    OverheadSignMount(
                        lateral_x_m=mount_x,
                        gost_code="5.19.1",
                        width_m=0.95,
                        height_m=0.95,
                        board=None,
                        is_fluorescent_yg=True,
                    ),
                ),
                has_signal=bool(cw.has_signals and g_kind == "wire_span"),
            )
        )

    # 2. Junction approach overhead 5.15.2 per-lane signs & 6.10.1 highway guide portals
    for junc in network_ir.junctions:
        if len(junc.approaches) < 3:
            continue
        for app in junc.approaches:
            if app.lanes_in < 2:
                continue
            seg = network_ir.get_segment(app.segment_id)
            if seg is None or seg.bridge or seg.tunnel or not _is_major_signed_role(seg.role):
                continue
            heavy_ok = _uses_heavy_truss_gantry(seg)
            wire_ok = _uses_urban_wire_span(seg)
            if not (heavy_ok or wire_ok):
                continue
            cum = seg_cum.get(seg.segment_id)
            if cum is None or float(cum[-1]) < 28.0:
                continue
            total_len = float(cum[-1])
            s_g = (total_len - min(22.0, total_len * 0.45)) if app.at_end else min(22.0, total_len * 0.45)
            gx, gy, stx, sty = _sample_polyline_smoothed_at(seg.points_xy, cum, s_g)
            tx, ty = (stx, sty) if app.at_end else (-stx, -sty)

            per_lane = build_dynamic_515_2_boards(seg, at_end=app.at_end, board_prefix=f"oh5152_{junc.node_id}_{seg.segment_id}")
            if not per_lane:
                continue

            is_portal = seg.total_lanes >= 4 or seg.width_m >= 12.0
            mounts: list[OverheadSignMount] = [
                OverheadSignMount(
                    lateral_x_m=round(x_right, 3),
                    gost_code="5.15.2",
                    width_m=b.width_m,
                    height_m=b.height_m,
                    board=b,
                )
                for _, x_right, b in per_lane
            ]

            # Add 6.10.1 highway direction guide board on heavy П-portals ONLY on rural motorway/trunk
            cat = "lane_direction"
            if heavy_ok and is_portal and seg.role in {RoadRole.HIGHWAY.value, RoadRole.ARTERIAL.value}:
                dir_board = _build_junction_directional_board(junc, app, seg, network_ir, s_dists)
                if dir_board is not None and dir_board.gost_code == "6.10.1":
                    seq += 1
                    s_portal = (total_len - min(42.0, total_len * 0.72)) if app.at_end else min(42.0, total_len * 0.72)
                    px_g, py_g, ptx, pty = _sample_polyline_smoothed_at(seg.points_xy, cum, s_portal)
                    ptx, pty = (ptx, pty) if app.at_end else (-ptx, -pty)
                    guide_x = 0.0 if seg.oneway else (seg.half_width_m * 0.45)
                    plans.append(
                        OverheadGantryPlan(
                            gantry_id=f"gantry_dir_{seq}",
                            kind="p_portal",
                            segment_id=seg.segment_id,
                            category="directional",
                            anchor_xy=(px_g, py_g),
                            travel_xy=(ptx, pty),
                            road_half_width_m=seg.half_width_m,
                            verge_margin_m=1.40,
                            clearance_z_m=OVERHEAD_MIN_CLEARANCE_M + 0.30,
                            mounts=(
                                OverheadSignMount(
                                    lateral_x_m=round(guide_x, 3),
                                    gost_code="6.10.1",
                                    width_m=dir_board.width_m,
                                    height_m=dir_board.height_m,
                                    board=dir_board,
                                ),
                            ),
                        )
                    )

            lane_kind = ("p_portal" if is_portal else "g_cantilever") if heavy_ok else "wire_span"
            seq += 1
            plans.append(
                OverheadGantryPlan(
                    gantry_id=f"gantry_lane_{seq}",
                    kind=lane_kind,
                    segment_id=seg.segment_id,
                    category=cat,
                    anchor_xy=(gx, gy),
                    travel_xy=(tx, ty),
                    road_half_width_m=seg.half_width_m,
                    verge_margin_m=(1.40 if (heavy_ok and is_portal) else 1.25),
                    clearance_z_m=OVERHEAD_MIN_CLEARANCE_M + 0.25,
                    mounts=tuple(mounts),
                )
            )

    return plans


# --------------------------------------------------------------------------- #
# Dijkstra Settlement Distances & Waterway Name Extraction (Zero Hallucination)
# --------------------------------------------------------------------------- #


def _settlement_centroid(s: SettlementZoneIR) -> tuple[float, float]:
    if s.polygon_xy:
        xs = [p[0] for p in s.polygon_xy]
        ys = [p[1] for p in s.polygon_xy]
        return (sum(xs) / len(xs), sum(ys) / len(ys))
    x0, y0, x1, y1 = s.bounds
    return (0.5 * (x0 + x1), 0.5 * (y0 + y1))


def compute_settlement_distances(
    network_ir: RoadNetworkIR,
    *,
    max_settlements: int = 32,
) -> dict[str, dict[int, float]]:
    """Compute shortest directed driving distance (metres) from graph nodes to settlements.

    Returns ``{settlement_name: {node_id: distance_m}}`` using Dijkstra on a
    reversed directed graph built from drivable ``RoadSegmentIR``s.
    """
    named_settlements = [s for s in network_ir.settlements if s.name.strip()]
    if not named_settlements or not network_ir.segments:
        return {}

    # Prefer cities/towns first, then villages/hamlets
    rank_kind = {"city": 0, "town": 1, "village": 2, "hamlet": 3}
    named_settlements.sort(key=lambda s: (rank_kind.get(s.place_kind, 4), -len(s.polygon_xy), s.name))
    named_settlements = named_settlements[:max_settlements]

    # Reversed directed adjacency: to_node -> [(from_node, length_m)]
    rev_adj: dict[int, list[tuple[int, float]]] = {}
    node_xy: dict[int, tuple[float, float]] = {}
    for seg in network_ir.segments:
        if not seg.drivable or seg.length_m <= 0.0 or seg.points_xy.shape[0] < 2:
            continue
        u = seg.start_node_id
        v = seg.end_node_id
        node_xy.setdefault(u, (float(seg.points_xy[0, 0]), float(seg.points_xy[0, 1])))
        node_xy.setdefault(v, (float(seg.points_xy[-1, 0]), float(seg.points_xy[-1, 1])))
        rev_adj.setdefault(v, []).append((u, seg.length_m))
        if not seg.oneway:
            rev_adj.setdefault(u, []).append((v, seg.length_m))

    # Map settlement_name -> seed nodes (nodes inside settlement or nearest to centroid)
    seeds_by_name: dict[str, list[tuple[int, float]]] = {}
    for s in named_settlements:
        sname = s.name.strip()
        cx, cy = _settlement_centroid(s)
        seed_list: list[tuple[int, float]] = []
        for seg in network_ir.segments:
            if not seg.drivable:
                continue
            if seg.settlement_name.strip() == sname:
                for nid in (seg.start_node_id, seg.end_node_id):
                    if nid in node_xy:
                        nx, ny = node_xy[nid]
                        seed_list.append((nid, math.hypot(nx - cx, ny - cy)))
        if not seed_list and node_xy:
            best_nid, best_xy = min(node_xy.items(), key=lambda kv: (kv[1][0] - cx) ** 2 + (kv[1][1] - cy) ** 2)
            d = math.hypot(best_xy[0] - cx, best_xy[1] - cy)
            if d <= 2500.0:
                seed_list.append((best_nid, d))
        if seed_list:
            # Keep nearest seeds (and deduplicate)
            seen: dict[int, float] = {}
            for nid, d in seed_list:
                if nid not in seen or d < seen[nid]:
                    seen[nid] = d
            seeds_by_name[sname] = sorted(seen.items(), key=lambda kv: kv[1])[:8]

    out: dict[str, dict[int, float]] = {}
    for sname, seeds in seeds_by_name.items():
        dist: dict[int, float] = {}
        pq: list[tuple[float, int]] = []
        for nid, init_d in seeds:
            # Measure distance to settlement centroid along roads
            dist[nid] = init_d
            heapq.heappush(pq, (init_d, nid))
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, float("inf")):
                continue
            for prev_n, w in rev_adj.get(u, ()):
                nd = d + w
                if nd < dist.get(prev_n, float("inf")):
                    dist[prev_n] = nd
                    heapq.heappush(pq, (nd, prev_n))
        out[sname] = dist
    return out


def extract_waterway_names_for_bridges(
    network_ir: RoadNetworkIR,
    osm_data: OsmData | None,
    projection: RegionProjection | None,
    *,
    max_dist_m: float = 35.0,
) -> dict[str, str]:
    """Match named OSM waterways (``river``/``stream``/``canal``) to bridge segments.

    Returns ``{segment_id: waterway_label}``. Unnamed waterways are ignored
    (strict zero-hallucination).
    """
    if osm_data is None or projection is None:
        return {}
    bridges = [s for s in network_ir.segments if s.bridge and s.drivable and s.points_xy.shape[0] >= 2]
    if not bridges:
        return {}

    waterways: list[tuple[str, np.ndarray]] = []
    for way in osm_data.ways:
        ww = (way.tags.get("waterway") or "").strip().lower()
        if ww not in {"river", "stream", "canal"}:
            continue
        name = (way.tags.get("name") or "").strip()
        if not name:
            continue
        coords = osm_data.way_coords(way)
        if len(coords) < 2:
            continue
        pts = np.array([projection.geo_to_world(lon, lat) for lon, lat in coords], dtype=np.float64)
        label = name if name.lower().startswith(("р.", "река", "руч.", "канал")) else f"р. {name}"
        waterways.append((label, pts))

    if not waterways:
        return {}

    result: dict[str, str] = {}
    for br in bridges:
        # Sample along bridge (start, geometric midpoint, end) so 2-point bridges work accurately
        _, bcum = _polyline_cum_len(br.points_xy)
        blen = float(bcum[-1])
        sample_pts = [
            _sample_polyline_at(br.points_xy, bcum, blen * frac)[:2]
            for frac in (0.25, 0.5, 0.75)
        ]
        best_label = ""
        best_d = max_dist_m
        for label, wpts in waterways:
            for mx, my in sample_pts:
                for i in range(wpts.shape[0] - 1):
                    ax, ay = float(wpts[i, 0]), float(wpts[i, 1])
                    bx, by = float(wpts[i + 1, 0]), float(wpts[i + 1, 1])
                    dx, dy = bx - ax, by - ay
                    l2 = dx * dx + dy * dy
                    t = max(0.0, min(1.0, ((mx - ax) * dx + (my - ay) * dy) / l2)) if l2 > 1e-9 else 0.0
                    d = math.hypot(ax + t * dx - mx, ay + t * dy - my)
                    if d < best_d:
                        best_d = d
                        best_label = label
        if best_label:
            result[br.segment_id] = best_label
    return result


# --------------------------------------------------------------------------- #
# Signage Planner & Spatial Reservation Placement
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class PlannedSign:
    """Intermediate sign plan before spatial reservation & COLLADA emission."""

    sign_id: str
    gost_code: str
    category: str
    segment_id: str
    xy: tuple[float, float]
    travel_xy: tuple[float, float]
    side: str  # "right" | "left"
    plate_half_width_m: float
    board: CyrillicBoardSpec | None = None
    destinations: tuple[str, ...] = ()
    label_text: str = ""
    confidence: str = ConfidenceLevel.INFERRED.value
    has_sidewalk: bool = False
    half_width_m: float = 0.0
    anchor_xy: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class PlacedSign:
    """Final placed sign descriptor (also used for Phase 5 POI/BigMap metadata)."""

    sign_id: str
    gost_code: str
    category: str
    segment_id: str
    x: float
    y: float
    z: float
    yaw_rad: float
    shape_name: str
    label_text: str = ""
    destinations: tuple[str, ...] = ()
    confidence: str = ConfidenceLevel.INFERRED.value


def _polyline_cum_len(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    deltas = np.diff(pts[:, :2], axis=0)
    lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(lens)))
    return lens, cum


def _sample_polyline_at(pts: np.ndarray, cum: np.ndarray, dist_m: float) -> tuple[float, float, float, float]:
    d = max(0.0, min(float(cum[-1]), dist_m))
    idx = int(np.searchsorted(cum, d, side="right") - 1)
    idx = max(0, min(idx, pts.shape[0] - 2))
    d0, d1 = float(cum[idx]), float(cum[idx + 1])
    span = d1 - d0
    t = 0.0 if span <= 1e-6 else (d - d0) / span
    ax, ay = float(pts[idx, 0]), float(pts[idx, 1])
    bx, by = float(pts[idx + 1, 0]), float(pts[idx + 1, 1])
    dx, dy = bx - ax, by - ay
    slen = math.hypot(dx, dy)
    if slen <= 1e-6:
        return (ax, ay, 1.0, 0.0)
    return (ax + t * dx, ay + t * dy, dx / slen, dy / slen)


def _sample_polyline_smoothed_at(
    pts: np.ndarray,
    cum: np.ndarray,
    dist_m: float,
    window_m: float = 8.0,
) -> tuple[float, float, float, float]:
    """Return ``(x, y, tx, ty)`` with tangent smoothed over ``±window_m`` so signs align cleanly on curves."""
    px, py, raw_tx, raw_ty = _sample_polyline_at(pts, cum, dist_m)
    total_len = float(cum[-1])
    x0, y0, _, _ = _sample_polyline_at(pts, cum, max(0.0, dist_m - window_m))
    x1, y1, _, _ = _sample_polyline_at(pts, cum, min(total_len, dist_m + window_m))
    dx, dy = x1 - x0, y1 - y0
    slen = math.hypot(dx, dy)
    if slen > 1e-4:
        return (px, py, dx / slen, dy / slen)
    return (px, py, raw_tx, raw_ty)


def _sign_yaw_for_travel(tx: float, ty: float) -> float:
    return math.atan2(-tx, ty)


def _yaw_to_rot_matrix(yaw_rad: float) -> list[float]:
    """Convert CCW world-XY yaw (radians) to BeamNG row-vector ``rotationMatrix``."""
    c = round(math.cos(yaw_rad), 6)
    s = round(math.sin(yaw_rad), 6)
    return [c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0]


def _speed_to_gost_code(speed_kph: float) -> str:
    best = min(_SPEED_BUCKETS, key=lambda v: abs(v - speed_kph))
    return f"3.24_{best}"


_SIDEWALK_SURFACE_OFFSET_M = 0.15
_SIDEWALK_BAND_INNER_M = 0.20
_SIDEWALK_BAND_OUTER_M = 2.25
_OUTER_VERGE_OFFSET_M = 2.80


def _segment_has_sidewalk(seg: RoadSegmentIR | None, sidewalk_seg_ids: set[str]) -> bool:
    if seg is None or seg.bridge or seg.tunnel:
        return False
    if seg.segment_id in sidewalk_seg_ids:
        return True
    return seg.in_settlement and seg.role in {
        RoadRole.ARTERIAL.value,
        RoadRole.COLLECTOR.value,
        RoadRole.URBAN_STREET.value,
        RoadRole.RESIDENTIAL.value,
    }


def _side_offset_xy(
    cx: float,
    cy: float,
    tx: float,
    ty: float,
    half_width_m: float,
    plate_half_w: float,
    *,
    side: str = "right",
    extra_clearance_m: float = 0.65,
    has_sidewalk: bool = False,
) -> tuple[float, float]:
    # Minimum >= 0.5 m clear of carriageway edge + plate half width.
    # On urban roads with sidewalks, push signs onto the outer grass verge behind the sidewalk
    # (half_width_m + 2.8 m) so wide boards and posts never block pedestrian paths.
    if has_sidewalk:
        verge_clear = max(_OUTER_VERGE_OFFSET_M, 2.35 + plate_half_w * 0.45, extra_clearance_m)
        offset = half_width_m + verge_clear
    else:
        offset = half_width_m + max(0.50 + plate_half_w, extra_clearance_m)
    if side == "left":
        return (cx - ty * offset, cy + tx * offset)
    return (cx + ty * offset, cy - tx * offset)


def _is_major_signed_role(role: str) -> bool:
    return role in {
        RoadRole.HIGHWAY.value,
        RoadRole.ARTERIAL.value,
        RoadRole.COLLECTOR.value,
        RoadRole.URBAN_STREET.value,
        RoadRole.RAMP.value,
    }


def plan_gost_signage(
    network_ir: RoadNetworkIR,
    *,
    osm_data: OsmData | None = None,
    projection: RegionProjection | None = None,
) -> list[PlannedSign]:
    """Derive deduplicated P4 GOST + P5 Cyrillic sign plans from ``RoadNetworkIR``."""
    planned: list[PlannedSign] = []
    seq = 0

    def _next_id(prefix: str) -> str:
        nonlocal seq
        seq += 1
        return f"{prefix}_{seq}"

    settlement_dists = compute_settlement_distances(network_ir)
    bridge_rivers = extract_waterway_names_for_bridges(network_ir, osm_data, projection)
    settlement_by_name = {s.name.strip(): s for s in network_ir.settlements if s.name.strip()}
    sidewalk_seg_ids: set[str] = (
        {sw.segment_id for sw in network_ir.urban.sidewalk_corridors}
        if network_ir.urban is not None
        else set()
    )

    # Index segment cumulative lengths
    seg_cum: dict[str, np.ndarray] = {}
    for seg in network_ir.segments:
        if seg.points_xy.shape[0] >= 2:
            seg_cum[seg.segment_id] = _polyline_cum_len(seg.points_xy)[1]

    # 1. Segment-level signs (3.24 speed transitions, 3.20 overtaking bans, 1.11 curves, 6.13 km, river plates)
    km_accum_by_ref: dict[str, float] = {}
    for seg in network_ir.segments:
        if not seg.drivable or seg.tunnel or seg.points_xy.shape[0] < 2:
            continue
        cum = seg_cum[seg.segment_id]
        total_len = float(cum[-1])
        if total_len < 12.0:
            continue

        # Bridge river plate (only when real named waterway exists)
        if seg.bridge and seg.segment_id in bridge_rivers:
            river_name = bridge_rivers[seg.segment_id]
            sx, sy, tx, ty = _sample_polyline_at(seg.points_xy, cum, min(4.0, total_len * 0.2))
            is_blue = not seg.in_settlement
            board = CyrillicBoardSpec(
                board_id=f"riv_{seg.segment_id}",
                gost_code="river",
                lines=(river_name,),
                width_m=1.20,
                height_m=0.45,
                is_blue=is_blue,
                px_width=240,
                px_height=90,
            )
            px, py = _side_offset_xy(sx, sy, tx, ty, seg.half_width_m, 0.60, extra_clearance_m=0.80)
            planned.append(
                PlannedSign(
                    sign_id=_next_id("river"),
                    gost_code="river",
                    category="directional",
                    segment_id=seg.segment_id,
                    xy=(px, py),
                    travel_xy=(tx, ty),
                    side="right",
                    plate_half_width_m=0.60,
                    board=board,
                    label_text=river_name,
                    confidence=ConfidenceLevel.EXPLICIT.value,
                )
            )

        if seg.bridge or not _is_major_signed_role(seg.role):
            continue

        has_sw = _segment_has_sidewalk(seg, sidewalk_seg_ids)

        # Speed limit (3.24) near start of major roads when speed differs from default or explicit
        spd_prov = seg.provenance.get("speed_limit_kph")
        is_explicit_spd = spd_prov is not None and spd_prov.confidence == ConfidenceLevel.EXPLICIT
        if total_len >= 28.0 and (is_explicit_spd or seg.role in {RoadRole.HIGHWAY.value, RoadRole.ARTERIAL.value, RoadRole.COLLECTOR.value}):
            sx, sy, tx, ty = _sample_polyline_smoothed_at(seg.points_xy, cum, min(18.0, total_len * 0.25))
            px, py = _side_offset_xy(sx, sy, tx, ty, seg.half_width_m, 0.35, has_sidewalk=has_sw)
            gcode = _speed_to_gost_code(seg.speed_limit_kph)
            planned.append(
                PlannedSign(
                    sign_id=_next_id("spd"),
                    gost_code=gcode,
                    category="speed",
                    segment_id=seg.segment_id,
                    xy=(px, py),
                    travel_xy=(tx, ty),
                    side="right",
                    plate_half_width_m=0.35,
                    label_text=f"{int(round(seg.speed_limit_kph))} км/ч",
                    confidence=(spd_prov.confidence.value if spd_prov else ConfidenceLevel.INFERRED.value),
                    has_sidewalk=has_sw,
                    half_width_m=seg.half_width_m,
                    anchor_xy=(sx, sy),
                )
            )
            if not seg.oneway and total_len >= 160.0 and seg.role in {RoadRole.HIGHWAY.value, RoadRole.ARTERIAL.value}:
                sx2, sy2, tx2, ty2 = _sample_polyline_smoothed_at(seg.points_xy, cum, total_len - 18.0)
                px2, py2 = _side_offset_xy(sx2, sy2, -tx2, -ty2, seg.half_width_m, 0.35, has_sidewalk=has_sw)
                planned.append(
                    PlannedSign(
                        sign_id=_next_id("spdr"),
                        gost_code=gcode,
                        category="speed",
                        segment_id=seg.segment_id,
                        xy=(px2, py2),
                        travel_xy=(-tx2, -ty2),
                        side="right",
                        plate_half_width_m=0.35,
                        label_text=f"{int(round(seg.speed_limit_kph))} км/ч",
                        confidence=(spd_prov.confidence.value if spd_prov else ConfidenceLevel.INFERRED.value),
                        has_sidewalk=has_sw,
                        half_width_m=seg.half_width_m,
                        anchor_xy=(sx2, sy2),
                    )
                )

        # No-overtaking 3.20 outside settlements on structural non-junction sight bans
        if not seg.in_settlement and not seg.oneway and seg.lanes_forward == 1 and seg.lanes_backward == 1:
            for oz in seg.overtaking_zones:
                if not oz.allow_forward and oz.reason in {"curve_sight_restricted", "crest_sight_restricted"} and (oz.s1_m - oz.s0_m) >= 35.0:
                    sx, sy, tx, ty = _sample_polyline_at(seg.points_xy, cum, max(6.0, oz.s0_m))
                    px, py = _side_offset_xy(sx, sy, tx, ty, seg.half_width_m, 0.35, has_sidewalk=has_sw)
                    planned.append(
                        PlannedSign(
                            sign_id=_next_id("noov"),
                            gost_code="3.20",
                            category="prohibition",
                            segment_id=seg.segment_id,
                            xy=(px, py),
                            travel_xy=(tx, ty),
                            side="right",
                            plate_half_width_m=0.35,
                            confidence=oz.provenance.confidence.value,
                            has_sidewalk=has_sw,
                            half_width_m=seg.half_width_m,
                            anchor_xy=(sx, sy),
                        )
                    )
                    break

        # Sharp bend warning 1.11.1 / 1.11.2
        if seg.points_xy.shape[0] >= 3 and seg.role in {RoadRole.HIGHWAY.value, RoadRole.ARTERIAL.value}:
            pts = seg.points_xy
            for vi in range(1, pts.shape[0] - 1):
                ax, ay = float(pts[vi, 0] - pts[vi - 1, 0]), float(pts[vi, 1] - pts[vi - 1, 1])
                bx, by = float(pts[vi + 1, 0] - pts[vi, 0]), float(pts[vi + 1, 1] - pts[vi, 1])
                la, lb = math.hypot(ax, ay), math.hypot(bx, by)
                if la < 8.0 or lb < 8.0:
                    continue
                cross = (ax * by - ay * bx) / (la * lb)
                dot = (ax * bx + ay * by) / (la * lb)
                if dot <= math.cos(math.radians(38.0)):
                    wd = max(5.0, float(cum[vi]) - 45.0)
                    wx, wy, wtx, wty = _sample_polyline_at(pts, cum, wd)
                    px, py = _side_offset_xy(wx, wy, wtx, wty, seg.half_width_m, 0.45, has_sidewalk=has_sw)
                    planned.append(
                        PlannedSign(
                            sign_id=_next_id("bend"),
                            gost_code=("1.11.2" if cross > 0 else "1.11.1"),
                            category="warning",
                            segment_id=seg.segment_id,
                            xy=(px, py),
                            travel_xy=(wtx, wty),
                            side="right",
                            plate_half_width_m=0.45,
                            has_sidewalk=has_sw,
                            half_width_m=seg.half_width_m,
                            anchor_xy=(wx, wy),
                        )
                    )
                    break

        # 6.13 Kilometer markers along named highway refs
        if seg.road_ref and seg.role in {RoadRole.HIGHWAY.value, RoadRole.ARTERIAL.value} and not seg.in_settlement:
            prev_m = km_accum_by_ref.get(seg.road_ref, 0.0)
            next_m = prev_m + total_len
            if int(next_m // 1000.0) > int(prev_m // 1000.0):
                km_val = int(next_m // 1000.0)
                offset_s = min(total_len - 5.0, max(5.0, (km_val * 1000.0) - prev_m))
                sx, sy, tx, ty = _sample_polyline_at(seg.points_xy, cum, offset_s)
                px, py = _side_offset_xy(sx, sy, tx, ty, seg.half_width_m, 0.25)
                board = CyrillicBoardSpec(
                    board_id=f"km_{seg.road_ref}_{km_val}",
                    gost_code="6.13",
                    lines=(str(km_val),),
                    width_m=0.45,
                    height_m=0.55,
                    is_blue=True,
                    road_ref=seg.road_ref,
                    px_width=96,
                    px_height=116,
                )
                planned.append(
                    PlannedSign(
                        sign_id=_next_id("km"),
                        gost_code="6.13",
                        category="km",
                        segment_id=seg.segment_id,
                        xy=(px, py),
                        travel_xy=(tx, ty),
                        side="right",
                        plate_half_width_m=0.25,
                        board=board,
                        label_text=f"{seg.road_ref} {km_val} км",
                    )
                )
            km_accum_by_ref[seg.road_ref] = next_m

    # 2. Crosswalk signs (5.19.1 right / 5.19.2 left + 1.22 ahead on >= 60 km/h)
    for cw in network_ir.crosswalks:
        if not (cw.has_zebra or cw.has_signals):
            continue
        seg = network_ir.get_segment(cw.segment_id)
        if seg is None or seg.bridge or seg.tunnel:
            continue
        tx, ty = cw.heading_xy
        has_sw = _segment_has_sidewalk(seg, sidewalk_seg_ids)
        # Near-side right 5.19.1
        px_r, py_r = _side_offset_xy(cw.xy[0], cw.xy[1], tx, ty, seg.half_width_m, 0.43, side="right", has_sidewalk=has_sw)
        planned.append(
            PlannedSign(
                sign_id=_next_id("cw"),
                gost_code="5.19.1",
                category="crosswalk",
                segment_id=seg.segment_id,
                xy=(px_r, py_r),
                travel_xy=(tx, ty),
                side="right",
                plate_half_width_m=0.43,
                confidence=cw.provenance.confidence.value,
                has_sidewalk=has_sw,
                half_width_m=seg.half_width_m,
                anchor_xy=(cw.xy[0], cw.xy[1]),
            )
        )
        # Opposite-side 5.19.2 on two-way or multi-lane roads
        if not seg.oneway or seg.total_lanes >= 2:
            px_l, py_l = _side_offset_xy(cw.xy[0], cw.xy[1], -tx, -ty, seg.half_width_m, 0.43, side="right", has_sidewalk=has_sw)
            planned.append(
                PlannedSign(
                    sign_id=_next_id("cwl"),
                    gost_code="5.19.2",
                    category="crosswalk",
                    segment_id=seg.segment_id,
                    xy=(px_l, py_l),
                    travel_xy=(-tx, -ty),
                    side="right",
                    plate_half_width_m=0.43,
                    confidence=cw.provenance.confidence.value,
                    has_sidewalk=has_sw,
                    half_width_m=seg.half_width_m,
                    anchor_xy=(cw.xy[0], cw.xy[1]),
                )
            )
        # 1.22 advance warning on higher-speed roads
        if not cw.has_signals and seg.speed_limit_kph >= 60.0 and seg.segment_id in seg_cum:
            cum = seg_cum[seg.segment_id]
            adv_s = max(5.0, cw.s_m - (120.0 if not seg.in_settlement else 50.0))
            if cw.s_m - adv_s >= 25.0:
                wx, wy, wtx, wty = _sample_polyline_at(seg.points_xy, cum, adv_s)
                px_w, py_w = _side_offset_xy(wx, wy, wtx, wty, seg.half_width_m, 0.45, has_sidewalk=has_sw)
                planned.append(
                    PlannedSign(
                        sign_id=_next_id("cwwarn"),
                        gost_code="1.22",
                        category="warning",
                        segment_id=seg.segment_id,
                        xy=(px_w, py_w),
                        travel_xy=(wtx, wty),
                        side="right",
                        plate_half_width_m=0.45,
                        has_sidewalk=has_sw,
                        half_width_m=seg.half_width_m,
                        anchor_xy=(wx, wy),
                    )
                )

    # 3. Bus stop signs (5.16)
    for bs in network_ir.bus_stops:
        seg = network_ir.get_segment(bs.segment_id)
        if seg is None or seg.bridge:
            continue
        tx, ty = bs.tangent_xy
        travel = (-tx, -ty) if bs.side == "left" else (tx, ty)
        px, py = _side_offset_xy(bs.xy[0], bs.xy[1], travel[0], travel[1], 0.5, 0.35, extra_clearance_m=0.6)
        planned.append(
            PlannedSign(
                sign_id=_next_id("bus"),
                gost_code="5.16",
                category="bus_stop",
                segment_id=seg.segment_id,
                xy=(px, py),
                travel_xy=travel,
                side="right",
                plate_half_width_m=0.35,
                label_text=bs.name,
                confidence=bs.provenance.confidence.value,
            )
        )

    # 4. Level crossings (1.3.1/1.3.2, 1.1/1.2, 1.4.1..1.4.3, 2.5)
    for lc in network_ir.level_crossings:
        seg = network_ir.get_segment(lc.segment_id)
        if seg is None or seg.segment_id not in seg_cum:
            continue
        cum = seg_cum[seg.segment_id]
        total_len = float(cum[-1])
        for dir_s in (-1.0, 1.0):
            if seg.oneway and dir_s < 0:
                continue
            # Crossbuck 1.3.x at ~8 m before rail
            s_xb = lc.s_m - dir_s * 8.0
            if 0.0 <= s_xb <= total_len:
                sx, sy, tx, ty = _sample_polyline_at(seg.points_xy, cum, s_xb)
                tr = (tx, ty) if dir_s > 0 else (-tx, -ty)
                px, py = _side_offset_xy(sx, sy, tr[0], tr[1], seg.half_width_m, 0.55)
                planned.append(
                    PlannedSign(
                        sign_id=_next_id("railxb"),
                        gost_code=("1.3.2" if lc.track_count >= 2 else "1.3.1"),
                        category="rail",
                        segment_id=seg.segment_id,
                        xy=(px, py),
                        travel_xy=tr,
                        side="right",
                        plate_half_width_m=0.55,
                        confidence=lc.provenance.confidence.value,
                    )
                )
            # Warning 1.1/1.2 + 1.4.1 at ~55-140 m before rail
            s_warn = lc.s_m - dir_s * min(120.0 if not seg.in_settlement else 55.0, total_len * 0.45)
            if 2.0 <= s_warn <= total_len - 2.0 and abs(s_warn - lc.s_m) >= 18.0:
                sx, sy, tx, ty = _sample_polyline_at(seg.points_xy, cum, s_warn)
                tr = (tx, ty) if dir_s > 0 else (-tx, -ty)
                px, py = _side_offset_xy(sx, sy, tr[0], tr[1], seg.half_width_m, 0.45)
                planned.append(
                    PlannedSign(
                        sign_id=_next_id("railw"),
                        gost_code=("1.1" if lc.has_barrier else "1.2"),
                        category="rail",
                        segment_id=seg.segment_id,
                        xy=(px, py),
                        travel_xy=tr,
                        side="right",
                        plate_half_width_m=0.45,
                        confidence=lc.provenance.confidence.value,
                    )
                )

    # 5. Junction signs: priority (2.1/2.4/2.5), roundabout (4.3), oneway (5.5/5.6),
    #    lane dirs (5.15.1), settlement entry/exit (5.23/5.24), P5 directional (6.10.1 / 6.10.2)
    for junc in network_ir.junctions:
        _plan_junction_signs(
            junc, network_ir, seg_cum, settlement_dists, settlement_by_name, sidewalk_seg_ids, planned, _next_id
        )

    # 6. GOST 1.34.1 / 1.34.2 sharp-curve chevrons, 1.34.3 T-junction chevrons,
    #    C1/C3 rural delineator posts & bridge portal hazard reflectors
    _plan_chevrons_and_delineators(network_ir, seg_cum, sidewalk_seg_ids, planned, _next_id)

    return planned


def _plan_chevrons_and_delineators(
    network_ir: RoadNetworkIR,
    seg_cum: dict[str, np.ndarray],
    sidewalk_seg_ids: set[str],
    planned: list[PlannedSign],
    next_id: Any,
) -> None:
    """Plan GOST 1.34.1/1.34.2 curve chevrons, 1.34.3 T-junction chevrons, C1/C3 delineators & bridge reflectors."""
    # 1. Horizontal curve 1.34.1 (right turn) / 1.34.2 (left turn) chevrons + rural C1/C3 delineators
    for seg in network_ir.segments:
        if not seg.drivable or not seg.paved or seg.tunnel or seg.points_xy.shape[0] < 2:
            continue
        cum = seg_cum.get(seg.segment_id)
        if cum is None:
            continue
        total_len = float(cum[-1])

        # Bridge portal hazard reflectors flanking both ends of bridges
        if seg.bridge and total_len >= 12.0:
            for at_end, s_br in ((False, 0.5), (True, max(0.5, total_len - 0.5))):
                bx, by, btx, bty = _sample_polyline_at(seg.points_xy, cum, s_br)
                tr_dir = (-btx, -bty) if at_end else (btx, bty)
                # Right-shoulder reflector facing approaching traffic into the bridge portal
                px_r, py_r = _side_offset_xy(bx, by, tr_dir[0], tr_dir[1], seg.half_width_m, 0.14, side="right", extra_clearance_m=0.70)
                planned.append(
                    PlannedSign(
                        sign_id=next_id("bref"),
                        gost_code="bridge_reflector",
                        category="reflector",
                        segment_id=seg.segment_id,
                        xy=(px_r, py_r),
                        travel_xy=tr_dir,
                        side="right",
                        plate_half_width_m=0.14,
                    )
                )
            continue

        if seg.roundabout or seg.points_xy.shape[0] < 3 or total_len < 24.0:
            continue
        if seg.highway not in {
            "motorway",
            "motorway_link",
            "trunk",
            "trunk_link",
            "primary",
            "primary_link",
            "secondary",
            "secondary_link",
            "tertiary",
            "tertiary_link",
            "unclassified",
        }:
            continue

        pts = seg.points_xy
        n = pts.shape[0]
        is_fast = seg.highway in {"motorway", "trunk", "primary", "motorway_link", "trunk_link", "primary_link"} or seg.speed_limit_kph >= 80.0
        r_thresh = 220.0 if is_fast else 130.0
        defl_thresh_deg = 22.0 if is_fast else 28.0
        has_sw = _segment_has_sidewalk(seg, sidewalk_seg_ids)

        # Compute per-vertex osculating radius and signed turn direction (+1 left turn, -1 right turn)
        radii = np.full(n, float("inf"), dtype=np.float64)
        turn_sgn = np.zeros(n, dtype=np.float64)
        defl_rad = np.zeros(n, dtype=np.float64)
        for i in range(1, n - 1):
            ax, ay = float(pts[i, 0] - pts[i - 1, 0]), float(pts[i, 1] - pts[i - 1, 1])
            bx, by = float(pts[i + 1, 0] - pts[i, 0]), float(pts[i + 1, 1] - pts[i, 1])
            la, lb = math.hypot(ax, ay), math.hypot(bx, by)
            lc = math.hypot(float(pts[i + 1, 0] - pts[i - 1, 0]), float(pts[i + 1, 1] - pts[i - 1, 1]))
            if la < 1.0 or lb < 1.0 or lc < 1.0:
                continue
            cross = ax * by - ay * bx
            dot = max(-1.0, min(1.0, (ax * bx + ay * by) / (la * lb)))
            ang = math.acos(dot)
            defl_rad[i] = ang
            if abs(cross) > 1e-6:
                radii[i] = (la * lb * lc) / (2.0 * abs(cross))
                turn_sgn[i] = 1.0 if cross > 0.0 else -1.0

        # Scan contiguous sharp curve runs
        i = 1
        while i < n - 1:
            if radii[i] < r_thresh and turn_sgn[i] != 0.0:
                sgn = turn_sgn[i]
                j = i
                cum_defl = 0.0
                while j < n - 1 and radii[j] < r_thresh * 1.35 and (turn_sgn[j] == sgn or turn_sgn[j] == 0.0):
                    cum_defl += float(defl_rad[j])
                    j += 1
                if math.degrees(cum_defl) >= defl_thresh_deg:
                    s_start = float(cum[max(0, i - 1)])
                    s_end = float(cum[min(n - 1, j)])
                    arc_len = s_end - s_start
                    # Outer arc side relative to forward travel:
                    # Right turn (sgn < 0): outer arc is LEFT of forward travel -> GOST 1.34.1 (>>>)
                    # Left turn  (sgn > 0): outer arc is RIGHT of forward travel -> GOST 1.34.2 (<<<)
                    is_right_turn = sgn < 0.0
                    outer_side = "left" if is_right_turn else "right"
                    chevron_code = "1.34.1" if is_right_turn else "1.34.2"
                    spacing = 14.0 if arc_len >= 28.0 else max(8.0, arc_len * 0.45)
                    n_chev = max(1, min(6, int(arc_len / spacing) + 1))
                    s_samples = np.linspace(s_start + min(4.0, arc_len * 0.2), s_end - min(4.0, arc_len * 0.2), n_chev)
                    for s_c in s_samples:
                        cx, cy, tx, ty = _sample_polyline_smoothed_at(pts, cum, float(s_c), window_m=6.0)
                        px, py = _side_offset_xy(
                            cx,
                            cy,
                            tx,
                            ty,
                            seg.half_width_m,
                            0.38,
                            side=outer_side,
                            extra_clearance_m=0.85,
                            has_sidewalk=has_sw,
                        )
                        planned.append(
                            PlannedSign(
                                sign_id=next_id("chev"),
                                gost_code=chevron_code,
                                category="chevron",
                                segment_id=seg.segment_id,
                                xy=(px, py),
                                travel_xy=(tx, ty),
                                side=outer_side,
                                plate_half_width_m=0.38,
                                has_sidewalk=has_sw,
                                half_width_m=seg.half_width_m,
                                anchor_xy=(cx, cy),
                            )
                        )
                    # Rural unlit curve C1/C3 delineators along shoulder
                    if not seg.in_settlement and seg.lit is not True and seg.role in {
                        RoadRole.HIGHWAY.value,
                        RoadRole.ARTERIAL.value,
                        RoadRole.COLLECTOR.value,
                    }:
                        n_del = max(2, min(8, int(arc_len / 24.0) + 1))
                        for s_d in np.linspace(max(2.0, s_start - 15.0), min(total_len - 2.0, s_end + 15.0), n_del):
                            dx_c, dy_c, dtx, dty = _sample_polyline_smoothed_at(pts, cum, float(s_d), window_m=6.0)
                            px_d, py_d = _side_offset_xy(dx_c, dy_c, dtx, dty, seg.half_width_m, 0.12, side="right", extra_clearance_m=0.75)
                            planned.append(
                                PlannedSign(
                                    sign_id=next_id("delin"),
                                    gost_code="delineator_c1",
                                    category="delineator",
                                    segment_id=seg.segment_id,
                                    xy=(px_d, py_d),
                                    travel_xy=(dtx, dty),
                                    side="right",
                                    plate_half_width_m=0.12,
                                )
                            )
                i = j
            else:
                i += 1

    # 2. T-junction head-on 1.34.3 split chevrons
    for junc in network_ir.junctions:
        if len(junc.approaches) != 3:
            continue
        if junc.kind not in {JunctionKind.T_JUNCTION.value, JunctionKind.MULTILANE.value}:
            continue
        apps = junc.approaches
        # Identify the pair of collinear through-arms (~180 deg apart) and the perpendicular stem arm
        best_pair: tuple[int, int] | None = None
        best_opp = 180.0
        for a_i in range(3):
            for b_i in range(a_i + 1, 3):
                diff = abs(((apps[b_i].bearing_deg - apps[a_i].bearing_deg + 180.0) % 360.0) - 180.0)
                err = abs(180.0 - diff)
                if err < best_opp:
                    best_opp = err
                    best_pair = (a_i, b_i)
        if best_pair is None or best_opp > 32.0:
            continue
        stem_idx = next(idx for idx in range(3) if idx not in best_pair)
        stem = apps[stem_idx]
        if stem.lanes_in <= 0:
            continue
        stem_seg = network_ir.get_segment(stem.segment_id)
        if stem_seg is None or stem_seg.bridge or stem_seg.tunnel or not stem_seg.paved:
            continue
        through_half_w = max(apps[best_pair[0]].width_m, apps[best_pair[1]].width_m) * 0.5
        # Incoming heading of traffic driving down the stem toward the T-bar
        hx, hy = -stem.dir_xy[0], -stem.dir_xy[1]
        # Place 1.34.3 straight across the through road on the far outer verge facing back along the stem
        far_dist = through_half_w + 1.35
        px = junc.xy[0] + hx * far_dist
        py = junc.xy[1] + hy * far_dist
        planned.append(
            PlannedSign(
                sign_id=next_id("tchev"),
                gost_code="1.34.3",
                category="chevron",
                segment_id=stem.segment_id,
                xy=(px, py),
                travel_xy=(hx, hy),
                side="right",
                plate_half_width_m=0.90,
            )
        )


def _plan_junction_signs(
    junc: JunctionIR,
    network_ir: RoadNetworkIR,
    seg_cum: dict[str, np.ndarray],
    settlement_dists: dict[str, dict[int, float]],
    settlement_by_name: dict[str, SettlementZoneIR],
    sidewalk_seg_ids: set[str],
    planned: list[PlannedSign],
    next_id: Any,
) -> None:
    # Splitter island 4.2.1 on ONEWAY_SPLIT_MERGE
    for isl in junc.islands:
        if isl.polygon_xy:
            xs = [p[0] for p in isl.polygon_xy]
            ys = [p[1] for p in isl.polygon_xy]
            cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
            # Aim toward incoming split approach
            in_apps = [a for a in junc.approaches if a.lanes_in > 0]
            tx, ty = (-in_apps[0].dir_xy[0], -in_apps[0].dir_xy[1]) if in_apps else (1.0, 0.0)
            planned.append(
                PlannedSign(
                    sign_id=next_id("isl"),
                    gost_code="4.2.1",
                    category="mandatory",
                    segment_id=(in_apps[0].segment_id if in_apps else junc.junction_id),
                    xy=(cx, cy),
                    travel_xy=(tx, ty),
                    side="right",
                    plate_half_width_m=0.35,
                )
            )

    # Settlement entry/exit at degree-2 or junction boundary transitions
    if len(junc.approaches) == 2:
        s_a = network_ir.get_segment(junc.approaches[0].segment_id)
        s_b = network_ir.get_segment(junc.approaches[1].segment_id)
        if s_a is not None and s_b is not None and s_a.in_settlement != s_b.in_settlement:
            in_seg = s_a if s_a.in_settlement else s_b
            out_seg = s_b if s_a.in_settlement else s_a
            app_in = junc.approaches[0] if s_a.in_settlement else junc.approaches[1]
            sname = in_seg.settlement_name.strip()
            if sname:
                sz = settlement_by_name.get(sname)
                is_white = sz.is_white_sign if sz is not None else True
                cum_out = seg_cum.get(out_seg.segment_id)
                if cum_out is not None and float(cum_out[-1]) >= 10.0:
                    app_out = junc.approaches[1] if s_a.in_settlement else junc.approaches[0]
                    # Entering settlement -> 5.23.1/5.23.2; leaving -> 5.24.1/5.24.2
                    travel_enter = app_in.dir_xy
                    code_enter = "5.23.1" if is_white else "5.23.2"
                    has_sw_in = _segment_has_sidewalk(in_seg, sidewalk_seg_ids)
                    px, py = _side_offset_xy(
                        junc.xy[0], junc.xy[1], travel_enter[0], travel_enter[1], in_seg.half_width_m, 0.90, extra_clearance_m=0.8, has_sidewalk=has_sw_in
                    )
                    b_enter = CyrillicBoardSpec(
                        board_id=f"set_in_{sname}_{junc.node_id}",
                        gost_code=code_enter,
                        lines=(sname,),
                        width_m=1.80,
                        height_m=0.72,
                        is_blue=not is_white,
                        px_width=360,
                        px_height=144,
                    )
                    planned.append(
                        PlannedSign(
                            sign_id=next_id("setin"),
                            gost_code=code_enter,
                            category="settlement",
                            segment_id=in_seg.segment_id,
                            xy=(px, py),
                            travel_xy=travel_enter,
                            side="right",
                            plate_half_width_m=0.90,
                            board=b_enter,
                            label_text=sname,
                            confidence=ConfidenceLevel.EXPLICIT.value,
                            has_sidewalk=has_sw_in,
                            half_width_m=in_seg.half_width_m,
                            anchor_xy=(junc.xy[0], junc.xy[1]),
                        )
                    )
                    if not out_seg.oneway:
                        travel_exit = app_out.dir_xy
                        code_exit = "5.24.1" if is_white else "5.24.2"
                        has_sw_out = _segment_has_sidewalk(out_seg, sidewalk_seg_ids)
                        px2, py2 = _side_offset_xy(
                            junc.xy[0], junc.xy[1], travel_exit[0], travel_exit[1], out_seg.half_width_m, 0.90, extra_clearance_m=0.8, has_sidewalk=has_sw_out
                        )
                        b_exit = CyrillicBoardSpec(
                            board_id=f"set_out_{sname}_{junc.node_id}",
                            gost_code=code_exit,
                            lines=(sname,),
                            width_m=1.80,
                            height_m=0.72,
                            is_blue=not is_white,
                            has_end_slash=True,
                            px_width=360,
                            px_height=144,
                        )
                        planned.append(
                            PlannedSign(
                                sign_id=next_id("setout"),
                                gost_code=code_exit,
                                category="settlement",
                                segment_id=out_seg.segment_id,
                                xy=(px2, py2),
                                travel_xy=travel_exit,
                                side="right",
                                plate_half_width_m=0.90,
                                board=b_exit,
                                label_text=f"Конец {sname}",
                                confidence=ConfidenceLevel.EXPLICIT.value,
                                has_sidewalk=has_sw_out,
                                half_width_m=out_seg.half_width_m,
                                anchor_xy=(junc.xy[0], junc.xy[1]),
                            )
                        )

    if len(junc.approaches) < 3:
        return

    for app in junc.approaches:
        seg = network_ir.get_segment(app.segment_id)
        if seg is None or seg.bridge or seg.tunnel or not _is_major_signed_role(seg.role):
            continue
        cum = seg_cum.get(seg.segment_id)
        if cum is None or float(cum[-1]) < 16.0:
            continue
        total_len = float(cum[-1])

        # Incoming approach signs
        if app.lanes_in > 0:
            has_sw = _segment_has_sidewalk(seg, sidewalk_seg_ids)
            dist_back = min(12.0, total_len * 0.35)
            s_pos = (total_len - dist_back) if app.at_end else dist_back
            sx, sy, stx, sty = _sample_polyline_smoothed_at(seg.points_xy, cum, s_pos)
            tx, ty = (stx, sty) if app.at_end else (-stx, -sty)
            px, py = _side_offset_xy(sx, sy, tx, ty, seg.half_width_m, 0.45, has_sidewalk=has_sw)

            if junc.kind == JunctionKind.ROUNDABOUT.value and not seg.roundabout:
                planned.append(
                    PlannedSign(
                        sign_id=next_id("rbt"),
                        gost_code="4.3",
                        category="mandatory",
                        segment_id=seg.segment_id,
                        xy=(px, py),
                        travel_xy=(tx, ty),
                        side="right",
                        plate_half_width_m=0.35,
                        has_sidewalk=has_sw,
                        half_width_m=seg.half_width_m,
                        anchor_xy=(sx, sy),
                    )
                )
            elif not junc.signalized:
                if app.control == "stop":
                    planned.append(
                        PlannedSign(
                            sign_id=next_id("stop"),
                            gost_code="2.5",
                            category="priority",
                            segment_id=seg.segment_id,
                            xy=(px, py),
                            travel_xy=(tx, ty),
                            side="right",
                            plate_half_width_m=0.35,
                            confidence=app.provenance.confidence.value,
                            has_sidewalk=has_sw,
                            half_width_m=seg.half_width_m,
                            anchor_xy=(sx, sy),
                        )
                    )
                elif app.control == "yield":
                    planned.append(
                        PlannedSign(
                            sign_id=next_id("gw"),
                            gost_code="2.4",
                            category="priority",
                            segment_id=seg.segment_id,
                            xy=(px, py),
                            travel_xy=(tx, ty),
                            side="right",
                            plate_half_width_m=0.45,
                            confidence=app.provenance.confidence.value,
                            has_sidewalk=has_sw,
                            half_width_m=seg.half_width_m,
                            anchor_xy=(sx, sy),
                        )
                    )
                elif app.control == "main" and seg.role in {
                    RoadRole.HIGHWAY.value,
                    RoadRole.ARTERIAL.value,
                    RoadRole.COLLECTOR.value,
                }:
                    planned.append(
                        PlannedSign(
                            sign_id=next_id("main"),
                            gost_code="2.1",
                            category="priority",
                            segment_id=seg.segment_id,
                            xy=(px, py),
                            travel_xy=(tx, ty),
                            side="right",
                            plate_half_width_m=0.35,
                            confidence=app.provenance.confidence.value,
                            has_sidewalk=has_sw,
                            half_width_m=seg.half_width_m,
                            anchor_xy=(sx, sy),
                        )
                    )
                elif len(junc.approaches) >= 3:
                    # Fallback to topology-inferred 2.1 (Main Road) / 2.4 (Yield) when OSM lacks priority tags
                    from ivanovo2beam.roads.junctions import infer_junction_priority_signs

                    inferred_prio = infer_junction_priority_signs(junc)
                    inf_code = inferred_prio.get(app.segment_id)
                    if inf_code in {"2.1", "2.4"}:
                        planned.append(
                            PlannedSign(
                                sign_id=next_id("inf_prio"),
                                gost_code=inf_code,
                                category="priority",
                                segment_id=seg.segment_id,
                                xy=(px, py),
                                travel_xy=(tx, ty),
                                side="right",
                                plate_half_width_m=(0.45 if inf_code == "2.4" else 0.35),
                                confidence=ConfidenceLevel.INFERRED.value,
                                has_sidewalk=has_sw,
                                half_width_m=seg.half_width_m,
                                anchor_xy=(sx, sy),
                            )
                        )
            else:
                # Signalized junction -> 6.16 STOP plate at stop line
                planned.append(
                    PlannedSign(
                        sign_id=next_id("stopl"),
                        gost_code="6.16",
                        category="priority",
                        segment_id=seg.segment_id,
                        xy=(px, py),
                        travel_xy=(tx, ty),
                        side="right",
                        plate_half_width_m=0.40,
                        has_sidewalk=has_sw,
                        half_width_m=seg.half_width_m,
                        anchor_xy=(sx, sy),
                    )
                )

            # Dynamic 5.15.1 multi-lane directions from RoadSegmentIR when >= 2 incoming lanes
            if app.lanes_in >= 2:
                dyn_515_1 = build_dynamic_515_1_board(seg, at_end=app.at_end, board_id=f"b5151_{junc.node_id}_{seg.segment_id}")
                has_explicit_turns = any(
                    ln.turn_provenance and ln.turn_provenance.confidence == ConfidenceLevel.EXPLICIT
                    for ln in seg.lanes
                )
                if dyn_515_1 is not None and (has_explicit_turns or seg.total_lanes >= 4):
                    s_515 = (total_len - min(24.0, total_len * 0.55)) if app.at_end else min(24.0, total_len * 0.55)
                    if abs(s_515 - s_pos) >= 6.0:
                        sx5, sy5, stx5, sty5 = _sample_polyline_smoothed_at(seg.points_xy, cum, s_515)
                        tx5, ty5 = (stx5, sty5) if app.at_end else (-stx5, -sty5)
                        px5, py5 = _side_offset_xy(sx5, sy5, tx5, ty5, seg.half_width_m, dyn_515_1.width_m * 0.5, has_sidewalk=has_sw)
                        planned.append(
                            PlannedSign(
                                sign_id=next_id("ldir"),
                                gost_code="5.15.1",
                                category="special",
                                segment_id=seg.segment_id,
                                xy=(px5, py5),
                                travel_xy=(tx5, ty5),
                                side="right",
                                plate_half_width_m=dyn_515_1.width_m * 0.5,
                                board=dyn_515_1,
                                confidence=(ConfidenceLevel.EXPLICIT.value if has_explicit_turns else ConfidenceLevel.INFERRED.value),
                                has_sidewalk=has_sw,
                                half_width_m=seg.half_width_m,
                                anchor_xy=(sx5, sy5),
                            )
                        )

            # P5 Directional sign (6.10.1 intercity blue or 6.10.2 urban white)
            min_dir_len = 25.0 if seg.in_settlement else 35.0
            if seg.role in {RoadRole.HIGHWAY.value, RoadRole.ARTERIAL.value, RoadRole.COLLECTOR.value} and total_len >= min_dir_len:
                dir_board = _build_junction_directional_board(junc, app, seg, network_ir, settlement_dists)
                if dir_board is not None:
                    s_dir = (total_len - min(34.0, total_len * 0.72)) if app.at_end else min(34.0, total_len * 0.72)
                    sdx, sdy, stxd, styd = _sample_polyline_smoothed_at(seg.points_xy, cum, s_dir)
                    txd, tyd = (stxd, styd) if app.at_end else (-stxd, -styd)
                    pxd, pyd = _side_offset_xy(
                        sdx,
                        sdy,
                        txd,
                        tyd,
                        seg.half_width_m,
                        dir_board.width_m * 0.5,
                        extra_clearance_m=0.85,
                        has_sidewalk=has_sw,
                    )
                    planned.append(
                        PlannedSign(
                            sign_id=next_id("dir"),
                            gost_code=dir_board.gost_code,
                            category="directional",
                            segment_id=seg.segment_id,
                            xy=(pxd, pyd),
                            travel_xy=(txd, tyd),
                            side="right",
                            plate_half_width_m=dir_board.width_m * 0.5,
                            board=dir_board,
                            destinations=dir_board.lines,
                            label_text=" / ".join(dir_board.lines),
                            has_sidewalk=has_sw,
                            half_width_m=seg.half_width_m,
                            anchor_xy=(sdx, sdy),
                        )
                    )

        # 5.5 one-way entry sign on outgoing one-way arm
        if seg.oneway and app.lanes_out > 0 and total_len >= 20.0:
            has_sw_out = _segment_has_sidewalk(seg, sidewalk_seg_ids)
            s_ow = 8.0 if not app.at_end else max(4.0, total_len - 8.0)
            sxo, syo, ox, oy = _sample_polyline_at(seg.points_xy, cum, s_ow)
            pxo, pyo = _side_offset_xy(sxo, syo, ox, oy, seg.half_width_m, 0.35, has_sidewalk=has_sw_out)
            planned.append(
                PlannedSign(
                    sign_id=next_id("oneway"),
                    gost_code="5.5",
                    category="special",
                    segment_id=seg.segment_id,
                    xy=(pxo, pyo),
                    travel_xy=(ox, oy),
                    side="right",
                    plate_half_width_m=0.35,
                    has_sidewalk=has_sw_out,
                    half_width_m=seg.half_width_m,
                    anchor_xy=(sxo, syo),
                )
            )


def _build_junction_directional_board(
    junc: JunctionIR,
    app_in: Any,
    seg_in: RoadSegmentIR,
    network_ir: RoadNetworkIR,
    settlement_dists: dict[str, dict[int, float]],
) -> CyrillicBoardSpec | None:
    """Build a 6.10.1 (blue intercity) or 6.10.2 (white urban) directional board, or None.

    Strict zero-hallucination: only includes real named settlements reachable via
    Dijkstra, real ``street_name``s, or real ``road_ref``s. Returns ``None`` if
    no real destination or street name exists.
    """
    in_travel = (-app_in.dir_xy[0], -app_in.dir_xy[1])
    dest_entries: list[tuple[str, int | None, str, int]] = []  # (label, km, arrow, rank)

    for out_app in junc.approaches:
        if out_app.segment_id == app_in.segment_id or out_app.lanes_out <= 0:
            continue
        out_seg = network_ir.get_segment(out_app.segment_id)
        if out_seg is None or not _is_major_signed_role(out_seg.role):
            continue

        # Signed turn angle to pick arrow direction
        cross = in_travel[0] * out_app.dir_xy[1] - in_travel[1] * out_app.dir_xy[0]
        dot = max(-1.0, min(1.0, in_travel[0] * out_app.dir_xy[0] + in_travel[1] * out_app.dir_xy[1]))
        ang = math.degrees(math.atan2(cross, dot))
        if abs(ang) <= 30.0:
            arrow = "straight"
        elif 30.0 < ang <= 135.0:
            arrow = "left"
        elif -135.0 <= ang < -30.0:
            arrow = "right"
        else:
            continue

        # Exit node of out_seg away from junction
        far_node = out_seg.start_node_id if out_app.at_end else out_seg.end_node_id

        if not seg_in.in_settlement:
            # 6.10.1 intercity blue: pick closest reachable settlement via Dijkstra
            best_s: tuple[float, str] | None = None
            for sname, dist_map in settlement_dists.items():
                if sname == seg_in.settlement_name.strip():
                    continue
                d_far = dist_map.get(far_node)
                d_here = dist_map.get(junc.node_id, float("inf"))
                if d_far is not None and d_far < d_here:
                    total_d = d_far + out_seg.length_m
                    if best_s is None or total_d < best_s[0]:
                        best_s = (total_d, sname)
            if best_s is not None:
                km = max(1, int(round(best_s[0] / 1000.0)))
                dest_entries.append((best_s[1], km, arrow, 0))
            elif out_seg.road_ref:
                dest_entries.append((out_seg.road_ref, None, arrow, 1))
        else:
            # 6.10.2 urban white: street name or road_ref on outgoing arm
            if out_seg.street_name:
                dest_entries.append((out_seg.street_name, None, arrow, 0))
            elif out_seg.road_ref:
                dest_entries.append((out_seg.road_ref, None, arrow, 1))

    if not dest_entries:
        return None

    # Deduplicate labels and pick top <= 2 lines for clean readability
    dest_entries.sort(key=lambda item: (item[3], item[1] if item[1] is not None else 9999, item[0]))
    seen_lbl: set[str] = set()
    chosen: list[tuple[str, int | None, str]] = []
    for lbl, km, arr, _ in dest_entries:
        if lbl in seen_lbl:
            continue
        seen_lbl.add(lbl)
        chosen.append((lbl, km, arr))
        if len(chosen) >= 2:
            break

    if not chosen:
        return None

    is_blue = not seg_in.in_settlement
    gost_code = "6.10.1" if is_blue else "6.10.2"
    lines = tuple(c[0] for c in chosen)
    kms = tuple(c[1] for c in chosen)
    arrow = chosen[0][2]
    max_chars = max(len(l) + (4 if k is not None else 0) for l, k, _ in chosen)
    if is_blue:
        # Highway 6.10.1 boards: realistic 2.4-3.4 m span for 80-150 m legibility
        w_m = min(3.40, max(2.40, 0.95 + max_chars * 0.135))
        h_m = 0.85 if len(chosen) == 1 else 1.35
        px_w = min(640, max(360, int(round(w_m * 180))))
        px_h = 148 if len(chosen) == 1 else 232
    else:
        # Urban 6.10.2 boards: compact driver-eye 1.35-2.25 m span, 0.55-0.95 m height
        w_m = min(2.25, max(1.35, 0.65 + max_chars * 0.085))
        h_m = 0.60 if len(chosen) == 1 else 0.92
        px_w = min(480, max(280, int(round(w_m * 200))))
        px_h = 124 if len(chosen) == 1 else 188

    return CyrillicBoardSpec(
        board_id=f"dir_{junc.node_id}_{app_in.segment_id}",
        gost_code=gost_code,
        lines=lines,
        width_m=round(w_m, 2),
        height_m=h_m,
        is_blue=is_blue,
        arrow=arrow,
        distances_km=kms,
        px_width=px_w,
        px_height=px_h,
    )


def _carriageway_clear(
    x: float,
    y: float,
    carriageway_index: CarriagewayIndex | None,
    min_dist_from_edge_m: float = 0.50,
    *,
    network_ir: RoadNetworkIR | None = None,
) -> bool:
    if carriageway_index is not None:
        cell_size = carriageway_index.cell_size_m
        gx0 = math.floor(x / cell_size)
        gy0 = math.floor(y / cell_size)
        span = 1 if min_dist_from_edge_m > 2.5 else 0
        for dx_cell in range(-span, span + 1):
            for dy_cell in range(-span, span + 1):
                for si in carriageway_index.grid.get((gx0 + dx_cell, gy0 + dy_cell), ()):
                    seg = carriageway_index.segments[si]
                    dx, dy = seg.bx - seg.ax, seg.by - seg.ay
                    l2 = dx * dx + dy * dy
                    t = max(0.0, min(1.0, ((x - seg.ax) * dx + (y - seg.ay) * dy) / l2)) if l2 > 0.0 else 0.0
                    d = math.hypot(seg.ax + t * dx - x, seg.ay + t * dy - y)
                    if d < seg.half_width + min_dist_from_edge_m:
                        return False
    if network_ir is not None:
        for seg_ir in network_ir.segments_near(x, y, radius_m=max(12.0, min_dist_from_edge_m + 6.0)):
            if not seg_ir.drivable or seg_ir.tunnel or seg_ir.points_xy.shape[0] < 2:
                continue
            pts = seg_ir.points_xy
            for i in range(pts.shape[0] - 1):
                ax, ay = float(pts[i, 0]), float(pts[i, 1])
                bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
                dx, dy = bx - ax, by - ay
                l2 = dx * dx + dy * dy
                t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2)) if l2 > 0.0 else 0.0
                d = math.hypot(ax + t * dx - x, ay + t * dy - y)
                if d < seg_ir.half_width_m + min_dist_from_edge_m:
                    return False
    return True


def _sample_z(x: float, y: float, build: object | None, fallback: float = 0.0) -> float:
    if build is None or not hasattr(build, "elevations"):
        return fallback
    val = float(sample_points_z(np.array([[x, y]], dtype=np.float64), build)[0])
    return val if math.isfinite(val) else fallback


def _in_terrain_bounds(x: float, y: float, build: object | None) -> bool:
    if build is None or not hasattr(build, "elevations"):
        return True
    elev = build.elevations  # type: ignore[attr-defined]
    ox = float(build.origin_x)  # type: ignore[attr-defined]
    oy = float(build.origin_y)  # type: ignore[attr-defined]
    cs = float(build.cell_size_m)  # type: ignore[attr-defined]
    rows, cols = elev.shape
    return (ox + 1.0) <= x <= (ox + (cols - 1) * cs - 1.0) and (oy + 1.0) <= y <= (oy + (rows - 1) * cs - 1.0)


def place_gost_signage_for_network(
    tree: Any,
    network_ir: RoadNetworkIR,
    build: object | None = None,
    *,
    level_dir: Path | None = None,
    osm_data: OsmData | None = None,
    projection: RegionProjection | None = None,
    group_path: Sequence[str] = ("level_objects", "road_props"),
    carriageway_index: CarriagewayIndex | None = None,
    reservation_index: SpatialReservationIndex | None = None,
    chunk_size_m: float = DEFAULT_SIGNAGE_CHUNK_SIZE_M,
    batch_chunks: bool | None = None,
    enable_overhead_gantries: bool | None = None,
    existing_pole_positions: Sequence[tuple[float, float]] | None = None,
    config: Any = None,
) -> tuple[list[PlacedSign], dict[str, Any]]:
    """Plan, bake atlases/DAEs, reserve footprints, and emit ``TSStatic`` signs & overhead gantries.

    When ``level_dir`` is provided and ``batch_chunks`` is enabled (default),
    signs and overhead gantries are batched into ``chunk_size_m`` (750 m) multi-material ``.dae``
    chunks under ``/levels/<id>/art/shapes/signage/`` sharing the P4 & P5
    atlas materials. Pass ``batch_chunks=False`` to emit one ``TSStatic`` per sign/gantry.
    """
    res_idx = reservation_index if reservation_index is not None else network_ir.urban.reservation_index
    parent_name = group_path[-1] if group_path else "road_props"
    level_id = getattr(tree, "level_id", "level")
    use_chunking = bool(
        level_dir is not None
        and chunk_size_m > 0.0
        and (True if batch_chunks is None else bool(batch_chunks))
    )
    if enable_overhead_gantries is None:
        roads_cfg = getattr(config, "roads", config) if config is not None else None
        eff_gantries = bool(getattr(roads_cfg, "overhead_gantries", True))
    else:
        eff_gantries = bool(enable_overhead_gantries)

    plans = plan_gost_signage(network_ir, osm_data=osm_data, projection=projection)
    gantry_plans = plan_overhead_gantries(network_ir, enable_overhead_gantries=eff_gantries)

    p4_templates: dict[str, Path] = {}
    p5_daes: dict[str, Path] = {}
    p5_boards = [p.board for p in plans if p.board is not None]
    for gp in gantry_plans:
        for m in gp.mounts:
            if m.board is not None:
                p5_boards.append(m.board)
    if level_dir is not None:
        p4_templates, _ = emit_p4_sign_assets(level_dir, level_id, write_templates=not use_chunking)
        if p5_boards:
            packed, p5_daes = emit_p5_cyrillic_atlases(p5_boards, level_dir, level_id, write_daes=not use_chunking)
        else:
            packed = PackedCyrillicAtlasResult()
    else:
        packed = pack_cyrillic_boards(p5_boards) if p5_boards else PackedCyrillicAtlasResult()

    placed: list[PlacedSign] = []
    # Dedupe same GOST code within category radius (e.g. avoid repeated speed signs too close)
    cat_dedupe_dist = {
        "speed": 45.0,
        "priority": 14.0,
        "crosswalk": 16.0,
        "bus_stop": 20.0,
        "warning": 45.0,
        "prohibition": 45.0,
        "directional": 28.0,
        "settlement": 30.0,
        "km": 200.0,
        "rail": 15.0,
        "special": 18.0,
        "mandatory": 12.0,
        "chevron": 10.0,
        "delineator": 18.0,
        "reflector": 8.0,
    }
    placed_by_cat_code: dict[tuple[str, str], list[tuple[float, float]]] = {}
    placed_footprints: list[tuple[float, float, float, float, float]] = []
    chunk_items: dict[tuple[int, int], list[dict[str, Any]]] = {}
    p4_steel_uv = _cell_uv_rect(*_GALV_CELL)

    for p in plans:
        tx, ty = p.travel_xy
        # Right-hand outward normal
        ox, oy = ty, -tx
        # Try nominal position, then longitudinal shifts along verge so signs never occlude each other
        candidates = [
            (p.xy[0], p.xy[1]),
            (p.xy[0] - tx * 4.5, p.xy[1] - ty * 4.5),
            (p.xy[0] + tx * 4.5, p.xy[1] + ty * 4.5),
            (p.xy[0] - tx * 8.5, p.xy[1] - ty * 8.5),
            (p.xy[0] + tx * 8.5, p.xy[1] + ty * 8.5),
            (p.xy[0] + ox * 0.45, p.xy[1] + oy * 0.45),
        ]
        # Compact single-post urban signs (never wide/double-post boards) can fall back to narrow curb verge
        # if the outer verge behind the sidewalk is blocked by a building.
        if p.has_sidewalk and p.plate_half_width_m < 0.62 and p.anchor_xy is not None:
            curb_off = p.half_width_m + max(0.55 + p.plate_half_width_m, 0.90)
            sign_dir = -1.0 if p.side == "left" else 1.0
            cb_x = p.anchor_xy[0] + sign_dir * ty * curb_off
            cb_y = p.anchor_xy[1] - sign_dir * tx * curb_off
            candidates.extend(
                [
                    (cb_x, cb_y),
                    (cb_x - tx * 4.5, cb_y - ty * 4.5),
                    (cb_x + tx * 4.5, cb_y + ty * 4.5),
                ]
            )

        dedupe_r = cat_dedupe_dist.get(p.category, 20.0)
        prev_pts = placed_by_cat_code.get((p.category, p.gost_code), ())
        if any((cx - p.xy[0]) ** 2 + (cy - p.xy[1]) ** 2 < dedupe_r * dedupe_r for cx, cy in prev_pts):
            continue

        chosen_xy: tuple[float, float] | None = None
        for cx, cy in candidates:
            if not _in_terrain_bounds(cx, cy, build):
                continue
            if not _carriageway_clear(cx, cy, carriageway_index, min_dist_from_edge_m=0.50, network_ir=network_ir):
                continue
            # Prevent same-pole / line-of-sight occlusion with already placed signs
            occluded = False
            for ex, ey, etx, ety, ehw in placed_footprints:
                d_sq = (cx - ex) ** 2 + (cy - ey) ** 2
                if d_sq < 2.5 * 2.5:
                    occluded = True
                    break
                if (tx * etx + ty * ety) > 0.65:
                    min_sep = max(5.5, p.plate_half_width_m + ehw + 3.5)
                    if d_sq < min_sep * min_sep:
                        occluded = True
                        break
            if occluded:
                continue
            # Also check SpatialReservationIndex against all blocked kinds using pole footprint
            if res_idx.try_reserve_prop(
                f"sign_{p.sign_id}",
                ReservationKind.SIGN.value,
                cx,
                cy,
                radius_m=0.35,
                min_clearance_m=0.50,
                blocked_kinds=_BLOCKED_SIGN_KINDS,
                owner_id=p.segment_id,
            ):
                chosen_xy = (cx, cy)
                break

        if chosen_xy is None:
            continue

        cx, cy = chosen_xy
        on_sidewalk_band = False
        if p.has_sidewalk and p.anchor_xy is not None:
            d_from_center = abs((cx - p.anchor_xy[0]) * ty - (cy - p.anchor_xy[1]) * tx)
            if (p.half_width_m + _SIDEWALK_BAND_INNER_M) <= d_from_center <= (p.half_width_m + _SIDEWALK_BAND_OUTER_M):
                on_sidewalk_band = True
        gz = _sample_z(cx, cy, build) + (_SIDEWALK_SURFACE_OFFSET_M if on_sidewalk_band else 0.0) - 0.04
        yaw = _sign_yaw_for_travel(tx, ty)

        if use_chunking:
            cell_key = (math.floor(cx / chunk_size_m), math.floor(cy / chunk_size_m))
            chunk_name = f"sign_chunk_{cell_key[0]}_{cell_key[1]}"
            shape_name = f"/levels/{level_id}/art/shapes/signage/{chunk_name}.dae"
            if p.board is not None:
                slot = packed.slots_by_key.get(p.board.content_key)
                if slot is not None:
                    b = slot.board
                    mount_z = _p5_mount_z(b.gost_code)
                    if p.has_sidewalk and b.gost_code != "6.13":
                        mount_z = max(mount_z, 2.25)
                    chunk_items.setdefault(cell_key, []).append(
                        {
                            "shape": "rect_wide",
                            "width_m": b.width_m,
                            "height_m": b.height_m,
                            "mount_z_m": mount_z,
                            "front_uv_rect": slot.uv_rect,
                            "steel_uv_rect": slot.steel_uv_rect,
                            "material_name": slot.material_name,
                            "double_post": b.width_m >= 1.75,
                            "x": cx,
                            "y": cy,
                            "z": gz,
                            "yaw_rad": yaw,
                        }
                    )
            else:
                spec = GOST_SIGN_CATALOG.get(p.gost_code)
                if spec is not None:
                    mount_z = _p4_mount_z(spec.code)
                    if p.has_sidewalk and spec.code not in {"4.2.1", "4.2.2"}:
                        mount_z = max(mount_z, 2.25)
                    chunk_items.setdefault(cell_key, []).append(
                        {
                            "shape": spec.shape,
                            "width_m": spec.width_m,
                            "height_m": spec.height_m,
                            "mount_z_m": mount_z,
                            "front_uv_rect": spec.uv_rect,
                            "steel_uv_rect": p4_steel_uv,
                            "material_name": GOST_P4_MATERIAL,
                            "double_post": spec.width_m >= 1.25,
                            "x": cx,
                            "y": cy,
                            "z": gz,
                            "yaw_rad": yaw,
                        }
                    )
        else:
            if p.board is not None:
                ckey = p.board.content_key
                if ckey in p5_daes:
                    shape_name = f"/levels/{level_id}/art/shapes/signage/{p5_daes[ckey].name}"
                else:
                    shape_name = f"/levels/{level_id}/art/shapes/signage/p5_{p.board.gost_code.replace('.', '_')}_{ckey}.dae"
            else:
                spec = GOST_SIGN_CATALOG.get(p.gost_code)
                slug = spec.slug if spec is not None else p.gost_code.replace(".", "_")
                if p.gost_code in p4_templates:
                    shape_name = f"/levels/{level_id}/art/shapes/signage/{p4_templates[p.gost_code].name}"
                else:
                    shape_name = f"/levels/{level_id}/art/shapes/signage/sign_{slug}.dae"

            obj = {
                "name": f"gost_{p.sign_id}",
                "class": "TSStatic",
                "persistentId": stable_uuid(level_id, "TSStatic", f"gost_{p.sign_id}"),
                "__parent": parent_name,
                "position": [round(cx, 4), round(cy, 4), round(gz, 4)],
                "rotationMatrix": _yaw_to_rot_matrix(yaw),
                "shapeName": shape_name,
                "scale": [1.0, 1.0, 1.0],
                "collisionType": "Collision Mesh",
                "decalType": "None",
                "meshCulling": True,
                "useInstanceRenderData": True,
            }
            tree.add_object(group_path, obj)

        placed_by_cat_code.setdefault((p.category, p.gost_code), []).append((cx, cy))
        placed_footprints.append((cx, cy, tx, ty, p.plate_half_width_m))
        placed.append(
            PlacedSign(
                sign_id=p.sign_id,
                gost_code=p.gost_code,
                category=p.category,
                segment_id=p.segment_id,
                x=round(cx, 4),
                y=round(cy, 4),
                z=round(gz, 4),
                yaw_rad=round(yaw, 6),
                shape_name=shape_name,
                label_text=p.label_text,
                destinations=p.destinations,
                confidence=p.confidence,
            )
        )

    # Place overhead gantries (Г-cantilevers, П-portals & urban wire spans) checking clearance >= 5.2 m
    placed_gantries: list[PlacedOverheadGantry] = []
    placed_gantry_xy: list[tuple[float, float]] = []
    ext_poles = list(existing_pole_positions or ())

    def _find_reusable_pole_local(
        ax_w: float,
        ay_w: float,
        tx_w: float,
        ty_w: float,
        nom_lx: float,
        max_dist_m: float = 4.5,
    ) -> tuple[float, float] | None:
        if not ext_poles:
            return None
        rx_w, ry_w = ty_w, -tx_w
        nom_wx = ax_w + rx_w * nom_lx
        nom_wy = ay_w + ry_w * nom_lx
        best_d2 = max_dist_m * max_dist_m
        best_local: tuple[float, float] | None = None
        for ex, ey in ext_poles:
            d2 = (ex - nom_wx) ** 2 + (ey - nom_wy) ** 2
            if d2 <= best_d2:
                dlx = (ex - ax_w) * rx_w + (ey - ay_w) * ry_w
                dly = (ex - ax_w) * tx_w + (ey - ay_w) * ty_w
                # Keep pole on same side of carriageway and reasonably aligned with the span
                if (dlx * nom_lx > 0.0) and abs(dlx - nom_lx) <= 3.0 and abs(dly) <= 3.5:
                    best_d2 = d2
                    best_local = (round(dlx, 3), round(dly, 3))
        return best_local

    for gp in gantry_plans:
        ax, ay = gp.anchor_xy
        if not _in_terrain_bounds(ax, ay, build):
            continue
        if any((ax - gx) ** 2 + (ay - gy) ** 2 < 18.0 * 18.0 for gx, gy in placed_gantry_xy):
            continue
        tx_g, ty_g = gp.travel_xy
        rx_g, ry_g = ty_g, -tx_g
        reuse_l = False
        reuse_r = False
        lp_local: tuple[float, float] | None = None
        rp_local: tuple[float, float] | None = None
        if gp.kind == "wire_span" and ext_poles:
            lp_cand = _find_reusable_pole_local(ax, ay, tx_g, ty_g, gp.left_column_local_x)
            if lp_cand is not None:
                reuse_l = True
                lp_local = lp_cand
            rp_cand = _find_reusable_pole_local(ax, ay, tx_g, ty_g, gp.right_column_local_x)
            if rp_cand is not None:
                reuse_r = True
                rp_local = rp_cand

        # Check clearance & reserve only newly created support columns
        col_pts_new: list[tuple[float, float]] = []
        if not reuse_r:
            col_pts_new.append((ax + rx_g * gp.right_column_local_x, ay + ry_g * gp.right_column_local_x))
        if gp.kind in {"p_portal", "wire_span"} and not reuse_l:
            col_pts_new.append((ax + rx_g * gp.left_column_local_x, ay + ry_g * gp.left_column_local_x))
        col_pts = col_pts_new if col_pts_new else gp.column_world_xy()

        if any(not _in_terrain_bounds(cx_c, cy_c, build) for cx_c, cy_c in col_pts_new):
            continue
        if any(not _carriageway_clear(cx_c, cy_c, carriageway_index, min_dist_from_edge_m=0.65, network_ir=network_ir) for cx_c, cy_c in col_pts_new):
            continue
        col_blocked = (
            ReservationKind.CARRIAGEWAY.value,
            ReservationKind.BRIDGE.value,
            ReservationKind.BUILDING.value,
            ReservationKind.CROSSWALK.value,
            ReservationKind.ISLAND.value,
            ReservationKind.RAIL_CROSSING.value,
            ReservationKind.GANTRY.value,
        )
        if not all(
            res_idx.is_clear(cx_c, cy_c, 0.70, kinds=col_blocked)
            for cx_c, cy_c in col_pts_new
        ):
            continue
        for c_i, (cx_c, cy_c) in enumerate(col_pts_new):
            res_idx.reserve_circle(f"gantry_{gp.gantry_id}_c{c_i}", ReservationKind.GANTRY.value, cx_c, cy_c, 0.45, owner_id=gp.segment_id)

        # Compute max road Z beneath the gantry so vertical clearance stays strictly >= OVERHEAD_MIN_CLEARANCE_M
        road_samples = [
            (ax, ay),
            (ax + rx_g * gp.road_half_width_m * 0.85, ay + ry_g * gp.road_half_width_m * 0.85),
            (ax - rx_g * gp.road_half_width_m * 0.85, ay - ry_g * gp.road_half_width_m * 0.85),
        ]
        max_road_z = max(_sample_z(sx_r, sy_r, build) for sx_r, sy_r in road_samples)
        col_min_z = min(_sample_z(cx_c, cy_c, build) for cx_c, cy_c in col_pts)
        # Anchor gantry at col_min_z and raise clearance if road crown sits higher than column base
        crown_delta = max(0.0, max_road_z - col_min_z)
        eff_plan = OverheadGantryPlan(
            gantry_id=gp.gantry_id,
            kind=gp.kind,
            segment_id=gp.segment_id,
            category=gp.category,
            anchor_xy=gp.anchor_xy,
            travel_xy=gp.travel_xy,
            road_half_width_m=gp.road_half_width_m,
            verge_margin_m=gp.verge_margin_m,
            clearance_z_m=max(gp.clearance_z_m, OVERHEAD_MIN_CLEARANCE_M + 0.15) + crown_delta,
            mounts=gp.mounts,
            has_signal=gp.has_signal,
            reuse_left_pole=reuse_l,
            reuse_right_pole=reuse_r,
            left_pole_local_xy=lp_local,
            right_pole_local_xy=rp_local,
        )
        actual_clearance = eff_plan.min_sign_bottom_z_m + col_min_z - max_road_z
        yaw_g = _sign_yaw_for_travel(tx_g, ty_g)

        mounts_uv: list[tuple[str, tuple[float, float, float, float], tuple[float, float, float, float]]] = []
        valid_mounts = True
        for m in eff_plan.mounts:
            if m.board is not None:
                slot = packed.slots_by_key.get(m.board.content_key)
                if slot is None:
                    valid_mounts = False
                    break
                mounts_uv.append((slot.material_name, slot.uv_rect, slot.steel_uv_rect))
            else:
                spec_m = GOST_SIGN_CATALOG.get(m.gost_code)
                if spec_m is None:
                    valid_mounts = False
                    break
                mounts_uv.append((GOST_P4_MATERIAL, spec_m.uv_rect, p4_steel_uv))
        if not valid_mounts or not mounts_uv:
            continue

        if use_chunking:
            cell_key = (math.floor(ax / chunk_size_m), math.floor(ay / chunk_size_m))
            chunk_name = f"sign_chunk_{cell_key[0]}_{cell_key[1]}"
            shape_name = f"/levels/{level_id}/art/shapes/signage/{chunk_name}.dae"
            chunk_items.setdefault(cell_key, []).append(
                {
                    "is_overhead_gantry": True,
                    "gantry_plan": eff_plan,
                    "mounts_uv": mounts_uv,
                    "steel_uv_rect": p4_steel_uv,
                    "x": ax,
                    "y": ay,
                    "z": col_min_z,
                    "yaw_rad": yaw_g,
                }
            )
        else:
            dae_name = f"gantry_{eff_plan.gantry_id}.dae"
            shape_name = f"/levels/{level_id}/art/shapes/signage/{dae_name}"
            if level_dir is not None:
                sign_dir_g = level_dir / "art" / "shapes" / "signage"
                sign_dir_g.mkdir(parents=True, exist_ok=True)
                g_xml = build_overhead_gantry_xml(
                    eff_plan.gantry_id,
                    eff_plan,
                    mounts_uv=mounts_uv,
                    steel_uv_rect=p4_steel_uv,
                )
                (sign_dir_g / dae_name).write_text(g_xml, encoding="utf-8")
            obj_g = {
                "name": f"gost_{eff_plan.gantry_id}",
                "class": "TSStatic",
                "persistentId": stable_uuid(level_id, "TSStatic", f"gost_{eff_plan.gantry_id}"),
                "__parent": parent_name,
                "position": [round(ax, 4), round(ay, 4), round(col_min_z, 4)],
                "rotationMatrix": _yaw_to_rot_matrix(yaw_g),
                "shapeName": shape_name,
                "scale": [1.0, 1.0, 1.0],
                "collisionType": "Collision Mesh",
                "decalType": "None",
                "meshCulling": True,
            }
            tree.add_object(group_path, obj_g)

        placed_gantry_xy.append((ax, ay))
        placed_gantries.append(
            PlacedOverheadGantry(
                gantry_id=eff_plan.gantry_id,
                kind=eff_plan.kind,
                category=eff_plan.category,
                segment_id=eff_plan.segment_id,
                x=round(ax, 4),
                y=round(ay, 4),
                z=round(col_min_z, 4),
                yaw_rad=round(yaw_g, 6),
                clearance_m=round(actual_clearance, 3),
                shape_name=shape_name,
                mount_codes=tuple(m.gost_code for m in eff_plan.mounts),
            )
        )

    sign_chunks = 0
    if use_chunking and level_dir is not None and chunk_items:
        sign_dir = level_dir / "art" / "shapes" / "signage"
        sign_dir.mkdir(parents=True, exist_ok=True)
        for (ix, iy), items in sorted(chunk_items.items()):
            chunk_name = f"sign_chunk_{ix}_{iy}"
            chunk_cx = (ix + 0.5) * chunk_size_m
            chunk_cy = (iy + 0.5) * chunk_size_m
            chunk_cz = round(min(float(it["z"]) for it in items), 3)
            xml = build_sign_chunk_xml(
                chunk_name,
                items,
                chunk_origin=(chunk_cx, chunk_cy, chunk_cz),
            )
            (sign_dir / f"{chunk_name}.dae").write_text(xml, encoding="utf-8")
            obj = {
                "name": f"gost_{chunk_name}",
                "class": "TSStatic",
                "persistentId": stable_uuid(level_id, "TSStatic", f"gost_{chunk_name}"),
                "__parent": parent_name,
                "position": [round(chunk_cx, 4), round(chunk_cy, 4), round(chunk_cz, 4)],
                "rotationMatrix": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                "shapeName": f"/levels/{level_id}/art/shapes/signage/{chunk_name}.dae",
                "scale": [1.0, 1.0, 1.0],
                "collisionType": "Collision Mesh",
                "decalType": "None",
                "meshCulling": True,
            }
            tree.add_object(group_path, obj)
            sign_chunks += 1

    poi_meta = extract_signage_poi_metadata(network_ir, placed)
    if level_dir is not None:
        meta_path = level_dir / "art" / "shapes" / "signage" / "signage_poi_metadata.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(poi_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return placed, {
        "signs": len(placed),
        "sign_chunks": sign_chunks,
        "overhead_gantries": len(placed_gantries),
        "placed_gantries": placed_gantries,
        "chunked": use_chunking,
        "p5_atlas_pages": len(packed.pages),
        "p5_materials": list(packed.material_names),
        "poi_metadata": poi_meta,
    }


# --------------------------------------------------------------------------- #
# Phase 5 BigMap / POI / Street Metadata Export
# --------------------------------------------------------------------------- #


def extract_signage_poi_metadata(
    network_ir: RoadNetworkIR,
    placed_signs: Sequence[PlacedSign] = (),
) -> dict[str, Any]:
    """Extract deterministic POI, street, settlement, and signage metadata for BigMap."""
    settlements_out = [
        {
            "settlement_id": s.settlement_id,
            "name": s.name,
            "place_kind": s.place_kind,
            "centroid_xy": [round(_settlement_centroid(s)[0], 2), round(_settlement_centroid(s)[1], 2)],
            "speed_limit_kph": s.speed_limit_kph,
            "is_white_sign": s.is_white_sign,
        }
        for s in network_ir.settlements
        if s.name.strip()
    ]

    streets_seen: dict[tuple[str, str], dict[str, Any]] = {}
    for seg in network_ir.segments:
        if not seg.drivable or (not seg.street_name and not seg.road_ref):
            continue
        key = (seg.street_name, seg.road_ref)
        _, scum = _polyline_cum_len(seg.points_xy)
        mid_xy = _sample_polyline_at(seg.points_xy, scum, float(scum[-1]) * 0.5)[:2]
        mxy = [round(mid_xy[0], 2), round(mid_xy[1], 2)]
        entry = streets_seen.get(key)
        if entry is None:
            streets_seen[key] = {
                "street_name": seg.street_name,
                "road_ref": seg.road_ref,
                "role": seg.role,
                "midpoint_xy": mxy,
                "total_length_m": round(seg.length_m, 2),
                "in_settlement": seg.in_settlement,
                "settlement_name": seg.settlement_name,
            }
        else:
            entry["total_length_m"] = round(entry["total_length_m"] + seg.length_m, 2)

    bus_stops_out = [
        {
            "stop_id": bs.stop_id,
            "name": bs.name,
            "xy": [round(bs.xy[0], 2), round(bs.xy[1], 2)],
            "segment_id": bs.segment_id,
        }
        for bs in network_ir.bus_stops
    ]

    sign_pois = [
        {
            "sign_id": ps.sign_id,
            "gost_code": ps.gost_code,
            "category": ps.category,
            "label_text": ps.label_text,
            "destinations": list(ps.destinations),
            "xy": [ps.x, ps.y],
            "yaw_rad": ps.yaw_rad,
            "segment_id": ps.segment_id,
            "confidence": ps.confidence,
        }
        for ps in placed_signs
        if ps.label_text or ps.destinations or ps.category in {"directional", "settlement", "km", "bus_stop"}
    ]

    return {
        "schema_version": 1,
        "settlements": settlements_out,
        "streets": list(streets_seen.values()),
        "bus_stops": bus_stops_out,
        "sign_pois": sign_pois,
    }
