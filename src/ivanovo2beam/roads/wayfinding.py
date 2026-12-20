"""Deterministic Russian GOST wayfinding boards, river plates, and address plaques.

Standalone module (zero modifications to ``signage.py``) generating:
1. Settlement entry/exit boards (``5.23.1``/``5.24.1`` white, ``5.23.2``/``5.24.2`` blue)
   at ``SettlementZoneIR`` polygon boundary crossings.
2. Bridge river name plates (``river``) formatted from OSM waterway names
   (e.g. Uvod, Teza, Volga prefixed with ``r.`` in Cyrillic).
3. Urban street/house address plaques (``6.10.2``) from ``WorldFeatureIR`` records.

All placements are deterministic, right-hand traffic oriented, lane-keepout safe,
and optionally validated against :class:`SpatialReservationIndex`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ivanovo2beam.roads.semantics import (
    ReservationKind,
    RoadNetworkIR,
    RoadSegmentIR,
    SettlementZoneIR,
    SpatialReservationIndex,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ivanovo2beam.gis.projection import RegionProjection
    from ivanovo2beam.osm.types import OsmData
    from ivanovo2beam.roads.signage import CyrillicBoardSpec
    from ivanovo2beam.world_ir import WorldFeatureIR

__all__ = [
    "DEFAULT_MIN_KEEPOUT_M",
    "DEFAULT_RESERVATION_RADIUS_M",
    "DEFAULT_RIVER_APPROACH_OFFSET_M",
    "DEFAULT_SHOULDER_OFFSET_M",
    "WayfindingBoard",
    "WayfindingPlan",
    "export_wayfinding_metadata",
    "format_address_plaque_lines",
    "format_river_label",
    "plan_address_plaques",
    "plan_bridge_river_plates",
    "plan_settlement_boards",
    "plan_wayfinding_boards",
]

DEFAULT_SHOULDER_OFFSET_M = 2.0
DEFAULT_MIN_KEEPOUT_M = 1.25
DEFAULT_RESERVATION_RADIUS_M = 0.45
DEFAULT_RIVER_APPROACH_OFFSET_M = 6.0

_BLOCKED_KINDS: tuple[str, ...] = (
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

_RIVER_PREFIXES = ("р.", "река", "руч.", "ручей", "канал", "оз.", "озеро", "вдхр.")


def _board_content_key(
    gost_code: str,
    lines: tuple[str, ...],
    *,
    is_blue: bool,
    has_end_slash: bool,
) -> str:
    raw = json.dumps(
        {
            "gost": gost_code,
            "lines": list(lines),
            "blue": is_blue,
            "slash": has_end_slash,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True, slots=True)
class WayfindingBoard:
    """Placed GOST wayfinding board descriptor with exportable Cyrillic metadata."""

    board_id: str
    gost_code: str  # "5.23.1", "5.24.1", "5.23.2", "5.24.2", "river", "6.10.2"
    category: str  # "settlement_entry", "settlement_exit", "river_plate", "address_plaque"
    lines: tuple[str, ...]
    x: float
    y: float
    z: float
    yaw_rad: float
    width_m: float
    height_m: float
    mount_height_m: float
    segment_id: str
    is_blue: bool = False
    has_end_slash: bool = False
    px_width: int = 384
    px_height: int = 128
    lane_clearance_m: float = 0.0
    source_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_key(self) -> str:
        return _board_content_key(
            self.gost_code,
            self.lines,
            is_blue=self.is_blue,
            has_end_slash=self.has_end_slash,
        )

    def board_descriptor(self) -> dict[str, Any]:
        """Return a JSON-serializable descriptor compatible with ``CyrillicBoardSpec``."""
        return {
            "board_id": self.board_id,
            "gost_code": self.gost_code,
            "lines": list(self.lines),
            "width_m": round(self.width_m, 3),
            "height_m": round(self.height_m, 3),
            "is_blue": bool(self.is_blue),
            "has_end_slash": bool(self.has_end_slash),
            "px_width": int(self.px_width),
            "px_height": int(self.px_height),
            "content_key": self.content_key,
        }

    def to_cyrillic_board_spec(self) -> CyrillicBoardSpec:
        """Convert to :class:`ivanovo2beam.roads.signage.CyrillicBoardSpec` lazily."""
        from ivanovo2beam.roads.signage import CyrillicBoardSpec

        return CyrillicBoardSpec(
            board_id=self.board_id,
            gost_code=self.gost_code,
            lines=self.lines,
            width_m=self.width_m,
            height_m=self.height_m,
            is_blue=self.is_blue,
            has_end_slash=self.has_end_slash,
            px_width=self.px_width,
            px_height=self.px_height,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize full placement and board metadata."""
        return {
            "board_id": self.board_id,
            "gost_code": self.gost_code,
            "category": self.category,
            "lines": list(self.lines),
            "position": [round(self.x, 3), round(self.y, 3), round(self.z, 3)],
            "yaw_rad": round(self.yaw_rad, 6),
            "width_m": round(self.width_m, 3),
            "height_m": round(self.height_m, 3),
            "mount_height_m": round(self.mount_height_m, 3),
            "segment_id": self.segment_id,
            "is_blue": bool(self.is_blue),
            "has_end_slash": bool(self.has_end_slash),
            "lane_clearance_m": round(self.lane_clearance_m, 3),
            "source_id": self.source_id,
            "descriptor": self.board_descriptor(),
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class WayfindingPlan:
    """Aggregated deterministic wayfinding placement result."""

    settlement_boards: list[WayfindingBoard] = field(default_factory=list)
    river_plates: list[WayfindingBoard] = field(default_factory=list)
    address_plaques: list[WayfindingBoard] = field(default_factory=list)

    @property
    def all_boards(self) -> list[WayfindingBoard]:
        return [*self.settlement_boards, *self.river_plates, *self.address_plaques]

    @property
    def counts(self) -> dict[str, int]:
        return {
            "total": len(self.all_boards),
            "settlement_boards": len(self.settlement_boards),
            "settlement_entry": sum(1 for b in self.settlement_boards if b.category == "settlement_entry"),
            "settlement_exit": sum(1 for b in self.settlement_boards if b.category == "settlement_exit"),
            "river_plates": len(self.river_plates),
            "address_plaques": len(self.address_plaques),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "counts": self.counts,
            "settlement_boards": [b.to_dict() for b in self.settlement_boards],
            "river_plates": [b.to_dict() for b in self.river_plates],
            "address_plaques": [b.to_dict() for b in self.address_plaques],
        }

    def export_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return out_path


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #


def format_river_label(name: str) -> str:
    """Format an OSM waterway name as a concise Russian bridge plate label."""
    cleaned = " ".join(str(name or "").strip().split())
    if not cleaned:
        return ""
    low = cleaned.lower()
    if low.startswith(_RIVER_PREFIXES):
        return cleaned
    return f"р. {cleaned}"


def format_address_plaque_lines(
    address: Mapping[str, str],
    fallback_name: str = "",
) -> tuple[str, ...]:
    """Build crisp GOST ``6.10.2`` plaque lines from a structured OSM address mapping."""
    street = (address.get("street") or address.get("addr:street") or "").strip()
    house = (address.get("housenumber") or address.get("addr:housenumber") or "").strip()
    label = (address.get("label") or "").strip()

    if street and house:
        return (street, f"д. {house}" if not house.lower().startswith(("д.", "дом")) else house)
    if street:
        return (street,)
    if label:
        parts = [p.strip() for p in label.split(",") if p.strip()]
        if len(parts) >= 2:
            return (parts[0], parts[1])
        return (label,)
    fb = fallback_name.strip()
    if fb:
        return (fb,)
    return ()


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #


def _polyline_cum_len(pts_xy: np.ndarray) -> np.ndarray:
    if pts_xy.shape[0] < 2:
        return np.zeros(pts_xy.shape[0], dtype=np.float64)
    diffs = np.diff(pts_xy[:, :2], axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    return np.concatenate(([0.0], np.cumsum(seg_lens)))


def _sample_at(pts_xy: np.ndarray, pts_z: np.ndarray | None, cum: np.ndarray, s_m: float) -> tuple[float, float, float, float, float]:
    """Return ``(x, y, z, tx, ty)`` sampled at arc-length ``s_m``."""
    n = pts_xy.shape[0]
    zs = pts_z if pts_z is not None and len(pts_z) == n else None
    if n == 0:
        return (0.0, 0.0, 0.0, 1.0, 0.0)
    if n == 1:
        z0 = float(zs[0]) if zs is not None else 0.0
        return (float(pts_xy[0, 0]), float(pts_xy[0, 1]), z0, 1.0, 0.0)

    total = float(cum[-1])
    s = max(0.0, min(total, float(s_m)))
    idx = int(np.searchsorted(cum, s, side="right")) - 1
    idx = max(0, min(n - 2, idx))
    s0, s1 = float(cum[idx]), float(cum[idx + 1])
    ds = s1 - s0
    t = (s - s0) / ds if ds > 1e-9 else 0.0
    x0, y0 = float(pts_xy[idx, 0]), float(pts_xy[idx, 1])
    x1, y1 = float(pts_xy[idx + 1, 0]), float(pts_xy[idx + 1, 1])
    z0 = float(zs[idx]) if zs is not None else 0.0
    z1 = float(zs[idx + 1]) if zs is not None else 0.0
    dx, dy = x1 - x0, y1 - y0
    dlen = math.hypot(dx, dy)
    tx, ty = (dx / dlen, dy / dlen) if dlen > 1e-9 else (1.0, 0.0)
    return (x0 + dx * t, y0 + dy * t, z0 + (z1 - z0) * t, tx, ty)


def _point_in_polygon(x: float, y: float, poly: Sequence[tuple[float, float]]) -> bool:
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _point_in_settlement(x: float, y: float, zone: SettlementZoneIR) -> bool:
    min_x, min_y, max_x, max_y = zone.bounds
    if not (min_x <= x <= max_x and min_y <= y <= max_y):
        return False
    return _point_in_polygon(x, y, zone.polygon_xy)


def _place_clear_offset(
    x: float,
    y: float,
    tx: float,
    ty: float,
    *,
    half_width_m: float,
    shoulder_offset_m: float,
    min_keepout_m: float,
    reservations: SpatialReservationIndex | None,
    reservation_id: str,
    radius_m: float = DEFAULT_RESERVATION_RADIUS_M,
) -> tuple[float, float, float] | None:
    """Place a board on the right side of ``(tx, ty)`` safely clear of the carriageway."""
    # Right-hand normal of travel vector (tx, ty) in ENU XY plane
    rx, ry = ty, -tx
    base_off = max(half_width_m + min_keepout_m, half_width_m + shoulder_offset_m)
    candidate_offsets = (base_off, base_off + 0.8, base_off + 1.8, base_off + 3.0)

    for off in candidate_offsets:
        cx = x + rx * off
        cy = y + ry * off
        if reservations is None:
            return (cx, cy, off - half_width_m)
        if reservations.is_clear(cx, cy, radius_m, kinds=_BLOCKED_KINDS):
            reservations.reserve_circle(
                reservation_id,
                ReservationKind.SIGN.value,
                cx,
                cy,
                radius_m,
                owner_id=reservation_id,
            )
            return (cx, cy, off - half_width_m)
    return None


def _nearest_segment_projection(
    x: float,
    y: float,
    segments: Sequence[RoadSegmentIR],
    *,
    max_dist_m: float = 40.0,
) -> tuple[RoadSegmentIR, float, float, float, float, float] | None:
    """Return ``(seg, proj_x, proj_y, tx, ty, dist)`` for nearest drivable segment."""
    best: tuple[RoadSegmentIR, float, float, float, float, float] | None = None
    best_d = max_dist_m
    for seg in segments:
        if not seg.drivable or seg.points_xy.shape[0] < 2:
            continue
        pts = seg.points_xy
        for i in range(pts.shape[0] - 1):
            ax, ay = float(pts[i, 0]), float(pts[i, 1])
            bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 < 1e-9:
                continue
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
            px, py = ax + t * dx, ay + t * dy
            d = math.hypot(x - px, y - py)
            if d < best_d:
                dlen = math.sqrt(l2)
                best_d = d
                best = (seg, px, py, dx / dlen, dy / dlen, d)
    return best


def _board_size_for_text(lines: Sequence[str], *, min_w: float, max_w: float, char_w: float, height_m: float) -> tuple[float, float, int, int]:
    max_chars = max((len(line) for line in lines), default=4)
    w = max(min_w, min(max_w, 0.45 + max_chars * char_w))
    h = height_m * (1.0 if len(lines) <= 1 else 1.45)
    px_w = max(256, min(1024, int(round(w * 160 / 32) * 32)))
    px_h = max(96, min(384, int(round(h * 160 / 16) * 16)))
    return (w, h, px_w, px_h)


# --------------------------------------------------------------------------- #
# Planners
# --------------------------------------------------------------------------- #


def plan_settlement_boards(
    network_ir: RoadNetworkIR,
    *,
    reservations: SpatialReservationIndex | None = None,
    shoulder_offset_m: float = DEFAULT_SHOULDER_OFFSET_M,
    min_keepout_m: float = DEFAULT_MIN_KEEPOUT_M,
    sample_step_m: float = 10.0,
) -> list[WayfindingBoard]:
    """Plan GOST ``5.23.1``/``5.24.1`` (or ``5.23.2``/``5.24.2``) settlement boards."""
    zones = [z for z in network_ir.settlements if z.name.strip() and len(z.polygon_xy) >= 3]
    if not zones:
        return []

    boards: list[WayfindingBoard] = []
    seen_keys: set[tuple[str, str, str, int]] = set()
    step = max(2.0, float(sample_step_m))

    for seg in sorted(network_ir.segments, key=lambda s: s.segment_id):
        if not seg.drivable or seg.bridge or seg.tunnel or seg.points_xy.shape[0] < 2:
            continue
        if seg.highway in {"service", "track", "footway", "path"}:
            continue
        cum = _polyline_cum_len(seg.points_xy)
        total_len = float(cum[-1])
        if total_len < 6.0:
            continue
        half_w = max(2.0, float(seg.width_m) * 0.5)
        n_steps = max(2, math.ceil(total_len / step))
        s_values = [total_len * i / n_steps for i in range(n_steps + 1)]

        for zone in sorted(zones, key=lambda z: z.settlement_id):
            prev_s = s_values[0]
            px, py, _, _, _ = _sample_at(seg.points_xy, seg.points_z, cum, prev_s)
            prev_in = _point_in_settlement(px, py, zone)
            for cur_s in s_values[1:]:
                cx, cy, _, _, _ = _sample_at(seg.points_xy, seg.points_z, cum, cur_s)
                cur_in = _point_in_settlement(cx, cy, zone)
                if cur_in != prev_in:
                    # Binary refine crossing arc-length for crisp deterministic placement
                    lo, hi = prev_s, cur_s
                    for _ in range(6):
                        mid = 0.5 * (lo + hi)
                        mx, my, _, _, _ = _sample_at(seg.points_xy, seg.points_z, cum, mid)
                        if _point_in_settlement(mx, my, zone) == prev_in:
                            lo = mid
                        else:
                            hi = mid
                    cross_s = 0.5 * (lo + hi)
                    bx, by, bz, tx, ty = _sample_at(seg.points_xy, seg.points_z, cum, cross_s)

                    entering_fwd = (not prev_in) and cur_in
                    is_blue = not zone.is_white_sign
                    entry_code = "5.23.2" if is_blue else "5.23.1"
                    exit_code = "5.24.2" if is_blue else "5.24.1"
                    lines = (zone.name.strip().upper(),)
                    bw, bh, px_w, px_h = _board_size_for_text(
                        lines, min_w=1.4, max_w=3.2, char_w=0.14, height_m=0.55
                    )

                    # Emit pair: forward crossing (entry or exit) and opposing direction
                    specs = (
                        (
                            entry_code if entering_fwd else exit_code,
                            "settlement_entry" if entering_fwd else "settlement_exit",
                            tx,
                            ty,
                            not entering_fwd,
                            "fwd",
                        ),
                        (
                            exit_code if entering_fwd else entry_code,
                            "settlement_exit" if entering_fwd else "settlement_entry",
                            -tx,
                            -ty,
                            entering_fwd,
                            "bwd",
                        ),
                    )
                    for code, cat, dtx, dty, end_slash, dtag in specs:
                        if seg.oneway and dtag == "bwd":
                            continue
                        cross_bin = round(cross_s / 5.0)
                        dedupe = (seg.segment_id, zone.settlement_id, dtag, cross_bin)
                        if dedupe in seen_keys:
                            continue
                        seen_keys.add(dedupe)
                        bid = f"wf_set_{zone.settlement_id}_{seg.segment_id}_{cross_bin}_{dtag}"
                        placed = _place_clear_offset(
                            bx,
                            by,
                            dtx,
                            dty,
                            half_width_m=half_w,
                            shoulder_offset_m=shoulder_offset_m,
                            min_keepout_m=min_keepout_m,
                            reservations=reservations,
                            reservation_id=bid,
                        )
                        if placed is None:
                            continue
                        ox, oy, clearance = placed
                        # Board faces oncoming traffic (-dtx, -dty)
                        yaw = math.atan2(-dty, -dtx)
                        boards.append(
                            WayfindingBoard(
                                board_id=bid,
                                gost_code=code,
                                category=cat,
                                lines=lines,
                                x=ox,
                                y=oy,
                                z=bz,
                                yaw_rad=yaw,
                                width_m=bw,
                                height_m=bh,
                                mount_height_m=2.1,
                                segment_id=seg.segment_id,
                                is_blue=is_blue,
                                has_end_slash=end_slash,
                                px_width=px_w,
                                px_height=px_h,
                                lane_clearance_m=clearance,
                                source_id=zone.settlement_id,
                                metadata={
                                    "settlement_name": zone.name,
                                    "place_kind": zone.place_kind,
                                    "speed_limit_kph": zone.speed_limit_kph,
                                },
                            )
                        )
                prev_s = cur_s
                prev_in = cur_in
    return boards


def plan_bridge_river_plates(
    network_ir: RoadNetworkIR,
    *,
    bridge_waterways: Mapping[str, str] | None = None,
    osm_data: OsmData | None = None,
    projection: RegionProjection | None = None,
    reservations: SpatialReservationIndex | None = None,
    approach_offset_m: float = DEFAULT_RIVER_APPROACH_OFFSET_M,
    shoulder_offset_m: float = DEFAULT_SHOULDER_OFFSET_M,
    min_keepout_m: float = DEFAULT_MIN_KEEPOUT_M,
) -> list[WayfindingBoard]:
    """Plan Russian bridge river name plates from OSM waterway names."""
    waterway_map: dict[str, str] = {}
    if bridge_waterways:
        waterway_map.update({str(k): format_river_label(v) for k, v in bridge_waterways.items() if v})
    elif osm_data is not None and projection is not None:
        from ivanovo2beam.roads.signage import extract_waterway_names_for_bridges

        extracted = extract_waterway_names_for_bridges(network_ir, osm_data, projection)
        waterway_map.update({k: format_river_label(v) for k, v in extracted.items() if v})

    if not waterway_map:
        return []

    plates: list[WayfindingBoard] = []
    for seg in sorted(network_ir.segments, key=lambda s: s.segment_id):
        if not seg.bridge or not seg.drivable or seg.points_xy.shape[0] < 2:
            continue
        label = waterway_map.get(seg.segment_id, "").strip()
        if not label:
            continue
        cum = _polyline_cum_len(seg.points_xy)
        total_len = float(cum[-1])
        half_w = max(2.25, float(seg.width_m) * 0.5)
        lines = (label,)
        bw, bh, px_w, px_h = _board_size_for_text(
            lines, min_w=1.2, max_w=2.6, char_w=0.13, height_m=0.45
        )
        start_s = min(total_len * 0.1, max(0.0, approach_offset_m))
        end_s = max(total_len * 0.9, total_len - approach_offset_m)
        approaches = [("fwd", start_s, 1.0)]
        if not seg.oneway:
            approaches.append(("bwd", end_s, -1.0))

        for dtag, s_pos, sign in approaches:
            bx, by, bz, tx, ty = _sample_at(seg.points_xy, seg.points_z, cum, s_pos)
            dtx, dty = tx * sign, ty * sign
            bid = f"wf_river_{seg.segment_id}_{dtag}"
            placed = _place_clear_offset(
                bx,
                by,
                dtx,
                dty,
                half_width_m=half_w,
                shoulder_offset_m=shoulder_offset_m,
                min_keepout_m=min_keepout_m,
                reservations=reservations,
                reservation_id=bid,
            )
            if placed is None:
                continue
            ox, oy, clearance = placed
            yaw = math.atan2(-dty, -dtx)
            plates.append(
                WayfindingBoard(
                    board_id=bid,
                    gost_code="river",
                    category="river_plate",
                    lines=lines,
                    x=ox,
                    y=oy,
                    z=bz,
                    yaw_rad=yaw,
                    width_m=bw,
                    height_m=bh,
                    mount_height_m=1.9,
                    segment_id=seg.segment_id,
                    is_blue=True,
                    has_end_slash=False,
                    px_width=px_w,
                    px_height=px_h,
                    lane_clearance_m=clearance,
                    source_id=seg.segment_id,
                    metadata={"river_name": label, "bridge_length_m": round(total_len, 2)},
                )
            )
    return plates


def plan_address_plaques(
    network_ir: RoadNetworkIR,
    world_features: Iterable[WorldFeatureIR],
    *,
    reservations: SpatialReservationIndex | None = None,
    min_keepout_m: float = DEFAULT_MIN_KEEPOUT_M,
    max_snap_dist_m: float = 45.0,
) -> list[WayfindingBoard]:
    """Plan deterministic GOST ``6.10.2`` street/house address plaques from ``WorldFeatureIR``."""
    drivable_segs = [s for s in network_ir.segments if s.drivable and s.points_xy.shape[0] >= 2]
    plaques: list[WayfindingBoard] = []

    ordered = sorted(world_features, key=lambda f: f.stable_id)
    for feat in ordered:
        lines = format_address_plaque_lines(feat.address, fallback_name="")
        if not lines:
            continue
        fx, fy = float(feat.world_xy[0]), float(feat.world_xy[1])
        fz = float(feat.z)
        proj = _nearest_segment_projection(fx, fy, drivable_segs, max_dist_m=max_snap_dist_m)
        if proj is None:
            continue
        seg, px, py, tx, ty, dist = proj
        half_w = max(2.0, float(seg.width_m) * 0.5)
        min_required = half_w + min_keepout_m

        vx, vy = fx - px, fy - py
        vlen = math.hypot(vx, vy)
        if vlen < 1e-6:
            # Default to right-hand side of road tangent
            vx, vy = ty, -tx
            vlen = 1.0
        nx, ny = vx / vlen, vy / vlen
        final_dist = max(dist, min_required)
        ox = px + nx * final_dist
        oy = py + ny * final_dist
        clearance = final_dist - half_w

        bid = f"wf_addr_{feat.stable_id}"
        if reservations is not None:
            if not reservations.is_clear(ox, oy, 0.3, kinds=_BLOCKED_KINDS):
                continue
            reservations.reserve_circle(bid, ReservationKind.SIGN.value, ox, oy, 0.3, owner_id=bid)

        bw, bh, px_w, px_h = _board_size_for_text(
            lines, min_w=0.65, max_w=1.6, char_w=0.06, height_m=0.28
        )
        # Face back toward the road centerline
        yaw = math.atan2(-ny, -nx)
        plaques.append(
            WayfindingBoard(
                board_id=bid,
                gost_code="6.10.2",
                category="address_plaque",
                lines=lines,
                x=ox,
                y=oy,
                z=fz + 2.4,
                yaw_rad=yaw,
                width_m=bw,
                height_m=bh,
                mount_height_m=2.4,
                segment_id=seg.segment_id,
                is_blue=False,
                has_end_slash=False,
                px_width=px_w,
                px_height=px_h,
                lane_clearance_m=clearance,
                source_id=feat.stable_id,
                metadata={
                    "category": feat.category,
                    "name": feat.name,
                    "address": dict(feat.address),
                    "osm_id": feat.osm_id,
                },
            )
        )
    return plaques


def plan_wayfinding_boards(
    network_ir: RoadNetworkIR,
    *,
    world_features: Iterable[WorldFeatureIR] = (),
    bridge_waterways: Mapping[str, str] | None = None,
    osm_data: OsmData | None = None,
    projection: RegionProjection | None = None,
    reservations: SpatialReservationIndex | None = None,
    shoulder_offset_m: float = DEFAULT_SHOULDER_OFFSET_M,
    min_keepout_m: float = DEFAULT_MIN_KEEPOUT_M,
) -> WayfindingPlan:
    """Plan settlement boards, bridge river plates, and address plaques deterministically."""
    settlement_boards = plan_settlement_boards(
        network_ir,
        reservations=reservations,
        shoulder_offset_m=shoulder_offset_m,
        min_keepout_m=min_keepout_m,
    )
    river_plates = plan_bridge_river_plates(
        network_ir,
        bridge_waterways=bridge_waterways,
        osm_data=osm_data,
        projection=projection,
        reservations=reservations,
        shoulder_offset_m=shoulder_offset_m,
        min_keepout_m=min_keepout_m,
    )
    address_plaques = plan_address_plaques(
        network_ir,
        world_features,
        reservations=reservations,
        min_keepout_m=min_keepout_m,
    )
    return WayfindingPlan(
        settlement_boards=settlement_boards,
        river_plates=river_plates,
        address_plaques=address_plaques,
    )


def export_wayfinding_metadata(path: str | Path, plan: WayfindingPlan) -> Path:
    """Write ``plan`` to UTF-8 JSON at ``path``."""
    return plan.export_json(path)
