"""Spatial Physics LOD catalog, state machine, and manifest exporter.

Implements the opt-in static↔dynamic prop management model for RusNG on
BeamNG.drive 0.41:

- Master switch defaults to ``enabled = False`` with per-category toggles.
- Nine priority roadside prop categories:
  ``delineator``, ``road_sign``, ``trash_bin``, ``dumpster``, ``light_fence``,
  ``barrier``, ``bollard``, ``young_tree``, ``bus_stop_glass``.
- Spatial hash grid for O(1) neighbourhood queries around the camera/player.
- Hysteresis radii (``deactivate_radius_m > activate_radius_m``) to prevent
  boundary thrashing.
- Strict ``max_swaps_per_frame`` and ``max_active_dynamic`` budgets targeting
  zero frame hitches ``> 33 ms``.
- Persistent displaced/damaged state across sleep/unload cycles and automatic
  settling (``velocity < settle_velocity_eps`` for ``settle_time_s``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Iterable, Mapping, Sequence

INTERACTIVE_SCHEMA_VERSION: int = 1

PropMode = Literal["static", "dynamic", "settled"]

#: Priority roadside prop categories supported by the prototype.
PRIORITY_PROP_CATEGORIES: tuple[str, ...] = (
    "delineator",
    "road_sign",
    "trash_bin",
    "dumpster",
    "light_fence",
    "barrier",
    "bollard",
    "young_tree",
    "bus_stop_glass",
)


@dataclass(frozen=True, slots=True)
class PropCategoryConfig:
    """Configuration for a single interactive roadside prop category.

    Attributes:
        category: One of :data:`PRIORITY_PROP_CATEGORIES`.
        enabled: Whether this category participates when master ``enabled`` is True.
        native_jbeam: Verified BeamNG 0.41 stock vehicle/prop archive name if one
            exists (e.g. ``"delineator"``), or ``None`` if a custom/future prop
            asset is required.
        activate_radius_m: Distance from player to promote ``static`` → ``dynamic``.
        deactivate_radius_m: Distance beyond which idle ``dynamic`` props demote
            (must be strictly greater than ``activate_radius_m`` for hysteresis).
        mass_kg: Approximate representative mass for metadata/tuning.
        breakable: Whether the category supports damaged/broken state flags.
        max_active: Optional per-category ceiling on simultaneously active dynamic
            instances (``None`` means limited only by global ``max_active_dynamic``).
    """

    category: str
    enabled: bool = False
    native_jbeam: str | None = None
    activate_radius_m: float = 65.0
    deactivate_radius_m: float = 90.0
    mass_kg: float = 20.0
    breakable: bool = True
    max_active: int | None = None

    def __post_init__(self) -> None:
        if self.category not in PRIORITY_PROP_CATEGORIES:
            raise ValueError(
                f"Unknown prop category {self.category!r}; expected one of "
                f"{PRIORITY_PROP_CATEGORIES}"
            )
        if self.activate_radius_m <= 0.0:
            raise ValueError("activate_radius_m must be > 0")
        if self.deactivate_radius_m <= self.activate_radius_m:
            raise ValueError(
                "deactivate_radius_m must be strictly greater than activate_radius_m "
                f"for hysteresis (got {self.deactivate_radius_m} <= {self.activate_radius_m})"
            )
        if self.mass_kg <= 0.0:
            raise ValueError("mass_kg must be > 0")
        if self.max_active is not None and self.max_active < 0:
            raise ValueError("max_active must be >= 0 or None")

    def to_dict(self) -> dict[str, Any]:
        """Serialise for ``interactive_props.json``."""
        return {
            "category": self.category,
            "enabled": bool(self.enabled),
            "nativeJbeam": self.native_jbeam,
            "activateRadiusM": float(self.activate_radius_m),
            "deactivateRadiusM": float(self.deactivate_radius_m),
            "massKg": float(self.mass_kg),
            "breakable": bool(self.breakable),
            "maxActive": self.max_active,
        }


def build_default_category_configs() -> dict[str, PropCategoryConfig]:
    """Return safe default configs (all disabled) for every priority category.

    Verified native BeamNG 0.41 ``content/vehicles/*.zip`` archives are recorded
    only where they actually exist locally; categories without a dedicated stock
    jbeam prop use ``native_jbeam = None``.
    """
    return {
        "delineator": PropCategoryConfig(
            category="delineator",
            enabled=False,
            native_jbeam="delineator",
            activate_radius_m=80.0,
            deactivate_radius_m=110.0,
            mass_kg=4.5,
            breakable=True,
        ),
        "road_sign": PropCategoryConfig(
            category="road_sign",
            enabled=False,
            native_jbeam="roadsigns",
            activate_radius_m=85.0,
            deactivate_radius_m=115.0,
            mass_kg=22.0,
            breakable=True,
        ),
        "trash_bin": PropCategoryConfig(
            category="trash_bin",
            enabled=False,
            native_jbeam="trashbin",
            activate_radius_m=60.0,
            deactivate_radius_m=85.0,
            mass_kg=18.0,
            breakable=True,
        ),
        "dumpster": PropCategoryConfig(
            category="dumpster",
            enabled=False,
            native_jbeam=None,
            activate_radius_m=65.0,
            deactivate_radius_m=95.0,
            mass_kg=140.0,
            breakable=False,
        ),
        "light_fence": PropCategoryConfig(
            category="light_fence",
            enabled=False,
            native_jbeam="crowdbarrier",
            activate_radius_m=70.0,
            deactivate_radius_m=100.0,
            mass_kg=28.0,
            breakable=True,
        ),
        "barrier": PropCategoryConfig(
            category="barrier",
            enabled=False,
            native_jbeam="barrier",
            activate_radius_m=75.0,
            deactivate_radius_m=105.0,
            mass_kg=180.0,
            breakable=True,
        ),
        "bollard": PropCategoryConfig(
            category="bollard",
            enabled=False,
            native_jbeam="bollard",
            activate_radius_m=60.0,
            deactivate_radius_m=85.0,
            mass_kg=35.0,
            breakable=True,
        ),
        "young_tree": PropCategoryConfig(
            category="young_tree",
            enabled=False,
            native_jbeam=None,
            activate_radius_m=75.0,
            deactivate_radius_m=110.0,
            mass_kg=95.0,
            breakable=True,
        ),
        "bus_stop_glass": PropCategoryConfig(
            category="bus_stop_glass",
            enabled=False,
            native_jbeam=None,
            activate_radius_m=55.0,
            deactivate_radius_m=80.0,
            mass_kg=25.0,
            breakable=True,
        ),
    }


@dataclass(frozen=True, slots=True)
class InteractiveConfig:
    """Top-level opt-in configuration for the Physics LOD prototype.

    Defaults strictly to ``enabled = False`` so existing builds and runtime
    performance are completely unaffected unless explicitly opted in.
    """

    enabled: bool = False
    cell_size_m: float = 64.0
    max_swaps_per_frame: int = 2
    max_active_dynamic: int = 16
    settle_velocity_eps: float = 0.15
    settle_time_s: float = 1.5
    persist_state: bool = True
    categories: dict[str, PropCategoryConfig] = field(
        default_factory=build_default_category_configs
    )

    def __post_init__(self) -> None:
        if self.cell_size_m <= 0.0:
            raise ValueError("cell_size_m must be > 0")
        if self.max_swaps_per_frame < 0:
            raise ValueError("max_swaps_per_frame must be >= 0")
        if self.max_active_dynamic < 0:
            raise ValueError("max_active_dynamic must be >= 0")
        if self.settle_velocity_eps < 0.0:
            raise ValueError("settle_velocity_eps must be >= 0")
        if self.settle_time_s < 0.0:
            raise ValueError("settle_time_s must be >= 0")

    def is_category_active(self, category: str) -> bool:
        """Return True only when master ``enabled`` AND category toggle are True."""
        if not self.enabled:
            return False
        cfg = self.categories.get(category)
        return bool(cfg and cfg.enabled)

    def with_category_toggles(
        self,
        *,
        enabled: bool | None = None,
        toggles: Mapping[str, bool] | None = None,
    ) -> InteractiveConfig:
        """Return a new :class:`InteractiveConfig` with updated toggles."""
        new_cats = dict(self.categories)
        if toggles:
            for name, flag in toggles.items():
                if name not in new_cats:
                    raise ValueError(f"Unknown prop category {name!r}")
                old = new_cats[name]
                new_cats[name] = PropCategoryConfig(
                    category=old.category,
                    enabled=bool(flag),
                    native_jbeam=old.native_jbeam,
                    activate_radius_m=old.activate_radius_m,
                    deactivate_radius_m=old.deactivate_radius_m,
                    mass_kg=old.mass_kg,
                    breakable=old.breakable,
                    max_active=old.max_active,
                )
        return InteractiveConfig(
            enabled=self.enabled if enabled is None else bool(enabled),
            cell_size_m=self.cell_size_m,
            max_swaps_per_frame=self.max_swaps_per_frame,
            max_active_dynamic=self.max_active_dynamic,
            settle_velocity_eps=self.settle_velocity_eps,
            settle_time_s=self.settle_time_s,
            persist_state=self.persist_state,
            categories=new_cats,
        )

    def max_query_radius_m(self) -> float:
        """Return the largest ``deactivate_radius_m`` across active categories."""
        active = [
            c.deactivate_radius_m
            for c in self.categories.values()
            if self.is_category_active(c.category)
        ]
        return max(active, default=0.0)

    def to_dict(self) -> dict[str, Any]:
        """Serialise for ``interactive_props.json``."""
        return {
            "enabled": bool(self.enabled),
            "cellSizeM": float(self.cell_size_m),
            "maxSwapsPerFrame": int(self.max_swaps_per_frame),
            "maxActiveDynamic": int(self.max_active_dynamic),
            "settleVelocityEps": float(self.settle_velocity_eps),
            "settleTimeS": float(self.settle_time_s),
            "persistState": bool(self.persist_state),
            "categories": {
                name: self.categories[name].to_dict()
                for name in PRIORITY_PROP_CATEGORIES
                if name in self.categories
            },
        }


@dataclass(frozen=True, slots=True)
class InteractivePropSpec:
    """Static descriptor for a single roadside prop eligible for Physics LOD."""

    prop_id: str
    category: str
    pos: tuple[float, float, float]
    rot_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    static_object_name: str = ""
    chunk_id: str | None = None
    shape_path: str | None = None

    def __post_init__(self) -> None:
        if not self.prop_id:
            raise ValueError("prop_id must be non-empty")
        if self.category not in PRIORITY_PROP_CATEGORIES:
            raise ValueError(
                f"Unknown prop category {self.category!r}; expected one of "
                f"{PRIORITY_PROP_CATEGORIES}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialise for ``interactive_props.json``."""
        return {
            "id": self.prop_id,
            "category": self.category,
            "pos": [round(float(v), 4) for v in self.pos],
            "rot": [round(float(v), 6) for v in self.rot_quat],
            "staticObjectName": self.static_object_name or f"rusng_prop_{self.prop_id}",
            "chunkId": self.chunk_id,
            "shapePath": self.shape_path,
        }


@dataclass(slots=True)
class PropRuntimeState:
    """Mutable runtime & persistence state for one interactive prop."""

    prop_id: str
    original_pos: tuple[float, float, float]
    original_rot: tuple[float, float, float, float]
    mode: PropMode = "static"
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    velocity: float = 0.0
    settle_elapsed_s: float = 0.0
    damaged: bool = False
    damage_amount: float = 0.0
    displaced: bool = False

    def __post_init__(self) -> None:
        if self.pos == (0.0, 0.0, 0.0) and self.original_pos != (0.0, 0.0, 0.0):
            self.pos = self.original_pos
        if self.rot == (0.0, 0.0, 0.0, 1.0) and self.original_rot != (0.0, 0.0, 0.0, 1.0):
            self.rot = self.original_rot

    def to_dict(self) -> dict[str, Any]:
        """Serialise persistent transform/damage record."""
        return {
            "id": self.prop_id,
            "mode": self.mode,
            "pos": [round(float(v), 4) for v in self.pos],
            "rot": [round(float(v), 6) for v in self.rot],
            "damaged": bool(self.damaged),
            "damageAmount": round(float(self.damage_amount), 4),
            "displaced": bool(self.displaced),
        }


class SpatialGrid:
    """2D XY spatial hash grid for fast Physics LOD neighbourhood queries."""

    def __init__(self, cell_size_m: float = 64.0) -> None:
        if cell_size_m <= 0.0:
            raise ValueError("cell_size_m must be > 0")
        self.cell_size_m = float(cell_size_m)
        self._cells: dict[tuple[int, int], list[str]] = {}
        self._prop_cell: dict[str, tuple[int, int]] = {}

    def _cell_key(self, x: float, y: float) -> tuple[int, int]:
        return (
            math.floor(x / self.cell_size_m),
            math.floor(y / self.cell_size_m),
        )

    def insert(self, prop_id: str, x: float, y: float) -> None:
        """Insert or move ``prop_id`` to the cell covering ``(x, y)``."""
        new_key = self._cell_key(x, y)
        old_key = self._prop_cell.get(prop_id)
        if old_key == new_key:
            return
        if old_key is not None:
            old_bucket = self._cells.get(old_key)
            if old_bucket and prop_id in old_bucket:
                old_bucket.remove(prop_id)
                if not old_bucket:
                    del self._cells[old_key]
        self._cells.setdefault(new_key, []).append(prop_id)
        self._prop_cell[prop_id] = new_key

    def query_radius(self, x: float, y: float, radius_m: float) -> list[str]:
        """Return candidate prop IDs whose cell overlaps the query circle."""
        if radius_m <= 0.0:
            return []
        min_cx = math.floor((x - radius_m) / self.cell_size_m)
        max_cx = math.floor((x + radius_m) / self.cell_size_m)
        min_cy = math.floor((y - radius_m) / self.cell_size_m)
        max_cy = math.floor((y + radius_m) / self.cell_size_m)
        out: list[str] = []
        for cx in range(min_cx, max_cx + 1):
            for cy in range(min_cy, max_cy + 1):
                bucket = self._cells.get((cx, cy))
                if bucket:
                    out.extend(bucket)
        return out

    def __len__(self) -> int:
        return len(self._prop_cell)


class PhysicsLODManager:
    """Offline Python reference implementation of the Lua Physics LOD runtime.

    Mirrors the exact rules enforced by the generated BeamNG 0.41 Lua extension:
    - Does nothing when ``config.enabled`` is False or a category is disabled.
    - Uses :class:`SpatialGrid` to inspect only nearby props.
    - Enforces hysteresis (``activate_radius_m`` / ``deactivate_radius_m``).
    - Enforces ``max_swaps_per_frame`` and ``max_active_dynamic``.
    - Persists displaced/damaged transforms across deactivation/reactivation.
    - Sleeps/simplifies ``dynamic`` props to ``settled`` after
      ``velocity < settle_velocity_eps`` for ``settle_time_s``.
    """

    def __init__(
        self,
        config: InteractiveConfig | None = None,
        props: Iterable[InteractivePropSpec] = (),
    ) -> None:
        self.config = config or InteractiveConfig()
        self.grid = SpatialGrid(self.config.cell_size_m)
        self.specs: dict[str, InteractivePropSpec] = {}
        self.states: dict[str, PropRuntimeState] = {}
        self._active_dynamic: set[str] = set()
        for spec in props:
            self.register_prop(spec)

    def register_prop(self, spec: InteractivePropSpec) -> None:
        """Register a prop in the spatial index and initialise its state."""
        self.specs[spec.prop_id] = spec
        self.states[spec.prop_id] = PropRuntimeState(
            prop_id=spec.prop_id,
            original_pos=spec.pos,
            original_rot=spec.rot_quat,
            mode="static",
            pos=spec.pos,
            rot=spec.rot_quat,
        )
        self.grid.insert(spec.prop_id, spec.pos[0], spec.pos[1])

    @property
    def active_dynamic_count(self) -> int:
        """Number of currently simulated dynamic props."""
        return len(self._active_dynamic)

    def _active_count_for_category(self, category: str) -> int:
        return sum(1 for pid in self._active_dynamic if self.specs[pid].category == category)

    def apply_impact(
        self,
        prop_id: str,
        *,
        new_pos: tuple[float, float, float] | None = None,
        new_rot: tuple[float, float, float, float] | None = None,
        velocity: float = 0.0,
        damage_delta: float = 0.0,
    ) -> PropRuntimeState:
        """Record displacement/impact/damage on a prop (persisted across sleep)."""
        state = self.states[prop_id]
        spec = self.specs[prop_id]
        cat_cfg = self.config.categories[spec.category]
        if new_pos is not None:
            state.pos = new_pos
            state.displaced = (
                math.dist(state.pos, state.original_pos) > 1e-3
            )
            self.grid.insert(prop_id, new_pos[0], new_pos[1])
        if new_rot is not None:
            state.rot = new_rot
        state.velocity = max(0.0, float(velocity))
        if state.velocity >= self.config.settle_velocity_eps:
            state.settle_elapsed_s = 0.0
        if damage_delta > 0.0 and cat_cfg.breakable:
            state.damage_amount = min(1.0, state.damage_amount + float(damage_delta))
            state.damaged = state.damage_amount > 0.0
        if (
            state.mode == "settled"
            and state.velocity >= self.config.settle_velocity_eps
            and self.active_dynamic_count < self.config.max_active_dynamic
        ):
            state.mode = "dynamic"
            self._active_dynamic.add(prop_id)
        return state

    def step(
        self,
        player_pos: tuple[float, float, float],
        dt: float,
    ) -> dict[str, list[str]]:
        """Advance Physics LOD by one frame.

        Returns a dict with ``"activated"``, ``"deactivated"``, and ``"settled"``
        prop ID lists for inspection/testing.
        """
        activated: list[str] = []
        deactivated: list[str] = []
        settled: list[str] = []

        if not self.config.enabled:
            return {
                "activated": activated,
                "deactivated": deactivated,
                "settled": settled,
            }

        swaps_used = 0
        max_swaps = self.config.max_swaps_per_frame
        px, py = player_pos[0], player_pos[1]

        # 1. Update active dynamic props: deactivate beyond hysteresis radius OR settle.
        for pid in sorted(self._active_dynamic):
            spec = self.specs[pid]
            state = self.states[pid]
            cat_cfg = self.config.categories[spec.category]
            dist = math.hypot(state.pos[0] - px, state.pos[1] - py)

            if dist > cat_cfg.deactivate_radius_m:
                if swaps_used < max_swaps:
                    self._active_dynamic.discard(pid)
                    state.velocity = 0.0
                    state.settle_elapsed_s = 0.0
                    if self.config.persist_state and (state.displaced or state.damaged):
                        state.mode = "settled"
                    else:
                        state.pos = state.original_pos
                        state.rot = state.original_rot
                        state.displaced = False
                        state.damaged = False
                        state.damage_amount = 0.0
                        state.mode = "static"
                        self.grid.insert(pid, state.pos[0], state.pos[1])
                    deactivated.append(pid)
                    swaps_used += 1
                continue

            if state.velocity < self.config.settle_velocity_eps:
                state.settle_elapsed_s += max(0.0, float(dt))
                if state.settle_elapsed_s >= self.config.settle_time_s:
                    self._active_dynamic.discard(pid)
                    state.velocity = 0.0
                    state.mode = "settled"
                    settled.append(pid)
            else:
                state.settle_elapsed_s = 0.0

        # 2. Query nearby static props and promote nearest eligible within budget.
        query_r = self.config.max_query_radius_m()
        if (
            query_r > 0.0
            and swaps_used < max_swaps
            and self.active_dynamic_count < self.config.max_active_dynamic
        ):
            candidates: list[tuple[float, str]] = []
            for pid in self.grid.query_radius(px, py, query_r):
                if pid in self._active_dynamic:
                    continue
                spec = self.specs[pid]
                state = self.states[pid]
                if not self.config.is_category_active(spec.category):
                    continue
                # Keep already settled displaced/damaged props asleep unless explicitly woken.
                if state.mode == "settled":
                    continue
                cat_cfg = self.config.categories[spec.category]
                dist = math.hypot(state.pos[0] - px, state.pos[1] - py)
                if dist <= cat_cfg.activate_radius_m:
                    candidates.append((dist, pid))

            candidates.sort(key=lambda item: (item[0], item[1]))
            for _dist, pid in candidates:
                if swaps_used >= max_swaps:
                    break
                if self.active_dynamic_count >= self.config.max_active_dynamic:
                    break
                spec = self.specs[pid]
                cat_cfg = self.config.categories[spec.category]
                if (
                    cat_cfg.max_active is not None
                    and self._active_count_for_category(spec.category) >= cat_cfg.max_active
                ):
                    continue
                state = self.states[pid]
                state.mode = "dynamic"
                state.settle_elapsed_s = 0.0
                self._active_dynamic.add(pid)
                activated.append(pid)
                swaps_used += 1

        return {
            "activated": activated,
            "deactivated": deactivated,
            "settled": settled,
        }

    def export_state(self) -> dict[str, Any]:
        """Export only displaced, damaged, or settled prop records for persistence."""
        records = [
            state.to_dict()
            for pid in sorted(self.states)
            for state in (self.states[pid],)
            if state.displaced or state.damaged or state.mode == "settled"
        ]
        return {
            "schemaVersion": INTERACTIVE_SCHEMA_VERSION,
            "count": len(records),
            "props": records,
        }

    def import_state(self, payload: Mapping[str, Any]) -> int:
        """Restore persisted prop states into the manager. Returns restored count."""
        restored = 0
        for rec in payload.get("props", ()):
            pid = rec.get("id")
            if pid not in self.states:
                continue
            state = self.states[pid]
            pos = rec.get("pos")
            if isinstance(pos, (list, tuple)) and len(pos) == 3:
                state.pos = (float(pos[0]), float(pos[1]), float(pos[2]))
                self.grid.insert(pid, state.pos[0], state.pos[1])
            rot = rec.get("rot")
            if isinstance(rot, (list, tuple)) and len(rot) == 4:
                state.rot = (float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]))
            state.damaged = bool(rec.get("damaged", False))
            state.damage_amount = float(rec.get("damageAmount", 0.0))
            state.displaced = bool(rec.get("displaced", False))
            mode = rec.get("mode", "static")
            if mode in {"settled", "dynamic"}:
                state.mode = "settled"
                self._active_dynamic.discard(pid)
            else:
                state.mode = "static"
            restored += 1
        return restored

    def reset_all(self) -> None:
        """Restore every prop to its original transform and clear damage state."""
        self._active_dynamic.clear()
        for pid, spec in self.specs.items():
            state = self.states[pid]
            state.pos = spec.pos
            state.rot = spec.rot_quat
            state.mode = "static"
            state.velocity = 0.0
            state.settle_elapsed_s = 0.0
            state.damaged = False
            state.damage_amount = 0.0
            state.displaced = False
            self.grid.insert(pid, spec.pos[0], spec.pos[1])


def export_interactive_manifest(
    output_path: Path | str,
    *,
    level_id: str,
    config: InteractiveConfig | None = None,
    props: Sequence[InteractivePropSpec] = (),
) -> dict[str, Any]:
    """Write ``interactive_props.json`` manifest and return the JSON dict."""
    cfg = config or InteractiveConfig()
    # Emit props only when their category is active, keeping disabled builds lean.
    exported_props = [
        p.to_dict() for p in props if cfg.is_category_active(p.category)
    ]
    payload: dict[str, Any] = {
        "schemaVersion": INTERACTIVE_SCHEMA_VERSION,
        "levelId": level_id,
        "config": cfg.to_dict(),
        "propCount": len(exported_props),
        "props": exported_props,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload
