"""Unified WorldFeatureIR and WorldFeatureRegistry for RusNG.

Links AZS / fuel stations, POIs, navigation anchors, buildings, settlements,
and future mission/override hooks to a single deterministic source of truth.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class WorldFeatureIR:
    """Unified world feature intermediate representation."""

    stable_id: str
    osm_id: int | None = None
    lon: float | None = None
    lat: float | None = None
    world_xy: tuple[float, float] = (0.0, 0.0)
    z: float = 0.0
    category: str = ""
    name: str = ""
    address: dict[str, str] = field(default_factory=dict)
    tags: dict[str, Any] = field(default_factory=dict)
    source: str = "osm"
    confidence: float = 1.0
    geometry: dict[str, Any] = field(default_factory=dict)
    road_link: dict[str, Any] | None = None
    gameplay_role: str = ""
    lod_tier: str = "medium"
    interactable: bool = False
    season_params: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.stable_id, str) or not self.stable_id:
            raise ValueError("WorldFeatureIR requires a non-empty stable_id")
        self.world_xy = (float(self.world_xy[0]), float(self.world_xy[1]))
        self.z = float(self.z)
        self.confidence = float(self.confidence)
        if not isinstance(self.address, dict):
            self.address = {"label": str(self.address)} if self.address else {}
        if not isinstance(self.tags, dict):
            self.tags = dict(self.tags)
        if not isinstance(self.geometry, dict):
            self.geometry = dict(self.geometry)
        if not isinstance(self.season_params, dict):
            self.season_params = dict(self.season_params)
        if not isinstance(self.state, dict):
            self.state = dict(self.state)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this feature to a JSON-compatible dictionary."""
        return {
            "stable_id": self.stable_id,
            "osm_id": self.osm_id,
            "lon": self.lon,
            "lat": self.lat,
            "world_xy": [round(self.world_xy[0], 4), round(self.world_xy[1], 4)],
            "z": round(self.z, 4),
            "category": self.category,
            "name": self.name,
            "address": dict(self.address),
            "tags": dict(self.tags),
            "source": self.source,
            "confidence": round(self.confidence, 4),
            "geometry": dict(self.geometry),
            "road_link": dict(self.road_link) if self.road_link is not None else None,
            "gameplay_role": self.gameplay_role,
            "lod_tier": self.lod_tier,
            "interactable": bool(self.interactable),
            "season_params": dict(self.season_params),
            "state": dict(self.state),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorldFeatureIR:
        """Deserialize a :class:`WorldFeatureIR` from a mapping."""
        xy_raw = data.get("world_xy") or (0.0, 0.0)
        road_link_raw = data.get("road_link")
        return cls(
            stable_id=str(data["stable_id"]),
            osm_id=int(data["osm_id"]) if data.get("osm_id") is not None else None,
            lon=float(data["lon"]) if data.get("lon") is not None else None,
            lat=float(data["lat"]) if data.get("lat") is not None else None,
            world_xy=(float(xy_raw[0]), float(xy_raw[1])),
            z=float(data.get("z", 0.0)),
            category=str(data.get("category", "")),
            name=str(data.get("name", "")),
            address=dict(data.get("address") or {}),
            tags=dict(data.get("tags") or {}),
            source=str(data.get("source", "osm")),
            confidence=float(data.get("confidence", 1.0)),
            geometry=dict(data.get("geometry") or {}),
            road_link=dict(road_link_raw) if isinstance(road_link_raw, Mapping) else None,
            gameplay_role=str(data.get("gameplay_role", "")),
            lod_tier=str(data.get("lod_tier", "medium")),
            interactable=bool(data.get("interactable", False)),
            season_params=dict(data.get("season_params") or {}),
            state=dict(data.get("state") or {}),
        )


class WorldFeatureRegistry:
    """In-memory and JSON-serializable registry of :class:`WorldFeatureIR` records."""

    def __init__(self, features: Iterable[WorldFeatureIR] = (), *, level_id: str = "") -> None:
        self.level_id = level_id
        self._features: dict[str, WorldFeatureIR] = {}
        self.extend(features)

    def __len__(self) -> int:
        return len(self._features)

    def __iter__(self):
        return iter(self._features.values())

    def add(self, feature: WorldFeatureIR) -> None:
        """Insert or replace a feature by ``stable_id``."""
        self._features[feature.stable_id] = feature

    def extend(self, features: Iterable[WorldFeatureIR]) -> None:
        """Insert or replace multiple features."""
        for feat in features:
            self.add(feat)

    def get(self, stable_id: str) -> WorldFeatureIR | None:
        """Return the feature with ``stable_id`` or ``None``."""
        return self._features.get(stable_id)

    def remove(self, stable_id: str) -> bool:
        """Remove a feature by ``stable_id``; returns ``True`` if it existed."""
        return self._features.pop(stable_id, None) is not None

    def query_by_category(self, category: str) -> list[WorldFeatureIR]:
        """Return all features matching ``category``."""
        return [f for f in self._features.values() if f.category == category]

    def query_by_osm_id(self, osm_id: int) -> list[WorldFeatureIR]:
        """Return all features matching ``osm_id``."""
        return [f for f in self._features.values() if f.osm_id == osm_id]

    def query_by_bbox(
        self,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
    ) -> list[WorldFeatureIR]:
        """Return all features whose ``world_xy`` falls inside ``[min_x, max_x] x [min_y, max_y]``."""
        lo_x, hi_x = min(min_x, max_x), max(min_x, max_x)
        lo_y, hi_y = min(min_y, max_y), max(min_y, max_y)
        return [
            f
            for f in self._features.values()
            if lo_x <= f.world_xy[0] <= hi_x and lo_y <= f.world_xy[1] <= hi_y
        ]

    def query(
        self,
        *,
        category: str | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        osm_id: int | None = None,
        interactable: bool | None = None,
    ) -> list[WorldFeatureIR]:
        """Combined filter across category, bounding box, osm_id, and interactable."""
        results = list(self._features.values())
        if category is not None:
            results = [f for f in results if f.category == category]
        if osm_id is not None:
            results = [f for f in results if f.osm_id == osm_id]
        if interactable is not None:
            results = [f for f in results if f.interactable is interactable]
        if bbox is not None:
            lo_x, hi_x = min(bbox[0], bbox[2]), max(bbox[0], bbox[2])
            lo_y, hi_y = min(bbox[1], bbox[3]), max(bbox[1], bbox[3])
            results = [
                f
                for f in results
                if lo_x <= f.world_xy[0] <= hi_x and lo_y <= f.world_xy[1] <= hi_y
            ]
        return results

    def to_dict(self) -> dict[str, Any]:
        """Serialize the registry to a JSON-compatible dictionary."""
        return {
            "schema_version": 1,
            "level_id": self.level_id,
            "count": len(self._features),
            "features": [f.to_dict() for f in self._features.values()],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorldFeatureRegistry:
        """Deserialize a :class:`WorldFeatureRegistry` from a mapping."""
        features = [WorldFeatureIR.from_dict(row) for row in (data.get("features") or ())]
        return cls(features, level_id=str(data.get("level_id", "")))

    def export_json(self, path: str | Path) -> Path:
        """Write the registry to ``path`` as UTF-8 JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def import_json(cls, path: str | Path) -> WorldFeatureRegistry:
        """Load a :class:`WorldFeatureRegistry` from a JSON file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
