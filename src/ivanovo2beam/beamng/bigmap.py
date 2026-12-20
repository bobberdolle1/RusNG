"""BeamNG BigMap QuickTravel SpawnSpheres, spawnPoints, and categorized POIs.

Builds directly from :class:`ivanovo2beam.world_ir.WorldFeatureIR` without
modifying ``level.py`` or ``build.py``. Covers:
- ``azs`` (fuel stations / AZS)
- ``station`` (railway stations, halts, bus stations)
- ``church`` (churches, cathedrals, places of worship)
- ``landmark`` (monuments, museums, viewpoints, attractions)
- ``parking`` (parking lots & rest areas)
- ``shop`` (shops, supermarkets, cafes, markets)
- ``industrial`` (factories, warehouses, depots)
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ivanovo2beam.beamng.level import stable_uuid

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ivanovo2beam.beamng.level import SceneTree
    from ivanovo2beam.world_ir import WorldFeatureIR

__all__ = [
    "BIGMAP_CATEGORIES",
    "BigMapBundle",
    "BigMapCategorySpec",
    "apply_bigmap_to_scene_tree",
    "build_bigmap_bundle",
    "classify_world_feature_category",
    "merge_spawn_points_into_info",
]


@dataclass(frozen=True, slots=True)
class BigMapCategorySpec:
    """Metadata describing a BigMap POI & QuickTravel category."""

    key: str
    label_ru: str
    icon: str
    quick_travel: bool
    spawn_radius_m: float
    poi_radius_m: float
    dedupe_radius_m: float


BIGMAP_CATEGORIES: dict[str, BigMapCategorySpec] = {
    "azs": BigMapCategorySpec("azs", "АЗС", "fuel", True, 8.0, 28.0, 35.0),
    "station": BigMapCategorySpec("station", "Вокзал / Станция", "train", True, 10.0, 45.0, 50.0),
    "church": BigMapCategorySpec("church", "Храм / Церковь", "landmark", True, 8.0, 35.0, 40.0),
    "landmark": BigMapCategorySpec("landmark", "Достопримечательность", "star", True, 8.0, 32.0, 35.0),
    "parking": BigMapCategorySpec("parking", "Парковка", "parking", True, 8.0, 24.0, 30.0),
    "shop": BigMapCategorySpec("shop", "Магазин / Кафе", "shop", False, 7.0, 20.0, 25.0),
    "industrial": BigMapCategorySpec("industrial", "Промзона / Предприятие", "industry", True, 12.0, 50.0, 60.0),
    "settlement": BigMapCategorySpec("settlement", "Населённый пункт", "city", True, 12.0, 80.0, 150.0),
}

_CATEGORY_ALIASES: dict[str, str] = {
    "azs": "azs",
    "fuel": "azs",
    "gas_station": "azs",
    "petrol": "azs",
    "station": "station",
    "railway_station": "station",
    "rail_station": "station",
    "halt": "station",
    "bus_station": "station",
    "church": "church",
    "cathedral": "church",
    "chapel": "church",
    "place_of_worship": "church",
    "landmark": "landmark",
    "monument": "landmark",
    "memorial": "landmark",
    "museum": "landmark",
    "attraction": "landmark",
    "viewpoint": "landmark",
    "parking": "parking",
    "rest_area": "parking",
    "shop": "shop",
    "supermarket": "shop",
    "mall": "shop",
    "market": "shop",
    "convenience": "shop",
    "retail": "shop",
    "cafe": "shop",
    "restaurant": "shop",
    "industrial": "industrial",
    "factory": "industrial",
    "warehouse": "industrial",
    "depot": "industrial",
    "works": "industrial",
    "settlement": "settlement",
    "city": "settlement",
    "town": "settlement",
    "village": "settlement",
}


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(text or "").strip().lower()).strip("_")
    return cleaned or "poi"


def _rot_matrix_z(heading_rad: float) -> list[float]:
    c = math.cos(heading_rad)
    s = math.sin(heading_rad)
    return [round(c, 6), round(-s, 6), 0.0, round(s, 6), round(c, 6), 0.0, 0.0, 0.0, 1.0]


def classify_world_feature_category(feature: WorldFeatureIR) -> str | None:
    """Map a :class:`WorldFeatureIR` to a canonical BigMap category or ``None``."""
    raw_cat = str(feature.category or "").strip().lower()
    if raw_cat in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[raw_cat]

    tags = feature.tags or {}
    amenity = str(tags.get("amenity") or "").strip().lower()
    if amenity == "fuel":
        return "azs"
    if amenity == "parking":
        return "parking"
    if amenity == "place_of_worship":
        return "church"
    if amenity in {"cafe", "restaurant", "marketplace"}:
        return "shop"
    if amenity == "bus_station":
        return "station"

    railway = str(tags.get("railway") or "").strip().lower()
    if railway in {"station", "halt"}:
        return "station"

    building = str(tags.get("building") or "").strip().lower()
    if building in {"church", "cathedral", "chapel"}:
        return "church"
    if building in {"industrial", "warehouse", "manufacture"}:
        return "industrial"
    if building in {"retail", "supermarket", "commercial"}:
        return "shop"

    if str(tags.get("shop") or "").strip():
        return "shop"
    if str(tags.get("landuse") or "").strip().lower() == "industrial":
        return "industrial"
    if str(tags.get("historic") or "").strip() or str(tags.get("tourism") or "").strip():
        return "landmark"
    if str(tags.get("place") or "").strip().lower() in {"city", "town", "village"}:
        return "settlement"
    return None


@dataclass(slots=True)
class BigMapBundle:
    """Generated BigMap QuickTravel SpawnSpheres, info.json spawnPoints, and POIs."""

    level_id: str
    spawn_spheres: list[dict[str, Any]] = field(default_factory=list)
    spawn_points: list[dict[str, Any]] = field(default_factory=list)
    pois: list[dict[str, Any]] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, Any]:
        by_cat: dict[str, int] = {}
        for poi in self.pois:
            cat = str(poi.get("category") or "other")
            by_cat[cat] = by_cat.get(cat, 0) + 1
        return {
            "spawn_spheres": len(self.spawn_spheres),
            "spawn_points": len(self.spawn_points),
            "pois": len(self.pois),
            "categories": dict(sorted(by_cat.items())),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "level": self.level_id,
            "counts": self.counts,
            "spawn_spheres": list(self.spawn_spheres),
            "spawn_points": list(self.spawn_points),
            "pois": list(self.pois),
        }

    def export_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return out_path


def _feature_display_name(feature: WorldFeatureIR, spec: BigMapCategorySpec) -> str:
    if feature.name.strip():
        return feature.name.strip()
    brand = str((feature.tags or {}).get("brand") or (feature.tags or {}).get("operator") or "").strip()
    if brand:
        return f"{spec.label_ru} ({brand})"
    return spec.label_ru


def build_bigmap_bundle(
    world_features: Iterable[WorldFeatureIR],
    *,
    level_id: str = "ivanovo",
    preview: str = "preview.png",
    quick_travel_parent: str = "PlayerDropPoints",
    poi_parent: str = "BigMap",
    max_quick_travel: int = 128,
    include_non_quick_travel_spawns: bool = False,
) -> BigMapBundle:
    """Build deterministic BigMap QuickTravel ``SpawnSphere``s, ``spawnPoints``, and POIs."""
    bundle = BigMapBundle(level_id=level_id)
    placed_xy_by_cat: dict[str, list[tuple[float, float]]] = {}
    used_names: set[str] = set()

    def _unique_spawn_name(prefix: str, stable_id: str) -> str:
        base = f"qt_{prefix}_{_slug(stable_id)[:32]}"
        name = base
        idx = 2
        while name in used_names:
            name = f"{base}_{idx}"
            idx += 1
        used_names.add(name)
        return name

    ordered = sorted(world_features, key=lambda f: f.stable_id)
    for feat in ordered:
        cat = classify_world_feature_category(feat)
        if cat is None:
            continue
        spec = BIGMAP_CATEGORIES[cat]
        fx, fy = float(feat.world_xy[0]), float(feat.world_xy[1])
        fz = float(feat.z)

        # Deduplicate tightly clustered identical-category OSM points
        prev_pts = placed_xy_by_cat.setdefault(cat, [])
        if any(math.hypot(fx - px, fy - py) < spec.dedupe_radius_m for px, py in prev_pts):
            continue
        prev_pts.append((fx, fy))

        label = _feature_display_name(feat, spec)
        heading_rad = float((feat.state or {}).get("heading_rad", 0.0))
        if feat.road_link and isinstance(feat.road_link, Mapping):
            heading_rad = float(feat.road_link.get("heading_rad", heading_rad))

        spawn_name: str | None = None
        should_spawn = (spec.quick_travel or include_non_quick_travel_spawns) and (
            len(bundle.spawn_spheres) < max_quick_travel
        )
        if should_spawn:
            spawn_name = _unique_spawn_name(cat, feat.stable_id)
            sphere = {
                "name": spawn_name,
                "class": "SpawnSphere",
                "persistentId": stable_uuid(level_id, "QuickTravelSpawnSphere", feat.stable_id),
                "__parent": quick_travel_parent,
                "position": [round(fx, 3), round(fy, 3), round(fz + 0.35, 3)],
                "dataBlock": "SpawnSphereMarker",
                "enabled": "1",
                "homingCount": "0",
                "indoorWeight": "1",
                "isAIControlled": "0",
                "lockCount": "0",
                "outdoorWeight": "1",
                "radius": spec.spawn_radius_m,
                "rotationMatrix": _rot_matrix_z(heading_rad),
                "sphereWeight": "1",
                "rusngQuickTravel": True,
                "rusngCategory": cat,
                "rusngStableId": feat.stable_id,
            }
            bundle.spawn_spheres.append(sphere)
            bundle.spawn_points.append(
                {
                    "objectname": spawn_name,
                    "translationId": f"rusng.spawn.{cat}.{_slug(feat.stable_id)}",
                    "preview": preview,
                    "rusngLabel": label,
                    "rusngCategory": cat,
                }
            )

        poi_obj = {
            "name": f"poi_{cat}_{_slug(feat.stable_id)[:32]}",
            "class": "BeamNGPointOfInterest",
            "persistentId": stable_uuid(level_id, "BeamNGPointOfInterest", feat.stable_id),
            "__parent": poi_parent,
            "position": [round(fx, 3), round(fy, 3), round(fz, 3)],
            "radius": spec.poi_radius_m,
            "translationId": f"rusng.poi.{cat}.{_slug(feat.stable_id)}",
            "uiName": label,
            "category": cat,
            "icon": spec.icon,
            "isQuickTravel": spawn_name is not None,
            "spawnPoint": spawn_name,
            "metadata": {
                "stable_id": feat.stable_id,
                "osm_id": feat.osm_id,
                "address": dict(feat.address),
                "gameplay_role": feat.gameplay_role,
                "interactable": bool(feat.interactable),
            },
        }
        bundle.pois.append(poi_obj)

    return bundle


def merge_spawn_points_into_info(
    info: Mapping[str, Any],
    bundle: BigMapBundle,
) -> dict[str, Any]:
    """Return a copy of ``info.json`` dict with ``bundle.spawn_points`` appended uniquely."""
    merged = dict(info)
    existing = list(merged.get("spawnPoints") or ())
    seen = {str(item.get("objectname")) for item in existing if isinstance(item, Mapping)}
    for sp in bundle.spawn_points:
        name = str(sp.get("objectname"))
        if name not in seen:
            existing.append(dict(sp))
            seen.add(name)
    merged["spawnPoints"] = existing
    return merged


def apply_bigmap_to_scene_tree(
    tree: SceneTree,
    bundle: BigMapBundle,
    *,
    quick_travel_group: tuple[str, ...] = ("PlayerDropPoints",),
    poi_group: tuple[str, ...] = ("BigMap",),
) -> None:
    """Attach generated QuickTravel ``SpawnSphere``s and ``BeamNGPointOfInterest``s to a ``SceneTree``."""
    for sphere in bundle.spawn_spheres:
        obj = dict(sphere)
        obj.pop("__parent", None)
        tree.add_object(quick_travel_group, obj)
    for poi in bundle.pois:
        obj = dict(poi)
        obj.pop("__parent", None)
        tree.add_object(poi_group, obj)
