"""BeamNG 0.41 delivery facility generation sourced from ``WorldFeatureIR``.

Emits ``levels/<level_id>/facilities/rusng_deliveries.facilities.json`` (and a
companion ``rusng_deliveries.sites.json`` with parking spots) using the exact
BeamNG 0.41 ``deliveryProviders`` schema observed in ``west_coast_usa.zip``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ivanovo2beam.roads.semantics import RoadNetworkIR
    from ivanovo2beam.world_ir import WorldFeatureIR, WorldFeatureRegistry

__all__ = [
    "DELIVERY_FACILITY_FILENAME",
    "DELIVERY_SITES_FILENAME",
    "build_delivery_facilities_payload",
    "build_delivery_sites_payload",
    "classify_facility_kind",
    "export_delivery_facilities",
]

DELIVERY_FACILITY_FILENAME = "rusng_deliveries.facilities.json"
DELIVERY_SITES_FILENAME = "rusng_deliveries.sites.json"

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_]+")

_FUEL_CATS = frozenset({"fuel", "azs", "gas_station", "fuel_station"})
_SHOP_CATS = frozenset(
    {"shop", "retail", "supermarket", "convenience", "restaurant", "cafe", "pharmacy", "bakery"}
)
_WAREHOUSE_CATS = frozenset({"warehouse", "logistics", "depot", "distribution"})
_INDUSTRIAL_CATS = frozenset({"industrial", "factory", "plant", "workshop", "manufacturing"})
_GARAGE_CATS = frozenset({"garage", "sto", "car_repair", "auto_repair", "service_station"})

_SHOP_AMENITIES = frozenset({"restaurant", "cafe", "pharmacy", "fast_food", "marketplace"})


def _safe_id(raw: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(raw).strip()).strip("_")
    return cleaned or "facility"


def _spot_name(feature_id: str) -> str:
    return f"rusng_ps_{_safe_id(feature_id)}"


def classify_facility_kind(feature: WorldFeatureIR) -> str | None:
    """Return delivery facility kind for a ``WorldFeatureIR``, or ``None``.

    Returns one of ``"fuel"``, ``"shop"``, ``"warehouse"``, ``"industrial"``,
    ``"garage"``, or ``None`` if the feature is not a delivery/service facility.
    """
    cat = (feature.category or "").strip().lower()
    role = (feature.gameplay_role or "").strip().lower()
    tags = feature.tags or {}
    amenity = str(tags.get("amenity", "")).strip().lower()
    shop_tag = str(tags.get("shop", "")).strip().lower()
    building = str(tags.get("building", "")).strip().lower()
    landuse = str(tags.get("landuse", "")).strip().lower()

    if cat in _FUEL_CATS or role in _FUEL_CATS or amenity == "fuel":
        return "fuel"
    if cat in _GARAGE_CATS or role in _GARAGE_CATS or amenity in {"car_repair", "garage"}:
        return "garage"
    if cat in _WAREHOUSE_CATS or role in _WAREHOUSE_CATS or building == "warehouse" or landuse == "logistics":
        return "warehouse"
    if cat in _INDUSTRIAL_CATS or role in _INDUSTRIAL_CATS or building == "industrial" or landuse == "industrial":
        return "industrial"
    if cat in _SHOP_CATS or role in _SHOP_CATS or shop_tag or amenity in _SHOP_AMENITIES:
        return "shop"
    return None


def _display_name(feature: WorldFeatureIR, kind: str) -> str:
    if feature.name:
        return feature.name
    label = feature.address.get("label") or feature.address.get("street") or ""
    if label:
        return f"{kind.capitalize()} ({label})"
    return f"RusNG {kind.capitalize()} {feature.stable_id}"


def _build_provider(feature: WorldFeatureIR, kind: str, sites_file: str) -> dict[str, Any]:
    ps_name = _spot_name(feature.stable_id)
    prov_id = f"rusng_{_safe_id(feature.stable_id)}"
    name = _display_name(feature, kind)
    pos = [round(feature.world_xy[0], 3), round(feature.world_xy[1], 3), round(feature.z, 3)]

    if kind == "fuel":
        return {
            "id": prov_id,
            "stableId": feature.stable_id,
            "name": name,
            "description": "AZS fuel delivery receiver",
            "manualAccessPoints": [{"psName": ps_name, "isInspectSpot": False}],
            "sitesFile": sites_file,
            "logisticTypesProvided": [],
            "logisticTypesReceived": ["gasoline", "diesel"],
            "logisticGenerators": [
                {
                    "type": "materialReceiver",
                    "logisticTypes": ["gasoline"],
                    "materialType": "gasoline",
                    "capacity": 15000,
                    "target": 5000,
                    "variance": 2500,
                    "interval": 60,
                    "rate": 160,
                },
                {
                    "type": "materialReceiver",
                    "logisticTypes": ["diesel"],
                    "materialType": "diesel",
                    "capacity": 15000,
                    "target": 5000,
                    "variance": 2500,
                    "interval": 60,
                    "rate": 160,
                },
            ],
            "facilityKind": kind,
            "worldPos": pos,
        }

    if kind == "warehouse":
        return {
            "id": prov_id,
            "stableId": feature.stable_id,
            "name": name,
            "description": "Warehouse logistics hub",
            "manualAccessPoints": [
                {
                    "psName": ps_name,
                    "isInspectSpot": True,
                    "logisticTypesProvided": ["parcel", "shopSupplies", "industrial"],
                    "logisticTypesReceived": [
                        "parcel",
                        "shopSupplies",
                        "officeSupplies",
                        "mechanicalParts",
                        "industrial",
                    ],
                }
            ],
            "dropOffSpotNames": [ps_name],
            "sitesFile": sites_file,
            "logisticTypesProvided": ["parcel", "shopSupplies", "industrial"],
            "logisticTypesReceived": [
                "parcel",
                "shopSupplies",
                "officeSupplies",
                "mechanicalParts",
                "industrial",
            ],
            "logisticMaxItems": 16,
            "logisticGenerators": [
                {
                    "type": "parcelProvider",
                    "logisticTypes": ["parcel", "shopSupplies", "industrial"],
                    "min": 1,
                    "max": 4,
                    "interval": 90,
                },
                {
                    "type": "parcelReceiver",
                    "logisticTypes": ["parcel", "mechanicalParts"],
                    "min": 0,
                    "max": 3,
                    "interval": 120,
                },
            ],
            "facilityKind": kind,
            "worldPos": pos,
        }

    if kind == "industrial":
        return {
            "id": prov_id,
            "stableId": feature.stable_id,
            "name": name,
            "description": "Industrial cargo provider and receiver",
            "manualAccessPoints": [{"psName": ps_name, "isInspectSpot": True}],
            "dropOffSpotNames": [ps_name],
            "sitesFile": sites_file,
            "logisticTypesProvided": ["industrial", "mechanicalParts"],
            "logisticTypesReceived": ["industrial", "mechanicalParts"],
            "logisticMaxItems": 12,
            "logisticGenerators": [
                {
                    "type": "parcelProvider",
                    "logisticTypes": ["industrial", "mechanicalParts"],
                    "min": 1,
                    "max": 3,
                    "interval": 120,
                },
                {
                    "type": "parcelReceiver",
                    "logisticTypes": ["industrial"],
                    "min": 0,
                    "max": 2,
                    "interval": 120,
                },
            ],
            "facilityKind": kind,
            "worldPos": pos,
        }

    # kind == "shop"
    return {
        "id": prov_id,
        "stableId": feature.stable_id,
        "name": name,
        "description": "Shop and retail delivery receiver",
        "manualAccessPoints": [{"psName": ps_name, "isInspectSpot": False}],
        "dropOffSpotNames": [ps_name],
        "sitesFile": sites_file,
        "logisticTypesProvided": [],
        "logisticTypesReceived": ["parcel", "shopSupplies", "food"],
        "logisticMaxItems": 8,
        "logisticGenerators": [
            {
                "type": "parcelReceiver",
                "logisticTypes": ["parcel"],
                "min": 0,
                "max": 1,
                "interval": 120,
            },
            {
                "type": "parcelReceiver",
                "logisticTypes": ["shopSupplies"],
                "min": -1,
                "max": 2,
                "interval": 120,
            },
            {
                "type": "parcelReceiver",
                "logisticTypes": ["food"],
                "min": -2,
                "max": 1,
                "interval": 120,
            },
        ],
        "facilityKind": kind,
        "worldPos": pos,
    }


def _iter_features(source: WorldFeatureRegistry | Iterable[WorldFeatureIR]) -> list[WorldFeatureIR]:
    return sorted(source, key=lambda f: f.stable_id)


def build_delivery_facilities_payload(
    features: WorldFeatureRegistry | Iterable[WorldFeatureIR],
    *,
    level_id: str = "",
    sites_file: str = DELIVERY_SITES_FILENAME,
    road_ir: RoadNetworkIR | None = None,
) -> dict[str, Any]:
    """Build a BeamNG 0.41 ``deliveryProviders`` (+ optional ``garages``) dict.

    All facilities are sourced strictly from ``features`` (``WorldFeatureIR``).
    When ``road_ir`` is supplied, ``road_link.segment_id`` metadata is resolved to
    attach ``streetName`` for UI clarity without duplicating road geometry.
    """
    providers: list[dict[str, Any]] = []
    garages: list[dict[str, Any]] = []

    for feat in _iter_features(features):
        kind = classify_facility_kind(feat)
        if kind is None:
            continue
        if kind == "garage":
            ps_name = _spot_name(feat.stable_id)
            garages.append(
                {
                    "id": f"rusng_{_safe_id(feat.stable_id)}",
                    "stableId": feat.stable_id,
                    "name": _display_name(feat, kind),
                    "description": "RusNG service garage",
                    "zoneNames": [],
                    "parkingSpotNames": [ps_name],
                    "icon": "poi_garage_2_round",
                    "worldPos": [round(feat.world_xy[0], 3), round(feat.world_xy[1], 3), round(feat.z, 3)],
                }
            )
            continue

        entry = _build_provider(feat, kind, sites_file)
        if road_ir is not None and feat.road_link:
            seg_id = str(feat.road_link.get("segment_id", ""))
            seg = road_ir.segments_by_id.get(seg_id)
            if seg is not None and seg.street_name:
                entry["streetName"] = seg.street_name
        providers.append(entry)

    payload: dict[str, Any] = {
        "schemaVersion": 1,
        "levelId": level_id,
        "deliveryProviders": providers,
    }
    if garages:
        payload["garages"] = garages
    return payload


def build_delivery_sites_payload(
    features: WorldFeatureRegistry | Iterable[WorldFeatureIR],
) -> dict[str, Any]:
    """Build a BeamNG 0.41 ``.sites.json`` dict defining ``parkingSpots``."""
    spots: list[dict[str, Any]] = []
    for feat in _iter_features(features):
        kind = classify_facility_kind(feat)
        if kind is None:
            continue
        spots.append(
            {
                "name": _spot_name(feat.stable_id),
                "stableId": feat.stable_id,
                "pos": [round(feat.world_xy[0], 3), round(feat.world_xy[1], 3), round(feat.z, 3)],
                "rot": [0.0, 0.0, 0.0, 1.0],
                "scl": [3.5, 7.0, 3.0] if kind in {"warehouse", "industrial"} else [3.0, 5.5, 2.8],
                "isMultiSpot": False,
                "tags": [kind],
            }
        )
    return {
        "name": "rusng_deliveries",
        "parkingSpots": spots,
        "locations": [],
        "zones": [],
    }


def export_delivery_facilities(
    features: WorldFeatureRegistry | Iterable[WorldFeatureIR],
    level_dir: str | Path,
    *,
    level_id: str = "",
    road_ir: RoadNetworkIR | None = None,
) -> Path:
    """Write ``facilities/rusng_deliveries.facilities.json`` and companion sites file."""
    out_dir = Path(level_dir) / "facilities"
    out_dir.mkdir(parents=True, exist_ok=True)

    facilities_path = out_dir / DELIVERY_FACILITY_FILENAME
    sites_path = out_dir / DELIVERY_SITES_FILENAME

    facilities_payload = build_delivery_facilities_payload(
        features,
        level_id=level_id,
        sites_file=DELIVERY_SITES_FILENAME,
        road_ir=road_ir,
    )
    sites_payload = build_delivery_sites_payload(features)

    facilities_path.write_text(
        json.dumps(facilities_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    sites_path.write_text(
        json.dumps(sites_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return facilities_path
