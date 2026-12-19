"""Persistent geographic overrides store, provenance guard, and regeneration helpers.

Design & Legal Architecture
---------------------------
Procedural world generation from OpenStreetMap and Copernicus DEM inevitably
encounters local map defects (missing building levels, misclassified surface tags,
ambiguous turn lanes, intrusive canopy boxes, or hero landmarks needing custom
open-licensed 3D meshes). Editing generated BeamNG ``items.level.json`` or ``.dae``
files directly would lose every manual fix on the next world regeneration.

This module implements a **deterministic, geo-pinned override layer** stored in
version-controlled ``configs/overrides/<level_id>.yaml`` (or ``.json``):

1. **Multi-anchor pinning**: Every :class:`OverrideEntry` anchors to ``osm_id``,
   ``stable_id``, WGS84 ``(lon, lat)``, and/or metric ``world_xy`` metres via
   :class:`~ivanovo2beam.gis.projection.RegionProjection`.
2. **Strict license & source hygiene**: Only vetted open/first-party sources
   (``manual``, ``osm``, ``mapillary``, ``wikimedia_commons``, ``field_survey``)
   are accepted. Prohibited commercial panorama/tile extraction sources (such as
   ``google_street_view_extract`` or ``yandex_panorama_extract``) are explicitly
   rejected — commercial street-level imagery may be referenced **only** in human
   ``notes`` for visual comparison, never as a bundled dataset, model, or texture.
3. **Incremental chunk planning**: :meth:`OverrideStore.affected_chunks` maps
   override centres + radii onto spatial ``(ix, iy)`` sector chunk keys matching
   ``buildings/export.py`` and ``roads/railways.py`` so incremental rebuilds only
   touch modified chunks.
4. **Regeneration survival**: :func:`apply_building_overrides` and
   :func:`apply_road_overrides` deterministically re-apply ``suppress``,
   ``modify``, ``replace_model``, and ``add`` actions on every procedural build.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import warnings
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from shapely.geometry import LineString, Point, Polygon

from ivanovo2beam.buildings.footprints import BUILDING_CLASSES, BuildingFootprint, building_class_for
from ivanovo2beam.config import DEFAULT_ROAD_CLASSES
from ivanovo2beam.gis.projection import BBox, RegionProjection, geodesic_distance_m
from ivanovo2beam.roads.network import _CLASS_TO_DECAL, DECAL_MATERIALS, Road

if TYPE_CHECKING:  # pragma: no cover - typing only
    pass

__all__ = [
    "ALLOWED_SOURCES",
    "OVERRIDE_SCHEMA_VERSION",
    "PROHIBITED_SCRAPE_SOURCES",
    "REDISTRIBUTABLE_OVERRIDE_LICENSES",
    "VALID_ACTIONS",
    "VALID_TARGET_KINDS",
    "OverrideEntry",
    "OverrideStore",
    "ProhibitedOverrideSourceError",
    "apply_building_overrides",
    "apply_road_overrides",
    "guard_override_source",
]

OVERRIDE_SCHEMA_VERSION = "rusng.overrides.v1"

VALID_TARGET_KINDS: frozenset[str] = frozenset(
    {
        "building",
        "road",
        "sign",
        "signal",
        "azs",
        "courtyard",
        "vegetation",
        "railway",
        "water",
        "custom_model",
    }
)

VALID_ACTIONS: frozenset[str] = frozenset(
    {
        "suppress",
        "modify",
        "replace_model",
        "add",
    }
)

ALLOWED_SOURCES: frozenset[str] = frozenset(
    {
        "manual",
        "osm",
        "mapillary",
        "wikimedia_commons",
        "field_survey",
    }
)

PROHIBITED_SCRAPE_SOURCES: frozenset[str] = frozenset(
    {
        "google_street_view_extract",
        "yandex_panorama_extract",
        "yandex_panoramas_extract",
        "google_street_view",
        "yandex_panorama",
        "yandex_panoramas",
        "google_maps_extract",
        "google_maps_scrape",
        "yandex_maps_extract",
        "yandex_maps_scrape",
        "2gis_extract",
        "2gis_scrape",
        "apple_lookaround_extract",
        "bing_streetside_extract",
    }
)

_PROHIBITED_SUBSTRINGS: tuple[str, ...] = (
    "google_street_view",
    "street_view_extract",
    "streetview_extract",
    "yandex_panorama",
    "panorama_extract",
    "google_maps_scrape",
    "yandex_maps_scrape",
    "2gis_extract",
    "2gis_scrape",
    "lookaround_extract",
)

REDISTRIBUTABLE_OVERRIDE_LICENSES: frozenset[str] = frozenset(
    {
        "odbl",
        "odbl-1.0",
        "open database license 1.0 (odbl 1.0)",
        "cc0",
        "cc0-1.0",
        "cc-by-3.0",
        "cc-by-4.0",
        "cc-by-sa-3.0",
        "cc-by-sa-4.0",
        "mit",
        "apache-2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "unlicense",
        "public_domain",
        "manual_cc0",
    }
)

_PROVENANCE_FIELD_KEYS: tuple[str, ...] = (
    "source",
    "data_source",
    "texture_source",
    "geometry_source",
    "model_source",
    "scrape_source",
)


class ProhibitedOverrideSourceError(ValueError):
    """Raised when an override attempts to use a prohibited commercial scrape source."""


def _contains_prohibited_marker(value: str) -> bool:
    norm = value.strip().lower().replace("-", "_").replace(" ", "_")
    if not norm:
        return False
    if norm in PROHIBITED_SCRAPE_SOURCES:
        return True
    return any(marker in norm for marker in _PROHIBITED_SUBSTRINGS)


def guard_override_source(
    source: str,
    *,
    license_str: str = "ODbL-1.0",
    model_path: str | None = None,
    fields: Mapping[str, Any] | None = None,
    override_id: str = "<override>",
    strict: bool = True,
) -> list[str]:
    """Validate override source & provenance fields against commercial scraping rules.

    Commercial street-level imagery (e.g. Google Street View, Yandex Panoramas)
    may ONLY be mentioned in free-text ``notes`` for human visual verification,
    never as ``source``, ``license``, ``model_path``, or embedded texture/geometry
    provenance.

    Args:
        source: Declared override source identifier.
        license_str: Declared license string.
        model_path: Optional replacement 3D model path.
        fields: Optional override fields mapping.
        override_id: Identifier included in error/warning diagnostics.
        strict: When ``True`` (default), raises :class:`ProhibitedOverrideSourceError`
            (or :class:`ValueError` for unknown non-prohibited sources). When
            ``False``, emits a :class:`UserWarning` and returns warning strings.

    Returns:
        List of warning messages (empty when clean).
    """
    issues: list[str] = []
    norm_source = (source or "").strip().lower()

    if _contains_prohibited_marker(norm_source):
        issues.append(
            f"Override {override_id!r} uses prohibited scrape source {source!r}. "
            "Commercial street-level imagery (Google Street View / Yandex Panoramas) "
            "is permitted ONLY in 'notes' as a visual reference, NEVER as a dataset, "
            "model, or texture source."
        )
    elif norm_source not in ALLOWED_SOURCES:
        msg = (
            f"Override {override_id!r} has unsupported source {source!r}; "
            f"allowed sources: {sorted(ALLOWED_SOURCES)}"
        )
        if strict:
            raise ValueError(msg)
        issues.append(msg)

    if _contains_prohibited_marker(license_str):
        issues.append(
            f"Override {override_id!r} declares prohibited scrape license {license_str!r}."
        )

    if model_path and _contains_prohibited_marker(model_path):
        issues.append(
            f"Override {override_id!r} model_path {model_path!r} references a prohibited scrape source."
        )

    if fields:
        for key in _PROVENANCE_FIELD_KEYS:
            val = fields.get(key)
            if isinstance(val, str) and _contains_prohibited_marker(val):
                issues.append(
                    f"Override {override_id!r} fields[{key!r}]={val!r} references a prohibited scrape source."
                )

    if issues:
        combined = " ".join(issues)
        if strict:
            raise ProhibitedOverrideSourceError(combined)
        warnings.warn(combined, UserWarning, stacklevel=2)

    return issues


def _deterministic_negative_osm_id(override_id: str) -> int:
    """Derive a stable negative synthetic OSM ID for ``action='add'`` features."""
    digest = hashlib.sha256(override_id.encode("utf-8")).digest()
    val = int.from_bytes(digest[:6], "big") % 900_000_000 + 100_000_000
    return -val


def _normalize_fields_dict(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a JSON/YAML-friendly shallow-sorted copy of ``fields``."""
    if not raw:
        return {}
    out: dict[str, Any] = {}
    for k in sorted(raw.keys(), key=str):
        v = raw[k]
        if isinstance(v, dict):
            out[str(k)] = _normalize_fields_dict(v)
        elif isinstance(v, tuple):
            out[str(k)] = list(v)
        elif isinstance(v, np.ndarray):
            out[str(k)] = v.tolist()
        else:
            out[str(k)] = v
    return out


@dataclass(frozen=True, slots=True)
class OverrideEntry:
    """One persistent, geo-pinned world override entry.

    Attributes:
        override_id: Unique stable override key (e.g. ``"ovr_bld_way123456"``).
        target_kind: Target domain (``building|road|sign|signal|azs|courtyard|
            vegetation|railway|water|custom_model``).
        action: Edit operation (``suppress|modify|replace_model|add``).
        osm_id: Optional OSM element ID (way, node, or relation ID).
        stable_id: Optional RusNG ``WorldFeatureIR`` / scene stable identifier.
        lon: Optional WGS84 longitude in degrees east.
        lat: Optional WGS84 latitude in degrees north.
        world_xy: Optional metric world coordinates ``(x, y)`` in metres.
        radius_m: Spatial match / rebuild influence radius in metres.
        fields: Property overrides dictionary (e.g. ``{"levels": 9, "roof_shape": "flat"}``).
        model_path: Optional replacement ``.dae`` / external asset path for ``replace_model``/``add``.
        source: Vetted provenance source (``manual|osm|mapillary|wikimedia_commons|field_survey``).
        license: SPDX / open license string (e.g. ``"ODbL-1.0"``, ``"CC0-1.0"``, ``"CC-BY-SA-4.0"``).
        confidence: Author/audit confidence score in ``[0.0, 1.0]``.
        notes: Human rationale (may cite panorama URLs used strictly for visual comparison).
        author: Author handle or tool identifier.
        updated_at: ISO-8601 UTC timestamp string (e.g. ``"2026-12-19T19:00:00Z"``).
    """

    override_id: str
    target_kind: str
    action: str
    osm_id: int | None = None
    stable_id: str | None = None
    lon: float | None = None
    lat: float | None = None
    world_xy: tuple[float, float] | None = None
    radius_m: float = 15.0
    fields: dict[str, Any] = field(default_factory=dict)
    model_path: str | None = None
    source: str = "manual"
    license: str = "ODbL-1.0"
    confidence: float = 1.0
    notes: str = ""
    author: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        oid = str(self.override_id or "").strip()
        if not oid:
            raise ValueError("override_id must be a non-empty string")
        object.__setattr__(self, "override_id", oid)

        tk = str(self.target_kind or "").strip().lower()
        if tk not in VALID_TARGET_KINDS:
            raise ValueError(
                f"Override {oid!r}: invalid target_kind {self.target_kind!r}; "
                f"expected one of {sorted(VALID_TARGET_KINDS)}"
            )
        object.__setattr__(self, "target_kind", tk)

        act = str(self.action or "").strip().lower()
        if act not in VALID_ACTIONS:
            raise ValueError(
                f"Override {oid!r}: invalid action {self.action!r}; "
                f"expected one of {sorted(VALID_ACTIONS)}"
            )
        object.__setattr__(self, "action", act)

        if self.osm_id is not None:
            object.__setattr__(self, "osm_id", int(self.osm_id))

        if self.stable_id is not None:
            sid = str(self.stable_id).strip()
            object.__setattr__(self, "stable_id", sid if sid else None)

        if (self.lon is None) != (self.lat is None):
            raise ValueError(f"Override {oid!r}: lon and lat must both be set or both be None")
        if self.lon is not None and self.lat is not None:
            lon_f = float(self.lon)
            lat_f = float(self.lat)
            if not (math.isfinite(lon_f) and -180.0 <= lon_f <= 180.0):
                raise ValueError(f"Override {oid!r}: lon {lon_f} out of WGS84 range [-180, 180]")
            if not (math.isfinite(lat_f) and -90.0 <= lat_f <= 90.0):
                raise ValueError(f"Override {oid!r}: lat {lat_f} out of WGS84 range [-90, 90]")
            object.__setattr__(self, "lon", lon_f)
            object.__setattr__(self, "lat", lat_f)

        if self.world_xy is not None:
            if not isinstance(self.world_xy, (list, tuple)) or len(self.world_xy) != 2:
                raise ValueError(f"Override {oid!r}: world_xy must be a 2-element (x, y) pair")
            wx, wy = float(self.world_xy[0]), float(self.world_xy[1])
            if not (math.isfinite(wx) and math.isfinite(wy)):
                raise ValueError(f"Override {oid!r}: world_xy must contain finite coordinates")
            object.__setattr__(self, "world_xy", (wx, wy))

        if (
            self.osm_id is None
            and self.stable_id is None
            and self.lon is None
            and self.world_xy is None
        ):
            raise ValueError(
                f"Override {oid!r}: must specify at least one anchor "
                "(osm_id, stable_id, lon/lat, or world_xy)"
            )

        rad = float(self.radius_m)
        if not math.isfinite(rad) or rad < 0.0:
            raise ValueError(f"Override {oid!r}: radius_m must be finite and >= 0, got {self.radius_m!r}")
        object.__setattr__(self, "radius_m", rad)

        if not isinstance(self.fields, Mapping):
            raise ValueError(f"Override {oid!r}: fields must be a mapping")
        norm_fields = _normalize_fields_dict(self.fields)
        object.__setattr__(self, "fields", norm_fields)

        mpath = str(self.model_path).strip() if self.model_path is not None else ""
        object.__setattr__(self, "model_path", mpath if mpath else None)

        if act == "replace_model" and not self.model_path and not norm_fields.get("model_path"):
            raise ValueError(f"Override {oid!r}: action 'replace_model' requires model_path")

        lic = str(self.license or "").strip()
        if not lic:
            raise ValueError(f"Override {oid!r}: license must be a non-empty string")
        object.__setattr__(self, "license", lic)

        src = str(self.source or "").strip().lower()
        guard_override_source(
            src,
            license_str=lic,
            model_path=self.model_path,
            fields=norm_fields,
            override_id=oid,
            strict=True,
        )
        object.__setattr__(self, "source", src)

        conf = float(self.confidence)
        if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
            raise ValueError(f"Override {oid!r}: confidence must be within [0.0, 1.0], got {self.confidence!r}")
        object.__setattr__(self, "confidence", conf)

        object.__setattr__(self, "notes", str(self.notes or ""))
        object.__setattr__(self, "author", str(self.author or "").strip())
        object.__setattr__(self, "updated_at", str(self.updated_at or "").strip())

    # --------------------------------------------------------- coordinates

    @property
    def is_redistributable(self) -> bool:
        """Return ``True`` when ``license`` is an open redistributable license."""
        return self.license.strip().lower() in REDISTRIBUTABLE_OVERRIDE_LICENSES

    def resolve_world_xy(
        self,
        projection: RegionProjection | None = None,
    ) -> tuple[float, float] | None:
        """Return ``(x, y)`` world metres, projecting ``(lon, lat)`` when needed."""
        if self.world_xy is not None:
            return self.world_xy
        if self.lon is not None and self.lat is not None and projection is not None:
            wx, wy = projection.geo_to_world(self.lon, self.lat)
            return (float(wx), float(wy))
        return None

    def resolve_lon_lat(
        self,
        projection: RegionProjection | None = None,
    ) -> tuple[float, float] | None:
        """Return WGS84 ``(lon, lat)`` degrees, unprojecting ``world_xy`` when needed."""
        if self.lon is not None and self.lat is not None:
            return (self.lon, self.lat)
        if self.world_xy is not None and projection is not None:
            lon, lat = projection.world_to_geo(self.world_xy[0], self.world_xy[1])
            return (float(lon), float(lat))
        return None

    def with_resolved_coords(self, projection: RegionProjection) -> OverrideEntry:
        """Return a copy with both ``(lon, lat)`` and ``world_xy`` populated."""
        lon, lat = self.lon, self.lat
        wxy = self.world_xy
        if wxy is None and lon is not None and lat is not None:
            wx, wy = projection.geo_to_world(lon, lat)
            wxy = (round(float(wx), 3), round(float(wy), 3))
        elif (lon is None or lat is None) and wxy is not None:
            g_lon, g_lat = projection.world_to_geo(wxy[0], wxy[1])
            lon, lat = round(float(g_lon), 7), round(float(g_lat), 7)
        return dataclasses.replace(self, lon=lon, lat=lat, world_xy=wxy)

    def affected_chunks(
        self,
        chunk_size_m: float = 500.0,
        projection: RegionProjection | None = None,
    ) -> list[tuple[int, int]]:
        """Return sorted ``(ix, iy)`` sector chunk keys overlapped by this override."""
        if chunk_size_m <= 0.0 or not math.isfinite(chunk_size_m):
            raise ValueError(f"chunk_size_m must be positive, got {chunk_size_m!r}")
        wxy = self.resolve_world_xy(projection)
        if wxy is None:
            return []
        wx, wy = wxy
        r = max(self.radius_m, 0.0)
        ix_min = math.floor((wx - r) / chunk_size_m)
        ix_max = math.floor((wx + r) / chunk_size_m)
        iy_min = math.floor((wy - r) / chunk_size_m)
        iy_max = math.floor((wy + r) / chunk_size_m)
        return [
            (ix, iy)
            for ix in range(ix_min, ix_max + 1)
            for iy in range(iy_min, iy_max + 1)
        ]

    # --------------------------------------------------------- serialization

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a canonical, deterministic dictionary."""
        doc: dict[str, Any] = {
            "override_id": self.override_id,
            "target_kind": self.target_kind,
            "action": self.action,
        }
        if self.osm_id is not None:
            doc["osm_id"] = self.osm_id
        if self.stable_id is not None:
            doc["stable_id"] = self.stable_id
        if self.lon is not None and self.lat is not None:
            doc["lon"] = round(self.lon, 7)
            doc["lat"] = round(self.lat, 7)
        if self.world_xy is not None:
            doc["world_xy"] = [round(self.world_xy[0], 3), round(self.world_xy[1], 3)]
        doc["radius_m"] = round(self.radius_m, 3)
        doc["fields"] = _normalize_fields_dict(self.fields)
        if self.model_path is not None:
            doc["model_path"] = self.model_path
        doc["source"] = self.source
        doc["license"] = self.license
        doc["confidence"] = round(self.confidence, 4)
        doc["notes"] = self.notes
        doc["author"] = self.author
        doc["updated_at"] = self.updated_at
        return doc

    def to_yaml_snippet(self) -> str:
        """Render a ready-to-paste YAML list item snippet for ``configs/overrides/<level>.yaml``."""
        return yaml.safe_dump(
            [self.to_dict()],
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OverrideEntry:
        """Construct and validate an :class:`OverrideEntry` from a parsed dict."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Override entry must be a mapping, got {type(data).__name__}")
        raw_wxy = data.get("world_xy")
        wxy: tuple[float, float] | None = None
        if raw_wxy is not None:
            if not isinstance(raw_wxy, (list, tuple)) or len(raw_wxy) != 2:
                raise ValueError(f"world_xy must be [x, y], got {raw_wxy!r}")
            wxy = (float(raw_wxy[0]), float(raw_wxy[1]))
        return cls(
            override_id=str(data["override_id"]),
            target_kind=str(data["target_kind"]),
            action=str(data["action"]),
            osm_id=(None if data.get("osm_id") is None else int(data["osm_id"])),
            stable_id=(None if data.get("stable_id") is None else str(data["stable_id"])),
            lon=(None if data.get("lon") is None else float(data["lon"])),
            lat=(None if data.get("lat") is None else float(data["lat"])),
            world_xy=wxy,
            radius_m=float(data.get("radius_m", 15.0)),
            fields=dict(data.get("fields") or {}),
            model_path=(None if data.get("model_path") is None else str(data["model_path"])),
            source=str(data.get("source", "manual")),
            license=str(data.get("license", "ODbL-1.0")),
            confidence=float(data.get("confidence", 1.0)),
            notes=str(data.get("notes", "")),
            author=str(data.get("author", "")),
            updated_at=str(data.get("updated_at", "")),
        )


# --------------------------------------------------------------------------- #
# OverrideStore
# --------------------------------------------------------------------------- #


class OverrideStore:
    """Deterministic collection of persistent geographic overrides for a level.

    Supports YAML and JSON persistence (``configs/overrides/<level_id>.yaml``),
    fast lookup by ``osm_id``, ``stable_id``, or spatial radius/bbox, clean
    deduplicating merges, and affected spatial chunk key calculation for
    incremental world rebuilds.
    """

    def __init__(
        self,
        level_id: str = "default",
        entries: Iterable[OverrideEntry] = (),
        *,
        schema_version: str = OVERRIDE_SCHEMA_VERSION,
    ) -> None:
        self.level_id = str(level_id or "default").strip()
        self.schema_version = schema_version
        self._entries: dict[str, OverrideEntry] = {}
        for entry in entries:
            self.add(entry)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        for oid in sorted(self._entries):
            yield self._entries[oid]

    def __contains__(self, override_id: object) -> bool:
        return isinstance(override_id, str) and override_id in self._entries

    @property
    def entries(self) -> tuple[OverrideEntry, ...]:
        """All entries in deterministic ``override_id`` order."""
        return tuple(self._entries[k] for k in sorted(self._entries))

    def get(self, override_id: str) -> OverrideEntry | None:
        """Return the entry with ``override_id``, or ``None``."""
        return self._entries.get(override_id)

    def add(self, entry: OverrideEntry, *, replace_existing: bool = True) -> None:
        """Insert or update an :class:`OverrideEntry`."""
        if not isinstance(entry, OverrideEntry):
            raise TypeError(f"Expected OverrideEntry, got {type(entry).__name__}")
        if entry.override_id in self._entries and not replace_existing:
            raise ValueError(f"Duplicate override_id {entry.override_id!r}")
        self._entries[entry.override_id] = entry

    def remove(self, override_id: str) -> OverrideEntry | None:
        """Remove and return the entry for ``override_id``, if present."""
        return self._entries.pop(override_id, None)

    # --------------------------------------------------------------- lookups

    def lookup_by_osm_id(
        self,
        osm_id: int,
        *,
        target_kind: str | None = None,
    ) -> list[OverrideEntry]:
        """Return all overrides targeting ``osm_id`` (optionally filtered by ``target_kind``)."""
        oid_int = int(osm_id)
        kind_norm = target_kind.strip().lower() if target_kind else None
        return [
            e
            for e in self
            if e.osm_id == oid_int and (kind_norm is None or e.target_kind == kind_norm)
        ]

    def lookup_by_stable_id(
        self,
        stable_id: str,
        *,
        target_kind: str | None = None,
    ) -> list[OverrideEntry]:
        """Return all overrides targeting ``stable_id`` (optionally filtered by ``target_kind``)."""
        sid = stable_id.strip()
        kind_norm = target_kind.strip().lower() if target_kind else None
        return [
            e
            for e in self
            if e.stable_id == sid and (kind_norm is None or e.target_kind == kind_norm)
        ]

    def lookup_spatial(
        self,
        *,
        lon: float | None = None,
        lat: float | None = None,
        world_xy: tuple[float, float] | None = None,
        radius_m: float = 0.0,
        bbox_world: tuple[float, float, float, float] | None = None,
        bbox_geo: BBox | tuple[float, float, float, float] | None = None,
        target_kind: str | None = None,
        projection: RegionProjection | None = None,
    ) -> list[OverrideEntry]:
        """Query overrides intersecting a point+radius or bounding box.

        Supports querying in either WGS84 ``(lon, lat)`` or metric ``world_xy``
        via ``projection``, as well as ``bbox_world=(min_x, min_y, max_x, max_y)``
        or ``bbox_geo=BBox(west, south, east, north)``.
        """
        kind_norm = target_kind.strip().lower() if target_kind else None
        q_rad = max(float(radius_m), 0.0)

        q_wxy = world_xy
        if q_wxy is None and lon is not None and lat is not None and projection is not None:
            q_wxy = projection.geo_to_world(lon, lat)

        geo_box: BBox | None = None
        if isinstance(bbox_geo, BBox):
            geo_box = bbox_geo
        elif bbox_geo is not None:
            geo_box = BBox.from_config(bbox_geo)

        matches: list[OverrideEntry] = []
        for e in self:
            if kind_norm is not None and e.target_kind != kind_norm:
                continue

            if bbox_world is not None:
                e_wxy = e.resolve_world_xy(projection)
                if e_wxy is None:
                    continue
                min_x, min_y, max_x, max_y = bbox_world
                r = e.radius_m
                if (
                    min_x - r <= e_wxy[0] <= max_x + r
                    and min_y - r <= e_wxy[1] <= max_y + r
                ):
                    matches.append(e)
                continue

            if geo_box is not None:
                e_geo = e.resolve_lon_lat(projection)
                if e_geo is None:
                    continue
                # Expand degree margin conservatively by radius_m (~111 km/deg lat, cos(lat) lon)
                lat_margin = e.radius_m / 111_000.0
                cos_lat = max(math.cos(math.radians(e_geo[1])), 0.1)
                lon_margin = e.radius_m / (111_000.0 * cos_lat)
                if (
                    geo_box.west - lon_margin <= e_geo[0] <= geo_box.east + lon_margin
                    and geo_box.south - lat_margin <= e_geo[1] <= geo_box.north + lat_margin
                ):
                    matches.append(e)
                continue

            # Point + radius query
            if q_wxy is not None:
                e_wxy = e.resolve_world_xy(projection)
                if e_wxy is not None:
                    dist = math.hypot(e_wxy[0] - q_wxy[0], e_wxy[1] - q_wxy[1])
                    if dist <= q_rad + e.radius_m + 1e-6:
                        matches.append(e)
                    continue

            if lon is not None and lat is not None:
                e_geo = e.resolve_lon_lat(projection)
                if e_geo is not None:
                    dist = geodesic_distance_m(lon, lat, e_geo[0], e_geo[1])
                    if dist <= q_rad + e.radius_m + 1e-6:
                        matches.append(e)
                    continue

        return matches

    # ------------------------------------------------- merge & deduplication

    @staticmethod
    def _logical_target_key(entry: OverrideEntry) -> tuple[str, int | None, str | None] | None:
        if entry.osm_id is not None or entry.stable_id is not None:
            return (entry.target_kind, entry.osm_id, entry.stable_id)
        return None

    @staticmethod
    def _merge_pair(older: OverrideEntry, newer: OverrideEntry) -> OverrideEntry:
        """Merge two entries targeting the same entity, preserving field edits when both modify."""
        if older.action == "modify" and newer.action == "modify":
            merged_fields = dict(older.fields)
            merged_fields.update(newer.fields)
            return dataclasses.replace(
                newer,
                osm_id=(newer.osm_id if newer.osm_id is not None else older.osm_id),
                stable_id=(newer.stable_id if newer.stable_id is not None else older.stable_id),
                lon=(newer.lon if newer.lon is not None else older.lon),
                lat=(newer.lat if newer.lat is not None else older.lat),
                world_xy=(newer.world_xy if newer.world_xy is not None else older.world_xy),
                fields=merged_fields,
            )
        return newer

    def merge(
        self,
        other: OverrideStore | Iterable[OverrideEntry],
        *,
        prefer_newer: bool = True,
    ) -> OverrideStore:
        """Return a new :class:`OverrideStore` cleanly merging & deduplicating ``self`` and ``other``.

        Deduplication rules:
        1. Entries sharing the exact ``override_id`` are merged; when ``prefer_newer``
           is True, ISO-8601 ``updated_at`` timestamps decide the winner (ties go
           to ``other``), and ``modify`` field dicts are combined cleanly.
        2. Entries with different ``override_id``s but targeting the exact same
           ``(target_kind, osm_id, stable_id)`` anchor are deduplicated so stale
           conflicting edits never accumulate across audit sessions.
        """
        incoming = list(other) if not isinstance(other, OverrideStore) else list(other.entries)
        by_id: dict[str, OverrideEntry] = dict(self._entries)
        target_to_id: dict[tuple[str, int | None, str | None], str] = {}

        for oid, ent in by_id.items():
            tkey = self._logical_target_key(ent)
            if tkey is not None:
                target_to_id[tkey] = oid

        for inc in incoming:
            existing_id: str | None = None
            if inc.override_id in by_id:
                existing_id = inc.override_id
            else:
                tkey = self._logical_target_key(inc)
                if tkey is not None and tkey in target_to_id:
                    existing_id = target_to_id[tkey]

            if existing_id is None:
                by_id[inc.override_id] = inc
                tkey = self._logical_target_key(inc)
                if tkey is not None:
                    target_to_id[tkey] = inc.override_id
                continue

            cur = by_id[existing_id]
            if prefer_newer and cur.updated_at and inc.updated_at and cur.updated_at > inc.updated_at:
                merged = self._merge_pair(inc, cur)
            else:
                merged = self._merge_pair(cur, inc)

            if existing_id != merged.override_id:
                del by_id[existing_id]
            by_id[merged.override_id] = merged
            tkey = self._logical_target_key(merged)
            if tkey is not None:
                target_to_id[tkey] = merged.override_id

        return OverrideStore(
            level_id=self.level_id,
            entries=by_id.values(),
            schema_version=self.schema_version,
        )

    # ------------------------------------------ incremental rebuild planning

    def affected_chunks(
        self,
        chunk_size_m: float = 500.0,
        *,
        projection: RegionProjection | None = None,
        target_kinds: Collection[str] | None = None,
        previous: OverrideStore | None = None,
    ) -> list[tuple[int, int]]:
        """Compute sorted ``(ix, iy)`` sector chunk keys requiring rebuild.

        Matches the spatial chunk grid ``(floor(x / chunk_size_m), floor(y / chunk_size_m))``
        used by ``buildings/export.py`` and ``roads/railways.py``.

        Args:
            chunk_size_m: Spatial sector chunk edge length in metres (e.g. ``500.0``).
            projection: Optional :class:`RegionProjection` to project WGS84-only entries.
            target_kinds: Optional subset of ``target_kind`` values to consider.
            previous: Optional baseline :class:`OverrideStore`. When supplied,
                only entries added, removed, or modified relative to ``previous``
                contribute their old and new chunk footprints!

        Returns:
            Sorted list of unique ``(ix, iy)`` chunk coordinate tuples.
        """
        if chunk_size_m <= 0.0 or not math.isfinite(chunk_size_m):
            raise ValueError(f"chunk_size_m must be positive, got {chunk_size_m!r}")

        allowed_kinds = (
            {k.strip().lower() for k in target_kinds}
            if target_kinds is not None
            else None
        )

        candidates: list[OverrideEntry] = []
        if previous is None:
            candidates = list(self)
        else:
            all_ids = set(self._entries) | set(previous._entries)
            for oid in sorted(all_ids):
                cur_e = self._entries.get(oid)
                prev_e = previous._entries.get(oid)
                if cur_e is None and prev_e is not None:
                    candidates.append(prev_e)
                elif prev_e is None and cur_e is not None:
                    candidates.append(cur_e)
                elif cur_e is not None and prev_e is not None and cur_e.to_dict() != prev_e.to_dict():
                    candidates.append(prev_e)
                    candidates.append(cur_e)

        chunks: set[tuple[int, int]] = set()
        for entry in candidates:
            if allowed_kinds is not None and entry.target_kind not in allowed_kinds:
                continue
            chunks.update(entry.affected_chunks(chunk_size_m, projection=projection))

        return sorted(chunks)

    # ------------------------------------------ provenance & legacy bridges

    def to_legacy_local_overrides(self) -> dict[str, Any]:
        """Convert building/yard entries into the legacy ``local_overrides`` dict format.

        Allows existing ``export_buildings(..., local_overrides=...)`` and
        ``export_urban_dressing(..., local_overrides=...)`` hooks to consume
        ``OverrideStore`` without changing their signatures.
        """
        suppressed_ids: list[int] = []
        building_overrides: dict[str, dict[str, Any]] = {}
        excluded_yard_ids: list[int] = []

        for e in self:
            if e.target_kind == "building" and e.osm_id is not None:
                if e.action in {"suppress", "replace_model"}:
                    suppressed_ids.append(e.osm_id)
                elif e.action == "modify":
                    building_overrides[str(e.osm_id)] = dict(e.fields)
                    if e.fields.get("skip_yard"):
                        excluded_yard_ids.append(e.osm_id)
            elif e.target_kind == "courtyard" and e.action == "suppress" and e.osm_id is not None:
                excluded_yard_ids.append(e.osm_id)

        return {
            "excluded_building_ids": sorted(set(suppressed_ids)),
            "suppressed_osm_ids": sorted(set(suppressed_ids)),
            "building_overrides": building_overrides,
            "excluded_yard_ids": sorted(set(excluded_yard_ids)),
        }

    def get_model_replacements(
        self,
        *,
        target_kind: str | None = None,
    ) -> list[OverrideEntry]:
        """Return all ``replace_model`` and custom-model ``add`` entries."""
        kind_norm = target_kind.strip().lower() if target_kind else None
        return [
            e
            for e in self
            if (e.action == "replace_model" or (e.action == "add" and e.model_path is not None))
            and (kind_norm is None or e.target_kind == kind_norm)
        ]

    def build_attribution_source_entry(self) -> dict[str, Any]:
        """Format an ``extra_sources`` record compatible with :mod:`ivanovo2beam.provenance`."""
        by_source: dict[str, int] = {}
        licenses: set[str] = set()
        all_redist = True
        for e in self:
            by_source[e.source] = by_source.get(e.source, 0) + 1
            licenses.add(e.license)
            if not e.is_redistributable:
                all_redist = False
        return {
            "id": "geographic_overrides",
            "name": f"RusNG Persistent Geographic Overrides ({self.level_id})",
            "schema_version": self.schema_version,
            "entry_count": len(self),
            "redistributable": all_redist,
            "sources_breakdown": dict(sorted(by_source.items())),
            "licenses": sorted(licenses),
        }

    # --------------------------------------------------------- load / save

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full store to a deterministic dictionary."""
        return {
            "schema": self.schema_version,
            "level_id": self.level_id,
            "overrides": [e.to_dict() for e in self],
        }

    def save(self, path: Path | str) -> Path:
        """Write deterministic YAML (``.yaml``/``.yml``) or JSON (``.json``) to ``path``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        suffix = target.suffix.lower()
        if suffix == ".json":
            content = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        else:
            header = (
                f"# RusNG Persistent Geographic Overrides — level: {self.level_id}\n"
                "# Allowed sources: manual, osm, mapillary, wikimedia_commons, field_survey.\n"
                "# NOTE: Commercial street-level views (Google Street View / Yandex Panoramas)\n"
                "# may ONLY be cited in 'notes' for visual verification, NEVER as 'source'!\n"
            )
            body = yaml.safe_dump(
                payload,
                sort_keys=False,
                allow_unicode=True,
                default_flow_style=False,
            )
            content = header + body
        target.write_text(content, encoding="utf-8")
        return target

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        default_level_id: str = "default",
        projection: RegionProjection | None = None,
    ) -> OverrideStore:
        """Construct an :class:`OverrideStore` from a parsed YAML/JSON mapping.

        Also supports upgrading legacy ``excluded_building_ids`` /
        ``building_overrides`` mappings smoothly.
        """
        if not isinstance(raw, Mapping):
            raise ValueError(f"Override store document must be a mapping, got {type(raw).__name__}")

        level_id = str(raw.get("level_id") or default_level_id)
        schema = str(raw.get("schema") or OVERRIDE_SCHEMA_VERSION)
        entries: list[OverrideEntry] = []

        raw_list = raw.get("overrides")
        if raw_list is not None:
            if not isinstance(raw_list, list):
                raise ValueError("'overrides' must be a list of override mappings")
            for item in raw_list:
                entry = OverrideEntry.from_dict(item)
                if projection is not None:
                    entry = entry.with_resolved_coords(projection)
                entries.append(entry)

        # Legacy local_overrides compatibility upgrade
        for sup_oid in raw.get("excluded_building_ids") or raw.get("suppressed_osm_ids") or ():
            oid_int = int(sup_oid)
            entries.append(
                OverrideEntry(
                    override_id=f"legacy_suppress_bld_{oid_int}",
                    target_kind="building",
                    action="suppress",
                    osm_id=oid_int,
                    source="manual",
                    license="ODbL-1.0",
                )
            )
        legacy_bld_ovr = raw.get("building_overrides")
        if isinstance(legacy_bld_ovr, Mapping):
            for k_oid, f_dict in sorted(legacy_bld_ovr.items(), key=lambda kv: str(kv[0])):
                if isinstance(f_dict, Mapping):
                    oid_int = int(k_oid)
                    entries.append(
                        OverrideEntry(
                            override_id=f"legacy_modify_bld_{oid_int}",
                            target_kind="building",
                            action="modify",
                            osm_id=oid_int,
                            fields=dict(f_dict),
                            source="manual",
                            license="ODbL-1.0",
                        )
                    )

        return cls(level_id=level_id, entries=entries, schema_version=schema)

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        projection: RegionProjection | None = None,
    ) -> OverrideStore:
        """Load and validate an :class:`OverrideStore` from a YAML or JSON file."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Override file not found: {file_path}")
        text = file_path.read_text(encoding="utf-8")
        parsed = json.loads(text) if file_path.suffix.lower() == ".json" else yaml.safe_load(text)
        if parsed is None:
            return cls(level_id=file_path.stem)
        if not isinstance(parsed, Mapping):
            raise ValueError(f"{file_path}: top-level document must be a mapping")
        return cls.from_dict(
            parsed,
            default_level_id=file_path.stem,
            projection=projection,
        )

    @classmethod
    def load_for_level(
        cls,
        root: Path | str,
        level_id: str,
        *,
        projection: RegionProjection | None = None,
    ) -> OverrideStore:
        """Load ``configs/overrides/<level_id>.(yaml|yml|json)`` if present, else empty store."""
        ovr_dir = Path(root) / "configs" / "overrides"
        for ext in (".yaml", ".yml", ".json"):
            candidate = ovr_dir / f"{level_id}{ext}"
            if candidate.is_file():
                return cls.load(candidate, projection=projection)
        return cls(level_id=level_id)


# --------------------------------------------------------------------------- #
# Regeneration-Safe Application Helpers (Buildings & Roads)
# --------------------------------------------------------------------------- #


def _matches_building(
    b: BuildingFootprint,
    entry: OverrideEntry,
    projection: RegionProjection | None,
) -> bool:
    """Return True if ``entry`` targets ``BuildingFootprint`` ``b``."""
    if entry.osm_id is not None:
        if int(b.osm_id) == entry.osm_id:
            return True
        return b.source_relation_id is not None and int(b.source_relation_id) == entry.osm_id

    if entry.stable_id is not None:
        candidates = {
            f"building:way/{b.osm_id}",
            f"building:relation/{b.osm_id}",
            f"building:{b.osm_id}",
            f"way/{b.osm_id}",
            f"way{b.osm_id}",
            str(b.osm_id),
        }
        if b.source_relation_id is not None:
            candidates.add(f"building:relation/{b.source_relation_id}")
            candidates.add(f"relation/{b.source_relation_id}")
        b_sid = b.tags.get("rusng:stable_id")
        if b_sid:
            candidates.add(b_sid)
        return entry.stable_id in candidates

    # Pure spatial match when neither osm_id nor stable_id is pinned
    e_wxy = entry.resolve_world_xy(projection)
    if e_wxy is None:
        return False
    cx, cy = b.centroid
    return math.hypot(cx - e_wxy[0], cy - e_wxy[1]) <= entry.radius_m + 1e-6


def _apply_modify_to_building(
    b: BuildingFootprint,
    entry: OverrideEntry,
) -> BuildingFootprint:
    """Return a modified copy of :class:`BuildingFootprint` ``b``."""
    f = entry.fields
    new_tags = dict(b.tags)
    if isinstance(f.get("tags"), Mapping):
        for tk, tv in f["tags"].items():
            new_tags[str(tk)] = str(tv)
    new_tags["rusng:override_id"] = entry.override_id

    klass = str(f.get("klass", b.klass))
    b_cls = BUILDING_CLASSES.get(klass) or building_class_for(klass)

    levels = float(f["levels"]) if "levels" in f else b.levels
    if "height_m" in f:
        height_m = float(f["height_m"])
        height_source = str(f.get("height_source", "override"))
    elif "levels" in f:
        height_m = b_cls.height_for_levels(levels)
        height_source = str(f.get("height_source", "override"))
    else:
        height_m = b.height_m
        height_source = str(f.get("height_source", b.height_source))

    roof_shape = str(f["roof_shape"]) if "roof_shape" in f and f["roof_shape"] is not None else b.roof_shape
    roof_height_m = (
        float(f["roof_height_m"])
        if "roof_height_m" in f and f["roof_height_m"] is not None
        else b.roof_height_m
    )
    material = str(f["material"]) if "material" in f and f["material"] is not None else b.material
    name = str(f.get("name", b.name))

    # Sync key architectural tags so downstream grammar classification honors overrides!
    if "levels" in f:
        new_tags["building:levels"] = str(levels)
    if "height_m" in f:
        new_tags["height"] = f"{height_m:.2f}"
    if "roof_shape" in f and roof_shape is not None:
        new_tags["roof:shape"] = roof_shape
    if "material" in f and material is not None:
        new_tags["building:material"] = material
    if "name" in f:
        new_tags["name"] = name
    if "building_colour" in f and f["building_colour"] is not None:
        new_tags["building:colour"] = str(f["building_colour"])
    if "roof_colour" in f and f["roof_colour"] is not None:
        new_tags["roof:colour"] = str(f["roof_colour"])

    return dataclasses.replace(
        b,
        klass=klass,
        height_m=height_m,
        levels=levels,
        name=name,
        height_source=height_source,
        min_height_m=float(f.get("min_height_m", b.min_height_m)),
        roof_shape=roof_shape,
        roof_height_m=roof_height_m,
        material=material,
        building_tag=str(f.get("building_tag", b.building_tag)),
        roof_material=(
            str(f["roof_material"])
            if "roof_material" in f and f["roof_material"] is not None
            else b.roof_material
        ),
        building_colour=(
            str(f["building_colour"])
            if "building_colour" in f and f["building_colour"] is not None
            else b.building_colour
        ),
        roof_colour=(
            str(f["roof_colour"])
            if "roof_colour" in f and f["roof_colour"] is not None
            else b.roof_colour
        ),
        shop=str(f.get("shop", b.shop)),
        amenity=str(f.get("amenity", b.amenity)),
        industrial=str(f.get("industrial", b.industrial)),
        man_made=str(f.get("man_made", b.man_made)),
        historic=str(f.get("historic", b.historic)),
        landuse_zone=str(f.get("landuse_zone", b.landuse_zone)),
        religion=str(f.get("religion", b.religion)),
        denomination=str(f.get("denomination", b.denomination)),
        tags=new_tags,
    )


def _synthesize_added_building(
    entry: OverrideEntry,
    projection: RegionProjection | None,
) -> BuildingFootprint | None:
    """Construct a synthetic :class:`BuildingFootprint` for ``action='add'``."""
    f = entry.fields
    ring_arr: np.ndarray | None = None

    if "ring" in f and isinstance(f["ring"], Sequence) and len(f["ring"]) >= 3:
        pts = np.asarray(f["ring"], dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] >= 2:
            pts = pts[:, :2]
            if not np.array_equal(pts[0], pts[-1]):
                pts = np.vstack([pts, pts[0]])
            ring_arr = pts
    elif (
        "ring_lonlat" in f
        and projection is not None
        and isinstance(f["ring_lonlat"], Sequence)
        and len(f["ring_lonlat"]) >= 3
    ):
        coords = np.asarray(f["ring_lonlat"], dtype=np.float64)
        xs, ys = projection.geo_to_world_array(coords[:, 0], coords[:, 1])
        pts = np.column_stack([xs, ys])
        if not np.array_equal(pts[0], pts[-1]):
            pts = np.vstack([pts, pts[0]])
        ring_arr = pts
    else:
        wxy = entry.resolve_world_xy(projection)
        if wxy is None:
            return None
        cx, cy = wxy
        w_half = float(f.get("width_m", 12.0)) * 0.5
        d_half = float(f.get("depth_m", 10.0)) * 0.5
        yaw = math.radians(float(f.get("heading_deg", 0.0)))
        cos_a, sin_a = math.cos(yaw), math.sin(yaw)
        local = [(-w_half, -d_half), (w_half, -d_half), (w_half, d_half), (-w_half, d_half)]
        world_pts = [
            [cx + lx * cos_a - ly * sin_a, cy + lx * sin_a + ly * cos_a]
            for lx, ly in local
        ]
        world_pts.append(world_pts[0])
        ring_arr = np.asarray(world_pts, dtype=np.float64)

    poly = Polygon(ring_arr)
    area_m2 = float(abs(poly.area)) if poly.is_valid else 120.0
    klass = str(f.get("klass", "yes"))
    b_cls = BUILDING_CLASSES.get(klass) or building_class_for(klass)
    levels = float(f.get("levels", b_cls.levels))
    height_m = float(f["height_m"]) if "height_m" in f else b_cls.height_for_levels(levels)
    osm_id = entry.osm_id if entry.osm_id is not None else _deterministic_negative_osm_id(entry.override_id)

    tags: dict[str, str] = {"building": str(f.get("building_tag", klass)), "rusng:override_id": entry.override_id}
    if entry.stable_id:
        tags["rusng:stable_id"] = entry.stable_id
    if isinstance(f.get("tags"), Mapping):
        for tk, tv in f["tags"].items():
            tags[str(tk)] = str(tv)

    return BuildingFootprint(
        osm_id=osm_id,
        ring=ring_arr,
        klass=klass,
        height_m=height_m,
        levels=levels,
        name=str(f.get("name", "")),
        area_m2=area_m2,
        height_source="override",
        min_height_m=float(f.get("min_height_m", 0.0)),
        roof_shape=(str(f["roof_shape"]) if f.get("roof_shape") is not None else b_cls.roof),
        roof_height_m=(float(f["roof_height_m"]) if f.get("roof_height_m") is not None else None),
        material=(str(f["material"]) if f.get("material") is not None else None),
        building_tag=str(f.get("building_tag", klass)),
        building_colour=(str(f["building_colour"]) if f.get("building_colour") is not None else None),
        roof_colour=(str(f["roof_colour"]) if f.get("roof_colour") is not None else None),
        shop=str(f.get("shop", "")),
        amenity=str(f.get("amenity", "")),
        religion=str(f.get("religion", "")),
        denomination=str(f.get("denomination", "")),
        tags=tags,
    )


def apply_building_overrides(
    buildings: Sequence[BuildingFootprint],
    store: OverrideStore,
    projection: RegionProjection | None = None,
) -> list[BuildingFootprint]:
    """Deterministically apply building & custom-model overrides across regenerations.

    - ``suppress``: drops the matching procedural footprint.
    - ``replace_model``: drops the procedural footprint so the replacement 3D hero
      model (:meth:`OverrideStore.get_model_replacements`) renders without
      double-geometry overlap (unless ``fields.keep_procedural_footprint`` is True).
    - ``modify``: updates height, levels, roof, material, typology, and OSM tags.
    - ``add`` (for ``target_kind == "building"`` without ``model_path``): injects
      a persistent procedural building footprint.
    """
    relevant = [
        e for e in store if e.target_kind in {"building", "custom_model"}
    ]
    if not relevant:
        return list(buildings)

    suppress_entries = [
        e
        for e in relevant
        if e.action == "suppress"
        or (e.action == "replace_model" and not e.fields.get("keep_procedural_footprint", False))
    ]
    modify_entries = [e for e in relevant if e.target_kind == "building" and e.action == "modify"]
    add_entries = [
        e
        for e in relevant
        if e.target_kind == "building" and e.action == "add" and e.model_path is None
    ]

    result: list[BuildingFootprint] = []
    for b in buildings:
        if any(_matches_building(b, se, projection) for se in suppress_entries):
            continue
        cur = b
        for me in modify_entries:
            if _matches_building(cur, me, projection):
                cur = _apply_modify_to_building(cur, me)
        result.append(cur)

    for ae in add_entries:
        added = _synthesize_added_building(ae, projection)
        if added is not None:
            result.append(added)

    return result


def _matches_road(
    road: Road,
    entry: OverrideEntry,
    projection: RegionProjection | None,
) -> bool:
    """Return True if ``entry`` targets :class:`Road` ``road``."""
    if entry.osm_id is not None:
        return int(road.osm_id) == entry.osm_id

    if entry.stable_id is not None:
        candidates = {
            f"road:way/{road.osm_id}",
            f"road:{road.osm_id}",
            f"way/{road.osm_id}",
            f"way{road.osm_id}",
            str(road.osm_id),
        }
        return entry.stable_id in candidates

    e_wxy = entry.resolve_world_xy(projection)
    if e_wxy is None or road.points.shape[0] == 0:
        return False
    if road.points.shape[0] == 1:
        return math.hypot(float(road.points[0, 0]) - e_wxy[0], float(road.points[0, 1]) - e_wxy[1]) <= entry.radius_m
    line = LineString(road.points[:, :2])
    return float(line.distance(Point(e_wxy[0], e_wxy[1]))) <= entry.radius_m + 1e-6


def _resolve_override_polyline(
    fields: Mapping[str, Any],
    projection: RegionProjection | None,
) -> np.ndarray | None:
    if "points" in fields and isinstance(fields["points"], Sequence) and len(fields["points"]) >= 2:
        arr = np.asarray(fields["points"], dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2].copy()
    if (
        "points_lonlat" in fields
        and projection is not None
        and isinstance(fields["points_lonlat"], Sequence)
        and len(fields["points_lonlat"]) >= 2
    ):
        coords = np.asarray(fields["points_lonlat"], dtype=np.float64)
        xs, ys = projection.geo_to_world_array(coords[:, 0], coords[:, 1])
        return np.column_stack([xs, ys])
    return None


def _apply_modify_to_road(
    road: Road,
    entry: OverrideEntry,
    projection: RegionProjection | None,
) -> Road:
    """Return a modified copy of :class:`Road` ``road``."""
    f = entry.fields
    pts = _resolve_override_polyline(f, projection)
    highway = str(f.get("highway", road.highway)).strip().lower()
    lanes = int(f["lanes"]) if "lanes" in f else road.lanes
    width_m = float(f["width_m"]) if "width_m" in f else road.width_m

    surface = str(f.get("surface", road.surface)).strip().lower()
    if "decal_material" in f:
        decal_mat = str(f["decal_material"])
    elif "surface" in f:
        decal_mat = DECAL_MATERIALS.get(surface, road.decal_material)
    else:
        decal_mat = road.decal_material

    surface_prov = str(
        f.get("surface_provenance", "override" if "surface" in f else road.surface_provenance)
    )

    speed_raw = f.get("maxspeed_kph", f.get("speed_kph", f.get("maxspeed")))
    maxspeed_kph = float(speed_raw) if speed_raw is not None else road.maxspeed_kph

    return dataclasses.replace(
        road,
        highway=highway,
        points=(pts if pts is not None else road.points),
        width_m=width_m,
        lanes=lanes,
        surface=surface,
        oneway=bool(f["oneway"]) if "oneway" in f else road.oneway,
        bridge=bool(f["bridge"]) if "bridge" in f else road.bridge,
        tunnel=bool(f["tunnel"]) if "tunnel" in f else road.tunnel,
        layer=int(f["layer"]) if "layer" in f else road.layer,
        name=str(f["name"]) if "name" in f else road.name,
        maxspeed_kph=maxspeed_kph,
        priority=int(f["priority"]) if "priority" in f else road.priority,
        drivable=bool(f["drivable"]) if "drivable" in f else road.drivable,
        material_key=str(f["material_key"]) if "material_key" in f else road.material_key,
        decal_material=decal_mat,
        access=str(f["access"]) if "access" in f else road.access,
        service=str(f["service"]) if "service" in f else road.service,
        surface_provenance=surface_prov,
    )


def _synthesize_added_road(
    entry: OverrideEntry,
    projection: RegionProjection | None,
) -> Road | None:
    """Construct a synthetic :class:`Road` for ``action='add'``."""
    f = entry.fields
    pts = _resolve_override_polyline(f, projection)
    if pts is None:
        return None
    highway = str(f.get("highway", "service")).strip().lower()
    spec = DEFAULT_ROAD_CLASSES.get(highway, DEFAULT_ROAD_CLASSES["service"])
    lanes = int(f.get("lanes", spec.lanes))
    width_m = float(f.get("width_m", spec.width_m))
    surface = str(f.get("surface", spec.surface)).strip().lower()
    decal_key = _CLASS_TO_DECAL.get(highway, "asphalt")
    decal_mat = str(f.get("decal_material", DECAL_MATERIALS.get(surface, DECAL_MATERIALS.get(decal_key, "road_asphalt_2lane"))))
    mat_key = str(f.get("material_key", "Asphalt" if surface in {"asphalt", "concrete", "paved"} else "Dirt"))
    osm_id = entry.osm_id if entry.osm_id is not None else _deterministic_negative_osm_id(entry.override_id)

    return Road(
        osm_id=osm_id,
        highway=highway,
        points=pts,
        width_m=width_m,
        lanes=lanes,
        surface=surface,
        oneway=bool(f.get("oneway", False)),
        bridge=bool(f.get("bridge", False)),
        tunnel=bool(f.get("tunnel", False)),
        layer=int(f.get("layer", 0)),
        name=str(f.get("name", "")),
        maxspeed_kph=float(f.get("maxspeed_kph", f.get("speed_kph", spec.speed_kph))),
        priority=int(f.get("priority", spec.priority)),
        drivable=bool(f.get("drivable", spec.drivable)),
        material_key=mat_key,
        decal_material=decal_mat,
        access=str(f.get("access", "")),
        service=str(f.get("service", "")),
        surface_provenance="override",
    )


def apply_road_overrides(
    roads: Sequence[Road],
    store: OverrideStore,
    projection: RegionProjection | None = None,
) -> list[Road]:
    """Deterministically apply persistent road overrides across regenerations.

    - ``suppress``: removes the matching road way from the network.
    - ``modify``: updates lanes, width, surface, oneway, speed limit, bridge/tunnel,
      drivability, name, or geometry vertices.
    - ``add``: appends a persistent manual connector/driveway road way.
    """
    relevant = [e for e in store if e.target_kind == "road"]
    if not relevant:
        return list(roads)

    suppress_entries = [e for e in relevant if e.action == "suppress"]
    modify_entries = [e for e in relevant if e.action == "modify"]
    add_entries = [e for e in relevant if e.action == "add"]

    result: list[Road] = []
    for r in roads:
        if any(_matches_road(r, se, projection) for se in suppress_entries):
            continue
        cur = r
        for me in modify_entries:
            if _matches_road(cur, me, projection):
                cur = _apply_modify_to_road(cur, me, projection)
        result.append(cur)

    for ae in add_entries:
        added = _synthesize_added_road(ae, projection)
        if added is not None:
            result.append(added)

    return result
