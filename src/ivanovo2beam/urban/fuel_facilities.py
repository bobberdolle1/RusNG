"""Unified AZS (fuel station) facility model, suppression zones & BeamNG 0.41 export.

Provides:
1. Extensible facility registry (``FacilityKind``: ``fuel``, plus future stubs
   ``sto``, ``parking``, ``garage``, ``ev_charger``, ``carwash``).
2. Reusable pre-building extraction & suppression helpers so ``build.py`` can run
   :func:`extract_fuel_station_sites` and :func:`compute_azs_suppression_zones`
   **before** ``export_buildings()``:
   - Suppresses overlapping ``amenity=fuel`` buildings.
   - Suppresses ``building=roof`` / ``building=canopy`` within ``~22 m`` of any
     fuel node/way.
   - Suppresses small low-rise structures (``<= 600 m²``, ``<= 2`` levels)
     overlapping the pump forecourt/canopy clear zone.
   - Preserves real exterior OSM shop/operator buildings outside the pump zone
     so no duplicate procedural kiosk is emitted.
3. Native BeamNG 0.41 working fuel station emission:
   - ``levels/<id>/facilities/rusng_fuel.facilities.json`` (North Cascades 0.41
     ``gasStations`` schema with ``energyTypes``, ``pumps``, and ``prices``).
   - ``BeamNGGameplayArea`` (oriented pump lane box ``5.5 x 2.8 x 3.0 m``,
     strictly clear of pump island collision) + ``BeamNGPointOfInterest`` per
     pump lane under ``level_objects/fuel_stations``.
   - Level-scoped Lua hook ``lua/ge/extensions/rusng_<safe_level>_fuel.lua``
     registering ``onGetRawPoiListForLevel`` via native
     ``freeroam_gasStations.formatGasStationPoi``. **Never mutates any global
     BeamNG user setting.**
4. Night-lighting authoring helpers aligned with ``beamng/night_lighting.py``
   contract #13 (``rusng_azs_light_*`` downlights and ``rusng_azs_lit_*``
   emissive canopy/pylon fascia).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from ivanovo2beam.beamng.level import stable_uuid
from ivanovo2beam.beamng.night_lighting import (
    make_lit_tsstatic_fields,
    make_night_light_object,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable, Sequence

#: Default fuel types supported by RusNG AZS stations.
DEFAULT_ENERGY_TYPES: tuple[str, ...] = ("gasoline", "diesel")

#: Default Russian ruble baseline fuel prices (for BeamNG 0.41 ``prices`` map).
DEFAULT_FUEL_PRICES: dict[str, dict[str, Any]] = {
    "gasoline": {
        "priceBaseline": 59.80,
        "priceRandomnessGain": 0.05,
        "priceRandomnessBias": 0.1,
    },
    "diesel": {
        "priceBaseline": 66.40,
        "priceRandomnessGain": 0.05,
        "priceRandomnessBias": 0.1,
    },
}

#: Standard BeamNG 0.41 parent SimGroup name for fuel station gameplay nodes.
FUEL_STATIONS_GROUP: str = "fuel_stations"

#: Standard pump lane trigger box dimensions (length x width x height, meters).
PUMP_LANE_BOX_SCALE: tuple[float, float, float] = (5.5, 2.8, 3.0)

#: Default radius around any fuel node/way inside which ``building=roof|canopy`` are suppressed.
DEFAULT_ROOF_SUPPRESSION_RADIUS_M: float = 22.0

#: Default maximum footprint area for small low-rise structures inside the pump forecourt clear zone.
DEFAULT_MAX_SMALL_BLDG_AREA_M2: float = 600.0

#: Default maximum level count for small low-rise structures inside the pump forecourt clear zone.
DEFAULT_MAX_SMALL_BLDG_LEVELS: float = 2.0

#: Canonical building klass/tag values representing canopy/roof structures.
_CANOPY_BUILDING_VALUES = frozenset({"roof", "canopy", "carport"})

#: Canonical building klass/tag values eligible to act as real exterior operator shops.
_SHOP_BUILDING_VALUES = frozenset({"retail", "commercial", "service", "yes", "shop", "supermarket", "convenience"})


# ---------------------------------------------------------------------------
# Extensible Facility Type Registry
# ---------------------------------------------------------------------------


class FacilityKind(StrEnum):
    """Extensible taxonomy of road-side / urban automotive facilities."""

    FUEL = "fuel"
    STO = "sto"
    PARKING = "parking"
    GARAGE = "garage"
    EV_CHARGER = "ev_charger"
    CARWASH = "carwash"


@dataclass(frozen=True, slots=True)
class FacilitySpec:
    """Metadata descriptor for one facility type in :data:`FACILITY_REGISTRY`."""

    kind: FacilityKind
    label: str
    osm_amenity: str | None = None
    osm_landuse: str | None = None
    has_native_beamng_facility: bool = False
    implemented: bool = False
    default_clear_radius_m: float = 12.0


#: Registry of current and planned RusNG automotive facility types.
FACILITY_REGISTRY: dict[FacilityKind, FacilitySpec] = {
    FacilityKind.FUEL: FacilitySpec(
        kind=FacilityKind.FUEL,
        label="AZS Fuel Station",
        osm_amenity="fuel",
        has_native_beamng_facility=True,
        implemented=True,
        default_clear_radius_m=22.0,
    ),
    FacilityKind.STO: FacilitySpec(
        kind=FacilityKind.STO,
        label="STO Auto Repair Service",
        osm_amenity="car_repair",
        has_native_beamng_facility=False,
        implemented=False,
        default_clear_radius_m=14.0,
    ),
    FacilityKind.PARKING: FacilitySpec(
        kind=FacilityKind.PARKING,
        label="Surface Parking Lot",
        osm_amenity="parking",
        has_native_beamng_facility=False,
        implemented=False,
        default_clear_radius_m=8.0,
    ),
    FacilityKind.GARAGE: FacilitySpec(
        kind=FacilityKind.GARAGE,
        label="Garage Cooperative (GSK)",
        osm_landuse="garages",
        has_native_beamng_facility=False,
        implemented=False,
        default_clear_radius_m=10.0,
    ),
    FacilityKind.EV_CHARGER: FacilitySpec(
        kind=FacilityKind.EV_CHARGER,
        label="EV Charging Station",
        osm_amenity="charging_station",
        has_native_beamng_facility=True,
        implemented=False,
        default_clear_radius_m=6.0,
    ),
    FacilityKind.CARWASH: FacilitySpec(
        kind=FacilityKind.CARWASH,
        label="Car Wash",
        osm_amenity="car_wash",
        has_native_beamng_facility=False,
        implemented=False,
        default_clear_radius_m=12.0,
    ),
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FuelStationSite:
    """Normalized OSM/override AZS fuel station site with orientation and pump layout."""

    osm_id: int
    x: float
    y: float
    tx: float = 1.0
    ty: float = 0.0
    ax_nx: float = 0.0
    ax_ny: float = 1.0
    name: str = ""
    brand: str = ""
    operator: str = ""
    footprint_poly: Polygon | None = None
    nearest_road_pt: tuple[float, float] | None = None
    driveway_road_pts: tuple[tuple[float, float], ...] = ()
    energy_types: tuple[str, ...] = DEFAULT_ENERGY_TYPES
    source_is_way: bool = False
    kind: FacilityKind = FacilityKind.FUEL
    tags: dict[str, str] = field(default_factory=dict)

    @property
    def facility_id(self) -> str:
        """Deterministic BeamNG facility identifier for this station."""
        slug = f"n{-self.osm_id}" if self.osm_id < 0 else str(self.osm_id)
        return f"rusng_fuel_{slug}"

    @property
    def display_name(self) -> str:
        """Human-readable station name for BeamNG map/refuel UI."""
        if self.name:
            return self.name
        if self.brand:
            return f"АЗС {self.brand}"
        if self.operator:
            return f"АЗС {self.operator}"
        return "АЗС"

    @property
    def island_count(self) -> int:
        """Number of fuel dispenser islands (2-4) scaled to the station footprint."""
        if self.footprint_poly is not None:
            area = float(self.footprint_poly.area)
            if area >= 720.0:
                return 4
            if area >= 420.0:
                return 3
        return 2

    @property
    def island_offsets_m(self) -> tuple[float, ...]:
        """Longitudinal offsets (along ``tx, ty``) for each fuel dispenser island."""
        n = self.island_count
        if n == 4:
            return (-6.3, -2.1, 2.1, 6.3)
        if n == 3:
            return (-4.2, 0.0, 4.2)
        return (-2.1, 2.1)

    @property
    def canopy_half_len_m(self) -> float:
        """Canopy half-length along road tangent ``(tx, ty)``."""
        n = self.island_count
        if n == 4:
            return 9.6
        if n == 3:
            return 7.5
        return 5.4

    @property
    def canopy_half_wid_m(self) -> float:
        """Canopy half-width along outward normal ``(ax_nx, ax_ny)``."""
        return 3.0


@dataclass(frozen=True, slots=True)
class AzsSuppressionZone:
    """Pre-building suppression zone preventing duplicate OSM canopies/structures."""

    station_id: str
    osm_id: int
    center_xy: tuple[float, float]
    roof_suppression_poly: Polygon
    forecourt_clear_poly: Polygon
    canopy_core_poly: Polygon
    source_is_way: bool = False
    max_small_area_m2: float = DEFAULT_MAX_SMALL_BLDG_AREA_M2
    max_small_levels: float = DEFAULT_MAX_SMALL_BLDG_LEVELS


@dataclass(frozen=True, slots=True)
class FuelFacilitiesEmitResult:
    """Paths and counts emitted by :func:`emit_fuel_station_facilities`."""

    facilities_json_path: Path
    scene_items_path: Path
    lua_extension_path: Path
    extension_stem: str
    station_count: int
    pump_lane_count: int
    gas_stations: list[dict[str, Any]]
    scene_nodes: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Geometry Helpers
# ---------------------------------------------------------------------------


def oriented_rect_poly(
    cx: float,
    cy: float,
    tx: float,
    ty: float,
    *,
    hl: float,
    hw: float,
) -> Polygon:
    """Build an oriented rectangle polygon centered at ``(cx, cy)``."""
    nx, ny = -ty, tx
    return Polygon(
        [
            (cx - tx * hl - nx * hw, cy - ty * hl - ny * hw),
            (cx + tx * hl - nx * hw, cy + ty * hl - ny * hw),
            (cx + tx * hl + nx * hw, cy + ty * hl + ny * hw),
            (cx - tx * hl + nx * hw, cy - ty * hl + ny * hw),
        ]
    )


def _in_bounds(
    x: float,
    y: float,
    bounds: tuple[float, float, float, float] | None,
    *,
    margin: float = 0.0,
) -> bool:
    if bounds is None:
        return True
    xmin, ymin, xmax, ymax = bounds
    return (xmin + margin) <= x <= (xmax - margin) and (ymin + margin) <= y <= (ymax - margin)


def _extract_road_lines(roads: Sequence[Any] | None) -> list[tuple[LineString, float]]:
    lines: list[tuple[LineString, float]] = []
    if not roads:
        return lines
    for item in roads:
        if item is None:
            continue
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], LineString):
            lines.append((item[0], float(item[1])))
            continue
        if getattr(item, "tunnel", False) or not getattr(item, "drivable", True):
            continue
        if getattr(item, "bridge", False):
            continue
        pts = getattr(item, "points", None)
        if pts is None:
            pts = getattr(item, "points_xy", None)
        if pts is None or len(pts) < 2:
            continue
        arr = np.asarray(pts, dtype=np.float64)[:, :2]
        line = LineString([(float(p[0]), float(p[1])) for p in arr])
        if line.is_empty or line.length < 0.5:
            continue
        hw = float(getattr(item, "half_width_m", None) or (float(getattr(item, "width_m", 6.0) or 6.0) * 0.5))
        lines.append((line, hw))
    return lines


def _extract_energy_types(
    tags: dict[str, str],
    default_energy_types: tuple[str, ...] = DEFAULT_ENERGY_TYPES,
) -> tuple[str, ...]:
    """Infer supported BeamNG ``energyTypes`` from OSM ``fuel:*`` tags."""
    out: list[str] = []
    has_gas = any(
        (tags.get(k) or "").strip().lower() in {"yes", "true", "1"}
        for k in ("fuel:octane_92", "fuel:octane_95", "fuel:octane_98", "fuel:octane_100", "fuel:gasoline", "fuel:petrol")
    )
    has_diesel = (tags.get("fuel:diesel") or "").strip().lower() in {"yes", "true", "1"}
    if has_gas:
        out.append("gasoline")
    if has_diesel:
        out.append("diesel")
    if not out:
        return default_energy_types
    return tuple(out)


def _building_to_polygon(building: Any) -> Polygon | None:
    if isinstance(building, Polygon):
        poly = building
    elif getattr(building, "ring", None) is not None:
        ring = building.ring
        holes = getattr(building, "holes", None) or ()
        poly = Polygon(ring, holes)
    elif getattr(building, "polygon", None) is not None:
        poly = building.polygon
    else:
        return None
    if not poly.is_valid:
        poly = poly.buffer(0)
    if isinstance(poly, Polygon) and not poly.is_empty and poly.area > 0.0:
        return poly
    return None


def _building_tags(building: Any) -> dict[str, str]:
    raw = getattr(building, "tags", None)
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    return {}


def _building_klass(building: Any) -> str:
    return (getattr(building, "klass", "") or "").strip().lower()


def _building_area_m2(building: Any, poly: Polygon | None) -> float:
    raw = getattr(building, "area_m2", None)
    if raw is not None:
        try:
            val = float(raw)
            if math.isfinite(val) and val > 0.0:
                return val
        except (TypeError, ValueError):
            pass
    return float(poly.area) if poly is not None else 0.0


def _building_levels(building: Any) -> float:
    raw = getattr(building, "levels", None)
    if raw is None:
        tags = _building_tags(building)
        raw = tags.get("building:levels")
    if raw is None:
        return 1.0
    try:
        val = float(raw)
        return val if math.isfinite(val) and val > 0.0 else 1.0
    except (TypeError, ValueError):
        return 1.0


# ---------------------------------------------------------------------------
# Public Extraction & Suppression API (safe to call BEFORE export_buildings)
# ---------------------------------------------------------------------------


def extract_fuel_station_sites(
    osm_data: Any | None,
    projection: Any | None,
    *,
    excluded_ids: Sequence[int] | set[int] = (),
    extra_stations: Sequence[dict[str, Any]] = (),
    roads: Sequence[Any] | None = None,
    terrain_bounds: tuple[float, float, float, float] | None = None,
    terrain_margin_m: float = 12.0,
    dedupe_radius_m: float = 25.0,
    default_energy_types: tuple[str, ...] = DEFAULT_ENERGY_TYPES,
) -> list[FuelStationSite]:
    """Extract deduplicated OSM ``amenity=fuel`` sites (plus overrides) with road alignment.

    Designed to be called **before** ``export_buildings()`` so suppression zones
    can remove duplicate OSM canopies and forecourt sheds while keeping real
    exterior shop buildings intact.
    """
    excluded = {int(x) for x in excluded_ids}
    raw_candidates: list[dict[str, Any]] = []

    if osm_data is not None and projection is not None:
        # 1. Ways first (often mapped as fuel station canopy or full plot area)
        for way in getattr(osm_data, "ways", ()) or ():
            tags = getattr(way, "tags", {}) or {}
            if (tags.get("amenity") or "").strip().lower() != "fuel":
                continue
            oid = int(getattr(way, "id", 0))
            if oid in excluded:
                continue
            coords = osm_data.way_coords(way)
            if len(coords) < 2:
                continue
            lons = np.asarray([c[0] for c in coords], dtype=np.float64)
            lats = np.asarray([c[1] for c in coords], dtype=np.float64)
            xs, ys = projection.geo_to_world_array(lons, lats)
            pts = np.column_stack((xs, ys))
            poly: Polygon | None = None
            if len(coords) >= 4 and getattr(way, "is_closed", False):
                p = Polygon(pts)
                if not p.is_valid:
                    p = p.buffer(0)
                if isinstance(p, Polygon) and not p.is_empty and p.area >= 12.0:
                    poly = p
            cx = float(poly.centroid.x) if poly is not None else float(pts[:, 0].mean())
            cy = float(poly.centroid.y) if poly is not None else float(pts[:, 1].mean())
            raw_candidates.append(
                {
                    "osm_id": oid,
                    "x": cx,
                    "y": cy,
                    "poly": poly,
                    "tags": {str(k): str(v) for k, v in tags.items()},
                    "is_way": True,
                }
            )

        # 2. Point nodes
        node_tags = getattr(osm_data, "node_tags", {}) or {}
        nodes_xy = getattr(osm_data, "nodes", {}) or {}
        for nid, tags in node_tags.items():
            if (tags.get("amenity") or "").strip().lower() != "fuel":
                continue
            oid = int(nid)
            if oid in excluded:
                continue
            lon_lat = nodes_xy.get(nid)
            if lon_lat is None:
                continue
            wx, wy = projection.geo_to_world(float(lon_lat[0]), float(lon_lat[1]))
            raw_candidates.append(
                {
                    "osm_id": oid,
                    "x": float(wx),
                    "y": float(wy),
                    "poly": None,
                    "tags": {str(k): str(v) for k, v in tags.items()},
                    "is_way": False,
                }
            )

    for idx_extra, item in enumerate(extra_stations):
        xy = item.get("xy")
        if xy and len(xy) >= 2:
            oid = int(item.get("osm_id", -99000 - idx_extra))
            if oid in excluded:
                continue
            raw_tags = dict(item.get("tags") or {})
            if item.get("name"):
                raw_tags.setdefault("name", str(item["name"]))
            if item.get("brand"):
                raw_tags.setdefault("brand", str(item["brand"]))
            if item.get("operator"):
                raw_tags.setdefault("operator", str(item["operator"]))
            raw_candidates.append(
                {
                    "osm_id": oid,
                    "x": float(xy[0]),
                    "y": float(xy[1]),
                    "poly": item.get("poly"),
                    "tags": {str(k): str(v) for k, v in raw_tags.items()},
                    "is_way": bool(item.get("poly") is not None),
                }
            )

    # Deduplicate within dedupe_radius_m (keeping ways over nodes because ways come first)
    r2 = float(dedupe_radius_m) * float(dedupe_radius_m)
    deduped: list[dict[str, Any]] = []
    for cand in raw_candidates:
        cx, cy = cand["x"], cand["y"]
        if not _in_bounds(cx, cy, terrain_bounds, margin=terrain_margin_m):
            continue
        if any((cx - u["x"]) ** 2 + (cy - u["y"]) ** 2 < r2 for u in deduped):
            continue
        deduped.append(cand)

    road_lines = _extract_road_lines(roads)
    sites: list[FuelStationSite] = []

    for cand in deduped:
        fx, fy = float(cand["x"]), float(cand["y"])
        tx, ty = 1.0, 0.0
        ax_nx, ax_ny = 0.0, 1.0
        nearest_r_pt: tuple[float, float] | None = None
        drv_road_pts: list[tuple[float, float]] = []

        if road_lines:
            best_r_d = 60.0
            pt_f = Point(fx, fy)
            best_line: LineString | None = None
            best_hw = 3.5
            best_proj_s = 0.0
            for r_line, r_hw in road_lines:
                d = float(r_line.distance(pt_f))
                if d < best_r_d:
                    best_r_d = d
                    best_line = r_line
                    best_hw = r_hw
                    best_proj_s = r_line.project(pt_f)
            if best_line is not None:
                p_on = best_line.interpolate(best_proj_s)
                p_a = best_line.interpolate(max(0.0, best_proj_s - 2.0))
                p_b = best_line.interpolate(min(best_line.length, best_proj_s + 2.0))
                rdx, rdy = float(p_b.x - p_a.x), float(p_b.y - p_a.y)
                rlen = math.hypot(rdx, rdy)
                if rlen > 1e-4:
                    tx, ty = rdx / rlen, rdy / rlen
                vx_r, vy_r = fx - float(p_on.x), fy - float(p_on.y)
                vlen = math.hypot(vx_r, vy_r)
                out_ux, out_uy = (vx_r / vlen, vy_r / vlen) if vlen > 1e-4 else (-ty, tx)
                # Ensure outward normal points away from road
                nx_perp, ny_perp = -ty, tx
                away_sign = 1.0 if (out_ux * nx_perp + out_uy * ny_perp) >= 0.0 else -1.0
                ax_nx, ax_ny = nx_perp * away_sign, ny_perp * away_sign

                if vlen > 1e-4 and best_r_d <= best_hw + 2.5:
                    fx = float(p_on.x) + out_ux * (best_hw + 6.5)
                    fy = float(p_on.y) + out_uy * (best_hw + 6.5)
                nearest_r_pt = (
                    float(p_on.x) + out_ux * (best_hw + 0.18),
                    float(p_on.y) + out_uy * (best_hw + 0.18),
                )
                if best_line.length >= 6.0:
                    s_off = min(7.0, 0.42 * best_line.length)
                    for s_pt in (max(0.0, best_proj_s - s_off), min(best_line.length, best_proj_s + s_off)):
                        p_d = best_line.interpolate(s_pt)
                        p_da = best_line.interpolate(max(0.0, s_pt - 1.5))
                        p_db = best_line.interpolate(min(best_line.length, s_pt + 1.5))
                        ldx, ldy = float(p_db.x - p_da.x), float(p_db.y - p_da.y)
                        llen = math.hypot(ldx, ldy)
                        if llen > 1e-4:
                            lnx, lny = -ldy / llen, ldx / llen
                            if (lnx * out_ux + lny * out_uy) < 0.0:
                                lnx, lny = -lnx, -lny
                        else:
                            lnx, lny = out_ux, out_uy
                        rx_d = float(p_d.x) + lnx * (best_hw + 0.18)
                        ry_d = float(p_d.y) + lny * (best_hw + 0.18)
                        drv_road_pts.append((rx_d, ry_d))
                else:
                    drv_road_pts.append(nearest_r_pt)

        tags: dict[str, str] = cand["tags"]
        sites.append(
            FuelStationSite(
                osm_id=int(cand["osm_id"]),
                x=fx,
                y=fy,
                tx=tx,
                ty=ty,
                ax_nx=ax_nx,
                ax_ny=ax_ny,
                name=(tags.get("name") or "").strip(),
                brand=(tags.get("brand") or "").strip(),
                operator=(tags.get("operator") or "").strip(),
                footprint_poly=cand["poly"],
                nearest_road_pt=nearest_r_pt,
                driveway_road_pts=tuple(drv_road_pts),
                energy_types=_extract_energy_types(tags, default_energy_types),
                source_is_way=bool(cand["is_way"]),
                tags=tags,
            )
        )

    return sites


def compute_azs_suppression_zones(
    sites: Sequence[FuelStationSite],
    *,
    roof_radius_m: float = DEFAULT_ROOF_SUPPRESSION_RADIUS_M,
    forecourt_half_len_m: float | None = None,
    forecourt_half_wid_m: float = 8.0,
    max_small_building_area_m2: float = DEFAULT_MAX_SMALL_BLDG_AREA_M2,
    max_small_building_levels: float = DEFAULT_MAX_SMALL_BLDG_LEVELS,
) -> list[AzsSuppressionZone]:
    """Compute per-station canopy/forecourt suppression zones for pre-building filtering."""
    zones: list[AzsSuppressionZone] = []
    for site in sites:
        hl = float(forecourt_half_len_m) if forecourt_half_len_m is not None else max(9.5, site.canopy_half_len_m + 3.0)
        hw = float(forecourt_half_wid_m)
        canopy_core = oriented_rect_poly(
            site.x, site.y, site.tx, site.ty,
            hl=site.canopy_half_len_m + 0.8,
            hw=site.canopy_half_wid_m + 0.8,
        )
        if site.footprint_poly is not None and site.footprint_poly.area <= 1600.0:
            forecourt = site.footprint_poly.buffer(1.5, join_style="mitre")
        else:
            forecourt = oriented_rect_poly(site.x, site.y, site.tx, site.ty, hl=hl, hw=hw)
        roof_poly = Point(site.x, site.y).buffer(float(roof_radius_m))
        if site.footprint_poly is not None:
            roof_poly = roof_poly.union(site.footprint_poly.buffer(2.0))
        if not isinstance(roof_poly, Polygon):
            roof_poly = roof_poly.convex_hull
        if not isinstance(forecourt, Polygon):
            forecourt = forecourt.convex_hull
        zones.append(
            AzsSuppressionZone(
                station_id=site.facility_id,
                osm_id=site.osm_id,
                center_xy=(site.x, site.y),
                roof_suppression_poly=roof_poly,
                forecourt_clear_poly=forecourt,
                canopy_core_poly=canopy_core,
                source_is_way=site.source_is_way,
                max_small_area_m2=float(max_small_building_area_m2),
                max_small_levels=float(max_small_building_levels),
            )
        )
    return zones


def should_suppress_building_for_azs(
    building: Any,
    zones: Sequence[AzsSuppressionZone],
) -> tuple[bool, str]:
    """Return ``(suppress, reason)`` for a single OSM building against AZS zones.

    Rules (in order):
    1. Suppress ANY building whose ``osm_id`` matches a fuel station way OR
       carries ``amenity=fuel`` / ``klass == "fuel"``.
    2. Suppress ANY ``building=roof`` / ``building=canopy`` / ``carport`` within
       ``~22 m`` (``roof_suppression_poly``) of a fuel station node or way.
    3. Suppress small low-rise structures (``area_m2 <= 600`` and ``levels <= 2``)
       overlapping the pump forecourt/canopy clear zone.
    4. Preserve real exterior OSM shop/operator buildings outside the pump zone.
    """
    if not zones:
        return False, ""

    b_oid = getattr(building, "osm_id", None)
    tags = _building_tags(building)
    klass = _building_klass(building)
    bldg_tag = (tags.get("building") or "").strip().lower()
    amenity_tag = (tags.get("amenity") or "").strip().lower()

    fuel_way_ids = {z.osm_id for z in zones if z.source_is_way}
    if b_oid is not None and int(b_oid) in fuel_way_ids:
        return True, "fuel_way_osm_id"
    if amenity_tag == "fuel" or klass == "fuel":
        return True, "amenity_fuel_tag"

    poly = _building_to_polygon(building)
    if poly is None:
        return False, ""

    is_canopy_or_roof = klass in _CANOPY_BUILDING_VALUES or bldg_tag in _CANOPY_BUILDING_VALUES
    area_m2 = _building_area_m2(building, poly)
    levels = _building_levels(building)

    for z in zones:
        if is_canopy_or_roof and z.roof_suppression_poly.intersects(poly):
            return True, f"canopy_roof_near_{z.station_id}"
        # Small low-rise structure overlapping the pump forecourt/canopy clear zone
        if area_m2 <= z.max_small_area_m2 and levels <= z.max_small_levels:
            if z.canopy_core_poly.intersects(poly):
                return True, f"small_lowrise_in_canopy_{z.station_id}"
            if z.forecourt_clear_poly.intersects(poly):
                # Require meaningful overlap (>= 35% of footprint or >= 15 m2) so an exterior
                # shop merely grazing the forecourt perimeter is preserved!
                inter_area = float(z.forecourt_clear_poly.intersection(poly).area)
                if inter_area >= 15.0 or (area_m2 > 0.0 and inter_area / area_m2 >= 0.35):
                    return True, f"small_lowrise_in_forecourt_{z.station_id}"

    return False, ""


def filter_suppressed_azs_buildings(
    buildings: Sequence[Any],
    sites: Sequence[FuelStationSite],
    *,
    roof_radius_m: float = DEFAULT_ROOF_SUPPRESSION_RADIUS_M,
    max_small_building_area_m2: float = DEFAULT_MAX_SMALL_BLDG_AREA_M2,
    max_small_building_levels: float = DEFAULT_MAX_SMALL_BLDG_LEVELS,
) -> tuple[list[Any], set[int]]:
    """Filter ``buildings`` against AZS suppression zones before ``export_buildings()``.

    Returns ``(kept_buildings, suppressed_osm_ids)``.
    """
    if not sites:
        return list(buildings), set()
    zones = compute_azs_suppression_zones(
        sites,
        roof_radius_m=roof_radius_m,
        max_small_building_area_m2=max_small_building_area_m2,
        max_small_building_levels=max_small_building_levels,
    )
    kept: list[Any] = []
    suppressed_ids: set[int] = set()
    for b in buildings:
        suppressed, _reason = should_suppress_building_for_azs(b, zones)
        if suppressed:
            oid = getattr(b, "osm_id", None)
            if oid is not None:
                suppressed_ids.add(int(oid))
        else:
            kept.append(b)
    return kept, suppressed_ids


def site_has_exterior_shop(
    site: FuelStationSite,
    buildings: Sequence[Any],
    *,
    search_radius_m: float = 28.0,
) -> bool:
    """Return True if a real exterior OSM operator/shop building sits near ``site``."""
    pt_site = Point(site.x, site.y)
    canopy_core = oriented_rect_poly(
        site.x, site.y, site.tx, site.ty,
        hl=site.canopy_half_len_m, hw=site.canopy_half_wid_m,
    )
    for b in buildings:
        b_oid = getattr(b, "osm_id", None)
        if site.source_is_way and b_oid is not None and int(b_oid) == site.osm_id:
            continue
        klass = _building_klass(b)
        tags = _building_tags(b)
        bldg_tag = (tags.get("building") or "").strip().lower()
        if klass in _CANOPY_BUILDING_VALUES or bldg_tag in _CANOPY_BUILDING_VALUES:
            continue
        is_shop_like = (
            klass in _SHOP_BUILDING_VALUES
            or bldg_tag in _SHOP_BUILDING_VALUES
            or bool(getattr(b, "shop", ""))
            or bool(tags.get("shop"))
        )
        if not is_shop_like:
            continue
        poly = _building_to_polygon(b)
        if poly is None:
            continue
        if poly.distance(pt_site) <= search_radius_m and not canopy_core.contains(poly):
            return True
    return False


# ---------------------------------------------------------------------------
# BeamNG 0.41 Native Fuel Station Facilities + Lua Hook + Night Lighting
# ---------------------------------------------------------------------------


def build_azs_night_objects(
    level_id: str,
    site: FuelStationSite,
    ground_z: Callable[[float, float], float],
    *,
    parent: str = FUEL_STATIONS_GROUP,
    include_lit_marker: bool = True,
    shape_name: str | None = None,
) -> list[dict[str, Any]]:
    """Build contract-#13 night canopy downlights (``rusng_azs_light_*``) and lit fascia metadata.

    Only emits a ``rusng_azs_lit_*_fascia`` ``TSStatic`` when ``shape_name`` is
    provided, avoiding BeamNG ``TSStatic::_createShape No shape name!`` errors.
    """
    objs: list[dict[str, Any]] = []
    gz = ground_z(site.x, site.y)
    # Canopy downlights: warm-neutral all-night SpotLights spaced across islands
    for idx, ix_off in enumerate(site.island_offsets_m, start=1):
        lx = site.x + ix_off * site.tx
        ly = site.y + ix_off * site.ty
        lz = gz + 4.42
        objs.append(
            make_night_light_object(
                level_id,
                key=f"{site.facility_id}_light_{idx}",
                name=f"rusng_azs_light_{site.facility_id}_{idx}",
                parent=parent,
                position=(lx, ly, lz),
                category="azs",
                light_class="SpotLight",
                brightness=1.15,
                radius=16.0,
                inner_angle=68.0,
                outer_angle=122.0,
                cast_shadows=False,
                color_rgb=(1.00, 0.94, 0.84),
            )
        )
    if include_lit_marker and shape_name:
        # Optional metadata/marker fields aligned with DEFAULT_WINDOW_PREFIXES["rusng_azs_lit_"]
        lit_fields = make_lit_tsstatic_fields(
            role="azs",
            tint_rgb=(1.00, 0.94, 0.84),
            all_night=True,
        )
        objs.append(
            {
                "name": f"rusng_azs_lit_{site.facility_id}_fascia",
                "class": "TSStatic",
                "shapeName": shape_name,
                "persistentId": stable_uuid(level_id, "azs_lit", site.facility_id),
                "__parent": parent,
                "position": [round(site.x, 4), round(site.y, 4), round(gz + 4.85, 4)],
                "scale": [1.0, 1.0, 1.0],
                "collisionType": "None",
                "decalType": "None",
                "meshCulling": True,
                **lit_fields,
            }
        )
    return objs


def _rotation_matrix_from_basis(tx: float, ty: float) -> list[float]:
    """Return 9-element column-major-compatible Z-up rotation matrix aligned with ``(tx, ty)``."""
    tlen = math.hypot(tx, ty)
    if tlen < 1e-6:
        ux, uy = 1.0, 0.0
    else:
        ux, uy = tx / tlen, ty / tlen
    vx, vy = -uy, ux
    return [
        round(ux, 6), round(vx, 6), 0.0,
        round(uy, 6), round(vy, 6), 0.0,
        0.0, 0.0, 1.0,
    ]


def build_fuel_facilities_payload(
    level_id: str,
    sites: Sequence[FuelStationSite],
    ground_z: Callable[[float, float], float] | None = None,
    *,
    parent: str = FUEL_STATIONS_GROUP,
    pump_lane_scale: tuple[float, float, float] = PUMP_LANE_BOX_SCALE,
    lane_lateral_offset_m: float = 2.05,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build BeamNG 0.41 ``gasStations`` JSON entries and ``BeamNGGameplayArea``/``POI`` nodes.

    Each dispenser island generates **two** oriented pump lanes (left and right
    side of the island, offset ``±lane_lateral_offset_m`` along ``ax_nx, ax_ny``
    so the trigger box is strictly clear of the pump island collision mesh).
    """
    gz_fn = ground_z if ground_z is not None else (lambda _x, _y: 0.0)
    gas_stations: list[dict[str, Any]] = []
    scene_nodes: list[dict[str, Any]] = []

    for site in sites:
        fid = site.facility_id
        # Station runs parallel to road tangent (tx, ty); islands are transverse along (ax_nx, ax_ny)
        rot_mat = _rotation_matrix_from_basis(site.ax_nx, site.ax_ny)
        pumps: list[list[str]] = []
        pump_seq = 0
        for ix_off in site.island_offsets_m:
            ix_w = site.x + ix_off * site.tx
            iy_w = site.y + ix_off * site.ty
            for side_sign in (-1.0, 1.0):
                pump_seq += 1
                # Offset strictly clear of the pump island collision box (island half-len = 0.55 m)
                ax_w = ix_w + side_sign * lane_lateral_offset_m * site.tx
                ay_w = iy_w + side_sign * lane_lateral_offset_m * site.ty
                az_w = gz_fn(ax_w, ay_w)
                area_name = f"{fid}_pump_{pump_seq}_area"
                icon_name = f"{fid}_pump_{pump_seq}_icon"
                area = {
                    "name": area_name,
                    "class": "BeamNGGameplayArea",
                    "__parent": parent,
                    "persistentId": stable_uuid(level_id, "BeamNGGameplayArea", area_name),
                    "position": [round(ax_w, 4), round(ay_w, 4), round(az_w + pump_lane_scale[2] * 0.5, 4)],
                    "rotationMatrix": rot_mat,
                    "scale": [
                        round(float(pump_lane_scale[0]), 4),
                        round(float(pump_lane_scale[1]), 4),
                        round(float(pump_lane_scale[2]), 4),
                    ],
                }
                icon_z = gz_fn(ix_w, iy_w) + 2.0
                icon = {
                    "name": icon_name,
                    "class": "BeamNGPointOfInterest",
                    "__parent": parent,
                    "persistentId": stable_uuid(level_id, "BeamNGPointOfInterest", icon_name),
                    "position": [round(ix_w, 4), round(iy_w, 4), round(icon_z, 4)],
                }
                scene_nodes.extend((area, icon))
                pumps.append([area_name, icon_name])

        prices: dict[str, dict[str, Any]] = {}
        for et in site.energy_types:
            if et in DEFAULT_FUEL_PRICES:
                prices[et] = dict(DEFAULT_FUEL_PRICES[et])

        gas_stations.append(
            {
                "id": fid,
                "name": site.display_name,
                "description": "RusNG fuel station (native BeamNG 0.41 refueling).",
                "energyTypes": list(site.energy_types),
                "pumps": pumps,
                "prices": prices,
            }
        )

    return gas_stations, scene_nodes


def render_fuel_poi_lua(level_id: str, gas_stations: Sequence[dict[str, Any]]) -> str:
    """Render level-scoped Lua GE hook registering fuel POIs without mutating global settings.

    Uses native ``freeroam_gasStations.formatGasStationPoi`` so gas stations
    appear and refuel normally even when the user's global
    ``enableGasStationsInFreeroam`` preference is turned off.
    """
    allowed = ",\n  ".join(f"[{json.dumps(row['id'])}] = true" for row in gas_stations)
    return (
        _FUEL_LUA_TEMPLATE.replace("__LEVEL__", json.dumps(str(level_id).lower()))
        .replace("__ALLOWED__", allowed)
    )


def emit_fuel_station_facilities(
    level_dir: Path,
    level_id: str,
    sites: Sequence[FuelStationSite],
    *,
    ground_z: Callable[[float, float], float] | None = None,
    mod_root: Path | None = None,
    parent: str = FUEL_STATIONS_GROUP,
) -> FuelFacilitiesEmitResult:
    """Write ``rusng_fuel.facilities.json``, scene items JSONL, and level-scoped Lua hook."""
    resolved_level = Path(level_dir).resolve()
    resolved_root = Path(mod_root).resolve() if mod_root is not None else resolved_level.parent.parent
    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", str(level_id or "level").strip()) if p]
    pascal = "".join(p.capitalize() for p in parts) or "Level"
    extension_stem = f"rusng{pascal}Fuel"

    gas_stations, scene_nodes = build_fuel_facilities_payload(
        level_id, sites, ground_z=ground_z, parent=parent,
    )

    facilities_path = resolved_level / "facilities" / "rusng_fuel.facilities.json"
    facilities_path.parent.mkdir(parents=True, exist_ok=True)
    facilities_path.write_text(
        json.dumps({"gasStations": gas_stations}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    scene_items_path = resolved_level / "main" / "MissionGroup" / parent / "items.level.json"
    scene_items_path.parent.mkdir(parents=True, exist_ok=True)
    scene_items_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in scene_nodes),
        encoding="utf-8",
    )

    lua_ext_path = resolved_root / "lua" / "ge" / "extensions" / f"{extension_stem}.lua"
    lua_ext_path.parent.mkdir(parents=True, exist_ok=True)
    lua_ext_path.write_text(render_fuel_poi_lua(level_id, gas_stations), encoding="utf-8")

    return FuelFacilitiesEmitResult(
        facilities_json_path=facilities_path,
        scene_items_path=scene_items_path,
        lua_extension_path=lua_ext_path,
        extension_stem=extension_stem,
        station_count=len(gas_stations),
        pump_lane_count=len(scene_nodes) // 2,
        gas_stations=gas_stations,
        scene_nodes=scene_nodes,
    )


_FUEL_LUA_TEMPLATE = r'''-- RusNG level-scoped fuel station POI hook (BeamNG 0.41).
-- Bridges native freeroam_gasStations.formatGasStationPoi when the stock
-- freeroam preference is disabled. NEVER mutates any global BeamNG settings.

local M = {}
M.dependencies = {"freeroam_gasStations", "freeroam_facilities"}

local levelName = __LEVEL__
local allowed = {
  __ALLOWED__
}

function M.load()
  if gameplay_rawPois and gameplay_rawPois.clear then
    gameplay_rawPois.clear()
  end
end

M.onExtensionLoaded = M.load

function M.onExtensionUnloaded()
  if gameplay_rawPois and gameplay_rawPois.clear then
    gameplay_rawPois.clear()
  end
end

function M.onGetRawPoiListForLevel(level, elements)
  if string.lower(level or "") ~= levelName then
    return
  end
  if string.lower(getCurrentLevelIdentifier() or "") ~= levelName then
    return
  end
  if career_career and career_career.isActive and career_career.isActive() then
    return
  end
  if settings and settings.getValue and settings.getValue("enableGasStationsInFreeroam") then
    return
  end
  local seen = {}
  for _, element in ipairs(elements) do
    seen[element.id] = true
  end
  local facs = freeroam_facilities and freeroam_facilities.getFacilities and freeroam_facilities.getFacilities(level)
  for _, facility in ipairs((facs and facs.gasStations) or {}) do
    if allowed[facility.id] and not seen[facility.id] then
      elements[#elements + 1] = freeroam_gasStations.formatGasStationPoi(facility)
      seen[facility.id] = true
    end
  end
end

return M
'''


__all__ = [
    "DEFAULT_ENERGY_TYPES",
    "DEFAULT_FUEL_PRICES",
    "DEFAULT_MAX_SMALL_BLDG_AREA_M2",
    "DEFAULT_MAX_SMALL_BLDG_LEVELS",
    "DEFAULT_ROOF_SUPPRESSION_RADIUS_M",
    "FACILITY_REGISTRY",
    "FUEL_STATIONS_GROUP",
    "PUMP_LANE_BOX_SCALE",
    "AzsSuppressionZone",
    "FacilityKind",
    "FacilitySpec",
    "FuelFacilitiesEmitResult",
    "FuelStationSite",
    "build_azs_night_objects",
    "build_fuel_facilities_payload",
    "compute_azs_suppression_zones",
    "emit_fuel_station_facilities",
    "extract_fuel_station_sites",
    "filter_suppressed_azs_buildings",
    "oriented_rect_poly",
    "render_fuel_poi_lua",
    "should_suppress_building_for_azs",
    "site_has_exterior_shop",
]
