"""Living-world generators for RusNG levels (BeamNG.drive 0.41).

Provides three independently toggleable, safe-by-default subsystems:

1. **Ivanovo 37-Region Russian License Plates (``rusng_37``)**:
   - Emits a real BeamNG 0.41 v3 ``licensePlate-default.sktemplate.json``
     template matching ``vehicles/common/licenseplates/*/licensePlate-default.sktemplate.json``.
   - Uses GOST R 50577-93 Latin-homoglyph Cyrillic charset (``ABEKMHOPCTYX``),
     pattern ``{c}{d}{d}{d}{c}{c}``, region code ``37`` (Ivanovo Oblast),
     primary ``52-11`` (520x110 mm) layout plus ``30-15`` fallback.

2. **OSM ``route=bus`` → Native BeamNG ``buslines/<level>.buslines.json``**:
   - Converts OSM Overpass-style bus route relations and stop nodes (or
     pre-built :class:`BusRouteSpec` objects) into BeamNG 0.41's native
     ``{"version": 1, "routes": [...]}`` schema verified against
     ``west_coast_usa.zip`` and ``east_coast_usa.zip``.
   - Writes a companion ``buslines/<level>.busstops.json`` stop metadata file.
   - Gracefully handles empty bus route lists.

3. **Optional Time-of-Day / District Traffic & Regional Events (``living_world.json``)**:
   - Describes district traffic density multipliers, time-of-day windows, and
     opt-in regional event schedules. Every mechanic is independently toggleable
     and defaults to safe, non-intrusive values.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable, Mapping, Sequence

#: Schema version for ``living_world.json``.
LIVING_WORLD_SCHEMA_VERSION: int = 1

#: Canonical BeamNG license plate template ID for Ivanovo Oblast (region 37).
PLATE_TEMPLATE_ID: str = "rusng_37"

#: Russian vehicle registration region code for Ivanovo Oblast.
RUSSIAN_PLATE_REGION: str = "37"

#: GOST R 50577-93 letters shared visually between Cyrillic and Latin alphabets.
RUSSIAN_PLATE_LATIN_CHARS: str = "ABEKMHOPCTYX"

#: Default BeamNG bus route palette cycling for distinct lines.
_BUS_ROUTE_COLORS: tuple[str, ...] = (
    "#0066cc",
    "#d62828",
    "#2a9d8f",
    "#e76f51",
    "#6a4c93",
    "#3b9c00",
    "#f4a261",
    "#1d3557",
)


@dataclass(frozen=True, slots=True)
class BusStopSpec:
    """One bus stop along a RusNG transit route."""

    stop_id: str
    name: str
    position: tuple[float, float, float]
    heading_deg: float = 0.0
    osm_id: str | None = None


@dataclass(frozen=True, slots=True)
class BusRouteSpec:
    """One bus route convertible to BeamNG 0.41 ``buslines/*.buslines.json``."""

    route_id: str
    name: str
    stops: Sequence[BusStopSpec]
    direction: str = ""
    variance: str = "a"
    color: str = "#0066cc"
    vehicle_model: str = "citybus"
    vehicle_config: str = "base"
    preview: str | None = None
    osm_id: str | None = None
    spawn_position: tuple[float, float, float] | None = None
    spawn_heading_deg: float | None = None
    mission_start_pos: tuple[float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class TrafficScheduleWindow:
    """Time-of-day traffic density multiplier window (local hours 0..24)."""

    name: str
    start_hour: float
    end_hour: float
    density_multiplier: float
    speed_factor: float = 1.0
    heavy_share: float = 0.12
    bus_active: bool = True


@dataclass(frozen=True, slots=True)
class DistrictTrafficProfile:
    """Per-district traffic weighting profile."""

    district: str
    base_density: float = 1.0
    night_multiplier: float = 0.25
    peak_multiplier: float = 1.45
    description: str = ""


@dataclass(frozen=True, slots=True)
class RegionalEventSpec:
    """Optional scheduled regional event affecting traffic/atmosphere."""

    event_id: str
    name: str
    district: str
    start_hour: float
    end_hour: float
    days: tuple[str, ...] = ("mon", "tue", "wed", "thu", "fri")
    traffic_multiplier: float = 1.25
    active_by_default: bool = False


@dataclass(slots=True)
class LivingWorldConfig:
    """Independent feature toggles for living-world generation."""

    enabled: bool = True
    license_plates_enabled: bool = True
    bus_lines_enabled: bool = True
    traffic_schedule_enabled: bool = True
    regional_events_enabled: bool = False
    region_code: str = RUSSIAN_PLATE_REGION
    region_name: str = "Ivanovo Oblast"
    plate_template_id: str = PLATE_TEMPLATE_ID
    base_traffic_density: float = 0.6
    max_bus_routes: int = 24


@dataclass(slots=True)
class LivingWorldExportResult:
    """Summary of artifacts written by :func:`export_living_world`."""

    plate_template_path: Path | None = None
    buslines_path: Path | None = None
    busstops_metadata_path: Path | None = None
    living_world_config_path: Path | None = None
    bus_route_count: int = 0
    bus_stop_count: int = 0
    files_written: list[Path] = field(default_factory=list)


def default_traffic_windows() -> tuple[TrafficScheduleWindow, ...]:
    """Return realistic Ivanovo Oblast weekday/weekend traffic density windows."""
    return (
        TrafficScheduleWindow("night_quiet", 0.0, 5.5, 0.20, speed_factor=1.08, heavy_share=0.08, bus_active=False),
        TrafficScheduleWindow("early_commute", 5.5, 7.5, 0.65, speed_factor=1.00, heavy_share=0.14, bus_active=True),
        TrafficScheduleWindow("morning_rush", 7.5, 9.5, 1.45, speed_factor=0.78, heavy_share=0.12, bus_active=True),
        TrafficScheduleWindow("midday_steady", 9.5, 16.5, 0.90, speed_factor=0.95, heavy_share=0.18, bus_active=True),
        TrafficScheduleWindow("evening_rush", 16.5, 19.5, 1.50, speed_factor=0.75, heavy_share=0.11, bus_active=True),
        TrafficScheduleWindow("evening_winddown", 19.5, 24.0, 0.55, speed_factor=1.02, heavy_share=0.09, bus_active=True),
    )


def default_district_profiles() -> tuple[DistrictTrafficProfile, ...]:
    """Return default district traffic profiles for Ivanovo Oblast."""
    return (
        DistrictTrafficProfile("center", base_density=1.25, night_multiplier=0.28, peak_multiplier=1.60, description="Historic core and central avenues"),
        DistrictTrafficProfile("residential", base_density=0.90, night_multiplier=0.18, peak_multiplier=1.40, description="Mikrorayon courtyard streets"),
        DistrictTrafficProfile("industrial", base_density=0.80, night_multiplier=0.35, peak_multiplier=1.35, description="Textile/factory belts and rail yards"),
        DistrictTrafficProfile("ring_road", base_density=1.10, night_multiplier=0.40, peak_multiplier=1.45, description="Regional transit corridors"),
        DistrictTrafficProfile("rural", base_density=0.35, night_multiplier=0.12, peak_multiplier=0.70, description="Village roads and forest approaches"),
    )


def default_regional_events() -> tuple[RegionalEventSpec, ...]:
    """Return opt-in regional event templates (all disabled by default)."""
    return (
        RegionalEventSpec(
            event_id="textile_market_morning",
            name="Textile Market Morning Rush",
            district="industrial",
            start_hour=8.0,
            end_hour=12.0,
            days=("sat", "sun"),
            traffic_multiplier=1.35,
            active_by_default=False,
        ),
        RegionalEventSpec(
            event_id="city_square_evening",
            name="Central Square Evening Promenade",
            district="center",
            start_hour=18.0,
            end_hour=22.0,
            days=("fri", "sat"),
            traffic_multiplier=1.20,
            active_by_default=False,
        ),
    )


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_license_plate_template(config: LivingWorldConfig | None = None) -> dict[str, Any]:
    """Build a BeamNG.drive 0.41 v3 ``licensePlate-default.sktemplate.json`` dict.

    Implements authentic GOST R 50577-2018 Type 1 proportions on the native
    ``52-11`` (520×112 mm -> 1024×196 px) EU plate mesh using BeamNG 0.41's
    self-contained Skia template renderer (no external Lua or PNG required):
    - Crisp black rounded outer border & vertical divider at ~74% width.
    - Main field segmented via ``segments`` into ``{seg1}`` (1st letter, ~58 mm),
      ``{seg2}`` (3 tall bold digits, ~76 mm), and ``{seg3}`` (2 trailing
      letters, ~58 mm), bottom-aligned on a shared baseline.
    - Region box with large centered region code (e.g. ``37``), ``RUS`` label,
      and bordered Russian tricolor flag (white/blue/red).
    - Subtle painted-aluminum finish and left/right mounting bolt circles.
    """
    cfg = config or LivingWorldConfig()
    region = str(cfg.region_code).strip() or RUSSIAN_PLATE_REGION
    template_id = str(cfg.plate_template_id).strip() or PLATE_TEMPLATE_ID
    font_path = "vehicles/common/licenseplates/fonts/NotoSans-ExtraBold.ttf"

    return {
        "type": "licenseplate",
        "version": 3,
        "name": f"Russia {region} ({cfg.region_name})",
        "preview": {
            "file": "vehicles/common/licenseplates/driver_training/licenseplate-52-11.dae",
            "mesh": "licenseplate-52-11",
            "set": "52-11",
            "texture": "licenseplate-52-11",
        },
        "format": {
            "52-11": {
                "background": "#141619",
                "emboss": 1,
                "finish": {
                    "roughness": 0.45,
                    "metallic": 0.12,
                    "fgRoughness": 0.35,
                    "fgMetallic": 0.05,
                },
                "size": [1024, 196],
                # Native BeamNG 0.41 skiaTemplate.lua segment split [start, end):
                # seg1 = leading letter, seg2 = 3 tall digits, seg3 = 2 trailing letters.
                "segments": [[0, 1], [1, 4], [4, 6]],
                "root": {
                    "name": "root",
                    "style": {
                        "alignItems": "center",
                        "justifyContent": "center",
                    },
                    "children": [
                        # Outer rounded plate frame + painted metallic white fill
                        {
                            "name": "plate_border",
                            "type": "box",
                            "color": "#f2f3f5",
                            "stroke": "#141619",
                            "strokeWidth": 7,
                            "radius": 16,
                            "style": {
                                "position": "absolute",
                                "left": 4,
                                "top": 4,
                                "width": 1016,
                                "height": 188,
                            },
                        },
                        # Subtle left & right mounting bolt circles
                        {
                            "name": "bolt_left",
                            "type": "box",
                            "color": "#cfd3d8",
                            "stroke": "#7f858e",
                            "strokeWidth": 2,
                            "radius": "50%",
                            "style": {
                                "position": "absolute",
                                "left": 20,
                                "top": 86,
                                "width": 24,
                                "height": 24,
                            },
                        },
                        {
                            "name": "bolt_right",
                            "type": "box",
                            "color": "#cfd3d8",
                            "stroke": "#7f858e",
                            "strokeWidth": 2,
                            "radius": "50%",
                            "style": {
                                "position": "absolute",
                                "left": 980,
                                "top": 86,
                                "width": 24,
                                "height": 24,
                            },
                        },
                        # Crisp vertical black divider at ~74% width (385 / 520 mm)
                        {
                            "name": "divider",
                            "type": "box",
                            "color": "#141619",
                            "style": {
                                "position": "absolute",
                                "left": 758,
                                "top": 4,
                                "width": 7,
                                "height": 188,
                            },
                        },
                        # Main field: A 123 BC (58 mm letter, 76 mm tall bold digits, 58 mm letters)
                        # All three segments bottom-align on a shared baseline with balanced top/bottom margin.
                        {
                            "name": "seg1",
                            "type": "text",
                            "text": "{seg1}",
                            "color": "#141619",
                            "fit": "shrink",
                            "font": font_path,
                            "fontSize": 134,
                            "letterSpacing": 0,
                            "style": {
                                "position": "absolute",
                                "left": 56,
                                "top": 58,
                                "width": 116,
                                "height": 112,
                            },
                        },
                        {
                            "name": "seg2",
                            "type": "text",
                            "text": "{seg2}",
                            "color": "#141619",
                            "fit": "shrink",
                            "font": font_path,
                            "fontSize": 182,
                            "letterSpacing": 4,
                            "style": {
                                "position": "absolute",
                                "left": 180,
                                "top": 24,
                                "width": 322,
                                "height": 146,
                            },
                        },
                        {
                            "name": "seg3",
                            "type": "text",
                            "text": "{seg3}",
                            "color": "#141619",
                            "fit": "shrink",
                            "font": font_path,
                            "fontSize": 134,
                            "letterSpacing": 4,
                            "style": {
                                "position": "absolute",
                                "left": 510,
                                "top": 58,
                                "width": 236,
                                "height": 112,
                            },
                        },
                        # Region box (right ~26%): big centered region code
                        {
                            "name": "region_code",
                            "type": "text",
                            "text": region,
                            "color": "#141619",
                            "fit": "shrink",
                            "font": font_path,
                            "fontSize": 124,
                            "letterSpacing": 2,
                            "style": {
                                "position": "absolute",
                                "left": 774,
                                "top": 20,
                                "width": 196,
                                "height": 100,
                            },
                        },
                        # Bottom row: RUS label + bordered Russian tricolor flag
                        {
                            "name": "rus_label",
                            "type": "text",
                            "text": "RUS",
                            "color": "#141619",
                            "font": font_path,
                            "fontSize": 46,
                            "letterSpacing": 1,
                            "style": {
                                "position": "absolute",
                                "left": 776,
                                "top": 126,
                                "width": 108,
                                "height": 46,
                            },
                        },
                        {
                            "name": "flag_border",
                            "type": "box",
                            "color": "#141619",
                            "style": {
                                "position": "absolute",
                                "left": 890,
                                "top": 127,
                                "width": 76,
                                "height": 44,
                            },
                        },
                        {
                            "name": "flag_white",
                            "type": "box",
                            "color": "#ffffff",
                            "style": {
                                "position": "absolute",
                                "left": 892,
                                "top": 129,
                                "width": 72,
                                "height": 13,
                            },
                        },
                        {
                            "name": "flag_blue",
                            "type": "box",
                            "color": "#0039a6",
                            "style": {
                                "position": "absolute",
                                "left": 892,
                                "top": 142,
                                "width": 72,
                                "height": 14,
                            },
                        },
                        {
                            "name": "flag_red",
                            "type": "box",
                            "color": "#d52b1e",
                            "style": {
                                "position": "absolute",
                                "left": 892,
                                "top": 156,
                                "width": 72,
                                "height": 13,
                            },
                        },
                    ],
                },
            },
            "30-15": {
                "background": "#141619",
                "emboss": 1,
                "finish": {
                    "roughness": 0.45,
                    "metallic": 0.12,
                    "fgRoughness": 0.35,
                    "fgMetallic": 0.05,
                },
                "size": [512, 256],
                "root": {
                    "name": "root",
                    "style": {"alignItems": "center", "justifyContent": "center"},
                    "children": [
                        {
                            "name": "plate_border",
                            "type": "box",
                            "color": "#f2f3f5",
                            "stroke": "#141619",
                            "strokeWidth": 8,
                            "radius": 18,
                            "style": {
                                "position": "absolute",
                                "left": 4,
                                "top": 4,
                                "width": 504,
                                "height": 248,
                            },
                        },
                        {
                            "name": "line1",
                            "type": "text",
                            "text": "{plate}",
                            "color": "#141619",
                            "fit": "shrink",
                            "font": font_path,
                            "fontSize": 108,
                            "letterSpacing": 4,
                            "style": {
                                "position": "absolute",
                                "left": 24,
                                "top": 28,
                                "width": 464,
                                "height": 98,
                            },
                        },
                        {
                            "name": "region_code",
                            "type": "text",
                            "text": region,
                            "color": "#141619",
                            "font": font_path,
                            "fontSize": 96,
                            "style": {
                                "position": "absolute",
                                "left": 92,
                                "top": 134,
                                "width": 144,
                                "height": 94,
                            },
                        },
                        {
                            "name": "rus_label",
                            "type": "text",
                            "text": "RUS",
                            "color": "#141619",
                            "font": font_path,
                            "fontSize": 48,
                            "style": {
                                "position": "absolute",
                                "left": 244,
                                "top": 158,
                                "width": 108,
                                "height": 48,
                            },
                        },
                        {
                            "name": "flag_border",
                            "type": "box",
                            "color": "#141619",
                            "style": {
                                "position": "absolute",
                                "left": 360,
                                "top": 160,
                                "width": 72,
                                "height": 44,
                            },
                        },
                        {
                            "name": "flag_white",
                            "type": "box",
                            "color": "#ffffff",
                            "style": {
                                "position": "absolute",
                                "left": 362,
                                "top": 162,
                                "width": 68,
                                "height": 13,
                            },
                        },
                        {
                            "name": "flag_blue",
                            "type": "box",
                            "color": "#0039a6",
                            "style": {
                                "position": "absolute",
                                "left": 362,
                                "top": 175,
                                "width": 68,
                                "height": 14,
                            },
                        },
                        {
                            "name": "flag_red",
                            "type": "box",
                            "color": "#d52b1e",
                            "style": {
                                "position": "absolute",
                                "left": 362,
                                "top": 189,
                                "width": 68,
                                "height": 13,
                            },
                        },
                    ],
                },
            },
        },
        "vars": {
            "plate": {
                "type": "string",
                "default": "{c}{d}{d}{d}{c}{c}",
                "minLength": 6,
                "maxLength": 9,
                "charsets": {
                    "c": RUSSIAN_PLATE_LATIN_CHARS,
                    "d": "0123456789",
                },
            },
            "region": {
                "type": "string",
                "default": region,
                "minLength": 2,
                "maxLength": 3,
            },
        },
        "rusngMeta": {
            "templateId": template_id,
            "country": "RU",
            "regionCode": region,
            "regionName": cfg.region_name,
            "standard": "GOST R 50577-2018 Type 1",
        },
    }


def generate_sample_rus37_plates(
    count: int = 10,
    *,
    seed: int = 37,
    region_code: str = RUSSIAN_PLATE_REGION,
) -> list[str]:
    """Deterministically generate valid GOST R 50577-93 sample plate strings."""
    rng = random.Random(seed)
    plates: list[str] = []
    for _ in range(max(0, count)):
        c1 = rng.choice(RUSSIAN_PLATE_LATIN_CHARS)
        digits = f"{rng.randint(1, 999):03d}"
        c2 = rng.choice(RUSSIAN_PLATE_LATIN_CHARS)
        c3 = rng.choice(RUSSIAN_PLATE_LATIN_CHARS)
        plates.append(f"{c1}{digits}{c2}{c3} {region_code}")
    return plates


def parse_osm_bus_routes(
    elements: Sequence[Mapping[str, Any]],
    *,
    coord_fn: Callable[[float, float], tuple[float, float]] | None = None,
    height_fn: Callable[[float, float], float] | None = None,
) -> list[BusRouteSpec]:
    """Extract :class:`BusRouteSpec` entries from OSM Overpass-style elements.

    Gracefully returns ``[]`` when no valid ``route=bus`` relations or stops exist.
    """
    nodes_by_id: dict[int, Mapping[str, Any]] = {}
    relations: list[Mapping[str, Any]] = []

    for elem in elements:
        etype = elem.get("type")
        if etype == "node" and "id" in elem and "lat" in elem and "lon" in elem:
            nodes_by_id[int(elem["id"])] = elem
        elif etype == "relation":
            tags = elem.get("tags") or {}
            if tags.get("route") == "bus":
                relations.append(elem)

    routes: list[BusRouteSpec] = []
    for idx, rel in enumerate(relations):
        tags = rel.get("tags") or {}
        rel_id = str(rel.get("id", idx + 1))
        route_id = str(tags.get("ref") or rel_id)
        name = str(tags.get("name") or f"Bus Route {route_id}")
        direction = str(tags.get("to") or tags.get("destination") or name)
        color = str(tags.get("colour") or _BUS_ROUTE_COLORS[idx % len(_BUS_ROUTE_COLORS)])
        if not color.startswith("#"):
            color = _BUS_ROUTE_COLORS[idx % len(_BUS_ROUTE_COLORS)]

        stops: list[BusStopSpec] = []
        stop_idx = 0
        for member in rel.get("members") or ():
            if member.get("type") != "node":
                continue
            role = str(member.get("role") or "")
            nid = member.get("ref")
            if nid is None or int(nid) not in nodes_by_id:
                continue
            node = nodes_by_id[int(nid)]
            ntags = node.get("tags") or {}
            is_stop = (
                role in {"stop", "stop_entry_only", "stop_exit_only", "platform", "platform_entry_only", "platform_exit_only"}
                or ntags.get("highway") == "bus_stop"
                or ntags.get("public_transport") in {"platform", "stop_position"}
            )
            if not is_stop:
                continue
            lat = float(node["lat"])
            lon = float(node["lon"])
            x, y = coord_fn(lon, lat) if coord_fn is not None else (lon, lat)
            z = float(height_fn(x, y)) if height_fn is not None else 0.0
            stop_idx += 1
            stop_name = str(ntags.get("name") or f"Stop {stop_idx}")
            stops.append(
                BusStopSpec(
                    stop_id=f"rusng_bs_{route_id}_{stop_idx:02d}",
                    name=stop_name,
                    position=(round(float(x), 3), round(float(y), 3), round(z, 3)),
                    osm_id=str(nid),
                )
            )

        if len(stops) >= 2:
            routes.append(
                BusRouteSpec(
                    route_id=route_id,
                    name=name,
                    direction=direction,
                    stops=stops,
                    color=color,
                    osm_id=rel_id,
                )
            )

    return routes


def _heading_between(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    return round(math.degrees(math.atan2(dy, dx)) % 360.0, 3)


def build_buslines_payload(
    level_id: str,
    routes: Sequence[BusRouteSpec],
    config: LivingWorldConfig | None = None,
) -> dict[str, Any]:
    """Build native BeamNG 0.41 ``buslines/<level>.buslines.json`` payload."""
    cfg = config or LivingWorldConfig()
    out_routes: list[dict[str, Any]] = []

    for route in list(routes)[: max(0, cfg.max_bus_routes)]:
        if len(route.stops) < 2:
            continue
        first = route.stops[0]
        second = route.stops[1]
        spawn_pos = route.spawn_position or first.position
        spawn_heading = (
            route.spawn_heading_deg
            if route.spawn_heading_deg is not None
            else (first.heading_deg if first.heading_deg != 0.0 else _heading_between(first.position, second.position))
        )
        entry: dict[str, Any] = {
            "routeID": str(route.route_id),
            "variance": str(route.variance),
            "name": f"levels.{level_id}.buslines.routes.{route.route_id}{route.variance}",
            "direction": route.direction or route.stops[-1].name,
            "routeColor": route.color,
            "vehicle": {
                "model": route.vehicle_model,
                "config": route.vehicle_config,
            },
            "tasklist": [s.stop_id for s in route.stops],
            "spawnLocation": {
                "pos": {"x": round(float(spawn_pos[0]), 3), "y": round(float(spawn_pos[1]), 3), "z": round(float(spawn_pos[2]), 3)},
                "rotAngAxisF": {"x": 0, "y": 0, "z": 1, "w": round(float(spawn_heading), 3)},
            },
        }
        if route.preview:
            entry["previews"] = [route.preview]
        if route.mission_start_pos is not None:
            mx, my, mz = route.mission_start_pos
            entry["missionStartTriggerPos"] = {"x": round(float(mx), 3), "y": round(float(my), 3), "z": round(float(mz), 3)}
        out_routes.append(entry)

    return {
        "version": 1,
        "routes": out_routes,
    }


def build_bus_stops_metadata(
    level_id: str,
    routes: Sequence[BusRouteSpec],
    config: LivingWorldConfig | None = None,
) -> dict[str, Any]:
    """Build companion stop metadata JSON referencing all exported bus routes."""
    cfg = config or LivingWorldConfig()
    stops_map: dict[str, dict[str, Any]] = {}
    for route in list(routes)[: max(0, cfg.max_bus_routes)]:
        if len(route.stops) < 2:
            continue
        for stop in route.stops:
            existing = stops_map.get(stop.stop_id)
            if existing is None:
                stops_map[stop.stop_id] = {
                    "stopId": stop.stop_id,
                    "name": stop.name,
                    "pos": {
                        "x": round(float(stop.position[0]), 3),
                        "y": round(float(stop.position[1]), 3),
                        "z": round(float(stop.position[2]), 3),
                    },
                    "headingDeg": round(float(stop.heading_deg), 3),
                    "osmId": stop.osm_id,
                    "routeIds": [str(route.route_id)],
                }
            elif str(route.route_id) not in existing["routeIds"]:
                existing["routeIds"].append(str(route.route_id))

    return {
        "schemaVersion": LIVING_WORLD_SCHEMA_VERSION,
        "levelId": level_id,
        "stops": [stops_map[k] for k in sorted(stops_map)],
    }


def build_living_world_schedule(
    level_id: str,
    config: LivingWorldConfig | None = None,
    *,
    district_profiles: Sequence[DistrictTrafficProfile] | None = None,
    schedule_windows: Sequence[TrafficScheduleWindow] | None = None,
    regional_events: Sequence[RegionalEventSpec] | None = None,
) -> dict[str, Any]:
    """Build toggleable ``living_world.json`` traffic & regional event schedule."""
    cfg = config or LivingWorldConfig()
    windows = schedule_windows if schedule_windows is not None else default_traffic_windows()
    districts = district_profiles if district_profiles is not None else default_district_profiles()
    events = regional_events if regional_events is not None else default_regional_events()

    return {
        "schemaVersion": LIVING_WORLD_SCHEMA_VERSION,
        "levelId": level_id,
        "region": {
            "code": cfg.region_code,
            "name": cfg.region_name,
            "plateTemplateId": cfg.plate_template_id,
        },
        "features": {
            "licensePlates": bool(cfg.license_plates_enabled),
            "busLines": bool(cfg.bus_lines_enabled),
            "trafficSchedule": bool(cfg.traffic_schedule_enabled),
            "regionalEvents": bool(cfg.regional_events_enabled),
        },
        "traffic": {
            "enabled": bool(cfg.traffic_schedule_enabled),
            "baseDensity": round(float(cfg.base_traffic_density), 3),
            "windows": [
                {
                    "name": w.name,
                    "startHour": float(w.start_hour),
                    "endHour": float(w.end_hour),
                    "densityMultiplier": float(w.density_multiplier),
                    "speedFactor": float(w.speed_factor),
                    "heavyShare": float(w.heavy_share),
                    "busActive": bool(w.bus_active),
                }
                for w in windows
            ]
            if cfg.traffic_schedule_enabled
            else [],
            "districts": {
                d.district: {
                    "baseDensity": float(d.base_density),
                    "nightMultiplier": float(d.night_multiplier),
                    "peakMultiplier": float(d.peak_multiplier),
                    "description": d.description,
                }
                for d in districts
            }
            if cfg.traffic_schedule_enabled
            else {},
        },
        "events": {
            "enabled": bool(cfg.regional_events_enabled),
            "schedule": [
                {
                    "eventId": e.event_id,
                    "name": e.name,
                    "district": e.district,
                    "startHour": float(e.start_hour),
                    "endHour": float(e.end_hour),
                    "days": list(e.days),
                    "trafficMultiplier": float(e.traffic_multiplier),
                    "activeByDefault": bool(e.active_by_default),
                }
                for e in events
            ]
            if cfg.regional_events_enabled
            else [],
        },
    }


def export_living_world(
    level_dir: str | Path,
    level_id: str,
    *,
    routes: Sequence[BusRouteSpec] = (),
    osm_elements: Sequence[Mapping[str, Any]] | None = None,
    config: LivingWorldConfig | None = None,
    coord_fn: Callable[[float, float], tuple[float, float]] | None = None,
    height_fn: Callable[[float, float], float] | None = None,
    district_profiles: Sequence[DistrictTrafficProfile] | None = None,
    schedule_windows: Sequence[TrafficScheduleWindow] | None = None,
    regional_events: Sequence[RegionalEventSpec] | None = None,
) -> LivingWorldExportResult:
    """Export all enabled living-world artifacts into ``level_dir``."""
    cfg = config or LivingWorldConfig()
    result = LivingWorldExportResult()
    if not cfg.enabled:
        return result

    out_dir = Path(level_dir)

    if cfg.license_plates_enabled:
        plate_path = (
            out_dir
            / "vehicles"
            / "common"
            / "licenseplates"
            / cfg.plate_template_id
            / "licensePlate-default.sktemplate.json"
        )
        _write_json(plate_path, build_license_plate_template(cfg))
        result.plate_template_path = plate_path
        result.files_written.append(plate_path)

    if cfg.bus_lines_enabled:
        effective_routes = list(routes)
        if not effective_routes and osm_elements:
            effective_routes = parse_osm_bus_routes(osm_elements, coord_fn=coord_fn, height_fn=height_fn)
        bus_dir = out_dir / "buslines"
        buslines_path = bus_dir / f"{level_id}.buslines.json"
        busstops_path = bus_dir / f"{level_id}.busstops.json"
        payload = build_buslines_payload(level_id, effective_routes, cfg)
        meta = build_bus_stops_metadata(level_id, effective_routes, cfg)
        _write_json(buslines_path, payload)
        _write_json(busstops_path, meta)
        result.buslines_path = buslines_path
        result.busstops_metadata_path = busstops_path
        result.bus_route_count = len(payload["routes"])
        result.bus_stop_count = len(meta["stops"])
        result.files_written.extend([buslines_path, busstops_path])

    if cfg.traffic_schedule_enabled or cfg.regional_events_enabled:
        cfg_path = out_dir / "living_world.json"
        schedule = build_living_world_schedule(
            level_id,
            cfg,
            district_profiles=district_profiles,
            schedule_windows=schedule_windows,
            regional_events=regional_events,
        )
        _write_json(cfg_path, schedule)
        result.living_world_config_path = cfg_path
        result.files_written.append(cfg_path)

    return result
