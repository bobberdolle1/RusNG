"""Parametric Central Russian architectural grammar for procedural buildings.

Maps OpenStreetMap footprints and tags (``building``, ``building:levels``,
``height``, ``building:material``, ``roof:shape``, ``roof:material``,
``building:colour``, ``roof:colour``, ``shop``, ``amenity``, ``industrial``)
plus regional Ivanovo / Kokhma / Shuya heuristics (seeded deterministically
by ``osm_id``) into a rich :class:`BuildingGrammar` consumed by
:mod:`ivanovo2beam.buildings.mesh` and :mod:`ivanovo2beam.buildings.fences`.

Every resolved attribute records whether it came from an explicit OSM tag or a
regional heuristic in ``grammar.sources``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from ivanovo2beam.buildings.footprints import (
    BuildingFootprint,
    building_class_for,
    is_orthodox_church_footprint,
)
from ivanovo2beam.buildings.mesh import normalize_roof_shape, roof_height_for

if TYPE_CHECKING:  # pragma: no cover - typing only
    pass

#: Named OSM colour values mapped onto linear-ish sRGB tuples in [0, 1].
_NAMED_COLOURS: dict[str, tuple[float, float, float]] = {
    "white": (0.92, 0.92, 0.90),
    "ivory": (0.91, 0.88, 0.78),
    "cream": (0.89, 0.84, 0.72),
    "beige": (0.80, 0.73, 0.60),
    "tan": (0.74, 0.64, 0.49),
    "sand": (0.78, 0.70, 0.54),
    "yellow": (0.85, 0.74, 0.32),
    "ochre": (0.72, 0.55, 0.28),
    "orange": (0.78, 0.44, 0.22),
    "terracotta": (0.66, 0.34, 0.24),
    "red": (0.62, 0.23, 0.20),
    "dark_red": (0.46, 0.18, 0.16),
    "maroon": (0.45, 0.16, 0.18),
    "burgundy": (0.48, 0.18, 0.22),
    "brown": (0.48, 0.32, 0.22),
    "dark_brown": (0.34, 0.22, 0.16),
    "light_brown": (0.64, 0.48, 0.36),
    "green": (0.30, 0.46, 0.32),
    "dark_green": (0.20, 0.34, 0.22),
    "light_green": (0.50, 0.64, 0.48),
    "sage": (0.46, 0.55, 0.44),
    "olive": (0.44, 0.48, 0.28),
    "blue": (0.34, 0.48, 0.64),
    "light_blue": (0.54, 0.68, 0.78),
    "dark_blue": (0.20, 0.30, 0.46),
    "grey": (0.55, 0.55, 0.54),
    "gray": (0.55, 0.55, 0.54),
    "light_grey": (0.74, 0.74, 0.72),
    "light_gray": (0.74, 0.74, 0.72),
    "dark_grey": (0.34, 0.34, 0.36),
    "dark_gray": (0.34, 0.34, 0.36),
    "silver": (0.68, 0.70, 0.72),
    "black": (0.16, 0.16, 0.18),
    "pink": (0.78, 0.60, 0.58),
}

_HOUSE_WALL_PALETTE: tuple[str, ...] = (
    "bld_wood_wall",
    "bld_wood_sage",
    "bld_wood_ochre",
    "bld_wood_blue",
    "bld_brick_residential",
    "bld_plaster_civic",
)

_HOUSE_ROOF_PALETTE: tuple[str, ...] = (
    "bld_roof_slate",
    "bld_roof_metal",
    "bld_roof_metal_green",
    "bld_roof_metal_red",
)

_NALICHNIK_REGIONS: tuple[str, ...] = (
    "win_izba_nalichnik_white",
    "win_izba_nalichnik_blue",
    "win_izba_nalichnik_wood",
)

_PRIVATE_FENCE_PALETTE: tuple[str, ...] = (
    "fence_wood_picket",
    "fence_wood_picket_painted",
    "fence_wood_solid",
    "fence_profnastil_green",
    "fence_profnastil_red",
    "fence_profnastil_galv",
)

_SHOP_SIGN_REGIONS: tuple[str, ...] = (
    "sign_shop_produkty",
    "sign_shop_apteka",
    "sign_shop_avtozapchasti",
    "sign_shop_pekarnya",
    "sign_shop_kafe",
    "sign_shop_khoztovary",
    "sign_shop_parikmakherskaya",
    "sign_shop_odezhda",
)

_KHRUSHCHEVKA_BRICK_STRIPS: tuple[str, ...] = (
    "strip_khrushchevka_brick",
    "strip_khrushchevka_silicate",
    "strip_stalinka_ochre",
    "strip_plaster_terracotta",
)

_PANEL_APARTMENT_STRIPS: tuple[str, ...] = (
    "strip_brezhnevka_panel",
    "strip_brezhnevka_cream",
    "strip_plaster_sage",
)

_COMMERCIAL_UPPER_STRIPS: tuple[str, ...] = (
    "strip_civic_plaster",
    "strip_stalinka_ochre",
    "strip_plaster_sage",
    "strip_khrushchevka_silicate",
    "strip_plaster_terracotta",
)

_CIVIC_STRIPS: tuple[str, ...] = (
    "strip_civic_plaster",
    "strip_stalinka_ochre",
    "strip_plaster_sage",
    "strip_khrushchevka_silicate",
)


def _resolve_shop_sign_region(fp: BuildingFootprint, oid: int) -> str:
    """Select an authentic non-trademarked Cyrillic fascia signboard region from OSM tags."""
    shop = (fp.shop or "").strip().lower()
    amenity = (fp.amenity or "").strip().lower()
    name_l = (fp.name or "").strip().lower()

    if amenity == "pharmacy" or shop in {"chemist", "pharmacy", "medical_supply"} or "аптек" in name_l:
        return "sign_shop_apteka"
    if shop in {"bakery", "pastry", "confectionery"} or "пекарн" in name_l or "хлеб" in name_l:
        return "sign_shop_pekarnya"
    if amenity in {"cafe", "restaurant", "fast_food", "bar", "pub"} or "кафе" in name_l or "столов" in name_l:
        return "sign_shop_kafe"
    if shop in {"car_parts", "tyres", "car_repair", "car", "motorcycle"} or "авто" in name_l:
        return "sign_shop_avtozapchasti"
    if shop in {"hardware", "doityourself", "houseware", "paint", "trade"} or "хоз" in name_l:
        return "sign_shop_khoztovary"
    if shop in {"hairdresser", "beauty", "cosmetics"} or "парикмах" in name_l or "салон" in name_l:
        return "sign_shop_parikmakherskaya"
    if shop in {"clothes", "shoes", "fabric", "tailor", "textiles", "boutique"} or "одежд" in name_l or "ткани" in name_l:
        return "sign_shop_odezhda"
    if shop in {"supermarket", "convenience", "grocery", "greengrocer", "butcher", "dairy", "beverages"} or "продукт" in name_l:
        return "sign_shop_produkty"
    return deterministic_choice(oid, _SHOP_SIGN_REGIONS, 167)


def _splitmix64(value: int) -> int:
    """Deterministic 64-bit mixer independent of Python hash randomization."""
    z = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def deterministic_unit(osm_id: int, salt: int = 0) -> float:
    """Return a deterministic float in ``[0.0, 1.0)`` seeded by ``osm_id`` and ``salt``."""
    base = abs(int(osm_id)) * 2 + (1 if osm_id < 0 else 0)
    mixed = _splitmix64(base ^ _splitmix64(salt + 17))
    return (mixed >> 11) / float(1 << 53)


def deterministic_choice(osm_id: int, options: tuple[str, ...], salt: int = 0) -> str:
    """Pick deterministically from ``options`` based on ``osm_id`` and ``salt``."""
    if not options:
        raise ValueError("options must not be empty")
    idx = int(deterministic_unit(osm_id, salt) * len(options)) % len(options)
    return options[idx]


def parse_osm_colour(value: str | None) -> tuple[float, float, float] | None:
    """Parse an OSM ``building:colour`` or ``roof:colour`` string into RGB ``[0, 1]``."""
    if not value:
        return None
    text = value.strip().lower().replace("-", "_").replace(" ", "_")
    if text in _NAMED_COLOURS:
        return _NAMED_COLOURS[text]
    if text.startswith("#"):
        hex_str = text[1:]
        if len(hex_str) == 3:
            try:
                r = int(hex_str[0] * 2, 16) / 255.0
                g = int(hex_str[1] * 2, 16) / 255.0
                b = int(hex_str[2] * 2, 16) / 255.0
                return (r, g, b)
            except ValueError:
                return None
        if len(hex_str) >= 6:
            try:
                r = int(hex_str[0:2], 16) / 255.0
                g = int(hex_str[2:4], 16) / 255.0
                b = int(hex_str[4:6], 16) / 255.0
                return (r, g, b)
            except ValueError:
                return None
    return None


def _wood_material_from_colour(rgb: tuple[float, float, float]) -> str:
    r, g, b = rgb
    if g > r + 0.06 and g > b + 0.04:
        return "bld_wood_sage"
    if b > r + 0.06 and b >= g:
        return "bld_wood_blue"
    if r > b + 0.14 and g > b + 0.08:
        return "bld_wood_ochre"
    return "bld_wood_wall"


def _roof_material_from_colour(rgb: tuple[float, float, float]) -> str:
    r, g, b = rgb
    if r > g + 0.10 and r > b + 0.10:
        return "bld_roof_metal_red"
    if g > r + 0.06 and g > b + 0.04:
        return "bld_roof_metal_green"
    if max(r, g, b) < 0.25:
        return "bld_roof_tar"
    if abs(r - g) < 0.06 and abs(g - b) < 0.06:
        return "bld_roof_slate" if max(r, g, b) < 0.50 else "bld_roof_metal"
    return "bld_roof_metal"


@dataclass(frozen=True, slots=True)
class BuildingGrammar:
    """Resolved parametric Russian architectural specification for one building."""

    typology: str
    wall_material: str
    roof_material: str
    plinth_material: str
    strip_region: str
    window_region: str
    ground_window_region: str | None
    door_region: str
    stairwell_region: str
    trim_region: str
    canopy_region: str
    balcony_region: str
    roof_shape: str
    roof_height_m: float
    levels: int
    storey_height_m: float
    plinth_height_m: float
    bay_width_m: float
    window_width_m: float
    window_height_m: float
    window_sill_m: float
    window_recess_m: float
    has_nalichniki: bool
    nalichnik_depth_m: float
    has_balconies: bool
    balcony_pattern: str
    has_porch: bool
    has_canopy: bool
    has_parapet: bool
    parapet_height_m: float
    has_rooftop_penthouse: bool
    has_chimney: bool
    has_pilasters: bool
    has_fascia: bool
    eaves_overhang_m: float
    fence_style: str | None
    has_private_yard: bool
    ground_strip_region: str | None = None
    shop_sign_region: str | None = None
    church_typology: str = "none"
    dome_material: str = "bld_dome_gold"
    night_role: str = "residential"
    is_orthodox_church: bool = False
    has_ac_units: bool = False
    has_downspouts: bool = False
    has_street_plaque: bool = False
    pbr_wall_material: str | None = None
    pbr_roof_material: str | None = None
    pbr_frame_style: str = "white"
    addr_street: str = ""
    addr_housenumber: str = ""
    shop_label: str = ""
    sources: dict[str, str] = field(default_factory=dict)
    landmark: str = ""


_DOME_MATERIAL_PALETTE: tuple[str, ...] = (
    "bld_dome_gold",
    "bld_dome_gold",
    "bld_dome_gold",
    "bld_dome_green",
    "bld_dome_green",
    "bld_dome_blue",
    "bld_dome_blue",
)


def _resolve_church_typology(fp: BuildingFootprint, oid: int) -> str:
    """Select Orthodox church sub-typology from OSM shape, height, area, and tags."""
    btag = (fp.building_tag or fp.tags.get("building") or fp.tags.get("building:part") or "").strip().lower()
    tower_type = (fp.tags.get("tower:type") or "").strip().lower()
    roof_hint = (fp.roof_shape or fp.tags.get("roof:shape") or "").strip().lower()
    name_l = (fp.name or fp.tags.get("name") or "").strip().lower()
    area = float(fp.area_m2)
    height = float(fp.height_m)

    if (
        btag == "bell_tower"
        or tower_type == "bell_tower"
        or "колокольн" in name_l
        or "звонниц" in name_l
        or (height >= 38.0 and area <= 350.0)
        or (area < 120.0 and height >= 22.0)
    ):
        return "bell_tower"
    if roof_hint in {"pyramidal", "cone"} or "шатров" in name_l:
        return "tent_roof"
    if btag == "cathedral" or area >= 220.0 or "собор" in name_l:
        return "five_dome"
    if 80.0 <= area < 220.0 and not roof_hint and deterministic_unit(oid, 307) < 0.18:
        return "tent_roof"
    return "single_dome"


def _resolve_dome_material(fp: BuildingFootprint, oid: int) -> str:
    """Pick metallic Orthodox dome material (respecting OSM ``roof:colour`` when set)."""
    rgb = parse_osm_colour(fp.roof_colour)
    if rgb is not None:
        r, g, b = rgb
        if b > r + 0.08 and b > g + 0.04:
            return "bld_dome_blue"
        if g > r + 0.06 and g > b + 0.04:
            return "bld_dome_green"
        if r > 0.65 and g > 0.50 and b < 0.40:
            return "bld_dome_gold"
    return deterministic_choice(oid, _DOME_MATERIAL_PALETTE, 313)


def _infer_typology(fp: BuildingFootprint) -> tuple[str, str]:
    """Classify a footprint into a Russian typology key and record the decision reason."""
    btag = (fp.building_tag or fp.tags.get("building") or fp.klass or "yes").strip().lower()
    amenity = (fp.amenity or fp.tags.get("amenity") or "").strip().lower()
    mat = (fp.material or "").strip().lower()
    arch = (fp.tags.get("building:architecture") or "").strip().lower()
    name_l = (fp.name or "").strip().lower()
    levels = max(1.0, float(fp.levels))
    area = float(fp.area_m2)
    storey_h = float(fp.height_m) / max(1.0, float(fp.levels))

    # Strict non-Orthodox guard: mosques, synagogues, temples, Catholic/Protestant
    # and other non-Orthodox place_of_worship buildings MUST NEVER become Orthodox churches.
    if btag in {"mosque", "synagogue", "temple", "shrine", "pagoda", "gurdwara", "kingdom_hall"}:
        return ("place_of_worship_other", f"osm:non_orthodox_building={btag}")
    if fp.klass == "church" or btag in {"church", "cathedral", "chapel", "monastery", "bell_tower"} or amenity == "place_of_worship":
        if is_orthodox_church_footprint(fp):
            return ("church", "osm:orthodox_church")
        return ("place_of_worship_other", "osm:non_orthodox_place_of_worship")

    if fp.klass == "school" or btag in {"school", "kindergarten", "college", "university"} or amenity in {
        "school",
        "kindergarten",
        "college",
        "university",
    }:
        return ("civic_soviet", "osm:civic_school")

    if fp.klass == "hospital" or btag in {"hospital", "clinic"} or amenity in {"hospital", "clinic"}:
        return ("civic_soviet", "osm:civic_hospital")

    if fp.klass == "garage" or btag in {"garage", "garages", "carport"}:
        return ("garage", "osm:building=garage")

    if fp.klass == "shed" or btag in {"shed", "barn", "hut", "outbuilding", "farm_auxiliary", "greenhouse"}:
        return ("shed", "osm:building=shed")

    if fp.klass == "industrial" or btag in {
        "industrial",
        "factory",
        "mill",
        "textile",
        "works",
        "warehouse",
        "hangar",
        "manufacture",
    } or fp.industrial:
        if btag in {"warehouse", "hangar"} or fp.industrial in {"warehouse", "storage", "logistics"}:
            return ("industrial_warehouse", "osm:industrial_warehouse")
        if mat in {"brick", "red_brick"} or btag in {"mill", "textile", "factory", "manufacture"} or (
            "мануфактур" in name_l or "фабрик" in name_l or "комбинат" in name_l
        ):
            return ("industrial_mill", "heuristic:ivanovo_textile_mill")
        if mat in {"metal", "steel", "corrugated_metal"}:
            return ("industrial_warehouse", "osm:building:material=metal")
        return (
            "industrial_mill" if deterministic_unit(fp.osm_id, 11) < 0.70 else "industrial_warehouse",
            "heuristic:industrial_split",
        )

    if fp.klass == "apartments" or btag in {"apartments", "dormitory", "hotel", "residential"}:
        if levels >= 10.0 or fp.height_m >= 31.0:
            return ("modern_residential", "heuristic:levels>=10")
        if levels >= 6.0 or fp.height_m >= 18.0:
            return ("brezhnevka_panel", "heuristic:levels>=6")
        if 3.0 <= levels <= 5.5 and (
            arch in {"stalinist", "stalinka", "neoclassical", "empire"}
            or "сталин" in name_l
            or (fp.height_source == "height" and storey_h >= 3.25)
        ):
            return ("stalinka", "heuristic:stalinka_tall_storeys")
        if mat in {"concrete", "panel", "precast"}:
            return ("khrushchevka_panel", "osm:material=panel")
        if mat in {"brick", "red_brick"}:
            return ("khrushchevka_brick", "osm:material=brick")
        if levels <= 2.5 and area < 220.0:
            return ("house_brick", "heuristic:low_rise_residential")
        return (
            "khrushchevka_brick" if deterministic_unit(fp.osm_id, 23) < 0.58 else "khrushchevka_panel",
            "heuristic:khrushchevka_split",
        )

    if fp.klass == "commercial" or btag in {"commercial", "retail", "supermarket", "office", "kiosk", "pavilion", "mall"} or fp.shop:
        return ("commercial_retail", "osm:commercial_or_shop")

    if fp.klass == "house" or btag in {"house", "detached", "semidetached_house", "terrace", "dacha", "cottage", "cabin", "bungalow", "allotment_house", "farm"}:
        if mat in {"brick", "red_brick", "concrete", "plaster", "stucco", "stone", "aerated_concrete"}:
            return ("house_brick", "osm:material=masonry")
        if mat in {"wood", "timber", "log"}:
            return ("izba_wood", "osm:material=wood")
        if btag in {"cottage"} or (area > 190.0 and levels >= 2.0):
            return ("house_brick", "heuristic:large_cottage")
        if deterministic_unit(fp.osm_id, 31) < 0.72:
            return ("izba_wood", "heuristic:central_russian_izba")
        return ("house_brick", "heuristic:brick_private_house")

    # Fallback for building=yes (using enclosing OSM landuse zone when present)
    lu = (fp.landuse_zone or fp.tags.get("landuse") or "").strip().lower()
    if lu == "garages":
        return ("garage", "osm:landuse=garages")
    if lu == "allotments":
        if area < 45.0:
            return ("shed", "osm:landuse=allotments_shed")
        return ("izba_wood", "osm:landuse=allotments_dacha")
    if lu == "industrial":
        if area < 40.0:
            return ("shed", "osm:landuse=industrial_aux")
        if mat in {"brick", "red_brick"} or area >= 600.0:
            return ("industrial_mill", "osm:landuse=industrial_mill")
        return ("industrial_warehouse", "osm:landuse=industrial_warehouse")
    if lu in {"commercial", "retail"}:
        return ("commercial_retail", f"osm:landuse={lu}")
    if lu == "residential":
        if area < 35.0 and levels <= 1.5:
            return ("shed", "osm:landuse=residential_shed")
        if area <= 260.0 and levels <= 2.5:
            if mat in {"brick", "plaster", "concrete"}:
                return ("house_brick", "osm:landuse=residential_brick")
            if deterministic_unit(fp.osm_id, 37) < 0.72:
                return ("izba_wood", "osm:landuse=residential_izba")
            return ("house_brick", "osm:landuse=residential_house")
        if levels >= 6.0 or fp.height_m >= 18.0:
            return ("brezhnevka_panel", "osm:landuse=residential_highrise")
        return ("khrushchevka_brick", "osm:landuse=residential_midrise")

    if area < 35.0 and levels <= 1.5:
        return ("shed", "heuristic:small_yes_shed")
    if area <= 260.0 and levels <= 2.5:
        if mat in {"brick", "plaster", "concrete"}:
            return ("house_brick", "osm:material=masonry_yes")
        if deterministic_unit(fp.osm_id, 37) < 0.70:
            return ("izba_wood", "heuristic:yes_private_izba")
        return ("house_brick", "heuristic:yes_private_brick")
    if levels >= 6.0 or fp.height_m >= 18.0:
        return ("brezhnevka_panel", "heuristic:tall_yes_panel")
    if levels >= 3.0:
        return ("khrushchevka_brick", "heuristic:midrise_yes_brick")
    return ("commercial_retail", "heuristic:large_low_yes")


def classify_building_grammar(
    footprint: BuildingFootprint,
    *,
    overrides: dict[str, Any] | None = None,
) -> BuildingGrammar:
    """Resolve an OSM :class:`BuildingFootprint` into a complete :class:`BuildingGrammar`."""
    oid = int(footprint.osm_id)
    typology, typo_src = _infer_typology(footprint)
    landmark = ""
    if oid == 88559633 and not footprint.part:
        # OSM building=yes, six storeys: town hall with shopfronts, not a panel block.
        typology, typo_src = "commercial_retail", "landmark:central_hotel"
        landmark = "central_hotel"
    elif oid == 123304196 and typology == "church" and not footprint.part:
        landmark = "preobrazhensky"
    sources: dict[str, str] = {"typology": typo_src}

    mat_hint = (footprint.material or "").strip().lower()
    roof_mat_hint = (footprint.roof_material or "").strip().lower()
    wall_rgb = parse_osm_colour(footprint.building_colour)
    roof_rgb = parse_osm_colour(footprint.roof_colour)

    # 1. Wall material & LOD1/LOD0 strip selection (rich Central Russian architectural variety)
    if typology == "izba_wood":
        if wall_rgb is not None:
            wall_mat = _wood_material_from_colour(wall_rgb)
            sources["wall_material"] = "osm:building:colour"
        else:
            wall_mat = deterministic_choice(oid, ("bld_wood_wall", "bld_wood_sage", "bld_wood_ochre", "bld_wood_blue"), 41)
            sources["wall_material"] = "heuristic:izba_palette"
        strip_region = {
            "bld_wood_sage": "strip_izba_painted_sage",
            "bld_wood_blue": "strip_izba_painted_blue",
            "bld_wood_ochre": "strip_izba_painted_ochre",
        }.get(wall_mat, "strip_izba_wood_white")
    elif typology == "house_brick":
        if mat_hint in {"plaster", "stucco"} or (wall_rgb is not None and min(wall_rgb) > 0.65):
            wall_mat = "bld_plaster_civic"
            sources["wall_material"] = "osm:material_or_colour"
        else:
            wall_mat = deterministic_choice(
                oid,
                ("bld_brick_residential", "bld_brick_khrushchevka", "bld_plaster_civic", "bld_brick_residential"),
                43,
            )
            sources["wall_material"] = "heuristic:house_brick_palette"
        strip_region = "strip_izba_brick_cottage"
    elif typology == "khrushchevka_brick":
        wall_mat = "bld_brick_khrushchevka"
        if mat_hint in {"plaster", "stucco"}:
            strip_region = deterministic_choice(oid, ("strip_stalinka_ochre", "strip_plaster_terracotta", "strip_plaster_sage"), 44)
            sources["wall_material"] = "osm:material"
        elif wall_rgb is not None and wall_rgb[0] > 0.72 and wall_rgb[1] > 0.68 and wall_rgb[2] > 0.60:
            strip_region = "strip_khrushchevka_silicate"
            sources["wall_material"] = "osm:building:colour"
        else:
            strip_region = deterministic_choice(oid, _KHRUSHCHEVKA_BRICK_STRIPS, 45)
            sources["wall_material"] = "heuristic:khrushchevka_brick"
    elif typology == "khrushchevka_panel":
        wall_mat = "bld_concrete_panel"
        strip_region = deterministic_choice(oid, _PANEL_APARTMENT_STRIPS, 46)
        sources["wall_material"] = "heuristic:khrushchevka_panel"
    elif typology == "stalinka":
        wall_mat = "bld_plaster_civic" if mat_hint not in {"brick", "red_brick"} else "bld_brick_khrushchevka"
        strip_region = deterministic_choice(oid, ("strip_stalinka_ochre", "strip_plaster_terracotta", "strip_civic_plaster"), 45)
        sources["wall_material"] = "heuristic:stalinka_plaster"
    elif typology == "modern_residential":
        wall_mat = "bld_concrete_panel" if mat_hint not in {"brick", "red_brick"} else "bld_brick_khrushchevka"
        strip_region = deterministic_choice(oid, ("strip_brezhnevka_cream", "strip_brezhnevka_panel", "strip_plaster_sage", "strip_khrushchevka_silicate"), 55)
        sources["wall_material"] = "heuristic:modern_residential"
    elif typology == "brezhnevka_panel":
        if mat_hint in {"brick", "red_brick"}:
            wall_mat = "bld_brick_khrushchevka"
            strip_region = deterministic_choice(oid, ("strip_khrushchevka_brick", "strip_khrushchevka_silicate"), 48)
            sources["wall_material"] = "osm:material"
        else:
            wall_mat = "bld_concrete_panel"
            strip_region = deterministic_choice(oid, _PANEL_APARTMENT_STRIPS, 49)
            sources["wall_material"] = "heuristic:brezhnevka_panel"
    elif typology == "industrial_mill":
        wall_mat = "bld_brick_industrial"
        strip_region = "strip_industrial_brick"
        sources["wall_material"] = "heuristic:ivanovo_mill"
    elif typology == "industrial_warehouse":
        wall_mat = deterministic_choice(
            oid,
            ("bld_concrete_panel", "bld_brick_industrial", "bld_brick_khrushchevka"),
            47,
        )
        strip_region = deterministic_choice(
            oid,
            ("strip_industrial_brick", "strip_khrushchevka_silicate", "strip_brezhnevka_panel"),
            50,
        )
        sources["wall_material"] = "heuristic:warehouse"
    elif typology == "commercial_retail":
        if mat_hint in {"brick", "red_brick"}:
            wall_mat = "bld_brick_khrushchevka"
            strip_region = deterministic_choice(oid, ("strip_khrushchevka_brick", "strip_khrushchevka_silicate"), 51)
        else:
            wall_mat = "bld_plaster_civic"
            strip_region = deterministic_choice(oid, _COMMERCIAL_UPPER_STRIPS, 52)
        sources["wall_material"] = "osm:material" if mat_hint else "heuristic:commercial_plaster"
    elif typology == "civic_soviet":
        wall_mat = "bld_brick_khrushchevka" if mat_hint in {"brick", "red_brick"} else "bld_plaster_civic"
        strip_region = deterministic_choice(oid, _CIVIC_STRIPS, 54)
        sources["wall_material"] = "osm:material" if mat_hint else "heuristic:civic_plaster"
    elif typology == "place_of_worship_other":
        # Respect non-Orthodox worship buildings neutrally without Orthodox domes/crosses
        wall_mat = "bld_brick_khrushchevka" if mat_hint in {"brick", "red_brick"} else "bld_plaster_civic"
        strip_region = "strip_civic_plaster"
        sources["wall_material"] = "osm:non_orthodox_worship"
    elif typology == "church":
        wall_mat = "bld_brick_industrial" if mat_hint in {"brick", "red_brick"} else "bld_plaster_civic"
        strip_region = "strip_civic_plaster"
        sources["wall_material"] = "osm:material" if mat_hint else "heuristic:church_whitewash"
    elif typology == "garage":
        wall_mat = "bld_concrete_panel" if oid % 2 == 0 else "bld_brick_khrushchevka"
        strip_region = "strip_industrial_brick"
        sources["wall_material"] = "heuristic:garage"
    else:  # shed
        wall_mat = "bld_wood_shed"
        strip_region = "strip_izba_wood_white"
        sources["wall_material"] = "heuristic:shed_timber"

    # 2. Roof shape & material
    default_roof_by_typo = {
        "izba_wood": "gable" if deterministic_unit(oid, 53) < 0.72 else "hip",
        "house_brick": "hip" if deterministic_unit(oid, 59) < 0.55 else "gable",
        "khrushchevka_brick": "flat" if footprint.levels >= 4.0 else "hip",
        "khrushchevka_panel": "flat",
        "stalinka": "hip",
        "brezhnevka_panel": "flat",
        "modern_residential": "flat",
        "commercial_retail": "flat",
        "industrial_mill": "clerestory" if footprint.area_m2 > 450.0 else "gable",
        "industrial_warehouse": "gable" if deterministic_unit(oid, 61) < 0.65 else "skillion",
        "civic_soviet": "flat" if footprint.levels >= 2.0 else "hip",
        "place_of_worship_other": "hip",
        "church": "church_cupola",
        "garage": "skillion" if deterministic_unit(oid, 67) < 0.65 else "flat",
        "shed": "gable" if deterministic_unit(oid, 71) < 0.60 else "skillion",
    }

    if footprint.roof_shape:
        norm = normalize_roof_shape(footprint.roof_shape, default_roof_by_typo.get(typology, "gable"))
        roof_shape = "church_cupola" if typology == "church" and norm in {"gable", "hip"} else norm
        sources["roof_shape"] = "osm:roof:shape"
    else:
        roof_shape = default_roof_by_typo.get(typology, building_class_for(footprint.klass).roof)
        sources["roof_shape"] = f"heuristic:{typology}"

    if roof_shape == "flat":
        roof_mat = "bld_roof_tar"
        sources["roof_material"] = "heuristic:flat_tar"
    elif roof_mat_hint in {"tar_paper", "bitumen", "asphalt", "gravel", "concrete"}:
        roof_mat = "bld_roof_tar"
        sources["roof_material"] = "osm:roof:material"
    elif roof_mat_hint in {"slate", "eternit", "asbestos", "shifer"}:
        roof_mat = "bld_roof_slate"
        sources["roof_material"] = "osm:roof:material"
    elif roof_mat_hint in {"metal", "steel", "tin", "zinc", "copper", "corrugated_metal"}:
        roof_mat = _roof_material_from_colour(roof_rgb) if roof_rgb is not None else "bld_roof_metal"
        sources["roof_material"] = "osm:roof:material"
    elif roof_rgb is not None:
        roof_mat = _roof_material_from_colour(roof_rgb)
        sources["roof_material"] = "osm:roof:colour"
    elif typology in {"izba_wood", "house_brick"}:
        roof_mat = deterministic_choice(oid, _HOUSE_ROOF_PALETTE, 73)
        sources["roof_material"] = "heuristic:house_roof_palette"
    elif typology in {"khrushchevka_brick", "civic_soviet"} and roof_shape != "flat":
        roof_mat = deterministic_choice(oid, ("bld_roof_metal", "bld_roof_slate", "bld_roof_metal_red", "bld_roof_metal_green"), 75)
        sources["roof_material"] = "heuristic:pitched_urban_roof"
    elif typology in {"industrial_mill", "industrial_warehouse", "garage"}:
        roof_mat = "bld_roof_metal" if oid % 2 == 0 else "bld_roof_slate"
        sources["roof_material"] = "heuristic:industrial_metal"
    elif typology == "church":
        roof_mat = "bld_roof_metal_green" if oid % 2 == 0 else "bld_roof_metal"
        sources["roof_material"] = "heuristic:church_roof"
    elif typology == "shed":
        roof_mat = "bld_roof_slate" if oid % 3 != 0 else "bld_roof_metal"
        sources["roof_material"] = "heuristic:shed_roof"
    else:
        roof_mat = "bld_roof_tar"
        sources["roof_material"] = "heuristic:default_tar"

    # Roof height
    base_roof_shape = "hip" if roof_shape == "church_cupola" else ("gable" if roof_shape == "clerestory" else roof_shape)
    if footprint.roof_height_m is not None:
        roof_height_m = max(0.0, float(footprint.roof_height_m))
        sources["roof_height"] = "osm:roof:height"
    elif roof_shape == "flat":
        roof_height_m = 0.0
        sources["roof_height"] = "heuristic:flat"
    else:
        roof_height_m = roof_height_for(footprint.ring, base_roof_shape)
        if typology == "izba_wood":
            # Central Russian izba pitched roof (0.35-0.45 half-depth pitch)
            roof_height_m = max(1.5, min(4.3, roof_height_m * 1.25))
        elif typology == "industrial_mill" and roof_shape == "clerestory":
            roof_height_m = max(1.6, min(4.0, roof_height_m))
        sources["roof_height"] = "heuristic:footprint_pitch"

    # 3. Storeys & facade rhythm (realistic Russian 0.35-0.65 m tsokol plinth heights)
    levels_int = max(1, int(round(footprint.levels)))
    if footprint.part and footprint.min_height_m > 0.0:
        plinth_height_m = 0.0
    elif typology in {"garage", "shed"}:
        plinth_height_m = 0.20
    elif typology in {"izba_wood", "house_brick"}:
        plinth_height_m = 0.40
    elif typology in {"commercial_retail", "civic_soviet", "church"}:
        plinth_height_m = 0.42
    elif typology in {"brezhnevka_panel", "modern_residential"}:
        plinth_height_m = 0.65
    else:
        plinth_height_m = 0.54

    storey_height_m = max(2.4, float(footprint.height_m) / float(levels_int))

    is_ground_commercial = bool(
        footprint.shop
        or footprint.amenity in {"cafe", "restaurant", "bank", "pharmacy", "post_office", "fast_food", "bar", "bakery", "clinic", "dentist"}
    )
    if typology == "izba_wood":
        window_region = deterministic_choice(oid, _NALICHNIK_REGIONS, 79)
        trim_region = "trim_nalichnik_eaves"
        door_region = "door_house_wood"
        bay_width_m = 2.4 + deterministic_unit(oid, 107) * 0.5
        window_width_m = 1.05
        window_height_m = min(1.45, max(1.0, storey_height_m * 0.45))
        window_sill_m = 0.85
        has_nalichniki = True
        nalichnik_depth_m = 0.08
    elif typology == "house_brick":
        window_region = "win_apt_white_2pane"
        trim_region = "trim_concrete_cornice"
        door_region = "door_house_wood"
        bay_width_m = 2.6 + deterministic_unit(oid, 107) * 0.5
        window_width_m = 1.25
        window_height_m = min(1.50, max(1.05, storey_height_m * 0.48))
        window_sill_m = 0.85
        has_nalichniki = False
        nalichnik_depth_m = 0.05
    elif typology in {"khrushchevka_brick", "khrushchevka_panel", "stalinka", "brezhnevka_panel", "modern_residential"}:
        window_region = "win_apt_white_2pane" if typology in {"brezhnevka_panel", "modern_residential"} or deterministic_unit(oid, 83) < 0.65 else "win_apt_wood_3pane"
        trim_region = "trim_concrete_cornice"
        door_region = "door_apt_entrance"
        bay_width_m = 3.2 if typology in {"brezhnevka_panel", "modern_residential"} else (3.4 if typology == "stalinka" else 3.0)
        window_width_m = 1.55 if typology == "stalinka" else 1.45
        window_height_m = min(1.85 if typology == "stalinka" else 1.55, max(1.15, storey_height_m * (0.56 if typology == "stalinka" else 0.52)))
        window_sill_m = 0.82
        has_nalichniki = False
        nalichnik_depth_m = 0.06 if typology == "stalinka" else 0.04
    elif typology == "industrial_mill":
        window_region = "win_industrial_arch"
        trim_region = "trim_concrete_cornice"
        door_region = "door_garage_metal"
        bay_width_m = 3.8
        window_width_m = 1.75
        window_height_m = min(2.8, max(1.6, storey_height_m * 0.60))
        window_sill_m = 1.05
        has_nalichniki = False
        nalichnik_depth_m = 0.06
    elif typology == "industrial_warehouse":
        window_region = "win_industrial_arch"
        trim_region = "trim_metal_canopy"
        door_region = "door_garage_metal"
        bay_width_m = 5.0
        window_width_m = 2.0
        window_height_m = 1.1
        window_sill_m = max(1.4, footprint.height_m * 0.55)
        has_nalichniki = False
        nalichnik_depth_m = 0.0
    elif typology == "commercial_retail":
        window_region = "win_shop_storefront" if levels_int == 1 else "win_apt_white_2pane"
        trim_region = "trim_concrete_cornice"
        door_region = "door_apt_entrance"
        bay_width_m = 3.4
        window_width_m = 1.85
        window_height_m = min(1.9, max(1.3, storey_height_m * 0.56))
        window_sill_m = 0.65
        has_nalichniki = False
        nalichnik_depth_m = 0.04
    elif typology == "civic_soviet":
        window_region = "win_apt_wood_3pane"
        trim_region = "trim_concrete_cornice"
        door_region = "door_apt_entrance"
        bay_width_m = 3.2
        window_width_m = 1.70
        window_height_m = min(1.85, max(1.3, storey_height_m * 0.55))
        window_sill_m = 0.80
        has_nalichniki = False
        nalichnik_depth_m = 0.05
    elif typology == "church":
        window_region = "win_industrial_arch"
        trim_region = "trim_concrete_cornice"
        door_region = "door_house_wood"
        bay_width_m = 3.4
        window_width_m = 0.95
        window_height_m = min(2.6, max(1.5, footprint.height_m * 0.38))
        window_sill_m = 1.4
        has_nalichniki = False
        nalichnik_depth_m = 0.06
    elif typology == "place_of_worship_other":
        window_region = "win_industrial_arch"
        trim_region = "trim_concrete_cornice"
        door_region = "door_house_wood"
        bay_width_m = 3.4
        window_width_m = 1.15
        window_height_m = min(2.4, max(1.3, footprint.height_m * 0.35))
        window_sill_m = 1.1
        has_nalichniki = False
        nalichnik_depth_m = 0.04
    elif typology == "garage":
        # Garages MUST NOT have residential windows!
        window_region = "door_garage_metal"
        trim_region = "trim_metal_canopy"
        door_region = "door_garage_metal"
        bay_width_m = 3.4
        window_width_m = 0.0
        window_height_m = 0.0
        window_sill_m = 0.0
        has_nalichniki = False
        nalichnik_depth_m = 0.0
    else:  # shed
        window_region = "win_izba_nalichnik_wood"
        trim_region = "trim_nalichnik_eaves"
        door_region = "door_house_wood"
        bay_width_m = 3.5
        window_width_m = 0.70
        window_height_m = 0.70
        window_sill_m = 1.1
        has_nalichniki = False
        nalichnik_depth_m = 0.02

    # 4. Appendages (balconies, porches, canopies, parapets, chimneys, storefronts, fences)
    is_apartment = typology in {"khrushchevka_brick", "khrushchevka_panel", "stalinka", "brezhnevka_panel", "modern_residential"}
    # Authentic Russian urban streetscape: ~45% of multi-storey apartment blocks host built-in ground-floor shops
    has_builtin_urban_shop = (
        is_apartment
        and levels_int >= 3
        and not footprint.part
        and footprint.area_m2 >= 240.0
        and deterministic_unit(oid, 163) < 0.45
    )
    has_ground_storefront = is_ground_commercial or typology == "commercial_retail" or has_builtin_urban_shop
    ground_window_region = "win_shop_storefront" if has_ground_storefront else None
    ground_strip_region = (
        ("strip_commercial_shop_brick" if "brick" in strip_region else "strip_commercial_shop")
        if has_ground_storefront
        else None
    )
    shop_sign_region = _resolve_shop_sign_region(footprint, oid) if has_ground_storefront else None

    has_balconies = is_apartment and levels_int >= 3 and not footprint.part
    balcony_pattern = (
        ("loggia" if typology in {"brezhnevka_panel", "modern_residential"} and oid % 2 == 0 else "alternating")
        if has_balconies
        else "none"
    )
    has_porch = typology in {"izba_wood", "house_brick"} and not footprint.part and footprint.area_m2 >= 32.0
    has_canopy = (is_apartment or typology in {"commercial_retail", "civic_soviet"}) and not footprint.part
    has_parapet = roof_shape == "flat" and typology in {
        "khrushchevka_brick",
        "khrushchevka_panel",
        "stalinka",
        "brezhnevka_panel",
        "modern_residential",
        "commercial_retail",
        "civic_soviet",
        "industrial_mill",
        "industrial_warehouse",
    }
    parapet_height_m = 0.55 if is_apartment else (0.40 if has_parapet else 0.0)
    has_rooftop_penthouse = (
        (typology in {"brezhnevka_panel", "modern_residential"} and levels_int >= 6 and footprint.area_m2 >= 220.0)
        or (is_apartment and levels_int >= 5 and footprint.area_m2 >= 300.0)
    )
    has_chimney = (
        (typology in {"izba_wood", "house_brick"} and deterministic_unit(oid, 89) < 0.75)
        or (typology == "industrial_mill" and footprint.area_m2 >= 300.0)
    )
    has_pilasters = typology in {"industrial_mill", "stalinka", "civic_soviet", "church"}
    has_fascia = has_ground_storefront
    eaves_overhang_m = (
        0.0
        if roof_shape == "flat"
        else (0.36 + deterministic_unit(oid, 109) * 0.14 if typology in {"izba_wood", "house_brick"} else 0.25)
    )

    is_ortho = typology == "church" and is_orthodox_church_footprint(footprint)
    church_typology = _resolve_church_typology(footprint, oid) if is_ortho else "none"
    dome_material = _resolve_dome_material(footprint, oid) if is_ortho else "bld_dome_gold"
    if landmark == "preobrazhensky":
        dome_material = "bld_dome_blue"
        roof_mat = "bld_roof_metal_blue"
        sources["roof_material"] = "landmark:preobrazhensky"
    if typology in {"garage", "shed"}:
        night_role = "none"
    elif typology in {"industrial_mill", "industrial_warehouse"}:
        night_role = "industrial"
    elif typology == "commercial_retail":
        night_role = "commercial"
    elif typology in {"church", "civic_soviet", "place_of_worship_other"}:
        night_role = "landmark"
    else:
        night_role = "residential"

    has_ac_units = (is_apartment or typology == "commercial_retail") and levels_int >= 2 and not footprint.part
    has_downspouts = (is_apartment or typology in {"commercial_retail", "civic_soviet", "industrial_mill", "church"}) and not footprint.part
    has_street_plaque = (is_apartment or typology in {"commercial_retail", "civic_soviet"}) and not footprint.part

    # Real BeamNG 0.41 scanned Photo-PBR wall/roof/frame selection (100% universal & OSM-driven)
    arch_hint = (footprint.tags.get("building:architecture") or "").strip().lower()
    if typology == "industrial_mill":
        pbr_wall_material = "bld_pbr_brick_old" if deterministic_unit(oid, 211) < 0.65 else "bld_pbr_brick_red"
        pbr_frame_style = "dark"
    elif typology == "industrial_warehouse":
        pbr_wall_material = "bld_pbr_panel_grey" if wall_mat == "bld_concrete_panel" else "bld_pbr_brick_red"
        pbr_frame_style = "dark"
    elif arch_hint in {"constructivism", "constructivist", "avant-garde"} or (
        typology in {"civic_soviet", "commercial_retail"}
        and (footprint.tags.get("heritage") or "").strip() != ""
        and levels_int >= 4
    ):
        # Iconic Central Russian Constructivist palette (cool blue-grey or warm ochre stucco + dark frames)
        pbr_wall_material = "bld_pbr_plaster_grey" if (oid % 2 == 0 or wall_rgb is None) else "bld_pbr_plaster_ochre"
        if wall_rgb is not None:
            r_c, g_c, b_c = wall_rgb
            if r_c > b_c + 0.12 and g_c > b_c + 0.06:
                pbr_wall_material = "bld_pbr_plaster_ochre"
            elif r_c > g_c + 0.10:
                pbr_wall_material = "bld_pbr_plaster_terracotta"
            elif abs(r_c - g_c) < 0.08 and b_c >= r_c - 0.04:
                pbr_wall_material = "bld_pbr_plaster_grey"
        pbr_frame_style = "dark"
    elif typology == "khrushchevka_brick":
        pbr_wall_material = {
            "strip_khrushchevka_brick": "bld_pbr_brick_ochre",
            "strip_khrushchevka_silicate": "bld_pbr_brick_silicate",
            "strip_stalinka_ochre": "bld_pbr_plaster_ochre",
            "strip_plaster_terracotta": "bld_pbr_plaster_terracotta",
        }.get(strip_region, "bld_pbr_brick_silicate")
        pbr_frame_style = "white" if deterministic_unit(oid, 223) < 0.65 else "dark"
    elif typology in {"khrushchevka_panel", "brezhnevka_panel", "modern_residential"}:
        pbr_wall_material = {
            "strip_brezhnevka_panel": "bld_pbr_panel_grey",
            "strip_brezhnevka_cream": "bld_pbr_panel_cream",
            "strip_plaster_sage": "bld_pbr_plaster_sage",
            "strip_khrushchevka_silicate": "bld_pbr_brick_silicate",
        }.get(strip_region, "bld_pbr_panel_grey")
        pbr_frame_style = "white" if deterministic_unit(oid, 227) < 0.72 else "dark"
    elif typology == "stalinka":
        pbr_wall_material = {
            "strip_stalinka_ochre": "bld_pbr_plaster_ochre",
            "strip_plaster_terracotta": "bld_pbr_plaster_terracotta",
            "strip_civic_plaster": "bld_pbr_plaster_cream",
        }.get(strip_region, "bld_pbr_plaster_ochre")
        pbr_frame_style = "wood" if deterministic_unit(oid, 229) < 0.55 else "white"
    elif typology == "commercial_retail":
        pbr_wall_material = {
            "strip_khrushchevka_brick": "bld_pbr_brick_red",
            "strip_khrushchevka_silicate": "bld_pbr_brick_silicate",
            "strip_stalinka_ochre": "bld_pbr_plaster_ochre",
            "strip_plaster_sage": "bld_pbr_plaster_sage",
            "strip_plaster_terracotta": "bld_pbr_plaster_terracotta",
        }.get(strip_region, "bld_pbr_plaster_grey")
        pbr_frame_style = "dark"
    elif typology == "civic_soviet":
        if mat_hint in {"brick", "red_brick"}:
            pbr_wall_material = "bld_pbr_brick_red"
        else:
            pbr_wall_material = {
                "strip_stalinka_ochre": "bld_pbr_plaster_ochre",
                "strip_plaster_sage": "bld_pbr_plaster_sage",
                "strip_khrushchevka_silicate": "bld_pbr_brick_silicate",
            }.get(strip_region, "bld_pbr_plaster_cream")
        pbr_frame_style = "dark" if deterministic_unit(oid, 233) < 0.55 else "wood"
    elif typology == "house_brick":
        pbr_wall_material = "bld_pbr_brick_red" if wall_mat == "bld_brick_residential" else "bld_pbr_plaster_cream"
        pbr_frame_style = "white"
    elif typology == "izba_wood":
        pbr_wall_material = wall_mat
        pbr_frame_style = "wood"
    elif typology == "church":
        pbr_wall_material = None  # keep dedicated smooth Orthodox lime-plaster whitewash
        pbr_frame_style = "wood"
    else:
        pbr_wall_material = None
        pbr_frame_style = "dark"

    if roof_mat == "bld_roof_tar":
        pbr_roof_material: str | None = "bld_pbr_roof_tar"
    elif roof_mat == "bld_roof_slate":
        pbr_roof_material = "bld_pbr_roof_slate"
    elif roof_mat == "bld_roof_metal":
        pbr_roof_material = "bld_pbr_roof_metal"
    else:
        pbr_roof_material = None

    addr_street = (footprint.tags.get("addr:street") or "").strip()
    addr_housenumber = (footprint.tags.get("addr:housenumber") or "").strip()
    raw_name = (footprint.name or footprint.tags.get("name") or "").strip()
    shop_label = raw_name if (has_ground_storefront and raw_name and len(raw_name) <= 22) else ""

    # Private-sector yard & fence assignment
    is_private_house = typology in {"izba_wood", "house_brick"} and not footprint.part and footprint.area_m2 <= 420.0
    if is_private_house:
        if typology == "izba_wood":
            fence_style = deterministic_choice(
                oid,
                ("fence_wood_picket", "fence_wood_picket_painted", "fence_wood_solid", "fence_profnastil_green"),
                97,
            )
        else:
            fence_style = deterministic_choice(
                oid,
                ("fence_profnastil_green", "fence_profnastil_red", "fence_profnastil_galv", "fence_wood_picket_painted"),
                101,
            )
        has_private_yard = True
    elif typology in {"industrial_mill", "industrial_warehouse"} and not footprint.part:
        fence_style = "fence_concrete_po2"
        has_private_yard = False
    else:
        fence_style = None
        has_private_yard = False

    grammar = BuildingGrammar(
        typology=typology,
        wall_material=wall_mat,
        roof_material=roof_mat,
        plinth_material="bld_plinth_stone",
        strip_region=strip_region,
        window_region=window_region,
        ground_window_region=ground_window_region,
        door_region=door_region,
        stairwell_region="win_stairwell",
        trim_region=trim_region,
        canopy_region="trim_metal_canopy",
        balcony_region="balcony_panel_concrete",
        roof_shape=roof_shape,
        roof_height_m=roof_height_m,
        levels=levels_int,
        storey_height_m=storey_height_m,
        plinth_height_m=plinth_height_m,
        bay_width_m=bay_width_m,
        window_width_m=window_width_m,
        window_height_m=window_height_m,
        window_sill_m=window_sill_m,
        window_recess_m=0.09 if typology not in {"garage", "shed", "industrial_warehouse"} else 0.04,
        has_nalichniki=has_nalichniki,
        nalichnik_depth_m=nalichnik_depth_m,
        has_balconies=has_balconies,
        balcony_pattern=balcony_pattern,
        has_porch=has_porch,
        has_canopy=has_canopy,
        has_parapet=has_parapet,
        parapet_height_m=parapet_height_m,
        has_rooftop_penthouse=has_rooftop_penthouse,
        has_chimney=has_chimney,
        has_pilasters=has_pilasters,
        has_fascia=has_fascia,
        eaves_overhang_m=eaves_overhang_m,
        fence_style=fence_style,
        has_private_yard=has_private_yard,
        ground_strip_region=ground_strip_region,
        shop_sign_region=shop_sign_region,
        church_typology=church_typology,
        dome_material=dome_material,
        night_role=night_role,
        is_orthodox_church=is_ortho,
        has_ac_units=has_ac_units,
        has_downspouts=has_downspouts,
        has_street_plaque=has_street_plaque,
        pbr_wall_material=pbr_wall_material,
        pbr_roof_material=pbr_roof_material,
        pbr_frame_style=pbr_frame_style,
        addr_street=addr_street,
        addr_housenumber=addr_housenumber,
        shop_label=shop_label,
        sources=sources,
        landmark=landmark,
    )
    if overrides:
        allowed_fields = {
            "typology",
            "wall_material",
            "roof_material",
            "plinth_material",
            "roof_shape",
            "roof_height_m",
            "levels",
            "has_balconies",
            "has_porch",
            "has_canopy",
            "has_parapet",
            "fence_style",
            "has_private_yard",
        }
        patch = {k: v for k, v in overrides.items() if k in allowed_fields}
        if patch:
            new_sources = dict(grammar.sources)
            for k in patch:
                new_sources[k] = "local_override"
            if "wall_material" in patch and "pbr_wall_material" not in overrides:
                patch["pbr_wall_material"] = None
            if "roof_material" in patch and "pbr_roof_material" not in overrides:
                patch["pbr_roof_material"] = None
            grammar = replace(grammar, sources=new_sources, **patch)
    return grammar


__all__ = [
    "BuildingGrammar",
    "classify_building_grammar",
    "deterministic_choice",
    "deterministic_unit",
    "parse_osm_colour",
]
