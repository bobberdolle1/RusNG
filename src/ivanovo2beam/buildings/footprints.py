"""Building footprint extraction from OpenStreetMap.

Footprints are taken from closed ``building=*`` ways and ``type=multipolygon``
building relations, projected to the metric world plane, classified into
architectural typologies, and given height, base offsets, and courtyard holes.

Height resolution order:
1. explicit ``height`` tag, in metres ("12", "12 m", "40'");
2. ``building:levels`` multiplied by the class's storey height;
3. the class default from :data:`BUILDING_CLASSES`.

For multi-height ``building:part`` volumes:
- ``min_height`` or ``building:min_level`` determines base height above ground;
- ``roof:shape`` and ``roof:height`` define roof form;
- ``building:material`` provides PBR material hints.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import linemerge, polygonize
from shapely.validation import make_valid

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from ivanovo2beam.gis.projection import RegionProjection
    from ivanovo2beam.osm.types import OsmData, OsmRelation, OsmWay


@dataclass(frozen=True, slots=True)
class BuildingClass:
    """Default massing for one kind of building.

    Attributes:
        key: Stable identifier, also the archetype family name.
        title: Human-readable description.
        levels: Storey count used when the tags are silent.
        level_height_m: Storey height, used to turn levels into metres.
        height_m: Height used when neither ``height`` nor ``building:levels``
            is tagged.
        roof: Roof form, ``"flat"``, ``"gable"`` or ``"hip"``.
        colour: Diffuse RGB in ``[0, 1]``, used for the generated material.
        min_area_m2: Footprints smaller than this are dropped as noise.
    """

    key: str
    title: str
    levels: float
    level_height_m: float
    height_m: float
    roof: str
    colour: tuple[float, float, float]
    min_area_m2: float = 20.0

    def height_for_levels(self, levels: float) -> float:
        """Return the height implied by a storey count."""
        return max(2.5, levels * self.level_height_m)


#: OSM ``building`` values mapped onto archetypes. Anything not listed falls
#: back to ``"yes"``.
BUILDING_CLASSES: dict[str, BuildingClass] = {
    "house": BuildingClass(
        key="house",
        title="Detached or semi-detached wooden house / izba / dacha",
        levels=1.0,
        level_height_m=3.0,
        height_m=3.6,
        roof="gable",
        colour=(0.64, 0.56, 0.46),
    ),
    "apartments": BuildingClass(
        key="apartments",
        title="Apartment block (Khrushchevka or Brezhnevka)",
        levels=5.0,
        level_height_m=3.0,
        height_m=15.0,
        roof="flat",
        colour=(0.68, 0.64, 0.60),
        min_area_m2=60.0,
    ),
    "industrial": BuildingClass(
        key="industrial",
        title="Industrial textile mill or factory",
        levels=1.0,
        level_height_m=6.0,
        height_m=9.0,
        roof="gable",
        colour=(0.58, 0.58, 0.60),
        min_area_m2=80.0,
    ),
    "commercial": BuildingClass(
        key="commercial",
        title="Shop, office, civic or retail",
        levels=2.0,
        level_height_m=3.6,
        height_m=7.5,
        roof="flat",
        colour=(0.66, 0.63, 0.61),
    ),
    "garage": BuildingClass(
        key="garage",
        title="Garage or carport",
        levels=1.0,
        level_height_m=2.5,
        height_m=2.6,
        roof="flat",
        colour=(0.58, 0.56, 0.54),
        min_area_m2=10.0,
    ),
    "shed": BuildingClass(
        key="shed",
        title="Shed, barn or outbuilding",
        levels=1.0,
        level_height_m=2.6,
        height_m=2.8,
        roof="gable",
        colour=(0.50, 0.44, 0.38),
        min_area_m2=8.0,
    ),
    "school": BuildingClass(
        key="school",
        title="School, college or kindergarten",
        levels=3.0,
        level_height_m=3.6,
        height_m=12.0,
        roof="flat",
        colour=(0.74, 0.70, 0.62),
        min_area_m2=100.0,
    ),
    "hospital": BuildingClass(
        key="hospital",
        title="Hospital or clinic",
        levels=4.0,
        level_height_m=3.6,
        height_m=16.0,
        roof="flat",
        colour=(0.78, 0.78, 0.76),
        min_area_m2=100.0,
    ),
    "church": BuildingClass(
        key="church",
        title="Church, chapel or monastery",
        levels=1.0,
        level_height_m=6.0,
        height_m=12.0,
        roof="gable",
        colour=(0.80, 0.76, 0.68),
    ),
    "yes": BuildingClass(
        key="yes",
        title="Building, type untagged",
        levels=1.5,
        level_height_m=2.8,
        height_m=4.2,
        roof="gable",
        colour=(0.66, 0.60, 0.52),
    ),
}

#: OSM tag values mapped onto archetype keys.
_TAG_TO_CLASS: dict[str, str] = {
    "house": "house",
    "detached": "house",
    "semidetached_house": "house",
    "terrace": "house",
    "bungalow": "house",
    "static_caravan": "house",
    "cabin": "house",
    "dacha": "house",
    "cottage": "house",
    "shack": "house",
    "allotment_house": "house",
    "farm": "house",
    "apartments": "apartments",
    "residential": "apartments",
    "dormitory": "apartments",
    "barracks": "apartments",
    "hotel": "apartments",
    "industrial": "industrial",
    "factory": "industrial",
    "warehouse": "industrial",
    "hangar": "industrial",
    "manufacture": "industrial",
    "mill": "industrial",
    "textile": "industrial",
    "works": "industrial",
    "commercial": "commercial",
    "retail": "commercial",
    "supermarket": "commercial",
    "office": "commercial",
    "kiosk": "commercial",
    "pavilion": "commercial",
    "mall": "commercial",
    "civic": "commercial",
    "public": "commercial",
    "government": "commercial",
    "townhall": "commercial",
    "theatre": "commercial",
    "museum": "commercial",
    "garage": "garage",
    "garages": "garage",
    "carport": "garage",
    "service": "garage",
    "shed": "shed",
    "barn": "shed",
    "hut": "shed",
    "outbuilding": "shed",
    "ruins": "shed",
    "conservatory": "shed",
    "farm_auxiliary": "shed",
    "greenhouse": "shed",
    "stable": "shed",
    "cowshed": "shed",
    "school": "school",
    "college": "school",
    "university": "school",
    "kindergarten": "school",
    "hospital": "hospital",
    "clinic": "hospital",
    "church": "church",
    "cathedral": "church",
    "chapel": "church",
    "mosque": "yes",
    "temple": "yes",
    "synagogue": "yes",
    "monastery": "church",
    "bell_tower": "church",
    "yes": "yes",
}

_FLOAT_RE = re.compile(r"-?\d+(?:[.,]\d+)?")
_FEET_RE = re.compile(r"^\s*(-?\d+(?:[.,]\d+)?)\s*'\s*$")


def building_class_for(tag_value: str | None) -> BuildingClass:
    """Return the archetype for an OSM ``building`` tag value.

    Args:
        tag_value: The tag value, e.g. ``"apartments"``.

    Returns:
        The matching :class:`BuildingClass`, falling back to the untagged
        archetype for anything unrecognised.
    """
    key = (tag_value or "yes").strip().lower()
    return BUILDING_CLASSES[_TAG_TO_CLASS.get(key, "yes")]


def parse_height_m(value: str | None) -> float | None:
    """Parse an OSM ``height`` tag into metres.

    Accepts ``"12"``, ``"12 m"``, ``"12.5"``, ``"12,5"`` and ``"40'"``.
    """
    if not value:
        return None
    text = value.strip()
    feet = _FEET_RE.match(text)
    if feet:
        metres = float(feet.group(1).replace(",", ".")) * 0.3048
        return metres if 2.0 <= metres <= 700.0 else None
    match = _FLOAT_RE.search(text.replace(",", "."))
    if match is None:
        return None
    metres = float(match.group())
    return metres if 2.0 <= metres <= 700.0 else None


def parse_min_height_m(value: str | None) -> float | None:
    """Parse an OSM ``min_height`` tag into metres.

    Accepts ``"3"``, ``"3.5 m"``, ``"0"``.
    """
    if not value:
        return None
    text = value.strip()
    feet = _FEET_RE.match(text)
    if feet:
        metres = float(feet.group(1).replace(",", ".")) * 0.3048
        return metres if 0.0 <= metres <= 700.0 else None
    match = _FLOAT_RE.search(text.replace(",", "."))
    if match is None:
        return None
    metres = float(match.group())
    return metres if 0.0 <= metres <= 700.0 else None


def parse_levels(value: str | None) -> float | None:
    """Parse an OSM ``building:levels`` tag."""
    if not value:
        return None
    match = _FLOAT_RE.search(value.replace(",", "."))
    if match is None:
        return None
    levels = float(match.group())
    return levels if 0.5 <= levels <= 60.0 else None


    #: Architectural tags preserved on BuildingFootprint.tags for grammar synthesis.
_PRESERVED_TAG_KEYS: tuple[str, ...] = (
    "building",
    "building:part",
    "building:levels",
    "building:min_level",
    "building:material",
    "building:colour",
    "material",
    "colour",
    "height",
    "min_height",
    "roof:shape",
    "roof:material",
    "roof:colour",
    "roof:height",
    "roof:levels",
    "shop",
    "amenity",
    "office",
    "craft",
    "industrial",
    "man_made",
    "historic",
    "tourism",
    "landuse",
    "name",
    "addr:street",
    "addr:housenumber",
    "wikidata",
    "entrance",
    "heritage",
    "religion",
    "denomination",
    "worship",
    "building:architecture",
    "tower:type",
)


#: Denominations accepted for Russian Orthodox church geometry.
ORTHODOX_DENOMINATIONS: frozenset[str] = frozenset(
    {
        "orthodox",
        "russian_orthodox",
        "eastern_orthodox",
        "old_believers",
        "old_believer",
        "starover",
        "christian_orthodox",
    }
)

#: Non-Orthodox building tags that MUST NEVER receive onion domes or Orthodox crosses.
_NON_ORTHODOX_BUILDING_TAGS: frozenset[str] = frozenset(
    {
        "mosque",
        "synagogue",
        "temple",
        "shrine",
        "pagoda",
        "gurdwara",
        "kingdom_hall",
        "basilica",
        "kirk",
    }
)

#: Explicit non-Orthodox name hints (RU/EN) guarding against untagged worship buildings.
_NON_ORTHODOX_NAME_MARKERS: tuple[str, ...] = (
    "мечеть",
    "mosque",
    "синагог",
    "synagogue",
    "костёл",
    "костел",
    "кирха",
    "католич",
    "catholic",
    "лютеран",
    "lutheran",
    "протестант",
    "protestant",
    "баптист",
    "baptist",
    "будд",
    "buddh",
    "дацан",
    "индуист",
    "hindu",
    "кришн",
    "армянск",
)

#: Orthodox building / part tags qualifying when religion/denomination pass the guard.
_ORTHODOX_BUILDING_TAGS: frozenset[str] = frozenset(
    {"church", "cathedral", "chapel", "monastery", "bell_tower"}
)

#: Orthodox worship name markers (used only when religion/denomination are compatible).
_ORTHODOX_NAME_MARKERS: tuple[str, ...] = (
    "колокольн",
    "звонниц",
    "храм",
    "церков",
    "собор",
    "часовн",
    "монастыр",
    "лавр",
)


def is_orthodox_church_footprint(fp: BuildingFootprint) -> bool:
    """Return True ONLY when ``fp`` is safe to render with Russian Orthodox architecture.

    Enforces a strict OSM tag guard on ``building``, ``religion``, ``denomination``,
    ``amenity``, and name cues so mosques, synagogues, Buddhist/Hindu temples,
    Catholic/Protestant churches, and other non-Orthodox ``place_of_worship``
    buildings are NEVER converted into Orthodox churches.
    """
    btag = (fp.building_tag or fp.tags.get("building") or fp.tags.get("building:part") or "").strip().lower()
    if not btag and fp.klass == "church":
        btag = "church"
    amenity = (fp.amenity or fp.tags.get("amenity") or "").strip().lower()
    religion = (fp.religion or fp.tags.get("religion") or "").strip().lower()
    denomination = (fp.denomination or fp.tags.get("denomination") or "").strip().lower()
    tower_type = (fp.tags.get("tower:type") or "").strip().lower()
    name_l = (fp.name or fp.tags.get("name") or "").strip().lower()

    if btag in _NON_ORTHODOX_BUILDING_TAGS:
        return False
    if religion and religion not in {"christian", "orthodox", "russian_orthodox"}:
        return False
    if denomination and denomination not in ORTHODOX_DENOMINATIONS:
        return False
    if any(marker in name_l for marker in _NON_ORTHODOX_NAME_MARKERS):
        return False

    if btag in _ORTHODOX_BUILDING_TAGS:
        return True
    if tower_type == "bell_tower":
        return True
    if fp.part and btag in {"tower", "nave", "apse", "bell_tower"} and any(
        m in name_l for m in _ORTHODOX_NAME_MARKERS
    ):
        return True
    if amenity == "place_of_worship":
        if religion in {"orthodox", "russian_orthodox"} or denomination in ORTHODOX_DENOMINATIONS:
            return True
        if religion == "christian" and not denomination:
            return True
        if not religion and not denomination and any(m in name_l for m in _ORTHODOX_NAME_MARKERS):
            return True
        return False
    return False


def parse_min_level(value: str | None) -> float | None:
    """Parse an OSM ``building:min_level`` tag."""
    if not value:
        return None
    match = _FLOAT_RE.search(value.replace(",", "."))
    if match is None:
        return None
    lvl = float(match.group())
    return lvl if 0.0 <= lvl <= 60.0 else None


def parse_roof_levels(value: str | None) -> float | None:
    """Parse an OSM ``roof:levels`` tag."""
    if not value:
        return None
    match = _FLOAT_RE.search(value.replace(",", "."))
    if match is None:
        return None
    lvl = float(match.group())
    return lvl if 0.5 <= lvl <= 10.0 else None


def _extract_way_entrances(
    way: OsmWay,
    osm: OsmData,
    projection: RegionProjection,
) -> tuple[tuple[float, float, str], ...]:
    """Extract world ``(x, y, entrance_type)`` points from tagged nodes on a building way."""
    if not osm.node_tags:
        return ()
    out: list[tuple[float, float, str]] = []
    seen_nodes: set[int] = set()
    for nid in way.nodes:
        if nid in seen_nodes:
            continue
        seen_nodes.add(nid)
        ntags = osm.node_tags.get(nid)
        if not ntags:
            continue
        ent = ntags.get("entrance")
        if not ent or ent in {"no", "none"}:
            continue
        coord = osm.nodes.get(nid)
        if coord is None:
            continue
        wx, wy = projection.geo_to_world(coord[0], coord[1])
        out.append((float(wx), float(wy), ent.strip().lower()))
    return tuple(out)


def _collect_preserved_tags(tags: Any) -> dict[str, str]:
    """Keep relevant architectural OSM tags without copying bloated unrelated metadata."""
    if not tags:
        return {}
    return {k: str(tags[k]) for k in _PRESERVED_TAG_KEYS if k in tags and tags[k] != ""}


@dataclass(slots=True)
class BuildingFootprint:
    """One building's footprint in world metres.

    Attributes:
        osm_id: Source OSM way or relation id.
        ring: ``(n, 2)`` closed exterior ring of world ``(x, y)`` metres.
        klass: Archetype key.
        height_m: Total height above ground in metres.
        levels: Storey count, whether tagged or defaulted.
        name: Building or operator name when tagged.
        area_m2: Footprint area in square metres (net area).
        height_source: ``"height"``, ``"levels"`` or ``"default"``.
        min_height_m: Base elevation above ground in metres (for building:part).
        holes: Optional tuple of closed ``(m, 2)`` inner courtyard rings.
        roof_shape: Optional roof form (``"flat"``, ``"gable"``, ``"hip"``).
        roof_height_m: Optional explicit roof height.
        material: Optional material hint (``"brick"``, ``"concrete"``, ``"plaster"``, ``"wood"``).
        part: Whether this is a ``building:part`` volume.
        building_tag: Raw OSM ``building`` or ``building:part`` tag value.
        roof_material: Optional OSM ``roof:material`` hint.
        building_colour: Optional OSM ``building:colour`` / ``colour`` string.
        roof_colour: Optional OSM ``roof:colour`` string.
        shop: Optional OSM ``shop`` tag value.
        amenity: Optional OSM ``amenity`` tag value.
        industrial: Optional OSM ``industrial`` tag value.
        man_made: Optional OSM ``man_made`` tag value.
        historic: Optional OSM ``historic`` tag value.
        source_relation_id: Original positive OSM relation id when extracted from a multipolygon.
        entrances: Tagged perimeter ``entrance=*`` coordinates ``(x, y, kind)``.
        landuse_zone: Enclosing OSM ``landuse=*`` zone (e.g. ``"residential"``, ``"industrial"``).
        tags: Preserved architectural OSM tag dictionary.
    """

    osm_id: int
    ring: NDArray[np.float64]
    klass: str
    height_m: float
    levels: float
    name: str
    area_m2: float
    height_source: str
    min_height_m: float = 0.0
    holes: tuple[NDArray[np.float64], ...] = ()
    roof_shape: str | None = None
    roof_height_m: float | None = None
    material: str | None = None
    part: bool = False
    building_tag: str = ""
    roof_material: str | None = None
    building_colour: str | None = None
    roof_colour: str | None = None
    shop: str = ""
    amenity: str = ""
    industrial: str = ""
    man_made: str = ""
    historic: str = ""
    source_relation_id: int | None = None
    entrances: tuple[tuple[float, float, str], ...] = ()
    landuse_zone: str = ""
    religion: str = ""
    denomination: str = ""
    tags: dict[str, str] = field(default_factory=dict)

    @property
    def centroid(self) -> tuple[float, float]:
        """Return the footprint centroid in world metres."""
        try:
            poly = Polygon(self.ring, self.holes)
            if poly.is_valid and not poly.is_empty:
                c = poly.centroid
                return (float(c.x), float(c.y))
        except Exception:
            pass
        pts = self.ring[:-1] if len(self.ring) > 1 and np.array_equal(
            self.ring[0], self.ring[-1]
        ) else self.ring
        x = pts[:, 0]
        y = pts[:, 1]
        cross = x * np.roll(y, -1) - np.roll(x, -1) * y
        area = cross.sum() / 2.0
        if abs(area) < 1e-9:
            return (float(x.mean()), float(y.mean()))
        cx = ((x + np.roll(x, -1)) * cross).sum() / (6.0 * area)
        cy = ((y + np.roll(y, -1)) * cross).sum() / (6.0 * area)
        return (float(cx), float(cy))


@dataclass(slots=True)
class FootprintStats:
    """Diagnostics from footprint extraction."""

    buildings: int = 0
    parts: int = 0
    relations: int = 0
    skipped_area: int = 0
    skipped_invalid: int = 0
    skipped_degenerate: int = 0
    skipped_relations: int = 0
    by_class: dict[str, int] = field(default_factory=dict)
    by_height_source: dict[str, int] = field(default_factory=dict)
    total_area_m2: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary."""
        return {
            "buildings": self.buildings,
            "parts": self.parts,
            "relations": self.relations,
            "skipped_area": self.skipped_area,
            "skipped_invalid": self.skipped_invalid,
            "skipped_degenerate": self.skipped_degenerate,
            "skipped_relations": self.skipped_relations,
            "by_class": self.by_class or {},
            "by_height_source": self.by_height_source or {},
            "total_area_km2": round(self.total_area_m2 / 1e6, 4),
        }


def _ring_from_points(
    points: NDArray[np.float64], tolerance_m: float
) -> NDArray[np.float64] | None:
    """Close, validate and simplify a ring."""
    if points.shape[0] < 3:
        return None
    closed = points
    if not np.array_equal(points[0], points[-1]):
        closed = np.vstack((points, points[0]))
    if closed.shape[0] < 4:
        return None

    polygon = Polygon(closed)
    if not polygon.is_valid:
        repaired = make_valid(polygon)
        if repaired.is_empty:
            return None
        if repaired.geom_type == "MultiPolygon":
            repaired = max(repaired.geoms, key=lambda g: g.area)
        if repaired.geom_type != "Polygon" or repaired.is_empty:
            return None
        polygon = repaired
    if polygon.area <= 0:
        return None

    if tolerance_m > 0:
        simplified = polygon.simplify(tolerance_m, preserve_topology=True)
        if simplified.geom_type == "Polygon" and simplified.area > 0:
            polygon = simplified

    coords = np.asarray(polygon.exterior.coords, dtype=np.float64)
    if coords.shape[0] < 4:
        return None
    return ensure_counter_clockwise(coords)


def _assemble_multipolygon(
    relation: OsmRelation,
    osm: OsmData,
    projection: RegionProjection,
    simplify_tolerance_m: float,
    ways_by_id: dict[int, OsmWay],
) -> list[Polygon]:
    """Assemble outer and inner ways of a multipolygon relation into Polygons."""
    outers: list[LineString] = []
    inners: list[LineString] = []

    for mtype, ref, role in relation.members:
        if mtype != "way":
            continue
        way = ways_by_id.get(ref)
        if way is None:
            continue
        coords = osm.way_coords(way)
        if len(coords) < 2:
            continue
        lons = np.asarray([c[0] for c in coords], dtype=np.float64)
        lats = np.asarray([c[1] for c in coords], dtype=np.float64)
        xs, ys = projection.geo_to_world_array(lons, lats)
        line = LineString(np.column_stack((xs, ys)))
        if not line.is_empty and line.length > 0:
            if role in {"outer", ""}:
                outers.append(line)
            elif role == "inner":
                inners.append(line)

    if not outers:
        return []

    try:
        merged_outer = linemerge(outers)
        outer_polys = list(polygonize(merged_outer))
    except Exception:
        outer_polys = []

    if not outer_polys:
        # Fallback: try closed ways directly
        for line in outers:
            if line.is_ring and len(line.coords) >= 4:
                p = Polygon(line)
                if p.is_valid and p.area > 0:
                    outer_polys.append(p)

    if not outer_polys:
        return []

    inner_polys: list[Polygon] = []
    if inners:
        try:
            merged_inner = linemerge(inners)
            inner_polys = list(polygonize(merged_inner))
        except Exception:
            pass
        if not inner_polys:
            for line in inners:
                if line.is_ring and len(line.coords) >= 4:
                    p = Polygon(line)
                    if p.is_valid and p.area > 0:
                        inner_polys.append(p)

    assembled: list[Polygon] = []
    for outer_poly in outer_polys:
        if not outer_poly.is_valid or outer_poly.area <= 0:
            continue
        # Find which inner polygons belong to this outer polygon
        holes = []
        for inner in inner_polys:
            if outer_poly.contains(inner.representative_point()):
                holes.append(inner.exterior.coords)
        try:
            poly = Polygon(outer_poly.exterior.coords, holes)
            if not poly.is_valid:
                poly = make_valid(poly)
            if isinstance(poly, MultiPolygon):
                assembled.extend([p for p in poly.geoms if p.area > 0])
            elif isinstance(poly, Polygon) and poly.area > 0:
                assembled.append(poly)
        except Exception:
            assembled.append(outer_poly)

    if simplify_tolerance_m > 0:
        simplified: list[Polygon] = []
        for poly in assembled:
            simp = poly.simplify(simplify_tolerance_m, preserve_topology=True)
            if isinstance(simp, Polygon) and simp.area > 0:
                simplified.append(simp)
            elif isinstance(simp, MultiPolygon):
                simplified.extend([p for p in simp.geoms if p.area > 0])
        assembled = simplified

    return assembled


_RELEVANT_LANDUSE_ZONES = frozenset(
    {"residential", "industrial", "commercial", "retail", "allotments", "garages"}
)


def _extract_landuse_zones(
    osm: OsmData,
    projection: RegionProjection,
) -> tuple[Any | None, list[tuple[Polygon, str]]]:
    """Build an STRtree of relevant OSM landuse polygons for building=yes disambiguation."""
    from shapely import STRtree as _STRtree

    items: list[tuple[Polygon, str]] = []
    for way in osm.ways:
        lu = (way.tags.get("landuse") or "").strip().lower()
        if lu not in _RELEVANT_LANDUSE_ZONES or not way.is_closed:
            continue
        coords = osm.way_coords(way)
        if len(coords) < 4:
            continue
        lons = np.asarray([c[0] for c in coords], dtype=np.float64)
        lats = np.asarray([c[1] for c in coords], dtype=np.float64)
        xs, ys = projection.geo_to_world_array(lons, lats)
        poly = Polygon(np.column_stack((xs, ys)))
        if not poly.is_valid:
            poly = make_valid(poly)
            if poly.geom_type == "MultiPolygon":
                poly = max(poly.geoms, key=lambda g: g.area)
        if poly.geom_type == "Polygon" and poly.area > 10.0:
            items.append((poly, lu))
    if not items:
        return (None, [])
    return (_STRtree([p for p, _ in items]), items)


def _lookup_landuse_zone(
    ring: NDArray[np.float64],
    landuse_tree: Any | None,
    landuse_items: Sequence[tuple[Polygon, str]],
) -> str:
    """Return the enclosing OSM landuse zone for a footprint centroid, if any."""
    if landuse_tree is None or not landuse_items:
        return ""
    from shapely.geometry import Point as _Point

    cx = float(ring[:-1, 0].mean())
    cy = float(ring[:-1, 1].mean())
    pt = _Point(cx, cy)
    for idx in landuse_tree.query(pt):
        poly, zone = landuse_items[int(idx)]
        if poly.contains(pt):
            return zone
    return ""


def extract_buildings(
    osm: OsmData,
    projection: RegionProjection,
    *,
    clip_bounds: tuple[float, float, float, float] | None = None,
    simplify_tolerance_m: float = 1.0,
    max_buildings: int | None = None,
) -> tuple[list[BuildingFootprint], FootprintStats]:
    """Extract building footprints and building:parts from parsed OSM data.

    Supports closed ways, multi-height building:part volumes, and type=multipolygon
    relations with inner courtyard holes.
    """
    stats = FootprintStats(by_class={}, by_height_source={})
    buildings: list[BuildingFootprint] = []
    ways_by_id: dict[int, OsmWay] = {w.id: w for w in osm.ways}
    landuse_tree, landuse_items = _extract_landuse_zones(osm, projection)

    # Track member ways of building relations so they aren't duplicated
    relation_way_ids: set[int] = set()

    # Process multipolygon building relations
    for relation in osm.relations:
        is_mp = relation.tags.get("type") == "multipolygon"
        is_bld = "building" in relation.tags or "building:part" in relation.tags
        if not (is_mp and is_bld):
            continue

        tag = relation.tags.get("building") or relation.tags.get("building:part")
        klass = building_class_for(tag)
        polys = _assemble_multipolygon(
            relation, osm, projection, simplify_tolerance_m, ways_by_id
        )
        if not polys:
            stats.skipped_relations += 1
            continue

        # Mark member ways as absorbed
        for _, ref, _ in relation.members:
            relation_way_ids.add(ref)

        rel_height = parse_height_m(relation.tags.get("height"))
        source = "height"
        if rel_height is None:
            levels = parse_levels(relation.tags.get("building:levels"))
            if levels is not None:
                rel_height = klass.height_for_levels(levels)
                source = "levels"
            else:
                levels = klass.levels
                rel_height = klass.height_m
                source = "default"
        else:
            levels = parse_levels(relation.tags.get("building:levels")) or round(
                rel_height / klass.level_height_m, 1
            )

        min_h = parse_min_height_m(relation.tags.get("min_height"))
        if min_h is None:
            min_lvl = parse_min_level(relation.tags.get("building:min_level"))
            min_h = min_lvl * klass.level_height_m if min_lvl is not None else 0.0

        roof_shape = relation.tags.get("roof:shape")
        roof_h = parse_height_m(relation.tags.get("roof:height"))
        if roof_h is None:
            roof_lvls = parse_roof_levels(relation.tags.get("roof:levels"))
            if roof_lvls is not None:
                roof_h = max(1.2, roof_lvls * 2.4)
        mat = relation.tags.get("building:material") or relation.tags.get("material")
        roof_mat = relation.tags.get("roof:material")
        bld_colour = relation.tags.get("building:colour") or relation.tags.get("colour")
        roof_colour = relation.tags.get("roof:colour")
        preserved_tags = _collect_preserved_tags(relation.tags)

        for p_idx, poly in enumerate(polys):
            area = float(poly.area)
            if area < klass.min_area_m2:
                stats.skipped_area += 1
                continue

            exterior_ring = ensure_counter_clockwise(
                np.asarray(poly.exterior.coords, dtype=np.float64)
            )
            holes = tuple(
                np.asarray(inner.coords, dtype=np.float64) for inner in poly.interiors
            )

            if clip_bounds is not None:
                x0, y0, x1, y1 = clip_bounds
                xs_r = exterior_ring[:, 0]
                ys_r = exterior_ring[:, 1]
                width = float(xs_r.max() - xs_r.min())
                depth = float(ys_r.max() - ys_r.min())
                cx = float((xs_r.min() + xs_r.max()) / 2.0)
                cy = float((ys_r.min() + ys_r.max()) / 2.0)
                span_x = max(0.0, x1 - x0)
                span_y = max(0.0, y1 - y0)
                if not (x0 <= cx <= x1 and y0 <= cy <= y1) or (
                    span_x > 0 and span_y > 0 and (width > span_x or depth > span_y)
                ):
                    stats.skipped_invalid += 1
                    continue

            footprint = BuildingFootprint(
                osm_id=-relation.id if p_idx == 0 else -abs(relation.id * 1000 + p_idx),
                ring=exterior_ring,
                klass=klass.key,
                height_m=float(rel_height),
                levels=float(levels),
                name=relation.tags.get("name", ""),
                area_m2=area,
                height_source=source,
                min_height_m=float(min_h),
                holes=holes,
                roof_shape=roof_shape,
                roof_height_m=roof_h,
                material=mat,
                part="building:part" in relation.tags,
                building_tag=(tag or "").strip().lower(),
                roof_material=roof_mat,
                building_colour=bld_colour,
                roof_colour=roof_colour,
                shop=relation.tags.get("shop", ""),
                amenity=relation.tags.get("amenity", ""),
                industrial=relation.tags.get("industrial", ""),
                man_made=relation.tags.get("man_made", ""),
                historic=relation.tags.get("historic", ""),
                source_relation_id=relation.id,
                landuse_zone=relation.tags.get("landuse")
                or _lookup_landuse_zone(exterior_ring, landuse_tree, landuse_items),
                religion=relation.tags.get("religion", ""),
                denomination=relation.tags.get("denomination", ""),
                tags=preserved_tags,
            )
            buildings.append(footprint)
            stats.relations += 1

    # Process closed ways
    for way in osm.ways:
        is_part = "building:part" in way.tags and way.tags["building:part"] not in {"no", "none"}
        bld_tag = way.tags.get("building")
        if bld_tag is None and not is_part:
            continue
        if not way.is_closed:
            continue
        if way.id in relation_way_ids and not is_part:
            continue

        tag = bld_tag or way.tags.get("building:part")
        klass = building_class_for(tag)

        coords = osm.way_coords(way)
        if len(coords) < 3:
            stats.skipped_degenerate += 1
            continue
        lons = np.asarray([c[0] for c in coords], dtype=np.float64)
        lats = np.asarray([c[1] for c in coords], dtype=np.float64)
        xs, ys = projection.geo_to_world_array(lons, lats)
        ring = _ring_from_points(np.column_stack((xs, ys)), simplify_tolerance_m)
        if ring is None:
            stats.skipped_invalid += 1
            continue

        area = float(Polygon(ring).area)
        if area < klass.min_area_m2:
            stats.skipped_area += 1
            continue
        if clip_bounds is not None:
            x0, y0, x1, y1 = clip_bounds
            xs_r = ring[:, 0]
            ys_r = ring[:, 1]
            width = float(xs_r.max() - xs_r.min())
            depth = float(ys_r.max() - ys_r.min())
            cx = float((xs_r.min() + xs_r.max()) / 2.0)
            cy = float((ys_r.min() + ys_r.max()) / 2.0)
            span_x = max(0.0, x1 - x0)
            span_y = max(0.0, y1 - y0)
            if not (x0 <= cx <= x1 and y0 <= cy <= y1) or (
                span_x > 0 and span_y > 0 and (width > span_x or depth > span_y)
            ):
                stats.skipped_invalid += 1
                continue

        height = parse_height_m(way.tags.get("height"))
        source = "height"
        if height is None:
            levels = parse_levels(way.tags.get("building:levels"))
            if levels is not None:
                height = klass.height_for_levels(levels)
                source = "levels"
            else:
                levels = klass.levels
                height = klass.height_m
                if klass.key == "yes":
                    if area < 35.0:
                        levels = 1.0
                        height = 2.8
                    elif area > 350.0:
                        levels = 2.0
                        height = 7.0
                source = "default"
        else:
            levels = parse_levels(way.tags.get("building:levels")) or round(
                height / klass.level_height_m, 1
            )

        min_h = parse_min_height_m(way.tags.get("min_height"))
        if min_h is None:
            min_lvl = parse_min_level(way.tags.get("building:min_level"))
            min_h = min_lvl * klass.level_height_m if min_lvl is not None else 0.0

        roof_shape = way.tags.get("roof:shape")
        roof_h = parse_height_m(way.tags.get("roof:height"))
        if roof_h is None:
            roof_lvls = parse_roof_levels(way.tags.get("roof:levels"))
            if roof_lvls is not None:
                roof_h = max(1.2, roof_lvls * 2.4)
        mat = way.tags.get("building:material") or way.tags.get("material")
        roof_mat = way.tags.get("roof:material")
        bld_colour = way.tags.get("building:colour") or way.tags.get("colour")
        roof_colour = way.tags.get("roof:colour")
        entrances = _extract_way_entrances(way, osm, projection)
        preserved_tags = _collect_preserved_tags(way.tags)

        buildings.append(
            BuildingFootprint(
                osm_id=way.id,
                ring=ring,
                klass=klass.key,
                height_m=float(height),
                levels=float(levels),
                name=way.tags.get("name", ""),
                area_m2=area,
                height_source=source,
                min_height_m=float(min_h),
                holes=(),
                roof_shape=roof_shape,
                roof_height_m=roof_h,
                material=mat,
                part=is_part,
                building_tag=(tag or "").strip().lower(),
                roof_material=roof_mat,
                building_colour=bld_colour,
                roof_colour=roof_colour,
                shop=way.tags.get("shop", ""),
                amenity=way.tags.get("amenity", ""),
                industrial=way.tags.get("industrial", ""),
                man_made=way.tags.get("man_made", ""),
                historic=way.tags.get("historic", ""),
                entrances=entrances,
                landuse_zone=way.tags.get("landuse")
                or _lookup_landuse_zone(ring, landuse_tree, landuse_items),
                religion=way.tags.get("religion", ""),
                denomination=way.tags.get("denomination", ""),
                tags=preserved_tags,
            )
        )
        if is_part:
            stats.parts += 1

    if max_buildings is not None and len(buildings) > max_buildings:
        buildings.sort(key=lambda b: (-b.area_m2, b.osm_id))
        buildings = buildings[: max(0, max_buildings)]

    for building in buildings:
        stats.by_class[building.klass] = stats.by_class.get(building.klass, 0) + 1
        stats.by_height_source[building.height_source] = (
            stats.by_height_source.get(building.height_source, 0) + 1
        )
        stats.total_area_m2 += building.area_m2

    stats.buildings = len(buildings)
    return buildings, stats


def filter_suppressed_buildings(
    buildings: Sequence[BuildingFootprint],
    suppressed_osm_ids: set[int] | None = None,
    suppression_geoms: Sequence[Any] | None = None,
    *,
    iou_threshold: float = 0.25,
) -> tuple[list[BuildingFootprint], int]:
    """Omit buildings replaced by external assets (by OSM ID or footprint overlap).

    Returns ``(kept_buildings, suppressed_count)``.
    """
    if not buildings:
        return ([], 0)
    ids = suppressed_osm_ids or set()
    geoms = [g for g in (suppression_geoms or ()) if g is not None and not getattr(g, "is_empty", True)]
    if not ids and not geoms:
        return (list(buildings), 0)

    from shapely.geometry import Point as _Point

    geom_bounds = [g.bounds for g in geoms]
    kept: list[BuildingFootprint] = []
    suppressed_count = 0

    for b in buildings:
        if b.osm_id in ids or (b.source_relation_id is not None and (
            b.source_relation_id in ids or -b.source_relation_id in ids
        )):
            suppressed_count += 1
            continue
        if geoms:
            xs = b.ring[:, 0]
            ys = b.ring[:, 1]
            bminx, bminy, bmaxx, bmaxy = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
            bpoly: Polygon | None = None
            centroid_pt: _Point | None = None
            matched = False
            for idx, geom in enumerate(geoms):
                gminx, gminy, gmaxx, gmaxy = geom_bounds[idx]
                if bmaxx < gminx or bminx > gmaxx or bmaxy < gminy or bminy > gmaxy:
                    continue
                if bpoly is None:
                    bpoly = Polygon(b.ring, b.holes)
                    if not bpoly.is_valid:
                        bpoly = make_valid(bpoly)
                    cx, cy = b.centroid
                    centroid_pt = _Point(cx, cy)
                if centroid_pt is not None and geom.contains(centroid_pt):
                    matched = True
                    break
                try:
                    inter_area = float(bpoly.intersection(geom).area)
                    if inter_area > 0.0:
                        union_area = float(bpoly.area + geom.area - inter_area)
                        if union_area > 0.0 and (inter_area / union_area) >= iou_threshold:
                            matched = True
                            break
                        if bpoly.area > 0.0 and (inter_area / bpoly.area) >= 0.5:
                            matched = True
                            break
                except Exception:
                    continue
            if matched:
                suppressed_count += 1
                continue
        kept.append(b)

    return (kept, suppressed_count)


def select_priority_buildings(
    buildings: Sequence[BuildingFootprint],
    max_buildings: int | None,
    *,
    corridor_points: NDArray[np.float64] | None = None,
    cell_size_m: float = 500.0,
) -> list[BuildingFootprint]:
    """Select up to ``max_buildings`` footprints prioritizing landmarks, roadsides, and spatial spread.

    Unlike naive area-only sorting (which drops every private house across villages
    when capping a 33 km corridor), this preserves:
    1. Civic, church, industrial, commercial, and multi-story apartment landmarks;
    2. Roadside buildings along major corridors (when ``corridor_points`` is supplied);
    3. Balanced round-robin representation across spatial grid cells so villages
       and private sectors along the route retain houses and yards.
    """
    if max_buildings is None or len(buildings) <= max_buildings:
        return list(buildings)
    if max_buildings <= 0:
        return []

    class_weight = {
        "church": 5.0,
        "hospital": 4.5,
        "school": 4.2,
        "industrial": 3.5,
        "apartments": 3.2,
        "commercial": 3.0,
        "house": 2.2,
        "yes": 1.5,
        "garage": 1.1,
        "shed": 0.9,
    }

    has_corridor = corridor_points is not None and len(corridor_points) > 0
    scored: list[tuple[float, int, BuildingFootprint]] = []
    for b in buildings:
        cx, cy = b.centroid
        w = class_weight.get(b.klass, 1.0)
        area_score = min(4.0, float(np.log1p(max(1.0, b.area_m2)) / 2.2))
        height_score = min(2.5, float(b.height_m) / 8.0)
        road_bonus = 0.0
        if has_corridor:
            dx = corridor_points[:, 0] - cx
            dy = corridor_points[:, 1] - cy
            d2 = float(np.min(dx * dx + dy * dy))
            if d2 <= 120.0 * 120.0:
                road_bonus = 3.0
            elif d2 <= 300.0 * 300.0:
                road_bonus = 1.6
            elif d2 <= 800.0 * 800.0:
                road_bonus = 0.6
        score = w + area_score + height_score + road_bonus
        scored.append((score, b.osm_id, b))

    # Group by spatial cell and interleave highest-scoring buildings per cell
    # after guaranteeing top landmarks first.
    import math as _math

    buckets: dict[tuple[int, int], list[tuple[float, int, BuildingFootprint]]] = {}
    for item in scored:
        b = item[2]
        cx, cy = b.centroid
        key = (_math.floor(cx / cell_size_m), _math.floor(cy / cell_size_m))
        buckets.setdefault(key, []).append(item)

    for key in buckets:
        buckets[key].sort(key=lambda it: (-it[0], it[1]))

    selected: list[BuildingFootprint] = []
    cell_keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < max_buildings:
        added_any = False
        for key in cell_keys:
            bucket = buckets[key]
            if idx < len(bucket):
                selected.append(bucket[idx][2])
                added_any = True
                if len(selected) >= max_buildings:
                    break
        if not added_any:
            break
        idx += 1

    return selected


def footprint_ring_area(ring: NDArray[np.float64]) -> float:
    """Return the signed area of a closed ring."""
    x = ring[:, 0]
    y = ring[:, 1]
    return float(0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


def ensure_counter_clockwise(ring: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the ring wound counter-clockwise."""
    return ring[::-1].copy() if footprint_ring_area(ring) < 0 else ring


def default_archetypes(_: Sequence[str] | None = None) -> tuple[str, ...]:
    """Return the archetype keys a build will need meshes for."""
    return tuple(BUILDING_CLASSES)
