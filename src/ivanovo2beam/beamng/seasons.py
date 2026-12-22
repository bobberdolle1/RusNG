"""Seasonal profile architecture and Snow Anywhere / SkyCycle compatibility layer.

This module lays the clean architectural groundwork for future multi-season
builds (``summer``, ``autumn``, ``winter``, ``spring``) in RusNG while keeping
``summer`` as the default and preserving full runtime compatibility with:

1. **BeamNG.drive 0.41 Native Groundmodels** (verified against
   ``gameengine.zip/art/groundmodels.json`` and North Cascades
   ``snowy_mountain.zip``):
   - Every terrain material ``groundModelName`` MUST belong to the official
     BeamNG 0.41 groundmodel set (``ASPHALT``, ``ASPHALT_OLD``,
     ``ASPHALT_PREPPED``, ``ASPHALT_WET``, ``COBBLESTONE``, ``DIRT``,
     ``DIRT_DUSTY``, ``DIRT_DUSTY_LOOSE``, ``GRASS``, ``GRAVEL``,
     ``GRAVEL_WET``, ``ICE``, ``METAL``, ``MUD``, ``ROCK``, ``SAND``,
     ``SLUSH``, ``SNOW``, ``SNOWBANK``, ``SNOW_PACKED``, ``WOOD``, plus the
     ``CONCRETE`` alias of ``ASPHALT``).

2. **Snow Anywhere Mod Compatibility Rules**:
   - Never invent custom/proprietary ``groundModelName`` identifiers on
     ``TerrainMaterial`` entries; Snow Anywhere inspects standard BeamNG
     groundmodel names (``ASPHALT``, ``GRASS``, ``DIRT``, ``GRAVEL``, ``SAND``,
     ``MUD``, ``ROCK``) to swap physics & snow shaders cleanly at runtime.
   - Keep semantic RusNG terrain layer keys clean and stable (``Asphalt``,
     ``Asphalt_worn``, ``Concrete``, ``Gravel``, ``Dirt``, ``Grass``,
     ``Meadow``, ``DryGrass``, ``Field``, ``ForestFloor``, ``RiverbankSoil``,
     ``Rock``, ``Sand``, ``UrbanTurf``) and avoid hard-coded custom terrain
     shader overrides that prevent Snow Anywhere from layering snow textures.
   - Summer builds MUST NOT emit winter groundmodels (``SNOW``, ``ICE``,
     ``SLUSH``, ``SNOW_PACKED``, ``SNOWBANK``) by default so Snow Anywhere
     can toggle snow on/off cleanly without double-applying winter grip loss.

3. **SkyCycle & Native ``core_environment`` Compatibility Rules**:
   - Level atmosphere definitions (``ScatterSky``, ``TimeOfDay v2``,
     ``CloudLayer``, ``LevelInfo``, ``ForestWindEmitter``) supply accurate
     initial state for Ivanovo Oblast's latitude/longitude/season without
     locking ``tod.time``, cloud coverage, or fog per frame.
   - Dynamic runtime controllers (such as ``beamng/night_lighting.py``) only
     *observe* ``core_environment.getTimeOfDay()`` and ``core_solarTimeOfDay``
     so SkyCycle and the player's Environment UI always remain in full control.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Mapping

#: Canonical season identifiers supported by RusNG.
VALID_SEASONS: tuple[str, ...] = ("summer", "autumn", "winter", "spring")

#: Default active season for current Ivanovo Oblast builds.
DEFAULT_SEASON: str = "summer"

#: Official BeamNG.drive 0.41 groundmodel names verified in
#: ``gameengine.zip/art/groundmodels.json`` (plus ``CONCRETE``, which BeamNG
#: aliases to ``ASPHALT`` and ``beamng/materials.py`` accepts).
BEAMNG_041_GROUNDMODELS: frozenset[str] = frozenset(
    {
        "ASPHALT",
        "ASPHALT_OLD",
        "ASPHALT_PREPPED",
        "ASPHALT_WET",
        "BRANCHES_STRONG",
        "COBBLESTONE",
        "CONCRETE",
        "DIRT",
        "DIRT_DUSTY",
        "DIRT_DUSTY_LOOSE",
        "FRICTIONLESS",
        "GRASS",
        "GRAVEL",
        "GRAVEL_WET",
        "ICE",
        "KICKPLATE",
        "LEAVES_STRONG",
        "LEAVES_THIN",
        "METAL",
        "METAL_TREAD",
        "MUD",
        "PLASTIC",
        "ROCK",
        "RUMBLE_STRIP",
        "SAND",
        "SHOCK_ABSORBER",
        "SLIPPERY",
        "SLUSH",
        "SNOW",
        "SNOWBANK",
        "SNOW_PACKED",
        "SOFT_COLLISION_GENERAL",
        "SPIKE_STRIP",
        "VOID",
        "WOOD",
    }
)

#: Standard summer groundmodels guaranteed to interoperate cleanly with the
#: Snow Anywhere mod (no custom names, no pre-baked winter snow physics).
SNOW_ANYWHERE_SAFE_SUMMER_GROUNDMODELS: frozenset[str] = frozenset(
    {
        "ASPHALT",
        "ASPHALT_OLD",
        "ASPHALT_PREPPED",
        "COBBLESTONE",
        "CONCRETE",
        "DIRT",
        "DIRT_DUSTY",
        "DIRT_DUSTY_LOOSE",
        "GRASS",
        "GRAVEL",
        "MUD",
        "ROCK",
        "SAND",
    }
)

#: BeamNG 0.41 North Cascades winter/cold-weather surface groundmodels.
WINTER_SURFACE_GROUNDMODELS: frozenset[str] = frozenset(
    {
        "ASPHALT_WET",
        "GRAVEL_WET",
        "ICE",
        "SLUSH",
        "SNOW",
        "SNOWBANK",
        "SNOW_PACKED",
    }
)


@dataclass(frozen=True, slots=True)
class SeasonAtmosphereOverrides:
    """Seasonal overrides applied to ``ScatterSky``, ``TimeOfDay``, ``CloudLayer``, and ``LevelInfo``.

    Attributes:
        default_date: ``(year, month, day)`` representative date for Ivanovo
            Oblast solar altitude and day length.
        axis_tilt: BeamNG ``TimeOfDay.axisTilt`` in degrees matching the
            season's solar declination at 57°N.
        default_weather_preset: Recommended weather preset name in
            :mod:`ivanovo2beam.beamng.level`.
        temperature_curve_c: BeamNG ``LevelInfo.temperatureCurveC`` array
            ``(t0, c0, t1, c1, ...)`` in degrees Celsius.
        sky_gradient_dir: Base-game sky gradient directory under
            ``art/sky_gradients/``. Defaults to ``"art/sky_gradients/default"``
            which ships in ``gameengine.zip`` on every BeamNG installation.
        fog_color_tint: Multiplicative RGBA tint applied to the preset fog
            colour.
        fog_density_scale: Multiplier on preset ``fogDensity``.
        cloud_coverage_bias: Additive bias applied to preset cloud ``coverage``.
        sun_scale_tint: Multiplicative RGBA tint applied to ``ScatterSky.sunScale``.
        ambient_scale_tint: Multiplicative RGBA tint applied to
            ``ScatterSky.ambientScale``.
        wind_strength_scale: Multiplier on ``ForestWindEmitter.strength`` and
            cloud ``windSpeed``.
    """

    default_date: tuple[int, int, int]
    axis_tilt: float
    default_weather_preset: str
    temperature_curve_c: tuple[float, ...]
    sky_gradient_dir: str = "art/sky_gradients/default"
    fog_color_tint: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    fog_density_scale: float = 1.0
    cloud_coverage_bias: float = 0.0
    sun_scale_tint: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    ambient_scale_tint: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    wind_strength_scale: float = 1.0


@dataclass(frozen=True, slots=True)
class SeasonSurfaceHooks:
    """Terrain & road surface mapping hooks for a season.

    Attributes:
        terrain_groundmodels: Mapping from semantic RusNG terrain material key
            (``Asphalt``, ``Grass``, ``Field``, ...) to an official BeamNG 0.41
            ``groundModelName``.
        terrain_albedo_tint: Subtle multiplicative sRGB tint ``(r, g, b)`` for
            procedural terrain base maps.
        road_surface_variant: Symbolic road shader/decal variant identifier.
        road_decal_overlay_hint: Optional stock BeamNG 0.41 seasonal decal
            texture hint (e.g. fallen leaves in autumn, snow track in winter).
    """

    terrain_groundmodels: dict[str, str]
    terrain_albedo_tint: dict[str, tuple[float, float, float]]
    road_surface_variant: str
    road_decal_overlay_hint: str | None = None


@dataclass(frozen=True, slots=True)
class SeasonFoliageAndBuildingHooks:
    """Vegetation, GroundCover, and architectural seasonal variant hooks.

    Attributes:
        foliage_palette_key: Symbolic palette key consumed by vegetation
            builders (``vegetation/forest.py`` & ``vegetation/groundcover.py``).
        deciduous_leaf_tint: Representative sRGB multiplier for birch/linden/oak
            foliage.
        conifer_tint: Representative sRGB multiplier for pine/spruce foliage.
        groundcover_density_scale: Relative grass/wildflower density scalar
            (``1.0`` lush summer, ``0.05`` winter snowpack).
        building_roof_snow_blend: Blend weight ``[0, 1]`` for future roof snow
            shader/material variants.
        building_facade_tint: Subtle multiplicative sRGB tint for building
            material adaptation.
        night_window_early_bias_min: Shift in minutes applied to residential
            evening window turn-on (negative = lights turn on earlier during
            dark autumn/winter evenings).
    """

    foliage_palette_key: str
    deciduous_leaf_tint: tuple[float, float, float]
    conifer_tint: tuple[float, float, float]
    groundcover_density_scale: float
    building_roof_snow_blend: float
    building_facade_tint: tuple[float, float, float]
    night_window_early_bias_min: float = 0.0


def validate_snow_anywhere_groundmodels(
    groundmodel_map: Mapping[str, str],
    *,
    season: str = DEFAULT_SEASON,
) -> list[str]:
    """Validate that terrain groundmodels conform to BeamNG 0.41 and Snow Anywhere rules.

    Args:
        groundmodel_map: Mapping of terrain material key -> ``groundModelName``.
        season: Target season (``"summer"`` additionally rejects pre-baked snow/ice
            groundmodels so Snow Anywhere can toggle winter cleanly).

    Returns:
        List of human-readable violation messages; empty when fully compliant.
    """
    violations: list[str] = []
    season_key = str(season).strip().lower()
    for mat_key, gm in groundmodel_map.items():
        if gm not in BEAMNG_041_GROUNDMODELS:
            violations.append(
                f"material {mat_key!r} uses non-standard groundModelName {gm!r} "
                f"(breaks BeamNG 0.41 & Snow Anywhere)"
            )
        elif season_key == "summer" and gm not in SNOW_ANYWHERE_SAFE_SUMMER_GROUNDMODELS:
            violations.append(
                f"summer material {mat_key!r} uses non-summer groundModelName {gm!r} "
                f"(conflicts with Snow Anywhere runtime snow toggling)"
            )
    return violations


@dataclass(frozen=True, slots=True)
class SeasonProfile:
    """Complete seasonal profile encapsulating atmosphere, surface, and foliage hooks."""

    name: str
    title: str
    atmosphere: SeasonAtmosphereOverrides
    surfaces: SeasonSurfaceHooks
    foliage_and_buildings: SeasonFoliageAndBuildingHooks
    snow_anywhere_compatible: bool = True
    sky_cycle_compatible: bool = True

    def __post_init__(self) -> None:
        if self.name not in VALID_SEASONS:
            raise ValueError(f"Unknown season {self.name!r}; expected one of {VALID_SEASONS}")
        violations = validate_snow_anywhere_groundmodels(
            self.surfaces.terrain_groundmodels,
            season=self.name,
        )
        if violations:
            raise ValueError(f"Invalid groundmodels in season {self.name!r}: {violations}")

    def default_date_dict(self) -> dict[str, int]:
        """Return BeamNG ``info.json`` ``defaultDate`` mapping."""
        y, m, d = self.atmosphere.default_date
        return {"year": y, "month": m, "day": d}

    def groundmodel_for(self, terrain_material_key: str, default: str = "GRASS") -> str:
        """Resolve the BeamNG 0.41 ``groundModelName`` for a terrain layer key."""
        return self.surfaces.terrain_groundmodels.get(terrain_material_key, default)


#: Registry of the four Central Russian (Ivanovo Oblast) seasonal profiles.
SEASON_PROFILES: dict[str, SeasonProfile] = {
    "summer": SeasonProfile(
        name="summer",
        title="Central Russian Summer (June–July, Snow Anywhere ready)",
        atmosphere=SeasonAtmosphereOverrides(
            default_date=(2026, 6, 20),
            axis_tilt=23.44,
            default_weather_preset="partly_cloudy",
            temperature_curve_c=(0, 23, 0.24, 21, 0.5, 13, 0.78, 16, 1, 23),
            fog_color_tint=(1.0, 1.0, 1.0, 1.0),
            fog_density_scale=1.0,
            cloud_coverage_bias=0.0,
            sun_scale_tint=(1.0, 1.0, 1.0, 1.0),
            ambient_scale_tint=(1.0, 1.0, 1.0, 1.0),
            wind_strength_scale=1.0,
        ),
        surfaces=SeasonSurfaceHooks(
            terrain_groundmodels={
                "Asphalt": "ASPHALT",
                "Asphalt_worn": "ASPHALT_OLD",
                "Concrete": "CONCRETE",
                "Gravel": "GRAVEL",
                "Dirt": "DIRT",
                "Grass": "GRASS",
                "Meadow": "GRASS",
                "DryGrass": "GRASS",
                "Field": "GRASS",
                "ForestFloor": "GRASS",
                "RiverbankSoil": "MUD",
                "Rock": "ROCK",
                "Sand": "SAND",
                "UrbanTurf": "GRASS",
                "RoadShoulder": "GRAVEL",
                "RoadVerge": "ASPHALT",
                "RoadsideTurf": "GRASS",
            },
            terrain_albedo_tint={
                "Grass": (1.0, 1.0, 1.0),
                "Meadow": (1.0, 1.0, 1.0),
                "Field": (1.0, 1.0, 1.0),
                "ForestFloor": (1.0, 1.0, 1.0),
                "Asphalt": (1.0, 1.0, 1.0),
            },
            road_surface_variant="dry_summer",
            road_decal_overlay_hint=None,
        ),
        foliage_and_buildings=SeasonFoliageAndBuildingHooks(
            foliage_palette_key="russian_summer",
            deciduous_leaf_tint=(1.0, 1.0, 1.0),
            conifer_tint=(1.0, 1.0, 1.0),
            groundcover_density_scale=1.0,
            building_roof_snow_blend=0.0,
            building_facade_tint=(1.0, 1.0, 1.0),
            night_window_early_bias_min=0.0,
        ),
        snow_anywhere_compatible=True,
        sky_cycle_compatible=True,
    ),
    "autumn": SeasonProfile(
        name="autumn",
        title="Central Russian Golden Autumn (October)",
        atmosphere=SeasonAtmosphereOverrides(
            default_date=(2026, 10, 12),
            axis_tilt=-7.5,
            default_weather_preset="partly_cloudy",
            temperature_curve_c=(0, 9, 0.24, 7, 0.5, 3, 0.78, 4, 1, 9),
            fog_color_tint=(0.98, 0.96, 0.94, 1.0),
            fog_density_scale=1.20,
            cloud_coverage_bias=0.12,
            sun_scale_tint=(1.0, 0.94, 0.86, 1.0),
            ambient_scale_tint=(0.96, 0.94, 0.92, 1.0),
            wind_strength_scale=1.25,
        ),
        surfaces=SeasonSurfaceHooks(
            terrain_groundmodels={
                "Asphalt": "ASPHALT_WET",
                "Asphalt_worn": "ASPHALT_OLD",
                "Concrete": "CONCRETE",
                "Gravel": "GRAVEL_WET",
                "Dirt": "MUD",
                "Grass": "GRASS",
                "Meadow": "GRASS",
                "DryGrass": "GRASS",
                "Field": "DIRT",
                "ForestFloor": "DIRT",
                "RiverbankSoil": "MUD",
                "Rock": "ROCK",
                "Sand": "SAND",
                "UrbanTurf": "GRASS",
                "RoadShoulder": "GRAVEL_WET",
                "RoadVerge": "ASPHALT_WET",
                "RoadsideTurf": "GRASS",
            },
            terrain_albedo_tint={
                "Grass": (0.94, 0.86, 0.62),
                "Meadow": (0.98, 0.84, 0.56),
                "Field": (0.86, 0.76, 0.58),
                "ForestFloor": (0.95, 0.78, 0.52),
                "Asphalt": (0.90, 0.90, 0.92),
            },
            road_surface_variant="damp_autumn_leaves",
            road_decal_overlay_hint="t_fallen_leaves",
        ),
        foliage_and_buildings=SeasonFoliageAndBuildingHooks(
            foliage_palette_key="russian_autumn_gold",
            deciduous_leaf_tint=(1.12, 0.84, 0.36),
            conifer_tint=(0.92, 0.96, 0.90),
            groundcover_density_scale=0.72,
            building_roof_snow_blend=0.0,
            building_facade_tint=(0.98, 0.96, 0.94),
            night_window_early_bias_min=-10.0,
        ),
        snow_anywhere_compatible=True,
        sky_cycle_compatible=True,
    ),
    "winter": SeasonProfile(
        name="winter",
        title="Central Russian Winter (January, BeamNG 0.41 North Cascades snow/ice physics)",
        atmosphere=SeasonAtmosphereOverrides(
            default_date=(2026, 1, 18),
            axis_tilt=-20.6,
            default_weather_preset="overcast",
            temperature_curve_c=(0, -6, 0.24, -8, 0.5, -14, 0.78, -12, 1, -6),
            fog_color_tint=(0.94, 0.98, 1.04, 1.0),
            fog_density_scale=1.35,
            cloud_coverage_bias=0.15,
            sun_scale_tint=(0.92, 0.94, 1.02, 1.0),
            ambient_scale_tint=(0.92, 0.96, 1.04, 1.0),
            wind_strength_scale=1.35,
        ),
        surfaces=SeasonSurfaceHooks(
            terrain_groundmodels={
                "Asphalt": "ASPHALT_WET",
                "Asphalt_worn": "SLUSH",
                "Concrete": "SNOW_PACKED",
                "Gravel": "SNOW_PACKED",
                "Dirt": "SNOW",
                "Grass": "SNOW",
                "Meadow": "SNOW",
                "DryGrass": "SNOW",
                "Field": "SNOW",
                "ForestFloor": "SNOW",
                "RiverbankSoil": "ICE",
                "Rock": "ROCK",
                "Sand": "SNOW",
                "UrbanTurf": "SNOW",
                "RoadShoulder": "SNOWBANK",
                "RoadVerge": "SNOW_PACKED",
                "RoadsideTurf": "SNOW",
            },
            terrain_albedo_tint={
                "Grass": (1.45, 1.48, 1.54),
                "Meadow": (1.45, 1.48, 1.54),
                "Field": (1.48, 1.50, 1.55),
                "ForestFloor": (1.35, 1.38, 1.44),
                "Asphalt": (0.88, 0.90, 0.95),
            },
            road_surface_variant="winter_packed_snow_salted",
            road_decal_overlay_hint="t_snow_road",
        ),
        foliage_and_buildings=SeasonFoliageAndBuildingHooks(
            foliage_palette_key="russian_winter_bare_conifer",
            deciduous_leaf_tint=(0.68, 0.66, 0.64),
            conifer_tint=(0.86, 0.94, 0.92),
            groundcover_density_scale=0.05,
            building_roof_snow_blend=0.88,
            building_facade_tint=(0.96, 0.98, 1.02),
            night_window_early_bias_min=-15.0,
        ),
        snow_anywhere_compatible=True,
        sky_cycle_compatible=True,
    ),
    "spring": SeasonProfile(
        name="spring",
        title="Central Russian Spring Thaw (Late April)",
        atmosphere=SeasonAtmosphereOverrides(
            default_date=(2026, 4, 22),
            axis_tilt=12.2,
            default_weather_preset="partly_cloudy",
            temperature_curve_c=(0, 13, 0.24, 11, 0.5, 4, 0.78, 6, 1, 13),
            fog_color_tint=(0.98, 1.0, 1.02, 1.0),
            fog_density_scale=1.10,
            cloud_coverage_bias=0.04,
            sun_scale_tint=(1.0, 0.98, 0.96, 1.0),
            ambient_scale_tint=(0.98, 0.99, 1.02, 1.0),
            wind_strength_scale=1.15,
        ),
        surfaces=SeasonSurfaceHooks(
            terrain_groundmodels={
                "Asphalt": "ASPHALT",
                "Asphalt_worn": "ASPHALT_WET",
                "Concrete": "CONCRETE",
                "Gravel": "GRAVEL_WET",
                "Dirt": "MUD",
                "Grass": "GRASS",
                "Meadow": "GRASS",
                "DryGrass": "DIRT",
                "Field": "MUD",
                "ForestFloor": "MUD",
                "RiverbankSoil": "MUD",
                "Rock": "ROCK",
                "Sand": "SAND",
                "UrbanTurf": "GRASS",
                "RoadShoulder": "GRAVEL_WET",
                "RoadVerge": "ASPHALT",
                "RoadsideTurf": "GRASS",
            },
            terrain_albedo_tint={
                "Grass": (0.92, 1.04, 0.80),
                "Meadow": (0.94, 1.05, 0.82),
                "Field": (0.82, 0.78, 0.66),
                "ForestFloor": (0.84, 0.80, 0.68),
                "Asphalt": (0.94, 0.94, 0.95),
            },
            road_surface_variant="spring_wet_thaw",
            road_decal_overlay_hint=None,
        ),
        foliage_and_buildings=SeasonFoliageAndBuildingHooks(
            foliage_palette_key="russian_spring_fresh",
            deciduous_leaf_tint=(0.92, 1.08, 0.72),
            conifer_tint=(0.96, 1.02, 0.94),
            groundcover_density_scale=0.65,
            building_roof_snow_blend=0.0,
            building_facade_tint=(1.0, 1.0, 1.0),
            night_window_early_bias_min=-5.0,
        ),
        snow_anywhere_compatible=True,
        sky_cycle_compatible=True,
    ),
}


def get_season_profile(season: str | None = None) -> SeasonProfile:
    """Return the :class:`SeasonProfile` for ``season`` (defaults to ``"summer"``).

    Args:
        season: Season name (``"summer"``, ``"autumn"``, ``"winter"``, ``"spring"``)
            or ``None`` for :data:`DEFAULT_SEASON`.

    Returns:
        The matching immutable :class:`SeasonProfile`.

    Raises:
        ValueError: If ``season`` is not one of :data:`VALID_SEASONS`.
    """
    key = DEFAULT_SEASON if season is None else str(season).strip().lower()
    if key not in SEASON_PROFILES:
        raise ValueError(f"Unsupported season {season!r}; expected one of {VALID_SEASONS}")
    return SEASON_PROFILES[key]


def resolve_season_from_config(cfg: Any, fallback: str = DEFAULT_SEASON) -> SeasonProfile:
    """Resolve a :class:`SeasonProfile` from an optional project or level config object.

    Uses ``getattr`` safely so callers do not depend on specific ``config.py``
    schema versions.
    """
    raw: str | None = None
    if cfg is not None:
        raw = getattr(cfg, "season", None)
        if raw is None:
            level_cfg = getattr(cfg, "level", None)
            if level_cfg is not None:
                raw = getattr(level_cfg, "season", None)
    return get_season_profile(raw or fallback)
