"""Solar-driven BeamNG 0.41 night lighting controller for RusNG levels.

Clean-room level-scoped Lua runtime and Python authoring API that brings
Russian cities, courtyards, streets, churches, and AZS fuel stations to life
after dusk at near-zero FPS cost:

1. **Zero-FPS-cost Building Windows (``Stages[1]`` + ``instanceOpacity``)**:
   - Drives ``TSStatic.instanceColor`` alpha (``[0, 1]`` quantized to 8-bit) and
     calls ``updateInstanceRenderData()`` ONLY when a quantized alpha byte
     changes — never calling ``material:reload()`` per frame.
   - Deterministic per-building / per-chunk staggered schedules hashed from
     object name and world ``(x, y)`` (or explicit ``rusngNightGroup`` dynamic
     field): dusk turn-on wave (approx. 20:30-22:00 summer Ivanovo), partial
     late-night quiet-down (23:18-01:30 for ~62% of residential flats),
     warm-amber vs neutral/cool room tints, commercial showcase dimming,
     industrial shift glow, and 24/7 full-brightness AZS stations.

2. **Distance-Culled Streetlights, Courtyard Lamps & AZS Canopy Downlights**:
   - Discovers ``SpotLight`` / ``PointLight`` objects matching RusNG prefixes
     (``rusng_azs_light_*``, ``rusng_lamp_sodium_*``, ``rusng_lamp_led_*``,
     ``rusng_lamp_courtyard_*``, ``rusng_lamp_*``) and enforces a strict
     camera-distance active light budget (default 48 nearest prioritized lights)
     plus smooth twilight brightness fading.
   - Smoothly drives emissive luminaire globes/poles (``rusng_pole_chunk_*``,
     ``rusng_lamp_globe_*``, ``rusng_azs_canopy_*``) via ``instanceColor`` RGB,
     fully compatible with ``roads/props.py`` ``rusng_pole_lamp`` and
     ``nightEmissiveColor``.

3. **Strict Isolation & SkyCycle Compatibility**:
   - Reads BeamNG 0.41 ``core_environment.getTimeOfDay()`` and
     ``core_solarTimeOfDay`` passively — never locks time-of-day and NEVER
     mutates any global BeamNG user settings.
   - Emits a level-scoped extension ``lua/ge/extensions/rusng_<safe_level>_night.lua``,
     data file ``levels/<id>/night_lighting.json``, and ``levels/<id>/mainLevel.lua``
     autoload/unload hook that restores modified scene objects cleanly on exit.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ivanovo2beam.beamng.level import stable_uuid
from ivanovo2beam.beamng.seasons import DEFAULT_SEASON, get_season_profile

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

#: Schema version written to ``night_lighting.json`` and verified by Lua runtime.
NIGHT_LIGHTING_SCHEMA_VERSION: int = 1

#: Canonical TSStatic name prefixes mapped to window-lighting roles.
DEFAULT_WINDOW_PREFIXES: dict[str, str] = {
    "rusng_bldg_lit_": "residential",
    "rusng_shop_lit_": "commercial",
    "rusng_ind_lit_": "industrial",
    "rusng_landmark_lit_": "landmark",
    "rusng_azs_lit_": "azs",
}

#: Canonical luminaire globe/pole TSStatic prefixes driven via instanceColor RGB.
DEFAULT_GLOBE_PREFIXES: tuple[str, ...] = (
    "rusng_pole_chunk_",
    "rusng_lamp_globe_",
    "rusng_azs_canopy_",
)

#: Ordered role keys matching compact integer role codes inside ``pooled_lights``.
DEFAULT_POOLED_LIGHT_ROLES: tuple[str, ...] = ("sodium", "led", "courtyard", "generic")

#: Spatial hash cell width (metres) used by the Lua runtime for O(1) pool lookups.
DEFAULT_POOL_CELL_SIZE_M: float = 256.0

#: Default building window materials carrying a ``Stages[1]`` emissive window layer.
DEFAULT_WINDOW_MATERIALS: tuple[str, ...] = (
    "bld_atlas_facade",
    "bld_atlas_strips",
    "bld_interior_atlas",
)

#: Default HDR physical emissive intensity (nits) for lit building windows.
#: Verified against BeamNG 0.41 ``defaultMat.hlsl`` where ``outLayer.emissive`` is
#: attenuated by ``emissiveFactor * emissiveMap * instanceColor.rgb * instanceColor.a * opacityMap``
#: and ``compressEmissiveExposure(lastFrameExposure)``. 180 nits disappears under
#: night auto-exposure while 2400 nits clips apartment panes solid white; 950 nits
#: keeps warm amber/gold/cream tints rich and legible without white-out bloom.
DEFAULT_WINDOW_EMISSIVE_NITS: float = 950.0

#: Per-role dynamic light brightness scales, max brightness caps, and radius scales.
#: Prevents multi-lamp AZS canopies (3-4 overlapping SpotLights) from clipping pure
#: white under night auto-exposure while keeping sodium/LED street pools rich.
DEFAULT_LIGHT_ROLE_TUNING: dict[str, dict[str, float]] = {
    "azs": {"brightness_scale": 0.48, "max_brightness": 0.78, "radius_scale": 1.00},
    "sodium": {"brightness_scale": 2.15, "max_brightness": 6.50, "radius_scale": 1.45},
    "led": {"brightness_scale": 2.10, "max_brightness": 6.50, "radius_scale": 1.45},
    "courtyard": {"brightness_scale": 2.00, "max_brightness": 5.50, "radius_scale": 1.40},
    "generic": {"brightness_scale": 1.90, "max_brightness": 5.20, "radius_scale": 1.35},
}

#: Readable moonlit twilight-blue night chrome restored after BeamNG 0.41's
#: ``core_celestial.enableChrome`` zeroes ``nightColor`` / ``nightFogColor`` to
#: ``0 0 0 1`` on mission start (see ``core/celestial.lua:334-336`` and
#: ``skyLutSkyP.hlsl:54``). Calibrated to compensate for BeamNG's dark
#: ``gradient_nightColor.png`` midnight midpoint (~0.227x) so unlit streets,
#: trees and facades read naturally instead of collapsing into #000000 void.
DEFAULT_NIGHT_CHROME: dict[str, Any] = {
    "night_color": [0.48, 0.62, 0.92, 1.0],
    "night_fog_color": [0.38, 0.50, 0.76, 1.0],
    "moon_light_color": [0.82, 0.90, 1.00, 1.0],
    "ambient_scale": [1.25, 1.25, 1.35, 1.0],
    "moon_scale": 0.35,
}

#: Default level-scoped Russian license plate template path (emitted by living_world.py).
DEFAULT_LICENSE_PLATE_TEMPLATE_PATH: str = (
    "vehicles/common/licenseplates/rusng_37/licensePlate-default.sktemplate.json"
)


@dataclass(frozen=True, slots=True)
class NightGroupSchedule:
    """Deterministic twilight & late-night lighting schedule for one building role.

    All turn-on/turn-off offsets are in local minutes relative to astronomical
    sunset/sunrise computed by BeamNG's ``core_solarTimeOfDay``.

    Attributes:
        role: Role key (``"residential"``, ``"commercial"``, ``"industrial"``,
            ``"landmark"``, ``"azs"``).
        turn_on_offset_min_range: ``(min_offset, max_offset)`` minutes relative
            to sunset across which instances stagger their turn-on.
        ramp_duration_min_range: ``(min_dur, max_dur)`` smoothstep ramp length
            in minutes.
        late_off_fraction: Deterministic fraction ``[0, 1]`` of instances that
            dim to ``late_min_alpha`` during late-night hours.
        late_off_hour_range: ``(start_hour, end_hour)`` in local civil hours
            (values ``>= 24`` wrap cleanly past midnight, e.g. ``25.5`` = 01:30).
        late_min_alpha: Target emissive alpha for instances that dim late at
            night (``0.0`` = lights out, ``0.25`` = shop showcase, ``1.0`` = 24/7).
        dawn_off_offset_min_range: ``(min_offset, max_offset)`` minutes relative
            to sunrise when lights fade back off.
        palette_rgb: Deterministic RGB room/glow tint palette ``(r, g, b)`` in
            ``[0, 1]`` used when an instance has no custom pre-authored tint.
    """

    role: str
    turn_on_offset_min_range: tuple[float, float]
    ramp_duration_min_range: tuple[float, float]
    late_off_fraction: float
    late_off_hour_range: tuple[float, float]
    late_min_alpha: float
    dawn_off_offset_min_range: tuple[float, float]
    palette_rgb: tuple[tuple[float, float, float], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialise for ``night_lighting.json``."""
        return {
            "role": self.role,
            "turn_on_min": [self.turn_on_offset_min_range[0], self.turn_on_offset_min_range[1]],
            "ramp_min": [self.ramp_duration_min_range[0], self.ramp_duration_min_range[1]],
            "late_off_fraction": self.late_off_fraction,
            "late_off_hours": [self.late_off_hour_range[0], self.late_off_hour_range[1]],
            "late_min_alpha": self.late_min_alpha,
            "dawn_off_min": [self.dawn_off_offset_min_range[0], self.dawn_off_offset_min_range[1]],
            "palette_rgb": [[round(c, 4) for c in rgb] for rgb in self.palette_rgb],
        }


#: Built-in Russian urban night lighting schedules per architectural role.
DEFAULT_ROLE_SCHEDULES: dict[str, NightGroupSchedule] = {
    "residential": NightGroupSchedule(
        role="residential",
        # Staggered dusk wave spanning ~66 minutes (approx 20:30-22:00 summer Ivanovo).
        turn_on_offset_min_range=(-24.0, 42.0),
        ramp_duration_min_range=(10.0, 22.0),
        # ~42% dim late at night (within 35-45% dark windows, 58% warmly lit).
        late_off_fraction=0.42,
        late_off_hour_range=(23.3, 25.5),
        late_min_alpha=0.0,
        dawn_off_offset_min_range=(-25.0, 15.0),
        palette_rgb=(
            (1.00, 0.74, 0.42),  # 2700K warm incandescent
            (1.00, 0.80, 0.52),  # 3000K warm white LED
            (1.00, 0.70, 0.36),  # cozy amber bedside lamp
            (1.00, 0.86, 0.64),  # 3400K warm-neutral flat
            (0.95, 0.94, 0.92),  # neutral daylight LED
            (0.76, 0.87, 1.00),  # rare cool kitchen / TV glow
        ),
    ),
    "commercial": NightGroupSchedule(
        role="commercial",
        turn_on_offset_min_range=(-28.0, 10.0),
        ramp_duration_min_range=(8.0, 16.0),
        late_off_fraction=0.75,
        late_off_hour_range=(22.75, 23.75),
        late_min_alpha=0.25,
        dawn_off_offset_min_range=(-15.0, 15.0),
        palette_rgb=(
            (0.98, 0.95, 0.88),
            (0.92, 0.96, 1.00),
            (1.00, 0.86, 0.66),
        ),
    ),
    "industrial": NightGroupSchedule(
        role="industrial",
        turn_on_offset_min_range=(-22.0, 14.0),
        ramp_duration_min_range=(10.0, 18.0),
        late_off_fraction=0.25,
        late_off_hour_range=(23.5, 25.0),
        late_min_alpha=0.75,
        dawn_off_offset_min_range=(-20.0, 12.0),
        palette_rgb=(
            (0.84, 0.93, 1.00),  # cool workshop fluorescent
            (1.00, 0.82, 0.54),  # sodium yard glow
            (0.92, 0.95, 0.98),
        ),
    ),
    "landmark": NightGroupSchedule(
        role="landmark",
        turn_on_offset_min_range=(-16.0, 8.0),
        ramp_duration_min_range=(10.0, 16.0),
        late_off_fraction=0.45,
        late_off_hour_range=(24.5, 25.5),
        late_min_alpha=0.35,
        dawn_off_offset_min_range=(-20.0, 10.0),
        palette_rgb=(
            (1.00, 0.84, 0.56),  # warm golden facade / church window
            (1.00, 0.89, 0.70),
        ),
    ),
    "azs": NightGroupSchedule(
        role="azs",
        # AZS canopies, kiosks & price pylons turn on early and stay at FULL 1.0 all night.
        turn_on_offset_min_range=(-32.0, -18.0),
        ramp_duration_min_range=(6.0, 10.0),
        late_off_fraction=0.0,
        late_off_hour_range=(24.0, 24.0),
        late_min_alpha=1.0,
        dawn_off_offset_min_range=(10.0, 22.0),
        palette_rgb=(
            (1.00, 0.94, 0.84),  # warm-neutral canopy LED (avoids cool-white blowout)
            (1.00, 0.90, 0.76),  # warm kiosk accent
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class LightCategorySpec:
    """Dynamic ``SpotLight`` / ``PointLight`` category rules for distance culling."""

    prefix: str
    role: str
    default_rgb: tuple[float, float, float]
    cull_distance_m: float
    priority: int
    dusk_lead_min: float = 20.0
    dawn_tail_min: float = 14.0
    all_night: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefix": self.prefix,
            "role": self.role,
            "default_rgb": [round(c, 4) for c in self.default_rgb],
            "cull_distance_m": round(self.cull_distance_m, 2),
            "priority": self.priority,
            "dusk_lead_min": self.dusk_lead_min,
            "dawn_tail_min": self.dawn_tail_min,
            "all_night": self.all_night,
        }


#: Ordered longest-prefix-first dynamic light categories.
DEFAULT_LIGHT_CATEGORIES: tuple[LightCategorySpec, ...] = (
    LightCategorySpec(
        prefix="rusng_azs_light_",
        role="azs",
        default_rgb=(1.00, 0.94, 0.84),
        cull_distance_m=360.0,
        priority=100,
        dusk_lead_min=30.0,
        dawn_tail_min=20.0,
        all_night=True,
    ),
    LightCategorySpec(
        prefix="rusng_lamp_sodium_",
        role="sodium",
        default_rgb=(1.00, 0.72, 0.36),
        cull_distance_m=280.0,
        priority=80,
        dusk_lead_min=24.0,
        dawn_tail_min=16.0,
        all_night=True,
    ),
    LightCategorySpec(
        prefix="rusng_lamp_led_",
        role="led",
        default_rgb=(0.92, 0.96, 1.00),
        cull_distance_m=280.0,
        priority=80,
        dusk_lead_min=24.0,
        dawn_tail_min=16.0,
        all_night=True,
    ),
    LightCategorySpec(
        prefix="rusng_lamp_courtyard_",
        role="courtyard",
        default_rgb=(1.00, 0.80, 0.50),
        cull_distance_m=165.0,
        priority=45,
        dusk_lead_min=22.0,
        dawn_tail_min=14.0,
        all_night=True,
    ),
    LightCategorySpec(
        prefix="rusng_lamp_",
        role="generic",
        default_rgb=(1.00, 0.78, 0.46),
        cull_distance_m=220.0,
        priority=60,
        dusk_lead_min=24.0,
        dawn_tail_min=16.0,
        all_night=True,
    ),
)


def sanitize_level_id(level_id: str) -> str:
    """Normalise a level identifier into a safe Lua extension filename stem."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", str(level_id).strip()).strip("_").lower()
    if not cleaned:
        raise ValueError(f"level_id {level_id!r} cannot be sanitized into a valid Lua identifier")
    if cleaned[0].isdigit():
        cleaned = f"lvl_{cleaned}"
    return cleaned


@dataclass(frozen=True, slots=True)
class NightLightingSpec:
    """Configuration for generating a level's solar-driven night lighting runtime."""

    level_id: str
    season: str = DEFAULT_SEASON
    max_active_lights: int = 96
    cull_interval_s: float = 0.25
    solar_interval_s: float = 0.50
    num_window_phase_buckets: int = 12
    min_window_emissive_nits: float = DEFAULT_WINDOW_EMISSIVE_NITS
    light_brightness_scale: float = 1.65
    light_radius_scale: float = 1.25
    light_role_tuning: dict[str, dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_LIGHT_ROLE_TUNING.items()}
    )
    night_chrome: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_NIGHT_CHROME))
    default_license_plate: str | None = "rusng_37"
    window_materials: tuple[str, ...] = DEFAULT_WINDOW_MATERIALS
    window_prefixes: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_WINDOW_PREFIXES))
    globe_prefixes: tuple[str, ...] = DEFAULT_GLOBE_PREFIXES
    role_schedules: dict[str, NightGroupSchedule] = field(
        default_factory=lambda: dict(DEFAULT_ROLE_SCHEDULES)
    )
    light_categories: tuple[LightCategorySpec, ...] = DEFAULT_LIGHT_CATEGORIES
    explicit_window_objects: tuple[dict[str, Any], ...] = ()
    explicit_lights: tuple[dict[str, Any], ...] = ()
    explicit_globes: tuple[dict[str, Any], ...] = ()
    pooled_lights: tuple[Sequence[float | int], ...] = ()
    pool_cell_size_m: float = DEFAULT_POOL_CELL_SIZE_M

    @property
    def safe_level(self) -> str:
        """Sanitized alphanumeric/underscore level token."""
        return sanitize_level_id(self.level_id)

    @property
    def extension_stem(self) -> str:
        """Underscore-free camelCase Lua GE extension stem (without ``.lua``).

        BeamNG maps ``_`` in extension names to ``/`` directory separators, so
        flat ``lua/ge/extensions/*.lua`` files must not contain underscores.
        """
        parts = [p for p in re.split(r"[^a-zA-Z0-9]+", str(self.level_id or "level").strip()) if p]
        pascal = "".join(p.capitalize() for p in parts) or "Level"
        return f"rusng{pascal}Night"

    @property
    def config_vfs_path(self) -> str:
        """In-game BeamNG VFS path to ``night_lighting.json``."""
        return f"/levels/{self.level_id}/night_lighting.json"


@dataclass(frozen=True, slots=True)
class NightLightingEmitResult:
    """Summary returned by :func:`emit_night_lighting_runtime`."""

    extension_stem: str
    config_path: Path
    lua_extension_path: Path
    main_level_lua_path: Path
    config_vfs_path: str


# ---------------------------------------------------------------------------
# Authoring helpers for buildings, props, churches & AZS
# ---------------------------------------------------------------------------


def apply_window_emissive_to_stage0(
    stage0: dict[str, Any],
    *,
    emissive_map: str,
    emissive_factor: tuple[float, float, float] = (1.0, 0.90, 0.72),
    emissive_intensity_nits: float = DEFAULT_WINDOW_EMISSIVE_NITS,
) -> dict[str, Any]:
    """Configure single-layer ``Stages[0]`` window emission (BeamNG 0.41 canonical pattern).

    Matches official BeamNG 0.41 assets (e.g. ``west_coast_usa`` ``floodlight``)
    and ``defaultMat.hlsl:277-280`` / ``core/environment.lua:455-483``: sets
    ``instanceEmissive=True`` with NO ``instanceBaseColor`` so ``TSStatic.instanceColor``
    RGB scales *only* the emissive map (day ``[0,0,0,1]`` -> zero glow, night
    ``[tintR*alpha, tintG*alpha, tintB*alpha, 1]`` -> warm glowing windows) while
    daytime ``baseColor`` stays untouched.
    """
    stage0["emissive"] = True
    stage0["emissiveMap"] = emissive_map
    stage0["emissiveFactor"] = [round(float(c), 4) for c in emissive_factor]
    stage0["emissiveIntensityNits"] = round(float(emissive_intensity_nits), 2)
    stage0["instanceEmissive"] = True
    stage0.pop("instanceBaseColor", None)
    return stage0


def make_window_emissive_stage(
    *,
    emissive_map: str,
    opacity_map: str | None = None,
    base_color_map: str | None = None,
    emissive_factor: tuple[float, float, float] = (1.0, 0.88, 0.66),
    emissive_intensity_nits: float = DEFAULT_WINDOW_EMISSIVE_NITS,
) -> dict[str, Any]:
    """Build a legacy ``Stages[1]`` emissive window overlay definition.

    Prefer :func:`apply_window_emissive_to_stage0` for BeamNG 0.41 single-layer
    ``instanceEmissive`` materials (avoids needing ``activeLayers: 2``).
    Kept for backwards compatibility with legacy callers and tests.
    """
    return {
        "baseColorMap": base_color_map or emissive_map,
        "emissive": True,
        "emissiveFactor": [round(float(c), 4) for c in emissive_factor],
        "emissiveIntensityNits": round(float(emissive_intensity_nits), 2),
        "emissiveMap": emissive_map,
        "instanceEmissive": True,
        "instanceOpacity": True,
        "opacityFactor": 1.0,
        "opacityMap": opacity_map or emissive_map,
    }


def make_lit_tsstatic_fields(
    role: str = "residential",
    *,
    group_index: int | None = None,
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    all_night: bool = False,
) -> dict[str, Any]:
    """Return the exact TSStatic fields required by the RusNG night controller.

    Uses BeamNG 0.41's canonical single-layer ``instanceEmissive`` contract:
    daytime ``instanceColor`` starts at ``[0.0, 0.0, 0.0, 1.0]`` (zero glow)
    while the deterministic room tint is stored in ``rusngNightTint`` so the
    Lua runtime multiplies ``tintRGB * alpha`` at night.
    """
    role_key = str(role).strip().lower()
    fields: dict[str, Any] = {
        "useInstanceRenderData": True,
        "instanceColor": [0.0, 0.0, 0.0, 1.0],
        "rusngNightTint": f"{float(tint_rgb[0]):.4f} {float(tint_rgb[1]):.4f} {float(tint_rgb[2]):.4f}",
        "rusngNightRole": role_key,
    }
    if group_index is not None:
        fields["rusngNightGroup"] = str(int(group_index))
    if all_night or role_key == "azs":
        fields["rusngAllNight"] = "1"
    return fields


def make_night_light_object(
    level_id: str,
    *,
    key: str,
    name: str,
    parent: str,
    position: Sequence[float],
    category: str = "sodium",
    light_class: str = "SpotLight",
    brightness: float = 2.4,
    radius: float = 24.0,
    inner_angle: float = 70.0,
    outer_angle: float = 122.0,
    cast_shadows: bool = False,
    color_rgb: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Build a BeamNG ``SpotLight`` or ``PointLight`` adhering to RusNG naming.

    Note: deliberately starts disabled (``isEnabled: False``) and omits binary
    ``nightLight="1"`` so the RusNG solar controller owns smooth twilight fades
    and camera-distance budgeting without fighting ``core_environment``.
    """
    prefix_by_cat = {
        "azs": "rusng_azs_light_",
        "sodium": "rusng_lamp_sodium_",
        "led": "rusng_lamp_led_",
        "courtyard": "rusng_lamp_courtyard_",
        "generic": "rusng_lamp_",
    }
    default_rgb_by_cat = {c.role: c.default_rgb for c in DEFAULT_LIGHT_CATEGORIES}
    cat_key = str(category).strip().lower()
    if cat_key not in prefix_by_cat:
        raise ValueError(f"Unknown light category {category!r}; expected one of {sorted(prefix_by_cat)}")
    if light_class not in ("SpotLight", "PointLight"):
        raise ValueError(f"Unsupported light_class {light_class!r}; expected 'SpotLight' or 'PointLight'")

    prefix = prefix_by_cat[cat_key]
    obj_name = name if name.startswith(prefix) else f"{prefix}{name}"
    rgb = color_rgb if color_rgb is not None else default_rgb_by_cat[cat_key]

    obj: dict[str, Any] = {
        "name": obj_name,
        "class": light_class,
        "persistentId": stable_uuid(level_id, light_class, key),
        "__parent": parent,
        "position": [round(float(position[0]), 4), round(float(position[1]), 4), round(float(position[2]), 4)],
        "color": [round(float(rgb[0]), 4), round(float(rgb[1]), 4), round(float(rgb[2]), 4), 1.0],
        "brightness": round(float(brightness), 4),
        "radius": round(float(radius), 3),
        "castShadows": bool(cast_shadows),
        "isEnabled": False,
    }
    if light_class == "SpotLight":
        # Rx(+90 deg) aims local +Y SpotLight cone straight downward (-Z).
        obj["rotationMatrix"] = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0]
        obj["innerAngle"] = round(float(inner_angle), 2)
        obj["outerAngle"] = round(float(outer_angle), 2)
    return obj


# ---------------------------------------------------------------------------
# Runtime JSON & Lua generation
# ---------------------------------------------------------------------------


def build_night_lighting_config(spec: NightLightingSpec) -> dict[str, Any]:
    """Build the JSON payload written to ``levels/<id>/night_lighting.json``."""
    season_profile = get_season_profile(spec.season)
    return {
        "schema_version": NIGHT_LIGHTING_SCHEMA_VERSION,
        "level_id": spec.level_id,
        "extension_stem": spec.extension_stem,
        "season": season_profile.name,
        "season_early_bias_min": season_profile.foliage_and_buildings.night_window_early_bias_min,
        "max_active_lights": int(spec.max_active_lights),
        "cull_interval_s": float(spec.cull_interval_s),
        "solar_interval_s": float(spec.solar_interval_s),
        "num_window_phase_buckets": int(spec.num_window_phase_buckets),
        "min_window_emissive_nits": float(spec.min_window_emissive_nits),
        "light_brightness_scale": float(spec.light_brightness_scale),
        "light_radius_scale": float(spec.light_radius_scale),
        "light_role_tuning": {k: dict(v) for k, v in sorted(spec.light_role_tuning.items())},
        "night_chrome": dict(spec.night_chrome),
        "default_license_plate": spec.default_license_plate,
        "window_materials": list(spec.window_materials),
        "window_prefixes": dict(spec.window_prefixes),
        "globe_prefixes": list(spec.globe_prefixes),
        "role_schedules": {k: v.to_dict() for k, v in sorted(spec.role_schedules.items())},
        "light_categories": [cat.to_dict() for cat in spec.light_categories],
        "explicit_window_objects": [dict(row) for row in spec.explicit_window_objects],
        "explicit_lights": [dict(row) for row in spec.explicit_lights],
        "explicit_globes": [dict(row) for row in spec.explicit_globes],
        "pooled_light_roles": list(DEFAULT_POOLED_LIGHT_ROLES),
        "pool_cell_size_m": float(spec.pool_cell_size_m),
        "pooled_lights": [list(row) for row in spec.pooled_lights],
    }


def render_night_lighting_lua(spec: NightLightingSpec) -> str:
    """Render the level-scoped BeamNG 0.41 Lua GE extension source."""
    return (
        _NIGHT_LUA_TEMPLATE.replace("__CONFIG_VFS_PATH__", json.dumps(spec.config_vfs_path))
        .replace("__LEVEL_ID__", json.dumps(spec.level_id))
        .replace("__EXTENSION_STEM__", json.dumps(spec.extension_stem))
    )


def render_main_level_lua(spec: NightLightingSpec) -> str:
    """Render ``levels/<id>/mainLevel.lua`` hooking extension load/unload cleanly."""
    return _MAIN_LEVEL_LUA_TEMPLATE.replace("__EXTENSION_STEM__", json.dumps(spec.extension_stem))


def emit_night_lighting_runtime(
    level_dir: Path,
    spec: NightLightingSpec,
    *,
    mod_root: Path | None = None,
) -> NightLightingEmitResult:
    """Write ``night_lighting.json``, GE Lua extension, and ``mainLevel.lua``.

    Args:
        level_dir: Level directory (e.g. ``build/levels/<level_id>``).
        spec: Night lighting specification.
        mod_root: Root mod directory containing ``levels/`` and
            ``lua/ge/extensions/``. Defaults to ``level_dir.parent.parent``.

    Returns:
        :class:`NightLightingEmitResult` with absolute paths written.
    """
    resolved_level = Path(level_dir).resolve()
    resolved_root = Path(mod_root).resolve() if mod_root is not None else resolved_level.parent.parent

    config_path = resolved_level / "night_lighting.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_data = build_night_lighting_config(spec)
    config_path.write_text(json.dumps(config_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lua_ext_path = resolved_root / "lua" / "ge" / "extensions" / f"{spec.extension_stem}.lua"
    lua_ext_path.parent.mkdir(parents=True, exist_ok=True)
    lua_ext_path.write_text(render_night_lighting_lua(spec), encoding="utf-8")

    main_level_path = resolved_level / "mainLevel.lua"
    main_level_path.write_text(render_main_level_lua(spec), encoding="utf-8")

    return NightLightingEmitResult(
        extension_stem=spec.extension_stem,
        config_path=config_path,
        lua_extension_path=lua_ext_path,
        main_level_lua_path=main_level_path,
        config_vfs_path=spec.config_vfs_path,
    )


# ---------------------------------------------------------------------------
# Embedded Lua templates (LuaJIT 2.1 / Lua 5.1 compatible, zero global mutations)
# ---------------------------------------------------------------------------

_MAIN_LEVEL_LUA_TEMPLATE = r'''-- RusNG level autoload hook for solar-driven night lighting.
-- Level-scoped only: never modifies global BeamNG user settings.

local M = {}

local EXT_NAME = __EXTENSION_STEM__
local loadedForMission = false

local function getExt()
  return extensions and extensions[EXT_NAME] or nil
end

local function ensureExtensionLoaded()
  if not extensions then return nil end
  local ext = getExt()
  if not ext then
    extensions.load(EXT_NAME)
    ext = getExt()
  end
  return ext
end

function M.onClientPreStartMission(levelPath)
  loadedForMission = false
  ensureExtensionLoaded()
end

function M.onClientPostStartMission(levelPath)
  local ext = ensureExtensionLoaded()
  if ext and ext.load then
    ext.load()
    loadedForMission = true
  end
end

function M.onUpdate(dtReal, dtSim, dtRaw)
  if loadedForMission then return end
  if not scenetree or not scenetree.tod then return end
  local ext = ensureExtensionLoaded()
  if ext and ext.load then
    ext.load()
    loadedForMission = true
  end
end

function M.onClientEndMission(levelPath)
  loadedForMission = false
  if extensions and getExt() then
    extensions.unload(EXT_NAME)
  end
end

return M
'''


_NIGHT_LUA_TEMPLATE = r'''-- RusNG Solar-Driven Night Lighting Controller (BeamNG 0.41)
-- Level-scoped GE extension: drives building windows via per-instance alpha
-- (TSStatic.instanceColor + updateInstanceRenderData, zero material reload per
-- frame), luminaire globes via instanceColor RGB, and camera-distance-culled
-- streetlights / courtyard lamps / AZS canopy downlights.
-- NEVER modifies any global BeamNG user settings.

local M = {}

local CONFIG_PATH = __CONFIG_VFS_PATH__
local LEVEL_ID = __LEVEL_ID__
local EXT_STEM = __EXTENSION_STEM__
local MINUTES_PER_DAY = 1440.0

local config = nil
local windows = {}
local lights = {}
local globes = {}
local poolSlots = {}
local poolGrid = {}
local poolActiveByKey = {}
local pooledTotal = 0
local pooledActive = 0
local poolCellSize = 256.0
local poolMaxCullDist = 280.0
local materialBackups = {}
local skyBackup = nil
local nightChromeApplied = false
local lastLoggedWindowLit = -1
local lastLoggedLightActive = -1
local lastLoggedPoolActive = -1
local solarCache = nil
local solarState = {}
local solarTimer = 0.0
local cullTimer = 0.0
local lastTodTime = nil
local lastLoadError = nil
local minimapRoadsReset = false
local minimapRoadsReResetDone = false
local minimapRoadsTimer = 0.0
local minimapRoadsCheckTimer = 0.0
local minimapRoadsWarned = false

local solarKeys = {'latitude', 'longitude', 'year', 'month', 'day', 'utcOffset', 'dstRule'}

local function mod(a, m)
  return ((a % m) + m) % m
end

local function clamp(x, lo, hi)
  if x < lo then return lo end
  if x > hi then return hi end
  return x
end

local function smoothstep01(x)
  local t = clamp(x, 0.0, 1.0)
  return t * t * (3.0 - 2.0 * t)
end

-- Deterministic pure-LuaJIT 31-bit string hash (no bitwise op dependency).
local function hashString(str)
  local h = 5381
  for i = 1, #str do
    h = (h * 33 + string.byte(str, i)) % 2147483647
  end
  return h
end

local function hashUnit(seed, salt)
  local h = hashString(tostring(seed) .. '#' .. tostring(salt))
  return (h % 100003) / 100003.0
end

local function readDynOrField(obj, fieldName)
  if not obj then return nil end
  if obj.getDynDataFieldbyName then
    local v = obj:getDynDataFieldbyName(fieldName, 0)
    if v ~= nil and v ~= '' then return tostring(v) end
  end
  if obj.getField then
    local v = obj:getField(fieldName, 0)
    if v ~= nil and v ~= '' then return tostring(v) end
  end
  return nil
end

local function parseColorTokens(text)
  if not text or text == '' then return nil end
  local nums = {}
  for token in tostring(text):gmatch('[^%s,]+') do
    local n = tonumber(token)
    if n then nums[#nums + 1] = n end
  end
  if #nums < 3 then return nil end
  local scale = 1.0
  if nums[1] > 1.0 or nums[2] > 1.0 or nums[3] > 1.0 then
    scale = 255.0
  end
  return {
    clamp(nums[1] / scale, 0.0, 1.0),
    clamp(nums[2] / scale, 0.0, 1.0),
    clamp(nums[3] / scale, 0.0, 1.0),
    nums[4] ~= nil and clamp(nums[4] / (nums[4] > 1.0 and 255.0 or 1.0), 0.0, 1.0) or 1.0,
  }
end

local function readInstanceColor(obj)
  if obj.instanceColor then
    if obj.instanceColor.toTable then
      local ok, tbl = pcall(obj.instanceColor.toTable, obj.instanceColor)
      if ok and tbl and tbl[1] and tbl[2] and tbl[3] then
        return {
          tonumber(tbl[1]) or 1.0,
          tonumber(tbl[2]) or 1.0,
          tonumber(tbl[3]) or 1.0,
          tonumber(tbl[4]) or 1.0,
        }
      end
    elseif obj.instanceColor.r ~= nil then
      return {
        tonumber(obj.instanceColor.r) or 1.0,
        tonumber(obj.instanceColor.g) or 1.0,
        tonumber(obj.instanceColor.b) or 1.0,
        tonumber(obj.instanceColor.a) or 1.0,
      }
    end
  end
  return parseColorTokens(obj:getField('instanceColor', 0)) or {1.0, 1.0, 1.0, 0.0}
end

local function readPosition(obj)
  if obj.getPosition then
    local ok, p = pcall(obj.getPosition, obj)
    if ok and p and p.x then
      return p.x, p.y, p.z
    end
  end
  local field = obj.getField and obj:getField('position', 0) or nil
  if field then
    local nums = {}
    for token in tostring(field):gmatch('[^%s,]+') do
      local n = tonumber(token)
      if n then nums[#nums + 1] = n end
    end
    if #nums >= 3 then
      return nums[1], nums[2], nums[3]
    end
  end
  return 0.0, 0.0, 0.0
end

local function getTimeOfDayState()
  if core_environment and core_environment.getTimeOfDay then
    local tod = core_environment.getTimeOfDay()
    if tod and tod.time ~= nil then return tod end
  end
  local todObj = scenetree and scenetree.tod or nil
  if todObj and todObj.time ~= nil then
    return {
      time = todObj.time,
      latitude = todObj.latitude,
      longitude = todObj.longitude,
      year = todObj.year,
      month = todObj.month,
      day = todObj.day,
      utcOffset = todObj.utcOffset,
      dstRule = todObj.dstRule,
    }
  end
  return nil
end

-- Exact inverse of core/solarTimeOfDay.lua timeFromMinutes:
-- tod.time = 0.0 -> 12:00 (720 min), 0.25 -> 18:00 (1080 min), 0.50 -> 00:00 (0 min).
local function minutesFromTodTime(todTime)
  return mod((todTime + 0.5) * MINUTES_PER_DAY, MINUTES_PER_DAY)
end

local function refreshSolarCache(tod)
  local changed = (solarCache == nil)
  for _, key in ipairs(solarKeys) do
    if solarState[key] ~= tod[key] then
      changed = true
    end
  end
  if not changed then return solarCache end

  for _, key in ipairs(solarKeys) do
    solarState[key] = tod[key]
  end

  local events = nil
  local values = nil
  if core_solarTimeOfDay then
    if core_solarTimeOfDay.getSolarTimeOfDayEvents then
      events = core_solarTimeOfDay.getSolarTimeOfDayEvents(tod)
    end
    if core_solarTimeOfDay.getSolarTimeOfDayValues then
      values = core_solarTimeOfDay.getSolarTimeOfDayValues(tod)
    end
  end

  local sunsetMin = events and events.sunset or nil
  local sunriseMin = events and events.sunrise or nil
  if sunsetMin == nil and values and values.sunset ~= nil then
    sunsetMin = minutesFromTodTime(values.sunset)
  end
  if sunriseMin == nil and values and values.sunrise ~= nil then
    sunriseMin = minutesFromTodTime(values.sunrise)
  end

  solarCache = {
    polar = events and events.polar or nil,
    sunsetMin = sunsetMin or (20.5 * 60.0),
    sunriseMin = sunriseMin or (4.5 * 60.0),
    astronomical = (sunsetMin ~= nil and sunriseMin ~= nil),
  }
  return solarCache
end

-- Map localMin onto a monotonic timeline t anchored at sunset (t = 0) through
-- sunrise (t = nightSpan), with the wrap seam placed safely at solar noon.
local function sunsetTimelineMinutes(localMin, solar)
  local nightSpan = mod(solar.sunriseMin - solar.sunsetMin, MINUTES_PER_DAY)
  local daySpan = MINUTES_PER_DAY - nightSpan
  local t = mod(localMin - solar.sunsetMin, MINUTES_PER_DAY)
  if t >= nightSpan + daySpan * 0.5 then
    t = t - MINUTES_PER_DAY
  end
  return t, nightSpan
end

-- Compute continuous dusk-to-dawn night envelope in [0, 1] for one schedule entry.
local function evaluateWindowEntry(entry, localMin, solar)
  if solar.polar then
    return solar.polar == 'night' and 1.0 or 0.0
  end

  local t, nightSpan = sunsetTimelineMinutes(localMin, solar)
  local ramp = math.max(entry.rampMin, 1.0)
  local onStart = entry.turnOnOffsetMin
  local offEnd = nightSpan + entry.dawnOffsetMin
  local offStart = offEnd - ramp

  if t <= onStart or t >= offEnd then
    return 0.0
  end

  local rise = smoothstep01((t - onStart) / ramp)
  local fall = 1.0 - smoothstep01((t - offStart) / ramp)
  local baseAlpha = math.min(rise, fall)
  if baseAlpha <= 0.0 then
    return 0.0
  end

  -- Apply deterministic late-night dim/lights-out (never applied to allNight / AZS).
  if entry.goesOffLate and not entry.allNight then
    local civilHour = localMin / 60.0
    if civilHour < 12.0 then civilHour = civilHour + 24.0 end
    local lateStart = entry.lateOffHour
    local lateRampHours = math.max(ramp / 60.0, 0.15)
    if civilHour >= lateStart then
      local dimT = smoothstep01((civilHour - lateStart) / lateRampHours)
      local target = 1.0 - dimT * (1.0 - entry.lateMinAlpha)
      baseAlpha = baseAlpha * target
    end
  end

  return clamp(baseAlpha, 0.0, 1.0)
end

-- Compute smooth twilight intensity [0, 1] for streetlights, globes & AZS lights.
local function evaluateLampFactor(localMin, solar, leadMin, tailMin)
  if solar.polar then
    return solar.polar == 'night' and 1.0 or 0.0
  end

  local t, nightSpan = sunsetTimelineMinutes(localMin, solar)
  local ramp = 16.0
  local onStart = -leadMin
  local offEnd = nightSpan + tailMin
  local offStart = offEnd - ramp

  if t <= onStart or t >= offEnd then
    return 0.0
  end

  local rise = smoothstep01((t - onStart) / ramp)
  local fall = 1.0 - smoothstep01((t - offStart) / ramp)
  return clamp(math.min(rise, fall), 0.0, 1.0)
end

local function matchWindowRole(objName, dynRole)
  if dynRole and config.role_schedules[dynRole] then
    return dynRole
  end
  if dynRole == 'apartments' or dynRole == 'house' then return 'residential' end
  if dynRole == 'shop' or dynRole == 'storefront' then return 'commercial' end
  if dynRole == 'church' then return 'landmark' end

  local lower = string.lower(objName or '')
  for prefix, role in pairs(config.window_prefixes or {}) do
    if string.sub(lower, 1, #prefix) == string.lower(prefix) then
      return role
    end
  end
  return nil
end

local function matchGlobePrefix(objName)
  local lower = string.lower(objName or '')
  for _, prefix in ipairs(config.globe_prefixes or {}) do
    if string.sub(lower, 1, #prefix) == string.lower(prefix) then
      return true
    end
  end
  return false
end

local function matchLightCategory(objName)
  local lower = string.lower(objName or '')
  for _, cat in ipairs(config.light_categories or {}) do
    local pfx = string.lower(cat.prefix or '')
    if pfx ~= '' and string.sub(lower, 1, #pfx) == pfx then
      return cat
    end
  end
  return nil
end

local function setLightEnabledSafe(lightObj, enabled)
  if not lightObj then return end
  if lightObj.setLightEnabled then
    lightObj:setLightEnabled(enabled)
  elseif lightObj.obj and lightObj.obj.setLightEnabled then
    lightObj.obj:setLightEnabled(enabled)
  end
end

-- BeamNG 0.41 stores light reach as "range" on SpotLight and "radius" on PointLight.
local function getLightReachField(obj)
  if obj and obj.getClassName and obj:getClassName() == 'SpotLight' then
    return 'range'
  end
  return 'radius'
end

local function setLightPositionSafe(obj, x, y, z)
  if not obj then return end
  if obj.setPosition and vec3 then
    obj:setPosition(vec3(x, y, z))
  elseif obj.setField then
    obj:setField('position', 0, string.format('%.4f %.4f %.4f', x, y, z))
  end
end

local function isPoolSlotName(objName)
  local lower = string.lower(objName or '')
  return string.sub(lower, 1, 15) == 'rusng_lamp_pool'
end

local function logInfo(msg)
  if log then
    log('I', 'rusngNight', tostring(msg))
  end
end

-- BeamNG 0.41's circular HUD minimap caches empty kdNodes on frame 1 before
-- map.getMap().nodes is populated. Reset ui_apps_minimap_roads once nodes are
-- ready, plus a 1-second delayed re-reset once to catch late road registration.
-- Checks both the global and extensions.* tables because the Vue Navigation
-- app loads ui_apps_minimap_minimap (and its roads dependency) lazily.
local function getMinimapRoads()
  if ui_apps_minimap_roads and ui_apps_minimap_roads.reset then
    return ui_apps_minimap_roads
  end
  if extensions and extensions.ui_apps_minimap_roads and extensions.ui_apps_minimap_roads.reset then
    return extensions.ui_apps_minimap_roads
  end
  return nil
end

local function countMapNodes()
  local m = map and map.getMap and map.getMap() or nil
  local nodes = m and m.nodes or nil
  if not nodes then return 0 end
  local n = 0
  for _ in pairs(nodes) do
    n = n + 1
  end
  return n
end

local function resetMinimapRoadsOnce(dt)
  if minimapRoadsReset and minimapRoadsReResetDone then return end
  local step = tonumber(dt) or 0.0
  if not minimapRoadsReset then
    minimapRoadsCheckTimer = minimapRoadsCheckTimer + step
    if step > 0.0 and minimapRoadsCheckTimer < 0.5 then return end
    minimapRoadsCheckTimer = 0.0
    local m = map and map.getMap and map.getMap() or nil
    if not (m and m.nodes and next(m.nodes) ~= nil) then
      return
    end
    local roads = getMinimapRoads()
    if not roads then
      if not minimapRoadsWarned then
        minimapRoadsWarned = true
        logInfo(string.format('rusngNight: waiting for ui_apps_minimap_roads (nodes=%d)', countMapNodes()))
      end
      return
    end
    local ok, err = pcall(function()
      if ui_apps_minimap_roads and ui_apps_minimap_roads.reset then
        ui_apps_minimap_roads.reset()
      else
        roads.reset()
      end
    end)
    if ok then
      minimapRoadsReset = true
      minimapRoadsTimer = 0.0
      logInfo(string.format('rusngNight: minimap roads reset (nodes=%d)', countMapNodes()))
    elseif not minimapRoadsWarned then
      minimapRoadsWarned = true
      logInfo('rusngNight: minimap roads reset error: ' .. tostring(err))
    end
  elseif not minimapRoadsReResetDone then
    minimapRoadsTimer = minimapRoadsTimer + step
    if minimapRoadsTimer >= 1.0 then
      local roads = getMinimapRoads()
      if roads then
        local ok, err = pcall(function()
          roads.reset()
        end)
        if ok then
          logInfo('rusngNight: minimap roads re-reset')
        else
          logInfo('rusngNight: minimap roads re-reset error: ' .. tostring(err))
        end
      end
      minimapRoadsReResetDone = true
    end
  end
end

local function fmtColor4(tbl, fallback)
  local c = tbl or fallback
  return string.format('%.4f %.4f %.4f %.4f', tonumber(c[1]) or 0.0, tonumber(c[2]) or 0.0, tonumber(c[3]) or 0.0, tonumber(c[4]) or 1.0)
end

-- BeamNG 0.41's core_celestial.enableChrome() wipes ScatterSky.nightColor and
-- nightFogColor to "0 0 0 1" and disables useNightCubemap once per level load,
-- producing pitch-black building/tree silhouettes. Re-apply readable moonlit
-- twilight-blue night chrome without disabling stars.
local function ensureReadableNightChrome(force)
  if not config or not config.night_chrome or not scenetree then return end
  local sky = scenetree.findObject and scenetree.findObject('sunsky') or nil
  if not sky and scenetree.findClassObjects then
    local names = scenetree.findClassObjects('ScatterSky')
    if names and names[1] then sky = scenetree.findObject(names[1]) end
  end
  if not sky or not sky.getField then return end

  local curNc = parseColorTokens(sky:getField('nightColor', 0))
  local curSum = curNc and (curNc[1] + curNc[2] + curNc[3]) or 0.0
  local wipedByCelestial = (curSum < 0.10)
  if nightChromeApplied and not force and not wipedByCelestial then return end

  if not skyBackup then
    skyBackup = {
      id = sky:getID(),
      nightColor = sky:getField('nightColor', 0),
      nightFogColor = sky:getField('nightFogColor', 0),
      moonLightColor = sky:getField('moonLightColor', 0),
      ambientScale = sky:getField('ambientScale', 0),
      useNightCubemap = sky.useNightCubemap,
      moonScale = sky.moonScale,
    }
  end

  local nc = config.night_chrome
  if nc.night_color then sky:setField('nightColor', 0, fmtColor4(nc.night_color)) end
  if nc.night_fog_color then sky:setField('nightFogColor', 0, fmtColor4(nc.night_fog_color)) end
  if nc.moon_light_color then sky:setField('moonLightColor', 0, fmtColor4(nc.moon_light_color)) end
  if nc.ambient_scale then sky:setField('ambientScale', 0, fmtColor4(nc.ambient_scale)) end
  if nc.moon_scale ~= nil then sky.moonScale = tonumber(nc.moon_scale) or sky.moonScale end
  -- Keep useNightCubemap=false so skyLutSkyP.hlsl:54 uses our readable nightColor
  -- instead of replacing it with the dark nightCubemap while additive stars stay crisp.
  sky.useNightCubemap = false
  if sky.postApply then sky:postApply() end
  nightChromeApplied = true
  logInfo(string.format('nightChrome applied (prevSum=%.4f, nightColor=%s, nightFog=%s)',
    curSum, tostring(sky:getField('nightColor', 0)), tostring(sky:getField('nightFogColor', 0))))
end

local function bindWindowMaterialsOnce()
  materialBackups = {}
  local targetNits = tonumber(config.min_window_emissive_nits) or 950.0
  for _, matName in ipairs(config.window_materials or {}) do
    local mat = scenetree and scenetree.findObject and scenetree.findObject(matName) or nil
    if mat and mat.getField then
      -- BeamNG 0.41 single-layer pattern: Stages[0] carries emissiveMap + instanceEmissive
      -- with NO instanceBaseColor (avoids activeLayers:2 overhead and matches floodlight).
      local emissiveMap = mat:getField('emissiveMap', 0)
      if emissiveMap and emissiveMap ~= '' then
        local origInstEm = mat:getField('instanceEmissive', 0)
        local origEmFlag = mat:getField('emissive', 0)
        local origInstBase = mat:getField('instanceBaseColor', 0)
        local origNits = mat:getField('emissiveIntensityNits', 0)
        local changed = false
        if origInstEm ~= '1' and origInstEm ~= 'true' then
          mat:setField('instanceEmissive', 0, '1')
          changed = true
        end
        if origEmFlag ~= '1' and origEmFlag ~= 'true' then
          mat:setField('emissive', 0, '1')
          changed = true
        end
        if origInstBase == '1' or origInstBase == 'true' then
          mat:setField('instanceBaseColor', 0, '0')
          changed = true
        end
        local curNits = tonumber(origNits) or 0.0
        if targetNits > 0.0 and math.abs(curNits - targetNits) > 1.0 then
          mat:setField('emissiveIntensityNits', 0, string.format('%.2f', targetNits))
          changed = true
        end
        if changed then
          if mat.flush then mat:flush() end
          if mat.reload then mat:reload() end
        end
        materialBackups[matName] = {
          obj = mat,
          stage = 0,
          origInstEm = origInstEm,
          origEmFlag = origEmFlag,
          origInstBase = origInstBase,
          origNits = origNits,
          writtenInstEm = mat:getField('instanceEmissive', 0),
          writtenEmFlag = mat:getField('emissive', 0),
          writtenInstBase = mat:getField('instanceBaseColor', 0),
          writtenNits = mat:getField('emissiveIntensityNits', 0),
        }
        logInfo(string.format('bindMat %s stage=0 em=%s origInstEm=%s->%s origEm=%s->%s origInstBase=%s->%s nits=%s->%s changed=%s',
          tostring(matName), tostring(emissiveMap),
          tostring(origInstEm), tostring(materialBackups[matName].writtenInstEm),
          tostring(origEmFlag), tostring(materialBackups[matName].writtenEmFlag),
          tostring(origInstBase), tostring(materialBackups[matName].writtenInstBase),
          tostring(origNits), tostring(materialBackups[matName].writtenNits),
          tostring(changed)))
      else
        logInfo(string.format('bindMat %s SKIPPED (stage0 emissiveMap empty: %q)', tostring(matName), tostring(emissiveMap)))
      end
    else
      logInfo(string.format('bindMat %s NOT FOUND in scenetree', tostring(matName)))
    end
  end
end

local function registerWindowObject(obj, role, explicitGroup, explicitAllNight)
  local schedule = config.role_schedules[role] or config.role_schedules['residential']
  if not schedule then return end

  local name = obj.getName and obj:getName() or tostring(obj:getID())
  local x, y, _ = readPosition(obj)
  local groupField = explicitGroup or readDynOrField(obj, 'rusngNightGroup')
  local seed = groupField and (role .. ':' .. tostring(groupField))
    or (name .. ':' .. tostring(math.floor(x * 0.1)) .. ':' .. tostring(math.floor(y * 0.1)))

  local uOn = hashUnit(seed, 'on')
  local uRamp = hashUnit(seed, 'ramp')
  local uLate = hashUnit(seed, 'late')
  local uLateHr = hashUnit(seed, 'late_hr')
  local uDawn = hashUnit(seed, 'dawn')
  local uTint = hashUnit(seed, 'tint')

  local bias = (role == 'residential' or role == 'commercial') and (config.season_early_bias_min or 0.0) or 0.0
  local turnOn = schedule.turn_on_min[1] + uOn * (schedule.turn_on_min[2] - schedule.turn_on_min[1]) + bias
  local rampMin = schedule.ramp_min[1] + uRamp * (schedule.ramp_min[2] - schedule.ramp_min[1])
  local goesOffLate = (uLate < (schedule.late_off_fraction or 0.0))
  local lateOffHour = schedule.late_off_hours[1] + uLateHr * (schedule.late_off_hours[2] - schedule.late_off_hours[1])
  local dawnOff = schedule.dawn_off_min[1] + uDawn * (schedule.dawn_off_min[2] - schedule.dawn_off_min[1])

  local origField = obj:getField('instanceColor', 0)
  local r, g, b = nil, nil, nil
  local tintField = readDynOrField(obj, 'rusngNightTint')
  if tintField then
    local parsedTint = parseColorTokens(tintField)
    if parsedTint then
      r, g, b = parsedTint[1], parsedTint[2], parsedTint[3]
    end
  end
  if r == nil then
    local rgba = readInstanceColor(obj)
    local cr, cg, cb = rgba[1], rgba[2], rgba[3]
    local isUnauthored = ((cr > 0.98 and cg > 0.98 and cb > 0.98) or (cr < 0.02 and cg < 0.02 and cb < 0.02))
    if not isUnauthored then
      r, g, b = cr, cg, cb
    elseif schedule.palette_rgb and #schedule.palette_rgb > 0 then
      local idx = math.floor(uTint * #schedule.palette_rgb) + 1
      if idx > #schedule.palette_rgb then idx = #schedule.palette_rgb end
      local pal = schedule.palette_rgb[idx]
      r, g, b = pal[1], pal[2], pal[3]
    else
      r, g, b = 1.0, 0.82, 0.56
    end
  end

  local allNightDyn = readDynOrField(obj, 'rusngAllNight')
  local allNight = explicitAllNight or (role == 'azs') or (allNightDyn == '1' or allNightDyn == 'true')

  windows[#windows + 1] = {
    id = obj:getID(),
    name = name,
    role = role,
    original = origField,
    written = nil,
    r = r,
    g = g,
    b = b,
    turnOnOffsetMin = turnOn,
    rampMin = rampMin,
    goesOffLate = goesOffLate,
    lateOffHour = lateOffHour,
    lateMinAlpha = schedule.late_min_alpha or 0.0,
    dawnOffsetMin = dawnOff,
    allNight = allNight,
    lastByte = -1,
  }
end

local function registerGlobeObject(obj, explicitRgb)
  local name = obj.getName and obj:getName() or tostring(obj:getID())
  local origField = obj:getField('instanceColor', 0)
  local rgb = explicitRgb
  if not rgb then
    local nightCol = readDynOrField(obj, 'nightEmissiveColor')
    if nightCol then
      rgb = parseColorTokens(nightCol)
    end
  end
  if not rgb then
    local lower = string.lower(name)
    if string.find(lower, 'azs', 1, true) then
      rgb = {0.96, 0.98, 1.00, 1.0}
    elseif string.find(lower, 'led', 1, true) then
      rgb = {0.92, 0.96, 1.00, 1.0}
    else
      rgb = {1.00, 0.78, 0.46, 1.0}
    end
  end
  globes[#globes + 1] = {
    id = obj:getID(),
    name = name,
    original = origField,
    written = nil,
    r = rgb[1],
    g = rgb[2],
    b = rgb[3],
    a = rgb[4] or 1.0,
    isAzs = string.find(string.lower(name), 'azs', 1, true) ~= nil,
    lastByte = -1,
  }
end

local function registerLightObject(obj, cat)
  local x, y, z = readPosition(obj)
  local reachField = getLightReachField(obj)
  local origBrightness = tonumber(obj:getField('brightness', 0)) or 1.0
  local origRadius = tonumber(obj:getField(reachField, 0)) or tonumber(obj:getField('radius', 0)) or 18.0
  local roleTuning = config.light_role_tuning and config.light_role_tuning[cat.role] or nil
  local brightScale = tonumber(roleTuning and roleTuning.brightness_scale)
    or tonumber(config.light_brightness_scale) or 1.55
  local radiusScale = tonumber(roleTuning and roleTuning.radius_scale)
    or tonumber(config.light_radius_scale) or 1.25
  local maxBright = tonumber(roleTuning and roleTuning.max_brightness) or nil
  local targetBrightness = origBrightness * brightScale
  if maxBright ~= nil and targetBrightness > maxBright then
    targetBrightness = maxBright
  end
  local targetRadius = origRadius * radiusScale
  if radiusScale ~= 1.0 and obj.setField then
    obj:setField(reachField, 0, string.format('%.3f', targetRadius))
    if obj.postApply then obj:postApply() end
  end
  lights[#lights + 1] = {
    id = obj:getID(),
    name = obj.getName and obj:getName() or tostring(obj:getID()),
    role = cat.role,
    reachField = reachField,
    x = x,
    y = y,
    z = z,
    cullDistSq = (cat.cull_distance_m or 220.0) * (cat.cull_distance_m or 220.0),
    priority = cat.priority or 50,
    duskLeadMin = cat.dusk_lead_min or 24.0,
    dawnTailMin = cat.dawn_tail_min or 16.0,
    origBrightness = origBrightness,
    origRadius = origRadius,
    baseBrightness = targetBrightness,
    enabled = false,
    lastStep = -1,
  }
  setLightEnabledSafe(obj, false)
end

local function registerPoolSlot(obj)
  local ox, oy, oz = readPosition(obj)
  local reachField = getLightReachField(obj)
  local origReach = tonumber(obj:getField(reachField, 0)) or 32.0
  local origBrightness = tonumber(obj:getField('brightness', 0)) or 2.6
  local origColor = obj:getField('color', 0) or '1.0000 0.7600 0.4400 1.0000'
  poolSlots[#poolSlots + 1] = {
    id = obj:getID(),
    name = obj.getName and obj:getName() or tostring(obj:getID()),
    reachField = reachField,
    origX = ox,
    origY = oy,
    origZ = oz,
    origReach = origReach,
    origBrightness = origBrightness,
    origColor = origColor,
    assignedKey = nil,
    lastStep = -1,
    lastRole = nil,
    enabled = false,
  }
  setLightEnabledSafe(obj, false)
end

local function findCategoryByRole(role)
  for _, cat in ipairs(config.light_categories or {}) do
    if cat.role == role then
      return cat
    end
  end
  local cats = config.light_categories or {}
  return cats[#cats]
end

local function buildPoolSpatialGrid()
  poolGrid = {}
  poolActiveByKey = {}
  pooledTotal = 0
  pooledActive = 0
  poolCellSize = math.max(32.0, tonumber(config.pool_cell_size_m) or 256.0)
  poolMaxCullDist = 0.0
  local entries = config.pooled_lights
  if not entries or #entries == 0 then return end
  local roles = config.pooled_light_roles or {'sodium', 'led', 'courtyard', 'generic'}
  local roleMeta = {}
  for idx, roleName in ipairs(roles) do
    local cat = findCategoryByRole(roleName)
    local rt = config.light_role_tuning and config.light_role_tuning[roleName] or nil
    local bScale = tonumber(rt and rt.brightness_scale) or tonumber(config.light_brightness_scale) or 1.55
    local rScale = tonumber(rt and rt.radius_scale) or tonumber(config.light_radius_scale) or 1.25
    local maxB = tonumber(rt and rt.max_brightness) or nil
    local cullD = tonumber(cat and cat.cull_distance_m) or 220.0
    if cullD > poolMaxCullDist then poolMaxCullDist = cullD end
    local rgb = (cat and cat.default_rgb) or {1.0, 0.78, 0.46}
    roleMeta[idx - 1] = {
      role = roleName,
      colorStr = fmtColor4(rgb, {1.0, 0.78, 0.46, 1.0}),
      cullDistSq = cullD * cullD,
      priority = tonumber(cat and cat.priority) or 60,
      duskLeadMin = tonumber(cat and cat.dusk_lead_min) or 24.0,
      dawnTailMin = tonumber(cat and cat.dawn_tail_min) or 16.0,
      bScale = bScale,
      rScale = rScale,
      maxB = maxB,
    }
  end
  if poolMaxCullDist <= 0.0 then poolMaxCullDist = 280.0 end
  for i = 1, #entries do
    local e = entries[i]
    local lx = tonumber(e[1])
    local ly = tonumber(e[2])
    local lz = tonumber(e[3])
    if lx and ly and lz then
      local rCode = math.floor(tonumber(e[4]) or 0)
      local meta = roleMeta[rCode] or roleMeta[0]
      local rawRange = tonumber(e[5]) or 30.0
      local rawBright = tonumber(e[6]) or 2.4
      local baseBright = rawBright * meta.bScale
      if meta.maxB ~= nil and baseBright > meta.maxB then
        baseBright = meta.maxB
      end
      local gx = math.floor(lx / poolCellSize)
      local gy = math.floor(ly / poolCellSize)
      local cKey = tostring(gx) .. ':' .. tostring(gy)
      local bucket = poolGrid[cKey]
      if not bucket then
        bucket = {}
        poolGrid[cKey] = bucket
      end
      bucket[#bucket + 1] = {
        key = i,
        x = lx,
        y = ly,
        z = lz,
        meta = meta,
        targetReach = rawRange * meta.rScale,
        baseBrightness = baseBright,
      }
      pooledTotal = pooledTotal + 1
    end
  end
end

local function applyWindowsAndGlobes(localMin, solar)
  local nonZeroAlpha = 0
  local sampleInfo = nil
  for _, entry in ipairs(windows) do
    local alpha = evaluateWindowEntry(entry, localMin, solar)
    local byte = math.floor(alpha * 255.0 + 0.5)
    if byte > 0 then nonZeroAlpha = nonZeroAlpha + 1 end
    if byte ~= entry.lastByte then
      local obj = scenetree.findObjectById(entry.id)
      if obj then
        if obj.getField and obj.setField then
          local uird = obj:getField('useInstanceRenderData', 0)
          if uird ~= '1' and uird ~= 'true' then
            obj:setField('useInstanceRenderData', 0, '1')
          end
        end
        local f = byte / 255.0
        local colorStr = string.format('%.5f %.5f %.5f 1.000000', entry.r * f, entry.g * f, entry.b * f)
        obj:setField('instanceColor', 0, colorStr)
        if obj.updateInstanceRenderData then
          obj:updateInstanceRenderData()
        end
        entry.written = obj:getField('instanceColor', 0)
        entry.lastByte = byte
        if not sampleInfo and byte > 0 then
          sampleInfo = string.format('%s alpha=%.3f wrote=%q readback=%q',
            tostring(entry.name), f, colorStr, tostring(entry.written))
        end
      end
    end
  end
  if nonZeroAlpha ~= lastLoggedWindowLit then
    lastLoggedWindowLit = nonZeroAlpha
    logInfo(string.format('applyWindows localMin=%.1f lit=%d/%d sample={%s}',
      localMin, nonZeroAlpha, #windows, sampleInfo or 'none'))
  end

  local streetFactor = evaluateLampFactor(localMin, solar, 24.0, 16.0)
  local azsFactor = evaluateLampFactor(localMin, solar, 30.0, 20.0)

  for _, globe in ipairs(globes) do
    local factor = globe.isAzs and azsFactor or streetFactor
    local byte = math.floor(factor * 255.0 + 0.5)
    if byte ~= globe.lastByte then
      local obj = scenetree.findObjectById(globe.id)
      if obj then
        local f = byte / 255.0
        local colorStr = string.format('%.5f %.5f %.5f %.5f', globe.r * f, globe.g * f, globe.b * f, globe.a)
        obj:setField('instanceColor', 0, colorStr)
        if obj.updateInstanceRenderData then
          obj:updateInstanceRenderData()
        end
        globe.written = obj:getField('instanceColor', 0)
        globe.lastByte = byte
      end
    end
  end
end

local function updateCulledLights(localMin, solar)
  local hasPool = (#poolSlots > 0 and pooledTotal > 0)
  if #lights == 0 and not hasPool then return end

  local camPos = core_camera and core_camera.getPosition and core_camera.getPosition() or nil
  local cx = camPos and camPos.x or 0.0
  local cy = camPos and camPos.y or 0.0
  local cz = camPos and camPos.z or 0.0

  local budget = config.max_active_lights or 72
  local limit = 0
  local candidates = {}

  if #lights > 0 then
    for _, light in ipairs(lights) do
      local factor = evaluateLampFactor(localMin, solar, light.duskLeadMin, light.dawnTailMin)
      if factor > 0.01 then
        local dx = light.x - cx
        local dy = light.y - cy
        local dz = light.z - cz
        local d2 = dx * dx + dy * dy + dz * dz
        if d2 <= light.cullDistSq then
          candidates[#candidates + 1] = {light = light, factor = factor, distSq = d2}
        end
      end
    end

    table.sort(candidates, function(a, b)
      if a.light.priority ~= b.light.priority then
        return a.light.priority > b.light.priority
      end
      return a.distSq < b.distSq
    end)

    local activeSet = {}
    limit = math.min(#candidates, budget)
    for i = 1, limit do
      local item = candidates[i]
      local light = item.light
      activeSet[light.id] = true
      local step = math.floor(item.factor * 32.0 + 0.5)
      local obj = scenetree.findObjectById(light.id)
      if obj then
        if step ~= light.lastStep then
          obj:setField('brightness', 0, string.format('%.4f', light.baseBrightness * (step / 32.0)))
          if obj.postApply then obj:postApply() end
          light.lastStep = step
        end
        if not light.enabled then
          setLightEnabledSafe(obj, true)
          light.enabled = true
        end
      end
    end

    for _, light in ipairs(lights) do
      if light.enabled and not activeSet[light.id] then
        local obj = scenetree.findObjectById(light.id)
        if obj then
          setLightEnabledSafe(obj, false)
        end
        light.enabled = false
      end
    end
  end

  -- Player-centered dynamic SpotLight pooling from O(1) spatial hash grid
  if hasPool then
    local poolBudget = math.min(#poolSlots, math.max(0, budget - limit))
    local pCandidates = {}
    if poolBudget > 0 then
      local gx0 = math.floor(cx / poolCellSize)
      local gy0 = math.floor(cy / poolCellSize)
      local rCells = math.max(1, math.ceil(poolMaxCullDist / poolCellSize))
      for dyC = -rCells, rCells do
        for dxC = -rCells, rCells do
          local bucket = poolGrid[tostring(gx0 + dxC) .. ':' .. tostring(gy0 + dyC)]
          if bucket then
            for bi = 1, #bucket do
              local lum = bucket[bi]
              local meta = lum.meta
              local factor = evaluateLampFactor(localMin, solar, meta.duskLeadMin, meta.dawnTailMin)
              if factor > 0.01 then
                local dx = lum.x - cx
                local dy = lum.y - cy
                local dz = lum.z - cz
                local d2 = dx * dx + dy * dy + dz * dz
                if d2 <= meta.cullDistSq then
                  pCandidates[#pCandidates + 1] = {lum = lum, factor = factor, distSq = d2}
                end
              end
            end
          end
        end
      end
      table.sort(pCandidates, function(a, b)
        if a.lum.meta.priority ~= b.lum.meta.priority then
          return a.lum.meta.priority > b.lum.meta.priority
        end
        return a.distSq < b.distSq
      end)
    end

    local pLimit = math.min(#pCandidates, poolBudget)
    local wanted = {}
    local newActive = {}
    for i = 1, pLimit do
      local item = pCandidates[i]
      wanted[item.lum.key] = item
    end

    -- Pass 1: preserve existing slot assignments to prevent flicker/slot jumping
    local freeSlots = {}
    for si = 1, #poolSlots do
      local slot = poolSlots[si]
      local keepItem = slot.assignedKey and wanted[slot.assignedKey] or nil
      if keepItem then
        newActive[slot.assignedKey] = slot
        wanted[slot.assignedKey] = nil
        local step = math.floor(keepItem.factor * 32.0 + 0.5)
        if step ~= slot.lastStep or not slot.enabled then
          local obj = scenetree.findObjectById(slot.id)
          if obj then
            if step ~= slot.lastStep then
              obj:setField('brightness', 0, string.format('%.4f', keepItem.lum.baseBrightness * (step / 32.0)))
              if obj.postApply then obj:postApply() end
              slot.lastStep = step
            end
            if not slot.enabled then
              setLightEnabledSafe(obj, true)
              slot.enabled = true
            end
          end
        end
      else
        freeSlots[#freeSlots + 1] = slot
      end
    end

    -- Pass 2: assign newly active luminaires to free slots
    local fi = 1
    for i = 1, pLimit do
      local item = pCandidates[i]
      local lum = item.lum
      if wanted[lum.key] and fi <= #freeSlots then
        local slot = freeSlots[fi]
        fi = fi + 1
        local obj = scenetree.findObjectById(slot.id)
        if obj then
          local step = math.floor(item.factor * 32.0 + 0.5)
          setLightPositionSafe(obj, lum.x, lum.y, lum.z)
          obj:setField('color', 0, lum.meta.colorStr)
          obj:setField(slot.reachField, 0, string.format('%.3f', lum.targetReach))
          obj:setField('brightness', 0, string.format('%.4f', lum.baseBrightness * (step / 32.0)))
          if obj.postApply then obj:postApply() end
          setLightEnabledSafe(obj, true)
          slot.assignedKey = lum.key
          slot.lastStep = step
          slot.lastRole = lum.meta.role
          slot.enabled = true
          newActive[lum.key] = slot
        end
      end
    end

    -- Pass 3: turn off unused pool slots
    for k = fi, #freeSlots do
      local slot = freeSlots[k]
      if slot.enabled then
        local obj = scenetree.findObjectById(slot.id)
        if obj then
          setLightEnabledSafe(obj, false)
        end
        slot.enabled = false
      end
      slot.assignedKey = nil
      slot.lastStep = -1
    end

    poolActiveByKey = newActive
    local pActiveCount = 0
    for _ in pairs(newActive) do pActiveCount = pActiveCount + 1 end
    pooledActive = pActiveCount
  end

  if limit ~= lastLoggedLightActive or pooledActive ~= lastLoggedPoolActive then
    lastLoggedLightActive = limit
    lastLoggedPoolActive = pooledActive
    local azsCount, sampleAzs, sampleStreet = 0, nil, nil
    for i = 1, limit do
      local l = candidates[i].light
      if l.role == 'azs' then
        azsCount = azsCount + 1
        sampleAzs = sampleAzs or l.baseBrightness
      elseif not sampleStreet then
        sampleStreet = l.baseBrightness
      end
    end
    logInfo(string.format('updateLights active=%d/%d pooled=%d/%d (slots=%d budget=%d) azs=%d sampleAzsBright=%s sampleStreetBright=%s',
      limit, #lights, pooledActive, pooledTotal, #poolSlots, budget, azsCount, tostring(sampleAzs), tostring(sampleStreet)))
  end
end

local function applyDefaultLicensePlate(vehId)
  if not config or not config.default_license_plate or config.default_license_plate == '' then return end
  if not core_vehicles or not core_vehicles.setPlateText or not FS or not FS.fileExists then return end
  local designPath = 'vehicles/common/licenseplates/' .. tostring(config.default_license_plate) .. '/licensePlate-default.sktemplate.json'
  if not FS:fileExists(designPath) then return end
  local veh = scenetree and scenetree.findObjectById(vehId) or nil
  if not veh then return end
  local current = veh.getDynDataFieldbyName and veh:getDynDataFieldbyName('licenseDesign', 0) or ''
  if current == nil or current == '' or string.find(current, '/default/', 1, true) then
    pcall(core_vehicles.setPlateText, nil, vehId, designPath)
  end
end

function M.load()
  if config then M.onExtensionUnloaded() end
  lastLoadError = nil
  if not jsonReadFile then
    lastLoadError = 'jsonReadFile unavailable'
    return
  end
  local loadedCfg = jsonReadFile(CONFIG_PATH)
  if not loadedCfg then
    local altPath = string.gsub(CONFIG_PATH, '^/', '')
    if altPath ~= CONFIG_PATH then
      loadedCfg = jsonReadFile(altPath)
    end
  end
  if not loadedCfg or loadedCfg.schema_version ~= 1 then
    config = nil
    lastLoadError = 'missing or invalid night_lighting.json'
    return
  end
  config = loadedCfg

  windows, lights, globes, materialBackups = {}, {}, {}, {}
  poolSlots, poolGrid, poolActiveByKey = {}, {}, {}
  pooledTotal, pooledActive = 0, 0
  skyBackup, nightChromeApplied, lastLoggedWindowLit, lastLoggedLightActive, lastLoggedPoolActive = nil, false, -1, -1, -1
  solarCache, solarState, solarTimer, cullTimer, lastTodTime = nil, {}, 0.0, 0.0, nil
  minimapRoadsReset, minimapRoadsReResetDone, minimapRoadsTimer = false, false, 0.0
  minimapRoadsCheckTimer, minimapRoadsWarned = 0.0, false

  local okGrid, errGrid = pcall(buildPoolSpatialGrid)
  if not okGrid then
    lastLoadError = 'poolGrid: ' .. tostring(errGrid)
    if log then log('W', 'rusngNight', lastLoadError) end
  end

  local function recordErr(phase, err)
    local msg = tostring(phase) .. ': ' .. tostring(err)
    lastLoadError = lastLoadError and (lastLoadError .. '; ' .. msg) or msg
    if log then log('W', 'rusngNight', msg) end
  end

  local seenWindowIds = {}
  local seenGlobeIds = {}
  local seenLightIds = {}

  -- 1. Register explicit window/globe/light entries from night_lighting.json
  local okScan, errScan = pcall(function()
    if not scenetree then return end
    for _, row in ipairs(config.explicit_window_objects or {}) do
      local obj = scenetree.findObject(row.name)
      if obj and not seenWindowIds[obj:getID()] then
        seenWindowIds[obj:getID()] = true
        registerWindowObject(obj, row.role or 'residential', row.group, row.all_night == true)
      end
    end

    for _, row in ipairs(config.explicit_globes or {}) do
      local obj = scenetree.findObject(row.name)
      if obj and not seenGlobeIds[obj:getID()] then
        seenGlobeIds[obj:getID()] = true
        registerGlobeObject(obj, row.rgb)
      end
    end

    for _, row in ipairs(config.explicit_lights or {}) do
      local obj = scenetree.findObject(row.name)
      if obj and not seenLightIds[obj:getID()] then
        seenLightIds[obj:getID()] = true
        local cat = matchLightCategory(row.name) or config.light_categories[#config.light_categories]
        if cat then registerLightObject(obj, cat) end
      end
    end

    -- 2. Auto-discover prefix & dynamic-field scene objects once on level load
    if scenetree.findClassObjects then
      for _, objName in ipairs(scenetree.findClassObjects('TSStatic') or {}) do
        local obj = scenetree.findObject(objName)
        if obj then
          local id = obj:getID()
          if not seenWindowIds[id] then
            local dynRole = readDynOrField(obj, 'rusngNightRole')
            local role = matchWindowRole(objName, dynRole)
            if role then
              seenWindowIds[id] = true
              registerWindowObject(obj, role, nil, false)
            end
          end
          if not seenGlobeIds[id] and matchGlobePrefix(objName) then
            seenGlobeIds[id] = true
            registerGlobeObject(obj, nil)
          end
        end
      end

      for _, cls in ipairs({'SpotLight', 'PointLight'}) do
        for _, objName in ipairs(scenetree.findClassObjects(cls) or {}) do
          local obj = scenetree.findObject(objName)
          if obj and not seenLightIds[obj:getID()] then
            if isPoolSlotName(objName) then
              seenLightIds[obj:getID()] = true
              registerPoolSlot(obj)
            else
              local cat = matchLightCategory(objName)
              if cat then
                seenLightIds[obj:getID()] = true
                registerLightObject(obj, cat)
              end
            end
          end
        end
      end
    end
  end)
  if not okScan then recordErr('scan', errScan) end

  local okMat, errMat = pcall(bindWindowMaterialsOnce)
  if not okMat then recordErr('bindMat', errMat) end

  local okSky, errSky = pcall(ensureReadableNightChrome, true)
  if not okSky then recordErr('nightChrome', errSky) end

  local okMap, errMap = pcall(resetMinimapRoadsOnce, 0.0)
  if not okMap then recordErr('minimapRoads', errMap) end

  -- Apply level-default Russian region-37 license plate to any already-spawned vehicles.
  local okPlates, errPlates = pcall(function()
    if scenetree and scenetree.findClassObjects then
      for _, vehName in ipairs(scenetree.findClassObjects('BeamNGVehicle') or {}) do
        local veh = scenetree.findObject(vehName)
        if veh and veh.getID then
          applyDefaultLicensePlate(veh:getID())
        end
      end
    end
  end)
  if not okPlates then recordErr('plates', errPlates) end

  local okTod, errTod = pcall(function()
    local tod = getTimeOfDayState()
    if tod and tod.time ~= nil then
      local solar = refreshSolarCache(tod)
      local localMin = minutesFromTodTime(tod.time)
      lastTodTime = tod.time
      logInfo(string.format('loaded level=%s windows=%d lights=%d poolSlots=%d pooledTotal=%d globes=%d tod=%.4f localMin=%.1f sunset=%.1f sunrise=%.1f astro=%s',
        tostring(LEVEL_ID), #windows, #lights, #poolSlots, pooledTotal, #globes, tod.time, localMin,
        solar.sunsetMin or -1, solar.sunriseMin or -1, tostring(solar.astronomical)))
      applyWindowsAndGlobes(localMin, solar)
      updateCulledLights(localMin, solar)
    else
      logInfo(string.format('loaded level=%s windows=%d lights=%d poolSlots=%d pooledTotal=%d globes=%d (no tod yet)',
        tostring(LEVEL_ID), #windows, #lights, #poolSlots, pooledTotal, #globes))
    end
  end)
  if not okTod then recordErr('initialApply', errTod) end
end

function M.onUpdate(dtReal, dtSim, dtRaw)
  if not config then return end
  ensureReadableNightChrome(false)
  local dt = tonumber(dtReal) or 0.016
  resetMinimapRoadsOnce(dt)
  solarTimer = solarTimer + dt
  cullTimer = cullTimer + dt

  local tod = getTimeOfDayState()
  if not tod or tod.time == nil then return end

  local timeJumped = (lastTodTime == nil) or (math.abs(tod.time - lastTodTime) > 0.0002)
  if timeJumped or solarTimer >= (config.solar_interval_s or 0.5) then
    solarTimer = 0.0
    lastTodTime = tod.time
    local solar = refreshSolarCache(tod)
    local localMin = minutesFromTodTime(tod.time)
    applyWindowsAndGlobes(localMin, solar)
    if timeJumped or cullTimer >= (config.cull_interval_s or 0.25) then
      cullTimer = 0.0
      updateCulledLights(localMin, solar)
    end
  elseif cullTimer >= (config.cull_interval_s or 0.25) then
    cullTimer = 0.0
    local solar = refreshSolarCache(tod)
    local localMin = minutesFromTodTime(tod.time)
    updateCulledLights(localMin, solar)
  end
end

function M.snapshot()
  local activeWindows = 0
  local roleCounts = {}
  for _, entry in ipairs(windows) do
    roleCounts[entry.role] = (roleCounts[entry.role] or 0) + 1
    if entry.lastByte > 0 then
      activeWindows = activeWindows + 1
    end
  end
  local activeLights = 0
  for _, light in ipairs(lights) do
    if light.enabled then
      activeLights = activeLights + 1
    end
  end
  local sampleWindow = nil
  for _, entry in ipairs(windows) do
    if entry.lastByte > 0 then
      sampleWindow = {name = entry.name, role = entry.role, alphaByte = entry.lastByte, written = entry.written}
      break
    end
  end
  local boundMats = {}
  for matName, backup in pairs(materialBackups) do
    boundMats[matName] = {stage = backup.stage or 0, instEm = backup.writtenInstEm, em = backup.writtenEmFlag, instBase = backup.writtenInstBase, nits = backup.writtenNits}
  end
  return {
    loaded = (config ~= nil),
    levelId = LEVEL_ID,
    extension = EXT_STEM,
    todTime = lastTodTime,
    solar = solarCache,
    windowCount = #windows,
    activeWindowCount = activeWindows,
    lightCount = #lights,
    activeLightCount = activeLights,
    poolSlotCount = #poolSlots,
    pooledLightTotal = pooledTotal,
    pooledLightActive = pooledActive,
    globeCount = #globes,
    roleBreakdown = roleCounts,
    nightChromeApplied = nightChromeApplied,
    minimapRoadsReset = minimapRoadsReset,
    minimapRoadsReResetDone = minimapRoadsReResetDone,
    boundMaterials = boundMats,
    sampleWindow = sampleWindow,
    lastLoadError = lastLoadError,
  }
end

function M.onExtensionUnloaded()
  if config then
    for _, entry in ipairs(windows) do
      local obj = scenetree and scenetree.findObjectById(entry.id) or nil
      if obj and entry.written and obj:getField('instanceColor', 0) == entry.written then
        obj:setField('instanceColor', 0, entry.original)
        if obj.updateInstanceRenderData then obj:updateInstanceRenderData() end
      end
    end
    for _, globe in ipairs(globes) do
      local obj = scenetree and scenetree.findObjectById(globe.id) or nil
      if obj and globe.written and obj:getField('instanceColor', 0) == globe.written then
        obj:setField('instanceColor', 0, globe.original)
        if obj.updateInstanceRenderData then obj:updateInstanceRenderData() end
      end
    end
    for _, light in ipairs(lights) do
      local obj = scenetree and scenetree.findObjectById(light.id) or nil
      if obj then
        obj:setField('brightness', 0, string.format('%.4f', light.origBrightness or light.baseBrightness))
        if light.origRadius ~= nil then
          obj:setField(light.reachField or 'radius', 0, string.format('%.3f', light.origRadius))
        end
        if obj.postApply then obj:postApply() end
        setLightEnabledSafe(obj, false)
      end
    end
    for _, slot in ipairs(poolSlots) do
      local obj = scenetree and scenetree.findObjectById(slot.id) or nil
      if obj then
        setLightPositionSafe(obj, slot.origX or 0.0, slot.origY or 0.0, slot.origZ or -500.0)
        if slot.origColor ~= nil then obj:setField('color', 0, slot.origColor) end
        if slot.origReach ~= nil then obj:setField(slot.reachField or 'range', 0, string.format('%.3f', slot.origReach)) end
        if slot.origBrightness ~= nil then obj:setField('brightness', 0, string.format('%.4f', slot.origBrightness)) end
        if obj.postApply then obj:postApply() end
        setLightEnabledSafe(obj, false)
      end
    end
    for matName, backup in pairs(materialBackups) do
      local mat = scenetree and scenetree.findObject(matName) or nil
      if mat and mat == backup.obj then
        local st = backup.stage or 0
        local changed = false
        if mat:getField('instanceEmissive', st) == backup.writtenInstEm and backup.origInstEm ~= nil then
          mat:setField('instanceEmissive', st, backup.origInstEm)
          changed = true
        end
        if mat:getField('emissive', st) == backup.writtenEmFlag and backup.origEmFlag ~= nil then
          mat:setField('emissive', st, backup.origEmFlag)
          changed = true
        end
        if mat:getField('instanceBaseColor', st) == backup.writtenInstBase and backup.origInstBase ~= nil then
          mat:setField('instanceBaseColor', st, backup.origInstBase)
          changed = true
        end
        if mat:getField('emissiveIntensityNits', st) == backup.writtenNits and backup.origNits ~= nil then
          mat:setField('emissiveIntensityNits', st, backup.origNits)
          changed = true
        end
        if changed then
          if mat.flush then mat:flush() end
          if mat.reload then mat:reload() end
        end
      end
    end
    if skyBackup and scenetree and scenetree.findObjectById then
      local sky = scenetree.findObjectById(skyBackup.id)
      if sky then
        if skyBackup.nightColor ~= nil then sky:setField('nightColor', 0, skyBackup.nightColor) end
        if skyBackup.nightFogColor ~= nil then sky:setField('nightFogColor', 0, skyBackup.nightFogColor) end
        if skyBackup.moonLightColor ~= nil then sky:setField('moonLightColor', 0, skyBackup.moonLightColor) end
        if skyBackup.ambientScale ~= nil then sky:setField('ambientScale', 0, skyBackup.ambientScale) end
        if skyBackup.useNightCubemap ~= nil then sky.useNightCubemap = skyBackup.useNightCubemap end
        if skyBackup.moonScale ~= nil then sky.moonScale = skyBackup.moonScale end
        if sky.postApply then sky:postApply() end
      end
    end
  end
  config = nil
  windows, lights, globes, materialBackups = {}, {}, {}, {}
  poolSlots, poolGrid, poolActiveByKey = {}, {}, {}
  pooledTotal, pooledActive = 0, 0
  skyBackup, nightChromeApplied, lastLoggedWindowLit, lastLoggedLightActive, lastLoggedPoolActive = nil, false, -1, -1, -1
  solarCache, solarState, lastTodTime = nil, {}, nil
  minimapRoadsReset, minimapRoadsReResetDone, minimapRoadsTimer = false, false, 0.0
  minimapRoadsCheckTimer, minimapRoadsWarned = 0.0, false
end

M.getState = M.snapshot

function M.onVehicleSpawned(vehId)
  applyDefaultLicensePlate(vehId)
end

M.onExtensionLoaded = M.load
function M.onClientStartMission(levelPath)
  if not config then
    M.load()
  end
end
M.onClientEndMission = M.onExtensionUnloaded

return M
'''
