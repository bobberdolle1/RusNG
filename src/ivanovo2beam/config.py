"""Configuration loading and validation.

Every tunable in the pipeline lives in YAML under ``configs/``. Nothing is
hard-coded in the modules, so a different region is a different config file
rather than a code change. This module turns those files into validated,
immutable dataclasses and fails loudly on anything inconsistent.

The important derived quantity is the **terrain grid**::

    extent_m = (grid_size - 1) * square_size_m

BeamNG tiles its terrain as a vertex grid, so an ``n`` by ``n`` grid of
``squareSize`` metres spans ``(n - 1) * squareSize`` metres, not
``n * squareSize``. That off-by-one is real and was confirmed against shipped
levels: automation_test_track uses 4096 vertices at 0.5 m and sits at
``position.x = -1023.75``, which is exactly ``-(4096 - 1) * 0.5 / 2``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ivanovo2beam.beamng.ter import MAX_SIZE as TER_MAX_SIZE
from ivanovo2beam.beamng.ter import MIN_SIZE as TER_MIN_SIZE
from ivanovo2beam.gis.projection import BBox, RegionProjection

#: Repository root, i.e. the parent of the ``src`` directory.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Default relative cache and output directories.
DEFAULT_CACHE_DIR = ".cache"
DEFAULT_BUILD_DIR = "build"


class ConfigError(ValueError):
    """Raised when a configuration file is missing or inconsistent."""


# ---------------------------------------------------------------------------
# Terrain
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TerrainGridSpec:
    """Geometry of one BeamNG ``TerrainBlock``.

    Attributes:
        grid_size: Vertices per side. BeamNG requires a power of two in
            ``[128, 8192]``.
        square_size_m: Ground spacing between adjacent vertices, in metres.
            The world is 1:1, so this is a sampling density, not a scale.
    """

    grid_size: int
    square_size_m: float

    def __post_init__(self) -> None:
        size = self.grid_size
        if not isinstance(size, int):
            raise ConfigError(f"terrain.grid_size must be an int, got {type(size).__name__}")
        if not (TER_MIN_SIZE <= size <= TER_MAX_SIZE):
            raise ConfigError(
                f"terrain.grid_size {size} outside BeamNG's supported range [{TER_MIN_SIZE}, {TER_MAX_SIZE}]"
            )
        if size & (size - 1):
            raise ConfigError(f"terrain.grid_size {size} must be a power of two")
        if not math.isfinite(self.square_size_m) or self.square_size_m <= 0:
            raise ConfigError(
                f"terrain.square_size_m must be positive and finite, got {self.square_size_m!r}"
            )

    @property
    def extent_m(self) -> float:
        """Side length of the terrain in metres."""
        return (self.grid_size - 1) * self.square_size_m

    @property
    def vertical_step_m(self) -> float:
        """Height quantisation step for a given vertical range (see ``ter``)."""
        return 1.0 / 65536.0

    def vertical_step_for(self, max_height_m: float) -> float:
        """Return the height quantisation step for a vertical range.

        Args:
            max_height_m: The terrain block's ``maxHeight`` in metres.

        Returns:
            The smallest representable height difference, in metres.
        """
        return max_height_m / 65536.0

    @classmethod
    def from_config(cls, data: Any) -> TerrainGridSpec:
        """Build from a config mapping."""
        if not isinstance(data, dict):
            raise ConfigError(f"terrain config must be a mapping, got {type(data).__name__}")
        try:
            grid_size = int(data["grid_size"])
        except KeyError as exc:
            raise ConfigError("terrain.grid_size is required") from exc

        if "square_size_m" in data:
            square_size = float(data["square_size_m"])
        elif "extent_m" in data:
            # Derive the spacing that makes the grid span the requested extent.
            square_size = float(data["extent_m"]) / (grid_size - 1)
        else:
            raise ConfigError("terrain needs either square_size_m or extent_m")
        return cls(grid_size=grid_size, square_size_m=square_size)


# ---------------------------------------------------------------------------
# Roads
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RoadClassSpec:
    """Geometry and surface defaults for one OSM ``highway=*`` class.

    Real OSM tags always win: ``lanes``, ``width``, ``surface``, ``maxspeed``,
    ``oneway``, ``bridge`` and ``tunnel`` on an individual way override these
    defaults. These values only fill the gaps.

    Attributes:
        width_m: Carriageway width used when OSM gives no ``width``.
        lanes: Lane count used when OSM gives no ``lanes``.
        shoulder_m: Width of each shoulder, used by the corridor generator.
        surface: Default surface key, e.g. ``asphalt`` or ``gravel``.
        speed_kph: Default speed limit used when OSM gives no ``maxspeed``.
        drivable: Whether the class is rendered as a drivable road.
        priority: Junction precedence; higher wins when classes conflict.
    """

    width_m: float
    lanes: int
    shoulder_m: float
    surface: str
    speed_kph: float
    drivable: bool = True
    priority: int = 0


DEFAULT_ROAD_CLASSES: dict[str, RoadClassSpec] = {
    "motorway": RoadClassSpec(15.0, 4, 2.0, "asphalt", 110.0, priority=100),
    "motorway_link": RoadClassSpec(8.0, 2, 1.0, "asphalt", 60.0, priority=95),
    "trunk": RoadClassSpec(14.0, 4, 1.5, "asphalt", 90.0, priority=90),
    "trunk_link": RoadClassSpec(8.0, 2, 1.0, "asphalt", 60.0, priority=85),
    "primary": RoadClassSpec(10.0, 2, 1.5, "asphalt", 90.0, priority=80),
    "primary_link": RoadClassSpec(7.0, 2, 1.0, "asphalt", 60.0, priority=75),
    "secondary": RoadClassSpec(9.0, 2, 1.0, "asphalt", 90.0, priority=70),
    "secondary_link": RoadClassSpec(7.0, 2, 1.0, "asphalt", 60.0, priority=65),
    "tertiary": RoadClassSpec(8.0, 2, 1.0, "asphalt", 90.0, priority=60),
    "tertiary_link": RoadClassSpec(7.0, 2, 1.0, "asphalt", 60.0, priority=55),
    "unclassified": RoadClassSpec(6.5, 2, 0.5, "asphalt", 60.0, priority=50),
    "residential": RoadClassSpec(6.0, 2, 0.0, "asphalt", 60.0, priority=45),
    "living_street": RoadClassSpec(5.5, 2, 0.0, "asphalt", 20.0, priority=40),
    "service": RoadClassSpec(4.5, 2, 0.0, "asphalt", 20.0, priority=30),
    "track": RoadClassSpec(3.5, 1, 0.0, "gravel", 30.0, priority=20),
    "path": RoadClassSpec(2.0, 1, 0.0, "gravel", 10.0, drivable=False, priority=10),
    "footway": RoadClassSpec(2.0, 1, 0.0, "concrete", 5.0, drivable=False, priority=5),
    "cycleway": RoadClassSpec(2.0, 1, 0.0, "asphalt", 15.0, drivable=False, priority=5),
    "pedestrian": RoadClassSpec(3.0, 1, 0.0, "concrete", 5.0, drivable=False, priority=5),
    "steps": RoadClassSpec(1.5, 1, 0.0, "concrete", 5.0, drivable=False, priority=1),
}


@dataclass(frozen=True, slots=True)
class RoadSettings:
    """Road generation settings.

    Attributes:
        classes: Per-class defaults keyed by OSM ``highway`` value.
        junction_snap_m: Nodes closer than this are welded into one junction.
        simplify_tolerance_m: Douglas-Peucker tolerance applied to centrelines.
            Kept small because simplification moves the road away from reality.
        corridor_half_width_m: Extra graded width either side of the
            carriageway when carving the terrain corridor.
        max_grade: Maximum longitudinal gradient. Longer than this and the road
            is re-profiled rather than allowed to exceed it.
    """

    classes: dict[str, RoadClassSpec] = field(default_factory=lambda: dict(DEFAULT_ROAD_CLASSES))
    junction_snap_m: float = 0.5
    simplify_tolerance_m: float = 0.75
    corridor_half_width_m: float = 12.0
    max_grade: float = 0.12
    max_grade_by_class: dict[str, float] | None = None
    cross_slope_limit: float = 0.06
    bridge_ramp_grade: float = 0.05
    verge_policy: str = "bounded_verge"
    trolleybus_wires: bool = True
    overhead_gantries: bool = True
    streetlight_density: float = 1.0
    max_streetlight_spots: int = 800
    urban_residential_spotlights: bool = False
    include_wear_overlays: bool = True

    def spec_for(self, highway: str | None) -> RoadClassSpec | None:
        """Return the class spec for an OSM ``highway`` tag value.

        Args:
            highway: The tag value, e.g. ``"residential"``.

        Returns:
            The matching spec, or ``None`` when the class is not modelled.
        """
        if highway is None:
            return None
        return self.classes.get(highway.strip().lower())

    @classmethod
    def from_config(cls, data: Any) -> RoadSettings:
        """Build from a config mapping, merging over the built-in defaults."""
        data = data or {}
        classes = dict(DEFAULT_ROAD_CLASSES)
        for key, spec in (data.get("classes") or {}).items():
            base = classes.get(key)
            merged = {
                "width_m": spec.get("width_m", base.width_m if base else 6.0),
                "lanes": spec.get("lanes", base.lanes if base else 2),
                "shoulder_m": spec.get("shoulder_m", base.shoulder_m if base else 0.0),
                "surface": spec.get("surface", base.surface if base else "asphalt"),
                "speed_kph": spec.get("speed_kph", base.speed_kph if base else 60.0),
                "drivable": spec.get("drivable", base.drivable if base else True),
                "priority": spec.get("priority", base.priority if base else 0),
            }
            classes[key] = RoadClassSpec(**merged)
        raw_mgbc = data.get("max_grade_by_class")
        max_grade_by_class = (
            {str(k): float(v) for k, v in raw_mgbc.items()}
            if isinstance(raw_mgbc, dict)
            else None
        )
        verge_policy = str(data.get("verge_policy", "bounded_verge")).strip().lower()
        return cls(
            classes=classes,
            junction_snap_m=float(data.get("junction_snap_m", 0.5)),
            simplify_tolerance_m=float(data.get("simplify_tolerance_m", 0.75)),
            corridor_half_width_m=float(data.get("corridor_half_width_m", 12.0)),
            max_grade=float(data.get("max_grade", 0.12)),
            max_grade_by_class=max_grade_by_class,
            cross_slope_limit=float(data.get("cross_slope_limit", 0.06)),
            bridge_ramp_grade=float(data.get("bridge_ramp_grade", 0.05)),
            verge_policy=verge_policy,
            trolleybus_wires=bool(data.get("trolleybus_wires", True)),
            overhead_gantries=bool(data.get("overhead_gantries", True)),
            streetlight_density=float(data.get("streetlight_density", 1.0)),
            max_streetlight_spots=int(data.get("max_streetlight_spots", 800)),
            urban_residential_spotlights=bool(data.get("urban_residential_spotlights", False)),
            include_wear_overlays=bool(data.get("include_wear_overlays", True)),
        )


# ---------------------------------------------------------------------------
# Level
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LevelSpec:
    """One buildable BeamNG level.

    A level is a single BeamNG world: one or more terrain blocks plus the
    objects placed on them. ``ivanovo_mvp`` is a small detailed sector;
    a regional build is a different :class:`LevelSpec` over the same region.

    Attributes:
        id: BeamNG level identifier, used as the folder name under ``levels/``.
        title: Human-readable title shown in the level selector.
        center_lon: Longitude of the level centre.
        center_lat: Latitude of the level centre.
        grid: Terrain grid geometry.
        max_height_m: Vertical range encoded in the heightmap. When ``None``
            the builder derives it from the DEM.
        ground_margin_m: Headroom added above and below the real elevation
            range when choosing the vertical range.
        spawn_lon: Longitude the player spawn should be placed near. Defaults
            to the level's own centre ``center_lon``. A corridor level sets
            this explicitly to start at one city rather than in farmland at the
            bounding-box midpoint.
        spawn_lat: Latitude the player spawn should be placed near.
    """

    id: str
    title: str
    center_lon: float
    center_lat: float
    grid: TerrainGridSpec
    max_height_m: float | None = None
    ground_margin_m: float = 5.0
    spawn_lon: float | None = None
    spawn_lat: float | None = None
    time_of_day: float = 0.5
    axis_tilt: float = 23.44
    weather_preset: str = "partly_cloudy"
    season: str = "summer"

    def __post_init__(self) -> None:
        if not self.id or not self.id.replace("_", "").isalnum():
            raise ConfigError(
                f"level.id {self.id!r} must be non-empty and contain only letters, "
                "digits and underscores (it becomes a folder name in BeamNG)"
            )
        if not -180.0 <= self.center_lon <= 180.0:
            raise ConfigError(f"level center_lon out of range: {self.center_lon}")
        if not -90.0 <= self.center_lat <= 90.0:
            raise ConfigError(f"level center_lat out of range: {self.center_lat}")
        if (self.spawn_lon is None) != (self.spawn_lat is None):
            raise ConfigError("level.spawn needs both a longitude and a latitude")
        if self.spawn_lon is not None and not -180.0 <= self.spawn_lon <= 180.0:
            raise ConfigError(f"level spawn_lon out of range: {self.spawn_lon}")
        if self.spawn_lat is not None and not -90.0 <= self.spawn_lat <= 90.0:
            raise ConfigError(f"level spawn_lat out of range: {self.spawn_lat}")

    def spawn_anchor(
        self,
        projection: RegionProjection,
    ) -> tuple[float, float]:
        """Return the world point the player spawn should be placed near.

        Args:
            projection: The region's world plane, used to convert the explicit
                spawn coordinate (or the level's centre when omitted).

        Returns:
            ``(x, y)`` in metres.
        """
        if self.spawn_lon is not None and self.spawn_lat is not None:
            return projection.geo_to_world(self.spawn_lon, self.spawn_lat)
        # Default to the level's own centre so a standalone town sector (e.g.
        # Plyos or Kineshma) never anchors its spawn in a different city.
        return projection.geo_to_world(self.center_lon, self.center_lat)

    @classmethod
    def from_config(cls, data: Any) -> LevelSpec:
        """Build from a config mapping."""
        if not isinstance(data, dict):
            raise ConfigError("level config must be a mapping")
        center = data.get("center")
        if center is None:
            raise ConfigError("level.center [lon, lat] is required")
        spawn = data.get("spawn")
        if spawn is not None and len(spawn) != 2:
            raise ConfigError("level.spawn must be [lon, lat]")
        return cls(
            id=str(data["id"]),
            title=str(data.get("title", data["id"])),
            center_lon=float(center[0]),
            center_lat=float(center[1]),
            grid=TerrainGridSpec.from_config(data.get("terrain", {})),
            max_height_m=(None if data.get("max_height_m") is None else float(data["max_height_m"])),
            ground_margin_m=float(data.get("ground_margin_m", 5.0)),
            spawn_lon=None if spawn is None else float(spawn[0]),
            spawn_lat=None if spawn is None else float(spawn[1]),
            time_of_day=float(data.get("time_of_day", 0.5)),
            axis_tilt=float(data.get("axis_tilt", 23.44)),
            weather_preset=str(data.get("weather_preset", "partly_cloudy")).strip().lower(),
            season=str(data.get("season", "summer")).strip().lower(),
        )


# ---------------------------------------------------------------------------
# Quality Presets
# ---------------------------------------------------------------------------

QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "performance": {
        "interior_quality": "low",
        "destructibles": False,
        "vegetation_density": 0.5,
        "lighting_quality": "low",
        "traffic_density": 0.5,
        "lod_distance": 0.65,
    },
    "balanced": {
        "interior_quality": "medium",
        "destructibles": True,
        "vegetation_density": 0.75,
        "lighting_quality": "medium",
        "traffic_density": 0.8,
        "lod_distance": 0.85,
    },
    "high": {
        "interior_quality": "high",
        "destructibles": True,
        "vegetation_density": 1.0,
        "lighting_quality": "high",
        "traffic_density": 1.0,
        "lod_distance": 1.0,
    },
    "ultra": {
        "interior_quality": "ultra",
        "destructibles": True,
        "vegetation_density": 1.35,
        "lighting_quality": "ultra",
        "traffic_density": 1.25,
        "lod_distance": 1.35,
    },
}


def resolve_quality_settings(preset: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve quality settings from a named preset plus optional YAML overrides."""
    key = str(preset or "high").strip().lower()
    if key not in QUALITY_PRESETS:
        raise ConfigError(
            f"quality_preset must be one of {sorted(QUALITY_PRESETS)}, got {preset!r}"
        )
    resolved = dict(QUALITY_PRESETS[key])
    if overrides:
        for k in ("interior_quality", "destructibles", "vegetation_density", "lighting_quality", "traffic_density", "lod_distance"):
            if k in overrides and overrides[k] is not None:
                resolved[k] = overrides[k]
    return resolved


# ---------------------------------------------------------------------------
# Project
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    """Fully resolved project configuration.

    Attributes:
        root: Repository root the paths are relative to.
        region_id: Stable region identifier, e.g. ``"ivanovo_oblast"``.
        region_title: Human-readable region name.
        bbox: Geographic extent of the region.
        projection: The metric world plane.
        terrain_source: DEM provider key.
        terrain_resolution_m: Nominal DEM resolution to request.
        sectors: Sector grid settings.
        roads: Road generation settings.
        buildings_enabled: Whether to generate building footprints.
        vegetation_enabled: Whether to generate vegetation.
        level: Optional single-level specification (MVP builds).
        cache_dir: Root of the download/derivation cache.
        build_dir: Root for generated output.
    """

    root: Path
    region_id: str
    region_title: str
    bbox: BBox
    projection: RegionProjection
    terrain_source: str
    terrain_resolution_m: float
    sectors: dict[str, Any]
    roads: RoadSettings
    buildings_enabled: bool
    vegetation_enabled: bool
    water_enabled: bool
    railways_enabled: bool
    bridges_enabled: bool
    level: LevelSpec | None
    cache_dir: Path
    build_dir: Path
    buildings_max_buildings: int | None = None
    buildings_priority_mode: str = "corridor_aware"
    buildings_corridor_radius_m: float = 100.0
    buildings_chunk_size_m: float = 500.0
    buildings_lod_thresholds: tuple[int, int, int] = (600, 200, 14)
    buildings_nulldetail_px: int = 6
    buildings_generate_fences: bool = True
    buildings_living_windows: str = "off"
    bake_procedural_dds: bool = False
    vegetation_max_trees: int = 45000
    asset_manifest: Path | None = None
    weather_preset: str = "partly_cloudy"
    season: str = "summer"
    night_lighting_enabled: bool = True
    night_max_active_lights: int = 72
    railways_chunk_size_m: float = 800.0
    enable_fuel_facilities: bool = True
    enable_block_courtyards: bool = True
    emit_navgraph: bool = True
    navgraph_mode: str = "decalroad"
    navgraph_spacing_m: float = 12.0
    quality_preset: str = "high"
    quality_settings: dict[str, Any] = field(default_factory=lambda: dict(QUALITY_PRESETS["high"]))
    wayfinding_enabled: bool = True
    bigmap_enabled: bool = True
    companion_enabled: bool = False
    audio_enabled: bool = True
    living_world_enabled: bool = True
    gameplay_enabled: bool = True
    gameplay_fines_enabled: bool = False
    driving_school_enabled: bool = True
    interactive_enabled: bool = False

    # ------------------------------------------------------------- derived paths

    def cache_path(self, *parts: str) -> Path:
        """Return a path inside the cache, creating nothing."""
        return self.cache_dir.joinpath(*parts)

    def build_path(self, *parts: str) -> Path:
        """Return a path inside the build output, creating nothing."""
        return self.build_dir.joinpath(*parts)

    @property
    def sector_size_m(self) -> float:
        """Sector edge length in metres."""
        return float(self.sectors["size_m"])

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(
        cls,
        path: str | Path,
        root: Path | None = None,
        *,
        overlays: Sequence[str | Path] | None = None,
    ) -> ProjectConfig:
        """Load and validate a config file, optionally deep-merging overlay YAMLs.

        Args:
            path: Path to a YAML config. Relative paths resolve against
                ``root`` (or the repository root).
            root: Repository root. Defaults to the installed package's root.
            overlays: Optional ordered sequence of YAML overlay files (e.g.
                ``configs/local_ccd.yaml``) deep-merged on top of the base config.

        Returns:
            The validated configuration.

        Raises:
            ConfigError: If any file is missing, is not valid YAML, or any
                required setting is absent or inconsistent.
        """

        def _deep_merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
            merged: dict[str, Any] = dict(dst)
            for key, val in src.items():
                if isinstance(val, dict) and isinstance(merged.get(key), dict):
                    merged[key] = _deep_merge(merged[key], val)
                else:
                    merged[key] = val
            return merged

        def _read_yaml_dict(raw_path: str | Path, base_dir: Path) -> tuple[Path, dict[str, Any]]:
            p = Path(raw_path)
            if not p.is_absolute():
                p = base_dir / p
            if not p.is_file():
                raise ConfigError(f"config file not found: {p}")
            try:
                doc = yaml.safe_load(p.read_text(encoding="utf-8"))
            except yaml.YAMLError as exc:
                raise ConfigError(f"{p} is not valid YAML: {exc}") from exc
            if not isinstance(doc, dict):
                raise ConfigError(f"{p} must contain a YAML mapping at the top level")
            return p, doc

        base = REPO_ROOT if root is None else Path(root)
        config_path, raw = _read_yaml_dict(path, base)
        source_parts = [str(config_path)]
        for ov in overlays or ():
            ov_path, ov_doc = _read_yaml_dict(ov, base)
            raw = _deep_merge(raw, ov_doc)
            source_parts.append(str(ov_path))
        return cls.from_mapping(raw, root=base, source="+".join(source_parts))

    @classmethod
    def from_mapping(
        cls,
        raw: dict[str, Any],
        root: Path | None = None,
        source: str = "<mapping>",
    ) -> ProjectConfig:
        """Build a configuration from an already-parsed mapping.

        Args:
            raw: The parsed YAML mapping.
            root: Repository root for relative paths.
            source: Description used in error messages.

        Returns:
            The validated configuration.
        """
        base = REPO_ROOT if root is None else Path(root)

        region = raw.get("region")
        if not isinstance(region, dict):
            raise ConfigError(f"{source}: missing 'region' mapping")
        try:
            bbox = BBox.from_config(region["bbox"])
        except KeyError as exc:
            raise ConfigError(f"{source}: region.bbox is required") from exc

        projection = RegionProjection.from_config(region)

        terrain = raw.get("terrain") or {}
        sectors_cfg = raw.get("sectors") or {}
        sector_size = float(sectors_cfg.get("size_m", 2000.0))
        if not math.isfinite(sector_size) or sector_size <= 0:
            raise ConfigError(f"{source}: sectors.size_m must be positive, got {sector_size!r}")

        level_cfg = raw.get("level")
        level = LevelSpec.from_config(level_cfg) if level_cfg else None

        cache_dir = Path(raw.get("cache", {}).get("dir", DEFAULT_CACHE_DIR))
        build_cfg = raw.get("build") or {}
        build_dir = Path(build_cfg.get("dir", DEFAULT_BUILD_DIR))
        bake_procedural_dds = bool(build_cfg.get("bake_procedural_dds", False))
        buildings_cfg = raw.get("buildings") or {}
        vegetation_cfg = raw.get("vegetation") or {}
        raw_max_buildings = buildings_cfg.get("max_buildings")
        buildings_max = None if raw_max_buildings is None else int(raw_max_buildings)
        priority_mode = str(buildings_cfg.get("priority_mode", "corridor_aware")).strip().lower()
        if priority_mode not in {"corridor_aware", "area"}:
            raise ConfigError(
                f"{source}: buildings.priority_mode must be 'corridor_aware' or 'area', got {priority_mode!r}"
            )
        corridor_radius_m = float(buildings_cfg.get("corridor_radius_m", 100.0))
        if not math.isfinite(corridor_radius_m) or corridor_radius_m < 0.0:
            raise ConfigError(
                f"{source}: buildings.corridor_radius_m must be >= 0, got {corridor_radius_m!r}"
            )
        chunk_size_m = float(buildings_cfg.get("chunk_size_m", 500.0))
        if not math.isfinite(chunk_size_m) or chunk_size_m <= 0.0:
            raise ConfigError(
                f"{source}: buildings.chunk_size_m must be > 0, got {chunk_size_m!r}"
            )
        raw_lods = buildings_cfg.get("lod_thresholds", [600, 200, 14])
        if not isinstance(raw_lods, (list, tuple)) or len(raw_lods) != 3:
            raise ConfigError(
                f"{source}: buildings.lod_thresholds must be a 3-element list, got {raw_lods!r}"
            )
        lod_thresholds = (int(raw_lods[0]), int(raw_lods[1]), int(raw_lods[2]))
        nulldetail_px = int(buildings_cfg.get("nulldetail_px", 6))
        if nulldetail_px < 0:
            raise ConfigError(
                f"{source}: buildings.nulldetail_px must be >= 0, got {nulldetail_px!r}"
            )
        generate_fences = bool(buildings_cfg.get("fences", True))
        living_windows = str(buildings_cfg.get("living_windows", "off")).strip().lower() or "off"

        vegetation_max = int(vegetation_cfg.get("max_trees", 45000))
        if buildings_max is not None and buildings_max < 0:
            raise ConfigError(f"{source}: buildings.max_buildings must be >= 0, got {buildings_max}")
        if vegetation_max < 0:
            raise ConfigError(f"{source}: vegetation.max_trees must be >= 0, got {vegetation_max}")

        assets_cfg = raw.get("assets") or {}
        raw_manifest = assets_cfg.get("manifest") if isinstance(assets_cfg, dict) else None
        if raw_manifest is None:
            ext_cfg = raw.get("external_assets") or {}
            if isinstance(ext_cfg, dict) and bool(ext_cfg.get("enabled", True)):
                raw_manifest = ext_cfg.get("manifest")
        if raw_manifest is None:
            raw_manifest = raw.get("asset_manifest")
        asset_manifest: Path | None = None
        if raw_manifest:
            m_path = Path(str(raw_manifest))
            asset_manifest = (base / m_path) if not m_path.is_absolute() else m_path

        weather_preset = str(
            raw.get("weather_preset", level.weather_preset if level is not None else "partly_cloudy")
        ).strip().lower()
        season = str(
            raw.get("season", level.season if level is not None else "summer")
        ).strip().lower()
        night_cfg = raw.get("night_lighting") or {}
        night_lighting_enabled = bool(raw.get("night_lighting_enabled", night_cfg.get("enabled", True)))
        night_max_active_lights = int(raw.get("night_max_active_lights", night_cfg.get("max_active_lights", 72)))
        if night_max_active_lights < 0:
            raise ConfigError(f"{source}: night_max_active_lights must be >= 0, got {night_max_active_lights}")
        railways_cfg = raw.get("railways") or {}
        railways_chunk_size_m = float(raw.get("railways_chunk_size_m", railways_cfg.get("chunk_size_m", 800.0)))
        if not math.isfinite(railways_chunk_size_m) or railways_chunk_size_m <= 0.0:
            raise ConfigError(f"{source}: railways_chunk_size_m must be > 0, got {railways_chunk_size_m!r}")
        enable_fuel_facilities = bool(raw.get("enable_fuel_facilities", True))
        enable_block_courtyards = bool(raw.get("enable_block_courtyards", True))
        nav_cfg = raw.get("navigation") or {}
        emit_navgraph = bool(raw.get("emit_navgraph", nav_cfg.get("emit_navgraph", True)))
        navgraph_mode = str(raw.get("navgraph_mode", nav_cfg.get("mode", "decalroad"))).strip().lower()
        if navgraph_mode not in {"decalroad", "lane_graph"}:
            raise ConfigError(
                f"{source}: navgraph_mode must be 'decalroad' or 'lane_graph', got {navgraph_mode!r}"
            )
        navgraph_spacing_m = float(raw.get("navgraph_spacing_m", nav_cfg.get("spacing_m", 12.0)))
        if not math.isfinite(navgraph_spacing_m) or navgraph_spacing_m <= 0.0:
            raise ConfigError(f"{source}: navgraph_spacing_m must be > 0, got {navgraph_spacing_m!r}")
        quality_cfg = raw.get("quality") or {}
        quality_preset = str(
            raw.get("quality_preset", quality_cfg.get("preset", "high") if isinstance(quality_cfg, dict) else "high")
        ).strip().lower()
        quality_overrides = quality_cfg if isinstance(quality_cfg, dict) else None
        quality_settings = resolve_quality_settings(quality_preset, overrides=quality_overrides)

        wayfinding_cfg = raw.get("wayfinding") or {}
        bigmap_cfg = raw.get("bigmap") or {}
        companion_cfg = raw.get("companion") or {}
        audio_cfg = raw.get("audio") or {}
        living_cfg = raw.get("living_world") or {}
        gameplay_cfg = raw.get("gameplay") or {}
        interactive_cfg = raw.get("interactive") or {}

        wayfinding_enabled = bool(raw.get("wayfinding_enabled", wayfinding_cfg.get("enabled", True)))
        bigmap_enabled = bool(raw.get("bigmap_enabled", bigmap_cfg.get("enabled", True)))
        companion_enabled = bool(raw.get("companion_enabled", companion_cfg.get("enabled", False)))
        audio_enabled = bool(raw.get("audio_enabled", audio_cfg.get("enabled", True)))
        living_world_enabled = bool(raw.get("living_world_enabled", living_cfg.get("enabled", True)))
        gameplay_enabled = bool(raw.get("gameplay_enabled", gameplay_cfg.get("enabled", True)))
        gameplay_fines_enabled = bool(
            raw.get("gameplay_fines_enabled", gameplay_cfg.get("fines_enabled", False))
        )
        driving_school_enabled = bool(
            raw.get("driving_school_enabled", gameplay_cfg.get("driving_school_enabled", True))
        )
        interactive_enabled = bool(raw.get("interactive_enabled", interactive_cfg.get("enabled", False)))

        return cls(
            root=base,
            region_id=str(region.get("id", "region")),
            region_title=str(region.get("title", region.get("id", "Region"))),
            bbox=bbox,
            projection=projection,
            terrain_source=str(terrain.get("source", "copernicus_glo30")),
            terrain_resolution_m=float(terrain.get("resolution_m", 30.0)),
            sectors={"size_m": sector_size},
            roads=RoadSettings.from_config(raw.get("roads")),
            buildings_enabled=bool(buildings_cfg.get("enabled", True)),
            vegetation_enabled=bool(vegetation_cfg.get("enabled", False)),
            water_enabled=bool((raw.get("water") or {}).get("enabled", True)),
            railways_enabled=bool(railways_cfg.get("enabled", True)),
            bridges_enabled=bool((raw.get("bridges") or {}).get("enabled", True)),
            level=level,
            cache_dir=(base / cache_dir) if not cache_dir.is_absolute() else cache_dir,
            build_dir=(base / build_dir) if not build_dir.is_absolute() else build_dir,
            buildings_max_buildings=buildings_max,
            buildings_priority_mode=priority_mode,
            buildings_corridor_radius_m=corridor_radius_m,
            buildings_chunk_size_m=chunk_size_m,
            buildings_lod_thresholds=lod_thresholds,
            buildings_nulldetail_px=nulldetail_px,
            buildings_generate_fences=generate_fences,
            buildings_living_windows=living_windows,
            bake_procedural_dds=bake_procedural_dds,
            vegetation_max_trees=vegetation_max,
            asset_manifest=asset_manifest,
            weather_preset=weather_preset,
            season=season,
            night_lighting_enabled=night_lighting_enabled,
            night_max_active_lights=night_max_active_lights,
            railways_chunk_size_m=railways_chunk_size_m,
            enable_fuel_facilities=enable_fuel_facilities,
            enable_block_courtyards=enable_block_courtyards,
            emit_navgraph=emit_navgraph,
            navgraph_mode=navgraph_mode,
            navgraph_spacing_m=navgraph_spacing_m,
            quality_preset=quality_preset,
            quality_settings=quality_settings,
            wayfinding_enabled=wayfinding_enabled,
            bigmap_enabled=bigmap_enabled,
            companion_enabled=companion_enabled,
            audio_enabled=audio_enabled,
            living_world_enabled=living_world_enabled,
            gameplay_enabled=gameplay_enabled,
            gameplay_fines_enabled=gameplay_fines_enabled,
            driving_school_enabled=driving_school_enabled,
            interactive_enabled=interactive_enabled,
        )

    # ------------------------------------------------------------------ helpers

    def level_grid_center(self, level: LevelSpec | None = None) -> tuple[float, float]:
        """Return the world coordinates of a level's centre.

        Args:
            level: Level to locate. Defaults to :attr:`level`.

        Returns:
            ``(x, y)`` in metres.

        Raises:
            ConfigError: If no level is configured.
        """
        spec = level if level is not None else self.level
        if spec is None:
            raise ConfigError("no level configured; pass one or set the 'level' block")
        return self.projection.geo_to_world(spec.center_lon, spec.center_lat)

    def level_terrain_origin(self, level: LevelSpec | None = None) -> tuple[float, float]:
        """Return the world coordinates of a terrain grid's minimum corner.

        This is the value that belongs in BeamNG's ``TerrainBlock.position``.

        Args:
            level: Level to locate. Defaults to :attr:`level`.

        Returns:
            ``(x, y)`` of the south-west corner in metres.

        Raises:
            ConfigError: If no level is configured.
        """
        spec = level if level is not None else self.level
        if spec is None:
            raise ConfigError("no level configured; pass one or set the 'level' block")
        cx, cy = self.projection.geo_to_world(spec.center_lon, spec.center_lat)
        half = spec.grid.extent_m / 2.0
        return (cx - half, cy - half)
