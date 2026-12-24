"""End-to-end level build: geodata in, installable BeamNG level out.

This module is the spine of the pipeline. Each stage is cached on disk, so a
re-run after a failure or a tuning change only redoes the work that actually
changed::

    DEM  ──fetch_dem──► .cache/dem/<key>.tif
    OSM  ──fetch_overpass (tiled)──► .cache/osm/<key>.osm
         ──parse + merge + project──► roads in world metres
    DEM + roads ──build_terrain──► heightmap with graded road corridors
         ──scene assembly──► levels/<id>/{info.json, main/**, *.ter, art/**}
         ──package──► build/<id>.zip

Everything written is deterministic: regenerating an unchanged level produces
byte-identical files, because every object UUID is derived from stable keys and
no stage uses an unseeded random number generator.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import shutil
import time
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ivanovo2beam.beamng.level import (
    SceneTree,
    TerrainPlacement,
    add_spawn_point,
    build_info_json,
    build_sun_and_sky,
    stable_uuid,
    write_level_files,
)
from ivanovo2beam.beamng.night_lighting import (
    NightLightingSpec,
    emit_night_lighting_runtime,
)
from ivanovo2beam.beamng.materials import (
    DEFAULT_MATERIAL_ORDER,
    build_materials_json,
    referenced_asset_paths,
    write_terrain_base_textures,
)
from ivanovo2beam.beamng.preview import generate_level_preview_png
from ivanovo2beam.beamng.ter import write_ter
from ivanovo2beam.buildings.export import export_buildings
from ivanovo2beam.buildings.footprints import extract_buildings
from ivanovo2beam.osm.merge import merge_osm_data, osm_bbox_tiles
from ivanovo2beam.provenance import (
    append_attribution_to_description,
    build_attribution_manifest,
    write_attribution_files,
)
from ivanovo2beam.roads.bridges import (
    compute_bridge_deck_profile,
    detect_twin_bridge_suppressed_sides,
    emit_bridges_materials,
    export_bridge_bundle,
    snap_bridge_profile_portals,
)
from ivanovo2beam.roads.build import (
    _should_generate_markings,
    add_network_to_scene,
    build_carriageway_index,
    generate_lane_markings,
    road_to_decal_objects,
    roads_to_corridors,
    sample_points_z,
    sample_surface_z,
    sanitize_road_nodes,
)
from ivanovo2beam.roads.junctions import (
    build_intersection_models,
    export_beamng_traffic_signals,
    export_urban_interface,
    place_traffic_signals,
)
from ivanovo2beam.roads.markings import match_segment_irs_for_piece
from ivanovo2beam.roads.materials import write_road_materials
from ivanovo2beam.roads.network import extract_roads, road_network_stats
from ivanovo2beam.roads.props import add_roadside_props_to_scene
from ivanovo2beam.roads.railways import (
    export_railways,
    extract_railways,
    railways_to_corridors,
)
from ivanovo2beam.roads.semantics import build_road_network_ir
from ivanovo2beam.terrain.builder import (
    build_terrain,
    export_road_collision_ribbons,
    stamp_urban_hardscape_layers,
)
from ivanovo2beam.urban.dressing import export_urban_dressing
from ivanovo2beam.urban.fuel_facilities import (
    extract_fuel_station_sites,
    filter_suppressed_azs_buildings,
)
from ivanovo2beam.vegetation.extract import extract_vegetation
from ivanovo2beam.vegetation.forest import export_vegetation
from ivanovo2beam.water.export import export_water_to_scene
from ivanovo2beam.water.extract import extract_water
from ivanovo2beam.world_ir import WorldFeatureIR, WorldFeatureRegistry

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable, Sequence

    from ivanovo2beam.config import ProjectConfig

#: ``binaryFormat`` string the game writes into ``<terrain>.terrain.json``.
#: Reproduced verbatim for compatibility. It is descriptive legacy text: the
#: ``layerTextureMap`` it advertises does not exist in the v9 payload, which was
#: proven by byte-accounting seven shipped terrains.
_TERRAIN_BINARY_FORMAT = (
    "version(char), size(unsigned int), heightMap(heightMapSize * heightMapItemSize), "
    "layerMap(layerMapSize * layerMapItemSize), "
    "layerTextureMap(layerMapSize * layerMapItemSize), materialNames"
)

#: How far outside the terrain a road is still rendered, in metres. Roads
#: leaving the mapped area should visibly continue rather than stop dead at the
#: boundary, but must not drag corridors to the horizon.
ROAD_RENDER_MARGIN_M = 250.0


@dataclass(slots=True)
class BuildResult:
    """What a build produced.

    Attributes:
        level_id: BeamNG level identifier.
        level_dir: The built level directory, i.e. ``build/levels/<id>``.
        mod_zip: Packaged mod archive, when packaging was requested.
        stats: Stage-by-stage diagnostics.
        durations: Wall-clock seconds per stage.
        warnings: Non-fatal problems worth surfacing to the user.
    """

    level_id: str
    level_dir: Path
    mod_zip: Path | None = None
    stats: dict[str, Any] = field(default_factory=dict)
    durations: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """Return a multi-line human-readable build report."""
        lines = [f"level {self.level_id}", f"  output: {self.level_dir}"]
        if self.mod_zip:
            lines.append(f"  mod zip: {self.mod_zip} ({self.mod_zip.stat().st_size / 1e6:.1f} MB)")
        for stage, seconds in self.durations.items():
            lines.append(f"  {stage:<12} {seconds:6.1f}s")
        stats = self.stats
        if "terrain" in stats:
            t = stats["terrain"]
            lines.append(
                f"  terrain     {t['grid_size']}x{t['grid_size']} @ {t['cell_size_m']} m "
                f"= {t['extent_m'] / 1000:.2f} km, elevations {t['dem_min_m']:.1f}..{t['dem_max_m']:.1f} m"
            )
        if "roads" in stats:
            r = stats["roads"]
            lines.append(
                f"  roads       {r['roads']} ways, {r['total_length_km']} km "
                f"({r.get('bridges', 0)} bridges, {r.get('tunnels', 0)} tunnels)"
            )
        if "export" in stats:
            e = stats["export"]
            lines.append(f"  decals      {e['exported']} DecalRoads, {e['nodes']} nodes")
        if "water" in stats and stats["water"].get("rivers"):
            w = stats["water"]
            lines.append(
                f"  water       {w.get('rivers', 0)} rivers ({w.get('river_length_km', 0.0):.1f} km), "
                f"{w.get('water_bodies', 0)} bodies ({w.get('water_area_km2', 0.0):.2f} km²)"
            )
        if "bridges" in stats and stats["bridges"].get("bridges"):
            br = stats["bridges"]
            lines.append(
                f"  bridges     {br['bridges']} 3D structures ({br.get('total_length_m', 0.0):.0f} m deck)"
            )
        if "railways" in stats and stats["railways"].get("railways"):
            rw = stats["railways"]
            lines.append(
                f"  railways    {rw['railways']} 1520mm tracks, {rw.get('length_km', 0.0):.1f} km"
            )
        if stats.get("buildings", {}).get("buildings"):
            b = stats["buildings"]
            lines.append(
                f"  buildings   {b['buildings']} placed "
                f"({b.get('archetypes', 0)} archetypes, {b.get('unique_meshes', 0)} unique)"
            )
        if stats.get("vegetation", {}).get("trees"):
            v = stats["vegetation"]
            lines.append(
                f"  vegetation  {v['trees']} trees across {v.get('areas', 0)} areas"
            )
        for warning in self.warnings:
            lines.append(f"  WARNING: {warning}")
        return "\n".join(lines)


_LANDMARK_BUILDING_TAGS = frozenset(
    {
        "apartments",
        "commercial",
        "retail",
        "industrial",
        "warehouse",
        "school",
        "university",
        "college",
        "hospital",
        "clinic",
        "church",
        "cathedral",
        "chapel",
        "public",
        "civic",
        "government",
        "train_station",
        "transportation",
        "office",
        "hotel",
        "dormitory",
        "kindergarten",
        "sports_hall",
        "stadium",
    }
)
_LANDMARK_ARCHETYPES = frozenset(
    {
        "apartments",
        "apartment",
        "industrial",
        "commercial",
        "school",
        "hospital",
        "civic",
        "church",
    }
)


def _building_center_xy(b: Any) -> tuple[float, float]:
    """Return a fast deterministic ``(x, y)`` centroid for a BuildingFootprint or stub."""
    ring = getattr(b, "ring", None)
    if ring is not None:
        arr = np.asarray(ring, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] > 0:
            pts = arr[:-1] if arr.shape[0] > 1 and np.array_equal(arr[0], arr[-1]) else arr
            return (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
    xy = getattr(b, "center_xy", None)
    if xy is not None:
        return (float(xy[0]), float(xy[1]))
    c = getattr(b, "centroid", None)
    if c is not None:
        return (float(c[0]), float(c[1]))
    return (0.0, 0.0)


def _filter_optional_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    """Filter keyword arguments to those accepted by ``fn`` (supports pre-merge stubs)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return {k: v for k, v in candidates.items() if v is not None}
    return {k: v for k, v in candidates.items() if k in params and v is not None}


def _load_local_overrides(config: ProjectConfig, level_id: str) -> dict[str, Any] | None:
    """Load optional persistent ``configs/overrides/<level_id>.(json|yaml|yml)`` rules."""
    base_dir = Path(getattr(config, "root", Path.cwd())) / "configs" / "overrides"
    for ext in (".json", ".yaml", ".yml"):
        cand = base_dir / f"{level_id}{ext}"
        if not cand.is_file():
            continue
        try:
            text = cand.read_text(encoding="utf-8")
            if ext == ".json":
                parsed = json.loads(text)
            else:
                import yaml

                parsed = yaml.safe_load(text)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


_LUA_EXTENSION_SUFFIXES = (
    "Night",
    "Fuel",
    "Navigation",
    "DrivingSchool",
    "Companion",
    "Interactive",
)


def _lua_extension_prefix(level_id: str) -> str:
    """Return an underscore-free camelCase Lua extension prefix (``rusng<PascalLevel>``).

    BeamNG maps ``_`` in extension names to ``/`` directory separators, so flat
    ``lua/ge/extensions/*.lua`` files must not contain underscores.
    """
    import re

    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", str(level_id or "level").strip()) if p]
    pascal = "".join(p.capitalize() for p in parts) or "Level"
    return f"rusng{pascal}"


def _level_lua_extension_names(level_id: str) -> tuple[str, ...]:
    """Return the exact camelCase ``*.lua`` extension filenames for ``level_id``."""
    prefix = _lua_extension_prefix(level_id)
    return tuple(f"{prefix}{suffix}.lua" for suffix in _LUA_EXTENSION_SUFFIXES)


def render_unified_main_level_lua(extension_stems: Sequence[str]) -> str:
    """Render ONE unified ``levels/<id>/mainLevel.lua`` loading/unloading all extensions.

    Level-scoped only: never mutates global BeamNG user settings.
    """
    unique_stems: list[str] = []
    seen: set[str] = set()
    for stem in extension_stems:
        clean = str(stem).strip()
        if clean and clean not in seen:
            seen.add(clean)
            unique_stems.append(clean)
    lua_array = ", ".join(json.dumps(s) for s in unique_stems)
    return (
        "-- RusNG unified level autoload hook (night lighting, fuel POIs, optional lane navgraph).\n"
        "-- Level-scoped only: never modifies global BeamNG user settings.\n\n"
        "local M = {}\n\n"
        f"local EXT_NAMES = {{{lua_array}}}\n"
        "local loadedForMission = false\n\n"
        "local function loadAll()\n"
        "  if not extensions then return end\n"
        "  for _, name in ipairs(EXT_NAMES) do\n"
        "    if extensions.load then\n"
        "      pcall(extensions.load, name)\n"
        "    end\n"
        "    local ext = extensions[name]\n"
        "    if ext and type(ext.load) == 'function' then\n"
        "      if type(ext.snapshot) ~= 'function' or not (ext.snapshot().loaded) then\n"
        "        pcall(ext.load)\n"
        "      end\n"
        "    end\n"
        "  end\n"
        "  loadedForMission = true\n"
        "end\n\n"
        "local function unloadAll()\n"
        "  if not extensions then return end\n"
        "  for i = #EXT_NAMES, 1, -1 do\n"
        "    local name = EXT_NAMES[i]\n"
        "    local ext = extensions[name]\n"
        "    if ext and type(ext.onExtensionUnloaded) == 'function' then\n"
        "      pcall(ext.onExtensionUnloaded)\n"
        "    end\n"
        "    if extensions.unload then\n"
        "      pcall(extensions.unload, name)\n"
        "    end\n"
        "  end\n"
        "  loadedForMission = false\n"
        "end\n\n"
        "function M.onClientStartMission(levelPath)\n"
        "  loadAll()\n"
        "end\n\n"
        "function M.onClientEndMission(levelPath)\n"
        "  if loadedForMission then\n"
        "    unloadAll()\n"
        "  end\n"
        "end\n\n"
        "return M\n"
    )


def write_unified_main_level_lua(
    level_dir: Path,
    extension_stems: Sequence[str],
) -> Path:
    """Write ``level_dir/mainLevel.lua`` loading/unloading ``extension_stems``."""
    out_path = Path(level_dir) / "mainLevel.lua"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_unified_main_level_lua(extension_stems), encoding="utf-8")
    return out_path


def prioritize_buildings_corridor_aware(
    buildings: Sequence[Any],
    roads: Sequence[Any],
    *,
    max_buildings: int | None,
    corridor_radius_m: float = 100.0,
    bounds: tuple[float, float, float, float] | None = None,
) -> list[Any]:
    """Rank and cap buildings by landmarks + road-corridor proximity instead of area alone.

    Pure area cutoffs drop 95%+ of private-sector ``house`` footprints and leave
    rural/peri-urban roadsides empty. This deterministic ranking keeps:
    1. Landmarks, named buildings, multi-story blocks (``>= 3`` levels),
       civic/commercial/industrial/apartment archetypes, and large (``>= 240 m^2``) structures;
    2. Roadside buildings inside ``corridor_radius_m`` (streetfront row within
       ``35 m`` ahead of deeper parcels, non-sheds ahead of sheds);
    3. Remaining interior footprints by descending area.
    """
    items = list(buildings)
    if bounds is not None:
        min_x, min_y, max_x, max_y = bounds
        items = [
            b
            for b in items
            if (c := _building_center_xy(b)) and min_x <= c[0] <= max_x and min_y <= c[1] <= max_y
        ]
    if max_buildings is None or len(items) <= max_buildings:
        return items
    if max_buildings <= 0:
        return []

    road_pts_list: list[np.ndarray] = []
    for road in roads:
        if not getattr(road, "drivable", True):
            continue
        pts = np.asarray(getattr(road, "points", ()), dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2:
            continue
        # Resample segments at <= 15 m so long straight highways never create distance blind spots.
        deltas = np.diff(pts[:, :2], axis=0)
        lens = np.hypot(deltas[:, 0], deltas[:, 1])
        road_pts_list.append(pts[:, :2])
        long_idx = np.flatnonzero(lens > 15.0)
        for idx in long_idx:
            steps = int(math.ceil(float(lens[idx]) / 15.0))
            ts = np.linspace(0.0, 1.0, steps + 1)[1:-1]
            interp = pts[idx : idx + 1, :2] + ts[:, None] * (pts[idx + 1 : idx + 2, :2] - pts[idx : idx + 1, :2])
            road_pts_list.append(interp)

    distances = np.full(len(items), 1e9, dtype=np.float64)
    if road_pts_list:
        all_road_pts = np.vstack(road_pts_list)
        centroids = np.asarray([_building_center_xy(b) for b in items], dtype=np.float64)
        try:
            from scipy.spatial import cKDTree

            tree = cKDTree(all_road_pts)
            distances, _ = tree.query(centroids)
        except Exception:  # pragma: no cover - scipy is standard in runtime
            distances = np.full(len(items), 0.0, dtype=np.float64)

    eff_radius = max(1.0, float(corridor_radius_m))
    streetfront_m = min(35.0, eff_radius * 0.5)

    def _sort_key(idx_and_b: tuple[int, Any]) -> tuple[Any, ...]:
        idx, b = idx_and_b
        area = float(getattr(b, "area_m2", 0.0))
        levels = float(getattr(b, "levels", 1.0) or 1.0)
        klass = str(getattr(b, "klass", "") or getattr(b, "archetype", "") or "").lower()
        btag = str(getattr(b, "building_tag", "") or "").lower()
        has_name = bool(getattr(b, "name", None))
        is_major = (
            klass in _LANDMARK_ARCHETYPES
            or btag in _LANDMARK_BUILDING_TAGS
            or levels >= 3.0
            or area >= 240.0
            or has_name
        )
        dist = float(distances[idx])
        osm_id = int(getattr(b, "osm_id", idx))
        if is_major:
            return (0, 0, 0, -round(area, 2), osm_id)
        is_shed = 1 if (klass in {"shed", "garage"} or btag in {"shed", "garage", "garages"}) else 0
        if dist <= eff_radius:
            band = 0 if dist <= streetfront_m else 1
            return (1, band, is_shed, -min(round(area, 1), 300.0), round(dist, 1), osm_id)
        return (2, is_shed, 0, -round(area, 2), osm_id)

    ranked = sorted(enumerate(items), key=_sort_key)
    return [b for _, b in ranked[:max_buildings]]


# ---------------------------------------------------------------------------
# Small file writers
# ---------------------------------------------------------------------------


def _clip_ground_decal_roads_to_bounds(
    objects: list[dict[str, Any]],
    level_id: str,
    bounds: tuple[float, float, float, float],
) -> tuple[list[dict[str, Any]], int, int]:
    """Clip ``DecalRoad``s (including off-map ``overObjects`` bridges) strictly inside terrain bounds.

    Roads extracted with ``ROAD_RENDER_MARGIN_M`` remain available for grading
    and crossing cuts, while clipping exported decals avoids BeamNG
    ``SceneStaticDecalRoadManager`` 2048 m / ``inf`` packing errors off-terrain.
    """
    from shapely.geometry import LineString, box

    min_x, min_y, max_x, max_y = bounds
    clip_box = box(min_x, min_y, max_x, max_y)
    kept: list[dict[str, Any]] = []
    exported = 0
    node_total = 0

    for obj in objects:
        if obj.get("class") != "DecalRoad":
            kept.append(obj)
            continue

        raw_nodes = obj.get("nodes") or []
        if len(raw_nodes) < 2:
            continue
        xs = [float(n[0]) for n in raw_nodes]
        ys = [float(n[1]) for n in raw_nodes]
        if min(xs) >= min_x and max(xs) <= max_x and min(ys) >= min_y and max(ys) <= max_y:
            kept.append(obj)
            exported += 1
            node_total += len(raw_nodes)
            continue
        if max(xs) < min_x or min(xs) > max_x or max(ys) < min_y or min(ys) > max_y:
            continue

        width = float(raw_nodes[0][3])
        line = LineString([(float(n[0]), float(n[1]), float(n[2])) for n in raw_nodes])
        clipped = line.intersection(clip_box)
        if clipped.is_empty:
            continue
        parts = [clipped] if isinstance(clipped, LineString) else [
            g for g in getattr(clipped, "geoms", ()) if isinstance(g, LineString) and not g.is_empty
        ]
        base_name = str(obj.get("name") or obj.get("persistentId") or "road")
        for idx, part in enumerate(parts):
            coords = list(part.coords)
            if len(coords) < 2 or part.length < 0.5:
                continue
            raw_xyz = np.asarray(
                [
                    [
                        round(float(c[0]), 5),
                        round(float(c[1]), 5),
                        round(float(c[2]) if len(c) >= 3 else float(raw_nodes[0][2]), 5),
                    ]
                    for c in coords
                ],
                dtype=np.float64,
            )
            clean_xyz = sanitize_road_nodes(raw_xyz, min_spacing_m=0.5, reversal_dot=-0.65)
            if clean_xyz.shape[0] < 2:
                continue
            dedup = [[float(p[0]), float(p[1]), float(p[2]), width] for p in clean_xyz]
            seg_len = sum(
                math.hypot(dedup[i + 1][0] - dedup[i][0], dedup[i + 1][1] - dedup[i][1])
                for i in range(len(dedup) - 1)
            )
            if seg_len < 0.5:
                continue
            clone = dict(obj)
            clone["nodes"] = dedup
            clone["position"] = dedup[0][:3]
            fade = obj.get("startEndFade")
            if isinstance(fade, (list, tuple)) and len(fade) == 2:
                max_fade = round(0.4 * seg_len, 3)
                clone["startEndFade"] = [min(float(fade[0]), max_fade), min(float(fade[1]), max_fade)]
            if len(parts) > 1:
                seg_name = f"{base_name}_c{idx}"
                clone["name"] = seg_name
                clone["persistentId"] = stable_uuid(level_id, "DecalRoad", seg_name)
            kept.append(clone)
            exported += 1
            node_total += len(dedup)

    return kept, exported, node_total


def build_terrain_json(
    level_id: str,
    terrain_name: str,
    *,
    size: int,
    materials: Sequence[str],
) -> dict[str, Any]:
    """Build the ``<terrain>.terrain.json`` terrain descriptor.

    Args:
        level_id: Level identifier.
        terrain_name: Terrain object/file stem, e.g. ``"theTerrain"``.
        size: Vertices per side.
        materials: Material names, in layer-map index order.

    Returns:
        The descriptor contents.
    """
    base = f"/levels/{level_id}/{terrain_name}"
    cells = size * size
    return {
        "binaryFormat": _TERRAIN_BINARY_FORMAT,
        "datafile": f"{base}.ter",
        "heightMapItemSize": 2,
        "heightMapSize": cells,
        "heightmapImage": f"{base}.terrainheightmap.png",
        "layerMapItemSize": 1,
        "layerMapSize": cells,
        "materials": list(materials),
        "size": size,
        "version": 9,
    }


def write_json(path: Path, payload: Any) -> Path:
    """Write JSON with stable formatting.

    Args:
        path: Destination; parents are created.
        payload: JSON-serialisable content.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Geodata stages
# ---------------------------------------------------------------------------


def _level_geographic_bbox(
    config: ProjectConfig,
    margin_deg: float = 0.0,
) -> tuple[Any, tuple[float, float], float]:
    """Return the level's geographic bbox, terrain origin and extent.

    Args:
        config: Project configuration with a ``level`` block.
        margin_deg: Optional padding in degrees.

    Returns:
        ``(bbox, (origin_x, origin_y), extent_m)``.

    Raises:
        ValueError: If no level is configured.
    """
    from ivanovo2beam.gis.projection import BBox

    level = config.level
    if level is None:
        raise ValueError("config has no 'level' block; nothing to build")
    origin_x, origin_y = config.level_terrain_origin(level)
    extent = level.grid.extent_m
    corners_x = [origin_x, origin_x + extent]
    corners_y = [origin_y, origin_y + extent]
    lons, lats = config.projection.world_to_geo_array(
        [corners_x[0], corners_x[1], corners_x[0], corners_x[1]],
        [corners_y[0], corners_y[0], corners_y[1], corners_y[1]],
    )
    bbox = BBox(
        west=float(lons.min()) - margin_deg,
        south=float(lats.min()) - margin_deg,
        east=float(lons.max()) + margin_deg,
        north=float(lats.max()) + margin_deg,
    )
    return bbox, (origin_x, origin_y), extent


def _cached_overlapping_osm_files(
    cache_dir: Path,
    bbox: Any,
    read_cache_meta: Any,
) -> tuple[list[Path], float, float]:
    """Return cached ``.osm`` files whose sidecar bbox overlaps ``bbox``, plus span coverage."""
    if not cache_dir.is_dir():
        return [], 0.0, 0.0
    matched: list[Path] = []
    u_west, u_south, u_east, u_north = math.inf, math.inf, -math.inf, -math.inf
    for cp in sorted(cache_dir.glob("*.osm")):
        meta = read_cache_meta(cp)
        if not isinstance(meta, dict):
            continue
        mb = meta.get("bbox") or meta.get("request", {}).get("bbox")
        if not isinstance(mb, dict):
            continue
        mw = mb.get("west")
        ms = mb.get("south")
        me = mb.get("east")
        mn = mb.get("north")
        if None in (mw, ms, me, mn):
            continue
        if me >= bbox.west and mw <= bbox.east and mn >= bbox.south and ms <= bbox.north:
            matched.append(cp)
            u_west = min(u_west, float(mw))
            u_south = min(u_south, float(ms))
            u_east = max(u_east, float(me))
            u_north = max(u_north, float(mn))
    if not matched:
        return [], 0.0, 0.0
    bbox_w = max(1e-9, float(bbox.east - bbox.west))
    bbox_h = max(1e-9, float(bbox.north - bbox.south))
    lon_cov = max(0.0, min(float(bbox.east), u_east) - max(float(bbox.west), u_west)) / bbox_w
    lat_cov = max(0.0, min(float(bbox.north), u_north) - max(float(bbox.south), u_south)) / bbox_h
    return matched, lon_cov, lat_cov


def fetch_level_osm(
    config: ProjectConfig,
    bbox: Any,
    *,
    tile_km: float = 1.5,
    budget_s: float = 240.0,
    progress: Callable[[float, str], None] | None = None,
    force: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Fetch and merge OSM data for a level, tile by tile.

    Overpass cannot serve a full-feature extract for a 5 x 5 km city area in one
    request (it times out), but a 1.5 km tile returns in well under a second. The
    area is therefore requested as a grid of tiles and merged.

    A **time budget** is enforced. Overpass is a donated service that degrades
    under load, and its mirror failover uses exponential backoff of up to a
    minute per attempt; without a budget a run against a struggling mirror can
    hang for an hour. When the budget expires the build continues with the tiles
    that succeeded and reports the gap, which is far more useful than blocking.

    Args:
        config: Project configuration.
        bbox: Geographic bounding box to fetch.
        tile_km: Tile edge length in kilometres.
        budget_s: Wall-clock seconds to spend fetching before giving up on the
            remaining tiles. Cached tiles cost nothing and do not count.
        progress: Optional progress callback.
        force: Ignore the cache and re-download.

    Returns:
        ``(osm_data, stats)``.
    """
    from ivanovo2beam.gis.projection import BBox
    from ivanovo2beam.osm import cache_paths, fetch_overpass, parse_osm, read_cache_meta
    from ivanovo2beam.osm.pbf import parse_osm_pbf

    tiles = osm_bbox_tiles(bbox.west, bbox.south, bbox.east, bbox.north, tile_km=tile_km)
    cache_dir = config.cache_path("osm")
    extracts = []
    failures: list[str] = []
    skipped: list[str] = []
    started = time.perf_counter()
    timed_out = False

    # Prefer a local regional .osm.pbf extract when present (complete coverage,
    # zero Overpass rate-limiting or 502 timeouts).
    if not force and cache_dir.is_dir():
        pbf_files = sorted(cache_dir.glob("*.osm.pbf"))
        if pbf_files:
            pbf_path = pbf_files[0]
            if progress is not None:
                progress(0.05, f"loading OSM PBF {pbf_path.name}")
            osm_data = parse_osm_pbf(pbf_path, bbox=bbox)
            elapsed = round(time.perf_counter() - started, 1)
            return osm_data, {
                "source": str(pbf_path),
                "load_seconds": elapsed,
                "tiles_requested": 1,
                "tiles_succeeded": 1,
                "tiles_failed": 0,
                "tiles_skipped": 0,
                "budget_exhausted": False,
                "fetch_seconds": elapsed,
                "merge": {},
                "merge_summary": f"loaded {pbf_path.name} ({len(osm_data.nodes)} nodes, {len(osm_data.ways)} ways)",
            }

    # Reuse a cached multi-tile extract whose sidecar bboxes cover this level,
    # avoiding 240s Overpass hangs or loading unrelated regions' cache files.
    if not force:
        cached_overlap, lon_cov, lat_cov = _cached_overlapping_osm_files(cache_dir, bbox, read_cache_meta)
        if len(cached_overlap) >= 10 and lon_cov >= 0.5 and lat_cov >= 0.5:
            for i, cp in enumerate(cached_overlap):
                if progress is not None:
                    progress(0.05 + 0.25 * (i / len(cached_overlap)), f"cached OSM {i + 1}/{len(cached_overlap)}")
                with contextlib.suppress(Exception):
                    extracts.append(parse_osm(cp))
            if extracts:
                merged, report = merge_osm_data(extracts)
                return merged, {
                    "tiles_requested": len(cached_overlap),
                    "tiles_succeeded": len(extracts),
                    "tiles_failed": 0,
                    "tiles_skipped": 0,
                    "budget_exhausted": False,
                    "fetch_seconds": round(time.perf_counter() - started, 1),
                    "merge": report.as_dict(),
                    "merge_summary": f"loaded {len(extracts)} cached extracts",
                }

    for i, (west, south, east, north) in enumerate(tiles):
        if progress is not None:
            progress(0.05 + 0.25 * (i / max(1, len(tiles))), f"OSM tile {i + 1}/{len(tiles)}")
        if timed_out:
            skipped.append(f"tile {i + 1}")
            continue
        tile_bbox = BBox(west=west, south=south, east=east, north=north)
        try:
            path = fetch_overpass(tile_bbox, cache_dir, force=force)
            extracts.append(parse_osm(path))
        except Exception as exc:
            failures.append(f"tile {i + 1}/{len(tiles)} ({west:.4f},{south:.4f}): {exc}")
        if time.perf_counter() - started > budget_s and i + 1 < len(tiles):
            timed_out = True

    if len(extracts) < len(tiles) and cache_dir.is_dir():
        if not extracts:
            for west, south, east, north in tiles:
                tile_bbox = BBox(west=west, south=south, east=east, north=north)
                osm_path, _ = cache_paths(cache_dir, tile_bbox)
                if osm_path.is_file():
                    with contextlib.suppress(Exception):
                        extracts.append(parse_osm(osm_path))
        cached_overlap, _, _ = _cached_overlapping_osm_files(cache_dir, bbox, read_cache_meta)
        if len(cached_overlap) > len(extracts):
            fallback_extracts = []
            for cp in cached_overlap:
                with contextlib.suppress(Exception):
                    fallback_extracts.append(parse_osm(cp))
            if len(fallback_extracts) > len(extracts):
                extracts = fallback_extracts
    if not extracts:
        raise RuntimeError(
            "every OSM tile failed; the Overpass API may be rate limiting. "
            f"First failure: {failures[0] if failures else 'unknown'}"
        )

    merged, report = merge_osm_data(extracts)
    stats = {
        "tiles_requested": len(tiles),
        "tiles_succeeded": len(extracts),
        "tiles_failed": len(failures),
        "tiles_skipped": len(skipped),
        "budget_exhausted": timed_out,
        "fetch_seconds": round(time.perf_counter() - started, 1),
        "merge": report.as_dict(),
        "merge_summary": report.describe(),
    }
    return merged, stats


# ---------------------------------------------------------------------------
# Packaging
# ---------------------------------------------------------------------------


def package_level(build_dir: Path, level_id: str, output_zip: Path | None = None) -> Path:
    """Package a built level into a BeamNG mod zip.

    Includes ``levels/<id>/...`` (including ``dynamicAudioEmitters/``, ``buslines/``,
    ``vehicles/``, ``gameplay_missions/``, and ``facilities/``) and any
    level-scoped camelCase Lua extensions under ``lua/ge/extensions/rusng<PascalLevel>*.lua``.
    Entries are written in sorted order with a fixed timestamp so two builds of
    the same level produce byte-identical archives.
    """
    level_root = build_dir / "levels" / level_id
    if not level_root.is_dir():
        raise FileNotFoundError(f"no built level at {level_root}")
    target = output_zip or (build_dir / f"{level_id}.zip")
    target.parent.mkdir(parents=True, exist_ok=True)

    lua_ext_dir = build_dir / "lua" / "ge" / "extensions"
    expected_lua_names = set(_level_lua_extension_names(level_id))
    lua_files = (
        sorted(p for p in lua_ext_dir.iterdir() if p.is_file() and p.name in expected_lua_names)
        if lua_ext_dir.is_dir()
        else []
    )
    files = sorted(p for p in level_root.rglob("*") if p.is_file())
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            relative = path.relative_to(level_root).as_posix()
            info = zipfile.ZipInfo(filename=f"levels/{level_id}/{relative}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with archive.open(info, "w") as dst, path.open("rb") as src:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
        for path in lua_files:
            info = zipfile.ZipInfo(filename=f"lua/ge/extensions/{path.name}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with archive.open(info, "w") as dst, path.open("rb") as src:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
    return target


# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------


def build_level(
    config: ProjectConfig,
    *,
    progress: Callable[[float, str], None] | None = None,
    make_zip: bool = True,
    osm_tile_km: float = 1.5,
    osm_budget_s: float = 240.0,
    max_decal_node_spacing_m: float = 40.0,
    max_buildings: int | None = None,
    building_simplify_m: float = 1.0,
    asset_manifest: str | Path | None = None,
    force_download: bool = False,
) -> BuildResult:
    """Build a complete BeamNG level from open geodata.

    Args:
        config: Project configuration including a ``level`` block.
        progress: Optional ``progress(fraction, message)`` callback.
        make_zip: Whether to package the result as a mod zip.
        osm_tile_km: OSM fetch tile size in kilometres.
        osm_budget_s: Seconds to spend on OSM acquisition before continuing
            with whatever tiles succeeded.
        max_decal_node_spacing_m: Maximum DecalRoad node spacing. Larger values
            mean far fewer nodes; the default keeps roads glued to the terrain
            on the gentle gradients of the Russian plain.
        max_buildings: Optional cap on exported buildings, largest first.
            Useful for keeping a first look at a large level tractable.
        building_simplify_m: Footprint simplification tolerance in metres.
        force_download: Ignore caches and re-download geodata.

    Returns:
        A :class:`BuildResult` describing what was produced.

    Raises:
        ValueError: If the configuration has no level to build.
        RuntimeError: If a required data source is unavailable.
    """
    from ivanovo2beam.terrain.dem import DemReader, fetch_dem

    start = time.perf_counter()
    level = config.level
    if level is None:
        raise ValueError("config has no 'level' block; nothing to build")

    def report(fraction: float, message: str) -> None:
        if progress is not None:
            progress(fraction, message)

    durations: dict[str, float] = {}
    warnings: list[str] = []

    bbox, (origin_x, origin_y), extent = _level_geographic_bbox(config, margin_deg=0.004)
    report(0.01, f"level {level.id}: {extent / 1000:.2f} km terrain at {origin_x:.0f},{origin_y:.0f}")

    # -- persistent overrides ----------------------------------------------
    override_store: Any = None
    try:
        from ivanovo2beam.overrides import OverrideStore

        override_store = OverrideStore.load_for_level(
            config.root,
            level.id,
            projection=config.projection,
        )
    except Exception:
        override_store = None

    # -- DEM ---------------------------------------------------------------
    stage = time.perf_counter()
    report(0.02, "acquiring DEM")
    dem_path = fetch_dem(
        bbox,
        config.cache_path("dem"),
        source=config.terrain_source,
        resolution_m=config.terrain_resolution_m,
        force=force_download,
    )
    durations["dem"] = time.perf_counter() - stage

    # -- OSM ---------------------------------------------------------------
    stage = time.perf_counter()
    report(0.05, "acquiring OSM")
    osm_data, osm_stats = fetch_level_osm(
        config,
        bbox,
        tile_km=osm_tile_km,
        budget_s=osm_budget_s,
        progress=progress,
        force=force_download,
    )
    durations["osm"] = time.perf_counter() - stage
    if osm_stats["tiles_failed"]:
        warnings.append(
            f"{osm_stats['tiles_failed']} of {osm_stats['tiles_requested']} OSM tiles failed; "
            "the road network has gaps there"
        )
    if osm_stats.get("budget_exhausted"):
        warnings.append(
            f"OSM fetch hit its {osm_budget_s:.0f} s budget after "
            f"{osm_stats['tiles_succeeded']} tiles; {osm_stats['tiles_skipped']} tiles were "
            "skipped, so the road network is incomplete. Re-run to pick up the cached tiles "
            "and fetch more."
        )

    # -- roads -------------------------------------------------------------
    stage = time.perf_counter()
    report(0.30, "projecting and classifying roads")
    margin = ROAD_RENDER_MARGIN_M
    clip_bounds = (
        origin_x - margin,
        origin_y - margin,
        origin_x + extent + margin,
        origin_y + extent + margin,
    )
    roads = extract_roads(osm_data, config.projection, config.roads, clip_bounds=clip_bounds)
    if override_store is not None and getattr(override_store, "entries", ()):
        try:
            from ivanovo2beam.overrides import apply_road_overrides

            roads = apply_road_overrides(roads, override_store, config.projection)
        except Exception as exc:
            warnings.append(f"road overrides failed cleanly: {exc}")
    road_stats = road_network_stats(roads)
    durations["roads"] = time.perf_counter() - stage
    if not roads:
        warnings.append("no drivable roads were found in the OSM extract")

    # -- railways ----------------------------------------------------------
    stage = time.perf_counter()
    railways: list[Any] = []
    railway_stats: dict[str, Any] = {"enabled": config.railways_enabled}
    if config.railways_enabled:
        report(0.35, "extracting railways and tram lines")
        try:
            railways = extract_railways(osm_data, config.projection, clip_bounds=clip_bounds)
            railway_stats["railways"] = len(railways)
            railway_stats["length_km"] = round(sum(rw.length_m for rw in railways) / 1000.0, 2)
        except Exception as exc:
            warnings.append(f"railway extraction failed: {exc}")
    durations["railways"] = time.perf_counter() - stage

    # -- external asset manifest (optional) ---------------------------------
    raw_manifest_path = asset_manifest if asset_manifest is not None else config.asset_manifest
    resolved_manifest_path: Path | None = None
    asset_manifest_obj: Any = None
    suppressed_osm_ids: set[int] = set()
    suppression_geoms: list[Any] = []
    prop_rules: list[Any] = []
    if raw_manifest_path is not None:
        m_path = Path(raw_manifest_path)
        if not m_path.is_absolute():
            m_path = config.root / m_path
        resolved_manifest_path = m_path
        try:
            from ivanovo2beam.assets import load_asset_manifest

            asset_manifest_obj = load_asset_manifest(m_path)
        except ImportError:
            warnings.append("asset manifest configured but ivanovo2beam.assets module is unavailable")

    # -- building footprints -----------------------------------------------
    eff_max_buildings = max_buildings if max_buildings is not None else config.buildings_max_buildings
    priority_mode = getattr(config, "buildings_priority_mode", "corridor_aware")
    use_corridor_priority = priority_mode == "corridor_aware"
    stage = time.perf_counter()
    buildings: list[Any] = []
    raw_buildings_for_assets: list[Any] = []
    footprint_stats: dict[str, Any] = {}
    if config.buildings_enabled:
        report(0.38, "extracting building footprints")
        buildings, footprints = extract_buildings(
            osm_data,
            config.projection,
            clip_bounds=clip_bounds,
            simplify_tolerance_m=building_simplify_m,
            max_buildings=(None if use_corridor_priority else eff_max_buildings),
        )
        if override_store is not None and getattr(override_store, "entries", ()):
            try:
                from ivanovo2beam.overrides import apply_building_overrides

                buildings = apply_building_overrides(buildings, override_store, config.projection)
            except Exception as exc:
                warnings.append(f"building overrides failed cleanly: {exc}")
        raw_buildings_for_assets = list(buildings)
        footprint_stats = footprints.as_dict()
        footprint_stats["total_extracted"] = len(buildings)
        footprint_stats["priority_mode"] = priority_mode
        if osm_data is not None and getattr(osm_data, "ways", None) is not None:
            fuel_bld_ids = {
                int(w.id)
                for w in osm_data.ways
                if (w.tags.get("amenity") or "").strip().lower() == "fuel" and "building" in w.tags
            }
            if fuel_bld_ids:
                # Let _emit_azs_station render dedicated forecourt/canopy/pumps instead of a solid generic box.
                replaced_fuel = {
                    int(b.osm_id)
                    for b in buildings
                    if int(b.osm_id) in fuel_bld_ids and b.area_m2 <= 1600.0 and b.levels <= 2.5
                }
                if replaced_fuel:
                    suppressed_osm_ids.update(replaced_fuel)
                    buildings = [b for b in buildings if int(b.osm_id) not in replaced_fuel]
        if asset_manifest_obj is not None:
            try:
                from ivanovo2beam.assets import compute_suppression_plan

                plan = compute_suppression_plan(
                    asset_manifest_obj,
                    config.projection,
                    footprints=raw_buildings_for_assets,
                )
                suppressed_osm_ids.update(plan.osm_ids)
                suppression_geoms.extend(plan.polygons)
                prop_rules = list(plan.prop_rules)
                if suppressed_osm_ids or suppression_geoms:
                    try:
                        from ivanovo2beam.buildings.footprints import filter_suppressed_buildings

                        _filt_res = filter_suppressed_buildings(
                            buildings,
                            suppressed_osm_ids=suppressed_osm_ids,
                            suppression_geoms=suppression_geoms,
                        )
                        buildings = list(_filt_res[0]) if isinstance(_filt_res, tuple) else _filt_res
                    except ImportError:
                        if suppressed_osm_ids:
                            buildings = [b for b in buildings if int(b.osm_id) not in suppressed_osm_ids]
            except Exception as exc:
                warnings.append(f"asset suppression plan failed: {exc}")
        if use_corridor_priority and eff_max_buildings is not None and len(buildings) > eff_max_buildings:
            bld_bounds = (origin_x + 2.0, origin_y + 2.0, origin_x + extent - 2.0, origin_y + extent - 2.0)
            buildings = prioritize_buildings_corridor_aware(
                buildings,
                roads,
                max_buildings=eff_max_buildings,
                corridor_radius_m=float(getattr(config, "buildings_corridor_radius_m", 100.0)),
                bounds=bld_bounds,
            )
        footprint_stats["selected_buildings"] = len(buildings)
        if footprints.skipped_relations:
            warnings.append(
                f"{footprints.skipped_relations} multipolygon buildings were skipped; "
                "only closed ways are assembled into footprints"
            )
    durations["buildings_extract"] = time.perf_counter() - stage

    # -- vegetation extraction ---------------------------------------------
    stage = time.perf_counter()
    vegetation_areas: list[Any] = []
    veg_stats: dict[str, Any] = {"enabled": config.vegetation_enabled}
    if config.vegetation_enabled:
        report(0.40, "extracting vegetation and forest areas")
        try:
            vegetation_areas, v_stats = extract_vegetation(
                osm_data,
                config.projection,
                clip_bounds=clip_bounds,
            )
            veg_stats.update(v_stats.as_dict())
        except Exception as exc:
            warnings.append(f"vegetation extraction failed: {exc}")
    durations["vegetation_extract"] = time.perf_counter() - stage

    # -- water (DEM-backed) & terrain grading ------------------------------
    water_network = None
    water_stats: dict[str, Any] = {"enabled": config.water_enabled}
    bridge_roads = (
        [r for r in roads if r.bridge and len(r.points) >= 2] if config.bridges_enabled else []
    )
    with DemReader(dem_path) as dem:
        w_stage = time.perf_counter()
        if config.water_enabled:
            report(0.41, "extracting DEM-backed hydrology and water bodies")
            try:
                water_clip = (origin_x, origin_y, origin_x + extent, origin_y + extent)
                water_network = extract_water(
                    osm_data,
                    config.projection,
                    dem=dem,
                    clip_bounds=water_clip,
                )
                water_stats.update({
                    "rivers": len(water_network.rivers),
                    "river_length_km": round(water_network.total_river_length_m / 1000.0, 2),
                    "water_bodies": len(water_network.water_bodies),
                    "water_area_km2": round(water_network.total_water_area_m2 / 1e6, 3),
                })
            except Exception as exc:
                warnings.append(f"hydrology extraction failed: {exc}")
        durations["water"] = time.perf_counter() - w_stage

        stage = time.perf_counter()
        report(0.42, "building terrain corridors and grading terrain")
        corridors = roads_to_corridors(roads, config.roads)
        if config.railways_enabled and railways:
            def _dem_ground_sampler(x: float, y: float) -> float:
                lon, lat = config.projection.world_to_geo(x, y)
                return float(dem.sample(lon, lat))

            corridors.extend(
                railways_to_corridors(
                    railways,
                    ground_sampler=_dem_ground_sampler,
                )
            )

        landcover_polys: dict[str, list[Any]] = {}
        field_geoms = [v.to_polygon() for v in vegetation_areas if v.kind in {"scrub", "farmland"}]
        grass_geoms = [v.to_polygon() for v in vegetation_areas if v.kind == "meadow"]
        forest_geoms = [v.to_polygon() for v in vegetation_areas if v.kind == "forest"]
        farmland_rings: list[Any] = []
        industrial_rings: list[Any] = []
        residential_rings: list[Any] = []
        churchyard_rings: list[Any] = []
        clip_min_x, clip_min_y, clip_max_x, clip_max_y = clip_bounds
        if osm_data is not None and getattr(osm_data, "ways", None):
            for way in osm_data.ways:
                if not way.is_closed or len(way.nodes) < 4:
                    continue
                lu = way.tags.get("landuse", "")
                if not lu:
                    continue
                coords = osm_data.way_coords(way)
                if len(coords) < 3:
                    continue
                lons = np.asarray([c[0] for c in coords], dtype=np.float64)
                lats = np.asarray([c[1] for c in coords], dtype=np.float64)
                xs, ys = config.projection.geo_to_world_array(lons, lats)
                if (
                    float(xs.max()) < clip_min_x
                    or float(xs.min()) > clip_max_x
                    or float(ys.max()) < clip_min_y
                    or float(ys.min()) > clip_max_y
                ):
                    continue
                ring = np.column_stack((xs, ys))
                if not vegetation_areas and lu in ("farmland", "farmyard", "allotments", "orchard"):
                    farmland_rings.append(ring)
                elif not vegetation_areas and lu in ("meadow", "grass", "village_green", "greenfield", "recreation_ground"):
                    grass_geoms.append(ring)
                elif lu in ("industrial", "commercial", "retail", "construction"):
                    industrial_rings.append(ring)
                elif lu == "residential":
                    residential_rings.append(ring)
                elif lu == "religious":
                    churchyard_rings.append(ring)

        # Paint Grass before Field and ForestFloor so residential/meadow layers
        # never overwrite cropland or forest litter.
        if grass_geoms or residential_rings:
            landcover_polys["Grass"] = grass_geoms + residential_rings
        if field_geoms or farmland_rings:
            landcover_polys["Field"] = field_geoms + farmland_rings
        if forest_geoms:
            landcover_polys["ForestFloor"] = forest_geoms
        if churchyard_rings:
            landcover_polys["Churchyard"] = churchyard_rings

        # Only paint Concrete under industrial/commercial zones and large multi-story
        # footprints; private houses, dachas and sheds sit naturally on grass/garden soil
        # with their foundation skirts embedded into the terrain.
        large_building_rings = [
            b.ring
            for b in buildings
            if getattr(b, "archetype", "") in {"industrial", "commercial", "apartment"}
        ]
        if industrial_rings or large_building_rings:
            landcover_polys["Concrete"] = industrial_rings + large_building_rings

        forest_polys = forest_geoms if forest_geoms else None
        urban_polys = (residential_rings + industrial_rings + large_building_rings) or None
        terrain_optional_kwargs = _filter_optional_kwargs(
            build_terrain,
            {
                "urban_polygons": urban_polys,
                "building_footprints": buildings or None,
                "verge_policy": config.roads.verge_policy,
            },
        )
        build = build_terrain(
            dem,
            config.projection,
            origin_x=origin_x,
            origin_y=origin_y,
            grid_size=level.grid.grid_size,
            cell_size_m=level.grid.square_size_m,
            corridors=corridors,
            material_order=DEFAULT_MATERIAL_ORDER,
            ground_margin_m=level.ground_margin_m,
            max_height_m=level.max_height_m,
            max_grade=config.roads.max_grade,
            water_network=water_network,
            forest_polygons=forest_polys,
            landcover_polygons=landcover_polys or None,
            bridge_roads=bridge_roads or None,
            road_settings=config.roads,
            progress=lambda f, m: report(0.42 + 0.30 * f, m),
            **terrain_optional_kwargs,
        )
    durations["terrain"] = time.perf_counter() - stage
    if build.graded_cells == 0 and roads:
        warnings.append("no road corridors were graded into the terrain")

    # -- scene -------------------------------------------------------------
    stage = time.perf_counter()
    report(0.74, "assembling the level scene")
    tree = SceneTree(level_id=level.id)
    level_dir = config.build_path("levels", level.id)
    if level_dir.exists():
        shutil.rmtree(level_dir)
    ground_z = float(np.median(build.elevations))
    terrain_placement = TerrainPlacement(
        name="theTerrain",
        origin_x=origin_x,
        origin_y=origin_y,
        base_z=build.base_z,
        max_height=build.max_height,
        square_size=level.grid.square_size_m,
        grid_size=build.grid_size,
        terrain_file=f"/levels/{level.id}/theTerrain.ter",
        base_tex_size=512,
        material_texture_set=f"{level.id}TerrainMaterialTextureSet",
    )
    tree.add_group(("level_objects", "terrain"))
    tree.add_object(("level_objects", "terrain"), terrain_placement.to_object(level.id))

    build_sun_and_sky(
        tree,
        ("level_objects", "sky_and_sun"),
        latitude=level.center_lat,
        longitude=level.center_lon,
        elevation_m=ground_z,
        time_of_day=level.time_of_day,
        axis_tilt=level.axis_tilt,
        visible_distance_m=min(float(max(4000.0, extent * 2.5)), 12000.0),
        weather_preset=config.weather_preset,
        season=config.season,
        cfg=config,
    )

    explicit_barriers: Any = None
    if config.buildings_enabled and buildings and getattr(config, "buildings_generate_fences", True):
        try:
            from ivanovo2beam.buildings.fences import extract_osm_barriers

            explicit_barriers = extract_osm_barriers(
                osm_data,
                config.projection,
                clip_bounds=clip_bounds,
                roads=roads,
            )
        except ImportError:
            explicit_barriers = None
        except Exception as exc:
            warnings.append(f"barrier extraction failed: {exc}")
            explicit_barriers = None

    def _ir_elevation_sampler(xy: np.ndarray) -> np.ndarray:
        return sample_points_z(xy, build)

    network_ir = None
    if roads and osm_data is not None and getattr(osm_data, "ways", None) is not None:
        report(0.745, "building semantic Russian road network IR")
        try:
            network_ir = build_road_network_ir(
                osm_data,
                config.projection,
                settings=config.roads,
                roads=roads,
                railways=railways,
                elevation_sampler=_ir_elevation_sampler,
                clip_bounds=clip_bounds,
                buildings=buildings,
                fences=explicit_barriers,
            )
        except Exception as exc:
            warnings.append(f"RoadNetworkIR synthesis fell back to legacy mode: {exc}")
            network_ir = None

    # -- hybrid collision ribbons (coarse terrain >= 2 m) ------------------
    road_collider_stats: dict[str, Any] = {"enabled": False}
    if config.roads.verge_policy == "hybrid_ribbon" and level.grid.square_size_m >= 2.0 and corridors:
        report(0.742, "exporting hybrid road collision ribbons")
        try:
            ribbon_chunk_m = 3000.0 if extent >= 16000.0 else 1000.0
            ribbon_objs, ribbon_stats = export_road_collision_ribbons(
                corridors,
                build,
                level.id,
                level_dir,
                chunk_size_m=ribbon_chunk_m,
            )
            for obj in ribbon_objs:
                tree.add_object(("level_objects", "road_colliders"), obj)
            road_collider_stats = {"enabled": True, **ribbon_stats}
        except Exception as exc:
            warnings.append(f"hybrid road collision ribbons failed cleanly: {exc}")

    bridge_profiles = dict(getattr(build, "bridge_profiles", {}) or {})
    ground_roads = [r for r in roads if not (r.bridge and r.osm_id in bridge_profiles)]
    export_stats = add_network_to_scene(
        tree,
        ground_roads,
        build,
        group_path=("level_objects", "road_network"),
        max_node_spacing_m=max_decal_node_spacing_m,
        osm_data=osm_data,
        projection=config.projection,
        include_props=False,
        network_ir=network_ir,
        include_wear=bool(getattr(config.roads, "include_wear_overlays", True)),
    )
    if bridge_profiles:
        # Snap bridge portals to the final quantized TerrainBlock elevation so
        # no +/-0.2..0.5 m abutment step remains against ground approach DecalRoads.
        for bid, (b_pts, deck_z) in list(bridge_profiles.items()):
            if len(b_pts) >= 2:
                tz = sample_points_z(np.asarray([b_pts[0, :2], b_pts[-1, :2]], dtype=np.float64), build)
                bridge_profiles[bid] = (
                    b_pts,
                    snap_bridge_profile_portals(b_pts, deck_z, float(tz[0]), float(tz[1])),
                )
        portal_pts: list[tuple[float, float]] = []
        for b_pts, _ in bridge_profiles.values():
            if len(b_pts) >= 2:
                portal_pts.append((float(b_pts[0, 0]), float(b_pts[0, 1])))
                portal_pts.append((float(b_pts[-1, 0]), float(b_pts[-1, 1])))
        if portal_pts:
            for existing_obj in tree.objects.get(("level_objects", "road_network"), []):
                if existing_obj.get("class") != "DecalRoad":
                    continue
                e_nodes = existing_obj.get("nodes") or []
                fade = existing_obj.get("startEndFade")
                if len(e_nodes) >= 2 and isinstance(fade, list) and len(fade) == 2:
                    sx, sy = float(e_nodes[0][0]), float(e_nodes[0][1])
                    ex, ey = float(e_nodes[-1][0]), float(e_nodes[-1][1])
                    if any(math.hypot(sx - px, sy - py) <= 1.5 for px, py in portal_pts):
                        fade[0] = 0.0
                    if any(math.hypot(ex - px, ey - py) <= 1.5 for px, py in portal_pts):
                        fade[1] = 0.0

        for r in roads:
            if not (r.bridge and r.osm_id in bridge_profiles):
                continue
            b_pts, deck_z = bridge_profiles[r.osm_id]
            r_solved = replace(r, points=b_pts)
            b_objs = road_to_decal_objects(
                r_solved,
                level.id,
                ground_z=deck_z,
                terrain_build=None,
                max_node_spacing_m=max_decal_node_spacing_m,
                parent="road_network",
                start_end_fade=(0.0, 0.0),
            )
            for obj in b_objs:
                tree.add_object(("level_objects", "road_network"), obj)
                export_stats["exported"] += 1
                export_stats["nodes"] += len(obj["nodes"])  # type: ignore[arg-type]
            ir_segs = network_ir.segments_by_osm_way.get(r.osm_id, ()) if network_ir is not None else ()
            if ir_segs or _should_generate_markings(r_solved):
                for seg_idx, obj in enumerate(b_objs):
                    obj_nodes = np.asarray(obj["nodes"], dtype=np.float64)[:, :3]
                    base_k = f"way{r.osm_id}_{seg_idx}" if len(b_objs) > 1 else f"way{r.osm_id}"
                    if ir_segs:
                        matches = match_segment_irs_for_piece(obj_nodes, ir_segs)
                        multi_ir = len(matches) > 1
                        markings = []
                        for m_idx, (seg_ir, piece_pts, s_win) in enumerate(matches):
                            sub_k = f"{base_k}_s{m_idx}" if multi_ir else base_k
                            markings.extend(
                                generate_lane_markings(
                                    r_solved,
                                    level.id,
                                    piece_pts,
                                    is_start_junction=(seg_idx == 0),
                                    is_end_junction=(seg_idx == len(b_objs) - 1),
                                    clip_distance_m=1.25,
                                    parent_key=sub_k,
                                    parent="road_network",
                                    segment_ir=seg_ir,
                                    s_window_m=s_win,
                                    include_arrows=False,
                                    include_bus_symbols=False,
                                )
                            )
                    else:
                        markings = generate_lane_markings(
                            r_solved,
                            level.id,
                            obj_nodes,
                            is_start_junction=(seg_idx == 0),
                            is_end_junction=(seg_idx == len(b_objs) - 1),
                            clip_distance_m=1.25,
                            parent_key=base_k,
                            parent="road_network",
                        )
                    for mark_obj in markings:
                        tree.add_object(("level_objects", "road_network"), mark_obj)
                        export_stats["exported"] += 1
                        export_stats["nodes"] += len(mark_obj["nodes"])  # type: ignore[arg-type]

    # Clip ground-projected DecalRoads strictly inside the TerrainBlock so
    # margin roads used for grading/cuts never trigger BeamNG 2048m/inf errors.
    road_objs = tree.objects.get(("level_objects", "road_network"))
    if road_objs:
        clipped_objs, clipped_count, clipped_nodes = _clip_ground_decal_roads_to_bounds(
            road_objs,
            level.id,
            (origin_x + 0.5, origin_y + 0.5, origin_x + extent - 0.5, origin_y + extent - 0.5),
        )
        tree.objects[("level_objects", "road_network")] = clipped_objs
        export_stats["exported"] = clipped_count
        export_stats["nodes"] = clipped_nodes

    # -- roadside props (signs, poles, bus stops, guardrails) --------------
    report(0.75, "placing roadside props and guardrails")
    will_run_urban_dressing = bool(network_ir is not None or (config.buildings_enabled and buildings))
    pooled_lights: list[list[float | int]] = []
    prop_kwargs = _filter_optional_kwargs(
        add_roadside_props_to_scene,
        {
            "level_dir": level_dir,
            "osm_data": osm_data,
            "projection": config.projection,
            "carriageway_index": build_carriageway_index(roads),
            "network_ir": network_ir,
            "reservation_index": (network_ir.urban.reservation_index if network_ir is not None else None),
            "emit_bus_shelters": not will_run_urban_dressing,
            "config": config,
            "pooled_lights_out": pooled_lights if config.night_lighting_enabled else None,
        },
    )
    road_prop_stats = add_roadside_props_to_scene(
        tree,
        roads,
        build,
        **prop_kwargs,
    )
    export_stats.update(road_prop_stats)

    # -- P6 intersection signals & P7 urban interface ----------------------
    road_semantics_stats: dict[str, Any] = {"enabled": network_ir is not None}
    signal_report = None
    intersection_models: list[Any] = []
    if network_ir is not None:
        report(0.755, "synthesizing junction topology, signals, and urban interface")
        try:
            intersection_models = build_intersection_models(network_ir)
            has_signalized = any(m.signalized for m in intersection_models)
            if has_signalized:
                signal_report = place_traffic_signals(
                    network_ir,
                    intersection_models,
                    level_dir=level_dir,
                    level_id=level.id,
                    parent_group="road_props",
                    elevation_sampler=lambda x, y: float(sample_points_z(np.array([[x, y]], dtype=np.float64), build)[0]),
                )
                for sig_obj in signal_report.tsstatic_objects:
                    tree.add_object(("level_objects", "road_props"), sig_obj)
                if signal_report.controllers:
                    export_beamng_traffic_signals(
                        signal_report.controllers,
                        signal_report.placed_signals,
                        intersection_models,
                        level_dir,
                        level_id=level.id,
                    )
            export_urban_interface(
                network_ir,
                level_dir / "urban_interface.json",
                intersection_models=intersection_models,
                signal_report=signal_report,
            )
            road_semantics_stats.update(
                {
                    "segments": len(network_ir.segments),
                    "junctions": len(network_ir.junctions),
                    "signalized_junctions": sum(1 for m in intersection_models if m.signalized),
                    "placed_signals": len(signal_report.placed_signals) if signal_report is not None else 0,
                    "controllers": len(signal_report.controllers) if signal_report is not None else 0,
                    "crosswalks": len(network_ir.crosswalks),
                    "bus_stops": len(network_ir.bus_stops),
                    "level_crossings": len(network_ir.level_crossings),
                    "settlements": len(network_ir.settlements),
                    "turn_restrictions": len(network_ir.turn_restrictions),
                }
            )
        except Exception as exc:
            warnings.append(f"junction/signal export failed cleanly: {exc}")

    # -- water scene objects -----------------------------------------------
    if water_network is not None:
        report(0.76, "exporting water scene objects")
        water_objects_count = export_water_to_scene(
            tree,
            water_network,
            clip_bounds=(origin_x, origin_y, origin_x + extent, origin_y + extent),
            season=config.season,
        )
        water_stats["scene_objects"] = water_objects_count

    # -- bridges 3D meshes -------------------------------------------------
    bridge_stats: dict[str, Any] = {"enabled": config.bridges_enabled}
    bridges_dir = level_dir / "art" / "shapes" / "bridges"
    if bridges_dir.exists():
        shutil.rmtree(bridges_dir)
    if config.bridges_enabled and bridge_roads:
        report(0.78, f"generating {len(bridge_roads)} 3D bridge structures")
        bridges_dir.mkdir(parents=True, exist_ok=True)
        exported_bridges = 0
        total_bridge_len = 0.0

        def _bridge_ground_sampler(x: float, y: float) -> float:
            return float(sample_points_z(np.array([[x, y]], dtype=np.float64), build)[0])

        suppressed_sides = detect_twin_bridge_suppressed_sides(bridge_roads)

        for r in bridge_roads:
            try:
                if r.osm_id in bridge_profiles:
                    b_pts, deck_z = bridge_profiles[r.osm_id]
                    r_solved = replace(r, points=b_pts)
                else:
                    gz = sample_surface_z(r, build)
                    deck_z = compute_bridge_deck_profile(r, ground_z=gz, water_network=water_network)
                    r_solved = r
                sup_l, sup_r = suppressed_sides.get(r.osm_id, (False, False))
                objs = export_bridge_bundle(
                    r_solved,
                    deck_z,
                    level.id,
                    bridges_dir,
                    ground_sampler=_bridge_ground_sampler,
                    parent="bridges",
                    suppress_left_parapet=sup_l,
                    suppress_right_parapet=sup_r,
                )
                for obj in objs:
                    tree.add_object(("level_objects", "bridges"), obj)
                exported_bridges += 1
                total_bridge_len += r.length_m
            except Exception as exc:
                warnings.append(f"bridge way {r.osm_id} export failed: {exc}")
        if exported_bridges > 0:
            emit_bridges_materials(level_dir, level.id)
        elif bridges_dir.exists():
            shutil.rmtree(bridges_dir)
        bridge_stats["bridges"] = exported_bridges
        bridge_stats["total_length_m"] = round(total_bridge_len, 1)
    durations["bridges"] = time.perf_counter() - stage

    # -- railways 3D meshes ------------------------------------------------
    stage = time.perf_counter()
    railways_dir = level_dir / "art" / "shapes" / "railways"
    if railways_dir.exists():
        shutil.rmtree(railways_dir)
    if config.railways_enabled and railways:
        report(0.80, f"generating {len(railways)} 1520mm railway tracks")
        try:
            def _rail_ground_sampler(x: float, y: float) -> float:
                return float(sample_points_z(np.array([[x, y]], dtype=np.float64), build)[0])

            eff_railways_chunk_m = float(getattr(config, "railways_chunk_size_m", 800.0))
            if extent >= 16000.0 and eff_railways_chunk_m < 2500.0:
                eff_railways_chunk_m = 2500.0
            rw_objects, rw_export = export_railways(
                railways,
                level.id,
                level_dir,
                roads=roads,
                ground_sampler=_rail_ground_sampler,
                build=build,
                osm_data=osm_data,
                projection=config.projection,
                water_network=water_network,
                clip_bounds=clip_bounds,
                chunk_size_m=eff_railways_chunk_m,
                batch_chunks=True,
                parent="railways",
            )
            for obj in rw_objects:
                tree.add_object(("level_objects", "railways"), obj)
            if rw_export.get("exported", 0) == 0 and railways_dir.exists():
                shutil.rmtree(railways_dir)
            railway_stats.update(rw_export)
        except Exception as exc:
            warnings.append(f"railway export failed: {exc}")
    durations["railways_export"] = time.perf_counter() - stage

    # -- buildings ---------------------------------------------------------
    stage = time.perf_counter()
    local_overrides = _load_local_overrides(config, level.id)
    if override_store is not None and getattr(override_store, "entries", ()):
        try:
            store_legacy = override_store.to_legacy_local_overrides()
            if local_overrides is None:
                local_overrides = store_legacy
            else:
                merged_overrides = dict(local_overrides)
                for k, v in store_legacy.items():
                    if isinstance(v, list) and isinstance(merged_overrides.get(k), list):
                        merged_overrides[k] = merged_overrides[k] + v
                    elif isinstance(v, dict) and isinstance(merged_overrides.get(k), dict):
                        merged_overrides[k] = {**merged_overrides[k], **v}
                    else:
                        merged_overrides[k] = v
                local_overrides = merged_overrides
        except Exception as exc:
            warnings.append(f"override store legacy conversion failed: {exc}")

    # Pre-building AZS fuel station extraction & canopy/roof suppression.
    fuel_sites: list[Any] = []
    exclusion_polygons: list[Any] = []
    if config.enable_fuel_facilities:
        try:
            fuel_sites = extract_fuel_station_sites(
                osm_data,
                config.projection,
                roads=roads,
                terrain_bounds=(origin_x, origin_y, origin_x + extent, origin_y + extent),
                extra_stations=(local_overrides.get("extra_fuel_stations") if local_overrides else ()) or (),
            )
            if fuel_sites and buildings:
                buildings, azs_suppressed = filter_suppressed_azs_buildings(buildings, fuel_sites)
                if azs_suppressed:
                    suppressed_osm_ids.update(azs_suppressed)
            for site in fuel_sites:
                f_poly = getattr(site, "footprint_poly", None)
                if f_poly is not None:
                    exclusion_polygons.append(f_poly)
        except Exception as exc:
            warnings.append(f"AZS pre-building suppression failed cleanly: {exc}")

    exported_private_yards: list[Any] = []
    building_stats: dict[str, Any] = {"enabled": config.buildings_enabled, "priority_mode": priority_mode}
    if config.buildings_enabled and buildings:
        report(0.82, f"generating {len(buildings)} buildings")
        bld_bounds = (origin_x + 2.0, origin_y + 2.0, origin_x + extent - 2.0, origin_y + extent - 2.0)
        eff_buildings_chunk_m = float(getattr(config, "buildings_chunk_size_m", 500.0))
        if extent >= 16000.0 and eff_buildings_chunk_m < 1500.0:
            eff_buildings_chunk_m = 1500.0
        optional_export_kwargs = _filter_optional_kwargs(
            export_buildings,
            {
                "suppressed_osm_ids": suppressed_osm_ids or None,
                "suppression_geoms": suppression_geoms or None,
                "roads": roads,
                "explicit_barriers": explicit_barriers,
                "generate_fences": getattr(config, "buildings_generate_fences", True),
                "living_windows": getattr(config, "buildings_living_windows", "off"),
                "chunk_size_m": eff_buildings_chunk_m,
                "lod_thresholds": tuple(getattr(config, "buildings_lod_thresholds", (600, 200, 14))),
                "nulldetail_px": int(getattr(config, "buildings_nulldetail_px", 6)),
                "priority_selection": use_corridor_priority,
                "generate_textures": True,
                "local_overrides": local_overrides,
                "split_phase_per_chunk": extent < 16000.0,
            },
        )
        building_objects, building_export = export_buildings(
            buildings,
            build,
            level_id=level.id,
            level_dir=level_dir,
            max_instances=eff_max_buildings,
            batch_chunks=True,
            terrain_bounds=bld_bounds,
            **optional_export_kwargs,
        )
        for obj in building_objects:
            tree.add_object(("level_objects", "buildings"), obj)
        exported_private_yards = list(getattr(building_export, "private_yards", ()) or ())
        building_stats.update(building_export.as_dict())
        if building_export.placements_skipped:
            warnings.append(
                f"{building_export.placements_skipped} buildings could not be placed"
            )
    elif config.buildings_enabled:
        stale_shapes = level_dir / "art" / "shapes" / "buildings"
        if stale_shapes.exists():
            shutil.rmtree(stale_shapes)
        warnings.append("buildings are enabled but the OSM extract contained no footprints")
    else:
        stale_shapes = level_dir / "art" / "shapes" / "buildings"
        if stale_shapes.exists():
            shutil.rmtree(stale_shapes)
    durations["buildings"] = time.perf_counter() - stage

    # -- urban dressing & highway delineators ------------------------------
    stage = time.perf_counter()
    urban_dressing_stats: dict[str, Any] = {"enabled": False}
    urban_hardscape_geoms: list[Any] = []
    urban_shapes_dir = level_dir / "art" / "shapes" / "urban"
    if network_ir is not None or (config.buildings_enabled and buildings):
        report(0.835, "generating urban curbs, sidewalks, courtyards, and highway delineators")
        urban_bounds = (origin_x + 2.0, origin_y + 2.0, origin_x + extent - 2.0, origin_y + extent - 2.0)
        try:
            water_items_for_urban = []
            if water_network is not None:
                water_items_for_urban.extend(water_network.rivers)
                water_items_for_urban.extend(water_network.water_bodies)
            urban_optional_kwargs = _filter_optional_kwargs(
                export_urban_dressing,
                {
                    "osm_data": osm_data,
                    "projection": config.projection,
                    "private_yards": exported_private_yards,
                    "local_overrides": local_overrides,
                    "water": water_items_for_urban or None,
                    "railways": railways or None,
                    "emit_fuel_facilities": bool(getattr(config, "enable_fuel_facilities", True)),
                    "mod_root": config.build_dir,
                },
            )
            urban_objects, u_exp = export_urban_dressing(
                network_ir,
                buildings=buildings,
                roads=roads,
                terrain_build=build,
                level_id=level.id,
                level_dir=level_dir,
                terrain_bounds=urban_bounds,
                parent="urban_dressing",
                **urban_optional_kwargs,
            )
            for obj in urban_objects:
                tree.add_object(("level_objects", "urban_dressing"), obj)
            fuel_nodes = list(getattr(u_exp, "fuel_scene_nodes", ()) or ())
            if fuel_nodes:
                tree.add_group(("fuel_stations",))
                for f_node in fuel_nodes:
                    tree.add_object(("fuel_stations",), f_node)
            night_light_nodes = list(getattr(u_exp, "night_light_objects", ()) or ())
            if night_light_nodes:
                for l_node in night_light_nodes:
                    tree.add_object(("level_objects", "night_lights"), l_node)
            urban_dressing_stats = {"enabled": True, **u_exp.as_dict(), "objects": len(urban_objects)}
            concrete_polys = tuple(getattr(u_exp, "hardscape_concrete_polys", ()) or ())
            asphalt_polys = tuple(getattr(u_exp, "hardscape_asphalt_polys", ()) or ())
            if concrete_polys or asphalt_polys:
                urban_hardscape_geoms.extend(concrete_polys)
                urban_hardscape_geoms.extend(asphalt_polys)
                mat_idx = {key: idx for idx, key in enumerate(build.materials)}
                stamped_cells = stamp_urban_hardscape_layers(
                    build.layers,
                    mat_idx,
                    origin_x=build.origin_x,
                    origin_y=build.origin_y,
                    cell_size_m=build.cell_size_m,
                    concrete_polygons=concrete_polys,
                    asphalt_polygons=asphalt_polys,
                )
                urban_dressing_stats["hardscape_stamped_cells"] = stamped_cells
        except Exception as exc:
            warnings.append(f"urban dressing export failed cleanly: {exc}")
            urban_dressing_stats = {"enabled": False, "error": str(exc)}
    elif urban_shapes_dir.exists():
        shutil.rmtree(urban_shapes_dir)
    durations["urban_dressing"] = time.perf_counter() - stage

    # -- external geo-pinned assets (optional) -----------------------------
    stage = time.perf_counter()
    asset_export_stats_obj: Any = None
    external_asset_stats: dict[str, Any] = {
        "enabled": asset_manifest_obj is not None,
        "manifest": str(resolved_manifest_path) if resolved_manifest_path is not None else None,
    }
    if asset_manifest_obj is not None:
        report(0.84, "exporting geo-pinned external assets")
        try:
            from ivanovo2beam.assets import export_external_assets

            road_prop_placements = _collect_road_prop_placements(
                tree,
                roads=roads,
                network_ir=network_ir,
                signal_report=signal_report,
                fuel_sites=fuel_sites,
                osm_data=osm_data,
                projection=config.projection,
            )
            ext_objects, asset_export_stats_obj = export_external_assets(
                asset_manifest_obj,
                build,
                level_id=level.id,
                level_dir=level_dir,
                projection=config.projection,
                footprints=raw_buildings_for_assets,
                osm_data=osm_data,
                roads=roads,
                road_prop_placements=road_prop_placements,
                cache_dir=config.cache_dir,
            )
            for obj in ext_objects:
                tree.add_object(("level_objects", "external_assets"), obj)
            replaced_slots = list(getattr(asset_export_stats_obj, "replaced_road_prop_slots", ()) or ())
            if replaced_slots:
                suppressed_props = _suppress_replaced_road_props(tree, replaced_slots)
                external_asset_stats["suppressed_procedural_props"] = suppressed_props
            if hasattr(asset_export_stats_obj, "as_dict"):
                external_asset_stats.update(asset_export_stats_obj.as_dict())
            else:
                external_asset_stats["placed"] = len(ext_objects)
        except Exception as exc:
            warnings.append(f"external asset export failed: {exc}")
    durations["external_assets"] = time.perf_counter() - stage

    # -- vegetation export -------------------------------------------------
    stage = time.perf_counter()
    veg_export_stats: dict[str, Any] = dict(veg_stats)
    if config.vegetation_enabled and (
        vegetation_areas
        or getattr(vegetation_areas, "tree_points", None)
        or getattr(vegetation_areas, "tree_rows", None)
    ):
        report(0.85, f"generating forest and vegetation across {len(vegetation_areas)} areas")
        water_items = []
        if water_network:
            water_items.extend(water_network.rivers)
            water_items.extend(water_network.water_bodies)
        try:
            # Collect courtyard playground/pitch/parking exclusion polygons from OSM.
            if osm_data is not None and getattr(osm_data, "ways", None):
                from shapely.geometry import Polygon as _ShapelyPolygon

                for way in osm_data.ways:
                    if not way.is_closed or len(way.nodes) < 4:
                        continue
                    amenity = (way.tags.get("amenity") or "").strip().lower()
                    leisure = (way.tags.get("leisure") or "").strip().lower()
                    if amenity == "parking" or leisure in {"playground", "pitch"}:
                        coords = osm_data.way_coords(way)
                        if len(coords) >= 3:
                            lons = np.asarray([c[0] for c in coords], dtype=np.float64)
                            lats = np.asarray([c[1] for c in coords], dtype=np.float64)
                            xs, ys = config.projection.geo_to_world_array(lons, lats)
                            if (
                                float(xs.max()) >= origin_x
                                and float(xs.min()) <= origin_x + extent
                                and float(ys.max()) >= origin_y
                                and float(ys.min()) <= origin_y + extent
                            ):
                                poly = _ShapelyPolygon(np.column_stack((xs, ys)))
                                if poly.is_valid and not poly.is_empty and poly.area >= 4.0:
                                    exclusion_polygons.append(poly)

            veg_optional_kwargs = _filter_optional_kwargs(
                export_vegetation,
                {
                    "tree_points": getattr(vegetation_areas, "tree_points", None),
                    "tree_rows": getattr(vegetation_areas, "tree_rows", None),
                    "crosswalks": getattr(vegetation_areas, "crosswalks", None),
                    "rivers": (water_network.rivers if water_network else None),
                    "waterbodies": (water_network.water_bodies if water_network else None),
                    "urban_hardscape_geoms": (urban_hardscape_geoms or None),
                    "exclusion_polygons": (exclusion_polygons or None),
                    "season": config.season,
                },
            )
            veg_objects, v_exp = export_vegetation(
                vegetation_areas,
                build,
                level_id=level.id,
                level_dir=level_dir,
                roads=roads,
                buildings=buildings,
                water=water_items,
                railways=railways,
                max_trees=config.vegetation_max_trees,
                **veg_optional_kwargs,
            )
            for obj in veg_objects:
                tree.add_object(("level_objects", "vegetation"), obj)
            veg_export_stats.update(v_exp.as_dict())
        except Exception as exc:
            warnings.append(f"vegetation export failed: {exc}")
    durations["vegetation"] = time.perf_counter() - stage

    # -- spawn points ------------------------------------------------------
    if level.id in {"ivanovo_shuya", "ivanovo_shuya_v2"}:
        spawn_presets = [
            {"key": "player_spawn", "name": "spawn_default", "title": "24К-260: Ivanovo to Shuya (Кохомское шоссе / Выезд на Шую)", "geo": (41.0370, 56.9530)},
            {"key": "spawn_kokhma_se", "name": "spawn_kokhma_se", "title": "24К-260: Kokhma SE / Uvod River Crossing (Мост через Уводь)", "geo": (41.10000, 56.92700)},
            {"key": "spawn_kitovo", "name": "spawn_kitovo", "title": "Kitovo Straightaway (Центральная улица)", "geo": (41.3000, 56.8650)},
            {"key": "spawn_shuya", "name": "spawn_shuya", "title": "Shuya (1-я улица Фрунзе)", "geo": (41.3500, 56.8500)},
            {"key": "spawn_forest", "name": "spawn_forest", "title": "24К-260: Forest Highway Section (Лесной участок трассы)", "geo": (41.1700, 56.9150)},
            {"key": "spawn_ivanovo", "name": "spawn_ivanovo", "title": "Ivanovo City Centre (Площадь Пушкина)", "geo": (40.97393, 56.99987)},
        ]
    elif level.id == "ivanovo_mvp":
        spawn_presets = [
            {"key": "player_spawn", "name": "spawn_default", "title": "City Centre (Площадь Революции)", "geo": (40.97393, 56.99987)},
            {"key": "spawn_pushkin", "name": "spawn_pushkin", "title": "Pushkin Square & Uvod (Площадь Пушкина)", "geo": (40.9740, 56.9935)},
            {"key": "spawn_bim", "name": "spawn_bim", "title": "BIM Textile Factory (БИМ / Река Уводь)", "geo": (40.9765, 57.0035)},
            {"key": "spawn_sheremetev", "name": "spawn_sheremetev", "title": "Sheremetevsky Prospekt (Шереметевский проспект)", "geo": (40.9850, 57.0050)},
            {"key": "spawn_embankment", "name": "spawn_embankment", "title": "Uvod Embankment (Набережная Уводи / Серебряный Город)", "geo": (40.9690, 57.0010)},
        ]
    else:
        spawn_lon = level.spawn_lon if level.spawn_lon is not None else level.center_lon
        spawn_lat = level.spawn_lat if level.spawn_lat is not None else level.center_lat
        spawn_presets = [
            {"key": "player_spawn", "name": "spawn_default", "title": level.title, "geo": (spawn_lon, spawn_lat)},
        ]

    spawn_points_info: list[dict[str, Any]] = []
    stats_spawn_anchor = [0.0, 0.0]
    default_spawn: tuple[float, float, float, float, float] | None = None
    for sp in spawn_presets:
        lon, lat = sp["geo"]
        anchor_x, anchor_y = config.projection.geo_to_world(lon, lat)
        spawn = _choose_spawn(roads, build, anchor=(anchor_x, anchor_y))
        add_spawn_point(
            tree,
            ("PlayerDropPoints",),
            key=sp["key"],
            name=sp["name"],
            x=spawn[0],
            y=spawn[1],
            z=spawn[2] + 0.35,
            radius=5.0,
            heading_rad=spawn[4] if len(spawn) > 4 else 0.0,
        )
        spawn_points_info.append({
            "objectname": sp["name"],
            "translationId": sp["title"],
            "preview": f"{level.id}_preview.png",
        })
        if sp["name"] == "spawn_default":
            stats_spawn_anchor = [round(anchor_x, 1), round(anchor_y, 1)]
            default_spawn = spawn
        elif default_spawn is None:
            default_spawn = spawn

    # -- world features IR & BigMap (before tree.render / info.json) -------
    registry = WorldFeatureRegistry(level_id=level.id)
    for site in fuel_sites:
        sx = float(getattr(site, "x", 0.0))
        sy = float(getattr(site, "y", 0.0))
        sz = float(sample_points_z(np.array([[sx, sy]], dtype=np.float64), build)[0])
        registry.add(
            WorldFeatureIR(
                stable_id=f"azs_{getattr(site, 'osm_id', 'site')}",
                category="fuel_station",
                world_xy=(sx, sy),
                z=sz,
                osm_id=int(getattr(site, "osm_id", 0)) or None,
                name=str(getattr(site, "name", "") or getattr(site, "brand", "") or "AZS"),
                tags={"brand": str(getattr(site, "brand", "") or "")},
            )
        )
    if network_ir is not None:
        for sett in getattr(network_ir, "settlements", ()):
            s_xy = getattr(sett, "center_xy", None) or getattr(sett, "centroid", None)
            if s_xy is None:
                continue
            sx, sy = float(s_xy[0]), float(s_xy[1])
            sz = float(sample_points_z(np.array([[sx, sy]], dtype=np.float64), build)[0])
            registry.add(
                WorldFeatureIR(
                    stable_id=f"settlement_{getattr(sett, 'osm_id', getattr(sett, 'name', 'place'))}",
                    category="settlement",
                    world_xy=(sx, sy),
                    z=sz,
                    osm_id=int(getattr(sett, "osm_id", 0) or 0) or None,
                    name=str(getattr(sett, "name", "") or ""),
                    tags={"place": str(getattr(sett, "place_type", "") or getattr(sett, "kind", "") or "")},
                )
            )
    if signal_report is not None:
        for sig in getattr(signal_report, "placed_signals", ()):
            pos = getattr(sig, "position", None) or getattr(sig, "world_pos", None)
            if pos is None or len(pos) < 2:
                continue
            registry.add(
                WorldFeatureIR(
                    stable_id=f"signal_{getattr(sig, 'signal_id', getattr(sig, 'name', 'sig'))}",
                    category="traffic_signal",
                    world_xy=(float(pos[0]), float(pos[1])),
                    z=(float(pos[2]) if len(pos) >= 3 else 0.0),
                    name=str(getattr(sig, "name", "") or ""),
                )
            )
    for rw in railways:
        pts = getattr(rw, "points", None)
        if pts is None or len(pts) < 1:
            continue
        mid = pts[len(pts) // 2]
        rx, ry = float(mid[0]), float(mid[1])
        rz = float(sample_points_z(np.array([[rx, ry]], dtype=np.float64), build)[0])
        registry.add(
            WorldFeatureIR(
                stable_id=f"railway_{getattr(rw, 'osm_id', 'rw')}",
                category="railway",
                world_xy=(rx, ry),
                z=rz,
                osm_id=int(getattr(rw, "osm_id", 0) or 0) or None,
                name=str(getattr(rw, "name", "") or ""),
            )
        )

    bigmap_bundle: Any = None
    bigmap_stats: dict[str, Any] = {"enabled": bool(getattr(config, "bigmap_enabled", True))}
    if getattr(config, "bigmap_enabled", True):
        try:
            from ivanovo2beam.beamng.bigmap import (
                apply_bigmap_to_scene_tree,
                build_bigmap_bundle,
            )

            bigmap_bundle = build_bigmap_bundle(
                registry,
                level_id=level.id,
                preview=f"{level.id}_preview.png",
            )
            apply_bigmap_to_scene_tree(tree, bigmap_bundle)
            bigmap_stats.update(
                {
                    "pois": len(bigmap_bundle.pois),
                    "spawn_spheres": len(bigmap_bundle.spawn_spheres),
                }
            )
        except Exception as exc:
            warnings.append(f"bigmap export failed cleanly: {exc}")

    # -- files -------------------------------------------------------------
    stage = time.perf_counter()
    report(0.88, "writing level files")
    files = tree.render()
    # Generate top-down minimap PNG & BeamNG 0.41 info.json minimap tile entry
    minimap_entry: dict[str, Any] | None = None
    try:
        from ivanovo2beam.beamng import level as _beamng_level_mod
        from ivanovo2beam.beamng.textures import generate_minimap_png

        minimap_rel = "minimap/terrain.png"
        _mm_water: list[Any] = []
        if water_network is not None:
            _mm_water.extend(getattr(water_network, "water_bodies", ()) or ())
            _mm_water.extend(getattr(water_network, "waterways", ()) or ())
        generate_minimap_png(
            level_dir,
            heights=getattr(build, "heights", None),
            origin_x=origin_x,
            origin_y=origin_y,
            extent_m=extent,
            roads=roads,
            water=_mm_water,
            railways=railways,
            size=1024,
            rel_path=minimap_rel,
        )
        _minimap_fn = getattr(_beamng_level_mod, "build_minimap_entry", None)
        if callable(_minimap_fn):
            minimap_entry = _minimap_fn(extent, origin_x=origin_x, origin_y=origin_y, file=minimap_rel)
        else:
            _mm_size = round(extent)
            minimap_entry = {
                "file": minimap_rel,
                "size": [_mm_size, _mm_size],
                "offset": [round(float(origin_x), 2), round(float(origin_y) + _mm_size, 2)],
            }
    except Exception as exc:
        warnings.append(f"minimap generation failed cleanly: {exc}")

    info_payload = build_info_json(
        level.id,
        level.title,
        f"1:1 scale map of {config.region_title} generated from OpenStreetMap and "
        f"Copernicus DEM. Build extent {extent / 1000:.2f} km, vertical range "
        f"{build.max_height:.1f} m.",
        extent_m=extent,
        default_spawn_point_name="spawn_default",
        spawn_points=spawn_points_info,
        season=config.season,
    )
    if minimap_entry is not None:
        info_payload["minimap"] = minimap_entry if isinstance(minimap_entry, list) else [minimap_entry]
    if bigmap_bundle is not None:
        try:
            from ivanovo2beam.beamng.bigmap import merge_spawn_points_into_info

            info_payload = merge_spawn_points_into_info(info_payload, bigmap_bundle)
        except Exception as exc:
            warnings.append(f"bigmap info.json merge failed cleanly: {exc}")
    info_payload["description"] = append_attribution_to_description(info_payload["description"])
    files["info.json"] = json.dumps(info_payload, indent=2, ensure_ascii=False) + "\n"
    files["map.json"] = json.dumps({"segments": {}}, indent=2) + "\n"
    files["main.decals.json"] = (
        json.dumps(
            {
                "header": {
                    "name": "DecalData File",
                    "comments": "// Instances format: rectIdx, size, renderPriority, position.x, position.y, position.z, normal.x, normal.y, normal.z, tangent.x, tangent.y, tangent.z, uid",
                    "version": 2,
                },
                "instances": {},
            },
            indent=2,
        )
        + "\n"
    )
    write_level_files(level_dir, files)

    write_json(
        level_dir / "theTerrain.terrain.json",
        build_terrain_json(level.id, "theTerrain", size=build.grid_size, materials=build.materials),
    )
    write_terrain_base_textures(
        level_dir,
        DEFAULT_MATERIAL_ORDER,
        size=terrain_placement.base_tex_size,
        season=config.season,
    )
    write_json(
        level_dir / "art" / "terrains" / "main.materials.json",
        build_materials_json(
            level.id,
            DEFAULT_MATERIAL_ORDER,
            base_tex_size=terrain_placement.base_tex_size,
            season=config.season,
        ),
    )
    write_road_materials(level_dir, level.id)
    terrain_bytes = write_ter(level_dir / "theTerrain.ter", build.to_terrain_file())

    # Pre-bake emitted procedural PBR PNG textures to BC7/BC5 DDS when ispc_texcomp
    # is available so BeamNG 0.41 skips async TextureCooker imports on cold loads.
    texture_bake_stats: dict[str, Any] = {"enabled": False, "skipped_reason": "not_run"}
    try:
        from ivanovo2beam.beamng.textures import bake_procedural_textures_to_dds

        texture_bake_stats = bake_procedural_textures_to_dds(
            level_dir,
            enabled=bool(getattr(config, "bake_procedural_dds", False)),
            cache_dir=config.cache_dir,
        )
        if texture_bake_stats.get("failed", 0):
            warnings.append(
                f"procedural DDS baking had {texture_bake_stats['failed']} failure(s): "
                f"{texture_bake_stats.get('errors', [])[:3]}"
            )
    except Exception as exc:
        warnings.append(f"procedural DDS baking failed cleanly: {exc}")

    # -- world features IR export ------------------------------------------
    world_features_path = level_dir / "world_features.json"
    registry.export_json(world_features_path)
    world_features_stats: dict[str, Any] = {
        "path": str(world_features_path),
        "count": len(registry),
    }

    if bigmap_bundle is not None:
        try:
            bigmap_path = level_dir / "bigmap_data.json"
            bigmap_bundle.export_json(bigmap_path)
            bigmap_stats["path"] = str(bigmap_path)
        except Exception as exc:
            warnings.append(f"bigmap_data.json export failed cleanly: {exc}")

    # -- Wave 5: wayfinding, spatial audio, living world, gameplay, interactive --
    wayfinding_stats: dict[str, Any] = {"enabled": bool(getattr(config, "wayfinding_enabled", True))}
    if getattr(config, "wayfinding_enabled", True) and network_ir is not None:
        try:
            from ivanovo2beam.roads.wayfinding import (
                export_wayfinding_metadata,
                plan_wayfinding_boards,
            )

            wf_plan = plan_wayfinding_boards(
                network_ir,
                world_features=registry,
            )
            wf_path = export_wayfinding_metadata(level_dir / "wayfinding.json", wf_plan)
            wayfinding_stats.update(
                {
                    "path": str(wf_path),
                    "settlement_boards": len(wf_plan.settlement_boards),
                    "river_plates": len(wf_plan.river_plates),
                    "address_plaques": len(wf_plan.address_plaques),
                }
            )
        except Exception as exc:
            warnings.append(f"wayfinding export failed cleanly: {exc}")

    audio_stats: dict[str, Any] = {"enabled": bool(getattr(config, "audio_enabled", True))}
    if getattr(config, "audio_enabled", True):
        try:
            from ivanovo2beam.beamng.audio import AudioConfig, export_spatial_audio

            audio_res = export_spatial_audio(
                level_dir,
                config=AudioConfig(enabled=True),
            )
            audio_stats.update(
                {
                    "forest_shapes": audio_res.forest_shape_count,
                    "ribbons": audio_res.ribbon_count,
                    "emitters": audio_res.emitter_count,
                    "files": [str(p) for p in audio_res.files_written],
                }
            )
        except Exception as exc:
            warnings.append(f"spatial audio export failed cleanly: {exc}")

    living_world_stats: dict[str, Any] = {"enabled": bool(getattr(config, "living_world_enabled", True))}
    if getattr(config, "living_world_enabled", True):
        try:
            from ivanovo2beam.urban.living_world import LivingWorldConfig, export_living_world

            lw_res = export_living_world(
                level_dir,
                level.id,
                config=LivingWorldConfig(enabled=True),
                coord_fn=config.projection.geo_to_world,
            )
            living_world_stats.update(
                {
                    "bus_routes": lw_res.bus_route_count,
                    "bus_stops": lw_res.bus_stop_count,
                    "files": [str(p) for p in lw_res.files_written],
                }
            )
            # BeamNG 0.41 looks up vehicles/common/licenseplates/<level.id>/licensePlate-default.sktemplate.json
            # on initial player spawn; mirror rusng_37 template under level.id so Russian 37 plates appear immediately.
            try:
                from ivanovo2beam.urban.living_world import build_license_plate_template

                src_plate = getattr(lw_res, "plate_template_path", None)
                plate_dst = (
                    config.build_dir
                    / "vehicles"
                    / "common"
                    / "licenseplates"
                    / level.id
                    / "licensePlate-default.sktemplate.json"
                )
                plate_dst.parent.mkdir(parents=True, exist_ok=True)
                if src_plate is not None and Path(src_plate).is_file():
                    plate_dst.write_bytes(Path(src_plate).read_bytes())
                else:
                    plate_dst.write_text(
                        json.dumps(build_license_plate_template(LivingWorldConfig(enabled=True)), indent=2) + "\n",
                        encoding="utf-8",
                    )
                living_world_stats["level_plate_template"] = str(plate_dst)
            except Exception as plate_exc:
                warnings.append(f"level default license plate mirror failed cleanly: {plate_exc}")
        except Exception as exc:
            warnings.append(f"living world export failed cleanly: {exc}")

    gameplay_stats: dict[str, Any] = {"enabled": bool(getattr(config, "gameplay_enabled", True))}
    driving_school_stem: str | None = None
    if getattr(config, "gameplay_enabled", True) and network_ir is not None:
        try:
            from ivanovo2beam.gameplay import (
                driving_school_extension_name,
                export_delivery_facilities,
                export_driving_school,
                export_gameplay_missions,
            )

            fac_paths = export_delivery_facilities(
                registry,
                level_dir,
                level_id=level.id,
                road_ir=network_ir,
            )
            mission_paths = export_gameplay_missions(
                registry,
                network_ir,
                level_dir,
                level_id=level.id,
                fines_enabled=bool(getattr(config, "gameplay_fines_enabled", False)),
            )
            gameplay_stats.update(
                {
                    "facilities": (
                        {k: str(v) for k, v in fac_paths.items()}
                        if isinstance(fac_paths, Mapping)
                        else str(fac_paths)
                    ),
                    "missions": (
                        {k: str(v) for k, v in mission_paths.items()}
                        if isinstance(mission_paths, Mapping)
                        else str(mission_paths)
                    ),
                    "fines_enabled": bool(getattr(config, "gameplay_fines_enabled", False)),
                }
            )
            if getattr(config, "driving_school_enabled", True):
                ds_paths = export_driving_school(
                    network_ir,
                    registry,
                    config.build_dir,
                    level_id=level.id,
                )
                driving_school_stem = driving_school_extension_name(level.id)
                gameplay_stats["driving_school"] = {k: str(v) for k, v in ds_paths.items()}
                gameplay_stats["driving_school_stem"] = driving_school_stem
        except Exception as exc:
            warnings.append(f"gameplay export failed cleanly: {exc}")

    interactive_stats: dict[str, Any] = {"enabled": bool(getattr(config, "interactive_enabled", False))}
    interactive_stem: str | None = None
    if getattr(config, "interactive_enabled", False):
        try:
            from ivanovo2beam.interactive import (
                InteractiveConfig,
                export_interactive_extension,
                interactive_extension_stem,
            )

            int_res = export_interactive_extension(
                level_dir,
                level_id=level.id,
                config=InteractiveConfig(enabled=True),
            )
            int_lua_src = Path(int_res["luaPath"])
            if int_lua_src.is_file():
                int_lua_dst = config.build_dir / "lua" / "ge" / "extensions" / int_lua_src.name
                int_lua_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(int_lua_src, int_lua_dst)
            interactive_stem = interactive_extension_stem(level.id)
            interactive_stats.update(int_res)
        except Exception as exc:
            warnings.append(f"interactive extension export failed cleanly: {exc}")

    # -- Lua runtime emitters & unified mainLevel.lua ----------------------
    mod_root = config.build_dir
    ext_prefix = _lua_extension_prefix(level.id)
    lua_extensions_to_load: list[str] = []

    navgraph_stats: dict[str, Any] = {"enabled": False, "mode": config.navgraph_mode}
    if config.emit_navgraph and network_ir is not None:
        try:
            from ivanovo2beam.roads.navgraph import write_navigation_artifacts

            nav_res = write_navigation_artifacts(
                level_dir,
                network_ir,
                intersection_models,
                level_id=level.id,
                spacing_m=float(getattr(config, "navgraph_spacing_m", 12.0)),
                placed_signals=(tuple(signal_report.placed_signals) if signal_report is not None else ()),
                world_features=list(registry),
            )
            nav_lua_src = Path(nav_res["lua_path"])
            if nav_lua_src.is_file():
                mod_lua_dst = mod_root / "lua" / "ge" / "extensions" / nav_lua_src.name
                mod_lua_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(nav_lua_src, mod_lua_dst)
                nav_stem = nav_lua_src.stem
                if config.navgraph_mode == "lane_graph":
                    lua_extensions_to_load.append(nav_stem)
            navgraph_stats = {"enabled": True, "mode": config.navgraph_mode, **nav_res}
        except Exception as exc:
            warnings.append(f"navgraph export failed cleanly: {exc}")

    # Fuel POI Lua extension (already written by export_urban_dressing when fuel facilities emitted)
    fuel_lua_path = mod_root / "lua" / "ge" / "extensions" / f"{ext_prefix}Fuel.lua"
    if config.enable_fuel_facilities and fuel_lua_path.is_file():
        lua_extensions_to_load.append(fuel_lua_path.stem)

    night_lighting_stats: dict[str, Any] = {"enabled": bool(config.night_lighting_enabled)}
    if config.night_lighting_enabled:
        try:
            night_spec = NightLightingSpec(
                level_id=level.id,
                season=config.season,
                max_active_lights=int(getattr(config, "night_max_active_lights", 72)),
                pooled_lights=tuple(tuple(e) for e in pooled_lights),
            )
            night_res = emit_night_lighting_runtime(level_dir, night_spec, mod_root=mod_root)
            lua_extensions_to_load.insert(0, night_res.extension_stem)
            night_lighting_stats.update(
                {
                    "extension_stem": night_res.extension_stem,
                    "config_path": str(night_res.config_path),
                    "lua_extension_path": str(night_res.lua_extension_path),
                    "pooled_lights": len(pooled_lights),
                }
            )
        except Exception as exc:
            warnings.append(f"night lighting runtime emission failed cleanly: {exc}")

    if driving_school_stem is not None:
        lua_extensions_to_load.append(driving_school_stem)
    if interactive_stem is not None:
        lua_extensions_to_load.append(interactive_stem)

    if getattr(config, "companion_enabled", False):
        try:
            companion_script = config.root / "scripts" / "rusng_companion.py"
            if companion_script.is_file():
                import importlib.util

                spec = importlib.util.spec_from_file_location("rusng_companion", companion_script)
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    mod.write_companion_lua(mod_root, level.id)
                    lua_extensions_to_load.append(mod.companion_extension_name(level.id))
        except Exception as exc:
            warnings.append(f"companion Lua generation failed cleanly: {exc}")

    # Always write ONE unified mainLevel.lua AFTER all emitters run so no emitter clobbers another.
    if lua_extensions_to_load:
        write_unified_main_level_lua(level_dir, lua_extensions_to_load)

    # Generate preview PNG for level selection
    generate_level_preview_png(level_dir, level.id)

    # Provenance attribution
    try:
        extra_sources: list[dict[str, Any]] = []
        if override_store is not None and getattr(override_store, "entries", ()):
            with contextlib.suppress(Exception):
                entry = override_store.build_attribution_source_entry()
                if entry:
                    extra_sources.append(entry)
        manifest = build_attribution_manifest(
            level.id,
            dem_sources=[dem_path],
            extra_sources=extra_sources,
        )
        if asset_export_stats_obj is not None:
            try:
                from ivanovo2beam.assets import augment_attribution_manifest

                records = getattr(asset_export_stats_obj, "provenance_records", None)
                if records is None and isinstance(asset_export_stats_obj, (list, tuple)):
                    records = asset_export_stats_obj
                if records is not None:
                    gate_report = augment_attribution_manifest(manifest, records)
                    if gate_report is not None and getattr(gate_report, "warnings", ()):
                        warnings.extend(gate_report.warnings)
            except ImportError:
                pass
        write_attribution_files(manifest, level_dir=level_dir, build_dir=config.build_dir)
    except Exception as exc:
        warnings.append(f"attribution manifest generation failed: {exc}")

    durations["scene"] = time.perf_counter() - stage

    # -- package -----------------------------------------------------------
    stage = time.perf_counter()
    mod_zip: Path | None = None
    if make_zip:
        report(0.94, "packaging the mod archive")
        mod_zip = package_level(config.build_dir, level.id)
    durations["package"] = time.perf_counter() - stage

    spawn_for_stats = default_spawn if default_spawn is not None else (0.0, 0.0, ground_z, 0.0, 0.0)
    stats: dict[str, Any] = {
        "level_id": level.id,
        "terrain": build.stats,
        "roads": road_stats,
        "water": water_stats,
        "railways": railway_stats,
        "bridges": bridge_stats,
        "osm": osm_stats,
        "export": export_stats,
        "road_semantics": road_semantics_stats,
        "footprints": footprint_stats,
        "buildings": building_stats,
        "urban_dressing": urban_dressing_stats,
        "external_assets": external_asset_stats,
        "texture_bake": texture_bake_stats,
        "vegetation": veg_export_stats,
        "road_colliders": road_collider_stats,
        "world_features": world_features_stats,
        "wayfinding": wayfinding_stats,
        "bigmap": bigmap_stats,
        "audio": audio_stats,
        "living_world": living_world_stats,
        "gameplay": gameplay_stats,
        "interactive": interactive_stats,
        "navigation": navgraph_stats,
        "night_lighting": night_lighting_stats,
        "quality_preset": getattr(config, "quality_preset", "high"),
        "lua_extensions": lua_extensions_to_load,
        "spawn": {
            "x": spawn_for_stats[0],
            "y": spawn_for_stats[1],
            "z": spawn_for_stats[2],
            "anchor": stats_spawn_anchor,
            "distance_from_anchor_m": round(spawn_for_stats[3], 1),
        },
        "files": sum(1 for p in level_dir.rglob("*") if p.is_file()),
        "terrain_bytes": terrain_bytes,
        "asset_references": len(referenced_asset_paths(DEFAULT_MATERIAL_ORDER)),
        "total_seconds": time.perf_counter() - start,
    }
    report(1.0, "build complete")
    return BuildResult(
        level_id=level.id,
        level_dir=level_dir,
        mod_zip=mod_zip,
        stats=stats,
        durations=durations,
        warnings=warnings,
    )


_PRIMARY_SPAWN_HIGHWAYS = frozenset(
    {
        "motorway",
        "trunk",
        "primary",
    }
)

_MAJOR_SPAWN_HIGHWAYS = _PRIMARY_SPAWN_HIGHWAYS | frozenset(
    {
        "motorway_link",
        "trunk_link",
        "primary_link",
        "secondary",
        "secondary_link",
        "tertiary",
        "tertiary_link",
    }
)


def _choose_spawn(
    roads: Sequence[Any],
    build: Any,
    *,
    anchor: tuple[float, float],
) -> tuple[float, float, float, float, float]:
    """Choose a spawn point on the drivable road nearest an anchor.

    Spawning on a road matters: a drop point in a field gives a poor first
    impression and, worse, makes it hard to tell whether the road network
    actually works. Placing it near a configured anchor rather than the
    geometric centre matters just as much for a corridor level, whose centre
    would otherwise be farmland halfway between two cities.

    Args:
        roads: Extracted roads.
        build: The built terrain.
        anchor: ``(x, y)`` world point the spawn should be as close to as
            possible, normally the region's world origin (Ivanovo centre).

    Returns:
        ``(x, y, z, distance_from_anchor_m, heading_rad)``.
    """
    elevations = build.elevations
    origin_x, origin_y = build.origin_x, build.origin_y
    cell = build.cell_size_m
    n = elevations.shape[0]
    max_x = origin_x + (n - 1) * cell
    max_y = origin_y + (n - 1) * cell
    anchor_x, anchor_y = anchor

    def sample(x: float, y: float) -> float:
        col = int(np.clip(round((x - origin_x) / cell), 0, n - 1))
        row = int(np.clip(round((y - origin_y) / cell), 0, n - 1))
        return float(elevations[row, col])

    def orient_tangent(dx: float, dy: float, oneway: bool) -> float:
        if not oneway and (dx < 0.0 or (abs(dx) <= 1e-6 and dy < 0.0)):
            dx, dy = -dx, -dy
        return math.atan2(dy, dx)

    def make_candidate(
        pts: Any,
        index: int,
        distance: float,
        *,
        oneway: bool = False,
    ) -> tuple[float, float, float, float, float]:
        # Avoid placing the vehicle on a terminal dead-end DecalRoad endpoint
        # where startEndFade tapers to invisible and tangent faces off-road.
        if pts.shape[0] == 2 and index == 1:
            px = 0.5 * float(pts[0, 0] + pts[1, 0])
            py = 0.5 * float(pts[0, 1] + pts[1, 1])
            dx = float(pts[1, 0] - pts[0, 0])
            dy = float(pts[1, 1] - pts[0, 1])
            dist = math.hypot(px - anchor_x, py - anchor_y)
            return (px, py, sample(px, py), dist, orient_tangent(dx, dy, oneway))
        point = pts[index]
        px, py = float(point[0]), float(point[1])
        if index < pts.shape[0] - 1:
            dx = float(pts[index + 1, 0] - pts[index, 0])
            dy = float(pts[index + 1, 1] - pts[index, 1])
        elif index > 0:
            dx = float(pts[index, 0] - pts[index - 1, 0])
            dy = float(pts[index, 1] - pts[index - 1, 1])
        else:
            dx, dy = 1.0, 0.0
        heading = orient_tangent(dx, dy, oneway)
        return (px, py, sample(px, py), distance, heading)

    best_primary: tuple[float, float, float, float, float] | None = None
    best_major: tuple[float, float, float, float, float] | None = None
    best_any: tuple[float, float, float, float, float] | None = None
    best_fallback: tuple[float, float, float, float, float] | None = None
    for road in roads:
        if not road.drivable or road.bridge or road.tunnel:
            continue
        pts = road.points
        if pts.shape[0] < 2:
            continue
        oneway = bool(getattr(road, "oneway", False))
        distances = np.hypot(pts[:, 0] - anchor_x, pts[:, 1] - anchor_y)
        in_bounds = (
            (pts[:, 0] >= origin_x)
            & (pts[:, 0] <= max_x)
            & (pts[:, 1] >= origin_y)
            & (pts[:, 1] <= max_y)
        )
        if in_bounds.any():
            candidate_mask = in_bounds
            if pts.shape[0] >= 3:
                interior_mask = in_bounds.copy()
                interior_mask[0] = False
                interior_mask[-1] = False
                if interior_mask.any():
                    candidate_mask = interior_mask
            masked = np.where(candidate_mask, distances, np.inf)
            index = int(np.argmin(masked))
            distance = float(distances[index])
            cand = make_candidate(pts, index, distance, oneway=oneway)
            if best_any is None or cand[3] < best_any[3]:
                best_any = cand
            hw = getattr(road, "highway", "")
            width_m = float(getattr(road, "width_m", 10.0) or 0.0)
            length_m = float(getattr(road, "length_m", 100.0) or 0.0)
            if (
                hw in _PRIMARY_SPAWN_HIGHWAYS
                and width_m >= 8.0
                and length_m >= 60.0
                and (best_primary is None or cand[3] < best_primary[3])
            ):
                best_primary = cand
            if hw in _MAJOR_SPAWN_HIGHWAYS and (best_major is None or cand[3] < best_major[3]):
                best_major = cand
        elif best_any is None:
            index = int(np.argmin(distances))
            distance = float(distances[index])
            if best_fallback is None or distance < best_fallback[3]:
                best_fallback = make_candidate(pts, index, distance, oneway=oneway)

    if best_primary is not None and best_primary[3] <= 1000.0:
        return best_primary
    if best_major is not None and best_major[3] <= 2500.0:
        return best_major
    if best_any is not None:
        return best_any
    if best_primary is not None:
        return best_primary
    if best_major is not None:
        return best_major
    if best_fallback is not None:
        return best_fallback
    return (anchor_x, anchor_y, sample(anchor_x, anchor_y), 0.0, 0.0)


def _extract_yaw_from_tsstatic(obj: dict[str, Any]) -> float | None:
    """Recover CCW world-XY yaw (radians) from a BeamNG ``TSStatic`` row-vector ``rotationMatrix``."""
    rm = obj.get("rotationMatrix")
    if isinstance(rm, (list, tuple)) and len(rm) >= 2:
        try:
            return math.atan2(float(rm[1]), float(rm[0]))
        except (TypeError, ValueError):
            return None
    return None


def _classify_road_prop_tsstatic_role(obj: dict[str, Any]) -> str | None:
    """Map an emitted procedural ``road_props`` TSStatic object to a ``road_prop_role``."""
    shape = str(obj.get("shapeName") or "").lower()
    name = str(obj.get("name") or "").lower()
    tag = f"{shape} {name}"
    if "priorityroad" in tag or "sign_2_1" in tag:
        return "sign_2_1"
    if "give_way" in tag or "sign_2_4" in tag:
        return "sign_2_4"
    if "sign_stop" in tag or "sign_2_5" in tag:
        return "sign_2_5"
    if "sign_speed_" in tag or "sign_3_24" in tag:
        return "sign_speed_limit"
    if "sign_zebra" in tag or "warn_zebra" in tag or "sign_5_19" in tag:
        return "sign_pedestrian_crossing"
    if "sign_parking" in tag or "sign_6_4" in tag:
        return "sign_parking"
    if "sign_1_34_1" in tag:
        return "sign_1_34_1"
    if "sign_1_34_2" in tag:
        return "sign_1_34_2"
    if "sign_1_34_3" in tag:
        return "sign_1_34_3"
    if "overhead_gantry" in tag or "gantry" in tag:
        return "overhead_gantry"
    if "trolleybus_pole" in tag or "trolley_pole" in tag:
        return "trolleybus_pole"
    if "s_busstop" in tag or "s_sign_busstop" in tag or "bus_stop" in tag or "busstop" in tag:
        return "bus_stop"
    if "traffic_light_mast" in tag or "signal_mast" in tag:
        return "traffic_light_mast"
    if "traffic_light" in tag or "trafficlight" in tag or "traffic_signal" in tag or "svetofor" in tag:
        return "traffic_light"
    if "railway_barrier" in tag or "crossing_barrier" in tag:
        return "railway_barrier"
    if "railway_signal" in tag:
        return "railway_signal"
    if "railway_sign" in tag or "sign_1_1" in tag or "sign_1_2" in tag or "sign_1_3_1" in tag:
        return "railway_sign"
    if "speed_bump" in tag or "speedbump" in tag:
        return "speed_bump"
    if "streetlight_courtyard" in tag:
        return "streetlight_courtyard"
    if "streetlight_rural" in tag:
        return "streetlight_rural"
    if "streetlight" in tag or "street_light" in tag:
        return "streetlight_urban"
    if "fence_barrier" in tag:
        return "fence_barrier"
    return None


def _collect_road_prop_placements(
    tree: Any,
    *,
    roads: Sequence[Any] = (),
    network_ir: Any = None,
    signal_report: Any = None,
    fuel_sites: Sequence[Any] = (),
    osm_data: Any = None,
    projection: Any = None,
) -> dict[str, list[tuple[str, float, float, float | None]]]:
    """Collect road-cleared ``(key, x, y, yaw_rad)`` placement slots grouped by ``road_prop_role``."""
    from ivanovo2beam.assets.manifest import _CARRIAGEWAY_EXEMPT_ROLES, _nearest_road_info

    buckets: dict[str, list[tuple[str, float, float, float | None]]] = {}
    seen_role_xy: set[tuple[str, int, int]] = set()
    has_dynamic_signals = bool(
        signal_report is not None and (getattr(signal_report, "placed_signals", None) or ())
    )
    has_native_azs = bool(fuel_sites)

    def _add(role: str, key: str, x: float, y: float, yaw_rad: float | None = None) -> None:
        r = role.strip().lower()
        if r == "traffic_light" and has_dynamic_signals:
            return
        if r == "fuel" and has_native_azs:
            return
        if roads and r not in _CARRIAGEWAY_EXEMPT_ROLES:
            clear, _, _, _, _, _, _ = _nearest_road_info(float(x), float(y), roads)
            if not clear:
                return
        cell = (r, int(round(x * 2.0)), int(round(y * 2.0)))
        if cell in seen_role_xy:
            return
        seen_role_xy.add(cell)
        buckets.setdefault(r, []).append((key, float(x), float(y), yaw_rad))

    def _add_bus_stop_shoulder(key: str, x: float, y: float, yaw_rad: float | None = None) -> None:
        bx, by, byaw = float(x), float(y), yaw_rad
        if roads:
            clear, d_rd, cx, cy, tx, ty, hw = _nearest_road_info(bx, by, roads)
            if not clear and math.isfinite(d_rd):
                # Offset to outer right shoulder (+2.2 m clear of asphalt edge) facing road inward
                nx, ny = ty, -tx
                if d_rd > 0.25:
                    side_dot = (bx - cx) * nx + (by - cy) * ny
                    if side_dot < 0.0:
                        nx, ny = -nx, -ny
                offset = hw + 2.2
                bx, by = cx + nx * offset, cy + ny * offset
                byaw = math.atan2(-ny, -nx)
                clear2, _, _, _, _, _, _ = _nearest_road_info(bx, by, roads)
                if not clear2:
                    return
        _add("bus_stop", key, bx, by, byaw)

    # 1. Exact road-cleared slots from already-emitted procedural road_props TSStatic objects.
    for idx, obj in enumerate(tree.objects.get(("level_objects", "road_props"), ())):
        if obj.get("class") != "TSStatic":
            continue
        pos = obj.get("position")
        if not isinstance(pos, (list, tuple)) or len(pos) < 2:
            continue
        role = _classify_road_prop_tsstatic_role(obj)
        if role is None:
            continue
        key = str(obj.get("name") or f"{role}_obj_{idx}")
        _add(role, key, float(pos[0]), float(pos[1]), _extract_yaw_from_tsstatic(obj))

    # 2. Bus stops from network_ir (offset cleanly to outer shoulder if near/on centerline).
    if network_ir is not None:
        for idx, bs in enumerate(getattr(network_ir, "bus_stops", ()) or ()):
            pt = getattr(bs, "position", None) or getattr(bs, "xy", None)
            if pt is not None and len(pt) >= 2:
                yaw_val = getattr(bs, "yaw_rad", None)
                _add_bus_stop_shoulder(f"ir_bs_{idx}", float(pt[0]), float(pt[1]), float(yaw_val) if yaw_val is not None else None)
            elif hasattr(bs, "x") and hasattr(bs, "y"):
                yaw_val = getattr(bs, "yaw_rad", None)
                _add_bus_stop_shoulder(f"ir_bs_{idx}", float(bs.x), float(bs.y), float(yaw_val) if yaw_val is not None else None)

    # 3. Safe OSM node tags ONLY (never raw centerline nodes for crossings, barriers, or signals!).
    if osm_data is not None and projection is not None:
        for nid, tags in getattr(osm_data, "node_tags", {}).items():
            ll = osm_data.nodes.get(nid)
            if ll is None:
                continue
            wx, wy = projection.geo_to_world(ll[0], ll[1])
            if tags.get("highway") == "bus_stop":
                _add_bus_stop_shoulder(f"osm_n_{nid}_bus_stop", wx, wy, None)
            elif tags.get("shop") == "kiosk" or tags.get("building") == "kiosk":
                _add("kiosk", f"osm_n_{nid}_kiosk", wx, wy, None)
            elif tags.get("traffic_calming") == "bump":
                bump_yaw: float | None = None
                if roads:
                    _, d_rd, _, _, tx, ty, _ = _nearest_road_info(wx, wy, roads)
                    if math.isfinite(d_rd):
                        bump_yaw = math.atan2(ty, tx) + 0.5 * math.pi
                _add("speed_bump", f"osm_n_{nid}_speed_bump", wx, wy, bump_yaw)

    return buckets


def _suppress_replaced_road_props(
    tree: Any,
    replaced_slots: Sequence[dict[str, Any]],
    *,
    radius_m: float = 2.0,
) -> int:
    """Remove duplicate procedural ``road_props`` TSStatic objects replaced by external assets."""
    key_tuple = ("level_objects", "road_props")
    existing = tree.objects.get(key_tuple)
    if not existing or not replaced_slots:
        return 0
    replaced_keys = {str(s.get("key") or "") for s in replaced_slots if s.get("key")}
    by_role: dict[str, list[tuple[float, float]]] = {}
    for s in replaced_slots:
        r = str(s.get("role") or "").strip().lower()
        if r:
            by_role.setdefault(r, []).append((float(s["x"]), float(s["y"])))
    r2 = radius_m * radius_m
    kept: list[dict[str, Any]] = []
    removed = 0
    for obj in existing:
        if obj.get("class") != "TSStatic":
            kept.append(obj)
            continue
        name = str(obj.get("name") or "")
        if name and name in replaced_keys:
            removed += 1
            continue
        role = _classify_road_prop_tsstatic_role(obj)
        pos = obj.get("position")
        suppressed = False
        if role and role in by_role and isinstance(pos, (list, tuple)) and len(pos) >= 2:
            ox, oy = float(pos[0]), float(pos[1])
            for sx, sy in by_role[role]:
                if (ox - sx) ** 2 + (oy - sy) ** 2 <= r2:
                    suppressed = True
                    break
        if suppressed:
            removed += 1
        else:
            kept.append(obj)
    if removed:
        tree.objects[key_tuple] = kept
    return removed
