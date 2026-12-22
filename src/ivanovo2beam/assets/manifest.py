"""External asset manifest loader, geo-pinned placement, suppression & BeamNG export."""

from __future__ import annotations

import fnmatch
import json
import math
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from shapely.geometry import Point, Polygon

from ivanovo2beam.assets.ccd_n2 import (
    BEAMNG_TRANSLUCENT_BLEND_OP,
    normalize_beamng_blend_op,
    parse_ccd_n2,
)
from ivanovo2beam.assets.collada_import import parse_collada_dae
from ivanovo2beam.assets.ir import (
    ExternalAssetIR,
    LODLevelSpec,
    add_foundation_skirt,
    build_collision_proxy,
    build_lod_tiers,
    compute_obb_2d,
    consolidate_submeshes,
    dsf_heading_deg_to_beamng_yaw_rad,
    recenter_asset_ir,
    scale_asset_ir,
    write_asset_dae,
    yaw_to_rot_matrix,
)
from ivanovo2beam.assets.provenance import (
    AssetProvenanceRecord,
    is_license_redistributable,
    normalize_license,
    verify_source_sha256,
)
from ivanovo2beam.assets.texture_cook import ArtifactCache, CookedTextureResult, cook_texture
from ivanovo2beam.assets.xplane_obj8 import parse_dsf_placements, parse_xplane_obj8
from ivanovo2beam.beamng.level import stable_uuid

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

    from ivanovo2beam.buildings.footprints import BuildingFootprint
    from ivanovo2beam.gis.projection import RegionProjection
    from ivanovo2beam.osm.types import OsmData

_EXT_MAT_NS = uuid.UUID("c4b6e19a-6f2d-4c88-b53e-90f124d58711")
_VAR_RE = re.compile(r"\$\{([A-Za-z0-9_.-]+)\}")


class AssetManifestError(ValueError):
    """Raised when an asset manifest is invalid or references missing sources."""


@dataclass(frozen=True, slots=True)
class PlacementSpec:
    """Placement configuration for an external asset entry."""

    mode: str = "geo_pinned"  # geo_pinned | dsf_import | osm_tag_rule
    lon: float | None = None
    lat: float | None = None
    world_xy: tuple[float, float] | None = None
    yaw_deg: float | str = 0.0
    anchor: str = "terrain_max_corner"  # terrain_max_corner | terrain_center | msl
    elevation_offset_m: float = 0.0
    foundation_skirt_m: float = 3.0
    scale_mode: str = "none"  # none | uniform | fit_footprint_xy
    scale: float = 1.0
    max_aspect_distortion: float = 1.35
    osm_selector: dict[str, str] = field(default_factory=dict)
    osm_targets: tuple[str, ...] = ("node", "way")
    building_role: str = ""
    road_prop_role: str = ""
    offset_from_road_m: float = 1.2
    dsf_filter_defs: tuple[str, ...] = ()
    dsf_bbox_wgs84: tuple[float, float, float, float] | None = None
    dedupe_radius_m: float = 4.0
    variant_seed: int = 0


@dataclass(frozen=True, slots=True)
class ReplacementSpec:
    """Procedural geometry / prop suppression rules."""

    osm_ids: tuple[str, ...] = ()
    suppression_radius_m: float = 0.0
    suppression_polygon_wgs84: tuple[tuple[float, float], ...] = ()
    suppression_polygon_world: tuple[tuple[float, float], ...] = ()
    auto_suppress_footprint: bool = True

    def parsed_osm_ids(self) -> set[int]:
        """Parse OSM ID strings (``way/123``, ``relation/456``, ``123``) to ints.

        Matches ``BuildingFootprint.osm_id`` convention where closed ways have
        positive IDs and multipolygon relations carry ``-relation.id``.
        """
        out: set[int] = set()
        for raw in self.osm_ids:
            text = str(raw).strip().lower()
            if not text:
                continue
            if text.startswith("relation/"):
                val = int(text.split("/", 1)[1])
                out.add(-abs(val))
            elif "/" in text:
                val = int(text.split("/", 1)[1])
                out.add(val)
            else:
                out.add(int(text))
        return out


@dataclass(frozen=True, slots=True)
class LODConfig:
    """Multi-tier LOD configuration."""

    enabled: bool = True
    levels: tuple[LODLevelSpec, ...] = (
        LODLevelSpec("lod0", 120, 1.0),
        LODLevelSpec("lod1", 35, 0.35),
        LODLevelSpec("lod2", 8, 0.08),
    )
    null_detail_px: int = 4
    mesh_culling: bool = True


@dataclass(frozen=True, slots=True)
class CollisionConfig:
    """Collision proxy configuration."""

    mode: str = "proxy_hull"  # none | proxy_boxes | proxy_hull | colmesh_source
    max_triangles: int = 256
    ac_collider_prefix: str = "1WALL_"


@dataclass(frozen=True, slots=True)
class MaterialsConfig:
    """Material & texture cooking configuration."""

    cook_bc7_dds: bool = True
    emissive_lit_suffix: str = "_LIT"
    ac_shader: str = "ksPerPixelNM"
    dds_fallback: str = "png"  # png | rgba8_dds
    season: str = "summer"  # summer | autumn | winter | spring
    translucent_blend_op: str = BEAMNG_TRANSLUCENT_BLEND_OP
    skip_billboard_helpers: bool = False


@dataclass(frozen=True, slots=True)
class ExternalAssetEntry:
    """One external asset manifest declaration."""

    id: str
    source: str
    format: str = "auto"
    license: str = "proprietary_local_only"
    author: str = ""
    source_uri: str = ""
    sha256: str = ""
    category: str = "building"
    enabled: bool = True
    optional: bool = False
    allow_redistribute: bool | None = None
    variants: tuple[str, ...] = ()
    placement: PlacementSpec = field(default_factory=PlacementSpec)
    replaces: ReplacementSpec = field(default_factory=ReplacementSpec)
    lod: LODConfig = field(default_factory=LODConfig)
    collision: CollisionConfig = field(default_factory=CollisionConfig)
    materials: MaterialsConfig = field(default_factory=MaterialsConfig)


@dataclass(slots=True)
class AssetManifest:
    """Parsed external asset manifest registry."""

    version: int = 1
    sources: dict[str, str] = field(default_factory=dict)
    assets: list[ExternalAssetEntry] = field(default_factory=list)
    manifest_path: Path | None = None

    def resolve_source_path(self, source_expr: str) -> Path:
        """Expand ``${source_key}`` mounts and resolve relative paths."""

        def _repl(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in self.sources:
                raise AssetManifestError(
                    f"unknown source mount ${{{key}}} in {source_expr!r}; defined: {sorted(self.sources)}"
                )
            return str(self.sources[key])

        expanded = _VAR_RE.sub(_repl, source_expr)
        p = Path(expanded)
        if not p.is_absolute() and self.manifest_path is not None:
            p = (self.manifest_path.parent / p).resolve()
        return p


def _parse_lod_config(raw: dict[str, Any] | None) -> LODConfig:
    if not raw:
        return LODConfig()
    raw_levels = raw.get("levels")
    if raw_levels:
        levels = tuple(
            LODLevelSpec(
                name=str(lv.get("name", f"lod{i}")),
                detail_px=int(lv.get("detail_px", 40)),
                decimate_ratio=float(lv.get("decimate_ratio", 1.0)),
            )
            for i, lv in enumerate(raw_levels)
        )
    else:
        levels = LODConfig().levels
    return LODConfig(
        enabled=bool(raw.get("enabled", True)),
        levels=levels,
        null_detail_px=int(raw.get("null_detail_px", 4)),
        mesh_culling=bool(raw.get("mesh_culling", True)),
    )


def _parse_placement(raw: dict[str, Any] | None) -> PlacementSpec:
    raw = raw or {}
    wxy = raw.get("world_xy")
    world_xy = (float(wxy[0]), float(wxy[1])) if isinstance(wxy, (list, tuple)) and len(wxy) >= 2 else None
    bbox = raw.get("dsf_bbox_wgs84")
    dsf_bbox = (
        (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4
        else None
    )
    yaw_val = raw.get("yaw_deg", 0.0)
    if isinstance(yaw_val, str) and yaw_val.strip().lower() not in {"auto_osm_obb", "road_inward"}:
        yaw_val = float(yaw_val)
    raw_targets = raw.get("osm_targets")
    if isinstance(raw_targets, (list, tuple)) and raw_targets:
        osm_targets = tuple(str(t).strip().lower() for t in raw_targets if str(t).strip())
    else:
        osm_targets = ("node", "way")
    return PlacementSpec(
        mode=str(raw.get("mode", "geo_pinned")).strip().lower(),
        lon=float(raw["lon"]) if raw.get("lon") is not None else None,
        lat=float(raw["lat"]) if raw.get("lat") is not None else None,
        world_xy=world_xy,
        yaw_deg=yaw_val if isinstance(yaw_val, str) else float(yaw_val),
        anchor=str(raw.get("anchor", "terrain_max_corner")).strip().lower(),
        elevation_offset_m=float(raw.get("elevation_offset_m", 0.0)),
        foundation_skirt_m=float(raw.get("foundation_skirt_m", 3.0)),
        scale_mode=str(raw.get("scale_mode", "none")).strip().lower(),
        scale=float(raw.get("scale", 1.0)),
        max_aspect_distortion=float(raw.get("max_aspect_distortion", 1.35)),
        osm_selector={str(k): str(v) for k, v in (raw.get("osm_selector") or {}).items()},
        osm_targets=osm_targets,
        building_role=str(raw.get("building_role", "")).strip().lower(),
        road_prop_role=str(raw.get("road_prop_role", "")).strip().lower(),
        offset_from_road_m=float(raw.get("offset_from_road_m", 1.2)),
        dsf_filter_defs=tuple(str(x) for x in (raw.get("dsf_filter_defs") or ())),
        dsf_bbox_wgs84=dsf_bbox,
        dedupe_radius_m=float(raw.get("dedupe_radius_m", 4.0)),
        variant_seed=int(raw.get("variant_seed", 0)),
    )


def _parse_replaces(raw: dict[str, Any] | None) -> ReplacementSpec:
    raw = raw or {}
    poly_wgs = tuple(
        (float(p[0]), float(p[1])) for p in (raw.get("suppression_polygon_wgs84") or ()) if len(p) >= 2
    )
    poly_world = tuple(
        (float(p[0]), float(p[1])) for p in (raw.get("suppression_polygon_world") or ()) if len(p) >= 2
    )
    return ReplacementSpec(
        osm_ids=tuple(str(x) for x in (raw.get("osm_ids") or ())),
        suppression_radius_m=float(raw.get("suppression_radius_m", 0.0)),
        suppression_polygon_wgs84=poly_wgs,
        suppression_polygon_world=poly_world,
        auto_suppress_footprint=bool(raw.get("auto_suppress_footprint", True)),
    )


def parse_asset_manifest(
    data: dict[str, Any],
    *,
    manifest_path: Path | None = None,
) -> AssetManifest:
    """Parse an already-loaded YAML dict into a validated :class:`AssetManifest`."""
    if not isinstance(data, dict):
        raise AssetManifestError("asset manifest must be a YAML mapping")
    version = int(data.get("version", 1))
    if version != 1:
        raise AssetManifestError(f"unsupported asset manifest version: {version}")
    sources = {str(k): str(v) for k, v in (data.get("sources") or {}).items()}
    entries: list[ExternalAssetEntry] = []
    seen_ids: set[str] = set()
    for idx, raw_item in enumerate(data.get("assets") or ()):
        if not isinstance(raw_item, dict):
            raise AssetManifestError(f"assets[{idx}] must be a mapping")
        aid = str(raw_item.get("id") or "").strip()
        if not aid:
            raise AssetManifestError(f"assets[{idx}] is missing required 'id'")
        if aid in seen_ids:
            raise AssetManifestError(f"duplicate asset id {aid!r} in manifest")
        seen_ids.add(aid)
        src = str(raw_item.get("source") or "").strip()
        raw_variants = raw_item.get("variants") or ()
        variants = tuple(str(v).strip() for v in raw_variants if str(v).strip())
        if not src and variants:
            src = variants[0]
        if not src:
            raise AssetManifestError(f"asset {aid!r} is missing required 'source'")
        allow_redist_raw = raw_item.get("allow_redistribute")
        allow_redist = bool(allow_redist_raw) if allow_redist_raw is not None else None
        col_raw = raw_item.get("collision") or {}
        mat_raw = raw_item.get("materials") or {}
        season_val = str(mat_raw.get("season", "summer")).strip().lower() or "summer"
        if season_val not in {"summer", "autumn", "winter", "spring"}:
            raise AssetManifestError(
                f"asset {aid!r}: unsupported season {season_val!r} (expected summer|autumn|winter|spring)"
            )
        blend_op = normalize_beamng_blend_op(
            str(mat_raw.get("translucent_blend_op", BEAMNG_TRANSLUCENT_BLEND_OP))
        )
        entries.append(
            ExternalAssetEntry(
                id=aid,
                source=src,
                format=str(raw_item.get("format", "auto")).strip().lower(),
                license=normalize_license(raw_item.get("license", "proprietary_local_only")),
                author=str(raw_item.get("author", "")),
                source_uri=str(raw_item.get("source_uri", "")),
                sha256=str(raw_item.get("sha256", "")),
                category=str(raw_item.get("category", "building")).strip().lower(),
                enabled=bool(raw_item.get("enabled", True)),
                optional=bool(raw_item.get("optional", False)),
                allow_redistribute=allow_redist,
                variants=variants,
                placement=_parse_placement(raw_item.get("placement")),
                replaces=_parse_replaces(raw_item.get("replaces")),
                lod=_parse_lod_config(raw_item.get("lod")),
                collision=CollisionConfig(
                    mode=str(col_raw.get("mode", "proxy_hull")).strip().lower(),
                    max_triangles=int(col_raw.get("max_triangles", 256)),
                    ac_collider_prefix=str(col_raw.get("ac_collider_prefix", "1WALL_")),
                ),
                materials=MaterialsConfig(
                    cook_bc7_dds=bool(mat_raw.get("cook_bc7_dds", True)),
                    emissive_lit_suffix=str(mat_raw.get("emissive_lit_suffix", "_LIT")),
                    ac_shader=str(mat_raw.get("ac_shader", "ksPerPixelNM")),
                    dds_fallback=str(mat_raw.get("dds_fallback", "png")),
                    season=season_val,
                    translucent_blend_op=blend_op,
                    skip_billboard_helpers=bool(mat_raw.get("skip_billboard_helpers", False)),
                ),
            )
        )
    return AssetManifest(version=version, sources=sources, assets=entries, manifest_path=manifest_path)


def load_asset_manifest(path: str | Path) -> AssetManifest:
    """Load and validate an external asset manifest YAML file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"asset manifest not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    return parse_asset_manifest(raw, manifest_path=p.resolve())


# ---------------------------------------------------------------------------
# Suppression Plan & Procedural Building Filter
# ---------------------------------------------------------------------------


def select_variant_index(key: int | str, count: int, *, seed: int = 0) -> int:
    """Deterministically pick a variant index in ``[0, count)`` using SHA-256."""
    import hashlib

    if count <= 1:
        return 0
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % count


def _entry_is_redistributable(entry: ExternalAssetEntry) -> bool:
    """Enforce explicit ``allow_redistribute: false`` in addition to license checks."""
    if entry.allow_redistribute is False:
        return False
    return is_license_redistributable(entry.license)


def resolve_role_bindings(manifest: AssetManifest) -> dict[str, list[ExternalAssetEntry]]:
    """Index enabled manifest entries by ``building_role`` and ``road_prop_role``."""
    bindings: dict[str, list[ExternalAssetEntry]] = {}
    for entry in manifest.assets:
        if not entry.enabled:
            continue
        if entry.placement.building_role:
            bindings.setdefault(f"building:{entry.placement.building_role}", []).append(entry)
        if entry.placement.road_prop_role:
            bindings.setdefault(f"road_prop:{entry.placement.road_prop_role}", []).append(entry)
    return bindings


@dataclass(frozen=True, slots=True)
class PropReplacementRule:
    """Rule allowing ``roads/props.py`` to suppress stock props replaced by externals."""

    asset_id: str
    osm_selector: dict[str, str]
    suppression_polygon: Polygon | None = None
    road_prop_role: str = ""
    building_role: str = ""


@dataclass(slots=True)
class SuppressionPlan:
    """Aggregated OSM IDs & spatial polygons to suppress before procedural chunking."""

    osm_ids: set[int] = field(default_factory=set)
    polygons: list[Polygon] = field(default_factory=list)
    prop_rules: list[PropReplacementRule] = field(default_factory=list)


def _entry_world_xy(
    entry: ExternalAssetEntry,
    projection: RegionProjection | None,
) -> tuple[float, float] | None:
    if entry.placement.world_xy is not None:
        return entry.placement.world_xy
    if entry.placement.lon is not None and entry.placement.lat is not None:
        if projection is None:
            raise AssetManifestError(
                f"asset {entry.id!r} specifies lon/lat without a RegionProjection"
            )
        return projection.geo_to_world(entry.placement.lon, entry.placement.lat)
    return None


def compute_suppression_plan(
    manifest: AssetManifest,
    projection: RegionProjection | None = None,
    *,
    footprints: Sequence[BuildingFootprint] | None = None,
) -> SuppressionPlan:
    """Compute procedural OSM IDs and spatial polygons suppressed by ``manifest``."""
    plan = SuppressionPlan()
    fp_by_id = {fp.osm_id: fp for fp in (footprints or ())}

    for entry in manifest.assets:
        if not entry.enabled:
            continue
        ids = entry.replaces.parsed_osm_ids()
        plan.osm_ids.update(ids)

        if entry.replaces.suppression_polygon_world:
            poly = Polygon(entry.replaces.suppression_polygon_world)
            if not poly.is_empty and poly.is_valid:
                plan.polygons.append(poly)
        elif entry.replaces.suppression_polygon_wgs84:
            if projection is None:
                raise AssetManifestError(
                    f"asset {entry.id!r} has suppression_polygon_wgs84 without projection"
                )
            pts = [projection.geo_to_world(lon, lat) for lon, lat in entry.replaces.suppression_polygon_wgs84]
            poly = Polygon(pts)
            if not poly.is_empty and poly.is_valid:
                plan.polygons.append(poly)

        wxy = _entry_world_xy(entry, projection)
        if entry.replaces.suppression_radius_m > 0.0 and wxy is not None:
            plan.polygons.append(Point(wxy[0], wxy[1]).buffer(entry.replaces.suppression_radius_m))
        elif entry.replaces.auto_suppress_footprint and entry.category in {"building", "aeroway", "landmark"}:
            # Suppress matched footprint polygons or a tight default radius if no explicit polygon/radius
            matched = [fp_by_id[oid] for oid in ids if oid in fp_by_id]
            for fp in matched:
                poly = Polygon(fp.ring, fp.holes)
                if not poly.is_empty:
                    plan.polygons.append(poly.buffer(1.0))

        if (
            entry.placement.mode == "osm_tag_rule"
            and (
                entry.placement.osm_selector
                or entry.placement.road_prop_role
                or entry.placement.building_role
            )
        ):
            poly = None
            if entry.replaces.suppression_radius_m > 0.0 and wxy is not None:
                poly = Point(wxy[0], wxy[1]).buffer(entry.replaces.suppression_radius_m)
            plan.prop_rules.append(
                PropReplacementRule(
                    asset_id=entry.id,
                    osm_selector=dict(entry.placement.osm_selector),
                    suppression_polygon=poly,
                    road_prop_role=entry.placement.road_prop_role,
                    building_role=entry.placement.building_role,
                )
            )

    return plan


def filter_suppressed_buildings(
    buildings: Sequence[BuildingFootprint],
    suppressed_osm_ids: set[int] | None = None,
    suppression_geoms: Sequence[Polygon] | None = None,
    *,
    iou_threshold: float = 0.25,
) -> tuple[list[BuildingFootprint], int]:
    """Filter out procedural buildings replaced by external assets.

    Matches ``buildings/export.py`` contract: removes footprints whose ``osm_id``
    is in ``suppressed_osm_ids`` or whose polygon has centroid inside or
    ``IoU > iou_threshold`` with any geometry in ``suppression_geoms``.
    """
    if not suppressed_osm_ids and not suppression_geoms:
        return list(buildings), 0

    ids = suppressed_osm_ids or set()
    geoms = [g for g in (suppression_geoms or ()) if g is not None and not g.is_empty]
    geom_bounds = [g.bounds for g in geoms]

    kept: list[BuildingFootprint] = []
    suppressed = 0
    for bld in buildings:
        if bld.osm_id in ids:
            suppressed += 1
            continue
        if geoms:
            xs = bld.ring[:, 0]
            ys = bld.ring[:, 1]
            bx0, by0, bx1, by1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
            bpoly: Polygon | None = None
            hit = False
            for g, (gx0, gy0, gx1, gy1) in zip(geoms, geom_bounds, strict=True):
                if bx1 < gx0 or bx0 > gx1 or by1 < gy0 or by0 > gy1:
                    continue
                if bpoly is None:
                    bpoly = Polygon(bld.ring, bld.holes)
                    if not bpoly.is_valid:
                        bpoly = bpoly.buffer(0)
                if g.contains(bpoly.centroid):
                    hit = True
                    break
                inter = bpoly.intersection(g)
                if not inter.is_empty:
                    union_area = bpoly.area + g.area - inter.area
                    iou = inter.area / union_area if union_area > 1e-9 else 0.0
                    if iou > iou_threshold:
                        hit = True
                        break
            if hit:
                suppressed += 1
                continue
        kept.append(bld)
    return kept, suppressed


# ---------------------------------------------------------------------------
# Format Loading, Geo-Pinning, Material Emission & Export
# ---------------------------------------------------------------------------


def _detect_format(fmt: str, path: Path) -> str:
    f = (fmt or "auto").strip().lower()
    if f != "auto":
        return f
    suf = path.suffix.lower()
    if suf == ".obj":
        return "xplane_obj8"
    if suf == ".dae":
        return "dae"
    if suf == ".n2":
        return "ccd_n2"
    if suf in {".txt", ".dsf"}:
        return "dsf"
    raise AssetManifestError(f"cannot infer asset format from suffix {path.suffix!r}")


def load_asset_ir(
    entry: ExternalAssetEntry,
    source_path: Path,
    *,
    manifest: AssetManifest | None = None,
) -> ExternalAssetIR:
    """Dispatch format-specific parser to produce canonical :class:`ExternalAssetIR`."""
    fmt = _detect_format(entry.format, source_path)
    lit_suf = entry.materials.emissive_lit_suffix
    if fmt in {"xplane_obj8", "obj8"}:
        return parse_xplane_obj8(source_path, asset_id=entry.id, emissive_lit_suffix=lit_suf)
    if fmt in {"dae", "collada"}:
        return parse_collada_dae(source_path, asset_id=entry.id, emissive_lit_suffix=lit_suf)
    if fmt in {"ccd_n2", "n2"}:
        ccd_root = Path(manifest.sources["ccd"]) if manifest and "ccd" in manifest.sources else None
        return parse_ccd_n2(
            source_path,
            asset_id=entry.id,
            ccd_root=ccd_root,
            emissive_lit_suffix=lit_suf,
            season=entry.materials.season,
            skip_billboard_helpers=entry.materials.skip_billboard_helpers,
        )
    raise AssetManifestError(f"asset {entry.id!r}: unsupported asset format {fmt!r}")


def _sample_ground(build: Any, x: float, y: float) -> float:
    elevations = getattr(build, "elevations", None)
    if elevations is None:
        return 0.0
    origin_x = float(getattr(build, "origin_x", 0.0))
    origin_y = float(getattr(build, "origin_y", 0.0))
    cell = float(getattr(build, "cell_size_m", 1.0))
    rows, cols = elevations.shape
    col = int(np.clip(round((x - origin_x) / cell), 0, cols - 1))
    row = int(np.clip(round((y - origin_y) / cell), 0, rows - 1))
    return float(elevations[row, col])


def _in_terrain_bounds(build: Any, x: float, y: float) -> bool:
    elevations = getattr(build, "elevations", None)
    if elevations is None:
        return True
    origin_x = float(getattr(build, "origin_x", 0.0))
    origin_y = float(getattr(build, "origin_y", 0.0))
    cell = float(getattr(build, "cell_size_m", 1.0))
    rows, cols = elevations.shape
    max_x = origin_x + (cols - 1) * cell
    max_y = origin_y + (rows - 1) * cell
    return origin_x <= x <= max_x and origin_y <= y <= max_y


def _find_target_footprint(
    entry: ExternalAssetEntry,
    wx: float,
    wy: float,
    footprints: Sequence[BuildingFootprint],
) -> BuildingFootprint | None:
    if not footprints:
        return None
    ids = entry.replaces.parsed_osm_ids()
    for fp in footprints:
        if fp.osm_id in ids:
            return fp
    # Fallback: containing or nearest footprint within suppression radius
    pt = Point(wx, wy)
    search_r = max(entry.replaces.suppression_radius_m, 25.0)
    best: tuple[float, BuildingFootprint] | None = None
    for fp in footprints:
        cx, cy = fp.centroid
        d = math.hypot(cx - wx, cy - wy)
        if d > search_r + 60.0:
            continue
        poly = Polygon(fp.ring, fp.holes)
        if poly.contains(pt):
            return fp
        if d <= search_r and (best is None or d < best[0]):
            best = (d, fp)
    return best[1] if best is not None else None


def _resolve_yaw_and_scale(
    entry: ExternalAssetEntry,
    ir: ExternalAssetIR,
    wx: float,
    wy: float,
    footprints: Sequence[BuildingFootprint],
) -> tuple[float, tuple[float, float, float]]:
    """Compute ``(yaw_rad, (sx, sy, sz))`` for a geo-pinned placement."""
    pts = ir.all_visual_positions()
    fp = _find_target_footprint(entry, wx, wy, footprints)

    sx = sy = sz = float(entry.placement.scale)
    if entry.placement.scale_mode == "fit_footprint_xy" and fp is not None and pts.shape[0] >= 3:
        _, (f_len, f_wid), _ = compute_obb_2d(fp.ring[:, :2])
        _, (a_len, a_wid), _ = compute_obb_2d(pts[:, :2])
        if a_len > 0.25 and a_wid > 0.25 and f_len > 0.25 and f_wid > 0.25:
            raw_sx = f_len / a_len
            raw_sy = f_wid / a_wid
            max_dist = max(1.0, entry.placement.max_aspect_distortion)
            ratio = raw_sx / max(raw_sy, 1e-6)
            if ratio > max_dist:
                mid = math.sqrt(raw_sx * raw_sy)
                raw_sx = mid * math.sqrt(max_dist)
                raw_sy = mid / math.sqrt(max_dist)
            elif ratio < 1.0 / max_dist:
                mid = math.sqrt(raw_sx * raw_sy)
                raw_sx = mid / math.sqrt(max_dist)
                raw_sy = mid * math.sqrt(max_dist)
            sx, sy = raw_sx, raw_sy
            sz = 0.5 * (sx + sy)
    elif entry.placement.scale_mode == "none":
        sx = sy = sz = 1.0

    yaw_spec = entry.placement.yaw_deg
    if isinstance(yaw_spec, str) and yaw_spec.strip().lower() == "auto_osm_obb":
        if fp is not None and pts.shape[0] >= 3:
            _, _, f_ang = compute_obb_2d(fp.ring[:, :2])
            _, _, a_ang = compute_obb_2d(pts[:, :2])
            yaw_rad = f_ang - a_ang
            while yaw_rad > math.pi:
                yaw_rad -= 2.0 * math.pi
            while yaw_rad <= -math.pi:
                yaw_rad += 2.0 * math.pi
        else:
            yaw_rad = 0.0
    elif isinstance(yaw_spec, (int, float)):
        yaw_rad = dsf_heading_deg_to_beamng_yaw_rad(float(yaw_spec))
    else:
        yaw_rad = 0.0

    return yaw_rad, (sx, sy, sz)


def _compute_anchor_z(
    build: Any,
    ir: ExternalAssetIR,
    wx: float,
    wy: float,
    yaw_rad: float,
    *,
    anchor: str,
    elevation_offset_m: float,
) -> tuple[float, float]:
    """Return ``(anchor_z, min_corner_z)`` across the rotated XY bounding box."""
    ground_z = _sample_ground(build, wx, wy)
    if anchor == "msl":
        return elevation_offset_m, elevation_offset_m

    x0, y0, _ = ir.bounds_min
    x1, y1, _ = ir.bounds_max
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    zs = [ground_z]
    for lx, ly in corners:
        rx = wx + lx * c - ly * s
        ry = wy + lx * s + ly * c
        zs.append(_sample_ground(build, rx, ry))
    min_c = min(zs)
    max_c = max(zs)
    if anchor == "terrain_center":
        return ground_z + elevation_offset_m, min_c
    # Default: terrain_max_corner
    return max(ground_z, max_c - 0.25) + elevation_offset_m, min_c


def _write_external_materials_json(
    out_dir: Path,
    *,
    level_id: str,
    asset_id: str,
    ir: ExternalAssetIR,
    cooked_map: dict[Path, Path],
    category: str,
) -> int:
    """Write ``levels/<id>/art/shapes/external/<asset_id>/main.materials.json`` v1.5."""
    asset_url_base = f"/levels/{level_id}/art/shapes/external/{asset_id}"
    payload: dict[str, Any] = {}

    for mat_name, mat in sorted(ir.materials.items()):
        stage: dict[str, Any] = {}
        if mat.albedo_path is not None and mat.albedo_path in cooked_map:
            stage["baseColorMap"] = f"{asset_url_base}/{cooked_map[mat.albedo_path].name}"
        elif any(mat.base_color_factor[:3]):
            stage["baseColorFactor"] = [round(float(v), 4) for v in mat.base_color_factor]

        if mat.normal_path is not None and mat.normal_path in cooked_map:
            stage["normalMap"] = f"{asset_url_base}/{cooked_map[mat.normal_path].name}"
        if mat.roughness_path is not None and mat.roughness_path in cooked_map:
            stage["roughnessMap"] = f"{asset_url_base}/{cooked_map[mat.roughness_path].name}"
        else:
            stage["roughnessFactor"] = round(float(mat.roughness_factor), 3)

        if mat.opacity_path is not None and mat.opacity_path in cooked_map:
            stage["opacityMap"] = f"{asset_url_base}/{cooked_map[mat.opacity_path].name}"

        if mat.lit_emissive_path is not None and mat.lit_emissive_path in cooked_map:
            stage["emissiveMap"] = f"{asset_url_base}/{cooked_map[mat.lit_emissive_path].name}"
            stage["emissiveFactor"] = [1.0, 1.0, 1.0]
            stage["glow"] = True
        elif any(v > 0.0 for v in mat.emissive_factor):
            stage["emissiveFactor"] = [round(float(v), 4) for v in mat.emissive_factor]

        mat_obj: dict[str, Any] = {
            "name": mat_name,
            "mapTo": mat_name,
            "class": "Material",
            "persistentId": str(uuid.uuid5(_EXT_MAT_NS, f"{level_id}:{asset_id}:{mat_name}")),
            "Stages": [stage],
            "annotation": category.upper(),
            "groundType": mat.ground_type,
            "materialTag0": "beamng",
            "materialTag1": "external_asset",
            "materialTag2": asset_id,
            "version": 1.5,
        }
        if mat.alpha_test:
            mat_obj["alphaTest"] = True
            mat_obj["alphaRef"] = int(mat.alpha_ref)
        if mat.double_sided:
            mat_obj["doubleSided"] = True
        payload[mat_name] = mat_obj

    mat_path = out_dir / "main.materials.json"
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    mat_path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


class _PlacementDedupe:
    """Spatial duplicate suppression across external asset placements."""

    def __init__(self, cell_m: float = 20.0) -> None:
        self.cell_m = cell_m
        self._grid: dict[tuple[int, int], list[tuple[float, float, str, str]]] = {}

    def allow(self, x: float, y: float, asset_id: str, category: str, min_sep_m: float) -> bool:
        if min_sep_m <= 0.0:
            return True
        gx = math.floor(x / self.cell_m)
        gy = math.floor(y / self.cell_m)
        span = max(1, math.ceil(min_sep_m / self.cell_m))
        r2 = min_sep_m * min_sep_m
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for ox, oy, o_id, o_cat in self._grid.get((gx + dx, gy + dy), ()):
                    if (o_id == asset_id or o_cat == category == "building") and (
                        (ox - x) ** 2 + (oy - y) ** 2 < r2
                    ):
                        return False
        self._grid.setdefault((gx, gy), []).append((x, y, asset_id, category))
        return True


@dataclass(slots=True)
class AssetExportStats:
    """Diagnostics & provenance summary from exporting external assets."""

    assets_loaded: int = 0
    assets_skipped_optional: int = 0
    placements_emitted: int = 0
    duplicates_suppressed: int = 0
    out_of_bounds_skipped: int = 0
    suppressed_buildings_hint: int = 0
    triangles_lod0: int = 0
    triangles_collision: int = 0
    bytes_written: int = 0
    redistributable: bool = True
    provenance_records: list[AssetProvenanceRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    replaced_road_prop_roles: list[str] = field(default_factory=list)
    replaced_road_prop_slots: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "assets_loaded": self.assets_loaded,
            "assets_skipped_optional": self.assets_skipped_optional,
            "placements_emitted": self.placements_emitted,
            "duplicates_suppressed": self.duplicates_suppressed,
            "out_of_bounds_skipped": self.out_of_bounds_skipped,
            "triangles_lod0": self.triangles_lod0,
            "triangles_collision": self.triangles_collision,
            "bytes_written": self.bytes_written,
            "redistributable": self.redistributable,
            "replaced_road_prop_roles": list(self.replaced_road_prop_roles),
            "replaced_road_prop_slots_count": len(self.replaced_road_prop_slots),
            "warnings": list(self.warnings),
        }


def _cook_asset_textures(
    ir: ExternalAssetIR,
    out_dir: Path,
    cfg: MaterialsConfig,
    cache: ArtifactCache | None,
) -> tuple[dict[Path, Path], list[dict[str, Any]]]:
    cooked_map: dict[Path, Path] = {}
    tex_meta: list[dict[str, Any]] = []
    seen_src: set[Path] = set()
    for mat in ir.materials.values():
        slots = (
            ("albedo", mat.albedo_path, False),
            ("emissive_lit", mat.lit_emissive_path, False),
            ("normal", mat.normal_path, True),
            ("roughness", mat.roughness_path, False),
            ("opacity", mat.opacity_path, False),
        )
        for slot_name, src_p, is_norm in slots:
            if src_p is None or src_p in seen_src:
                continue
            seen_src.add(src_p)
            if not src_p.is_file():
                continue
            res: CookedTextureResult = cook_texture(
                src_p,
                out_dir,
                cook_bc7_dds=cfg.cook_bc7_dds,
                normal=is_norm,
                fallback=cfg.dds_fallback,
                cache=cache,
                season=cfg.season,
            )
            cooked_map[src_p] = res.output_path
            tex_meta.append(
                {
                    "slot": slot_name,
                    "source": res.source_path.name,
                    "output": res.output_path.name,
                    "codec": res.codec,
                    "mips": res.mip_count,
                    "sha256": res.output_sha256,
                    "cache_hit": res.reused_from_cache,
                }
            )
    return cooked_map, tex_meta


def _prepare_and_write_beamng_shape(
    entry: ExternalAssetEntry,
    ir: ExternalAssetIR,
    *,
    level_id: str,
    shapes_root: Path,
    cache: ArtifactCache | None,
    skirt_depth_m: float = 0.0,
) -> tuple[str, int, list[dict[str, Any]]]:
    """Build LODs, Colmesh-1, textures, materials, and ``.dae`` for one asset."""
    recenter_asset_ir(ir, anchor_xy="centroid", anchor_z="min")
    ir.submeshes = consolidate_submeshes(ir.submeshes)
    if skirt_depth_m > 0.05:
        add_foundation_skirt(ir, skirt_depth_m)
        ir.submeshes = consolidate_submeshes(ir.submeshes)

    build_lod_tiers(ir, entry.lod.levels, enabled=entry.lod.enabled)
    build_collision_proxy(
        ir,
        mode=entry.collision.mode,
        max_triangles=entry.collision.max_triangles,
        ac_collider_prefix=entry.collision.ac_collider_prefix,
    )

    out_dir = shapes_root / ir.asset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    cooked_map, tex_meta = _cook_asset_textures(ir, out_dir, entry.materials, cache)

    dae_name = f"{ir.asset_id}.dae"
    dae_path = out_dir / dae_name
    bytes_written = write_asset_dae(
        ir,
        dae_path,
        nulldetail_px=entry.lod.null_detail_px if entry.lod.enabled else 0,
    )
    bytes_written += _write_external_materials_json(
        out_dir,
        level_id=level_id,
        asset_id=ir.asset_id,
        ir=ir,
        cooked_map=cooked_map,
        category=entry.category,
    )
    shape_url = f"/levels/{level_id}/art/shapes/external/{ir.asset_id}/{dae_name}"
    return shape_url, bytes_written, tex_meta


def _make_external_tsstatic(
    level_id: str,
    *,
    key: str,
    shape_name: str,
    x: float,
    y: float,
    z: float,
    yaw_rad: float,
    parent: str,
    has_collision: bool,
    mesh_culling: bool,
) -> dict[str, Any]:
    return {
        "name": key,
        "class": "TSStatic",
        "persistentId": stable_uuid(level_id, "ExternalTSStatic", key),
        "__parent": parent,
        "position": [round(x, 4), round(y, 4), round(z, 4)],
        "rotationMatrix": yaw_to_rot_matrix(yaw_rad),
        "shapeName": shape_name,
        "scale": [1.0, 1.0, 1.0],
        "collisionType": "Collision Mesh" if has_collision else "None",
        "decalType": "None",
        "meshCulling": bool(mesh_culling),
        "useInstanceRenderData": True,
    }


# Fallback OSM tag selectors used when ``road_prop_placements`` does not supply
# explicit slots for a ``road_prop_role`` entry. Centerline-only tags such as
# ``railway=level_crossing`` and ``highway=traffic_signals`` are intentionally
# excluded so static CCD meshes are never spawned inside drivable lanes.
_ROAD_PROP_ROLE_OSM_FALLBACKS: dict[str, tuple[dict[str, str], ...]] = {
    "bus_stop": ({"highway": "bus_stop"},),
    "fuel": ({"amenity": "fuel"},),
    "kiosk": ({"shop": "kiosk"}, {"building": "kiosk"}),
    "speed_bump": ({"traffic_calming": "bump"},),
}

#: Road-prop roles intentionally positioned over/across the carriageway.
_CARRIAGEWAY_EXEMPT_ROLES: frozenset[str] = frozenset({"speed_bump", "overhead_gantry"})


_ROAD_GRID_CELL_M = 128.0
_ROAD_GRID_CACHE: dict[tuple[int, int], tuple[Sequence[Any], dict[tuple[int, int], list[tuple[float, float, float, float, float, float, float]]]]] = {}


def _get_road_spatial_grid(
    roads: Sequence[Any],
) -> dict[tuple[int, int], list[tuple[float, float, float, float, float, float, float]]]:
    """Return a cached 128 m spatial grid of road segments ``(ax, ay, dx, dy, l2, inv_len, hw)``."""
    cache_key = (id(roads), len(roads))
    cached = _ROAD_GRID_CACHE.get(cache_key)
    if cached is not None and cached[0] is roads:
        return cached[1]
    grid: dict[tuple[int, int], list[tuple[float, float, float, float, float, float, float]]] = {}
    inv_cell = 1.0 / _ROAD_GRID_CELL_M
    for road in roads:
        pts = getattr(road, "points", None)
        if pts is None or len(pts) < 2:
            continue
        hw_attr = getattr(road, "half_width_m", None)
        if hw_attr is not None:
            hw = float(hw_attr)
        else:
            w_attr = float(getattr(road, "width_m", 0.0) or 0.0)
            hw = 0.5 * w_attr if w_attr > 0.0 else 3.5
        pad = hw + 1.0
        for k in range(len(pts) - 1):
            ax, ay = float(pts[k, 0]), float(pts[k, 1])
            bx, by = float(pts[k + 1, 0]), float(pts[k + 1, 1])
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 <= 1e-12:
                continue
            seg = (ax, ay, dx, dy, l2, 1.0 / math.sqrt(l2), hw)
            gx0 = math.floor((min(ax, bx) - pad) * inv_cell)
            gx1 = math.floor((max(ax, bx) + pad) * inv_cell)
            gy0 = math.floor((min(ay, by) - pad) * inv_cell)
            gy1 = math.floor((max(ay, by) + pad) * inv_cell)
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    grid.setdefault((gx, gy), []).append(seg)
    if len(_ROAD_GRID_CACHE) >= 4:
        _ROAD_GRID_CACHE.clear()
    _ROAD_GRID_CACHE[cache_key] = (roads, grid)
    return grid


def _nearest_road_info(
    x: float,
    y: float,
    roads: Sequence[Any],
) -> tuple[bool, float, float, float, float, float, float]:
    """Check carriageway clearance against ALL ``roads`` around ``(x, y)``.

    Returns ``(is_clear, best_dist_m, cx, cy, tx, ty, best_half_w)``.
    ``is_clear`` is False if ``(x, y)`` falls within ``half_w + 0.6 m`` of any road.
    """
    best_dist = math.inf
    best_cx = x
    best_cy = y
    best_tx = 1.0
    best_ty = 0.0
    best_hw = 3.5
    is_clear = True
    if not roads:
        return is_clear, best_dist, best_cx, best_cy, best_tx, best_ty, best_hw

    grid = _get_road_spatial_grid(roads)
    gx = math.floor(x / _ROAD_GRID_CELL_M)
    gy = math.floor(y / _ROAD_GRID_CELL_M)
    checked_any = False
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            bucket = grid.get((gx + ox, gy + oy))
            if not bucket:
                continue
            checked_any = True
            for ax, ay, dx, dy, l2, inv_len, hw in bucket:
                t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
                cx, cy = ax + t * dx, ay + t * dy
                dist = math.hypot(x - cx, y - cy)
                if dist < hw + 0.6:
                    is_clear = False
                if dist < best_dist:
                    best_dist = dist
                    best_cx, best_cy = cx, cy
                    best_tx, best_ty = dx * inv_len, dy * inv_len
                    best_hw = hw
    if checked_any and best_dist <= _ROAD_GRID_CELL_M:
        return is_clear, best_dist, best_cx, best_cy, best_tx, best_ty, best_hw

    # Fallback when point is > 128 m from every road (preserves exact nearest-road result).
    for road in roads:
        pts = getattr(road, "points", None)
        if pts is None or len(pts) < 2:
            continue
        hw_attr = getattr(road, "half_width_m", None)
        if hw_attr is not None:
            hw = float(hw_attr)
        else:
            w_attr = float(getattr(road, "width_m", 0.0) or 0.0)
            hw = 0.5 * w_attr if w_attr > 0.0 else 3.5
        for k in range(len(pts) - 1):
            ax, ay = float(pts[k, 0]), float(pts[k, 1])
            bx, by = float(pts[k + 1, 0]), float(pts[k + 1, 1])
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 <= 1e-12:
                continue
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
            cx, cy = ax + t * dx, ay + t * dy
            dist = math.hypot(x - cx, y - cy)
            if dist < hw + 0.6:
                is_clear = False
            if dist < best_dist:
                seg_len = math.sqrt(l2)
                best_dist = dist
                best_cx, best_cy = cx, cy
                best_tx, best_ty = dx / seg_len, dy / seg_len
                best_hw = hw
    return is_clear, best_dist, best_cx, best_cy, best_tx, best_ty, best_hw


def _normalize_road_prop_placements(
    raw: (
        Sequence[dict[str, Any]]
        | Mapping[str, Sequence[Any]]
        | None
    ),
) -> dict[str, list[tuple[str, float, float, float | None]]]:
    """Normalize ``road_prop_placements`` into ``role -> [(key, x, y, yaw_rad), ...]``."""
    out: dict[str, list[tuple[str, float, float, float | None]]] = {}
    if not raw:
        return out
    if isinstance(raw, Mapping):
        for role_raw, items in raw.items():
            role = str(role_raw).strip().lower()
            if not role or not items:
                continue
            bucket = out.setdefault(role, [])
            for idx, item in enumerate(items):
                if isinstance(item, Mapping):
                    wx = float(item["x"])
                    wy = float(item["y"])
                    yaw = item.get("yaw_rad")
                    yaw_f = float(yaw) if yaw is not None else None
                    key = str(item.get("key") or item.get("id") or f"{role}_{idx}")
                    bucket.append((key, wx, wy, yaw_f))
                elif isinstance(item, (tuple, list)) and len(item) >= 3:
                    key = str(item[0])
                    wx = float(item[1])
                    wy = float(item[2])
                    yaw_f = float(item[3]) if len(item) >= 4 and item[3] is not None else None
                    bucket.append((key, wx, wy, yaw_f))
    else:
        for idx, item in enumerate(raw):
            if not isinstance(item, Mapping):
                continue
            role = str(item.get("role") or item.get("road_prop_role") or "").strip().lower()
            if not role:
                continue
            wx = float(item["x"])
            wy = float(item["y"])
            yaw = item.get("yaw_rad")
            yaw_f = float(yaw) if yaw is not None else None
            key = str(item.get("key") or item.get("id") or f"{role}_{idx}")
            out.setdefault(role, []).append((key, wx, wy, yaw_f))
    return out


def export_external_assets(
    manifest: AssetManifest,
    build: Any,
    *,
    level_id: str,
    level_dir: Path,
    projection: RegionProjection | None = None,
    footprints: Sequence[BuildingFootprint] = (),
    osm_data: OsmData | None = None,
    roads: Sequence[Any] = (),
    road_prop_placements: (
        Sequence[dict[str, Any]]
        | Mapping[str, Sequence[Any]]
        | None
    ) = None,
    cache_dir: Path | None = None,
    parent_group: str = "external_assets",
) -> tuple[list[dict[str, Any]], AssetExportStats]:
    """Import, cook, geo-pin, and export all enabled assets in ``manifest``."""
    stats = AssetExportStats()
    objects: list[dict[str, Any]] = []
    shapes_root = Path(level_dir) / "art" / "shapes" / "external"
    cache = ArtifactCache(cache_dir / "external_assets") if cache_dir is not None else None
    dedupe = _PlacementDedupe()
    norm_prop_placements = _normalize_road_prop_placements(road_prop_placements)
    replaced_roles_seen: set[str] = set()

    # Order geo_pinned first so hero overrides win duplicate suppression over DSF/rule batches
    mode_order = {"geo_pinned": 0, "osm_tag_rule": 1, "dsf_import": 2}
    ordered_entries = sorted(
        (e for e in manifest.assets if e.enabled),
        key=lambda e: (mode_order.get(e.placement.mode, 9), e.id),
    )

    for entry in ordered_entries:
        src_path = manifest.resolve_source_path(entry.source)
        if not src_path.is_file():
            if entry.optional:
                stats.assets_skipped_optional += 1
                stats.warnings.append(f"optional external asset {entry.id!r} missing: {src_path}")
                continue
            raise FileNotFoundError(f"external asset {entry.id!r} source missing: {src_path}")

        actual_sha, sha_verified = verify_source_sha256(src_path, entry.sha256)
        redist = _entry_is_redistributable(entry)
        if not redist:
            stats.redistributable = False

        mode = entry.placement.mode
        if mode == "geo_pinned":
            wxy = _entry_world_xy(entry, projection)
            if wxy is None:
                raise AssetManifestError(f"geo_pinned asset {entry.id!r} requires lon/lat or world_xy")
            wx, wy = wxy
            if not _in_terrain_bounds(build, wx, wy):
                stats.out_of_bounds_skipped += 1
                continue
            if not dedupe.allow(wx, wy, entry.id, entry.category, entry.placement.dedupe_radius_m):
                stats.duplicates_suppressed += 1
                continue

            ir = load_asset_ir(entry, src_path, manifest=manifest)
            yaw_rad, (sx, sy, sz) = _resolve_yaw_and_scale(entry, ir, wx, wy, footprints)
            if abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4 or abs(sz - 1.0) > 1e-4:
                scale_asset_ir(ir, sx, sy, sz)

            recenter_asset_ir(ir, anchor_xy="centroid", anchor_z="min")
            anchor_z, min_c = _compute_anchor_z(
                build,
                ir,
                wx,
                wy,
                yaw_rad,
                anchor=entry.placement.anchor,
                elevation_offset_m=entry.placement.elevation_offset_m,
            )
            eff_skirt = (
                max(entry.placement.foundation_skirt_m, (anchor_z - min_c) + 1.5)
                if entry.placement.foundation_skirt_m > 0.0 and entry.placement.anchor != "msl"
                else 0.0
            )
            shape_url, b_written, tex_meta = _prepare_and_write_beamng_shape(
                entry,
                ir,
                level_id=level_id,
                shapes_root=shapes_root,
                cache=cache,
                skirt_depth_m=eff_skirt,
            )
            has_col = ir.collision_proxy is not None and ir.collision_proxy.triangle_count > 0
            obj = _make_external_tsstatic(
                level_id,
                key=entry.id,
                shape_name=shape_url,
                x=wx,
                y=wy,
                z=anchor_z,
                yaw_rad=yaw_rad,
                parent=parent_group,
                has_collision=has_col,
                mesh_culling=entry.lod.mesh_culling,
            )
            objects.append(obj)
            stats.assets_loaded += 1
            stats.placements_emitted += 1
            stats.bytes_written += b_written
            stats.triangles_lod0 += ir.lods[0].triangle_count if ir.lods else ir.total_visual_triangles
            stats.triangles_collision += ir.collision_proxy.triangle_count if ir.collision_proxy else 0
            stats.provenance_records.append(
                AssetProvenanceRecord(
                    id=entry.id,
                    source_path=str(src_path),
                    format=ir.source_format,
                    license=entry.license,
                    redistributable=redist,
                    actual_sha256=actual_sha,
                    declared_sha256=entry.sha256,
                    sha256_verified=sha_verified,
                    author=entry.author,
                    source_uri=entry.source_uri,
                    placements=1,
                    textures=tex_meta,
                )
            )

        elif mode == "dsf_import":
            if projection is None:
                raise AssetManifestError(f"dsf_import asset {entry.id!r} requires RegionProjection")
            dsf_placements = parse_dsf_placements(src_path)
            scenery_root = src_path.parent
            while scenery_root.parent != scenery_root and scenery_root.name.lower() != "earth nav data":
                scenery_root = scenery_root.parent
            scenery_root = scenery_root.parent if scenery_root.name.lower() == "earth nav data" else src_path.parent

            compiled_shapes: dict[Path, tuple[str, bool, ExternalAssetIR, list[dict[str, Any]]]] = {}
            dsf_placed_count = 0
            all_tex_meta: list[dict[str, Any]] = []

            for p_idx, dp in enumerate(dsf_placements):
                if entry.placement.dsf_bbox_wgs84 is not None:
                    w, s, e, n = entry.placement.dsf_bbox_wgs84
                    if not (w <= dp.lon_deg <= e and s <= dp.lat_deg <= n):
                        continue
                if entry.placement.dsf_filter_defs and not any(
                    fnmatch.fnmatch(dp.resource_path.lower(), pat.lower())
                    or pat.lower() in dp.resource_path.lower()
                    for pat in entry.placement.dsf_filter_defs
                ):
                    continue

                rel_res = dp.resource_path.replace("\\", "/")
                obj_file = (scenery_root / rel_res).resolve()
                if not obj_file.is_file():
                    continue
                wx, wy = projection.geo_to_world(dp.lon_deg, dp.lat_deg)
                if not _in_terrain_bounds(build, wx, wy):
                    stats.out_of_bounds_skipped += 1
                    continue

                sub_id = f"{entry.id}_{re.sub(r'[^A-Za-z0-9_]+', '_', obj_file.stem)}"
                if not dedupe.allow(wx, wy, sub_id, entry.category, entry.placement.dedupe_radius_m):
                    stats.duplicates_suppressed += 1
                    continue

                if obj_file not in compiled_shapes:
                    sub_ir = parse_xplane_obj8(
                        obj_file,
                        asset_id=sub_id,
                        emissive_lit_suffix=entry.materials.emissive_lit_suffix,
                    )
                    sub_entry = ExternalAssetEntry(
                        id=sub_id,
                        source=str(obj_file),
                        format="xplane_obj8",
                        license=entry.license,
                        category=entry.category,
                        placement=entry.placement,
                        lod=entry.lod,
                        collision=entry.collision,
                        materials=entry.materials,
                    )
                    shape_url, b_written, tex_meta = _prepare_and_write_beamng_shape(
                        sub_entry,
                        sub_ir,
                        level_id=level_id,
                        shapes_root=shapes_root,
                        cache=cache,
                        skirt_depth_m=entry.placement.foundation_skirt_m,
                    )
                    has_col = sub_ir.collision_proxy is not None and sub_ir.collision_proxy.triangle_count > 0
                    compiled_shapes[obj_file] = (shape_url, has_col, sub_ir, tex_meta)
                    stats.bytes_written += b_written
                    stats.assets_loaded += 1
                    stats.triangles_lod0 += sub_ir.lods[0].triangle_count if sub_ir.lods else sub_ir.total_visual_triangles
                    stats.triangles_collision += (
                        sub_ir.collision_proxy.triangle_count if sub_ir.collision_proxy else 0
                    )
                    all_tex_meta.extend(tex_meta)

                shape_url, has_col, sub_ir, _ = compiled_shapes[obj_file]
                yaw_rad = dsf_heading_deg_to_beamng_yaw_rad(dp.heading_cw_deg)
                anchor_z, _ = _compute_anchor_z(
                    build,
                    sub_ir,
                    wx,
                    wy,
                    yaw_rad,
                    anchor=entry.placement.anchor,
                    elevation_offset_m=entry.placement.elevation_offset_m,
                )
                objects.append(
                    _make_external_tsstatic(
                        level_id,
                        key=f"{sub_id}_{p_idx}",
                        shape_name=shape_url,
                        x=wx,
                        y=wy,
                        z=anchor_z,
                        yaw_rad=yaw_rad,
                        parent=parent_group,
                        has_collision=has_col,
                        mesh_culling=entry.lod.mesh_culling,
                    )
                )
                dsf_placed_count += 1
                stats.placements_emitted += 1

            stats.provenance_records.append(
                AssetProvenanceRecord(
                    id=entry.id,
                    source_path=str(src_path),
                    format="dsf",
                    license=entry.license,
                    redistributable=redist,
                    actual_sha256=actual_sha,
                    declared_sha256=entry.sha256,
                    sha256_verified=sha_verified,
                    author=entry.author,
                    source_uri=entry.source_uri,
                    placements=dsf_placed_count,
                    textures=all_tex_meta,
                )
            )

        elif mode == "osm_tag_rule":
            selector = entry.placement.osm_selector
            targets = set(entry.placement.osm_targets or ("node", "way"))
            b_role = entry.placement.building_role
            r_role = entry.placement.road_prop_role
            matched_items: list[tuple[str, float, float, float | None, bool]] = []

            if b_role and footprints:
                for fp in footprints:
                    if str(getattr(fp, "klass", "")).strip().lower() == b_role:
                        cx, cy = fp.centroid
                        if _in_terrain_bounds(build, cx, cy):
                            _, _, obb_ang = compute_obb_2d(fp.ring[:, :2])
                            matched_items.append((f"b_{fp.osm_id}", cx, cy, obb_ang, False))

            if r_role:
                role_slots = norm_prop_placements.get(r_role)
                if role_slots:
                    for slot_key, wx, wy, yaw_opt in role_slots:
                        if not _in_terrain_bounds(build, wx, wy):
                            continue
                        if roads and r_role not in _CARRIAGEWAY_EXEMPT_ROLES:
                            clear, _, _, _, _, _, _ = _nearest_road_info(wx, wy, roads)
                            if not clear:
                                continue
                        yaw_use = yaw_opt
                        yaw_explicit = yaw_opt is not None
                        if r_role == "speed_bump" and yaw_use is None and roads:
                            _, d_rd, _, _, tx, ty, _ = _nearest_road_info(wx, wy, roads)
                            if math.isfinite(d_rd):
                                yaw_use = math.atan2(ty, tx) + 0.5 * math.pi
                                yaw_explicit = True
                        matched_items.append((slot_key, wx, wy, yaw_use, yaw_explicit))
                elif (
                    not selector
                    and r_role in _ROAD_PROP_ROLE_OSM_FALLBACKS
                    and osm_data is not None
                    and projection is not None
                ):
                    for fb_sel in _ROAD_PROP_ROLE_OSM_FALLBACKS[r_role]:
                        for nid, tags in osm_data.node_tags.items():
                            if all(tags.get(k) == v for k, v in fb_sel.items()):
                                ll = osm_data.nodes.get(nid)
                                if ll is not None:
                                    wx, wy = projection.geo_to_world(ll[0], ll[1])
                                    if not _in_terrain_bounds(build, wx, wy):
                                        continue
                                    yaw_fb: float | None = None
                                    yaw_fb_exp = False
                                    if roads and r_role not in _CARRIAGEWAY_EXEMPT_ROLES:
                                        clear, _, _, _, _, _, _ = _nearest_road_info(wx, wy, roads)
                                        if not clear:
                                            continue
                                    elif r_role == "speed_bump" and roads:
                                        _, d_rd, _, _, tx, ty, _ = _nearest_road_info(wx, wy, roads)
                                        if math.isfinite(d_rd):
                                            yaw_fb = math.atan2(ty, tx) + 0.5 * math.pi
                                            yaw_fb_exp = True
                                    matched_items.append((f"n_{nid}", wx, wy, yaw_fb, yaw_fb_exp))
                        for way in osm_data.ways:
                            if all(way.tags.get(k) == v for k, v in fb_sel.items()):
                                coords = osm_data.way_coords(way)
                                if not coords:
                                    continue
                                pts_w = np.array(
                                    [projection.geo_to_world(lon, lat) for lon, lat in coords],
                                    dtype=np.float64,
                                )
                                wx = float(pts_w[:, 0].mean())
                                wy = float(pts_w[:, 1].mean())
                                if not _in_terrain_bounds(build, wx, wy):
                                    continue
                                if roads and r_role not in _CARRIAGEWAY_EXEMPT_ROLES:
                                    clear, _, _, _, _, _, _ = _nearest_road_info(wx, wy, roads)
                                    if not clear:
                                        continue
                                obb_ang = None
                                if pts_w.shape[0] >= 3:
                                    _, _, obb_ang = compute_obb_2d(pts_w)
                                matched_items.append((f"w_{way.id}", wx, wy, obb_ang, False))

            if selector and (osm_data is not None and projection is not None):
                if "node" in targets:
                    for nid, tags in osm_data.node_tags.items():
                        if all(tags.get(k) == v for k, v in selector.items()):
                            ll = osm_data.nodes.get(nid)
                            if ll is not None:
                                wx, wy = projection.geo_to_world(ll[0], ll[1])
                                if _in_terrain_bounds(build, wx, wy):
                                    matched_items.append((str(nid), wx, wy, None, False))
                if "way" in targets:
                    for way in osm_data.ways:
                        if all(way.tags.get(k) == v for k, v in selector.items()):
                            coords = osm_data.way_coords(way)
                            if not coords:
                                continue
                            pts_w = np.array(
                                [projection.geo_to_world(lon, lat) for lon, lat in coords],
                                dtype=np.float64,
                            )
                            wx = float(pts_w[:, 0].mean())
                            wy = float(pts_w[:, 1].mean())
                            if not _in_terrain_bounds(build, wx, wy):
                                continue
                            obb_ang = None
                            if pts_w.shape[0] >= 3:
                                _, _, obb_ang = compute_obb_2d(pts_w)
                            matched_items.append((f"w_{way.id}", wx, wy, obb_ang, False))
            elif selector and (osm_data is None or projection is None) and not b_role and not r_role:
                stats.warnings.append(
                    f"osm_tag_rule asset {entry.id!r} skipped (osm_data or projection missing)"
                )
                continue

            if not matched_items:
                continue

            # Resolve variant pool (deterministic SHA-256 selection per matched item)
            variant_exprs = entry.variants if entry.variants else (entry.source,)
            compiled_variants: dict[int, tuple[str, bool, ExternalAssetIR, list[dict[str, Any]]]] = {}
            all_tex_meta: list[dict[str, Any]] = []
            rule_placed = 0

            for item_key, wx, wy, obb_ang, yaw_is_explicit in matched_items:
                if roads and r_role not in _CARRIAGEWAY_EXEMPT_ROLES:
                    clear, _, _, _, _, _, _ = _nearest_road_info(wx, wy, roads)
                    if not clear:
                        continue
                if not dedupe.allow(wx, wy, entry.id, entry.category, entry.placement.dedupe_radius_m):
                    stats.duplicates_suppressed += 1
                    continue

                v_idx = select_variant_index(
                    item_key, len(variant_exprs), seed=entry.placement.variant_seed
                )
                if v_idx not in compiled_variants:
                    v_path = manifest.resolve_source_path(variant_exprs[v_idx])
                    if not v_path.is_file():
                        if entry.optional:
                            stats.assets_skipped_optional += 1
                            stats.warnings.append(
                                f"optional variant {entry.id!r}[{v_idx}] missing: {v_path}"
                            )
                            continue
                        raise FileNotFoundError(
                            f"external asset {entry.id!r} variant {v_idx} missing: {v_path}"
                        )
                    v_id = entry.id if len(variant_exprs) == 1 else f"{entry.id}_v{v_idx}"
                    v_ir = load_asset_ir(
                        ExternalAssetEntry(
                            id=v_id,
                            source=variant_exprs[v_idx],
                            format=entry.format,
                            license=entry.license,
                            category=entry.category,
                            allow_redistribute=entry.allow_redistribute,
                            placement=entry.placement,
                            lod=entry.lod,
                            collision=entry.collision,
                            materials=entry.materials,
                        ),
                        v_path,
                        manifest=manifest,
                    )
                    shape_url, b_written, tex_meta = _prepare_and_write_beamng_shape(
                        entry,
                        v_ir,
                        level_id=level_id,
                        shapes_root=shapes_root,
                        cache=cache,
                        skirt_depth_m=0.0,
                    )
                    has_col = v_ir.collision_proxy is not None and v_ir.collision_proxy.triangle_count > 0
                    compiled_variants[v_idx] = (shape_url, has_col, v_ir, tex_meta)
                    stats.assets_loaded += 1
                    stats.bytes_written += b_written
                    stats.triangles_lod0 += (
                        v_ir.lods[0].triangle_count if v_ir.lods else v_ir.total_visual_triangles
                    )
                    stats.triangles_collision += (
                        v_ir.collision_proxy.triangle_count if v_ir.collision_proxy else 0
                    )
                    all_tex_meta.extend(tex_meta)

                shape_url, has_col, _v_ir, _ = compiled_variants[v_idx]
                yaw_rad = 0.0
                if yaw_is_explicit and obb_ang is not None:
                    yaw_rad = float(obb_ang)
                    if isinstance(entry.placement.yaw_deg, (int, float)):
                        yaw_rad += math.radians(float(entry.placement.yaw_deg))
                elif entry.placement.yaw_deg == "auto_osm_obb" and obb_ang is not None:
                    yaw_rad = obb_ang
                elif isinstance(entry.placement.yaw_deg, (int, float)) and entry.placement.yaw_deg != 0.0:
                    yaw_rad = math.radians(float(entry.placement.yaw_deg))
                elif entry.placement.yaw_deg == "road_inward" and roads:
                    best_d2 = math.inf
                    for road in roads:
                        pts = getattr(road, "points", None)
                        if pts is None or len(pts) < 2:
                            continue
                        for k in range(len(pts) - 1):
                            ax, ay = float(pts[k, 0]), float(pts[k, 1])
                            bx, by = float(pts[k + 1, 0]), float(pts[k + 1, 1])
                            dx, dy = bx - ax, by - ay
                            l2 = dx * dx + dy * dy
                            t = (
                                max(0.0, min(1.0, ((wx - ax) * dx + (wy - ay) * dy) / l2))
                                if l2 > 0
                                else 0.0
                            )
                            cx, cy = ax + t * dx, ay + t * dy
                            d2 = (cx - wx) ** 2 + (cy - wy) ** 2
                            if d2 < best_d2:
                                best_d2 = d2
                                yaw_rad = math.atan2(cy - wy, cx - wx)
                gz = _sample_ground(build, wx, wy) + entry.placement.elevation_offset_m
                objects.append(
                    _make_external_tsstatic(
                        level_id,
                        key=f"{entry.id}_{item_key}",
                        shape_name=shape_url,
                        x=wx,
                        y=wy,
                        z=gz,
                        yaw_rad=yaw_rad,
                        parent=parent_group,
                        has_collision=has_col,
                        mesh_culling=entry.lod.mesh_culling,
                    )
                )
                rule_placed += 1
                stats.placements_emitted += 1
                if r_role:
                    if r_role not in replaced_roles_seen:
                        replaced_roles_seen.add(r_role)
                        stats.replaced_road_prop_roles.append(r_role)
                    stats.replaced_road_prop_slots.append(
                        {"role": r_role, "key": item_key, "x": wx, "y": wy, "asset_id": entry.id}
                    )

            stats.provenance_records.append(
                AssetProvenanceRecord(
                    id=entry.id,
                    source_path=str(src_path),
                    format=(
                        next(iter(compiled_variants.values()))[2].source_format
                        if compiled_variants
                        else _detect_format(entry.format, src_path)
                    ),
                    license=entry.license,
                    redistributable=redist,
                    actual_sha256=actual_sha,
                    declared_sha256=entry.sha256,
                    sha256_verified=sha_verified,
                    author=entry.author,
                    source_uri=entry.source_uri,
                    placements=rule_placed,
                    textures=all_tex_meta,
                )
            )
        else:
            raise AssetManifestError(f"asset {entry.id!r}: unsupported placement mode {mode!r}")

    return objects, stats
