"""Acquire OSM for one level and report the footprint actually covered."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from shapely import box, union_all
from shapely.errors import GEOSException
from shapely.geometry import mapping, shape

from ivanovo2beam.config import ConfigError
from ivanovo2beam.gis.projection import BBox
from ivanovo2beam.osm import cache_paths, fetch_overpass, parse_osm, read_cache_meta
from ivanovo2beam.osm.fetch import OverpassBudgetExceeded, default_query
from ivanovo2beam.osm.merge import merge_osm_data, osm_bbox_tiles
from ivanovo2beam.osm.pbf import parse_osm_pbf
from ivanovo2beam.osm.types import OsmData, OsmParseError, OverpassError
from ivanovo2beam.provenance import compute_file_sha256

if TYPE_CHECKING:
    from collections.abc import Callable


class IncompleteOsmCoverage(ConfigError):
    """Strict acquisition failed; retain the machine-readable gap report."""

    def __init__(self, coverage: dict[str, Any], tiles: list[dict[str, Any]]) -> None:
        super().__init__("OSM coverage is incomplete")
        self.report = {"coverage": coverage, "tile_status": tiles}


def _coverage(target: Any, footprints: list[Any], sources: list[dict[str, Any]]) -> dict[str, Any]:
    missing = target.difference(union_all(footprints))
    return {
        "complete": missing.is_empty,
        "requested_bbox": list(target.bounds),
        "uncovered": None if missing.is_empty else mapping(missing),
        "sources": sources,
    }


def _outward_tile(bounds: tuple[float, float, float, float]) -> BBox:
    # Overpass sends six decimal places. Round outwards so the queried grid
    # really covers the requested extent, including its outer edges.
    west, south, east, north = bounds
    return BBox(
        math.floor(west * 1_000_000) / 1_000_000,
        math.floor(south * 1_000_000) / 1_000_000,
        math.ceil(east * 1_000_000) / 1_000_000,
        math.ceil(north * 1_000_000) / 1_000_000,
    )


def _pbf_source(path: Path, target: Any) -> tuple[dict[str, Any], list[Any]]:
    digest = compute_file_sha256(path)
    record: dict[str, Any] = {"kind": "pbf", "file": path.name, "sha256": digest}
    sidecar = path.with_suffix(path.suffix + ".coverage.json")
    if not sidecar.is_file():
        return record, []
    sidecar_bytes = sidecar.read_bytes()
    metadata = json.loads(sidecar_bytes)
    if not isinstance(metadata, dict) or metadata.get("sha256") != digest:
        raise ValueError(f"{sidecar.name}: SHA-256 does not match the PBF")
    provider, snapshot = metadata.get("provider"), metadata.get("snapshot")
    if (
        not isinstance(provider, str)
        or not provider.strip()
        or not isinstance(snapshot, str)
        or not snapshot.strip()
    ):
        raise ValueError(f"{sidecar.name}: provider and snapshot are required")
    geometry = metadata.get("coverage")
    if not isinstance(geometry, dict) or geometry.get("type") not in {"Polygon", "MultiPolygon"}:
        raise ValueError(f"{sidecar.name}: coverage must be a WGS84 GeoJSON Polygon or MultiPolygon")
    footprint = shape(geometry)
    if footprint.is_empty or not footprint.is_valid or footprint.has_z or getattr(footprint, "has_m", False):
        raise ValueError(f"{sidecar.name}: invalid 2D coverage geometry")
    BBox.from_config(footprint.bounds)  # Reject coordinates outside lon/lat bounds.
    record.update(
        {
            "provider": provider,
            "snapshot": snapshot,
            "bbox": list(footprint.bounds),
            "coverage_sha256": hashlib.sha256(sidecar_bytes).hexdigest(),
        }
    )
    return record, [footprint.intersection(target)]


def _load_pbf(path: Path, bbox: BBox, target: Any) -> tuple[OsmData, dict[str, Any]]:
    source, footprints = _pbf_source(path, target)
    data = parse_osm_pbf(path, bbox=bbox)
    # PBF parsers may retain a small border margin. A file with no nodes in
    # the requested area cannot stand in for that area's data.
    if not any(bbox.contains(lon, lat) for lon, lat in data.nodes.values()):
        raise ValueError("the PBF has no nodes in the requested area")
    report = _coverage(target, footprints, [source])
    report["basis"] = "declared_pbf_polygon" if footprints else "unverified_pbf"
    return data, report


def _cached_tiles(cache: Path, target: Any) -> list[tuple[Path, BBox, dict[str, Any]]]:
    """Index overlapping extracts from the default query, not arbitrary XML."""
    entries = []
    for path in sorted(cache.glob("*.osm")):
        meta = read_cache_meta(path)
        request = meta.get("request") if meta else None
        if not isinstance(request, dict):
            continue
        try:
            tile = BBox.from_config(request["bbox"])
            if request.get("query") != default_query(tile):
                continue
            # The wire query rounds to six decimals irrespective of the bbox
            # stored in old sidecars.
            actual = BBox.from_config([round(x, 6) for x in tile.as_tuple()])
        except (KeyError, TypeError, ValueError):
            continue
        if box(*actual.as_tuple()).intersects(target):
            entries.append((path, actual, meta))
    return entries


def _load_xml(path: Path, tile: BBox, meta: dict[str, Any]) -> tuple[OsmData, dict[str, Any]]:
    digest = compute_file_sha256(path)
    req = meta.get("request")
    provenance = meta.get("provenance")
    snapshot = provenance.get("osm_base") if isinstance(provenance, dict) else None
    if not isinstance(req, dict) or req.get("query") != default_query(tile) or meta.get("sha256") != digest:
        raise ValueError("cache metadata does not match the default tile query and SHA-256")
    data = parse_osm(path, strict=True)
    return data, {
        "kind": "overpass",
        "file": path.name,
        "bbox": list(tile.as_tuple()),
        "sha256": digest,
        "provider": "Overpass",
        "snapshot": snapshot or meta.get("fetched_utc"),
    }


def fetch_level_osm(
    config: Any,
    bbox: BBox,
    *,
    tile_km: float = 1.5,
    budget_s: float = 240.0,
    progress: Callable[[float, str], None] | None = None,
    force: bool = False,
    pbf_path: Path | None = None,
    require_complete: bool = False,
) -> tuple[OsmData, dict[str, Any]]:
    """Prefer a usable local extract, or resume a tiled Overpass acquisition.

    A PBF bbox/envelope is not proof of coverage. Strict mode accepts an
    explicitly selected PBF only with a matching provider polygon sidecar,
    or successful default Overpass queries whose union covers the target.
    The network budget is shared by the first pass and one retry pass.
    """
    if not math.isfinite(budget_s) or budget_s < 0:
        raise ConfigError("OSM budget must be a finite nonnegative number")
    if not math.isfinite(tile_km) or tile_km <= 0:
        raise ConfigError("OSM tile size must be a finite positive number")
    started = time.monotonic()
    target = box(*bbox.as_tuple())
    cache = config.cache_path("osm")
    candidates = []
    if pbf_path is not None:
        candidates = [pbf_path]
    elif not force and not require_complete:
        candidates = sorted(
            cache.glob("*.osm.pbf"),
            key=lambda path: (not path.with_suffix(path.suffix + ".coverage.json").is_file(), path.name),
        )
    rejected_pbf = []
    for candidate in candidates:
        try:
            if progress:
                progress(0.05, f"checking OSM PBF {candidate.name}")
            data, coverage = _load_pbf(candidate, bbox, target)
            if not coverage["complete"] and (require_complete or coverage["basis"] != "unverified_pbf"):
                raise ValueError(
                    "provider polygon does not cover the requested area, or the coverage sidecar is missing"
                )
        except (OSError, ValueError, TypeError, KeyError, GEOSException, OsmParseError) as exc:
            if pbf_path is not None:
                raise ConfigError(f"OSM PBF {candidate.name}: {exc}") from exc
            rejected_pbf.append({"file": candidate.name, "reason": str(exc)})
            continue
        elapsed = round(time.monotonic() - started, 1)
        return data, {
            "source": str(candidate),
            "load_seconds": elapsed,
            "fetch_seconds": elapsed,
            "tiles_requested": 1,
            "tiles_succeeded": 1,
            "tiles_failed": 0,
            "tiles_skipped": 0,
            "budget_exhausted": False,
            "merge": {},
            "merge_summary": f"loaded {candidate.name}",
            "coverage": coverage,
            "pbf_rejected": rejected_pbf,
        }

    tiles = [_outward_tile(b) for b in osm_bbox_tiles(*bbox.as_tuple(), tile_km=tile_km)]
    target_tiles = [box(*tile.as_tuple()).intersection(target) for tile in tiles]
    records = [{"bbox": list(t.as_tuple()), "status": "skipped"} for t in tiles]
    extracts: dict[Path, OsmData] = {}
    sources: dict[Path, dict[str, Any]] = {}
    footprints: dict[Path, Any] = {}
    corrupt: set[Path] = set()

    def accept(path: Path, tile: BBox, meta: dict[str, Any]) -> None:
        data, source = _load_xml(path, tile, meta)
        extracts[path], sources[path] = data, source
        footprints[path] = box(*tile.as_tuple())

    if not force:
        for path, tile, meta in _cached_tiles(cache, target):
            try:
                accept(path, tile, meta)
            except (OSError, ValueError, OsmParseError):
                corrupt.add(path)

    covered = union_all(list(footprints.values()))
    pending = []
    for i, tile in enumerate(tiles):
        exact_path, _ = cache_paths(cache, tile)
        if covered.covers(target_tiles[i]):
            records[i]["status"] = "cached"
        else:
            if exact_path in corrupt or (not force and exact_path.is_file() and exact_path not in extracts):
                records[i]["status"] = "corrupt"
            pending.append(i)

    timed_out = False
    errors = []
    deadline = time.monotonic() + budget_s
    cooldowns: dict[str, float] = {}
    for _ in range(2):
        retry = []
        for i in pending:
            tile = tiles[i]
            exact_path, _ = cache_paths(cache, tile)
            if covered.covers(target_tiles[i]):
                if records[i]["status"] != "downloaded":
                    records[i]["status"] = "cached"
                continue
            if time.monotonic() >= deadline:
                timed_out = True
                break
            if progress:
                progress(0.05 + 0.25 * i / len(tiles), f"OSM tile {i + 1}/{len(tiles)}")
            try:
                path = fetch_overpass(
                    tile,
                    cache,
                    force=force or exact_path.is_file(),
                    deadline=deadline,
                    cooldowns=cooldowns,
                )
                accept(path, tile, read_cache_meta(path) or {})
            except OverpassBudgetExceeded:
                timed_out = True
                break
            except OverpassError as exc:
                records[i]["status"] = "failed"
                errors.append(str(exc))
                retry.append(i)
                continue
            except (OSError, ValueError, OsmParseError) as exc:
                records[i]["status"] = "corrupt"
                errors.append(str(exc))
                retry.append(i)
                continue
            records[i]["status"] = "downloaded"
            covered = covered.union(footprints[path])
        if timed_out or not retry:
            break
        pending = retry

    # Later overlapping loads can cover a tile even if its own download failed.
    for i, entry in enumerate(records):
        if covered.covers(target_tiles[i]) and entry["status"] in {"failed", "corrupt", "skipped"}:
            entry["covered_by_overlap"] = True

    # Freeze input order across a cold run, a resumed run, and cache-only
    # replay. Overlap conflicts are resolved in source order by merge_osm_data.
    ordered = sorted(extracts)
    coverage = _coverage(target, [footprints[path] for path in ordered], [sources[path] for path in ordered])
    coverage["basis"] = "overpass_query_footprints"
    if require_complete and not coverage["complete"]:
        raise IncompleteOsmCoverage(coverage, records)
    if not extracts:
        first = errors[0] if errors else "no valid cache and no time left for network requests"
        raise ConfigError(f"no usable OSM tiles for the requested area: {first}")

    merged, report = merge_osm_data([extracts[path] for path in ordered])
    return merged, {
        "tiles_requested": len(tiles),
        "tiles_succeeded": sum(covered.covers(tile) for tile in target_tiles),
        "tiles_failed": sum(
            e["status"] in {"failed", "corrupt"} and not e.get("covered_by_overlap") for e in records
        ),
        "tiles_skipped": sum(e["status"] == "skipped" and not e.get("covered_by_overlap") for e in records),
        "budget_exhausted": timed_out,
        "fetch_seconds": round(time.monotonic() - started, 1),
        "merge": report.as_dict(),
        "merge_summary": report.describe(),
        "coverage": coverage,
        "tile_status": records,
        "pbf_rejected": rejected_pbf,
    }
