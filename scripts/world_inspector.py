#!/usr/bin/env python3
"""RusNG Offline Interactive HTML/Leaflet World Inspector & Override Round-Trip Tool.

Generates a self-contained HTML viewer overlaying a built BeamNG level's intermediate
representations and exported scene artifacts onto standard browser-loaded OpenStreetMap
and optional Esri World Imagery tiles:

- **Zero commercial tile scraping or embedding**: No proprietary tiles or street-level
  panoramas are downloaded or bundled. External click-to-open links for Mapillary,
  Wikimedia Commons, Yandex Panoramas, and Google Street View open directly in the
  user's browser at ``(lat, lon)`` strictly for human visual verification.
- **Toggleable GeoJSON layers**:
  1. Road network (colored by highway class, lane-scaled width, one-way arrows)
  2. Railways (1520 mm gauge, electrified status, bridges, level crossings, platforms)
  3. Fuel stations (AZS) & POIs (spawn points, signals, streets, ``world_features.json``)
  4. Active persistent overrides & affected ``(ix, iy)`` rebuild chunk boxes
  5. Detected defects & low-confidence flags (e.g. ``Z=0`` rail warnings, steep grade
     spikes, ``>2048 m`` DecalRoad spans, ``confidence < 0.75`` features)
- **Round-trip "Copy Override YAML"**: Clicking any feature (or any map coordinate)
  opens an inspector popup showing ``osm_id``, ``stable_id``, WGS84 + metric world
  coordinates, tags, provenance ``source``/``license``, external panorama links, and
  a one-click **"Copy Override YAML"** generator compatible with
  ``configs/overrides/<level_id>.yaml`` (:class:`ivanovo2beam.overrides.OverrideStore`).

Usage::

    python scripts/world_inspector.py \\
        --level-dir build/levels/ivanovo_city_slice \\
        --config configs/ivanovo_city_slice.yaml \\
        --out build/inspector/ivanovo_city_slice_inspector.html

    python scripts/world_inspector.py \\
        --config configs/ivanovo_city_slice.yaml \\
        --export-template-overrides configs/overrides/ivanovo_city_slice.yaml
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Ensure ``src/`` is importable when running ``python scripts/world_inspector.py`` directly.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ivanovo2beam.config import ProjectConfig  # noqa: E402
from ivanovo2beam.gis.projection import RegionProjection  # noqa: E402
from ivanovo2beam.overrides import (  # noqa: E402
    ALLOWED_SOURCES,
    OVERRIDE_SCHEMA_VERSION,
    OverrideEntry,
    OverrideStore,
)

_WAY_ID_RE = re.compile(r"way(-?\d+)")
_FUEL_ID_RE = re.compile(r"rusng_fuel_(n?)(\d+)")


# --------------------------------------------------------------------------- #
# External Visual-Comparison URL Builders (Browser-Only, Zero Scraping)
# --------------------------------------------------------------------------- #


def build_external_panorama_links(lat: float, lon: float) -> dict[str, str]:
    """Build external browser links at WGS84 ``(lat, lon)`` for visual comparison only."""
    return {
        "mapillary": f"https://www.mapillary.com/app/?lat={lat:.6f}&lng={lon:.6f}&z=17",
        "wikimedia_commons": (
            f"https://commons.wikimedia.org/wiki/Special:Nearby#/coord/{lat:.6f},{lon:.6f}"
        ),
        "yandex_panoramas": (
            f"https://yandex.ru/maps/?ll={lon:.6f}%2C{lat:.6f}&z=18&l=stv%2Csta"
            f"&panorama%5Bpoint%5D={lon:.6f}%2C{lat:.6f}"
        ),
        "google_street_view": (
            f"https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={lat:.6f},{lon:.6f}"
        ),
        "openstreetmap": f"https://www.openstreetmap.org/?mlat={lat:.6f}&mlon={lon:.6f}#map=18/{lat:.6f}/{lon:.6f}",
    }


# --------------------------------------------------------------------------- #
# JSON / NDJSON Scene Artifact Readers
# --------------------------------------------------------------------------- #


def _read_json_optional(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_ndjson_items(path: Path) -> list[dict[str, Any]]:
    """Read a BeamNG ``items.level.json`` file (NDJSON lines or JSON array)."""
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return []
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            return [row for row in parsed if isinstance(row, dict)] if isinstance(parsed, list) else []
        except ValueError:
            return []
    items: list[dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                items.append(obj)
        except ValueError:
            continue
    return items


def _collect_all_scene_items(level_dir: Path) -> list[dict[str, Any]]:
    """Gather all BeamNG SceneTree ``items.level.json`` entries under ``level_dir``."""
    files: list[Path] = []
    root_items = level_dir / "items.level.json"
    if root_items.is_file():
        files.append(root_items)
    main_dir = level_dir / "main"
    if main_dir.is_dir():
        files.extend(sorted(main_dir.rglob("items.level.json")))
    out: list[dict[str, Any]] = []
    for fp in files:
        out.extend(_read_ndjson_items(fp))
    return out


def _chunk_key(wx: float, wy: float, chunk_size_m: float) -> list[int]:
    return [math.floor(wx / chunk_size_m), math.floor(wy / chunk_size_m)]


def _parse_way_osm_id(text: str | None) -> int | None:
    if not text:
        return None
    m = _WAY_ID_RE.search(str(text))
    return int(m.group(1)) if m else None


def _infer_road_class(
    *,
    explicit_class: str | None,
    material: str,
    lanes: int,
    speed_kph: float,
    drivability: float,
) -> str:
    if explicit_class:
        return explicit_class.strip().lower()
    mat_l = material.lower()
    if "dirt" in mat_l or "gravel" in mat_l:
        return "track"
    if "invisible" in mat_l or drivability <= 0.1:
        return "footway"
    if speed_kph >= 105.0:
        return "motorway"
    if speed_kph >= 85.0 and lanes >= 4:
        return "trunk"
    if speed_kph >= 80.0 or lanes >= 4:
        return "primary"
    if lanes >= 3 or speed_kph >= 65.0:
        return "secondary"
    if speed_kph <= 25.0:
        return "service"
    return "residential"


def _make_feature(
    *,
    geometry: dict[str, Any],
    feature_id: str,
    name: str,
    target_kind: str,
    layer: str,
    lon: float,
    lat: float,
    world_xy: tuple[float, float],
    chunk_size_m: float,
    world_z: float | None = None,
    osm_id: int | None = None,
    stable_id: str | None = None,
    source: str = "osm",
    license_str: str = "ODbL-1.0",
    confidence: float = 1.0,
    tags: Mapping[str, Any] | None = None,
    extra_props: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    props: dict[str, Any] = {
        "feature_id": feature_id,
        "name": name,
        "target_kind": target_kind,
        "layer": layer,
        "osm_id": osm_id,
        "stable_id": stable_id,
        "lon": round(float(lon), 7),
        "lat": round(float(lat), 7),
        "world_xy": [round(float(world_xy[0]), 2), round(float(world_xy[1]), 2)],
        "world_z": (None if world_z is None else round(float(world_z), 2)),
        "chunk_key": _chunk_key(world_xy[0], world_xy[1], chunk_size_m),
        "source": source,
        "license": license_str,
        "confidence": round(float(confidence), 3),
        "tags": dict(tags or {}),
    }
    if extra_props:
        props.update(extra_props)
    return {
        "type": "Feature",
        "geometry": geometry,
        "properties": props,
    }


# --------------------------------------------------------------------------- #
# Layer Extraction From Level Directory & OverrideStore
# --------------------------------------------------------------------------- #


def collect_inspector_data(
    level_dir: Path | None,
    config: ProjectConfig,
    *,
    store: OverrideStore | None = None,
    chunk_size_m: float | None = None,
) -> dict[str, Any]:
    """Build GeoJSON layer collections and metadata from ``level_dir`` and ``store``."""
    projection = config.projection
    level_id = config.level.id if config.level is not None else (level_dir.name if level_dir else config.region_id)
    eff_chunk_m = float(chunk_size_m if chunk_size_m is not None else getattr(config, "buildings_chunk_size_m", 500.0))
    eff_store = store if store is not None else OverrideStore.load_for_level(config.root, level_id, projection=projection)

    roads_features: list[dict[str, Any]] = []
    railways_features: list[dict[str, Any]] = []
    azs_poi_features: list[dict[str, Any]] = []
    override_features: list[dict[str, Any]] = []
    chunk_features: list[dict[str, Any]] = []
    defect_features: list[dict[str, Any]] = []
    discovered_artifacts: list[str] = []

    road_z_samples: list[float] = []

    if level_dir is not None and level_dir.is_dir():
        # 1. Provenance / Manifest / Attribution
        attribution = _read_json_optional(level_dir / "attribution.json")
        if attribution is not None:
            discovered_artifacts.append("attribution.json")
        manifest_doc = _read_json_optional(level_dir / "manifest.json")
        if manifest_doc is not None:
            discovered_artifacts.append("manifest.json")

        # 2. Map Index (rusng_map_index.json)
        way_class_hints: dict[int, str] = {}
        way_name_hints: dict[int, str] = {}
        map_index = _read_json_optional(level_dir / "rusng_map_index.json")
        if isinstance(map_index, dict):
            discovered_artifacts.append("rusng_map_index.json")
            for st in map_index.get("streets") or map_index.get("roads") or ():
                if not isinstance(st, dict):
                    continue
                oid = st.get("osm_id")
                if oid is not None:
                    if st.get("highway") or st.get("road_class") or st.get("role"):
                        way_class_hints[int(oid)] = str(st.get("highway") or st.get("road_class") or st.get("role"))
                    if st.get("name") or st.get("street_name"):
                        way_name_hints[int(oid)] = str(st.get("name") or st.get("street_name"))
            for poi in map_index.get("pois") or map_index.get("settlements") or ():
                if not isinstance(poi, dict):
                    continue
                wxy_raw = poi.get("world_xy") or poi.get("midpoint_xy") or poi.get("position")
                if isinstance(wxy_raw, Sequence) and len(wxy_raw) >= 2:
                    wx, wy = float(wxy_raw[0]), float(wxy_raw[1])
                    lon, lat = projection.world_to_geo(wx, wy)
                elif poi.get("lon") is not None and poi.get("lat") is not None:
                    lon, lat = float(poi["lon"]), float(poi["lat"])
                    wx, wy = projection.geo_to_world(lon, lat)
                else:
                    continue
                pname = str(poi.get("name") or poi.get("settlement_name") or poi.get("id") or "Map POI")
                azs_poi_features.append(
                    _make_feature(
                        geometry={"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                        feature_id=f"map_poi_{len(azs_poi_features)}",
                        name=pname,
                        target_kind="sign",
                        layer="azs_pois",
                        lon=lon,
                        lat=lat,
                        world_xy=(wx, wy),
                        chunk_size_m=eff_chunk_m,
                        osm_id=(None if poi.get("osm_id") is None else int(poi["osm_id"])),
                        stable_id=(None if poi.get("stable_id") is None else str(poi["stable_id"])),
                        tags={k: v for k, v in poi.items() if k not in {"world_xy", "position"}},
                        extra_props={"poi_kind": str(poi.get("category") or poi.get("kind") or "poi")},
                    )
                )

        # 3. Navigation Graph (rusng_navigation.json)
        nav_doc = _read_json_optional(level_dir / "rusng_navigation.json")
        nav_edges_added = 0
        if isinstance(nav_doc, dict):
            discovered_artifacts.append("rusng_navigation.json")
            raw_nodes = nav_doc.get("nodes") or {}
            node_xy: dict[str, tuple[float, float, float]] = {}
            if isinstance(raw_nodes, dict):
                for nid, ndata in raw_nodes.items():
                    if isinstance(ndata, dict):
                        pos = ndata.get("pos") or ndata.get("position") or ndata.get("xy")
                        if isinstance(pos, Sequence) and len(pos) >= 2:
                            pz = float(pos[2]) if len(pos) >= 3 else 0.0
                            node_xy[str(nid)] = (float(pos[0]), float(pos[1]), pz)
                            # Support inline links dict inside BeamNG navgraph nodes
                            links = ndata.get("links")
                            if isinstance(links, dict):
                                for dst_id, ldata in links.items():
                                    if not isinstance(ldata, dict):
                                        continue
                                    nav_doc.setdefault("_inline_edges", []).append(
                                        {"from": str(nid), "to": str(dst_id), **ldata}
                                    )
            elif isinstance(raw_nodes, list):
                for ndata in raw_nodes:
                    if isinstance(ndata, dict) and "id" in ndata:
                        pos = ndata.get("pos") or ndata.get("position") or [ndata.get("x", 0.0), ndata.get("y", 0.0), ndata.get("z", 0.0)]
                        if isinstance(pos, Sequence) and len(pos) >= 2:
                            node_xy[str(ndata["id"])] = (float(pos[0]), float(pos[1]), float(pos[2]) if len(pos) >= 3 else 0.0)

            edge_list = list(nav_doc.get("edges") or nav_doc.get("segments") or nav_doc.get("_inline_edges") or ())
            for idx, edge in enumerate(edge_list):
                if not isinstance(edge, dict):
                    continue
                pts_w: list[tuple[float, float, float]] = []
                if isinstance(edge.get("points"), Sequence) and len(edge["points"]) >= 2:
                    for p in edge["points"]:
                        pts_w.append((float(p[0]), float(p[1]), float(p[2]) if len(p) >= 3 else 0.0))
                else:
                    u = str(edge.get("from") or edge.get("u") or "")
                    v = str(edge.get("to") or edge.get("v") or "")
                    if u in node_xy and v in node_xy:
                        pts_w = [node_xy[u], node_xy[v]]
                if len(pts_w) < 2:
                    continue
                coords_geo = []
                for wx, wy, _wz in pts_w:
                    glon, glat = projection.world_to_geo(wx, wy)
                    coords_geo.append([round(glon, 7), round(glat, 7)])
                mid = pts_w[len(pts_w) // 2]
                mlon, mlat = projection.world_to_geo(mid[0], mid[1])
                oid = edge.get("osm_id")
                if oid is None:
                    oid = _parse_way_osm_id(str(edge.get("segment_id") or edge.get("way_id") or edge.get("id") or ""))
                else:
                    oid = int(oid)
                oneway = bool(edge.get("oneWay", edge.get("oneway", True)))
                lanes = int(edge.get("lanes", 1))
                spd_ms = float(edge.get("speedLimit", 16.67))
                spd_kph = round(spd_ms * 3.6, 1) if spd_ms <= 45.0 else round(spd_ms, 1)
                rclass = _infer_road_class(
                    explicit_class=str(edge.get("highway") or (way_class_hints.get(oid) if oid else "") or "") or None,
                    material=str(edge.get("surface", "asphalt")),
                    lanes=lanes,
                    speed_kph=spd_kph,
                    drivability=float(edge.get("drivability", 1.0)),
                )
                rname = str(edge.get("name") or (way_name_hints.get(oid) if oid else "") or f"NavEdge #{idx}")
                roads_features.append(
                    _make_feature(
                        geometry={"type": "LineString", "coordinates": coords_geo},
                        feature_id=f"nav_edge_{idx}",
                        name=rname,
                        target_kind="road",
                        layer="roads",
                        lon=mlon,
                        lat=mlat,
                        world_xy=(mid[0], mid[1]),
                        world_z=mid[2],
                        chunk_size_m=eff_chunk_m,
                        osm_id=oid,
                        stable_id=str(edge.get("id") or edge.get("segment_id") or f"nav:{idx}"),
                        tags={
                            "highway": rclass,
                            "lanes": lanes,
                            "oneway": oneway,
                            "speed_kph": spd_kph,
                            "drivability": float(edge.get("drivability", 1.0)),
                            "source_artifact": "rusng_navigation.json",
                        },
                        extra_props={
                            "road_class": rclass,
                            "oneway": oneway,
                            "lanes": lanes,
                        },
                    )
                )
                nav_edges_added += 1

        # 4. SceneTree items.level.json (DecalRoads, Fuel Areas/Icons, Spawns, Bridges)
        scene_items = _collect_all_scene_items(level_dir)
        if scene_items:
            discovered_artifacts.append("items.level.json")

        scene_positions_by_name: dict[str, tuple[float, float, float]] = {}
        for item in scene_items:
            iname = str(item.get("name") or "")
            pos = item.get("position")
            if iname and isinstance(pos, Sequence) and len(pos) >= 2:
                scene_positions_by_name[iname] = (
                    float(pos[0]),
                    float(pos[1]),
                    float(pos[2]) if len(pos) >= 3 else 0.0,
                )

            cls_name = item.get("class")
            if cls_name == "DecalRoad":
                nodes = item.get("nodes") or []
                if len(nodes) < 2:
                    continue
                mat = str(item.get("material") or "")
                driv_val = float(item.get("drivability", 1.0))
                is_marking = (
                    "_mark_" in iname
                    or mat.startswith(("m_line_", "m_marking_", "m_road_asphalt_edge"))
                    or "trackwear" in mat
                    or "patch" in mat
                    or "crack" in mat
                    or driv_val < 0.0
                )

                # Compute 3D polyline length & max segment grade for defect detection
                seg_len_m = 0.0
                max_seg_grade = 0.0
                for i in range(len(nodes) - 1):
                    dx = float(nodes[i + 1][0]) - float(nodes[i][0])
                    dy = float(nodes[i + 1][1]) - float(nodes[i][1])
                    dz = float(nodes[i + 1][2]) - float(nodes[i][2])
                    ds = math.hypot(dx, dy)
                    seg_len_m += ds
                    if ds >= 1.5:
                        max_seg_grade = max(max_seg_grade, abs(dz) / ds)

                oid = _parse_way_osm_id(iname)
                mid_node = nodes[len(nodes) // 2]
                mwx, mwy, mwz = float(mid_node[0]), float(mid_node[1]), float(mid_node[2])
                mlon, mlat = projection.world_to_geo(mwx, mwy)

                if seg_len_m > 2048.0:
                    defect_features.append(
                        _make_feature(
                            geometry={"type": "Point", "coordinates": [round(mlon, 7), round(mlat, 7)]},
                            feature_id=f"defect_span_{iname}",
                            name=f"DecalRoad >2048m Span ({iname})",
                            target_kind="road",
                            layer="defects",
                            lon=mlon,
                            lat=mlat,
                            world_xy=(mwx, mwy),
                            world_z=mwz,
                            chunk_size_m=eff_chunk_m,
                            osm_id=oid,
                            stable_id=iname,
                            confidence=0.35,
                            tags={
                                "defect_type": "decal_road_span_overflow",
                                "length_m": round(seg_len_m, 1),
                                "material": mat,
                            },
                            extra_props={"defect_severity": "error"},
                        )
                    )

                if is_marking:
                    continue

                road_z_samples.append(mwz)
                if max_seg_grade > 0.14:
                    defect_features.append(
                        _make_feature(
                            geometry={"type": "Point", "coordinates": [round(mlon, 7), round(mlat, 7)]},
                            feature_id=f"defect_grade_{iname}",
                            name=f"Steep Grade {max_seg_grade * 100:.1f}% ({iname})",
                            target_kind="road",
                            layer="defects",
                            lon=mlon,
                            lat=mlat,
                            world_xy=(mwx, mwy),
                            world_z=mwz,
                            chunk_size_m=eff_chunk_m,
                            osm_id=oid,
                            stable_id=iname,
                            confidence=0.5,
                            tags={
                                "defect_type": "steep_longitudinal_grade",
                                "max_grade_pct": round(max_seg_grade * 100.0, 2),
                                "length_m": round(seg_len_m, 1),
                            },
                            extra_props={"defect_severity": "warning"},
                        )
                    )

                # Emit road polyline if rusng_navigation.json did not already populate directed lanes
                if nav_edges_added == 0:
                    coords_geo = []
                    for nd in nodes:
                        glon, glat = projection.world_to_geo(float(nd[0]), float(nd[1]))
                        coords_geo.append([round(glon, 7), round(glat, 7)])
                    width_m = float(mid_node[3]) if len(mid_node) >= 4 else 7.0
                    lanes_l = int(item.get("lanesLeft") or 0)
                    lanes_r = int(item.get("lanesRight") or 0)
                    lanes = (lanes_l + lanes_r) if (lanes_l + lanes_r) > 0 else max(1, round(width_m / 3.5))
                    oneway = bool(item.get("oneWay", False))
                    spd_ms = float(item.get("speedLimit") or 16.67)
                    spd_kph = round(spd_ms * 3.6, 1)
                    driv = float(item.get("drivability", 1.0))
                    rclass = _infer_road_class(
                        explicit_class=way_class_hints.get(oid) if oid else None,
                        material=mat,
                        lanes=lanes,
                        speed_kph=spd_kph,
                        drivability=driv,
                    )
                    rname = (way_name_hints.get(oid) if oid else None) or iname or f"Road {oid}"
                    roads_features.append(
                        _make_feature(
                            geometry={"type": "LineString", "coordinates": coords_geo},
                            feature_id=f"decal_{iname or len(roads_features)}",
                            name=rname,
                            target_kind="road",
                            layer="roads",
                            lon=mlon,
                            lat=mlat,
                            world_xy=(mwx, mwy),
                            world_z=mwz,
                            chunk_size_m=eff_chunk_m,
                            osm_id=oid,
                            stable_id=f"road:way/{oid}" if oid is not None else iname,
                            tags={
                                "highway": rclass,
                                "width_m": round(width_m, 2),
                                "lanes": lanes,
                                "lanes_left": lanes_l,
                                "lanes_right": lanes_r,
                                "oneway": oneway,
                                "speed_kph": spd_kph,
                                "drivability": driv,
                                "material": mat,
                                "length_m": round(seg_len_m, 1),
                            },
                            extra_props={
                                "road_class": rclass,
                                "oneway": oneway,
                                "lanes": lanes,
                            },
                        )
                    )
            elif (
                cls_name == "TSStatic"
                and str(item.get("__parent") or "") == "railways"
                and not (level_dir / "railways_map.json").is_file()
                and isinstance(pos, Sequence)
                and len(pos) >= 2
            ):
                wx, wy = float(pos[0]), float(pos[1])
                wz = float(pos[2]) if len(pos) >= 3 else 0.0
                lon, lat = projection.world_to_geo(wx, wy)
                oid = _parse_way_osm_id(iname)
                railways_features.append(
                    _make_feature(
                        geometry={"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                        feature_id=f"rail_scene_{iname or len(railways_features)}",
                        name=f"Railway Chunk/Mesh: {iname or 'railway'}",
                        target_kind="railway",
                        layer="railways",
                        lon=lon,
                        lat=lat,
                        world_xy=(wx, wy),
                        world_z=wz,
                        chunk_size_m=eff_chunk_m,
                        osm_id=oid,
                        stable_id=iname or None,
                        tags={"shapeName": str(item.get("shapeName") or "")},
                        extra_props={"rail_subkind": "chunk"},
                    )
                )
            elif cls_name == "SpawnSphere" and isinstance(pos, Sequence) and len(pos) >= 2:
                wx, wy = float(pos[0]), float(pos[1])
                wz = float(pos[2]) if len(pos) >= 3 else 0.0
                lon, lat = projection.world_to_geo(wx, wy)
                azs_poi_features.append(
                    _make_feature(
                        geometry={"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                        feature_id=f"spawn_{iname or len(azs_poi_features)}",
                        name=f"Spawn: {iname or 'player_spawn'}",
                        target_kind="sign",
                        layer="azs_pois",
                        lon=lon,
                        lat=lat,
                        world_xy=(wx, wy),
                        world_z=wz,
                        chunk_size_m=eff_chunk_m,
                        stable_id=iname or "spawn_default",
                        source="manual",
                        tags={"class": "SpawnSphere"},
                        extra_props={"poi_kind": "spawn"},
                    )
                )

        # 5. Signage Street Metadata (signage_poi_metadata.json)
        signage_meta = _read_json_optional(level_dir / "art" / "shapes" / "signage" / "signage_poi_metadata.json")
        if isinstance(signage_meta, dict):
            discovered_artifacts.append("signage_poi_metadata.json")
            for st in signage_meta.get("streets") or ():
                if not isinstance(st, dict):
                    continue
                mxy = st.get("midpoint_xy")
                if not (isinstance(mxy, Sequence) and len(mxy) >= 2):
                    continue
                wx, wy = float(mxy[0]), float(mxy[1])
                lon, lat = projection.world_to_geo(wx, wy)
                sname = str(st.get("street_name") or st.get("road_ref") or "Street")
                azs_poi_features.append(
                    _make_feature(
                        geometry={"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                        feature_id=f"street_label_{len(azs_poi_features)}",
                        name=sname,
                        target_kind="sign",
                        layer="azs_pois",
                        lon=lon,
                        lat=lat,
                        world_xy=(wx, wy),
                        chunk_size_m=eff_chunk_m,
                        stable_id=f"street:{sname}",
                        tags={
                            "role": st.get("role", ""),
                            "road_ref": st.get("road_ref", ""),
                            "total_length_m": st.get("total_length_m", 0.0),
                        },
                        extra_props={"poi_kind": "street"},
                    )
                )

        # 6. Signals (signals.json)
        signals_doc = _read_json_optional(level_dir / "signals.json")
        if isinstance(signals_doc, dict):
            discovered_artifacts.append("signals.json")
            nodes_or_ints = signals_doc.get("intersections") or signals_doc.get("controllers") or signals_doc.get("nodes") or {}
            sig_iter = nodes_or_ints.values() if isinstance(nodes_or_ints, dict) else (nodes_or_ints if isinstance(nodes_or_ints, list) else ())
            for idx, sig in enumerate(sig_iter):
                if not isinstance(sig, dict):
                    continue
                pos = sig.get("pos") or sig.get("position")
                if not (isinstance(pos, Sequence) and len(pos) >= 2):
                    continue
                wx, wy = float(pos[0]), float(pos[1])
                wz = float(pos[2]) if len(pos) >= 3 else 0.0
                lon, lat = projection.world_to_geo(wx, wy)
                sname = str(sig.get("name") or sig.get("id") or f"Traffic Signal #{idx + 1}")
                azs_poi_features.append(
                    _make_feature(
                        geometry={"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                        feature_id=f"signal_{idx}",
                        name=sname,
                        target_kind="signal",
                        layer="azs_pois",
                        lon=lon,
                        lat=lat,
                        world_xy=(wx, wy),
                        world_z=wz,
                        chunk_size_m=eff_chunk_m,
                        stable_id=sname,
                        tags={"class": "TrafficSignal"},
                        extra_props={"poi_kind": "signal"},
                    )
                )

        # 7. Railways (railways_map.json)
        rail_doc = _read_json_optional(level_dir / "railways_map.json")
        median_road_z = sorted(road_z_samples)[len(road_z_samples) // 2] if road_z_samples else 0.0
        if isinstance(rail_doc, dict):
            discovered_artifacts.append("railways_map.json")
            for tidx, tr in enumerate(rail_doc.get("tracks") or ()):
                if not isinstance(tr, dict):
                    continue
                pts = tr.get("points") or []
                if len(pts) < 2:
                    continue
                coords_geo = []
                zs: list[float] = []
                for p in pts:
                    glon, glat = projection.world_to_geo(float(p[0]), float(p[1]))
                    coords_geo.append([round(glon, 7), round(glat, 7)])
                    if len(p) >= 3:
                        zs.append(float(p[2]))
                mid = pts[len(pts) // 2]
                mwx, mwy = float(mid[0]), float(mid[1])
                mwz = float(mid[2]) if len(mid) >= 3 else 0.0
                mlon, mlat = projection.world_to_geo(mwx, mwy)
                oid = None if tr.get("osm_id") is None else int(tr["osm_id"])
                electrified = bool(tr.get("electrified", False))
                gauge_m = float(tr.get("gauge_m", 1.52))
                rname = str(tr.get("name") or f"Railway {tr.get('railway', 'rail')} ({oid or tidx})")
                railways_features.append(
                    _make_feature(
                        geometry={"type": "LineString", "coordinates": coords_geo},
                        feature_id=f"rail_track_{oid or tidx}",
                        name=rname,
                        target_kind="railway",
                        layer="railways",
                        lon=mlon,
                        lat=mlat,
                        world_xy=(mwx, mwy),
                        world_z=mwz,
                        chunk_size_m=eff_chunk_m,
                        osm_id=oid,
                        stable_id=(f"railway:way/{oid}" if oid is not None else f"railway:{tidx}"),
                        tags={
                            "railway": tr.get("railway", "rail"),
                            "gauge_m": gauge_m,
                            "electrified": electrified,
                            "bridge": bool(tr.get("bridge", False)),
                            "tunnel": bool(tr.get("tunnel", False)),
                            "service": tr.get("service", ""),
                            "maxspeed_kph": tr.get("maxspeed_kph", 80.0),
                            "length_m": tr.get("length_m", 0.0),
                        },
                        extra_props={
                            "rail_subkind": "track",
                            "electrified": electrified,
                            "bridge": bool(tr.get("bridge", False)),
                            "gauge_m": gauge_m,
                        },
                    )
                )
                if zs and max(abs(z) for z in zs) <= 0.25 and median_road_z > 10.0:
                    defect_features.append(
                        _make_feature(
                            geometry={"type": "Point", "coordinates": [round(mlon, 7), round(mlat, 7)]},
                            feature_id=f"defect_rail_z0_{oid or tidx}",
                            name=f"Railway Z=0 Underground Defect (way {oid})",
                            target_kind="railway",
                            layer="defects",
                            lon=mlon,
                            lat=mlat,
                            world_xy=(mwx, mwy),
                            world_z=mwz,
                            chunk_size_m=eff_chunk_m,
                            osm_id=oid,
                            confidence=0.1,
                            tags={"defect_type": "railway_zero_z", "median_terrain_z": round(median_road_z, 1)},
                            extra_props={"defect_severity": "error"},
                        )
                    )

            for cidx, cr in enumerate(rail_doc.get("level_crossings") or ()):
                if not isinstance(cr, dict):
                    continue
                pos = cr.get("position")
                if not (isinstance(pos, Sequence) and len(pos) >= 2):
                    continue
                wx, wy = float(pos[0]), float(pos[1])
                lon, lat = projection.world_to_geo(wx, wy)
                oid = None if cr.get("osm_id") is None else int(cr["osm_id"])
                railways_features.append(
                    _make_feature(
                        geometry={"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                        feature_id=f"rail_crossing_{oid or cidx}",
                        name=f"Level Crossing ({cr.get('track_count', 1)} trk)",
                        target_kind="railway",
                        layer="railways",
                        lon=lon,
                        lat=lat,
                        world_xy=(wx, wy),
                        chunk_size_m=eff_chunk_m,
                        osm_id=oid,
                        stable_id=(f"railway:crossing/{oid}" if oid is not None else f"crossing:{cidx}"),
                        tags={
                            "railway": "level_crossing",
                            "track_count": cr.get("track_count", 1),
                            "has_barrier": bool(cr.get("has_barrier", False)),
                            "has_lights": bool(cr.get("has_lights", False)),
                            "road_highway": cr.get("road_highway", ""),
                        },
                        extra_props={"rail_subkind": "crossing"},
                    )
                )

            for pidx, pl in enumerate(rail_doc.get("platforms") or ()):
                if not isinstance(pl, dict):
                    continue
                pts = pl.get("points") or []
                if len(pts) < 2:
                    continue
                coords_geo = []
                for p in pts:
                    glon, glat = projection.world_to_geo(float(p[0]), float(p[1]))
                    coords_geo.append([round(glon, 7), round(glat, 7)])
                is_area = bool(pl.get("is_area", False)) and len(coords_geo) >= 3
                if is_area and coords_geo[0] != coords_geo[-1]:
                    coords_geo.append(coords_geo[0])
                geom = (
                    {"type": "Polygon", "coordinates": [coords_geo]}
                    if is_area
                    else {"type": "LineString", "coordinates": coords_geo}
                )
                mid = pts[len(pts) // 2]
                wx, wy = float(mid[0]), float(mid[1])
                lon, lat = projection.world_to_geo(wx, wy)
                oid = None if pl.get("osm_id") is None else int(pl["osm_id"])
                railways_features.append(
                    _make_feature(
                        geometry=geom,
                        feature_id=f"rail_platform_{oid or pidx}",
                        name=str(pl.get("name") or f"Platform {oid or pidx}"),
                        target_kind="railway",
                        layer="railways",
                        lon=lon,
                        lat=lat,
                        world_xy=(wx, wy),
                        chunk_size_m=eff_chunk_m,
                        osm_id=oid,
                        stable_id=(f"railway:platform/{oid}" if oid is not None else f"platform:{pidx}"),
                        tags={
                            "railway": "platform",
                            "height_m": pl.get("height_m", 1.1),
                            "is_area": is_area,
                        },
                        extra_props={"rail_subkind": "platform"},
                    )
                )

            for sidx, st in enumerate(rail_doc.get("stations") or ()):
                if not isinstance(st, dict):
                    continue
                pos = st.get("position")
                if isinstance(pos, Sequence) and len(pos) >= 2:
                    wx, wy = float(pos[0]), float(pos[1])
                    lon, lat = projection.world_to_geo(wx, wy)
                elif st.get("lon") is not None and st.get("lat") is not None:
                    lon, lat = float(st["lon"]), float(st["lat"])
                    wx, wy = projection.geo_to_world(lon, lat)
                else:
                    continue
                oid = None if st.get("osm_id") is None else int(st["osm_id"])
                railways_features.append(
                    _make_feature(
                        geometry={"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                        feature_id=f"rail_station_{oid or sidx}",
                        name=str(st.get("name") or f"Station {oid or sidx}"),
                        target_kind="railway",
                        layer="railways",
                        lon=lon,
                        lat=lat,
                        world_xy=(wx, wy),
                        chunk_size_m=eff_chunk_m,
                        osm_id=oid,
                        stable_id=(f"railway:station/{oid}" if oid is not None else f"station:{sidx}"),
                        tags={"railway": st.get("kind", "station")},
                        extra_props={"rail_subkind": "station"},
                    )
                )

        # 8. Fuel Stations / AZS (facilities/rusng_fuel.facilities.json)
        for fac_rel in ("facilities/rusng_fuel.facilities.json", "facilities/facilities.facilities.json"):
            fac_doc = _read_json_optional(level_dir / fac_rel)
            if not isinstance(fac_doc, dict):
                continue
            discovered_artifacts.append(fac_rel)
            for gs in fac_doc.get("gasStations") or ():
                if not isinstance(gs, dict):
                    continue
                fid = str(gs.get("id") or f"azs_{len(azs_poi_features)}")
                pump_coords: list[tuple[float, float, float]] = []
                for pair in gs.get("pumps") or ():
                    if isinstance(pair, Sequence):
                        for node_name in pair:
                            if str(node_name) in scene_positions_by_name:
                                pump_coords.append(scene_positions_by_name[str(node_name)])
                if pump_coords:
                    wx = sum(c[0] for c in pump_coords) / len(pump_coords)
                    wy = sum(c[1] for c in pump_coords) / len(pump_coords)
                    wz = sum(c[2] for c in pump_coords) / len(pump_coords)
                    lon, lat = projection.world_to_geo(wx, wy)
                elif isinstance(gs.get("world_xy") or gs.get("position"), Sequence):
                    raw_p = gs.get("world_xy") or gs.get("position")
                    wx, wy = float(raw_p[0]), float(raw_p[1])
                    wz = float(raw_p[2]) if len(raw_p) >= 3 else 0.0
                    lon, lat = projection.world_to_geo(wx, wy)
                elif gs.get("lon") is not None and gs.get("lat") is not None:
                    lon, lat = float(gs["lon"]), float(gs["lat"])
                    wx, wy = projection.geo_to_world(lon, lat)
                    wz = 0.0
                else:
                    # Default to level center so station is still inspectable even if items.level.json omitted
                    lon, lat = (
                        (config.level.center_lon, config.level.center_lat)
                        if config.level is not None
                        else config.bbox.center
                    )
                    wx, wy = projection.geo_to_world(lon, lat)
                    wz = 0.0

                oid: int | None = None
                if gs.get("osm_id") is not None:
                    oid = int(gs["osm_id"])
                else:
                    m_fuel = _FUEL_ID_RE.search(fid)
                    if m_fuel:
                        sign = -1 if m_fuel.group(1) == "n" else 1
                        oid = sign * int(m_fuel.group(2))

                azs_poi_features.append(
                    _make_feature(
                        geometry={"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                        feature_id=f"azs_{fid}",
                        name=str(gs.get("name") or fid),
                        target_kind="azs",
                        layer="azs_pois",
                        lon=lon,
                        lat=lat,
                        world_xy=(wx, wy),
                        world_z=wz,
                        chunk_size_m=eff_chunk_m,
                        osm_id=oid,
                        stable_id=fid,
                        tags={
                            "amenity": "fuel",
                            "energyTypes": gs.get("energyTypes", []),
                            "pump_lanes": len(gs.get("pumps") or ()),
                            "prices": gs.get("prices", {}),
                        },
                        extra_props={"poi_kind": "azs"},
                    )
                )

        # 9. Unified WorldFeatureIR (world_features.json)
        wf_doc = _read_json_optional(level_dir / "world_features.json")
        if wf_doc is not None:
            discovered_artifacts.append("world_features.json")
            wf_items = (
                wf_doc.get("features", [])
                if isinstance(wf_doc, dict)
                else (wf_doc if isinstance(wf_doc, list) else [])
            )
            for idx, wf in enumerate(wf_items):
                if not isinstance(wf, dict):
                    continue
                # Support both raw WorldFeatureIR dicts and GeoJSON features
                if wf.get("type") == "Feature" and isinstance(wf.get("properties"), dict):
                    p = wf["properties"]
                    geom = wf.get("geometry") or {}
                else:
                    p = wf
                    geom = wf.get("geometry") if isinstance(wf.get("geometry"), dict) else {}

                if p.get("lon") is not None and p.get("lat") is not None:
                    lon, lat = float(p["lon"]), float(p["lat"])
                    if isinstance(p.get("world_xy"), Sequence) and len(p["world_xy"]) >= 2:
                        wx, wy = float(p["world_xy"][0]), float(p["world_xy"][1])
                    else:
                        wx, wy = projection.geo_to_world(lon, lat)
                elif isinstance(p.get("world_xy"), Sequence) and len(p["world_xy"]) >= 2:
                    wx, wy = float(p["world_xy"][0]), float(p["world_xy"][1])
                    lon, lat = projection.world_to_geo(wx, wy)
                else:
                    continue

                if not geom or "type" not in geom:
                    geom = {"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]}

                cat = str(p.get("category") or p.get("target_kind") or "building").strip().lower()
                tk = cat if cat in {
                    "building", "road", "sign", "signal", "azs",
                    "courtyard", "vegetation", "railway", "water", "custom_model",
                } else ("azs" if cat in {"fuel", "gas_station"} else "building")
                sid = str(p.get("stable_id") or f"wf:{idx}")
                oid = None if p.get("osm_id") is None else int(p["osm_id"])
                conf = float(p.get("confidence", 1.0))
                src = str(p.get("source") or "osm")
                lic = str(p.get("license") or "ODbL-1.0")
                fname = str(p.get("name") or sid)
                wz = None if p.get("z") is None else float(p["z"])

                target_list = (
                    roads_features
                    if tk == "road"
                    else (railways_features if tk == "railway" else azs_poi_features)
                )
                layer_name = (
                    "roads" if tk == "road" else ("railways" if tk == "railway" else "azs_pois")
                )
                target_list.append(
                    _make_feature(
                        geometry=geom,
                        feature_id=f"wf_{sid}",
                        name=fname,
                        target_kind=tk,
                        layer=layer_name,
                        lon=lon,
                        lat=lat,
                        world_xy=(wx, wy),
                        world_z=wz,
                        chunk_size_m=eff_chunk_m,
                        osm_id=oid,
                        stable_id=sid,
                        source=src,
                        license_str=lic,
                        confidence=conf,
                        tags={
                            **(p.get("tags") if isinstance(p.get("tags"), dict) else {}),
                            "category": cat,
                            "address": p.get("address", ""),
                            "gameplay_role": p.get("gameplay_role", ""),
                        },
                        extra_props={"poi_kind": "azs" if tk == "azs" else cat},
                    )
                )

                state_dict = p.get("state") if isinstance(p.get("state"), dict) else {}
                has_defect = conf < 0.75 or bool(p.get("defect")) or bool(state_dict.get("defect"))
                if has_defect:
                    defect_features.append(
                        _make_feature(
                            geometry={"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                            feature_id=f"defect_wf_{sid}",
                            name=f"Low Confidence / Flagged: {fname} ({conf:.2f})",
                            target_kind=tk,
                            layer="defects",
                            lon=lon,
                            lat=lat,
                            world_xy=(wx, wy),
                            world_z=wz,
                            chunk_size_m=eff_chunk_m,
                            osm_id=oid,
                            stable_id=sid,
                            source=src,
                            license_str=lic,
                            confidence=conf,
                            tags={
                                "defect_type": str(p.get("defect") or state_dict.get("defect") or "low_confidence"),
                                "confidence": conf,
                            },
                            extra_props={"defect_severity": "warning"},
                        )
                    )

    # 10. Active Overrides & Affected Spatial Chunks
    for entry in eff_store:
        resolved = entry.with_resolved_coords(projection)
        geo = resolved.resolve_lon_lat(projection)
        wxy = resolved.resolve_world_xy(projection)
        if geo is None or wxy is None:
            lon, lat = (
                (config.level.center_lon, config.level.center_lat)
                if config.level is not None
                else config.bbox.center
            )
            wxy = projection.geo_to_world(lon, lat)
        else:
            lon, lat = geo

        chunks = resolved.affected_chunks(eff_chunk_m, projection=projection)
        override_features.append(
            _make_feature(
                geometry={"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                feature_id=f"ovr_{entry.override_id}",
                name=f"[{entry.action.upper()}] {entry.override_id}",
                target_kind=entry.target_kind,
                layer="overrides",
                lon=lon,
                lat=lat,
                world_xy=wxy,
                chunk_size_m=eff_chunk_m,
                osm_id=entry.osm_id,
                stable_id=entry.stable_id,
                source=entry.source,
                license_str=entry.license,
                confidence=entry.confidence,
                tags={
                    "override_id": entry.override_id,
                    "action": entry.action,
                    "radius_m": entry.radius_m,
                    "fields": entry.fields,
                    "model_path": entry.model_path or "",
                    "notes": entry.notes,
                    "author": entry.author,
                    "updated_at": entry.updated_at,
                    "affected_chunks": [list(c) for c in chunks],
                },
                extra_props={
                    "override_action": entry.action,
                    "radius_m": entry.radius_m,
                },
            )
        )
        if entry.confidence < 0.75 or "FIXME" in entry.notes.upper() or "TODO" in entry.notes.upper():
            defect_features.append(
                _make_feature(
                    geometry={"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                    feature_id=f"defect_ovr_{entry.override_id}",
                    name=f"Review Override: {entry.override_id}",
                    target_kind=entry.target_kind,
                    layer="defects",
                    lon=lon,
                    lat=lat,
                    world_xy=wxy,
                    chunk_size_m=eff_chunk_m,
                    osm_id=entry.osm_id,
                    stable_id=entry.stable_id,
                    source=entry.source,
                    license_str=entry.license,
                    confidence=entry.confidence,
                    tags={"defect_type": "override_needs_review", "notes": entry.notes},
                    extra_props={"defect_severity": "info"},
                )
            )

    for ix, iy in eff_store.affected_chunks(eff_chunk_m, projection=projection):
        x0, y0 = ix * eff_chunk_m, iy * eff_chunk_m
        x1, y1 = x0 + eff_chunk_m, y0 + eff_chunk_m
        corners_w = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        ring_geo = [
            [round(projection.world_to_geo(cx, cy)[0], 7), round(projection.world_to_geo(cx, cy)[1], 7)]
            for cx, cy in corners_w
        ]
        mid_wx, mid_wy = x0 + 0.5 * eff_chunk_m, y0 + 0.5 * eff_chunk_m
        mlon, mlat = projection.world_to_geo(mid_wx, mid_wy)
        chunk_features.append(
            _make_feature(
                geometry={"type": "Polygon", "coordinates": [ring_geo]},
                feature_id=f"chunk_{ix}_{iy}",
                name=f"Rebuild Sector chunk_{ix}_{iy}",
                target_kind="building",
                layer="overrides",
                lon=mlon,
                lat=mlat,
                world_xy=(mid_wx, mid_wy),
                chunk_size_m=eff_chunk_m,
                stable_id=f"chunk_{ix}_{iy}",
                source="manual",
                tags={"chunk_ix": ix, "chunk_iy": iy, "chunk_size_m": eff_chunk_m},
                extra_props={"is_chunk_box": True},
            )
        )

    center_lon, center_lat = (
        (config.level.center_lon, config.level.center_lat)
        if config.level is not None
        else config.bbox.center
    )
    level_title = config.level.title if config.level is not None else config.region_title

    return {
        "meta": {
            "level_id": level_id,
            "level_title": level_title,
            "region_id": config.region_id,
            "center_lon": round(center_lon, 6),
            "center_lat": round(center_lat, 6),
            "origin_lon": round(projection.origin_lon, 6),
            "origin_lat": round(projection.origin_lat, 6),
            "chunk_size_m": eff_chunk_m,
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "override_file": f"configs/overrides/{level_id}.yaml",
            "allowed_sources": sorted(ALLOWED_SOURCES),
            "discovered_artifacts": sorted(set(discovered_artifacts)),
            "counts": {
                "roads": len(roads_features),
                "railways": len(railways_features),
                "azs_pois": len(azs_poi_features),
                "overrides": len(override_features),
                "affected_chunks": len(chunk_features),
                "defects": len(defect_features),
            },
        },
        "layers": {
            "roads": {"type": "FeatureCollection", "features": roads_features},
            "railways": {"type": "FeatureCollection", "features": railways_features},
            "azs_pois": {"type": "FeatureCollection", "features": azs_poi_features},
            "overrides": {"type": "FeatureCollection", "features": override_features},
            "affected_chunks": {"type": "FeatureCollection", "features": chunk_features},
            "defects": {"type": "FeatureCollection", "features": defect_features},
        },
    }


# --------------------------------------------------------------------------- #
# Self-Contained HTML Renderer
# --------------------------------------------------------------------------- #


def render_world_inspector_html(inspector_data: Mapping[str, Any]) -> str:
    """Render a self-contained HTML5 + Leaflet World Inspector document."""
    meta = inspector_data["meta"]
    title_escaped = html.escape(f"RusNG World Inspector — {meta['level_title']} ({meta['level_id']})")
    # Escape `</` so inline `<script>` embedding can never terminate prematurely.
    json_payload = json.dumps(inspector_data, ensure_ascii=False).replace("</", "<\\/")

    return _HTML_TEMPLATE.replace("__PAGE_TITLE__", title_escaped).replace(
        "__INSPECTOR_JSON__", json_payload
    )


def generate_world_inspector(
    *,
    level_dir: Path | str | None,
    config_path: Path | str,
    out_html: Path | str | None = None,
    overrides_path: Path | str | None = None,
    export_template_overrides: Path | str | None = None,
    chunk_size_m: float | None = None,
) -> dict[str, Any]:
    """High-level entry point generating the HTML inspector and/or template overrides YAML."""
    cfg = ProjectConfig.load(config_path)
    lvl_id = cfg.level.id if cfg.level is not None else cfg.region_id
    lvl_path = Path(level_dir) if level_dir is not None else None

    if overrides_path is not None:
        store = OverrideStore.load(overrides_path, projection=cfg.projection)
    else:
        store = OverrideStore.load_for_level(cfg.root, lvl_id, projection=cfg.projection)

    if export_template_overrides is not None:
        tpl_path = Path(export_template_overrides)
        export_override_template(
            tpl_path,
            level_id=lvl_id,
            projection=cfg.projection,
            existing_store=(store if len(store) > 0 else None),
        )

    data = collect_inspector_data(
        lvl_path,
        cfg,
        store=store,
        chunk_size_m=chunk_size_m,
    )

    if out_html is not None:
        out_path = Path(out_html)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(render_world_inspector_html(data), encoding="utf-8")

    return data


def export_override_template(
    out_path: Path | str,
    *,
    level_id: str,
    projection: RegionProjection | None = None,
    existing_store: OverrideStore | None = None,
) -> Path:
    """Write a documented starter ``configs/overrides/<level_id>.yaml`` template."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if existing_store is not None and len(existing_store) > 0:
        return existing_store.save(target)

    lon0 = projection.origin_lon if projection is not None else 40.97393
    lat0 = projection.origin_lat if projection is not None else 56.99987
    sample_entry = OverrideEntry(
        override_id=f"sample_{level_id}_example",
        target_kind="building",
        action="modify",
        osm_id=999999999,
        lon=lon0,
        lat=lat0,
        world_xy=(0.0, 0.0),
        radius_m=15.0,
        fields={"levels": 5, "roof_shape": "flat"},
        source="manual",
        license="ODbL-1.0",
        confidence=1.0,
        notes="Template example (replace osm_id with real target or copy from World Inspector).",
        author="world_inspector",
        updated_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    header = (
        f"# RusNG Persistent Geographic Overrides — level: {level_id}\n"
        f"# Schema: {OVERRIDE_SCHEMA_VERSION}\n"
        "# Target kinds: building | road | sign | signal | azs | courtyard | vegetation | railway | water | custom_model\n"
        "# Actions:      suppress | modify | replace_model | add\n"
        "# Sources:      manual | osm | mapillary | wikimedia_commons | field_survey\n"
        "#\n"
        "# LEGAL GUARD: Never use prohibited scrape sources (e.g. google_street_view_extract,\n"
        "# yandex_panorama_extract). External panoramas may ONLY be cited in 'notes' as human\n"
        "# visual comparison!\n"
        "#\n"
        "# Example entry (uncomment or paste 'Copy Override YAML' snippets under 'overrides:'):\n"
        "# " + "\n# ".join(sample_entry.to_yaml_snippet().strip().splitlines()) + "\n\n"
    )
    empty_store = OverrideStore(level_id=level_id)
    import yaml

    body = yaml.safe_dump(
        empty_store.to_dict(),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    target.write_text(header + body, encoding="utf-8")
    return target


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>__PAGE_TITLE__</title>
  <link
    rel="stylesheet"
    href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
    integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY="
    crossorigin=""
  />
  <style>
    :root {
      --bg-dark: #0f172a;
      --bg-panel: #1e293b;
      --bg-card: #0b1120;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-green: #22c55e;
      --accent-warn: #f59e0b;
      --accent-err: #ef4444;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0; padding: 0; height: 100%; width: 100%;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg-dark); color: var(--text);
      overflow: hidden;
    }
    #app { display: flex; height: 100vh; width: 100vw; }
    #sidebar {
      width: 390px; min-width: 330px; max-width: 440px;
      background: var(--bg-panel);
      border-right: 1px solid var(--border);
      display: flex; flex-direction: column;
      z-index: 1000;
    }
    #sidebar-header {
      padding: 14px 16px;
      border-bottom: 1px solid var(--border);
      background: var(--bg-card);
    }
    #sidebar-header h1 {
      margin: 0 0 4px 0; font-size: 16px; font-weight: 700; color: var(--accent);
    }
    #sidebar-header .sub {
      font-size: 12px; color: var(--muted); line-height: 1.4;
    }
    .legal-banner {
      margin-top: 8px; padding: 6px 8px;
      background: rgba(245, 158, 11, 0.12);
      border: 1px solid rgba(245, 158, 11, 0.35);
      border-radius: 6px; font-size: 11px; color: #fcd34d;
    }
    #sidebar-body {
      flex: 1; overflow-y: auto; padding: 12px 16px;
      display: flex; flex-direction: column; gap: 14px;
    }
    .section-card {
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .section-title {
      font-size: 11px; font-weight: 700; text-transform: uppercase;
      letter-spacing: 0.06em; color: var(--muted); margin-bottom: 8px;
    }
    .layer-row {
      display: flex; align-items: center; justify-content: space-between;
      padding: 4px 0; font-size: 13px;
    }
    .layer-row label { display: flex; align-items: center; gap: 8px; cursor: pointer; }
    .badge {
      font-size: 11px; padding: 1px 7px; border-radius: 10px;
      background: #1e293b; color: var(--accent); border: 1px solid var(--border);
    }
    #search-input {
      width: 100%; padding: 7px 10px; border-radius: 6px;
      border: 1px solid var(--border); background: #1e293b; color: var(--text);
      font-size: 13px;
    }
    #search-results {
      margin-top: 6px; max-height: 140px; overflow-y: auto; font-size: 12px;
    }
    .search-item {
      padding: 5px 6px; border-bottom: 1px solid #1e293b; cursor: pointer;
    }
    .search-item:hover { background: #1e293b; color: var(--accent); }
    #yaml-output {
      width: 100%; min-height: 185px; font-family: ui-monospace, Consolas, monospace;
      font-size: 11.5px; background: #020617; color: #a7f3d0;
      border: 1px solid var(--border); border-radius: 6px; padding: 8px;
      resize: vertical;
    }
    .btn {
      display: inline-flex; align-items: center; justify-content: center;
      gap: 6px; padding: 6px 11px; border-radius: 6px; font-size: 12px;
      font-weight: 600; cursor: pointer; border: 1px solid transparent;
      text-decoration: none;
    }
    .btn-primary {
      background: var(--accent); color: #020617;
    }
    .btn-primary:hover { filter: brightness(1.1); }
    .btn-copy-ok {
      background: var(--accent-green) !important; color: #020617 !important;
    }
    .pano-grid {
      display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin-top: 8px;
    }
    .pano-link {
      display: block; text-align: center; padding: 5px 6px;
      background: #1e293b; border: 1px solid var(--border);
      border-radius: 5px; color: #e2e8f0; text-decoration: none;
      font-size: 11px; font-weight: 600;
    }
    .pano-link:hover { border-color: var(--accent); color: var(--accent); }
    #map { flex: 1; height: 100%; background: #0b1120; }
    .leaflet-popup-content-wrapper {
      background: #0f172a; color: #f1f5f9; border: 1px solid #334155;
      border-radius: 8px;
    }
    .leaflet-popup-tip { background: #0f172a; }
    .popup-wrap { font-size: 12px; min-width: 265px; max-width: 340px; }
    .popup-title { font-size: 13.5px; font-weight: 700; color: #38bdf8; margin-bottom: 6px; }
    .kv-table { width: 100%; border-collapse: collapse; margin: 6px 0; font-size: 11.5px; }
    .kv-table td { padding: 2px 4px; border-bottom: 1px solid #1e293b; vertical-align: top; }
    .kv-table td.k { color: #94a3b8; width: 38%; white-space: nowrap; }
    .kv-table td.v { color: #f8fafc; word-break: break-all; font-family: ui-monospace, Consolas, monospace; }
    .oneway-arrow {
      color: #f8fafc; font-size: 11px; font-weight: bold;
      text-shadow: 0 0 3px #000, 0 0 3px #000;
      pointer-events: none;
    }
    .override-controls {
      display: flex; gap: 6px; margin-top: 8px; align-items: center;
    }
    .override-controls select {
      background: #1e293b; color: #f1f5f9; border: 1px solid #334155;
      border-radius: 5px; padding: 4px 6px; font-size: 11.5px;
    }
    .legend-grid {
      display: grid; grid-template-columns: 1fr 1fr; gap: 4px 8px; font-size: 11.5px;
    }
    .swatch {
      display: inline-block; width: 12px; height: 4px; vertical-align: middle;
      margin-right: 6px; border-radius: 2px;
    }
  </style>
</head>
<body>
<div id="app">
  <aside id="sidebar">
    <div id="sidebar-header">
      <h1 id="hdr-title">RusNG World Inspector</h1>
      <div class="sub" id="hdr-meta"></div>
      <div class="legal-banner">
        <strong>Legal Hygiene:</strong> Zero commercial tiles or scraped panoramas are bundled.
        External Mapillary / Wikimedia / Yandex / Street View links open in your browser strictly
        for human visual comparison (record in <code>notes</code> only, never as <code>source</code>).
      </div>
    </div>
    <div id="sidebar-body">
      <div class="section-card">
        <div class="section-title">Overlay Layers</div>
        <div class="layer-row">
          <label><input type="checkbox" id="tog-roads" checked /> Roads (Class / Oneway / Lanes)</label>
          <span class="badge" id="cnt-roads">0</span>
        </div>
        <div class="layer-row">
          <label><input type="checkbox" id="tog-railways" checked /> Railways (1520mm / Crossings)</label>
          <span class="badge" id="cnt-railways">0</span>
        </div>
        <div class="layer-row">
          <label><input type="checkbox" id="tog-azs" checked /> Fuel Stations (AZS) &amp; POIs</label>
          <span class="badge" id="cnt-azs">0</span>
        </div>
        <div class="layer-row">
          <label><input type="checkbox" id="tog-overrides" checked /> Active Overrides &amp; Chunks</label>
          <span class="badge" id="cnt-overrides">0</span>
        </div>
        <div class="layer-row">
          <label><input type="checkbox" id="tog-defects" checked /> Defects &amp; Confidence Flags</label>
          <span class="badge" id="cnt-defects">0</span>
        </div>
      </div>

      <div class="section-card">
        <div class="section-title">Search OSM ID / Stable ID / Name</div>
        <input type="text" id="search-input" placeholder="e.g. 41422270, rusng_fuel, АЗС, Уводь..." />
        <div id="search-results"></div>
      </div>

      <div class="section-card">
        <div class="section-title">Road &amp; Rail Legend</div>
        <div class="legend-grid">
          <div><span class="swatch" style="background:#ef4444"></span>Motorway / Trunk</div>
          <div><span class="swatch" style="background:#f97316"></span>Primary</div>
          <div><span class="swatch" style="background:#eab308"></span>Secondary</div>
          <div><span class="swatch" style="background:#38bdf8"></span>Tertiary</div>
          <div><span class="swatch" style="background:#22c55e"></span>Residential</div>
          <div><span class="swatch" style="background:#94a3b8"></span>Service / Track</div>
          <div><span class="swatch" style="background:#c084fc"></span>Rail (Electrified)</div>
          <div><span class="swatch" style="background:#f59e0b"></span>Rail (Diesel)</div>
        </div>
      </div>

      <div class="section-card">
        <div class="section-title" id="yaml-card-title">Override YAML Snippet</div>
        <div style="font-size:11px;color:var(--muted);margin-bottom:6px;">
          Paste under <code>overrides:</code> in <code id="ovr-target-file">configs/overrides/level.yaml</code>
        </div>
        <textarea id="yaml-output" spellcheck="false"># Click any map feature (or empty map point) and press "Copy Override YAML"...</textarea>
        <div style="margin-top:8px;display:flex;justify-content:space-between;align-items:center;">
          <button type="button" class="btn btn-primary" id="btn-copy-sidebar">Copy Override YAML</button>
          <span id="copy-status" style="font-size:11px;color:var(--muted);"></span>
        </div>
      </div>
    </div>
  </aside>
  <main id="map"></main>
</div>

<script id="rusng-inspector-data" type="application/json">__INSPECTOR_JSON__</script>
<script
  src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
  integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo="
  crossorigin=""
></script>
<script>
(function () {
  "use strict";

  const DATA = JSON.parse(document.getElementById("rusng-inspector-data").textContent);
  const META = DATA.meta;

  document.getElementById("hdr-title").textContent = "RusNG Inspector — " + META.level_id;
  document.getElementById("hdr-meta").textContent =
    META.level_title + " | Chunk " + META.chunk_size_m + " m | Artifacts: " +
    (META.discovered_artifacts.length ? META.discovered_artifacts.join(", ") : "config-only");
  document.getElementById("ovr-target-file").textContent = META.override_file;

  document.getElementById("cnt-roads").textContent = META.counts.roads;
  document.getElementById("cnt-railways").textContent = META.counts.railways;
  document.getElementById("cnt-azs").textContent = META.counts.azs_pois;
  document.getElementById("cnt-overrides").textContent =
    META.counts.overrides + " (" + META.counts.affected_chunks + " chk)";
  document.getElementById("cnt-defects").textContent = META.counts.defects;

  function escHtml(val) {
    return String(val === null || val === undefined ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function buildPanoramaLinks(lat, lon) {
    const la = Number(lat).toFixed(6);
    const lo = Number(lon).toFixed(6);
    return {
      mapillary: "https://www.mapillary.com/app/?lat=" + la + "&lng=" + lo + "&z=17",
      wikimedia: "https://commons.wikimedia.org/wiki/Special:Nearby#/coord/" + la + "," + lo,
      yandex: "https://yandex.ru/maps/?ll=" + lo + "%2C" + la + "&z=18&l=stv%2Csta&panorama%5Bpoint%5D=" + lo + "%2C" + la,
      gsv: "https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=" + la + "," + lo,
      osm: "https://www.openstreetmap.org/?mlat=" + la + "&mlon=" + lo + "#map=18/" + la + "/" + lo
    };
  }

  function yamlScalar(v) {
    if (v === null || v === undefined) return "null";
    if (typeof v === "boolean") return v ? "true" : "false";
    if (typeof v === "number") return Number.isFinite(v) ? String(v) : "0";
    const s = String(v);
    if (/^[a-zA-Z0-9_./-]+$/.test(s) && !/^(true|false|null|yes|no)$/i.test(s)) {
      return s;
    }
    return JSON.stringify(s);
  }

  function buildOverrideYaml(props, action, source) {
    const tk = props.target_kind || "building";
    const act = action || "modify";
    const src = source || "manual";
    const idSuffix = props.osm_id !== null && props.osm_id !== undefined
      ? "osm_" + props.osm_id
      : (props.stable_id ? String(props.stable_id).replace(/[^a-zA-Z0-9_]+/g, "_") : "pt_" + Math.round(props.world_xy[0]) + "_" + Math.round(props.world_xy[1]));
    const ovrId = "ovr_" + tk + "_" + act + "_" + idSuffix;
    const nowIso = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");

    const lines = [
      "- override_id: " + yamlScalar(ovrId),
      "  target_kind: " + yamlScalar(tk),
      "  action: " + yamlScalar(act)
    ];
    if (props.osm_id !== null && props.osm_id !== undefined) {
      lines.push("  osm_id: " + props.osm_id);
    }
    if (props.stable_id) {
      lines.push("  stable_id: " + yamlScalar(props.stable_id));
    }
    lines.push("  lon: " + Number(props.lon).toFixed(7));
    lines.push("  lat: " + Number(props.lat).toFixed(7));
    lines.push("  world_xy: [" + Number(props.world_xy[0]).toFixed(2) + ", " + Number(props.world_xy[1]).toFixed(2) + "]");
    lines.push("  radius_m: " + (props.radius_m || 15.0));

    if (act === "replace_model") {
      lines.push("  fields: {}");
      lines.push("  model_path: \"assets_external/custom_hero.dae\"");
    } else if (act === "modify") {
      lines.push("  fields:");
      if (tk === "road") {
        const t = props.tags || {};
        lines.push("    lanes: " + (t.lanes || 2));
        lines.push("    oneway: " + (t.oneway ? "true" : "false"));
        lines.push("    surface: " + yamlScalar(t.material && t.material.indexOf("dirt") >= 0 ? "gravel" : "asphalt"));
      } else if (tk === "building") {
        lines.push("    levels: 5");
        lines.push("    roof_shape: flat");
      } else {
        lines.push("    verified: true");
      }
    } else {
      lines.push("  fields: {}");
    }

    lines.push("  source: " + yamlScalar(src));
    lines.push("  license: \"ODbL-1.0\"");
    lines.push("  confidence: 1.0");
    lines.push("  notes: " + yamlScalar("Inspected in RusNG World Inspector (" + (props.name || ovrId) + ")"));
    lines.push("  author: \"world_inspector\"");
    lines.push("  updated_at: " + yamlScalar(nowIso));
    return lines.join("\n") + "\n";
  }

  function copyTextToClipboard(yamlText, btnEl) {
    const outBox = document.getElementById("yaml-output");
    outBox.value = yamlText;
    const statusEl = document.getElementById("copy-status");

    function markCopied() {
      statusEl.textContent = "Copied to clipboard!";
      if (btnEl) {
        const orig = btnEl.textContent;
        btnEl.classList.add("btn-copy-ok");
        btnEl.textContent = "Copied YAML!";
        setTimeout(function () {
          btnEl.classList.remove("btn-copy-ok");
          btnEl.textContent = orig;
        }, 1600);
      }
    }

    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(yamlText).then(markCopied).catch(function () {
        outBox.focus();
        outBox.select();
        try { document.execCommand("copy"); } catch (_e) {}
        markCopied();
      });
    } else {
      outBox.focus();
      outBox.select();
      try { document.execCommand("copy"); } catch (_e) {}
      markCopied();
    }
  }

  document.getElementById("btn-copy-sidebar").addEventListener("click", function () {
    copyTextToClipboard(document.getElementById("yaml-output").value, this);
  });

  window.__rusngCopyOverride = function (encodedProps, selectPrefix, btnEl) {
    const props = JSON.parse(decodeURIComponent(encodedProps));
    const actEl = document.getElementById(selectPrefix + "-act");
    const srcEl = document.getElementById(selectPrefix + "-src");
    const yamlText = buildOverrideYaml(
      props,
      actEl ? actEl.value : "modify",
      srcEl ? srcEl.value : "manual"
    );
    copyTextToClipboard(yamlText, btnEl);
  };

  function renderPopupHtml(props) {
    const links = buildPanoramaLinks(props.lat, props.lon);
    const uid = "pop_" + Math.random().toString(36).slice(2, 9);
    const enc = encodeURIComponent(JSON.stringify(props));
    const tags = props.tags || {};
    let tagRows = "";
    Object.keys(tags).slice(0, 12).forEach(function (k) {
      const v = typeof tags[k] === "object" ? JSON.stringify(tags[k]) : String(tags[k]);
      tagRows += "<tr><td class='k'>" + escHtml(k) + "</td><td class='v'>" + escHtml(v) + "</td></tr>";
    });

    const osmCell = props.osm_id !== null && props.osm_id !== undefined
      ? "<a href='" + links.osm + "' target='_blank' rel='noopener noreferrer' style='color:#38bdf8'>" + escHtml(props.osm_id) + "</a>"
      : "—";

    // Also stage default YAML into sidebar immediately on inspect
    document.getElementById("yaml-output").value = buildOverrideYaml(props, "modify", "manual");

    return (
      "<div class='popup-wrap'>" +
        "<div class='popup-title'>" + escHtml(props.name || props.feature_id) + "</div>" +
        "<table class='kv-table'>" +
          "<tr><td class='k'>Kind / Layer</td><td class='v'>" + escHtml(props.target_kind) + " (" + escHtml(props.layer) + ")</td></tr>" +
          "<tr><td class='k'>OSM ID</td><td class='v'>" + osmCell + "</td></tr>" +
          "<tr><td class='k'>Stable ID</td><td class='v'>" + escHtml(props.stable_id || "—") + "</td></tr>" +
          "<tr><td class='k'>WGS84 (lat, lon)</td><td class='v'>" + Number(props.lat).toFixed(6) + ", " + Number(props.lon).toFixed(6) + "</td></tr>" +
          "<tr><td class='k'>World XY / Z (m)</td><td class='v'>[" + props.world_xy[0] + ", " + props.world_xy[1] + "]" +
            (props.world_z !== null && props.world_z !== undefined ? " z=" + props.world_z : "") + "</td></tr>" +
          "<tr><td class='k'>Rebuild Chunk</td><td class='v'>chunk_" + props.chunk_key[0] + "_" + props.chunk_key[1] + "</td></tr>" +
          "<tr><td class='k'>Source / License</td><td class='v'>" + escHtml(props.source) + " | " + escHtml(props.license) + " (" + Math.round((props.confidence || 1) * 100) + "%)</td></tr>" +
          tagRows +
        "</table>" +
        "<div style='font-size:10.5px;color:#fcd34d;margin-top:4px;'>External visual comparison only (never scrape):</div>" +
        "<div class='pano-grid'>" +
          "<a class='pano-link' href='" + links.mapillary + "' target='_blank' rel='noopener noreferrer'>Mapillary</a>" +
          "<a class='pano-link' href='" + links.wikimedia + "' target='_blank' rel='noopener noreferrer'>Wikimedia Commons</a>" +
          "<a class='pano-link' href='" + links.yandex + "' target='_blank' rel='noopener noreferrer'>Yandex Panoramas</a>" +
          "<a class='pano-link' href='" + links.gsv + "' target='_blank' rel='noopener noreferrer'>Google Street View</a>" +
        "</div>" +
        "<div class='override-controls'>" +
          "<select id='" + uid + "-act'>" +
            "<option value='modify'>modify</option>" +
            "<option value='suppress'>suppress</option>" +
            "<option value='replace_model'>replace_model</option>" +
            "<option value='add'>add</option>" +
          "</select>" +
          "<select id='" + uid + "-src'>" +
            "<option value='manual'>manual</option>" +
            "<option value='osm'>osm</option>" +
            "<option value='mapillary'>mapillary</option>" +
            "<option value='wikimedia_commons'>wikimedia_commons</option>" +
            "<option value='field_survey'>field_survey</option>" +
          "</select>" +
          "<button type='button' class='btn btn-primary' onclick=\"window.__rusngCopyOverride('" + enc + "', '" + uid + "', this)\">Copy Override YAML</button>" +
        "</div>" +
      "</div>"
    );
  }

  if (typeof L === "undefined") {
    document.getElementById("map").innerHTML =
      "<div style='padding:32px;color:#fcd34d;'>Leaflet CDN script unavailable offline; sidebar search &amp; Override YAML generator remain active.</div>";
    return;
  }

  const map = L.map("map", { preferCanvas: true }).setView([META.center_lat, META.center_lon], 14);

  const osmTiles = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; <a href='https://www.openstreetmap.org/copyright'>OpenStreetMap</a> contributors (ODbL)"
  }).addTo(map);

  const esriImagery = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    {
      maxZoom: 19,
      attribution: "Tiles &copy; Esri (visual reference only)"
    }
  );

  const blankDark = L.gridLayer({ attribution: "Offline Metric Canvas" });

  const roadColors = {
    motorway: "#ef4444",
    motorway_link: "#ef4444",
    trunk: "#f97316",
    trunk_link: "#f97316",
    primary: "#fb923c",
    primary_link: "#fb923c",
    secondary: "#eab308",
    secondary_link: "#eab308",
    tertiary: "#38bdf8",
    tertiary_link: "#38bdf8",
    residential: "#22c55e",
    living_street: "#4ade80",
    unclassified: "#2dd4bf",
    service: "#94a3b8",
    track: "#a16207",
    footway: "#64748b"
  };

  const searchableItems = [];

  function registerFeaturePopup(feature, layer) {
    const p = feature.properties || {};
    layer.on("click", function (ev) {
      L.DomEvent.stopPropagation(ev);
      layer.bindPopup(renderPopupHtml(p), { maxWidth: 360 }).openPopup(ev.latlng);
    });
    searchableItems.push({ props: p, layer: layer });
  }

  // 1. Roads + oneway arrows
  const roadsGroup = L.layerGroup().addTo(map);
  L.geoJSON(DATA.layers.roads, {
    style: function (f) {
      const p = f.properties || {};
      const c = roadColors[p.road_class] || "#22c55e";
      const w = Math.min(8, Math.max(2, (p.lanes || 2) * 1.4));
      return { color: c, weight: w, opacity: 0.88 };
    },
    onEachFeature: function (f, layer) {
      registerFeaturePopup(f, layer);
      const p = f.properties || {};
      if (p.oneway && f.geometry && f.geometry.type === "LineString" && f.geometry.coordinates.length >= 2) {
        const coords = f.geometry.coordinates;
        const midIdx = Math.floor(coords.length / 2);
        const c0 = coords[Math.max(0, midIdx - 1)];
        const c1 = coords[Math.min(coords.length - 1, midIdx)];
        const dLon = (c1[0] - c0[0]) * Math.cos((c0[1] * Math.PI) / 180);
        const dLat = c1[1] - c0[1];
        if (Math.hypot(dLon, dLat) > 1e-7) {
          const angleDeg = (Math.atan2(dLon, dLat) * 180) / Math.PI - 90;
          const icon = L.divIcon({
            className: "oneway-arrow",
            html: "<div style='transform:rotate(" + angleDeg.toFixed(1) + "deg)'>&#9654;</div>",
            iconSize: [14, 14],
            iconAnchor: [7, 7]
          });
          L.marker([c1[1], c1[0]], { icon: icon, interactive: false }).addTo(roadsGroup);
        }
      }
    }
  }).addTo(roadsGroup);

  // 2. Railways
  const railwaysGroup = L.layerGroup().addTo(map);
  L.geoJSON(DATA.layers.railways, {
    style: function (f) {
      const p = f.properties || {};
      if (p.rail_subkind === "platform") {
        return { color: "#38bdf8", weight: 3, fillColor: "#0284c7", fillOpacity: 0.45 };
      }
      return {
        color: p.electrified ? "#c084fc" : "#f59e0b",
        weight: p.bridge ? 4.5 : 3,
        dashArray: p.bridge ? null : "7,4",
        opacity: 0.95
      };
    },
    pointToLayer: function (f, latlng) {
      const p = f.properties || {};
      const isCrossing = p.rail_subkind === "crossing";
      return L.circleMarker(latlng, {
        radius: isCrossing ? 6 : 5,
        color: isCrossing ? "#fef08a" : "#e879f9",
        fillColor: isCrossing ? "#dc2626" : "#7e22ce",
        fillOpacity: 0.9,
        weight: 2
      });
    },
    onEachFeature: registerFeaturePopup
  }).addTo(railwaysGroup);

  // 3. Fuel Stations (AZS) & POIs
  const azsGroup = L.layerGroup().addTo(map);
  L.geoJSON(DATA.layers.azs_pois, {
    pointToLayer: function (f, latlng) {
      const p = f.properties || {};
      const kind = p.poi_kind || p.target_kind;
      const colorMap = {
        azs: ["#10b981", "#065f46", 8],
        signal: ["#facc15", "#854d0e", 5],
        spawn: ["#38bdf8", "#0c4a6e", 7],
        street: ["#94a3b8", "#334155", 4]
      };
      const cfg = colorMap[kind] || ["#60a5fa", "#1e3a8a", 6];
      return L.circleMarker(latlng, {
        radius: cfg[2],
        color: cfg[0],
        fillColor: cfg[1],
        fillOpacity: 0.9,
        weight: 2
      });
    },
    onEachFeature: registerFeaturePopup
  }).addTo(azsGroup);

  // 4. Active Overrides & Affected Chunk Boxes
  const overridesGroup = L.layerGroup().addTo(map);
  L.geoJSON(DATA.layers.affected_chunks, {
    style: {
      color: "#a855f7",
      weight: 1.5,
      dashArray: "5,5",
      fillColor: "#a855f7",
      fillOpacity: 0.08
    },
    onEachFeature: registerFeaturePopup
  }).addTo(overridesGroup);

  L.geoJSON(DATA.layers.overrides, {
    pointToLayer: function (f, latlng) {
      const p = f.properties || {};
      if (p.radius_m && p.radius_m > 0) {
        L.circle(latlng, {
          radius: p.radius_m,
          color: "#e879f9",
          weight: 1,
          fillColor: "#d946ef",
          fillOpacity: 0.14,
          interactive: false
        }).addTo(overridesGroup);
      }
      return L.circleMarker(latlng, {
        radius: 7,
        color: "#fdf4ff",
        fillColor: "#d946ef",
        fillOpacity: 0.95,
        weight: 2
      });
    },
    onEachFeature: registerFeaturePopup
  }).addTo(overridesGroup);

  // 5. Detected Defects & Confidence Flags
  const defectsGroup = L.layerGroup().addTo(map);
  L.geoJSON(DATA.layers.defects, {
    pointToLayer: function (_f, latlng) {
      return L.circleMarker(latlng, {
        radius: 8,
        color: "#fef2f2",
        fillColor: "#ef4444",
        fillOpacity: 0.92,
        weight: 2.5
      });
    },
    onEachFeature: registerFeaturePopup
  }).addTo(defectsGroup);

  L.control.layers(
    {
      "OpenStreetMap (ODbL)": osmTiles,
      "Esri World Imagery (Visual Check)": esriImagery,
      "Offline Blank Canvas": blankDark
    },
    {
      "Roads (Class / Oneway / Lanes)": roadsGroup,
      "Railways (1520mm / Crossings)": railwaysGroup,
      "Fuel Stations (AZS) & POIs": azsGroup,
      "Active Overrides & Rebuild Chunks": overridesGroup,
      "Detected Defects & Flags": defectsGroup
    },
    { collapsed: true }
  ).addTo(map);

  // Sync sidebar checkboxes with map layer groups
  function bindToggle(id, grp) {
    const el = document.getElementById(id);
    el.addEventListener("change", function () {
      if (el.checked) map.addLayer(grp);
      else map.removeLayer(grp);
    });
  }
  bindToggle("tog-roads", roadsGroup);
  bindToggle("tog-railways", railwaysGroup);
  bindToggle("tog-azs", azsGroup);
  bindToggle("tog-overrides", overridesGroup);
  bindToggle("tog-defects", defectsGroup);

  // Approximate local metric transform around origin for empty-map clicks
  const cosLat0 = Math.cos((META.origin_lat * Math.PI) / 180);
  map.on("click", function (ev) {
    const lat = ev.latlng.lat;
    const lon = ev.latlng.lng;
    const approxWx = Number(((lon - META.origin_lon) * 111320 * cosLat0).toFixed(2));
    const approxWy = Number(((lat - META.origin_lat) * 111132).toFixed(2));
    const ck = [Math.floor(approxWx / META.chunk_size_m), Math.floor(approxWy / META.chunk_size_m)];
    const spotProps = {
      feature_id: "map_point",
      name: "Map Location Override",
      target_kind: "custom_model",
      layer: "map_click",
      osm_id: null,
      stable_id: null,
      lon: lon,
      lat: lat,
      world_xy: [approxWx, approxWy],
      world_z: null,
      chunk_key: ck,
      source: "manual",
      license: "ODbL-1.0",
      confidence: 1.0,
      tags: {}
    };
    L.popup({ maxWidth: 360 })
      .setLatLng(ev.latlng)
      .setContent(renderPopupHtml(spotProps))
      .openOn(map);
  });

  // Search box
  const searchInput = document.getElementById("search-input");
  const searchResults = document.getElementById("search-results");
  searchInput.addEventListener("input", function () {
    const q = searchInput.value.trim().toLowerCase();
    searchResults.innerHTML = "";
    if (!q) return;
    const hits = searchableItems.filter(function (it) {
      const p = it.props;
      return (
        (p.name && p.name.toLowerCase().indexOf(q) >= 0) ||
        (p.osm_id !== null && p.osm_id !== undefined && String(p.osm_id).indexOf(q) >= 0) ||
        (p.stable_id && p.stable_id.toLowerCase().indexOf(q) >= 0)
      );
    }).slice(0, 25);

    hits.forEach(function (it) {
      const div = document.createElement("div");
      div.className = "search-item";
      div.textContent =
        "[" + it.props.target_kind + "] " + (it.props.name || it.props.feature_id) +
        (it.props.osm_id ? " (OSM " + it.props.osm_id + ")" : "");
      div.addEventListener("click", function () {
        const ll = [it.props.lat, it.props.lon];
        map.setView(ll, 17);
        L.popup({ maxWidth: 360 })
          .setLatLng(ll)
          .setContent(renderPopupHtml(it.props))
          .openOn(map);
      });
      searchResults.appendChild(div);
    });
  });
})();
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- #
# CLI Entry Point
# --------------------------------------------------------------------------- #


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``scripts/world_inspector.py``."""
    parser = argparse.ArgumentParser(
        description="Generate a self-contained HTML/Leaflet World Inspector for a RusNG BeamNG level.",
    )
    parser.add_argument(
        "--level-dir",
        type=Path,
        default=None,
        help="Path to built BeamNG level directory (e.g. build/levels/ivanovo_city_slice).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to RusNG level/region YAML configuration (e.g. configs/ivanovo_city_slice.yaml).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for self-contained HTML viewer.",
    )
    parser.add_argument(
        "--overrides",
        type=Path,
        default=None,
        help="Optional explicit YAML/JSON override store path (defaults to configs/overrides/<level_id>.yaml).",
    )
    parser.add_argument(
        "--export-template-overrides",
        type=Path,
        default=None,
        help="Write a starter/template overrides YAML file to the given path.",
    )
    parser.add_argument(
        "--chunk-size-m",
        type=float,
        default=None,
        help="Override spatial sector chunk size in metres (defaults to buildings.chunk_size_m).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the World Inspector CLI."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.out is None and args.export_template_overrides is None:
        parser.error("Provide at least one of --out <html_path> or --export-template-overrides <yaml_path>.")

    data = generate_world_inspector(
        level_dir=args.level_dir,
        config_path=args.config,
        out_html=args.out,
        overrides_path=args.overrides,
        export_template_overrides=args.export_template_overrides,
        chunk_size_m=args.chunk_size_m,
    )
    counts = data["meta"]["counts"]
    if args.out is not None:
        print(
            f"[world_inspector] Wrote {args.out} — "
            f"roads={counts['roads']}, railways={counts['railways']}, "
            f"azs_pois={counts['azs_pois']}, overrides={counts['overrides']}, "
            f"defects={counts['defects']}"
        )
    if args.export_template_overrides is not None:
        print(f"[world_inspector] Exported overrides template -> {args.export_template_overrides}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
