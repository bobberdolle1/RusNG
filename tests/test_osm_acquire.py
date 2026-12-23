"""Offline regression tests for OSM acquisition and coverage evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely import Point, box
from shapely.geometry import mapping, shape

from ivanovo2beam.config import ConfigError
from ivanovo2beam.gis.projection import BBox
from ivanovo2beam.osm import acquire
from ivanovo2beam.osm.fetch import cache_paths, default_query
from ivanovo2beam.osm.pbf import write_osm_pbf
from ivanovo2beam.osm.types import OsmData, OverpassError

BBOX = BBox(41.0, 57.0, 41.03, 57.03)
XML = '<osm version="0.6"><node id="1" lat="57.01" lon="41.01"/></osm>'


def cache_tile(cache: Path, tile: BBox, xml: str = XML, *, query: str | None = None) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    file, meta = cache_paths(cache, tile, query)
    file.write_bytes(xml.encode())
    meta.write_text(
        json.dumps(
            {
                "request": {"bbox": tile.as_tuple(), "query": query or default_query(tile)},
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                "fetched_utc": "2026-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    return file


def _pbf(file: Path, lon: float, lat: float, footprint=None) -> None:
    write_osm_pbf(file, OsmData(nodes={1: (lon, lat)}))
    if footprint is not None:
        file.with_suffix(file.suffix + ".coverage.json").write_text(
            json.dumps(
                {
                    "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                    "provider": "synthetic fixture",
                    "snapshot": "2026-01-01",
                    "coverage": mapping(footprint),
                }
            ),
            encoding="utf-8",
        )


@pytest.fixture
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected Overpass request")

    monkeypatch.setattr(acquire, "fetch_overpass", forbidden)


def test_partial_union_keeps_real_interior_gap(tmp_path, no_network):
    cfg = SimpleNamespace(cache_path=lambda _: tmp_path)
    for west, south, east, north in [
        (41.0, 57.0, 41.01, 57.03),
        (41.02, 57.0, 41.03, 57.03),
        (41.008, 57.0, 41.022, 57.01),
        (41.008, 57.02, 41.022, 57.03),
    ]:
        cache_tile(tmp_path, BBox(west, south, east, north))
    # A custom or unrelated extract cannot fill the interior gap.
    cache_tile(tmp_path, BBox(41.01, 57.01, 41.02, 57.02), query="[out:xml];node(1);out;")
    cache_tile(tmp_path, BBox(12.0, 42.0, 12.02, 42.02))
    _, result = acquire.fetch_level_osm(cfg, BBOX, budget_s=0)
    coverage = result["coverage"]
    assert not coverage["complete"]
    assert shape(coverage["uncovered"]).covers(Point(41.015, 57.015))
    assert len(coverage["sources"]) == 4
    with pytest.raises(acquire.IncompleteOsmCoverage, match="coverage is incomplete") as caught:
        acquire.fetch_level_osm(cfg, BBOX, budget_s=0, require_complete=True)
    assert caught.value.report["coverage"] == coverage
    assert len(caught.value.report["tile_status"]) == result["tiles_requested"]


def test_resumes_after_partial_or_truncated_cache(tmp_path, monkeypatch):
    cfg = SimpleNamespace(cache_path=lambda _: tmp_path)
    tiles = [acquire._outward_tile(t) for t in acquire.osm_bbox_tiles(*BBOX.as_tuple())]
    assert len(tiles) >= 3
    cache_tile(tmp_path, tiles[0])
    corrupt = cache_tile(tmp_path, tiles[1], XML.removesuffix("</osm>"))
    calls = []

    def fake_fetch(tile, cache, *, force, deadline, cooldowns):
        calls.append((tile, force))
        if tile == tiles[-1] and sum(t == tile for t, _ in calls) == 1:
            raise OverpassError("temporary mirror failure")
        xml = XML.replace('lon="41.01"', 'lon="41.02"') if tile == tiles[-1] else XML
        return cache_tile(cache, tile, xml)

    monkeypatch.setattr(acquire, "fetch_overpass", fake_fetch)
    data, info = acquire.fetch_level_osm(cfg, BBOX, require_complete=True)
    assert info["coverage"]["complete"]
    assert info["tiles_succeeded"] == info["tiles_requested"]
    assert info["coverage"]["uncovered"] is None
    assert (tiles[1], True) in calls
    assert sum(t == tiles[-1] for t, _ in calls) == 2
    assert calls[-1][0] == tiles[-1]
    assert all(t != tiles[0] for t, _ in calls)
    assert corrupt.read_text() == XML

    monkeypatch.setattr(
        acquire, "fetch_overpass", lambda *args, **kwargs: pytest.fail("cache did not resume")
    )
    replay, resumed = acquire.fetch_level_osm(cfg, BBOX, require_complete=True, budget_s=0)
    assert replay.nodes == data.nodes
    assert resumed["coverage"] == info["coverage"]
    assert {t["status"] for t in resumed["tile_status"]} == {"cached"}


def test_wrong_area_pbf_is_not_selected_by_name(tmp_path, no_network):
    wrong = tmp_path / "a.osm.pbf"
    good = tmp_path / "z.osm.pbf"
    _pbf(wrong, 10.1, 50.1)
    _pbf(good, 41.01, 57.01, box(*BBOX.as_tuple()))
    cfg = SimpleNamespace(cache_path=lambda _: tmp_path)
    _, result = acquire.fetch_level_osm(cfg, BBOX)
    assert result["coverage"]["complete"]
    assert result["coverage"]["sources"][0]["file"] == good.name
    pbf_sidecar = good.with_suffix(good.suffix + ".coverage.json")
    pbf_sidecar.unlink()
    _, preview = acquire.fetch_level_osm(cfg, BBOX)
    assert preview["coverage"]["sources"][0]["file"] == good.name
    assert preview["pbf_rejected"][0]["file"] == wrong.name
    with pytest.raises(ConfigError, match="no nodes in the requested area"):
        acquire.fetch_level_osm(cfg, BBOX, pbf_path=wrong, require_complete=True)


def test_strict_pbf_needs_real_matching_coverage_polygon(tmp_path, no_network):
    pbf = tmp_path / "region.osm.pbf"
    cfg = SimpleNamespace(cache_path=lambda _: tmp_path)
    _pbf(pbf, 41.01, 57.01)
    _, preview = acquire.fetch_level_osm(cfg, BBOX, pbf_path=pbf)
    assert preview["coverage"]["basis"] == "unverified_pbf"
    assert not preview["coverage"]["complete"]
    with pytest.raises(ConfigError, match="coverage sidecar is missing"):
        acquire.fetch_level_osm(cfg, BBOX, pbf_path=pbf, require_complete=True)

    footprint = box(*BBOX.as_tuple()).difference(box(41.012, 57.012, 41.018, 57.018))
    _pbf(pbf, 41.01, 57.01, footprint)
    with pytest.raises(ConfigError, match="polygon does not cover"):
        acquire.fetch_level_osm(cfg, BBOX, pbf_path=pbf, require_complete=True)

    _pbf(pbf, 41.01, 57.01, box(*BBOX.as_tuple()))
    _, release = acquire.fetch_level_osm(cfg, BBOX, pbf_path=pbf, require_complete=True)
    source = release["coverage"]["sources"][0]
    assert release["coverage"]["complete"]
    assert source["sha256"] == hashlib.sha256(pbf.read_bytes()).hexdigest()
    assert source["provider"] == "synthetic fixture"
    assert "coverage_sha256" in source
    pbf.write_bytes(pbf.read_bytes() + b"oops")
    with pytest.raises(ConfigError, match="SHA-256 does not match"):
        acquire.fetch_level_osm(cfg, BBOX, pbf_path=pbf, require_complete=True)


def test_strict_download_reports_gap_json_even_without_inputs(tmp_path, monkeypatch, capsys, no_network):
    from ivanovo2beam import cli

    dem = tmp_path / "dem.tif"
    dem.write_bytes(b"fixture")
    cfg = SimpleNamespace(cache_path=lambda _: tmp_path, terrain_source="test", terrain_resolution_m=30)
    monkeypatch.setattr(cli, "_load", lambda _: cfg)
    monkeypatch.setattr("ivanovo2beam.build._level_geographic_bbox", lambda *_a, **_kw: (BBOX, None, None))
    monkeypatch.setattr("ivanovo2beam.terrain.dem.fetch_dem", lambda *_a, **_kw: dem)

    assert cli.main(["--json", "download", "--osm-budget-s", "0", "--require-complete-osm"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert not result["osm"]["coverage"]["complete"]
    assert {row["status"] for row in result["osm"]["tile_status"]} == {"skipped"}
