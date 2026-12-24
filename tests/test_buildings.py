"""Tests for building generation.

The two things worth pinning here are the shape of the generated geometry and
the validity of the COLLADA. A building mesh that is inside-out, open at the
bottom, or has no collision volume produces a level that looks subtly wrong in
ways that are very hard to diagnose from inside the game, so the mesh is checked
directly: closed, correctly wound, above ground, and with a plausible triangle
count for its footprint.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from ivanovo2beam.buildings.export import (
    UNIQUE_AREA_M2,
    build_archetypes,
    choose_prototypes,
    export_buildings,
)
from ivanovo2beam.buildings.footprints import (
    BUILDING_CLASSES,
    BuildingFootprint,
    building_class_for,
    ensure_counter_clockwise,
    extract_buildings,
    footprint_ring_area,
    parse_height_m,
    parse_levels,
)
from ivanovo2beam.buildings.mesh import (
    Mesh,
    extrude_footprint,
    mesh_to_dae_xml,
    roof_height_for,
    write_dae,
)
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData, OsmWay

BBOX = BBox(west=39.0, south=56.1, east=43.2, north=57.8)
COLLADA_NS = "{http://www.collada.org/2005/11/COLLADASchema}"


@pytest.fixture(scope="module")
def projection():
    return make_projection(BBOX, origin_lon=40.97393, origin_lat=56.99987)


def rectangle(width: float, height: float, x: float = 0.0, y: float = 0.0) -> np.ndarray:
    """Return a closed, counter-clockwise rectangular ring."""
    return np.array(
        [
            [x, y],
            [x + width, y],
            [x + width, y + height],
            [x, y + height],
            [x, y],
        ],
        dtype=np.float64,
    )


class TestHeightAndLevelsParsing:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [("12", 12.0), ("12 m", 12.0), ("12.5", 12.5), ("12,5", 12.5), ("40'", 12.192)],
    )
    def test_heights(self, value: str, expected: float) -> None:
        assert parse_height_m(value) == pytest.approx(expected, rel=1e-3)

    @pytest.mark.parametrize("value", [None, "", "tall", "0.5", "900"])
    def test_implausible_heights_rejected(self, value: str | None) -> None:
        assert parse_height_m(value) is None

    @pytest.mark.parametrize(("value", "expected"), [("5", 5.0), ("5.0", 5.0), ("12", 12.0)])
    def test_levels(self, value: str, expected: float) -> None:
        assert parse_levels(value) == expected

    @pytest.mark.parametrize("value", [None, "", "many", "0", "100"])
    def test_implausible_levels_rejected(self, value: str | None) -> None:
        assert parse_levels(value) is None


class TestClassification:
    @pytest.mark.parametrize(
        ("tag", "expected"),
        [
            ("house", "house"),
            ("detached", "house"),
            ("apartments", "apartments"),
            ("residential", "apartments"),
            ("industrial", "industrial"),
            ("warehouse", "industrial"),
            ("commercial", "commercial"),
            ("retail", "commercial"),
            ("garage", "garage"),
            ("garages", "garage"),
            ("shed", "shed"),
            ("barn", "shed"),
            ("school", "school"),
            ("hospital", "hospital"),
            ("church", "church"),
            ("  HOUSE  ", "house"),
        ],
    )
    def test_known_values(self, tag: str, expected: str) -> None:
        assert building_class_for(tag).key == expected

    def test_unknown_and_missing_values_fall_back(self) -> None:
        assert building_class_for("something_new").key == "yes"
        assert building_class_for(None).key == "yes"
        assert building_class_for("yes").key == "yes"

    def test_every_class_has_sane_defaults(self) -> None:
        for key, spec in BUILDING_CLASSES.items():
            assert spec.levels > 0, key
            assert spec.level_height_m > 0, key
            assert spec.height_m > 0, key
            assert spec.roof in {"flat", "gable", "hip"}, key
            assert len(spec.colour) == 3
            assert all(0.0 <= c <= 1.0 for c in spec.colour), key


class TestRingGeometry:
    def test_signed_area_sign_follows_winding(self) -> None:
        ccw = rectangle(10.0, 10.0)
        assert footprint_ring_area(ccw) > 0
        assert footprint_ring_area(ccw[::-1]) < 0

    def test_ensure_counter_clockwise_flips_clockwise_rings(self) -> None:
        flipped = ensure_counter_clockwise(rectangle(10.0, 10.0)[::-1])
        assert footprint_ring_area(flipped) > 0

    def test_ensure_counter_clockwise_leaves_ccw_alone(self) -> None:
        original = rectangle(10.0, 10.0)
        assert np.array_equal(ensure_counter_clockwise(original), original)


def _make_osm(projection, shapes):
    """Build OsmData, sharing node ids between coincident coordinates."""
    nodes: dict[int, tuple[float, float]] = {}
    node_ids: dict[tuple[float, float], int] = {}
    ways: list[OsmWay] = []
    next_id = 1
    for osm_id, (coords, tags) in enumerate(shapes, start=1):
        refs = []
        for x, y in coords:
            key = (round(float(x), 6), round(float(y), 6))
            if key not in node_ids:
                lon, lat = projection.world_to_geo(x, y)
                nodes[next_id] = (lon, lat)
                node_ids[key] = next_id
                next_id += 1
            refs.append(node_ids[key])
        ways.append(OsmWay(id=osm_id, nodes=tuple(refs), tags=dict(tags)))
    return OsmData(nodes=nodes, node_tags={}, ways=ways, relations=[], source="test")


class TestExtraction:
    _osm = staticmethod(_make_osm)

    def test_extracts_a_simple_building(self, projection) -> None:
        osm = self._osm(
            projection, [(rectangle(12.0, 8.0).tolist(), {"building": "house", "height": "7"})]
        )
        buildings, stats = extract_buildings(osm, projection)
        assert len(buildings) == 1
        assert stats.buildings == 1
        assert buildings[0].klass == "house"
        assert buildings[0].height_m == pytest.approx(7.0)
        assert buildings[0].height_source == "height"
        assert buildings[0].area_m2 == pytest.approx(96.0, rel=1e-2)

    def test_levels_drive_height_when_height_is_absent(self, projection) -> None:
        osm = self._osm(
            projection,
            [(rectangle(20.0, 15.0).tolist(), {"building": "apartments", "building:levels": "9"})],
        )
        building = extract_buildings(osm, projection)[0][0]
        spec = BUILDING_CLASSES["apartments"]
        assert building.height_m == pytest.approx(9 * spec.level_height_m)
        assert building.height_source == "levels"

    def test_class_default_is_the_last_resort(self, projection) -> None:
        osm = self._osm(projection, [(rectangle(12.0, 8.0).tolist(), {"building": "yes"})])
        building = extract_buildings(osm, projection)[0][0]
        assert building.height_source == "default"
        assert building.height_m == pytest.approx(BUILDING_CLASSES["yes"].height_m)

    def test_open_ways_are_ignored(self, projection) -> None:
        open_way = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
        osm = self._osm(projection, [(open_way, {"building": "house"})])
        buildings, _ = extract_buildings(osm, projection)
        assert buildings == []

    def test_non_building_ways_are_ignored(self, projection) -> None:
        osm = self._osm(projection, [(rectangle(12.0, 8.0).tolist(), {"landuse": "grass"})])
        assert extract_buildings(osm, projection)[0] == []

    def test_tiny_footprints_are_dropped(self, projection) -> None:
        osm = self._osm(projection, [(rectangle(1.0, 1.0).tolist(), {"building": "yes"})])
        buildings, stats = extract_buildings(osm, projection)
        assert buildings == []
        assert stats.skipped_area == 1

    def test_footprints_outside_the_clip_are_dropped(self, projection) -> None:
        osm = self._osm(
            projection,
            [
                (rectangle(12.0, 8.0, 0.0, 0.0).tolist(), {"building": "house"}),
                (rectangle(12.0, 8.0, 5000.0, 5000.0).tolist(), {"building": "house"}),
            ],
        )
        buildings, _ = extract_buildings(
            osm, projection, clip_bounds=(-100.0, -100.0, 100.0, 100.0)
        )
        assert len(buildings) == 1

    def test_simplification_reduces_vertex_count(self, projection) -> None:
        # A near-circle traced with many vertices: geometrically a blob, but the
        # OSM data may carry fifty points for it.
        angles = np.linspace(0.0, 2 * math.pi, 49)
        circle = [(20 + 10 * math.cos(a), 20 + 10 * math.sin(a)) for a in angles]
        osm = self._osm(projection, [(circle, {"building": "yes"})])
        coarse = extract_buildings(osm, projection, simplify_tolerance_m=2.0)[0][0]
        assert coarse.ring.shape[0] < len(circle)

    def test_max_buildings_keeps_the_largest(self, projection) -> None:
        shapes = [
            (rectangle(10.0 + i * 10, 10.0 + i * 10, i * 100.0, 0.0).tolist(), {"building": "yes"})
            for i in range(5)
        ]
        osm = self._osm(projection, shapes)
        buildings, _ = extract_buildings(osm, projection, max_buildings=2)
        assert len(buildings) == 2
        assert buildings[0].area_m2 > buildings[1].area_m2

    def test_multipolygon_buildings_are_extracted(self, projection) -> None:
        from ivanovo2beam.osm.types import OsmRelation

        osm = self._osm(projection, [(rectangle(12.0, 8.0).tolist(), {"building": "house"})])
        osm.relations.append(
            OsmRelation(
                id=99, members=(("way", 1, "outer"),), tags={"type": "multipolygon", "building": "yes"}
            )
        )
        buildings, stats = extract_buildings(osm, projection)
        assert stats.relations == 1
        assert len(buildings) == 1
        assert buildings[0].osm_id == -99

    def test_degenerate_multipolygons_are_counted_as_skipped(self, projection) -> None:
        from ivanovo2beam.osm.types import OsmRelation

        osm = OsmData(nodes={}, node_tags={}, ways=[], relations=[], source="test")
        osm.relations.append(
            OsmRelation(
                id=99, members=(("way", 9999, "outer"),), tags={"type": "multipolygon", "building": "yes"}
            )
        )
        _, stats = extract_buildings(osm, projection)
        assert stats.skipped_relations == 1

    def test_stats_break_down_by_class_and_source(self, projection) -> None:
        osm = self._osm(
            projection,
            [
                (rectangle(12.0, 8.0, 0.0, 0.0).tolist(), {"building": "house", "height": "6"}),
                (rectangle(12.0, 8.0, 100.0, 0.0).tolist(), {"building": "house"}),
                (rectangle(30.0, 20.0, 200.0, 0.0).tolist(), {"building": "apartments"}),
            ],
        )
        _, stats = extract_buildings(osm, projection)
        data = stats.as_dict()
        assert data["by_class"]["house"] == 2
        assert data["by_class"]["apartments"] == 1
        assert data["by_height_source"]["height"] == 1
        assert sum(data["by_height_source"].values()) == 3
        assert data["total_area_km2"] > 0


class TestMeshGeneration:
    def test_flat_roof_mesh_is_closed_and_above_ground(self) -> None:
        mesh = extrude_footprint(rectangle(10.0, 8.0), height_m=5.0, roof="flat")
        low, high = mesh.bounds_z()
        assert low == pytest.approx(0.0)
        assert high == pytest.approx(5.0)
        assert mesh.triangle_count > 0

    def test_walls_produce_two_triangles_per_edge(self) -> None:
        # 4 edges -> 8 wall triangles, plus a roof and a ground cap.
        mesh = extrude_footprint(rectangle(10.0, 8.0), height_m=5.0, roof="flat")
        assert mesh.triangle_count >= 8

    def test_gable_roof_rises_above_the_wall_height(self) -> None:
        mesh = extrude_footprint(rectangle(10.0, 8.0), height_m=5.0, roof="gable")
        low, high = mesh.bounds_z()
        assert low == pytest.approx(0.0)
        assert high > 5.0

    def test_flat_roof_does_not_rise(self) -> None:
        mesh = extrude_footprint(rectangle(10.0, 8.0), height_m=5.0, roof="flat")
        assert mesh.bounds_z()[1] == pytest.approx(5.0)

    def test_hip_roof_is_at_most_as_tall_as_a_gable(self) -> None:
        gable = extrude_footprint(rectangle(20.0, 10.0), height_m=5.0, roof="gable")
        hip = extrude_footprint(rectangle(20.0, 10.0), height_m=5.0, roof="hip")
        assert hip.bounds_z()[1] > 5.0
        assert hip.bounds_z()[1] <= gable.bounds_z()[1] + 1e-6

    def test_clockwise_ring_still_produces_outward_wall_normals(self) -> None:
        """OSM ways are often traced clockwise; walls must still face outwards."""
        cw_ring = rectangle(12.0, 8.0)[::-1].copy()
        mesh = extrude_footprint(cw_ring, height_m=5.0, roof="gable")
        wall_tris = [t for t in mesh.triangles if abs(mesh.normals[t[0][1]][2]) < 0.9]
        assert wall_tris
        for tri in wall_tris:
            pts = [mesh.positions[vi] for vi, _ in tri]
            n = mesh.normals[tri[0][1]]
            cx = sum(p[0] for p in pts) / 3.0
            cy = sum(p[1] for p in pts) / 3.0
            assert n[0] * cx + n[1] * cy > 0

    def test_rotated_footprint_normals_match_triangle_geometry(self) -> None:
        """Rotating back from the ridge-aligned frame must rotate normals too."""
        angle = math.radians(37.0)
        c, s = math.cos(angle), math.sin(angle)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        rotated_ring = rectangle(20.0, 8.0) @ rot.T
        mesh = extrude_footprint(rotated_ring, height_m=6.0, roof="gable")
        for tri in mesh.triangles:
            a, b, d = (np.array(mesh.positions[vi]) for vi, _ in tri)
            geom_n = np.cross(b - a, d - a)
            norm = float(np.linalg.norm(geom_n))
            if norm < 1e-9:
                continue
            geom_n = geom_n / norm
            stored_n = np.array(mesh.normals[tri[0][1]])
            assert float(np.dot(geom_n, stored_n)) > 0.999

    def test_concave_l_shaped_footprint_does_not_bridge_concavity(self) -> None:
        """Constrained triangulation must not span triangles across an empty courtyard."""
        l_ring = np.array(
            [[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [4.0, 4.0], [4.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
            dtype=np.float64,
        )
        mesh = extrude_footprint(l_ring, height_m=5.0, roof="flat")
        top_area = 0.0
        for tri in mesh.triangles:
            if mesh.normals[tri[0][1]][2] > 0.9:
                ax, ay, _ = mesh.positions[tri[0][0]]
                bx, by, _ = mesh.positions[tri[1][0]]
                cx, cy, _ = mesh.positions[tri[2][0]]
                top_area += 0.5 * abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
        # True L-shape area is 10*4 + 4*6 = 64 m^2 (convex hull would be 82 m^2).
        assert top_area == pytest.approx(64.0, abs=0.05)

    def test_geometry_is_centred_on_the_footprint(self) -> None:
        """A TSStatic places the mesh by position alone, so it must be centred."""
        ring = rectangle(20.0, 10.0, 500.0, -300.0)
        mesh = extrude_footprint(ring, height_m=6.0, roof="flat")
        xs = [p[0] for p in mesh.positions]
        ys = [p[1] for p in mesh.positions]
        assert abs((min(xs) + max(xs)) / 2) < 0.01
        assert abs((min(ys) + max(ys)) / 2) < 0.01

    def test_footprint_extent_is_preserved(self) -> None:
        mesh = extrude_footprint(rectangle(20.0, 10.0), height_m=6.0, roof="flat")
        xs = [p[0] for p in mesh.positions]
        assert (max(xs) - min(xs)) == pytest.approx(20.0, abs=0.01)

    def test_mesh_has_outward_normals(self) -> None:
        """A building whose walls face inwards is invisible from outside."""
        mesh = extrude_footprint(rectangle(10.0, 10.0), height_m=5.0, roof="flat")
        outward = 0
        for triangle in mesh.triangles:
            points = [mesh.positions[vi] for vi, _ in triangle]
            normals = [mesh.normals[ni] for _, ni in triangle]
            # Wall triangles are vertical; their normal should point away from
            # the centre, i.e. have a positive dot with the face-centre offset.
            n = normals[0]
            if abs(n[2]) > 0.9:
                continue
            cx = sum(p[0] for p in points) / 3
            cy = sum(p[1] for p in points) / 3
            if n[0] * cx + n[1] * cy > 0:
                outward += 1
        assert outward > 0, "no wall triangles found"
        wall_triangles = [
            t
            for t in mesh.triangles
            if abs(mesh.normals[t[0][1]][2]) < 0.9
        ]
        assert outward == len(wall_triangles), "some wall normals point inwards"

    def test_rejects_bad_input(self) -> None:
        with pytest.raises(ValueError, match="height_m must be positive"):
            extrude_footprint(rectangle(10.0, 10.0), height_m=0.0)
        with pytest.raises(ValueError, match="closed polygon"):
            extrude_footprint(np.array([[0.0, 0.0], [1.0, 0.0]]), height_m=5.0)

    def test_deterministic(self) -> None:
        first = extrude_footprint(rectangle(10.0, 8.0), height_m=5.0, roof="gable")
        second = extrude_footprint(rectangle(10.0, 8.0), height_m=5.0, roof="gable")
        assert first.positions == second.positions
        assert first.triangles == second.triangles

    def test_roof_height_scales_with_depth_and_is_bounded(self) -> None:
        small = roof_height_for(rectangle(4.0, 4.0), "gable")
        large = roof_height_for(rectangle(60.0, 60.0), "gable")
        assert small >= 0.8
        assert large <= 4.5
        assert large > small

    def test_flat_roof_has_no_roof_height(self) -> None:
        assert roof_height_for(rectangle(10.0, 10.0), "flat") == 0.0

    def test_sliver_triangles_are_not_emitted(self) -> None:
        """A degenerate footprint must not produce zero-area triangles."""
        ring = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 1e-9], [0.0, 1e-9], [0.0, 0.0]])
        try:
            mesh = extrude_footprint(ring, height_m=3.0, roof="flat")
        except ValueError:
            return  # refusing degenerate input outright is also correct
        for triangle in mesh.triangles:
            a, b, c = (mesh.positions[vi] for vi, _ in triangle)
            u = np.array(b) - np.array(a)
            v = np.array(c) - np.array(a)
            assert np.linalg.norm(np.cross(u, v)) > 1e-12


class TestCollada:
    def _mesh(self) -> Mesh:
        return extrude_footprint(rectangle(10.0, 8.0), height_m=5.0, roof="gable")

    def test_output_is_well_formed_xml(self) -> None:
        xml = mesh_to_dae_xml(self._mesh(), name="t", material_name="m", colour=(0.5, 0.5, 0.5))
        root = ET.fromstring(xml)
        assert root.tag == f"{COLLADA_NS}COLLADA"
        assert root.get("version") == "1.4.1"

    def test_declares_metres_and_z_up(self) -> None:
        """BeamNG 0.39 is Z-up; a Y-up export would lay every building on its side."""
        xml = mesh_to_dae_xml(self._mesh(), name="t", material_name="m", colour=(0.5, 0.5, 0.5))
        root = ET.fromstring(xml)
        unit = root.find(f"{COLLADA_NS}asset/{COLLADA_NS}unit")
        up = root.find(f"{COLLADA_NS}asset/{COLLADA_NS}up_axis")
        assert unit is not None and unit.get("meter") == "1"
        assert up is not None and up.text == "Z_UP"

    def test_contains_the_elements_the_engine_reads(self) -> None:
        xml = mesh_to_dae_xml(self._mesh(), name="t", material_name="m", colour=(0.5, 0.5, 0.5))
        root = ET.fromstring(xml)
        assert root.find(f"{COLLADA_NS}library_effects") is not None
        assert root.find(f"{COLLADA_NS}library_materials") is not None
        geometry = root.find(f"{COLLADA_NS}library_geometries/{COLLADA_NS}geometry")
        assert geometry is not None
        assert root.find(f"{COLLADA_NS}library_visual_scenes") is not None
        assert root.find(f"{COLLADA_NS}scene") is not None
        triangles = geometry.find(f"{COLLADA_NS}mesh/{COLLADA_NS}triangles")
        assert triangles is not None and int(triangles.get("count", "0")) > 0

    def test_index_counts_are_consistent(self) -> None:
        """Every index in <p> must address a real vertex and normal."""
        mesh = self._mesh()
        xml = mesh_to_dae_xml(mesh, name="t", material_name="m", colour=(0.5, 0.5, 0.5))
        root = ET.fromstring(xml)
        mesh_el = root.find(f"{COLLADA_NS}library_geometries/{COLLADA_NS}geometry/{COLLADA_NS}mesh")
        assert mesh_el is not None
        positions = mesh_el.find(f"{COLLADA_NS}source[@id='t-mesh-positions']/{COLLADA_NS}float_array")
        normals = mesh_el.find(f"{COLLADA_NS}source[@id='t-mesh-normals']/{COLLADA_NS}float_array")
        assert positions is not None and normals is not None
        n_vertices = int(positions.get("count", "0")) // 3
        n_normals = int(normals.get("count", "0")) // 3
        assert n_vertices == len(mesh.positions)
        assert n_normals == len(mesh.normals)
        p = mesh_el.find(f"{COLLADA_NS}triangles/{COLLADA_NS}p")
        assert p is not None and p.text
        values = [int(v) for v in p.text.split()]
        # 3 indices per corner (vertex, normal, uv) * 3 corners = 9 values per triangle
        assert len(values) == mesh.triangle_count * 9
        assert max(values[0::3]) < n_vertices
        assert max(values[1::3]) < n_normals

    def test_deterministic_bytes(self, tmp_path: Path) -> None:
        mesh = self._mesh()
        first = tmp_path / "a.dae"
        second = tmp_path / "b.dae"
        write_dae(first, mesh, name="t", material_name="m", colour=(0.4, 0.4, 0.4))
        write_dae(second, mesh, name="t", material_name="m", colour=(0.4, 0.4, 0.4))
        assert first.read_bytes() == second.read_bytes()

    def test_refuses_empty_mesh(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="refusing to write an empty mesh"):
            write_dae(tmp_path / "e.dae", Mesh(), name="t", material_name="m", colour=(0, 0, 0))


class TestArchetypes:
    def _buildings(self, count: int = 40) -> list[BuildingFootprint]:
        out = []
        for i in range(count):
            size = 8.0 + (i % 7) * 2.0
            ring = rectangle(size, size * 0.8, i * 30.0, 0.0)
            out.append(
                BuildingFootprint(
                    osm_id=i + 1,
                    ring=ring,
                    klass="house" if i % 3 else "apartments",
                    height_m=6.0 + (i % 4),
                    levels=2.0,
                    name="",
                    area_m2=float(size * size * 0.8),
                    height_source="default",
                )
            )
        return out

    def test_prototypes_cover_each_class(self) -> None:
        prototypes = choose_prototypes(self._buildings(), variants_per_class=3)
        keys = set(prototypes)
        assert any(k.startswith("house_") for k in keys)
        assert any(k.startswith("apartments_") for k in keys)

    def test_prototype_count_is_bounded_by_variants(self) -> None:
        prototypes = choose_prototypes(self._buildings(), variants_per_class=2)
        per_class: dict[str, int] = {}
        for key in prototypes:
            klass = key.rsplit("_", 1)[0]
            per_class[klass] = per_class.get(klass, 0) + 1
        assert all(count <= 2 for count in per_class.values())

    def test_single_building_class_still_yields_a_prototype(self) -> None:
        prototypes = choose_prototypes(self._buildings(1), variants_per_class=4)
        assert len(prototypes) == 1

    def test_no_buildings_yields_no_prototypes(self) -> None:
        assert choose_prototypes([]) == {}

    def test_archetypes_are_written_and_named(self, tmp_path: Path) -> None:
        prototypes = choose_prototypes(self._buildings(), variants_per_class=2)
        archetypes = build_archetypes(
            prototypes,
            level_id="lvl",
            shapes_dir=tmp_path / "shapes",
            asset_prefix="/levels/lvl/art/shapes/buildings",
        )
        assert archetypes
        for key, archetype in archetypes.items():
            assert archetype.dae_path == f"/levels/lvl/art/shapes/buildings/{key}.dae"
            assert archetype.triangle_count > 0
            assert (tmp_path / "shapes" / f"{key}.dae").is_file()
            ET.fromstring((tmp_path / "shapes" / f"{key}.dae").read_text(encoding="utf-8"))


class TestExport:
    def _buildings(self, small: int = 20, large: int = 2) -> list[BuildingFootprint]:
        out = []
        for i in range(small):
            out.append(
                BuildingFootprint(
                    osm_id=100 + i,
                    ring=rectangle(10.0, 8.0, i * 25.0, 0.0),
                    klass="house",
                    height_m=6.0,
                    levels=2.0,
                    name="",
                    area_m2=80.0,
                    height_source="default",
                )
            )
        for i in range(large):
            out.append(
                BuildingFootprint(
                    osm_id=900 + i,
                    ring=rectangle(60.0, 40.0, i * 200.0, 300.0),
                    klass="industrial",
                    height_m=9.0,
                    levels=1.0,
                    name="",
                    area_m2=2400.0,
                    height_source="height",
                )
            )
        return out

    class _FlatBuild:
        """Minimal stand-in for TerrainBuild, enough to seat buildings."""

        def __init__(self) -> None:
            self.elevations = np.full((64, 64), 120.0)
            self.origin_x = -320.0
            self.origin_y = -320.0
            self.cell_size_m = 10.0

    _osm = staticmethod(_make_osm)

    def test_large_buildings_get_their_own_mesh(self, tmp_path: Path) -> None:
        objects, stats = export_buildings(
            self._buildings(), self._FlatBuild(), level_id="lvl", level_dir=tmp_path, batch_chunks=False
        )
        assert stats.unique_meshes == 2
        assert stats.instances == 20
        # Exact meshes are named after the source way and are not scaled.
        exact = [o for o in objects if "/b9" in o["shapeName"]]
        assert len(exact) == 2
        assert all(o["scale"] == [1.0, 1.0, 1.0] for o in exact)

    def test_instances_share_a_small_mesh_library(self, tmp_path: Path) -> None:
        """The whole point: 20 houses must not become 20 distinct meshes."""
        objects, stats = export_buildings(
            self._buildings(), self._FlatBuild(), level_id="lvl", level_dir=tmp_path, batch_chunks=False
        )
        shared = {o["shapeName"] for o in objects if "/b9" not in o["shapeName"]}
        assert 0 < len(shared) <= 4
        assert stats.archetypes == len(shared)
        assert stats.instances == 20
        assert len(list((tmp_path / "art" / "shapes" / "buildings").glob("*.dae"))) == (
            stats.archetypes + stats.unique_meshes
        )

    def test_objects_carry_the_fields_beamng_needs(self, tmp_path: Path) -> None:
        objects, _ = export_buildings(
            self._buildings(), self._FlatBuild(), level_id="lvl", level_dir=tmp_path, batch_chunks=False
        )
        for obj in objects:
            assert obj["class"] == "TSStatic"
            assert obj["shapeName"].startswith("/levels/lvl/")
            assert obj["collisionType"] == "Visible Mesh Final"
            assert obj["useInstanceRenderData"] is True
            assert len(obj["position"]) == 3
            assert len(obj["scale"]) == 3
            assert all(s > 0 for s in obj["scale"]), obj["scale"]
            assert obj["persistentId"]

    def test_buildings_are_seated_on_the_ground(self, tmp_path: Path) -> None:
        objects, _ = export_buildings(
            self._buildings(), self._FlatBuild(), level_id="lvl", level_dir=tmp_path, batch_chunks=False
        )
        assert all(o["position"][2] == pytest.approx(120.0) for o in objects)

    def test_persistent_ids_are_unique_and_stable(self, tmp_path: Path) -> None:
        first, _ = export_buildings(
            self._buildings(), self._FlatBuild(), level_id="lvl", level_dir=tmp_path / "a"
        )
        second, _ = export_buildings(
            self._buildings(), self._FlatBuild(), level_id="lvl", level_dir=tmp_path / "b"
        )
        ids = [o["persistentId"] for o in first]
        assert len(set(ids)) == len(ids)
        assert ids == [o["persistentId"] for o in second]

    def test_max_instances_keeps_the_largest(self, tmp_path: Path) -> None:
        objects, stats = export_buildings(
            self._buildings(),
            self._FlatBuild(),
            level_id="lvl",
            level_dir=tmp_path,
            batch_chunks=False,
            max_instances=5,
        )
        assert stats.buildings == 5
        assert len(objects) == 5

    def test_spatial_chunk_batching(self, tmp_path: Path) -> None:
        """Batch buildings into sector .dae files with Colmesh-1 and nulldetail LOD."""
        objects, stats = export_buildings(
            self._buildings(), self._FlatBuild(), level_id="lvl", level_dir=tmp_path, batch_chunks=True
        )
        assert stats.chunks > 0
        assert stats.buildings == 22
        assert len(objects) == stats.chunks
        for obj in objects:
            assert obj["class"] == "TSStatic"
            assert obj["collisionType"] == "Collision Mesh"
            assert obj["meshCulling"] is True
            assert obj["useInstanceRenderData"] is True
            assert obj["shapeName"].startswith("/levels/lvl/art/shapes/buildings/chunk_")
            assert obj["scale"] == [1.0, 1.0, 1.0]

        # Check .dae files on disk have 3-tier LODs + Colmesh-1 + nulldetail6
        for obj in objects:
            rel = obj["shapeName"].replace("/levels/lvl/", "")
            dae_path = tmp_path / rel
            assert dae_path.is_file()
            root = ET.fromstring(dae_path.read_text(encoding="utf-8"))
            assert root.tag.endswith("COLLADA")
            node_ids = {n.attrib.get("id") for n in root.findall(f".//{COLLADA_NS}node")}
            assert "Colmesh-1" in node_ids
            assert "nulldetail6" in node_ids
            assert any(nid.endswith("_a900") for nid in node_ids)
            assert any(nid.endswith("_a320") for nid in node_ids)
            assert any(nid.endswith("_a18") for nid in node_ids)
            geoms = root.findall(f".//{COLLADA_NS}geometry")
            assert len(geoms) == 4
            lod0_tris = sum(int(t.attrib["count"]) for t in geoms[0].findall(f".//{COLLADA_NS}triangles"))
            lod1_tris = sum(int(t.attrib["count"]) for t in geoms[1].findall(f".//{COLLADA_NS}triangles"))
            lod2_tris = sum(int(t.attrib["count"]) for t in geoms[2].findall(f".//{COLLADA_NS}triangles"))
            col_tris = sum(int(t.attrib["count"]) for t in geoms[3].findall(f".//{COLLADA_NS}triangles"))
            assert 0 < col_tris < lod0_tris
            assert 0 < lod2_tris <= lod1_tris <= lod0_tris
        assert stats.max_batches_per_chunk <= 20

        # Check main.materials.json contains typology & atlas materials without chunk_* bloat
        mat_path = tmp_path / "art" / "shapes" / "buildings" / "main.materials.json"
        assert mat_path.is_file()
        materials = json.loads(mat_path.read_text(encoding="utf-8"))
        assert "bld_brick_industrial" in materials
        assert "bld_wood_wall" in materials
        assert "bld_atlas_facade" in materials
        assert "bld_atlas_strips" in materials
        assert "bld_atlas_fence" in materials
        assert not any(k.startswith("chunk_") for k in materials)
        assert materials["bld_brick_industrial"]["class"] == "Material"

    def test_slope_skirts_extend_walls_downwards(self) -> None:
        ring = rectangle(10.0, 10.0)
        mesh = extrude_footprint(ring, height_m=5.0, skirt_depth_m=3.0)
        low, high = mesh.bounds_z()
        assert low == pytest.approx(-3.0)
        assert high >= 5.0

    def test_multipolygon_with_courtyard_extracted_and_meshed(self, projection) -> None:
        from ivanovo2beam.osm.types import OsmRelation

        outer_rect = rectangle(30.0, 30.0).tolist()
        inner_rect = rectangle(10.0, 10.0, 10.0, 10.0).tolist()

        osm = self._osm(
            projection,
            [
                (outer_rect, {"building": "apartments"}),
                (inner_rect, {}),
            ],
        )
        osm.relations.append(
            OsmRelation(
                id=101,
                members=(("way", 1, "outer"), ("way", 2, "inner")),
                tags={"type": "multipolygon", "building": "apartments", "building:levels": "9"},
            )
        )
        buildings, stats = extract_buildings(osm, projection)
        assert stats.relations == 1
        b = next(bld for bld in buildings if bld.osm_id == -101)
        assert len(b.holes) == 1
        assert b.area_m2 == pytest.approx(800.0, rel=1e-2)

        mesh = extrude_footprint(b.ring, height_m=b.height_m, holes=b.holes, roof="flat")
        assert mesh.triangle_count > 0
        low, high = mesh.bounds_z()
        assert low == pytest.approx(0.0)
        assert high == pytest.approx(b.height_m)

    def test_building_part_extracted_and_meshed(self, projection) -> None:
        osm = self._osm(
            projection,
            [
                (
                    rectangle(12.0, 8.0).tolist(),
                    {"building:part": "yes", "height": "15", "min_height": "6", "roof:shape": "flat"},
                )
            ],
        )
        buildings, stats = extract_buildings(osm, projection)
        assert stats.parts == 1
        b = buildings[0]
        assert b.part is True
        assert b.min_height_m == pytest.approx(6.0)
        assert b.height_m == pytest.approx(15.0)

        mesh = extrude_footprint(b.ring, height_m=b.height_m, min_height_m=b.min_height_m, roof="flat")
        low, high = mesh.bounds_z()
        assert low == pytest.approx(6.0)
        assert high == pytest.approx(21.0)

    def test_architectural_typology_material_mapping(self) -> None:
        from ivanovo2beam.buildings.export import resolve_building_materials

        ring = rectangle(10.0, 10.0)
        b_ind = BuildingFootprint(1, ring, "industrial", 9.0, 1.0, "BIM Textile Mill", 500.0, "height")
        w_mat, r_mat = resolve_building_materials(b_ind)
        assert w_mat == "bld_brick_industrial"

        b_panel = BuildingFootprint(2, ring, "apartments", 27.0, 9.0, "Brezhnevka", 600.0, "levels")
        w_mat, r_mat = resolve_building_materials(b_panel)
        assert w_mat == "bld_concrete_panel"
        assert r_mat == "bld_roof_tar"

        b_khrush = BuildingFootprint(3, ring, "apartments", 15.0, 5.0, "Khrushchevka", 400.0, "levels")
        w_mat, r_mat = resolve_building_materials(b_khrush)
        assert w_mat == "bld_brick_khrushchevka"

        b_wood = BuildingFootprint(4, ring, "house", 6.0, 1.5, "Izba", 80.0, "default")
        w_mat, r_mat = resolve_building_materials(b_wood)
        assert w_mat == "bld_wood_wall"

    def test_empty_input_is_handled(self, tmp_path: Path) -> None:
        objects, stats = export_buildings(
            [], self._FlatBuild(), level_id="lvl", level_dir=tmp_path
        )
        assert objects == []
        assert stats.buildings == 0

    def test_no_files_written_for_an_empty_build(self, tmp_path: Path) -> None:
        export_buildings([], self._FlatBuild(), level_id="lvl", level_dir=tmp_path)
        assert not (tmp_path / "art").exists()

    def test_unique_threshold_is_documented_and_sane(self) -> None:
        assert 100.0 < UNIQUE_AREA_M2 < 100_000.0


class TestRussianRegionalBuildings:
    _osm = staticmethod(_make_osm)

    def test_russian_village_house_and_yes_area_tiers(self, projection) -> None:
        osm = self._osm(
            projection,
            [
                (rectangle(5.0, 5.0, 0.0, 0.0).tolist(), {"building": "yes"}),      # 25 m2 shed-scale
                (rectangle(10.0, 10.0, 50.0, 0.0).tolist(), {"building": "yes"}),   # 100 m2 house-scale
                (rectangle(25.0, 20.0, 150.0, 0.0).tolist(), {"building": "yes"}),  # 500 m2 commercial-scale
                (rectangle(10.0, 9.0, 250.0, 0.0).tolist(), {"building": "house"}),
                (rectangle(6.0, 4.0, 300.0, 0.0).tolist(), {"building": "dacha"}),
            ],
        )
        buildings, _ = extract_buildings(osm, projection)
        small_yes = next(b for b in buildings if b.klass == "yes" and b.area_m2 < 35.0)
        dacha_b = next(b for b in buildings if b.klass == "house" and b.area_m2 < 35.0)
        house_b = next(b for b in buildings if b.klass == "house" and b.area_m2 > 50.0)
        med_yes = next(b for b in buildings if b.klass == "yes" and 80.0 < b.area_m2 < 120.0)
        big_yes = next(b for b in buildings if b.klass == "yes" and b.area_m2 > 400.0)

        assert small_yes.height_m == pytest.approx(2.8)
        assert med_yes.height_m == pytest.approx(4.2)
        assert big_yes.height_m == pytest.approx(7.0)
        assert house_b.height_m == pytest.approx(3.6)
        assert dacha_b.klass == "house"

    def test_osm_roof_shape_normalization_and_skillion(self) -> None:
        from ivanovo2beam.buildings.mesh import normalize_roof_shape

        assert normalize_roof_shape("hipped") == "hip"
        assert normalize_roof_shape("gabled") == "gable"
        assert normalize_roof_shape("hipped-and-gabled") == "gable"
        assert normalize_roof_shape("skillion") == "skillion"
        assert normalize_roof_shape("flat_roof") == "flat"

        skillion_mesh = extrude_footprint(rectangle(8.0, 6.0), height_m=3.0, roof="skillion")
        low, high = skillion_mesh.bounds_z()
        assert low == pytest.approx(0.0)
        assert high > 3.0

        hipped_mesh = extrude_footprint(rectangle(12.0, 8.0), height_m=3.6, roof="hipped")
        assert hipped_mesh.bounds_z()[1] > 3.6

    def test_regional_residential_materials_variety_and_textures(self, tmp_path: Path) -> None:
        from ivanovo2beam.buildings.export import BUILDING_MATERIALS, resolve_building_materials

        ring = rectangle(10.0, 9.0)
        walls = set()
        roofs = set()
        for oid in range(1, 25):
            b = BuildingFootprint(oid, ring, "house", 3.6, 1.0, "", 90.0, "default")
            w, r = resolve_building_materials(b)
            walls.add(w)
            roofs.add(r)
            assert w in BUILDING_MATERIALS
            assert r in BUILDING_MATERIALS

        assert len(walls) >= 4
        assert len(roofs) >= 3
        for spec in BUILDING_MATERIALS.values():
            bmap = spec["baseColorMap"] if isinstance(spec, dict) else getattr(spec, "base_color_map", "")
            assert bmap

        # Sheds get weathered planks + slate/metal roof
        shed = BuildingFootprint(7, rectangle(5.0, 4.0), "shed", 2.8, 1.0, "", 20.0, "default")
        sw, sr = resolve_building_materials(shed)
        assert sw == "bld_wood_shed"
        assert sr in {"bld_roof_slate", "bld_roof_metal"}

    def test_sloped_hillside_anchor_prevents_uphill_burial_and_downhill_floating(
        self, tmp_path: Path
    ) -> None:
        class _SlopedBuild:
            def __init__(self) -> None:
                # Linear slope along x: 100.0 m at x=0 rising to 105.0 m at x=50
                xs = np.linspace(100.0, 110.0, 100, dtype=np.float32)
                self.elevations = np.broadcast_to(xs, (100, 100)).copy()
                self.origin_x = 0.0
                self.origin_y = 0.0
                self.cell_size_m = 1.0

        build = _SlopedBuild()
        # Building spanning x=10..30 (ground drops/rises ~2m across footprint)
        fp = BuildingFootprint(
            osm_id=501,
            ring=rectangle(20.0, 10.0, 10.0, 10.0),
            klass="house",
            height_m=3.6,
            levels=1.0,
            name="",
            area_m2=200.0,
            height_source="default",
        )
        objs, stats = export_buildings([fp], build, level_id="lvl", level_dir=tmp_path, batch_chunks=True)
        assert stats.chunks == 1
        dae_rel = objs[0]["shapeName"].removeprefix("/levels/lvl/")
        root = ET.fromstring((tmp_path / dae_rel).read_text(encoding="utf-8"))
        pos_el = root.find(
            f".//{COLLADA_NS}source[@id='lvl_chunk_0_0-mesh-positions']/{COLLADA_NS}float_array"
        )
        assert pos_el is not None and pos_el.text
        vals = [float(v) for v in pos_el.text.split()]
        zs = vals[2::3]
        # Downhill corner ground is ~101.0m, uphill corner ground is ~103.0m.
        # Skirt must extend below 101.0m and eave/roof must sit above 103.0m + 3.0m.
        assert min(zs) <= 99.5
        assert max(zs) >= 106.0


class TestRussianGrammar:
    def test_typology_classification_and_provenance(self) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar

        ring = rectangle(12.0, 9.0)
        izba = BuildingFootprint(
            101, ring, "house", 3.6, 1.0, "", 108.0, "default",
            building_tag="house", material="wood", roof_material="metal", roof_colour="green",
        )
        g_izba = classify_building_grammar(izba)
        assert g_izba.typology == "izba_wood"
        assert g_izba.has_nalichniki is True
        assert g_izba.has_porch is True
        assert g_izba.roof_material == "bld_roof_metal_green"
        assert g_izba.sources["wall_material"].startswith(("osm:", "heuristic:"))
        assert g_izba.sources["roof_material"] == "osm:roof:material"

        brezh = BuildingFootprint(
            102, rectangle(45.0, 14.0), "apartments", 27.0, 9.0, "", 630.0, "levels",
            shop="supermarket",
        )
        g_brezh = classify_building_grammar(brezh)
        assert g_brezh.typology == "brezhnevka_panel"
        assert g_brezh.wall_material == "bld_concrete_panel"
        assert g_brezh.has_balconies is True
        assert g_brezh.has_rooftop_penthouse is True
        assert g_brezh.ground_window_region == "win_shop_storefront"
        assert g_brezh.has_fascia is True

        mill = BuildingFootprint(
            103, rectangle(50.0, 22.0), "industrial", 12.0, 2.0, "Большая Ивановская Мануфактура", 1100.0, "height",
        )
        g_mill = classify_building_grammar(mill)
        assert g_mill.typology == "industrial_mill"
        assert g_mill.wall_material == "bld_brick_industrial"
        assert g_mill.has_pilasters is True
        assert g_mill.roof_shape == "clerestory"
        assert g_mill.fence_style == "fence_concrete_po2"

        church = BuildingFootprint(104, rectangle(18.0, 14.0), "church", 12.0, 1.0, "Храм", 252.0, "default")
        g_church = classify_building_grammar(church)
        assert g_church.typology == "church"
        assert g_church.roof_shape == "church_cupola"

    def test_building_yes_landuse_disambiguation(self, projection) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar

        # Enclosing landuse=industrial turns building=yes into industrial_warehouse/mill
        # Enclosing landuse=allotments turns small building=yes into shed/izba
        osm = _make_osm(
            projection,
            [
                (rectangle(200.0, 200.0, -50.0, -50.0).tolist(), {"landuse": "industrial"}),
                (rectangle(20.0, 15.0, 10.0, 10.0).tolist(), {"building": "yes"}),
                (rectangle(100.0, 100.0, 500.0, 0.0).tolist(), {"landuse": "allotments"}),
                (rectangle(7.0, 6.0, 520.0, 20.0).tolist(), {"building": "yes"}),
            ],
        )
        buildings, _ = extract_buildings(osm, projection)
        assert len(buildings) == 2
        ind_b = next(b for b in buildings if b.area_m2 > 100.0)
        alt_b = next(b for b in buildings if b.area_m2 < 100.0)
        assert ind_b.landuse_zone == "industrial"
        assert alt_b.landuse_zone == "allotments"
        assert classify_building_grammar(ind_b).typology in {"industrial_warehouse", "industrial_mill"}
        assert classify_building_grammar(alt_b).typology in {"shed", "izba_wood"}

    def test_osm_colour_parsing_and_determinism(self) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar, parse_osm_colour

        assert parse_osm_colour("#ff0000") == pytest.approx((1.0, 0.0, 0.0))
        assert parse_osm_colour("sage") is not None
        assert parse_osm_colour("not-a-color") is None

        fp = BuildingFootprint(
            555, rectangle(10.0, 8.0), "house", 3.6, 1.0, "", 80.0, "default",
            building_colour="#4477aa",
        )
        g1 = classify_building_grammar(fp)
        g2 = classify_building_grammar(fp)
        assert g1 == g2
        assert g1.wall_material == "bld_wood_blue"


class TestExpressiveFacadesAndLODs:
    def test_izba_lod0_has_nalichniki_porch_chimney_and_valid_lods(self) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.mesh import build_procedural_building_mesh

        ring = rectangle(11.0, 8.0)
        fp = BuildingFootprint(
            777, ring, "house", 3.6, 1.0, "", 88.0, "default", material="wood", roof_shape="gable"
        )
        gram = classify_building_grammar(fp)
        m0 = build_procedural_building_mesh(ring, grammar=gram, height_m=3.6, skirt_depth_m=3.0, lod=0)
        m1 = build_procedural_building_mesh(ring, grammar=gram, height_m=3.6, skirt_depth_m=3.0, lod=1)
        m2 = build_procedural_building_mesh(ring, grammar=gram, height_m=3.6, skirt_depth_m=3.0, lod=2)

        assert m0.triangle_count > m1.triangle_count > m2.triangle_count
        mats0 = set(m0.unique_materials())
        assert "bld_atlas_facade" in mats0
        assert "bld_plinth_stone" in mats0
        assert "bld_brick_residential" in mats0  # chimney
        assert "bld_atlas_strips" in set(m1.unique_materials())
        assert m0.bounds_z()[0] == pytest.approx(-3.0)
        assert m0.bounds_z()[1] > 4.5

    def test_road_blocked_edges_suppress_protruding_appendages(self) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.mesh import build_procedural_building_mesh

        ring = rectangle(24.0, 12.0)
        fp = BuildingFootprint(888, ring, "apartments", 15.0, 5.0, "", 288.0, "levels")
        gram = classify_building_grammar(fp)
        m_unblocked = build_procedural_building_mesh(
            ring, grammar=gram, height_m=15.0, lod=0, blocked_edges=set()
        )
        m_all_blocked = build_procedural_building_mesh(
            ring, grammar=gram, height_m=15.0, lod=0, blocked_edges={0, 1, 2, 3}
        )
        # Blocking all edges removes outward balconies & canopies so extent matches footprint
        xs_blk = [p[0] for p in m_all_blocked.positions]
        ys_blk = [p[1] for p in m_all_blocked.positions]
        assert (max(xs_blk) - min(xs_blk)) <= 24.05
        assert (max(ys_blk) - min(ys_blk)) <= 12.05
        assert m_unblocked.triangle_count > m_all_blocked.triangle_count

    def test_irregular_l_footprint_preserved_with_expressive_facades(self) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.mesh import build_procedural_building_mesh

        l_ring = np.array(
            [[0.0, 0.0], [16.0, 0.0], [16.0, 6.0], [6.0, 6.0], [6.0, 14.0], [0.0, 14.0], [0.0, 0.0]],
            dtype=np.float64,
        )
        fp = BuildingFootprint(901, l_ring, "commercial", 7.2, 2.0, "Магазин", 144.0, "levels", shop="convenience")
        gram = classify_building_grammar(fp)
        mesh = build_procedural_building_mesh(l_ring, grammar=gram, height_m=7.2, lod=0)
        # Roof cap area at top must match L-shape (16*6 + 6*8 = 144 m2), never 16*14=224 m2!
        top_area = 0.0
        for tri in mesh.triangles:
            if mesh.normals[tri[0][1]][2] > 0.9:
                ax, ay, az = mesh.positions[tri[0][0]]
                bx, by, _ = mesh.positions[tri[1][0]]
                cx, cy, _ = mesh.positions[tri[2][0]]
                if az >= 7.0:
                    top_area += 0.5 * abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
        assert top_area == pytest.approx(144.0, abs=1.0)


class TestPrivateSectorFencesAndYards:
    class _DummyRoad:
        def __init__(self, points, width_m: float = 6.0, drivable: bool = True) -> None:
            self.points = np.asarray(points, dtype=np.float64)
            self.width_m = width_m
            self.drivable = drivable

    def test_synthetic_fences_gates_and_zero_road_encroachment(self) -> None:
        from shapely.geometry import LineString
        from ivanovo2beam.buildings.fences import build_road_keepout_geoms, generate_private_sector_yards
        from ivanovo2beam.buildings.grammar import classify_building_grammar

        # Two neighboring houses next to a road along y = 0
        road = self._DummyRoad([[-50.0, 0.0], [100.0, 0.0]], width_m=6.0)
        h1 = BuildingFootprint(2001, rectangle(10.0, 8.0, 10.0, 8.0), "house", 3.6, 1.0, "", 80.0, "default")
        h2 = BuildingFootprint(2002, rectangle(10.0, 8.0, 32.0, 8.0), "house", 3.6, 1.0, "", 80.0, "default")
        grams = {b.osm_id: classify_building_grammar(b) for b in (h1, h2)}

        yards = generate_private_sector_yards([h1, h2], grams, roads=[road])
        assert len(yards) == 2

        keepouts = build_road_keepout_geoms([road], extra_margin_m=1.0)
        for yard in yards:
            assert yard.fences
            assert yard.gate_anchor is not None
            assert yard.yard_pad is not None
            for seg in yard.fences:
                line = LineString(seg.points)
                for ko in keepouts:
                    assert not line.intersects(ko), f"fence crossed road keepout: {seg}"

    def test_osm_barriers_extracted_and_clipped_against_roads(self, projection) -> None:
        from shapely.geometry import LineString
        from ivanovo2beam.buildings.fences import build_road_keepout_geoms, extract_osm_barriers

        road = self._DummyRoad([[15.0, -20.0], [15.0, 30.0]], width_m=6.0)
        osm = _make_osm(
            projection,
            [
                ([[0.0, 5.0], [30.0, 5.0]], {"barrier": "fence", "fence_type": "concrete"}),
            ],
        )
        barriers = extract_osm_barriers(osm, projection, roads=[road])
        assert len(barriers) == 2  # Split on both sides of the crossing road!
        assert all(b.style == "fence_concrete_po2" for b in barriers)
        keepouts = build_road_keepout_geoms([road], extra_margin_m=0.9)
        for seg in barriers:
            for ko in keepouts:
                assert not LineString(seg.points).intersects(ko)


class TestSuppressionAndPriorityCoverage:
    class _FlatBuild:
        def __init__(self) -> None:
            self.elevations = np.full((64, 64), 100.0)
            self.origin_x = -320.0
            self.origin_y = -320.0
            self.cell_size_m = 10.0

    def test_suppression_hook_omits_by_id_and_polygon(self, tmp_path: Path) -> None:
        from shapely.geometry import Polygon as _Polygon

        b1 = BuildingFootprint(10, rectangle(12.0, 10.0, 0.0, 0.0), "house", 3.6, 1.0, "", 120.0, "default")
        b2 = BuildingFootprint(-20, rectangle(14.0, 10.0, 40.0, 0.0), "commercial", 7.0, 2.0, "", 140.0, "height", source_relation_id=20)
        b3 = BuildingFootprint(30, rectangle(10.0, 10.0, 80.0, 0.0), "house", 3.6, 1.0, "", 100.0, "default")

        supp_poly = _Polygon([(78.0, -2.0), (92.0, -2.0), (92.0, 12.0), (78.0, 12.0)])
        objs, stats = export_buildings(
            [b1, b2, b3],
            self._FlatBuild(),
            level_id="lvl",
            level_dir=tmp_path,
            suppressed_osm_ids={-20},
            suppression_geoms=[supp_poly],
        )
        assert stats.suppressed == 2
        assert stats.buildings == 1
        assert len(objs) == 1

    def test_priority_selection_retains_roadside_houses_across_cells(self) -> None:
        from ivanovo2beam.buildings.footprints import select_priority_buildings

        # 2 giant warehouses in cell (0,0) + 10 small houses spread across 5 village cells
        blds = [
            BuildingFootprint(1, rectangle(50.0, 40.0, 10.0, 10.0), "industrial", 9.0, 1.0, "", 2000.0, "height"),
            BuildingFootprint(2, rectangle(50.0, 40.0, 70.0, 10.0), "industrial", 9.0, 1.0, "", 2000.0, "height"),
        ]
        for k in range(10):
            x = (k // 2) * 800.0 + 20.0
            blds.append(
                BuildingFootprint(100 + k, rectangle(10.0, 8.0, x, 20.0), "house", 3.6, 1.0, "", 80.0, "default")
            )
        corridor = np.array([[x, 0.0] for x in np.linspace(0.0, 3500.0, 20)], dtype=np.float64)
        selected = select_priority_buildings(blds, max_buildings=6, corridor_points=corridor, cell_size_m=500.0)
        assert len(selected) == 6
        # Must keep houses across remote village cells, not only the 2 giant industrial warehouses!
        assert sum(1 for b in selected if b.klass == "house") >= 4

    def test_road_corridor_lod0_gating_and_750m_chunk_default(self, tmp_path: Path) -> None:
        from ivanovo2beam.buildings.export import DEFAULT_CHUNK_SIZE_M

        assert DEFAULT_CHUNK_SIZE_M == 750.0
        road = TestPrivateSectorFencesAndYards._DummyRoad([[-100.0, 0.0], [100.0, 0.0]], width_m=6.0)
        near_house = BuildingFootprint(201, rectangle(10.0, 8.0, 0.0, 12.0), "house", 3.6, 1.0, "", 80.0, "default")
        far_house = BuildingFootprint(202, rectangle(10.0, 8.0, 0.0, 120.0), "house", 3.6, 1.0, "", 80.0, "default")

        _, stats = export_buildings(
            [near_house, far_house],
            self._FlatBuild(),
            level_id="lvl",
            level_dir=tmp_path,
            roads=[road],
            road_corridor_lod0_radius_m=20.0,
            generate_textures=False,
        )
        assert stats.buildings == 2
        assert stats.lod0_buildings == 1
        assert stats.yards == 1
        assert stats.max_batches_per_chunk <= 20


class TestUrbanRooftopsPlinthsAndMaterials:
    def test_multistory_rooftop_details_and_colmesh_prism_only(self) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.materials import BUILDING_MATERIALS
        from ivanovo2beam.buildings.mesh import MeshBuilder, add_prism_collider, build_procedural_building_mesh

        assert len(BUILDING_MATERIALS) <= 20
        ring = rectangle(28.0, 14.0)
        fp = BuildingFootprint(
            3001, ring, "apartments", 15.0, 5.0, "", 392.0, "levels", shop="supermarket"
        )
        gram = classify_building_grammar(fp)
        m0 = build_procedural_building_mesh(ring, grammar=gram, height_m=15.0, skirt_depth_m=3.0, lod=0)
        mats0 = set(m0.unique_materials())
        assert "bld_roof_metal" in mats0  # rooftop vent shaft caps
        assert "bld_plinth_stone" in mats0  # parapet coping / vent shaft
        assert "bld_glass_interiors" in mats0  # true 3D recessed reflective windows + storefronts
        assert any(m.startswith("bld_pbr_") for m in mats0)  # real BeamNG scanned Photo-PBR walls
        # Penthouse + parapet + vents rise above 15.0 m eave
        assert m0.bounds_z()[1] > 16.5

        # Colmesh-1 must remain a strict simple prism hull with zero rooftop vents/penthouses
        col_builder = MeshBuilder()
        add_prism_collider(col_builder, ring, base_z=-3.0, top_z=15.0)
        assert col_builder.mesh.bounds_z()[1] == pytest.approx(15.0)

    def test_residential_house_chimney_has_flue_cap(self) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.mesh import build_procedural_building_mesh

        ring = rectangle(10.0, 8.0)
        fp = BuildingFootprint(3002, ring, "house", 3.6, 1.0, "", 80.0, "default", material="wood", roof_shape="gable")
        gram = classify_building_grammar(fp)
        m0 = build_procedural_building_mesh(ring, grammar=gram, height_m=3.6, lod=0)
        mats0 = set(m0.unique_materials())
        assert "bld_roof_metal" in mats0  # chimney flue cap
        assert m0.bounds_z()[1] > 3.6 + gram.roof_height_m + 0.5

    def test_district_architectural_variety_and_local_overrides(self, tmp_path: Path) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.materials import BUILDING_MATERIALS

        assert len(BUILDING_MATERIALS) <= 24
        houses = [
            BuildingFootprint(4000 + i, rectangle(10.0, 8.0, i * 20.0, 0.0), "house", 3.6, 1.0, "", 80.0, "default")
            for i in range(12)
        ]
        grams = [classify_building_grammar(h) for h in houses]
        assert len({g.wall_material for g in grams}) >= 3
        assert len({g.roof_material for g in grams}) >= 3

        ind_fp = BuildingFootprint(4100, rectangle(30.0, 18.0, 0.0, 30.0), "industrial", 9.0, 2.0, "Ткацкий цех", 540.0, "levels")
        ind_gram = classify_building_grammar(ind_fp)
        assert ind_gram.typology == "industrial_mill"
        assert ind_gram.wall_material == "bld_brick_industrial"

        # Deterministic local overrides survive rebuilds
        overrides = {
            "excluded_building_ids": [4001],
            "building_overrides": {
                "4000": {"wall_material": "bld_brick_industrial", "roof_shape": "hip"},
            },
        }
        flat = TestSuppressionAndPriorityCoverage._FlatBuild()
        objs_a, stats_a = export_buildings(
            [houses[0], houses[1], ind_fp],
            flat,
            level_id="ovr_lvl",
            level_dir=tmp_path / "a",
            local_overrides=overrides,
            generate_textures=False,
        )
        objs_b, stats_b = export_buildings(
            [houses[0], houses[1], ind_fp],
            flat,
            level_id="ovr_lvl",
            level_dir=tmp_path / "b",
            local_overrides=overrides,
            generate_textures=False,
        )
        assert stats_a.suppressed == 1
        assert stats_a.buildings == 2
        assert stats_a.buildings == stats_b.buildings
        dae_a = (tmp_path / "a" / objs_a[0]["shapeName"].removeprefix("/levels/ovr_lvl/")).read_bytes()
        dae_b = (tmp_path / "b" / objs_b[0]["shapeName"].removeprefix("/levels/ovr_lvl/")).read_bytes()
        assert dae_a == dae_b
        all_dae_a = b"".join(
            (tmp_path / "a" / o["shapeName"].removeprefix("/levels/ovr_lvl/")).read_bytes()
            for o in objs_a
        )
        assert b"bld_brick_industrial" in all_dae_a

    def test_realistic_plinth_heights_and_rich_facade_strip_variety(self) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar

        samples = [
            BuildingFootprint(5001, rectangle(10.0, 8.0), "house", 3.8, 1.0, "", 80.0, "default"),
            BuildingFootprint(5002, rectangle(36.0, 14.0), "apartments", 15.0, 5.0, "", 504.0, "levels"),
            BuildingFootprint(5003, rectangle(40.0, 14.0), "apartments", 27.0, 9.0, "", 560.0, "levels"),
            BuildingFootprint(5004, rectangle(20.0, 14.0), "commercial", 7.2, 2.0, "", 280.0, "levels", shop="bakery"),
            BuildingFootprint(5005, rectangle(24.0, 14.0), "school", 11.0, 3.0, "", 336.0, "levels"),
            BuildingFootprint(5006, rectangle(6.0, 4.0), "garage", 2.8, 1.0, "", 24.0, "default"),
        ]
        for fp in samples:
            gram = classify_building_grammar(fp)
            if gram.typology == "garage":
                assert 0.15 <= gram.plinth_height_m <= 0.30
            else:
                assert 0.35 <= gram.plinth_height_m <= 0.65, f"{gram.typology}: {gram.plinth_height_m}"

        # Across many urban apartments & houses, expanded Russian strip catalog yields diverse facades
        apts = [
            BuildingFootprint(5100 + i, rectangle(36.0, 14.0), "apartments", 15.0, 5.0, "", 504.0, "levels")
            for i in range(18)
        ]
        apt_grams = [classify_building_grammar(a) for a in apts]
        assert len({g.strip_region for g in apt_grams}) >= 4
        # Built-in ground-floor Cyrillic shopfronts appear on a realistic subset of multi-story urban apartments
        apt_with_shops = [g for g in apt_grams if g.shop_sign_region is not None]
        assert 3 <= len(apt_with_shops) <= 15

    def test_ground_anchored_porch_canopy_never_floats_on_slopes_or_elevated_parts(self) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.mesh import build_procedural_building_mesh

        ring = rectangle(12.0, 8.0)
        house_fp = BuildingFootprint(5201, ring, "house", 3.8, 1.0, "", 96.0, "default", material="wood")
        house_gram = classify_building_grammar(house_fp)
        assert house_gram.has_porch

        # 1) With ground_z_fn sloping down to -1.6 m at the entrance edge, porch extends solidly below -1.6 m
        m_slope = build_procedural_building_mesh(
            ring, grammar=house_gram, height_m=3.8, skirt_depth_m=3.0, lod=0,
            ground_z_fn=lambda _x, _y: -1.6,
        )
        # Porch projects outward beyond footprint bounds (outside [-6..6] x [-4..4])
        porch_verts = [v for v in m_slope.positions if abs(v[0]) > 6.05 or abs(v[1]) > 4.05]
        assert porch_verts, "Expected projecting porch geometry"
        assert min(v[2] for v in porch_verts) <= -2.2, "Porch foundation must reach below local downhill ground"

        # 2) Without ground_z_fn (export.py path), porch/canopy stoop still extends down to -skirt_depth_m
        apt_ring = rectangle(28.0, 14.0)
        apt_fp = BuildingFootprint(5202, apt_ring, "apartments", 15.0, 5.0, "", 392.0, "levels")
        apt_gram = classify_building_grammar(apt_fp)
        assert apt_gram.has_canopy
        m_apt = build_procedural_building_mesh(apt_ring, grammar=apt_gram, height_m=15.0, skirt_depth_m=3.2, lod=0)
        canopy_verts = [v for v in m_apt.positions if abs(v[0]) > 14.05 or abs(v[1]) > 7.05]
        assert canopy_verts
        assert min(v[2] for v in canopy_verts) <= -3.0, "Canopy stoop must anchor down to z_skirt on slopes"

        # 3) Elevated building:part (min_height_m=3.5) must NOT emit a floating porch or canopy
        m_elev = build_procedural_building_mesh(
            ring, grammar=house_gram, height_m=3.8, min_height_m=3.5, skirt_depth_m=0.5, lod=0
        )
        # No projecting porch beyond eaves overhang (~0.35 m); porch depth is 1.15+ m
        far_proj = [v for v in m_elev.positions if abs(v[0]) > 6.6 or abs(v[1]) > 4.6]
        assert not far_proj, "Elevated building:part must not emit floating ground-level porch"

    def test_commercial_storefront_cyrillic_fascia_awning_and_flat_rooftop_vents(self) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.materials import get_atlas_region
        from ivanovo2beam.buildings.mesh import build_procedural_building_mesh

        ring = rectangle(22.0, 12.0)  # 264 m2, 2F commercial with explicit pharmacy tag
        fp = BuildingFootprint(
            5301, ring, "commercial", 7.2, 2.0, "Аптека", 264.0, "levels", shop="pharmacy", roof_shape="flat"
        )
        gram = classify_building_grammar(fp)
        assert gram.shop_sign_region == "sign_shop_apteka"

        m_open = build_procedural_building_mesh(ring, grammar=gram, height_m=7.2, lod=0)
        m_blocked = build_procedural_building_mesh(
            ring, grammar=gram, height_m=7.2, lod=0, blocked_edges={0, 1, 2, 3}
        )
        # Unblocked storefront emits projecting Cyrillic fascia (bld_shop_signs_v2) + awning
        assert m_open.triangle_count > m_blocked.triangle_count
        assert "bld_shop_signs_v2" in set(m_open.unique_materials())
        assert "bld_shop_signs_v2" not in set(m_blocked.unique_materials())
        # Flat-roof 2F commercial block >= 180 m2 also emits rooftop vent shafts rising above eave
        assert m_open.bounds_z()[1] > 7.2 + 0.75
        assert "bld_roof_metal" in set(m_open.unique_materials())

    def test_export_buildings_wires_ground_z_fn_for_sloped_porches_and_canopies(self, tmp_path: Path) -> None:
        import xml.etree.ElementTree as ET

        # Terrain slopes up along +Y: z = 100.0 + 0.18 * y (2.52 m rise across 14 m!)
        class _SlopedBuild:
            def __init__(self) -> None:
                self.origin_x = -200.0
                self.origin_y = -200.0
                self.cell_size_m = 2.0
                ys = self.origin_y + np.arange(201, dtype=np.float64) * self.cell_size_m
                self.elevations = 100.0 + 0.18 * ys[:, None] * np.ones((1, 201), dtype=np.float64)

        # 5-storey apartment with entrance on DOWNHILL south edge (y = 10.0; uphill edge is y = 24.0)
        # At y=24: z=104.32, so anchor_z ~ 104.14; at downhill entrance y=10: z=101.80 (2.34 m lower!).
        apt_ring = rectangle(28.0, 14.0, -14.0, 10.0)  # x in [-14..14], y in [10..24]
        apt_fp = BuildingFootprint(
            5401,
            apt_ring,
            "apartments",
            15.0,
            5.0,
            "",
            392.0,
            "levels",
            entrances=((0.0, 10.0, "main"),),
        )
        # Adjacent road along y = 0 so apt_fp gets LOD0
        road = TestPrivateSectorFencesAndYards._DummyRoad([[-50.0, 0.0], [50.0, 0.0]], width_m=6.0)
        objs, stats = export_buildings(
            [apt_fp],
            _SlopedBuild(),
            level_id="slope_lvl",
            level_dir=tmp_path,
            roads=[road],
            road_corridor_lod0_radius_m=40.0,
            generate_textures=False,
            generate_fences=False,
        )
        assert stats.lod0_buildings == 1
        assert len(objs) == 1
        dae_path = tmp_path / objs[0]["shapeName"].removeprefix("/levels/slope_lvl/")
        cx, cy = objs[0]["position"][0], objs[0]["position"][1]
        root = ET.fromstring(dae_path.read_text(encoding="utf-8"))
        ns = "{http://www.collada.org/2005/11/COLLADASchema}"
        lod0_geom = root.findall(f".//{ns}geometry")[0]
        pos_el = lod0_geom.find(f".//{ns}float_array")
        assert pos_el is not None and pos_el.text
        vals = [float(v) for v in pos_el.text.split()]
        pts = [(cx + vals[i], cy + vals[i + 1], vals[i + 2]) for i in range(0, len(vals), 3)]

        # Ground-floor entrance canopies project > 0.90 m south of y = 10.0 and sit below 2nd-floor slab (~106.5 m)
        canopy_pts = [p for p in pts if -10.0 <= p[0] <= 10.0 and p[1] < 9.1 and p[2] < 106.0]
        assert canopy_pts, "Expected projecting entrance canopy on downhill south facade"
        # Local ground at y=10.0 is 101.80 m; canopy roof must sit around ~104.5 m (~2.7 m above local ground),
        # NOT floating near uphill anchor_z + 2.7 m (~106.8 m)!
        max_canopy_z = max(p[2] for p in canopy_pts)
        min_canopy_z = min(p[2] for p in canopy_pts)
        assert 103.6 <= max_canopy_z <= 105.2, f"Canopy floated or sank: max_z={max_canopy_z:.2f}"
        assert min_canopy_z <= 101.2, f"Canopy stoop must anchor below local ground 101.80: min_z={min_canopy_z:.2f}"

        # Also test a sloped 1-storey wooden house porch (крыльцо) with entrance on downhill south edge
        house_ring = rectangle(12.0, 10.0, 30.0, 10.0)  # x in [30..42], y in [10..20] -> uphill z=103.60, downhill z=101.80
        house_fp = BuildingFootprint(
            5402, house_ring, "house", 3.8, 1.0, "", 120.0, "default", material="wood", entrances=((36.0, 10.0, "main"),)
        )
        objs_h, _ = export_buildings(
            [house_fp],
            _SlopedBuild(),
            level_id="slope_house_lvl",
            level_dir=tmp_path / "h",
            roads=[road],
            road_corridor_lod0_radius_m=40.0,
            generate_textures=False,
            generate_fences=False,
        )
        h_dae = (tmp_path / "h") / objs_h[0]["shapeName"].removeprefix("/levels/slope_house_lvl/")
        hcx, hcy = objs_h[0]["position"][0], objs_h[0]["position"][1]
        h_root = ET.fromstring(h_dae.read_text(encoding="utf-8"))
        h_vals = [float(v) for v in h_root.findall(f".//{ns}geometry")[0].find(f".//{ns}float_array").text.split()]
        h_pts = [(hcx + h_vals[i], hcy + h_vals[i + 1], h_vals[i + 2]) for i in range(0, len(h_vals), 3)]
        porch_pts = [p for p in h_pts if 33.0 <= p[0] <= 39.0 and p[1] < 9.5]
        assert porch_pts, "Expected projecting wooden porch on downhill south facade"
        # Downhill ground at y=10 is 101.80 m; porch roof must sit near ~104.5 m (NOT floating near uphill ~106.3 m)
        assert 103.8 <= max(p[2] for p in porch_pts) <= 105.3
        assert min(p[2] for p in porch_pts) <= 101.2

    def test_steep_hillside_anchor_avoids_giant_skirt_and_aligns_shopfront_and_uphill_door(
        self, tmp_path: Path
    ) -> None:
        import xml.etree.ElementTree as ET

        # 5.4 m hillside slope across a 60 m long apartment block (mimicking Sheremetevsky 72 / ul. 8 Marta)
        class _SteepHillBuild:
            def __init__(self) -> None:
                self.origin_x = -120.0
                self.origin_y = -120.0
                self.cell_size_m = 2.0
                xs = self.origin_x + np.arange(121, dtype=np.float64) * self.cell_size_m
                self.elevations = (124.0 + 0.09 * (xs + 30.0))[None, :] * np.ones((121, 1), dtype=np.float64)

        # Building spans x in [-30..30] (z=124.0 downhill west -> 129.4 uphill east; centroid z=126.7)
        ring = rectangle(60.0, 14.0, -30.0, 10.0)
        fp = BuildingFootprint(
            5450,
            ring,
            "apartments",
            15.0,
            5.0,
            "",
            840.0,
            "levels",
            shop="supermarket",
            entrances=((22.0, 10.0, "main"),),  # UPHILL entrance at x=+22 (z=128.68)
        )
        road = TestPrivateSectorFencesAndYards._DummyRoad([[-60.0, 0.0], [60.0, 0.0]], width_m=6.0)
        objs, stats = export_buildings(
            [fp],
            _SteepHillBuild(),
            level_id="hill_lvl",
            level_dir=tmp_path,
            roads=[road],
            road_corridor_lod0_radius_m=40.0,
            generate_textures=False,
            generate_fences=False,
        )
        assert stats.lod0_buildings == 1
        dae_path = tmp_path / objs[0]["shapeName"].removeprefix("/levels/hill_lvl/")
        cx, cy = objs[0]["position"][0], objs[0]["position"][1]
        root = ET.fromstring(dae_path.read_text(encoding="utf-8"))
        ns = "{http://www.collada.org/2005/11/COLLADASchema}"
        lod0_geom = root.findall(f".//{ns}geometry")[0]
        vals = [float(v) for v in lod0_geom.find(f".//{ns}float_array").text.split()]
        pts = [(cx + vals[i], cy + vals[i + 1], vals[i + 2]) for i in range(0, len(vals), 3)]

        # 1) Building roof + penthouse (~2.3 m) must NOT sit up at old max_corner-0.18+17.3 (~146.5 m);
        #    anchor_z lowered by ~3.0 m to ~126.2 m so max_z is ~143.5 m!
        max_z = max(p[2] for p in pts)
        assert max_z < 144.2, f"Building anchor was not lowered on steep hill (max_z={max_z:.2f})"
        # 2) Downhill west end (x ~ -30, ground=124.0) gets solid dark grounded plinth (no sinking sub-floor windows!)
        plinth_tris = [
            el for el in lod0_geom.findall(f".//{ns}triangles") if el.attrib.get("material") == "bld_pbr_plinth_dark"
        ]
        assert plinth_tris
        plinth_idxs = [int(v) for v in plinth_tris[0].find(f"{ns}p").text.split()][0::3]
        plinth_west_zs = [pts[idx][2] for idx in plinth_idxs if pts[idx][0] < -25.0]
        assert min(plinth_west_zs) <= 125.6, f"Expected dark grounded plinth covering downhill wall, min_z={min(plinth_west_zs):.2f}"
        # 3) On the 60 m / 16-bay facade (bay_w=3.75 m), entrances at b=2 (x ~ -20.6, downhill) and b=10 (x ~ +9.4, uphill)
        #    track their respective local ground Z cleanly (downhill not floating, uphill not buried!)
        downhill_canopy = [p for p in pts if -24.0 <= p[0] <= -17.0 and p[1] < 9.1 and p[2] < 129.4]
        uphill_canopy = [p for p in pts if 6.0 <= p[0] <= 13.0 and p[1] < 9.1 and p[2] < 131.5]
        assert downhill_canopy and uphill_canopy
        assert 126.5 <= max(p[2] for p in downhill_canopy) <= 128.8
        assert max(p[2] for p in uphill_canopy) >= 129.6, "Uphill entrance canopy must stay proud of uphill terrain"


class TestArchitectureV2ChurchesAndChimneys:
    def test_five_dome_cathedral_has_smooth_uvs_bell_tower_crosses_and_fence(self) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.mesh import build_procedural_building_mesh

        ring = rectangle(22.0, 18.0, x=-11.0, y=-9.0)
        fp = BuildingFootprint(
            osm_id=99001,
            ring=ring,
            klass="church",
            name="Test Cathedral",
            height_m=42.0,
            height_source="tag",
            levels=2.0,
            area_m2=22.0 * 18.0,
            tags={"building": "church", "religion": "christian", "denomination": "orthodox"},
        )
        grammar = classify_building_grammar(fp)
        mesh = build_procedural_building_mesh(
            ring,
            grammar=grammar,
            height_m=42.0,
            lod=0,
        )
        mats = set(mesh.triangle_materials)
        assert "bld_pbr_plaster_church" in mats, "Expected Orthodox cathedral to use smooth bld_church_plaster"
        assert "bld_plaster_civic" not in mats, "Orthodox cathedral should not use windowed bld_plaster_civic"
        assert "bld_dome_gold" in mats or "bld_dome_green" in mats or "bld_dome_blue" in mats
        assert "bld_atlas_fence" in mats, "Expected white-brick perimeter church fence on cathedral"
        # Cathedral with attached bell tower should rise well above the nave wall height
        max_z = max(p[2] for p in mesh.positions)
        assert max_z >= 32.0, f"Expected cathedral domes/bell tower spire height >= 32m, got {max_z:.2f}"
        # Wall plaster UVs must stay cleanly bounded (not stretched by full 42m spire height)
        plaster_uvs = [
            mesh.uvs[ui][1]
            for ti, m in enumerate(mesh.triangle_materials)
            if m == "bld_pbr_plaster_church"
            for ui in mesh.triangle_uvs[ti]
        ]
        assert plaster_uvs and max(plaster_uvs) < 12.0, f"Unexpected vertical UV stretch on church walls: {max(plaster_uvs):.2f}"

    def test_bell_tower_uses_church_plaster_and_smooth_world_uvs(self) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.mesh import MeshBuilder, _emit_lathe_profile, build_procedural_building_mesh

        ring = rectangle(10.0, 10.0, x=-5.0, y=-5.0)
        fp = BuildingFootprint(
            osm_id=99003,
            ring=ring,
            klass="church",
            name="Test Bell Tower",
            height_m=48.0,
            height_source="tag",
            levels=4.0,
            area_m2=100.0,
            tags={"building": "church", "religion": "christian", "denomination": "orthodox"},
        )
        from dataclasses import replace

        grammar = classify_building_grammar(fp)
        grammar = replace(grammar, church_typology="bell_tower")
        mesh = build_procedural_building_mesh(ring, grammar=grammar, height_m=48.0, lod=0)
        mats = set(mesh.triangle_materials)
        assert "bld_pbr_plaster_church" in mats
        assert "bld_plaster_civic" not in mats

        # Direct _emit_lathe_profile UV check: octagonal r=4m, h=8m -> u_max ~ 2*pi*4/4, v_max ~ 8/4
        b = MeshBuilder()
        _emit_lathe_profile(b, 0.0, 0.0, 0.0, [(4.0, 0.0), (4.0, 8.0)], segments=8, material="bld_church_plaster")
        us = [b.mesh.uvs[ui][0] for tri_uv in b.mesh.triangle_uvs for ui in tri_uv]
        vs = [b.mesh.uvs[ui][1] for tri_uv in b.mesh.triangle_uvs for ui in tri_uv]
        assert max(us) == pytest.approx(2.0 * math.pi * 4.0 / 4.0, rel=1e-3)
        assert max(vs) == pytest.approx(8.0 / 4.0, rel=1e-3)

    def test_narrow_tall_industrial_footprint_emits_banded_chimney(self) -> None:
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.mesh import build_procedural_building_mesh

        ring = rectangle(5.0, 5.0, x=-2.5, y=-2.5)
        fp = BuildingFootprint(
            osm_id=99002,
            ring=ring,
            klass="industrial",
            name="Test Chimney",
            height_m=36.0,
            height_source="tag",
            levels=1.0,
            area_m2=25.0,
            tags={"building": "industrial", "man_made": "chimney"},
        )
        grammar = classify_building_grammar(fp)
        mesh = build_procedural_building_mesh(
            ring,
            grammar=grammar,
            height_m=36.0,
            lod=0,
        )
        mats = set(mesh.triangle_materials)
        assert "bld_brick_industrial" in mats
        assert "bld_plaster_civic" in mats, "Expected red-and-white aviation bands on tall chimney"
        assert max(p[2] for p in mesh.positions) >= 35.0

    def test_orthodox_church_sparse_windows_max_3_per_wall(self) -> None:
        """Orthodox church nave edges must emit sparse windows (<=3 per wall, >=4.8m spacing), never barcode rows."""
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.mesh import build_procedural_building_mesh

        # Large 24m x 18m cathedral nave (previously emitted up to 10 crowded windows per wall)
        ring = rectangle(24.0, 18.0, x=-12.0, y=-9.0)
        fp = BuildingFootprint(
            osm_id=99003,
            ring=ring,
            klass="church",
            name="Преображенский собор",
            height_m=22.0,
            height_source="tag",
            levels=2.0,
            area_m2=432.0,
            tags={
                "building": "church",
                "religion": "christian",
                "denomination": "russian_orthodox",
            },
        )
        grammar = classify_building_grammar(fp)
        assert grammar.is_orthodox_church is True
        mesh = build_procedural_building_mesh(
            ring,
            grammar=grammar,
            height_m=22.0,
            lod=0,
        )
        # Count front-facing window quads emitted on the south wall (y ~ -9.04, normal ny < -0.9, excluding cornice)
        win_centers_x: list[tuple[float, float]] = []
        for tri, mat in zip(mesh.triangles, mesh.triangle_materials):
            if mat != "bld_atlas_facade":
                continue
            pts = [mesh.positions[vi] for vi, _ in tri]
            n = mesh.normals[tri[0][1]]
            xs = [p[0] for p in pts]
            zs = [p[2] for p in pts]
            cy = sum(p[1] for p in pts) / 3.0
            cz = sum(zs) / 3.0
            w_span = max(xs) - min(xs)
            if abs(cy - (-9.04)) < 0.02 and n[1] < -0.9 and w_span <= 0.90 and cz < 9.5:
                cx = round(sum(xs) / 3.0, 1)
                win_centers_x.append((cx, round(cz, 1)))
        # Deduplicate triangles belonging to the same window opening (cluster within 1.5m x 1.5m)
        unique_openings: list[tuple[float, float]] = []
        for cx, cz in win_centers_x:
            if not any(abs(cx - ux) < 1.5 and abs(cz - uz) < 1.5 for ux, uz in unique_openings):
                unique_openings.append((cx, cz))
        # Filter to distinct X bay positions on the 24m wall
        unique_xs = sorted({round(x, 0) for x, _ in unique_openings})
        assert 1 <= len(unique_xs) <= 3, f"Expected <=3 sparse window bays on 24m church wall, got {unique_xs}"
        if len(unique_xs) >= 2:
            for a, b in zip(unique_xs, unique_xs[1:]):
                assert (b - a) >= 4.8, f"Church window bays too close: {a} vs {b}"

    def test_recessed_window_bay_winding_and_watertight_reveals(self) -> None:
        """All 4 recess reveal faces and glass must face into the opening with zero gaps."""
        from ivanovo2beam.buildings.mesh import MeshBuilder, _emit_3d_recessed_window_bay

        origin = (0.0, 0.0)
        tangent = (1.0, 0.0)
        normal = (0.0, -1.0)
        up = np.array([0.0, 0.0, 1.0])
        t_vec = np.array([tangent[0], tangent[1], 0.0])
        n_vec = np.array([normal[0], normal[1], 0.0])
        recess_m = 0.22

        b = MeshBuilder()
        os0, os1, oz0, oz1 = _emit_3d_recessed_window_bay(
            b,
            origin,
            tangent,
            normal,
            s_edge_offset=0.0,
            s0=0.0,
            s1=3.0,
            z0=0.0,
            z1=3.0,
            min_base_z=0.0,
            open_w=1.4,
            open_h=1.6,
            sill_offset_z=0.85,
            recess_m=recess_m,
            wall_material="bld_wall_test",
            tile_w=2.0,
            tile_h=2.0,
            reveal_material="bld_reveal_test",
        )
        d = -max(0.16, abs(recess_m))
        d_glass = d + 0.025

        def _tri_normal(tri):
            v0, v1, v2 = (np.array(b.mesh.positions[vi]) for vi, _ in tri)
            cross = np.cross(v1 - v0, v2 - v0)
            norm = np.linalg.norm(cross)
            assert norm > 1e-9
            return cross / norm

        left_jamb = []
        right_jamb = []
        lintel_soffit = []
        sill_bed = []
        glass_tris = []

        for tri, mat in zip(b.mesh.triangles, b.mesh.triangle_materials):
            pts = np.array([b.mesh.positions[vi] for vi, _ in tri])
            s_vals = pts[:, 0]
            d_vals = -pts[:, 1]
            z_vals = pts[:, 2]
            tn = _tri_normal(tri)
            if mat == "bld_reveal_test":
                if np.allclose(s_vals, os0, atol=1e-6):
                    left_jamb.append((tn, d_vals, z_vals))
                elif np.allclose(s_vals, os1, atol=1e-6):
                    right_jamb.append((tn, d_vals, z_vals))
                elif np.allclose(z_vals, oz1, atol=1e-6):
                    lintel_soffit.append((tn, s_vals, d_vals))
                elif np.allclose(z_vals, oz0, atol=1e-6):
                    sill_bed.append((tn, s_vals, d_vals))
            elif mat == "bld_glass_interiors":
                glass_tris.append((tn, s_vals, d_vals, z_vals))

        assert len(left_jamb) == 2
        assert len(right_jamb) == 2
        assert len(lintel_soffit) == 2
        assert len(sill_bed) == 2
        assert len(glass_tris) == 2

        for tn, d_vals, z_vals in left_jamb:
            assert float(np.dot(tn, t_vec)) > 0.99
        assert min(float(d_vals.min()) for _, d_vals, _ in left_jamb) == pytest.approx(d, abs=1e-6)
        assert max(float(d_vals.max()) for _, d_vals, _ in left_jamb) == pytest.approx(0.0, abs=1e-6)

        for tn, d_vals, z_vals in right_jamb:
            assert float(np.dot(tn, -t_vec)) > 0.99
        assert min(float(d_vals.min()) for _, d_vals, _ in right_jamb) == pytest.approx(d, abs=1e-6)
        assert max(float(d_vals.max()) for _, d_vals, _ in right_jamb) == pytest.approx(0.0, abs=1e-6)

        for tn, s_vals, d_vals in lintel_soffit:
            assert float(np.dot(tn, -up)) > 0.99
        assert min(float(d_vals.min()) for _, _, d_vals in lintel_soffit) == pytest.approx(d, abs=1e-6)
        assert max(float(d_vals.max()) for _, _, d_vals in lintel_soffit) == pytest.approx(0.0, abs=1e-6)

        for tn, s_vals, d_vals in sill_bed:
            assert float(np.dot(tn, up)) > 0.99
        assert min(float(d_vals.min()) for _, _, d_vals in sill_bed) == pytest.approx(d, abs=1e-6)
        assert max(float(d_vals.max()) for _, _, d_vals in sill_bed) == pytest.approx(0.0, abs=1e-6)

        for tn, s_vals, d_vals, z_vals in glass_tris:
            assert float(np.dot(tn, n_vec)) > 0.99
            assert np.allclose(d_vals, d_glass, atol=1e-6)
            assert d < d_glass < 0.0

    def test_tier_a_khrushchevka_slim_triangle_and_xml_budget(self, tmp_path: Path) -> None:
        """5F 40x12m Tier-A Khrushchevka must stay <= 5,500 tris & <= 280 KB XML with 3D reveals intact."""
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.mesh import build_procedural_building_mesh, write_dae

        ring = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 12.0], [0.0, 12.0], [0.0, 0.0]], dtype=np.float64)
        for mat_hint in ("brick", "panel"):
            fp = BuildingFootprint(
                osm_id=42001,
                ring=ring,
                klass="apartments",
                height_m=15.0,
                levels=5.0,
                name="",
                area_m2=480.0,
                height_source="osm",
                roof_shape="flat",
                material=mat_hint,
            )
            gram = classify_building_grammar(fp)
            mesh = build_procedural_building_mesh(ring, grammar=gram, height_m=15.0, lod=0, detail_tier="A")
            assert mesh.triangle_count <= 5_500, f"{gram.typology} exceeded budget: {mesh.triangle_count} tris"
            dae_path = tmp_path / f"khr_{mat_hint}.dae"
            written = write_dae(dae_path, mesh, name=f"khr_{mat_hint}", materials=mesh.unique_materials())
            assert written <= 280 * 1024, f"{gram.typology} XML too large: {written / 1024:.1f} KB"
            mats = set(mesh.unique_materials())
            assert "bld_glass_interiors" in mats
            assert "bld_pbr_trim_concrete" in mats

    def test_bay_budget_keeps_windows_and_collision_on_oversize_facades(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ivanovo2beam.buildings import export

        # The long block exceeds the budget on its own. It must not consume
        # the allowance for the next block, nor lose its windows or collider.
        monkeypatch.setattr(export, "_MAX_RECESSED_BAYS", 200)
        blocks = [
            BuildingFootprint(
                osm_id=100 + i,
                ring=rectangle(width, 12, 10 + 500 * i, 10),
                klass="apartments",
                height_m=15.0,
                levels=5.0,
                name="",
                area_m2=12 * width,
                height_source="osm",
                roof_shape="flat",
                material="brick",
            )
            for i, width in enumerate((120.0, 40.0))
        ]
        objects, stats = export_buildings(
            blocks, None, level_id="budget", level_dir=tmp_path, chunk_size_m=500,
            generate_fences=False, generate_textures=False,
        )
        assert (stats.tier_a_buildings, stats.tier_b_buildings) == (1, 1)
        assert len(objects) == 2
        for obj in objects:
            assert obj["collisionType"] == "Collision Mesh"
            xml = ET.parse(tmp_path / "art/shapes/buildings" / Path(obj["shapeName"]).name)
            faces = xml.find(f".//{COLLADA_NS}geometry")
            assert faces is not None
            mats = {t.attrib["material"] for t in faces.iter(f"{COLLADA_NS}triangles")}
            assert "bld_glass_interiors" in mats
            assert ("bld_pbr_trim_concrete" in mats) == (obj["position"][0] > 500)

    def test_regional_budget_keeps_strip_windows_and_solid_fences(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ivanovo2beam.buildings import export
        from ivanovo2beam.buildings.fences import FenceSegment

        block = BuildingFootprint(207, rectangle(50, 12, 10, 10), "apartments", 15, 5, "", 600, "osm")
        monkeypatch.setattr(export, "_MAX_RECESSED_BAYS", 0)
        monkeypatch.setattr(export, "_MAX_FLUSH_BAYS", 0)
        monkeypatch.setattr(export, "_MAX_DETAILED_FENCES", 0)
        fence = FenceSegment(208, np.array([[1010.0, 10.0], [1020.0, 10.0]]), "fence_wood_solid", 1.8)
        objects, stats = export_buildings(
            [block], None, level_id="regional", level_dir=tmp_path, generate_textures=False,
            explicit_barriers=[fence], chunk_size_m=500,
        )
        assert stats.buildings == 1 and stats.lod0_buildings == 0
        assert len(objects) == 2
        for obj in objects:
            assert obj["collisionType"] == "Collision Mesh"
            xml = ET.parse(tmp_path / "art/shapes/buildings" / Path(obj["shapeName"]).name)
            faces = xml.find(f".//{COLLADA_NS}geometry")
            assert faces is not None
            mats = {t.attrib["material"] for t in faces.iter(f"{COLLADA_NS}triangles")}
            if obj["position"][0] > 1000:
                assert mats == {"bld_atlas_fence"}
            else:
                assert "bld_atlas_strips" in mats

    def test_export_splits_chunk_exceeding_max_chunk_tris(self, tmp_path: Path) -> None:
        """Oversized (chunk, role, group) buckets must deterministically sub-split into _p0, _p1, ..."""
        from ivanovo2beam.buildings.export import MAX_CHUNK_TRIS

        class _FlatBuild:
            def __init__(self) -> None:
                self.elevations = np.full((64, 64), 100.0)
                self.origin_x = -320.0
                self.origin_y = -320.0
                self.cell_size_m = 10.0

        assert MAX_CHUNK_TRIS == 150_000
        blds: list[BuildingFootprint] = []
        for idx in range(4):
            x0 = 10.0 + idx * 55.0
            ring = np.array(
                [[x0, 10.0], [x0 + 40.0, 10.0], [x0 + 40.0, 22.0], [x0, 22.0], [x0, 10.0]],
                dtype=np.float64,
            )
            blds.append(
                BuildingFootprint(
                    osm_id=50_000 + idx,
                    ring=ring,
                    klass="apartments",
                    height_m=15.0,
                    levels=5.0,
                    name="",
                    area_m2=480.0,
                    height_source="osm",
                    roof_shape="flat",
                    material="brick",
                )
            )
        objs, stats = export_buildings(
            blds,
            _FlatBuild(),
            level_id="test_split",
            level_dir=tmp_path,
            generate_fences=False,
            generate_textures=False,
            split_phase_per_chunk=False,
            max_chunk_tris=8_000,
        )
        assert stats.buildings == 4
        assert len(objs) >= 3
        assert stats.chunks == len(objs)
        names = [o["name"] for o in objs]
        assert any(n.endswith("_p0") for n in names)
        assert any(n.endswith("_p1") for n in names)
        roles = {o["rusngNightRole"] for o in objs}
        groups = {o["rusngNightGroup"] for o in objs}
        tints = {o["rusngNightTint"] for o in objs}
        assert len(roles) == 1
        assert len(groups) == 1
        assert len(tints) == 1
        for obj in objs:
            assert obj["instanceColor"] == [0.0, 0.0, 0.0, 1.0]
            dae_rel = obj["shapeName"].rsplit("/", 1)[-1]
            assert (tmp_path / "art" / "shapes" / "buildings" / dae_rel).is_file()






