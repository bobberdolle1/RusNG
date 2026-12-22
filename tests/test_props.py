"""Tests for Russian roadside props (signs, W-beam guardrails, poles, bus stops)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ivanovo2beam.beamng.level import SceneTree
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData
from ivanovo2beam.roads.network import Road
from ivanovo2beam.roads.props import (
    BUS_STOP_SHELTER,
    BUS_STOP_SIGN,
    GUARDRAIL_MATERIAL,
    POLE_LIGHT_SINGLE,
    POLE_WOOD_OLD,
    ROAD_PROPS_GROUP,
    SIGN_SHAPES,
    add_roadside_props_to_scene,
    build_wbeam_guardrail_mesh,
    export_guardrail_dae,
)


def _road(osm_id: int, points: np.ndarray, **overrides) -> Road:
    base = {
        "osm_id": osm_id,
        "highway": "primary",
        "points": points,
        "width_m": 10.0,
        "lanes": 2,
        "surface": "asphalt",
        "oneway": False,
        "bridge": False,
        "tunnel": False,
        "layer": 0,
        "name": "Prop Road",
        "maxspeed_kph": 60.0,
        "priority": 80,
        "drivable": True,
        "material_key": "Asphalt",
        "decal_material": "road_asphalt_2lane",
    }
    base.update(overrides)
    return Road(**base)


class TestRoadsideProps:
    def test_wbeam_guardrail_mesh_and_dae_export(self, tmp_path: Path) -> None:
        pts_3d = np.array([[float(x), 5.0, 100.0] for x in range(0, 33, 4)], dtype=np.float64)
        mesh = build_wbeam_guardrail_mesh(pts_3d, inward_side=-1.0, post_spacing_m=2.0, localize=True)
        assert len(mesh.positions) > 20
        assert len(mesh.triangles) > 20
        assert len(mesh.normals) == len(mesh.positions)
        assert len(mesh.uvs) == len(mesh.positions)
        # Posts sink 0.25m below ground; top beam sits ~0.77m above ground
        zs = [p[2] + mesh.origin[2] for p in mesh.positions]
        assert min(zs) == pytest.approx(99.75, abs=0.05)
        assert max(zs) == pytest.approx(100.77, abs=0.05)

        dae = tmp_path / "guardrail_test.dae"
        assert export_guardrail_dae(dae, mesh, "guardrail_test") > 0
        root = ET.parse(dae).getroot()
        ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
        mat = root.find(".//c:material", ns)
        assert mat is not None and mat.attrib.get("id") == GUARDRAIL_MATERIAL

    def test_signs_poles_bus_stops_and_bridge_guardrails(self, tmp_path: Path) -> None:
        elev = np.full((16, 16), 100.0, dtype=np.float64)
        # Steep drop south of y=-6 for embankment guardrail testing
        elev[:4, :] = 95.0
        build = SimpleNamespace(elevations=elev, origin_x=-50.0, origin_y=-50.0, cell_size_m=50.0)
        tree = SceneTree(level_id="test_level")

        bbox = BBox(west=40.9, south=56.9, east=41.1, north=57.1)
        proj = make_projection(bbox)
        lon_bus, lat_bus = proj.world_to_geo(120.0, -7.0)
        lon_cross, lat_cross = proj.world_to_geo(210.0, -5.0)
        osm = OsmData(
            nodes={1001: (lon_bus, lat_bus), 1002: (lon_cross, lat_cross)},
            node_tags={1001: {"highway": "bus_stop"}, 1002: {"highway": "crossing"}},
        )

        # East-west primary highway leading onto bridge + minor secondary T-junction
        west_app = _road(1, np.array([[0.0, 0.0], [260.0, 0.0]]), highway="primary", maxspeed_kph=60.0, priority=80)
        bridge = _road(2, np.array([[260.0, 0.0], [320.0, 0.0]]), highway="primary", bridge=True, layer=1, priority=80)
        east_app = _road(3, np.array([[320.0, 0.0], [500.0, 0.0]]), highway="primary", maxspeed_kph=60.0, priority=80)
        side = _road(4, np.array([[100.0, 120.0], [100.0, 0.0]]), highway="residential", maxspeed_kph=40.0, priority=30, width_m=7.0)
        rural = _road(5, np.array([[0.0, 200.0], [300.0, 200.0]]), highway="residential", name="ул. Лесная", maxspeed_kph=40.0, priority=30, width_m=7.0)

        counts = add_roadside_props_to_scene(
            tree,
            [west_app, bridge, east_app, side, rural],
            build,
            level_dir=tmp_path,
            osm_data=osm,
            projection=proj,
        )
        assert counts["signs"] >= 4
        assert counts["poles"] >= 4
        assert counts["bus_stops"] == 1
        assert counts["guardrails"] >= 4

        objs = tree.objects[ROAD_PROPS_GROUP]
        shapes = [o["shapeName"] for o in objs if o.get("class") == "TSStatic"]
        assert SIGN_SHAPES["speed_60"] in shapes
        assert SIGN_SHAPES["bridge"] in shapes
        assert SIGN_SHAPES["zebra"] in shapes
        assert SIGN_SHAPES["give_way"] in shapes or SIGN_SHAPES["priority_road"] in shapes
        assert POLE_LIGHT_SINGLE in shapes
        assert POLE_WOOD_OLD in shapes
        assert BUS_STOP_SHELTER in shapes
        assert BUS_STOP_SIGN in shapes
        assert counts["spot_lights"] >= 1

        # Bus stop rotation opens toward road (+Y inward): under BeamNG row-vector v_local * M,
        # local -X = (-1, 0, 0) * M = (-rm[0], -rm[1]) must point north (+Y) toward road centerline y=0.
        bus_obj = next(o for o in objs if o.get("shapeName") == BUS_STOP_SHELTER)
        rm = bus_obj["rotationMatrix"]
        assert -rm[1] > 0.9

        # W-beam guardrail materials & DAE files exist under level_dir
        mat_file = tmp_path / "art" / "shapes" / "road_props" / "main.materials.json"
        assert mat_file.is_file()
        mat_doc = json.loads(mat_file.read_text(encoding="utf-8"))
        assert GUARDRAIL_MATERIAL in mat_doc
        for tex in mat_doc[GUARDRAIL_MATERIAL]["Stages"][0].values():
            if isinstance(tex, str) and tex.startswith("/"):
                assert tex.endswith(".dds")
        for gr_obj in (o for o in objs if "/road_props/guardrail_" in o.get("shapeName", "")):
            rel = gr_obj["shapeName"].split("/test_level/", 1)[1]
            assert (tmp_path / rel).is_file()
            assert gr_obj["collisionType"] == "Collision Mesh"
            assert gr_obj["meshCulling"] is True
            assert "useInstanceRenderData" not in gr_obj
            gr_root = ET.parse(tmp_path / rel).getroot()
            node_ids = {n.attrib.get("id") for n in gr_root.findall(".//c:node", {"c": "http://www.collada.org/2005/11/COLLADASchema"})}
            assert "Colmesh-1" in node_ids
            assert "nulldetail6" in node_ids

        # Collision & instancing optimization checks
        for o in objs:
            if o.get("class") == "SpotLight":
                assert o["nightLight"] == "1"
                assert o["isEnabled"] is False
                continue
            assert o["meshCulling"] is True
            sn = o["shapeName"]
            if sn in {POLE_LIGHT_SINGLE, POLE_WOOD_OLD, BUS_STOP_SHELTER}:
                assert o["collisionType"] == "Collision Mesh"
                assert o["useInstanceRenderData"] is True
            elif sn == BUS_STOP_SIGN or "/Clutter/" in sn:
                assert o["collisionType"] == "Collision Mesh"
                assert o["useInstanceRenderData"] is True

    def test_guardrail_and_poles_never_block_curved_approaches_or_loops(self, tmp_path: Path) -> None:
        elev = np.full((32, 32), 100.0, dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-100.0, origin_y=-100.0, cell_size_m=20.0)
        tree = SceneTree(level_id="test_level")

        # Bridge (layer=1) connecting to a sharply curved approach road (layer=0)
        bridge = _road(10, np.array([[100.0, 100.0], [160.0, 100.0]]), highway="primary", bridge=True, layer=1, width_m=7.0)
        curved_app = _road(
            11,
            np.array([[160.0, 100.0], [185.0, 105.0], [205.0, 125.0], [220.0, 160.0]]),
            highway="primary",
            layer=0,
            width_m=7.0,
        )
        # Hairpin residential loop bending within 3m of itself + unnamed short residential stub
        hairpin = _road(
            12,
            np.array([[20.0, 200.0], [140.0, 200.0], [145.0, 203.0], [140.0, 205.0], [20.0, 205.0]]),
            highway="residential",
            name="Hairpin St",
            width_m=7.0,
        )
        short_unnamed = _road(
            13,
            np.array([[10.0, 280.0], [90.0, 280.0]]),
            highway="residential",
            name="",
            width_m=7.0,
        )

        add_roadside_props_to_scene(tree, [bridge, curved_app, hairpin, short_unnamed], build, level_dir=tmp_path)
        objs = tree.objects[ROAD_PROPS_GROUP]

        # Unnamed short residential stub should get 0 poles
        assert not any(o["name"].startswith("prop_pole_13_") for o in objs)

        # Verify zero prop origins and zero guardrail vertices lie inside any road carriageway
        from ivanovo2beam.roads.build import build_carriageway_index

        idx = build_carriageway_index([bridge, curved_app, hairpin, short_unnamed])
        for o in objs:
            if o.get("class") == "SpotLight":
                continue
            px, py, _ = o["position"]
            if "guardrail_" in o["name"]:
                rel = o["shapeName"].split("/test_level/", 1)[1]
                root = ET.parse(tmp_path / rel).getroot()
                fa = root.find(".//{http://www.collada.org/2005/11/COLLADASchema}float_array")
                assert fa is not None and fa.text
                vals = [float(v) for v in fa.text.split()]
                for k in range(0, len(vals), 3):
                    vx, vy = px + vals[k], py + vals[k + 1]
                    for seg in idx.segments:
                        dx, dy = seg.bx - seg.ax, seg.by - seg.ay
                        l2 = dx * dx + dy * dy
                        t = max(0.0, min(1.0, ((vx - seg.ax) * dx + (vy - seg.ay) * dy) / l2))
                        d = ((seg.ax + t * dx - vx) ** 2 + (seg.ay + t * dy - vy) ** 2) ** 0.5
                        assert d >= seg.half_width - 0.05, f"{o['name']} vertex inside road at d={d:.2f}"
            else:
                for seg in idx.segments:
                    dx, dy = seg.bx - seg.ax, seg.by - seg.ay
                    l2 = dx * dx + dy * dy
                    t = max(0.0, min(1.0, ((px - seg.ax) * dx + (py - seg.ay) * dy) / l2))
                    d = ((seg.ax + t * dx - px) ** 2 + (seg.ay + t * dy - py) ** 2) ** 0.5
                    assert d >= seg.half_width - 0.05, f"{o['name']} inside road at d={d:.2f}"

    def test_overhead_pole_wire_ribbons_batched_without_extra_tsstatics(self, tmp_path: Path) -> None:
        from ivanovo2beam.roads.semantics import (
            ConfidenceLevel,
            LaneDirection,
            LaneSpec,
            RoadNetworkIR,
            RoadRole,
            RoadSegmentIR,
            RuleProvenance,
            SpatialReservationIndex,
        )

        prov = RuleProvenance("osm", ConfidenceLevel.EXPLICIT, "test")
        pts_xy = np.array([[0.0, 0.0], [260.0, 0.0]], dtype=np.float64)
        seg = RoadSegmentIR(
            segment_id="wire_res_1",
            osm_way_id=501,
            start_node_id=1,
            end_node_id=2,
            node_ids=(1, 2),
            points_xy=pts_xy,
            points_z=None,
            length_m=260.0,
            highway="residential",
            role=RoadRole.URBAN_STREET.value,
            surface="asphalt",
            paved=True,
            drivable=True,
            bridge=False,
            tunnel=False,
            layer=0,
            oneway=False,
            roundabout=False,
            divided=False,
            width_m=7.0,
            lanes_forward=1,
            lanes_backward=1,
            lanes=(
                LaneSpec(0, 0, LaneDirection.FORWARD.value, ("through",), 40.0, 3.5, False, False, prov),
                LaneSpec(1, 0, LaneDirection.BACKWARD.value, ("through",), 40.0, 3.5, False, False, prov),
            ),
            speed_limit_kph=40.0,
            overtaking_zones=(),
            marking_zones=(),
            in_settlement=True,
            settlement_name="Иваново",
            settlement_kind="city",
            road_ref="",
            street_name="ул. Садовая",
            priority_rank=30,
        )
        ir = RoadNetworkIR(
            segments=(seg,),
            junctions=(),
            adjacency={},
            settlements=(),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            rules=(),
            turn_restrictions=(),
            urban=None,
        )
        elev = np.full((16, 16), 100.0, dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-50.0, origin_y=-50.0, cell_size_m=50.0)
        tree = SceneTree(level_id="wire_lvl")
        road = _road(501, pts_xy, highway="residential", name="ул. Садовая", width_m=7.0, maxspeed_kph=40.0)

        counts = add_roadside_props_to_scene(
            tree,
            [road],
            build,
            level_dir=tmp_path,
            network_ir=ir,
            reservation_index=SpatialReservationIndex(),
            batch_chunks=True,
        )
        assert counts["poles"] >= 3
        assert counts["pole_chunks"] == 1
        objs = tree.objects[ROAD_PROPS_GROUP]
        # Zero extra TSStatic objects beyond sign_chunks + pole_chunks
        assert len(objs) == counts["sign_chunks"] + counts["pole_chunks"]

        pole_obj = next(o for o in objs if "rusng_pole_chunk_" in o["shapeName"])
        rel = pole_obj["shapeName"].split("/wire_lvl/", 1)[1]
        root = ET.parse(tmp_path / rel).getroot()
        ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
        lod0_tri = int(root.find(".//c:geometry[1]//c:triangles", ns).attrib["count"])
        col_tri = int(root.find(".//c:geometry[3]//c:triangles", ns).attrib["count"])
        # Each pole has 12 Colmesh tris; wires add ZERO Colmesh tris
        assert col_tri == counts["poles"] * 12
        # LOD0 has pole tris + overhead sagging wire ribbon tris
        assert lod0_tri > counts["poles"] * 50

        # Verify all overhead wire vertices stay >= z_ground + 4.8 m
        chunk_z = pole_obj["position"][2]
        pos_vals = [float(v) for v in root.find(".//c:geometry[1]//c:source[1]/c:float_array", ns).text.split()]
        wire_zs = [chunk_z + pos_vals[i + 2] for i in range(0, len(pos_vals), 3) if 104.0 < chunk_z + pos_vals[i + 2] < 107.15]
        assert wire_zs and min(wire_zs) >= 100.0 + 4.8

    def test_pole_lit_cantilever_faces_road_centerline_and_emits_night_spotlights(self, tmp_path: Path) -> None:
        import math
        from ivanovo2beam.roads.props import RUSNG_POLE_LAMP_MATERIAL, STREETLIGHT_SPOT_SPACING_M
        from ivanovo2beam.roads.semantics import (
            ConfidenceLevel,
            LaneDirection,
            LaneSpec,
            RoadNetworkIR,
            RoadRole,
            RoadSegmentIR,
            RuleProvenance,
            SpatialReservationIndex,
        )

        prov = RuleProvenance("osm", ConfidenceLevel.EXPLICIT, "test")
        # Eastbound (+X) primary road at y=0, and Northbound (+Y) secondary road at x=300
        pts_ew = np.array([[0.0, 0.0], [220.0, 0.0]], dtype=np.float64)
        pts_ns = np.array([[300.0, 0.0], [300.0, 220.0]], dtype=np.float64)
        seg_ew = RoadSegmentIR(
            "lit_ew", 701, 1, 2, (1, 2), pts_ew, None, 220.0, "primary", RoadRole.ARTERIAL.value,
            "asphalt", True, True, False, False, 0, False, False, False, 8.0, 1, 1,
            (
                LaneSpec(0, 0, LaneDirection.FORWARD.value, ("through",), 60.0, 4.0, False, False, prov),
                LaneSpec(1, 0, LaneDirection.BACKWARD.value, ("through",), 60.0, 4.0, False, False, prov),
            ),
            60.0, (), (), True, "Иваново", "city", "", "ул. Лежневская", 80,
        )
        seg_ns = RoadSegmentIR(
            "lit_ns", 702, 3, 4, (3, 4), pts_ns, None, 220.0, "secondary", RoadRole.ARTERIAL.value,
            "asphalt", True, True, False, False, 0, False, False, False, 8.0, 1, 1,
            (
                LaneSpec(0, 0, LaneDirection.FORWARD.value, ("through",), 60.0, 4.0, False, False, prov),
                LaneSpec(1, 0, LaneDirection.BACKWARD.value, ("through",), 60.0, 4.0, False, False, prov),
            ),
            60.0, (), (), True, "Иваново", "city", "", "ул. Станкостроителей", 70,
        )
        ir = RoadNetworkIR(
            segments=(seg_ew, seg_ns), junctions=(), adjacency={}, settlements=(),
            crosswalks=(), bus_stops=(), level_crossings=(), rules=(), turn_restrictions=(), urban=None,
        )
        elev = np.full((32, 32), 100.0, dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-100.0, origin_y=-100.0, cell_size_m=30.0)
        tree = SceneTree(level_id="lit_lvl")
        roads = [
            _road(701, pts_ew, highway="primary", name="ул. Лежневская", width_m=8.0),
            _road(702, pts_ns, highway="secondary", name="ул. Станкостроителей", width_m=8.0),
        ]

        counts = add_roadside_props_to_scene(
            tree,
            roads,
            build,
            level_dir=tmp_path,
            network_ir=ir,
            reservation_index=SpatialReservationIndex(),
            batch_chunks=True,
        )
        assert counts["poles"] >= 6
        assert counts["spot_lights"] >= 4

        objs = tree.objects[ROAD_PROPS_GROUP]
        pole_chunks = [o for o in objs if "rusng_pole_chunk_" in o.get("shapeName", "")]
        assert len(pole_chunks) >= 2
        for pole_chunk in pole_chunks:
            assert pole_chunk["nightEmissive"] == "1"
            assert pole_chunk["instanceColor"] == [0.0, 0.0, 0.0, 1.0]
            assert pole_chunk["useInstanceRenderData"] is True

        mat_doc = json.loads((tmp_path / "art" / "shapes" / "props" / "main.materials.json").read_text(encoding="utf-8"))
        assert RUSNG_POLE_LAMP_MATERIAL in mat_doc
        lamp_s0 = mat_doc[RUSNG_POLE_LAMP_MATERIAL]["Stages"][0]
        assert lamp_s0["emissive"] is True
        assert lamp_s0["instanceEmissive"] is True
        assert lamp_s0["emissiveIntensityNits"] == 3500

        # Verify lamp diffuser geometry in COLLADA overhangs TOWARD roadway centerline (never outward)
        ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
        lamp_world_pts: list[tuple[float, float, float]] = []
        for pole_chunk in pole_chunks:
            rel = pole_chunk["shapeName"].split("/lit_lvl/", 1)[1]
            root = ET.parse(tmp_path / rel).getroot()
            lamp_tris = root.find(f".//c:geometry[1]//c:triangles[@material='{RUSNG_POLE_LAMP_MATERIAL}']", ns)
            assert lamp_tris is not None
            p_vals = [float(v) for v in root.find(".//c:geometry[1]//c:source[1]/c:float_array", ns).text.split()]
            idxs = [int(v) for v in lamp_tris.find("c:p", ns).text.split()]
            cx, cy, cz = pole_chunk["position"]
            lamp_world_pts.extend(
                (cx + p_vals[idxs[k] * 3], cy + p_vals[idxs[k] * 3 + 1], cz + p_vals[idxs[k] * 3 + 2])
                for k in range(0, len(idxs), 3)
            )
        # Eastbound road (y=0) poles stand at y = -5.65; lamp heads must lean inward toward y=0 (y > -5.0)
        ew_lamps = [pt for pt in lamp_world_pts if pt[0] < 240.0]
        assert ew_lamps
        assert all(-5.0 < pt[1] < -3.0 for pt in ew_lamps)
        # Northbound road (x=300) poles stand at x = +305.65; lamp heads must lean inward toward x=300 (x < 305.0)
        ns_lamps = [pt for pt in lamp_world_pts if pt[0] > 260.0]
        assert ns_lamps
        assert all(303.0 < pt[0] < 305.0 for pt in ns_lamps)

        # Verify SpotLight objects, parameters, coordinates, downward -Z aim, and >= 38 m spacing
        spots = [o for o in objs if o.get("class") == "SpotLight"]
        assert len(spots) == counts["spot_lights"]
        for i, sp in enumerate(spots):
            assert sp["nightLight"] == "1"
            assert sp["isEnabled"] is False
            assert sp["castShadows"] is False
            assert sp["color"] == [1.0, 0.76, 0.44, 1.0]
            assert sp["innerAngle"] == 64
            assert sp["outerAngle"] == 132
            assert sp["range"] == 32
            assert sp["brightness"] == pytest.approx(2.6)
            assert sp["intensity"] == 2800
            assert sp["priority"] == 3
            assert sp["rotationMatrix"] == [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0]
            # Ground is 100.0, z_embed = 0.15 -> z = 99.85 + 7.85 = 107.70
            assert sp["position"][2] == pytest.approx(107.70, abs=1e-3)
            for j in range(i + 1, len(spots)):
                d = math.hypot(sp["position"][0] - spots[j]["position"][0], sp["position"][1] - spots[j]["position"][1])
                assert d >= 28.0 - 1e-3

    def test_streetlight_smoothing_consistent_twoway_side_median_rejection_and_wire_safety(self, tmp_path: Path) -> None:
        from ivanovo2beam.roads.build import build_carriageway_index
        from ivanovo2beam.roads.props import _resolve_pole_orientation
        from ivanovo2beam.roads.semantics import (
            ConfidenceLevel,
            LaneDirection,
            LaneSpec,
            RoadNetworkIR,
            RoadRole,
            RoadSegmentIR,
            RuleProvenance,
            SpatialReservationIndex,
        )

        prov = RuleProvenance("osm", ConfidenceLevel.EXPLICIT, "test")

        # 1. Two-way road split into an Eastbound-digitized way (0..180) and Westbound-digitized way (360..180):
        #    poles must stay consistently on the SAME (south) side instead of jumping across the road.
        pts_a = np.array([[0.0, 0.0], [180.0, 0.0]], dtype=np.float64)
        pts_b = np.array([[360.0, 0.0], [180.0, 0.0]], dtype=np.float64)
        # 2. Dual carriageway with a narrow 4 m median (roads at y=100 & y=111, half_w=3.5 -> gap 4.0 m)
        #    plus an intersecting cross street at x=120 along y=200 road to test wire crossing suppression.
        pts_dc_s = np.array([[0.0, 100.0], [240.0, 100.0]], dtype=np.float64)
        pts_dc_n = np.array([[240.0, 111.0], [0.0, 111.0]], dtype=np.float64)
        # 3. Road with a sharp 60-deg bend (y=220) to verify overhead wires skip spans turning > 28 deg
        #    and intersecting side street at x=90 to verify wires never cross carriageways.
        pts_bend = np.array([[0.0, 220.0], [100.0, 220.0], [160.0, 220.0], [210.0, 310.0]], dtype=np.float64)
        pts_cross = np.array([[85.0, 180.0], [85.0, 260.0]], dtype=np.float64)

        roads = [
            _road(801, pts_a, highway="primary", name="пр. Ленина", width_m=8.0, oneway=False),
            _road(802, pts_b, highway="primary", name="пр. Ленина", width_m=8.0, oneway=False),
            _road(803, pts_dc_s, highway="primary", name="бул. Кокуй", width_m=7.0, oneway=True),
            _road(804, pts_dc_n, highway="primary", name="бул. Кокуй", width_m=7.0, oneway=True),
            _road(805, pts_bend, highway="secondary", name="ул. Станкостроителей", width_m=8.0, oneway=False),
            _road(806, pts_cross, highway="tertiary", name="пер. Поперечный", width_m=7.0, oneway=False),
        ]
        # Build minimal IR so chunking runs cleanly
        segs = tuple(
            RoadSegmentIR(
                f"s_{r.osm_id}", r.osm_id, r.osm_id * 10, r.osm_id * 10 + 1, (r.osm_id * 10, r.osm_id * 10 + 1),
                r.points, None, float(np.hypot(np.diff(r.points[:, 0]), np.diff(r.points[:, 1])).sum()),
                r.highway, RoadRole.ARTERIAL.value, "asphalt", True, True, False, False, 0, r.oneway, False, False,
                r.width_m, 1, 0 if r.oneway else 1,
                (LaneSpec(0, 0, LaneDirection.FORWARD.value, ("through",), 60.0, 4.0, False, False, prov),),
                60.0, (), (), True, "Иваново", "city", "", r.name, r.priority,
            )
            for r in roads
        )
        ir = RoadNetworkIR(
            segments=segs, junctions=(), adjacency={}, settlements=(),
            crosswalks=(), bus_stops=(), level_crossings=(), rules=(), turn_restrictions=(), urban=None,
        )
        elev = np.full((32, 32), 100.0, dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-50.0, origin_y=-50.0, cell_size_m=20.0)
        tree = SceneTree(level_id="smooth_lvl")

        counts = add_roadside_props_to_scene(
            tree,
            roads,
            build,
            level_dir=tmp_path,
            network_ir=ir,
            reservation_index=SpatialReservationIndex(),
            batch_chunks=True,
        )
        assert counts["poles"] >= 8
        objs = tree.objects[ROAD_PROPS_GROUP]
        spots = [o for o in objs if o.get("class") == "SpotLight"]

        # 1. Both halves of two-way pr. Lenina (y=0) must keep spotlights on the SOUTH side (y < 0),
        #    even on the reversed Westbound-digitized half x in [180..360]!
        lenina_spots = [sp for sp in spots if -15.0 < sp["position"][1] < 15.0]
        assert any(sp["position"][0] < 180.0 for sp in lenina_spots)
        assert any(sp["position"][0] > 180.0 for sp in lenina_spots)
        assert all(sp["position"][1] < 0.0 for sp in lenina_spots)

        # 2. Dual carriageway (y=100 & y=111): ZERO poles/lamps inside narrow median [103.5..107.5];
        #    outer curbs sit at y < 100 (leaning north) and y > 111 (leaning south).
        dc_spots = [sp for sp in spots if 90.0 < sp["position"][1] < 122.0]
        assert dc_spots
        assert all(not (103.5 <= sp["position"][1] <= 107.5) for sp in dc_spots)

        # 3. Verify NO wire vertex crosses the intersecting street at x=85 (half_w=3.5 -> x in [81.5..88.5])
        ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
        for o in objs:
            if "rusng_pole_chunk_" not in o.get("shapeName", ""):
                continue
            rel = o["shapeName"].split("/smooth_lvl/", 1)[1]
            root = ET.parse(tmp_path / rel).getroot()
            # Check lamp heads & verify Colmesh never falls in narrow median
            col_fa = root.find(".//c:geometry[3]//c:source[1]/c:float_array", ns)
            assert col_fa is not None and col_fa.text
            cx, cy, cz = o["position"]
            cvals = [float(v) for v in col_fa.text.split()]
            for k in range(0, len(cvals), 3):
                wy = cy + cvals[k + 1]
                assert not (103.6 <= wy <= 107.4), f"Pole colmesh placed inside narrow median at y={wy:.2f}"
            # Check overhead wire vertices (z between 104.5 and 107.6) do not cross x in [82.0..88.0] near y=214
            l0_fa = root.find(".//c:geometry[1]//c:source[1]/c:float_array", ns)
            assert l0_fa is not None and l0_fa.text
            l0vals = [float(v) for v in l0_fa.text.split()]
            for k in range(0, len(l0vals), 3):
                wx, wy, wz = cx + l0vals[k], cy + l0vals[k + 1], cz + l0vals[k + 2]
                if 104.5 < wz < 107.6 and 205.0 < wy < 235.0:
                    assert not (82.0 <= wx <= 88.0), f"Wire crossed intersecting road at ({wx:.2f}, {wy:.2f})"

        # 4. Streetlight next to a higher-priority primary road snaps inward toward the primary centerline
        #    (even if placed by a lower-priority secondary ramp merging nearby), and rejects median slivers.
        r_main = _road(901, np.array([[0.0, 0.0], [200.0, 0.0]]), highway="primary", width_m=10.0)
        r_side = _road(902, np.array([[0.0, -20.0], [200.0, -20.0]]), highway="secondary", width_m=7.0)
        cidx = build_carriageway_index([r_main, r_side])
        # Pole at (100, -7.2): 2.2 m south of primary curb (y=-5.0), far from secondary (y=-16.5) -> snaps north (+Y)
        snapped = _resolve_pole_orientation(100.0, -7.2, 0.0, -1.0, r_side, cidx, is_lit=True)
        assert snapped is not None
        assert snapped[1] > 0.99
        # Narrow median sliver between two parallel primary carriageways (y=0 & y=12, half_w=4 -> gap 4 m) -> rejected
        r_p1 = _road(903, np.array([[0.0, 0.0], [200.0, 0.0]]), highway="primary", width_m=8.0)
        r_p2 = _road(904, np.array([[0.0, 12.0], [200.0, 12.0]]), highway="primary", width_m=8.0)
        cidx_med = build_carriageway_index([r_p1, r_p2])
        assert _resolve_pole_orientation(100.0, 6.0, 0.0, -1.0, r_p1, cidx_med, is_lit=True) is None

    def test_rural_highways_get_no_curbs_or_railings_and_urban_palette_is_softened(self, tmp_path: Path) -> None:
        from dataclasses import replace as dc_replace

        from ivanovo2beam.roads.props import (
            RUSNG_CURB_BLACK_MATERIAL,
            RUSNG_CURB_WHITE_MATERIAL,
            RUSNG_RAILING_MATERIAL,
            build_avenue_curbs_and_railings,
            emit_rusng_pole_assets,
        )
        from ivanovo2beam.roads.semantics import (
            ConfidenceLevel,
            LaneDirection,
            LaneSpec,
            ReservationKind,
            RoadNetworkIR,
            RoadRole,
            RoadSegmentIR,
            RuleProvenance,
            SpatialReservationIndex,
            UrbanExportIR,
        )

        pts = np.array([[0.0, 0.0], [120.0, 0.0]], dtype=np.float64)
        prov = RuleProvenance("test", ConfidenceLevel.EXPLICIT, "unit test")

        def _ir_seg(wid: int, hw: str, role: str, speed: float, in_set: bool) -> RoadSegmentIR:
            lanes = (
                LaneSpec(0, 0, LaneDirection.FORWARD.value, ("through",), speed, 3.5, False, False, prov),
                LaneSpec(1, 0, LaneDirection.BACKWARD.value, ("through",), speed, 3.5, False, False, prov),
            )
            return RoadSegmentIR(
                segment_id=f"seg_{wid}", osm_way_id=wid, start_node_id=1, end_node_id=2, node_ids=(1, 2),
                points_xy=pts, points_z=None, length_m=120.0, highway=hw, role=role,
                surface="asphalt", paved=True, drivable=True, bridge=False, tunnel=False, layer=0,
                oneway=False, roundabout=False, divided=False, width_m=7.0,
                lanes_forward=1, lanes_backward=1, lanes=lanes, speed_limit_kph=speed,
                overtaking_zones=(), marking_zones=(), in_settlement=in_set,
                settlement_name=("Иваново" if in_set else ""), settlement_kind=("city" if in_set else ""),
                road_ref="Р-152", street_name="", priority_rank=80,
            )

        # 1. Rural trunk 90 km/h outside settlement -> ZERO curbs/railings
        r_trunk = dc_replace(_road(950, pts, highway="trunk", width_m=14.0), maxspeed_kph=90.0)
        ir_trunk = RoadNetworkIR(
            segments=(_ir_seg(950, "trunk", RoadRole.HIGHWAY.value, 90.0, False),),
            junctions=(), crosswalks=(), bus_stops=(), level_crossings=(), settlements=(),
            rules=(), turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        assert build_avenue_curbs_and_railings([r_trunk], ir_trunk) == ([], [])

        # 2. Rural primary 90 km/h outside settlement -> ZERO curbs/railings
        r_prim_rural = dc_replace(_road(951, pts, highway="primary", width_m=7.0), maxspeed_kph=90.0)
        ir_prim_rural = RoadNetworkIR(
            segments=(_ir_seg(951, "primary", RoadRole.HIGHWAY.value, 90.0, False),),
            junctions=(), crosswalks=(), bus_stops=(), level_crossings=(), settlements=(),
            rules=(), turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        assert build_avenue_curbs_and_railings([r_prim_rural], ir_prim_rural) == ([], [])

        # 3. Rural primary 60 km/h outside settlement with NO adjacent buildings -> ZERO curbs/railings
        r_prim_no_bldg = dc_replace(_road(952, pts, highway="primary", width_m=7.0), maxspeed_kph=60.0)
        ir_prim_no_bldg = RoadNetworkIR(
            segments=(_ir_seg(952, "primary", RoadRole.ARTERIAL.value, 60.0, False),),
            junctions=(), crosswalks=(), bus_stops=(), level_crossings=(), settlements=(),
            rules=(), turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        assert build_avenue_curbs_and_railings([r_prim_no_bldg], ir_prim_no_bldg) == ([], [])

        # 4. Urban primary 60 km/h inside settlement -> uniform grey curbs emitted; railings strictly near crosswalk wings
        r_urb = dc_replace(_road(953, pts, highway="primary", width_m=14.0), maxspeed_kph=60.0)
        res_bldg = SpatialReservationIndex()
        res_bldg.reserve_circle("b1", ReservationKind.BUILDING.value, 60.0, 18.0, 6.0)
        from ivanovo2beam.roads.semantics import ConfidenceLevel, PedestrianCrossingIR, RuleProvenance
        cw_urb = PedestrianCrossingIR(
            "cw_urb", 953, "seg_953", 30.0, (30.0, 0.0), (1.0, 0.0), 4.0, "traffic_signals",
            True, True, "1.14.2", ("5.19.1", "5.19.2"), (),
            RuleProvenance("osm", ConfidenceLevel.EXPLICIT, "test"),
        )
        ir_urb = RoadNetworkIR(
            segments=(_ir_seg(953, "primary", RoadRole.ARTERIAL.value, 60.0, True),),
            junctions=(), crosswalks=(cw_urb,), bus_stops=(), level_crossings=(), settlements=(),
            rules=(), turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), res_bldg),
        )
        curbs, rails = build_avenue_curbs_and_railings([r_urb], ir_urb)
        assert curbs and rails
        assert all(c.color_hex in {"#8C8E90", "#828485"} for c in curbs)

        # 5. Uniform weathered grey concrete curb palette (no alternating piano-key checker stripes)
        mat_path = emit_rusng_pole_assets(tmp_path, "curb_pal_lvl")
        mats = json.loads(mat_path.read_text(encoding="utf-8"))
        w_rgb = mats[RUSNG_CURB_WHITE_MATERIAL]["Stages"][0]["baseColorFactor"][:3]
        b_rgb = mats[RUSNG_CURB_BLACK_MATERIAL]["Stages"][0]["baseColorFactor"][:3]
        r_rgb = mats[RUSNG_RAILING_MATERIAL]["Stages"][0]["baseColorFactor"][:3]
        assert all(0.48 <= v <= 0.60 for v in w_rgb), f"Expected uniform weathered grey curb, got {w_rgb}"
        assert all(0.46 <= v <= 0.56 for v in b_rgb), f"Expected uniform weathered grey curb, got {b_rgb}"
        assert max(abs(a - b) for a, b in zip(w_rgb, b_rgb, strict=True)) <= 0.08
        assert all(0.25 <= v <= 0.38 for v in r_rgb), f"Expected weathered graphite railing, got {r_rgb}"

    def test_short_divided_oneway_urban_avenues_emit_pooled_streetlamps_without_settlement_poly(
        self, tmp_path: Path
    ) -> None:
        """Compact urban micro-slices (settlements=0) still emit regular ~28-32 m avenue streetlamps."""
        from dataclasses import replace as dc_replace
        from ivanovo2beam.roads.semantics import (
            ConfidenceLevel,
            RoadNetworkIR,
            RoadRole,
            RoadSegmentIR,
            RuleProvenance,
            SpatialReservationIndex,
            UrbanExportIR,
        )

        prov = RuleProvenance("osm", ConfidenceLevel.EXPLICIT, "test")
        segs_roads = []
        segs_ir = []
        # 4 chained short oneway dual-carriageway segments (52-64 m, maxspeed=60, in_settlement=False)
        for i, (oid, x0, x1) in enumerate([(101, 0.0, 52.0), (102, 52.0, 108.0), (103, 108.0, 172.0), (104, 172.0, 232.0)]):
            pts = np.array([[x0, 0.0], [x1, 0.0]], dtype=np.float64)
            segs_roads.append(
                dc_replace(_road(oid, pts, highway="primary", width_m=10.5), oneway=True, maxspeed_kph=60.0)
            )
            segs_ir.append(
                RoadSegmentIR(
                    f"seg_{oid}", oid, i + 1, i + 2, (i + 1, i + 2), pts, None, x1 - x0,
                    "primary", RoadRole.ARTERIAL.value, "asphalt", True, True, False, False, 0,
                    True, False, False, 10.5, 3, 0, (), 60.0, (), (),
                    False, "", "", "", "Шереметевский проспект", 80, lit=None,
                )
            )
        ir = RoadNetworkIR(
            segments=tuple(segs_ir), junctions=(), crosswalks=(), bus_stops=(),
            level_crossings=(), settlements=(), rules=(), turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        elev = np.full((32, 32), 100.0, dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-50.0, origin_y=-50.0, cell_size_m=12.0)
        tree = SceneTree(level_id="micro_lamp_lvl")
        pooled: list[list[float | int]] = []
        counts = add_roadside_props_to_scene(
            tree,
            segs_roads,
            build,
            level_dir=tmp_path,
            network_ir=ir,
            reservation_index=ir.urban.reservation_index,
            batch_chunks=True,
            pooled_lights_out=pooled,
        )
        assert counts["poles"] >= 6, f"Expected >= 6 avenue poles on 232 m divided corridor, got {counts}"
        assert len(pooled) >= 6, f"Expected >= 6 pooled_lights, got {len(pooled)}"


