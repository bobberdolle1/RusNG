"""Unit tests for coherent urban corridor fabric, sidewalk continuity,
corner fillets, tapered end ramps, residential courtyards, bus shelters,
АЗС dual driveways/kiosk/totem, and hardscape_*_polys shared contract.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon

from ivanovo2beam.buildings.footprints import BuildingFootprint
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData, OsmWay
from ivanovo2beam.roads.semantics import (
    BusBayAnchorIR,
    BusStopIR,
    CarriagewayEdgeIR,
    ConfidenceLevel,
    LaneDirection,
    LaneSpec,
    PedestrianCrossingIR,
    ReservationKind,
    RoadNetworkIR,
    RoadRole,
    RoadSegmentIR,
    RuleProvenance,
    SettlementZoneIR,
    SidewalkCorridorIR,
    SpatialReservationIndex,
    UrbanExportIR,
)
from ivanovo2beam.urban import UrbanDressingStats, export_urban_dressing

COLLADA_NS = "{http://www.collada.org/2005/11/COLLADASchema}"
BBOX = BBox(west=40.8, south=56.8, east=41.5, north=57.1)


def _rect_ring(w: float, h: float, x0: float = 0.0, y0: float = 0.0) -> np.ndarray:
    return np.array(
        [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h], [x0, y0]],
        dtype=np.float64,
    )


def _make_seg(
    seg_id: str,
    osm_way_id: int,
    pts_xy: list[tuple[float, float]],
    *,
    role: str = RoadRole.URBAN_STREET.value,
    highway: str = "residential",
    width_m: float = 8.0,
    in_settlement: bool = True,
) -> RoadSegmentIR:
    arr = np.asarray(pts_xy, dtype=np.float64)
    deltas = np.diff(arr, axis=0)
    length_m = float(np.sum(np.hypot(deltas[:, 0], deltas[:, 1])))
    prov = RuleProvenance("test", ConfidenceLevel.EXPLICIT, "test segment", osm_way_id)
    lane_w = width_m * 0.5
    return RoadSegmentIR(
        segment_id=seg_id,
        osm_way_id=osm_way_id,
        start_node_id=osm_way_id * 10 + 1,
        end_node_id=osm_way_id * 10 + 2,
        node_ids=tuple(osm_way_id * 10 + i + 1 for i in range(len(pts_xy))),
        points_xy=arr,
        points_z=None,
        length_m=length_m,
        highway=highway,
        role=role,
        surface="asphalt",
        paved=True,
        drivable=True,
        bridge=False,
        tunnel=False,
        layer=0,
        oneway=False,
        roundabout=False,
        divided=False,
        width_m=width_m,
        lanes_forward=1,
        lanes_backward=1,
        lanes=(
            LaneSpec(0, 0, LaneDirection.FORWARD.value, ("through",), 60.0, lane_w, False, False, prov),
            LaneSpec(1, 0, LaneDirection.BACKWARD.value, ("through",), 60.0, lane_w, False, False, prov),
        ),
        speed_limit_kph=60.0,
        overtaking_zones=(),
        marking_zones=(),
        in_settlement=in_settlement,
        settlement_name="Иваново" if in_settlement else "",
        settlement_kind="city" if in_settlement else "",
        road_ref="",
        street_name="Шереметевский пр.",
        priority_rank=50,
    )


def _extract_lod_verts_by_material(dae_path: Path, cx: float, cy: float, geom_idx: int = 0) -> dict[str, list[tuple[float, float, float]]]:
    root = ET.fromstring(dae_path.read_text(encoding="utf-8"))
    geoms = root.findall(f".//{COLLADA_NS}geometry")
    geom = geoms[geom_idx]
    pos_el = geom.find(f".//{COLLADA_NS}float_array")
    assert pos_el is not None and pos_el.text
    vals = [float(v) for v in pos_el.text.split()]
    verts = [(cx + vals[i], cy + vals[i + 1], vals[i + 2]) for i in range(0, len(vals), 3)]

    by_mat: dict[str, list[tuple[float, float, float]]] = {}
    for tri in geom.findall(f".//{COLLADA_NS}triangles"):
        mat = tri.attrib.get("material", "colmesh")
        p_el = tri.find(f"{COLLADA_NS}p")
        if p_el is None or not p_el.text:
            continue
        idxs = [int(x) for x in p_el.text.split()]
        # Determine stride from number of <input> elements
        n_inputs = len(tri.findall(f"{COLLADA_NS}input"))
        pts = by_mat.setdefault(mat, [])
        for k in range(0, len(idxs), n_inputs):
            pts.append(verts[idxs[k]])
    return by_mat


class TestSidewalkContinuityFilletsAndRamps:
    def test_t_junction_outer_sidewalk_continuous_across_junction_box(self, tmp_path: Path) -> None:
        """Golden Sector gs_sidewalk.jpg root cause: south outer sidewalk must NOT get a 16 m junction gap."""
        res_idx = SpatialReservationIndex(cell_size_m=16.0)
        seg_w = _make_seg("seg_w", 101, [(0.0, 0.0), (120.0, 0.0)], role=RoadRole.ARTERIAL.value, highway="primary", width_m=8.0)
        seg_e = _make_seg("seg_e", 102, [(120.0, 0.0), (240.0, 0.0)], role=RoadRole.ARTERIAL.value, highway="primary", width_m=8.0)
        # Side street joins ONLY from the north (y >= 0) -> south outer side (y = -4) is continuous!
        seg_n = _make_seg("seg_n", 103, [(120.0, 0.0), (120.0, 80.0)], role=RoadRole.URBAN_STREET.value, highway="residential", width_m=6.0)
        for s in (seg_w, seg_e, seg_n):
            res_idx.reserve_polyline(f"r_{s.segment_id}", ReservationKind.CARRIAGEWAY.value, s.points_xy, s.half_width_m, owner_id=s.segment_id)

        cw_edges = (
            CarriagewayEdgeIR("seg_w", "left", np.array([[0.0, 4.0], [120.0, 4.0]]), 0.2, True, False, True, "raised"),
            CarriagewayEdgeIR("seg_w", "right", np.array([[0.0, -4.0], [120.0, -4.0]]), 0.2, True, False, True, "raised"),
            CarriagewayEdgeIR("seg_e", "left", np.array([[120.0, 4.0], [240.0, 4.0]]), 0.2, True, False, True, "raised"),
            CarriagewayEdgeIR("seg_e", "right", np.array([[120.0, -4.0], [240.0, -4.0]]), 0.2, True, False, True, "raised"),
            CarriagewayEdgeIR("seg_n", "left", np.array([[117.0, 0.0], [117.0, 80.0]]), 0.2, True, False, True, "raised"),
            CarriagewayEdgeIR("seg_n", "right", np.array([[123.0, 0.0], [123.0, 80.0]]), 0.2, True, False, True, "raised"),
        )
        # Oversized junction box spanning y = -6..+8, x = 112..128
        j_poly = ((112.0, -6.0), (128.0, -6.0), (128.0, 8.0), (112.0, 8.0))
        urban = UrbanExportIR(
            carriageway_edges=cw_edges,
            crosswalk_polys=(),
            junction_polys=(j_poly,),
            island_polys=(),
            sidewalk_corridors=(),
            driveway_anchors=(),
            bus_bay_anchors=(),
            reservation_index=res_idx,
        )
        net = RoadNetworkIR(
            segments=(seg_w, seg_e, seg_n),
            junctions=(),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=urban,
        )
        objects, stats = export_urban_dressing(
            net,
            terrain_sampler=lambda _x, _y: 100.0,
            level_id="tjunc",
            level_dir=tmp_path,
            generate_textures=False,
        )
        # South outer sidewalk across x=114..126 at y=-5.1 must be covered continuously by hardscape_concrete_polys
        south_sw = [p for p in stats.hardscape_concrete_polys if p.intersects(Point(120.0, -5.0))]
        assert south_sw, "South outer sidewalk must remain continuous across T-junction box"
        for probe_x in (114.0, 118.0, 120.0, 122.0, 126.0):
            assert any(p.covers(Point(probe_x, -5.0)) for p in stats.hardscape_concrete_polys), f"Gap at x={probe_x}"

        # North side must NOT cross seg_n carriageway [117..123] x [4..80] (chunk 0_0)
        c_north = next(o for o in objects if o["name"] == "urban_chunk_0_0")
        dae_n = tmp_path / c_north["shapeName"].removeprefix("/levels/tjunc/")
        by_mat_n = _extract_lod_verts_by_material(dae_n, c_north["position"][0], c_north["position"][1], 0)
        sw_pts_n = by_mat_n["urb_sidewalk_paving"]
        assert not any(117.3 <= wx <= 122.7 and 4.3 <= wy <= 10.0 for wx, wy, _ in sw_pts_n)

        # Curbs still taper near the junction on south edge (chunk 0_-1; ramp_trigger_geoms keeps junction_geoms)
        c_south = next(o for o in objects if o["name"] == "urban_chunk_0_-1")
        dae_s = tmp_path / c_south["shapeName"].removeprefix("/levels/tjunc/")
        by_mat_s = _extract_lod_verts_by_material(dae_s, c_south["position"][0], c_south["position"][1], 0)
        curb_pts = by_mat_s["urb_curb_concrete"]
        tapered_curb = [p for p in curb_pts if 119.5 <= p[0] <= 120.5 and p[1] <= -3.9 and 100.01 <= p[2] <= 100.04]
        assert tapered_curb

    def test_corner_fillet_and_tapered_end_ramp_with_tactile_strip(self, tmp_path: Path) -> None:
        """Sidewalk ends 1.0..18.0 m apart around a corner get smooth fillet; dead ends taper to ground_z + 0.015."""
        res_idx = SpatialReservationIndex(cell_size_m=16.0)
        seg_x = _make_seg("seg_x", 201, [(0.0, 0.0), (80.0, 0.0)], role=RoadRole.ARTERIAL.value, highway="primary", width_m=8.0)
        seg_y = _make_seg("seg_y", 202, [(80.0, 0.0), (80.0, 70.0)], role=RoadRole.ARTERIAL.value, highway="primary", width_m=8.0)
        for s in (seg_x, seg_y):
            res_idx.reserve_polyline(f"r_{s.segment_id}", ReservationKind.CARRIAGEWAY.value, s.points_xy, s.half_width_m, owner_id=s.segment_id)

        # Offset edges slightly so seg_x north sidewalk ends at (70, 4) and seg_y west sidewalk starts at (76, 10) -> ~8.5 m corner gap!
        cw_edges = (
            CarriagewayEdgeIR("seg_x", "left", np.array([[0.0, 4.0], [70.0, 4.0]]), 0.2, True, False, True, "raised"),
            CarriagewayEdgeIR("seg_y", "left", np.array([[76.0, 10.0], [76.0, 70.0]]), 0.2, True, False, True, "raised"),
        )
        # Crosswalk near x=0..4 start of seg_x so the unconnected start gets a 0.5 m tactile warning strip
        cw_poly = ((0.5, -4.5), (4.0, -4.5), (4.0, 4.5), (0.5, 4.5))
        urban = UrbanExportIR(
            carriageway_edges=cw_edges,
            crosswalk_polys=(cw_poly,),
            junction_polys=(),
            island_polys=(),
            sidewalk_corridors=(),
            driveway_anchors=(),
            bus_bay_anchors=(),
            reservation_index=res_idx,
        )
        net = RoadNetworkIR(
            segments=(seg_x, seg_y),
            junctions=(),
            crosswalks=(
                PedestrianCrossingIR(
                    "cw_start", None, "seg_x", 2.0, (2.25, 0.0), (0.0, 1.0), 4.0,
                    "uncontrolled", True, False, "1.14.1", ("5.19.1",), cw_poly,
                    RuleProvenance("test", ConfidenceLevel.EXPLICIT, "cw"),
                ),
            ),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=urban,
        )
        objects, stats = export_urban_dressing(
            net,
            terrain_sampler=lambda _x, _y: 50.0,
            level_id="fillet_ramp",
            level_dir=tmp_path,
            generate_textures=False,
        )
        assert stats.corner_fillets >= 1

        dae = tmp_path / objects[0]["shapeName"].removeprefix("/levels/fillet_ramp/")
        by_mat = _extract_lod_verts_by_material(dae, objects[0]["position"][0], objects[0]["position"][1], 0)

        # Unconnected start at x=0 tapers smoothly down to ground_z + 0.015 = 50.015 m
        sw_pts = by_mat["urb_sidewalk_paving"]
        start_ramp_pts = [p for p in sw_pts if -0.2 <= p[0] <= 0.2 and 4.0 <= p[1] <= 6.5 and 50.005 <= p[2] <= 50.025]
        assert start_ramp_pts, "Unconnected sidewalk end must slope down to ground_z + 0.015 m"

        # Unconnected end at seg_y (y=70) also tapers down to 50.015 m
        end_ramp_pts = [p for p in sw_pts if 73.0 <= p[0] <= 76.2 and 69.8 <= p[1] <= 70.2 and 50.005 <= p[2] <= 50.025]
        assert end_ramp_pts, "Unconnected far sidewalk end must slope down to ground_z + 0.015 m"

        # Tactile pad emitted near the crosswalk-adjacent unconnected start
        assert "urb_tactile_pad" in by_mat
        tac_pts = by_mat["urb_tactile_pad"]
        assert any(0.0 <= p[0] <= 1.2 and 4.0 <= p[1] <= 6.5 for p in tac_pts)


class TestCourtyardsBusSheltersAzsAndHardscapeContract:
    def test_apartment_courtyard_drive_parking_pocket_and_multi_walkways(self, tmp_path: Path) -> None:
        res_idx = SpatialReservationIndex(cell_size_m=16.0)
        seg = _make_seg("seg_main", 301, [(0.0, 0.0), (140.0, 0.0)], role=RoadRole.ARTERIAL.value, highway="primary", width_m=8.0)
        res_idx.reserve_polyline("r_main", ReservationKind.CARRIAGEWAY.value, seg.points_xy, seg.half_width_m, owner_id="seg_main")
        cw_edges = (
            CarriagewayEdgeIR("seg_main", "left", np.array([[0.0, 4.0], [140.0, 4.0]]), 0.2, True, False, True, "raised"),
            CarriagewayEdgeIR("seg_main", "right", np.array([[0.0, -4.0], [140.0, -4.0]]), 0.2, True, False, True, "raised"),
        )
        urban = UrbanExportIR(
            carriageway_edges=cw_edges,
            crosswalk_polys=(),
            junction_polys=(),
            island_polys=(),
            sidewalk_corridors=(),
            driveway_anchors=(),
            bus_bay_anchors=(),
            reservation_index=res_idx,
        )
        net = RoadNetworkIR(
            segments=(seg,),
            junctions=(),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(
                SettlementZoneIR("s1", 1, "Иваново", "city", ((-10, -60), (150, -60), (150, 80), (-10, 80)), (-10, -60, 150, 80), 60.0, True, RuleProvenance("test", ConfidenceLevel.EXPLICIT, "city")),
            ),
            rules=(),
            turn_restrictions=(),
            urban=urban,
        )
        # Apartment with 3 entrances + detached house within 35 m of sidewalk
        apt = BuildingFootprint(
            4001,
            _rect_ring(36.0, 12.0, 30.0, 14.0),
            "apartments",
            15.0,
            5.0,
            "Дом 5",
            432.0,
            "levels",
            entrances=((34.0, 14.0, "main"), (48.0, 14.0, "staircase"), (62.0, 14.0, "staircase")),
        )
        house = BuildingFootprint(4002, _rect_ring(10.0, 8.0, 95.0, -24.0), "house", 3.6, 1.0, "", 80.0, "default")

        objects, stats = export_urban_dressing(
            net,
            buildings=[apt, house],
            terrain_sampler=lambda _x, _y: 100.0,
            level_id="yard_lvl",
            level_dir=tmp_path,
            generate_textures=False,
        )
        assert stats.courtyard_aprons >= 1
        assert stats.courtyard_drives >= 1
        assert stats.parking_bays >= 1
        assert stats.entry_walkways >= 4  # 3 apartment entrances + 1 house walkway
        assert stats.benches >= 1
        assert stats.trash_bins >= 1
        assert stats.yard_bollards >= 2

        # Shared hardscape contract checks
        assert isinstance(stats, UrbanDressingStats)
        assert len(stats.hardscape_concrete_polys) >= 4
        assert len(stats.hardscape_asphalt_polys) >= 3  # courtyard apron + courtyard drive + 5x10 parking bay
        assert all(isinstance(p, Polygon) and p.is_valid and p.area >= 0.25 for p in stats.hardscape_concrete_polys)
        assert all(isinstance(p, Polygon) and p.is_valid and p.area >= 0.25 for p in stats.hardscape_asphalt_polys)

        # Parking pocket ~ 5.0 x 10.0 = 50 m^2 in hardscape_asphalt_polys
        assert any(48.0 <= p.area <= 52.0 for p in stats.hardscape_asphalt_polys)

        # Kept OUT of as_dict() JSON output
        summary = stats.as_dict()
        assert "hardscape_concrete_polys" not in summary
        assert "hardscape_asphalt_polys" not in summary
        assert len(objects) == stats.chunks

    def test_bus_stop_extended_connector_and_shelter_colmesh_on_columns_only(self, tmp_path: Path) -> None:
        res_idx = SpatialReservationIndex(cell_size_m=16.0)
        seg = _make_seg("seg_b", 401, [(0.0, 0.0), (140.0, 0.0)], role=RoadRole.ARTERIAL.value, highway="primary", width_m=8.0)
        res_idx.reserve_polyline("r_b", ReservationKind.CARRIAGEWAY.value, seg.points_xy, seg.half_width_m, owner_id="seg_b")
        # Setback sidewalk 18 m away from bus pad (tests <= 22 m connector search)
        sw_setback = SidewalkCorridorIR("sw_sb", "seg_b", "right", np.array([[40.0, -24.5], [100.0, -24.5]]), 2.0, 20.5)
        cw_poly = ((92.0, -4.5), (96.0, -4.5), (96.0, 4.5), (92.0, 4.5))
        bus_stop = BusStopIR(
            "bus_t1", None, "seg_b", 60.0, (60.0, -5.8), "right", (1.0, 0.0), "8 Марта",
            True, True, "5.16", "1.17.1", RuleProvenance("test", ConfidenceLevel.EXPLICIT, "bus"),
        )
        urban = UrbanExportIR(
            carriageway_edges=(),
            crosswalk_polys=(cw_poly,),
            junction_polys=(),
            island_polys=(),
            sidewalk_corridors=(sw_setback,),
            driveway_anchors=(),
            bus_bay_anchors=(BusBayAnchorIR("bay_t1", "bus_t1", "seg_b", (60.0, -5.8), (1.0, 0.0), "right", 12.0, 3.0),),
            reservation_index=res_idx,
        )
        net = RoadNetworkIR(
            segments=(seg,),
            junctions=(),
            crosswalks=(
                PedestrianCrossingIR("cw_b", None, "seg_b", 94.0, (94.0, 0.0), (0.0, 1.0), 4.0, "uncontrolled", True, False, "1.14.1", ("5.19.1",), cw_poly, RuleProvenance("test", ConfidenceLevel.EXPLICIT, "cw")),
            ),
            bus_stops=(bus_stop,),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=urban,
        )
        objects, stats = export_urban_dressing(
            net,
            terrain_sampler=lambda _x, _y: 80.0,
            level_id="bus_lvl",
            level_dir=tmp_path,
            generate_textures=False,
        )
        assert stats.bus_stop_pads == 1
        assert stats.bus_shelters == 1
        assert stats.bus_connectors >= 1
        assert stats.benches >= 1
        assert stats.trash_bins >= 1

        dae = tmp_path / objects[0]["shapeName"].removeprefix("/levels/bus_lvl/")
        cx, cy = objects[0]["position"][0], objects[0]["position"][1]
        lod0_mats = _extract_lod_verts_by_material(dae, cx, cy, 0)
        col_mats = _extract_lod_verts_by_material(dae, cx, cy, 2)

        # Canopy roof in LOD0 reaches ~ gz + 2.50 m
        assert any(82.30 <= p[2] <= 82.65 for p in lod0_mats["urb_ped_guardrail"])
        # Colmesh-1 is ONLY on the 4 steel columns (no colmesh roof slab spanning > 1 m^2)
        col_pts = col_mats["colmesh"]
        # Columns reach z = gz + 0.145 + 2.24 ~ 82.385, NOT canopy top 82.50, and stay inside column footprints
        assert col_pts
        assert max(p[2] for p in col_pts) <= 82.42
        # Check no colmesh vertex at the rear center (between columns, where glass panel sits)
        assert not any(59.0 <= p[0] <= 61.0 and p[2] > 80.5 for p in col_pts)

    def test_azs_dual_driveways_curb_cuts_kiosk_and_skip_near_osm_building(self, tmp_path: Path) -> None:
        proj = make_projection(BBOX, origin_lon=41.0, origin_lat=56.95)
        res_idx = SpatialReservationIndex(cell_size_m=16.0)
        seg = _make_seg("seg_azs", 501, [(0.0, 0.0), (160.0, 0.0)], role=RoadRole.ARTERIAL.value, highway="primary", width_m=8.0)
        res_idx.reserve_polyline("r_azs", ReservationKind.CARRIAGEWAY.value, seg.points_xy, seg.half_width_m, owner_id="seg_azs")
        cw_edges = (
            CarriagewayEdgeIR("seg_azs", "left", np.array([[0.0, 4.0], [160.0, 4.0]]), 0.2, True, False, True, "raised"),
            CarriagewayEdgeIR("seg_azs", "right", np.array([[0.0, -4.0], [160.0, -4.0]]), 0.2, True, False, True, "raised"),
        )
        urban = UrbanExportIR(
            carriageway_edges=cw_edges,
            crosswalk_polys=(),
            junction_polys=(),
            island_polys=(),
            sidewalk_corridors=(),
            driveway_anchors=(),
            bus_bay_anchors=(),
            reservation_index=res_idx,
        )
        net = RoadNetworkIR(
            segments=(seg,),
            junctions=(),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=urban,
        )
        # Station 1 at (40, 14) -> clear of buildings, gets operator kiosk + totem + dual driveways + curb cuts
        # Station 2 at (120, 14) -> existing OSM building at (120, 22) within 12 m -> kiosk skipped!
        w1 = [(33.0, 9.0), (47.0, 9.0), (47.0, 19.0), (33.0, 19.0), (33.0, 9.0)]
        w2 = [(113.0, 9.0), (127.0, 9.0), (127.0, 19.0), (113.0, 19.0), (113.0, 9.0)]
        nodes: dict[int, tuple[float, float]] = {}
        ways: list[OsmWay] = []
        nid = 1
        for wid, pts in ((7001, w1), (7002, w2)):
            refs = []
            for x, y in pts:
                nodes[nid] = proj.world_to_geo(x, y)
                refs.append(nid)
                nid += 1
            ways.append(OsmWay(id=wid, nodes=tuple(refs), tags={"amenity": "fuel"}))
        osm = OsmData(nodes=nodes, node_tags={}, ways=ways, relations=[], source="test")
        existing_shop = BuildingFootprint(8001, _rect_ring(8.0, 5.0, 116.0, 21.0), "commercial", 4.0, 1.0, "Оператор", 40.0, "default")

        objects, stats = export_urban_dressing(
            net,
            buildings=[existing_shop],
            terrain_sampler=lambda _x, _y: 100.0,
            level_id="azs_full",
            level_dir=tmp_path,
            generate_textures=False,
            osm_data=osm,
            projection=proj,
        )
        assert stats.fuel_stations == 2

        c_azs = next(o for o in objects if o["name"] == "urban_chunk_0_0")
        dae = tmp_path / c_azs["shapeName"].removeprefix("/levels/azs_full/")
        cx, cy = c_azs["position"][0], c_azs["position"][1]
        lod0_mats = _extract_lod_verts_by_material(dae, cx, cy, 0)

        # Dual splayed driveways reach road edge y ~ 4.15 near x = 40 - 7 = 33 and x = 40 + 7 = 47
        asph_pts = lod0_mats["urb_courtyard_asphalt"]
        assert any(30.5 <= p[0] <= 35.5 and 4.0 <= p[1] <= 6.0 for p in asph_pts)
        assert any(44.5 <= p[0] <= 49.5 and 4.0 <= p[1] <= 6.0 for p in asph_pts)

        # Matching curb-cuts tapered street curb down to ground_z + 0.02 near both driveways
        curb_pts = lod0_mats["urb_curb_concrete"]
        assert any(28.0 <= p[0] <= 36.0 and 3.8 <= p[1] <= 4.5 and 100.01 <= p[2] <= 100.04 for p in curb_pts)
        assert any(43.0 <= p[0] <= 51.0 and 3.8 <= p[1] <= 4.5 and 100.01 <= p[2] <= 100.04 for p in curb_pts)

        # Kiosk emitted at station 1 (x ~ 40, y ~ 22.4, height 3.2 m -> z ~ 103.2)
        assert any(36.0 <= p[0] <= 44.0 and 20.0 <= p[1] <= 25.0 and 103.0 <= p[2] <= 103.3 for p in curb_pts)
        # Kiosk SKIPPED at station 2 (x ~ 120, y ~ 22.4) because existing_shop is within 12 m
        assert not any(116.5 <= p[0] <= 123.5 and 20.0 <= p[1] <= 25.0 and 102.5 <= p[2] <= 103.5 for p in curb_pts)

        # Totem pylon near entry reaches ~4.6 m (z ~ 104.6)
        steel_pts = lod0_mats["urb_ped_guardrail"]
        assert any(25.0 <= p[0] <= 45.0 and 104.4 <= p[2] <= 104.7 for p in steel_pts)

    def test_azs_with_combined_osm_building_and_fuel_tag_is_not_self_clipped(self, tmp_path: Path) -> None:
        proj = make_projection(BBOX, origin_lon=41.0, origin_lat=56.95)
        res_idx = SpatialReservationIndex(cell_size_m=16.0)
        seg = _make_seg("way_road", 502, [(0.0, 0.0), (80.0, 0.0)], role=RoadRole.ARTERIAL.value, highway="primary", width_m=8.0)
        urban = UrbanExportIR(
            carriageway_edges=(),
            crosswalk_polys=(),
            junction_polys=(),
            island_polys=(),
            sidewalk_corridors=(),
            driveway_anchors=(),
            bus_bay_anchors=(),
            reservation_index=res_idx,
        )
        net = RoadNetworkIR(
            segments=(seg,),
            junctions=(),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=urban,
        )
        w1 = [(33.0, 9.0), (47.0, 9.0), (47.0, 19.0), (33.0, 19.0), (33.0, 9.0)]
        nodes = {i + 1: proj.world_to_geo(x, y) for i, (x, y) in enumerate(w1)}
        osm = OsmData(
            nodes=nodes,
            node_tags={},
            ways=[OsmWay(id=1212131235, nodes=tuple(range(1, 6)), tags={"amenity": "fuel", "building": "yes", "shop": "yes"})],
            relations=[],
            source="test",
        )
        bldg_same_id = BuildingFootprint(1212131235, np.asarray(w1[:-1], dtype=np.float64), "yes", 6.5, 2.0, "Опти", 140.0, "default")
        objects, stats = export_urban_dressing(
            net,
            buildings=[bldg_same_id],
            terrain_sampler=lambda _x, _y: 100.0,
            level_id="azs_bld",
            level_dir=tmp_path,
            generate_textures=False,
            osm_data=osm,
            projection=proj,
        )
        assert stats.fuel_stations == 1
        c_azs = next(o for o in objects if o["name"] == "urban_chunk_0_0")
        dae = tmp_path / c_azs["shapeName"].removeprefix("/levels/azs_bld/")
        cx, cy = c_azs["position"][0], c_azs["position"][1]
        lod0_mats = _extract_lod_verts_by_material(dae, cx, cy, 0)
        assert any(104.8 <= p[2] <= 105.2 for p in lod0_mats["urb_curb_concrete"])

