"""Tests for Russian GOST R 51256 / 52289 procedural road markings & materials."""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest

from ivanovo2beam.roads._raster import Image

from ivanovo2beam.beamng.level import SceneTree
from ivanovo2beam.osm.types import OsmData, OsmWay
from ivanovo2beam.roads.build import (
    MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M,
    MAX_BRIDGE_SEGMENT_LENGTH_M,
    MAX_SEGMENT_BBOX_SPAN_M,
    add_network_to_scene,
    build_carriageway_index,
    generate_lane_markings,
)
from ivanovo2beam.roads.markings import (
    CENTER_LINE_RENDER_PRIORITY,
    EDGE_LINE_RENDER_PRIORITY,
    LONGITUDINAL_MARKING_DECAL_BIAS,
    TRANSVERSE_MARKING_DECAL_BIAS,
    TRANSVERSE_MARKING_RENDER_PRIORITY,
    generate_bus_lane_decals,
    generate_crosswalk_decal,
    generate_island_decals,
    generate_junction_gost_markings,
    generate_lane_arrow_decals,
    generate_segment_gost_markings,
    generate_stop_line_decal,
    match_segment_irs_for_piece,
    resolve_arrow_material,
)
from ivanovo2beam.roads.materials import (
    build_road_materials_json,
    write_gost_marking_textures,
    write_road_materials,
)
from ivanovo2beam.roads.network import Road
from ivanovo2beam.roads.semantics import (
    ConfidenceLevel,
    IslandIR,
    JunctionApproachIR,
    JunctionIR,
    JunctionKind,
    LaneDirection,
    LaneSpec,
    MarkingZone,
    OvertakingZone,
    PedestrianCrossingIR,
    RoadNetworkIR,
    RoadRole,
    RoadSegmentIR,
    RuleProvenance,
    SpatialReservationIndex,
    StopLineIR,
    UrbanExportIR,
    build_road_network_ir,
)


def _prov(conf: ConfidenceLevel = ConfidenceLevel.INFERRED, reason: str = "test", raw: dict[str, str] | None = None) -> RuleProvenance:
    return RuleProvenance("gost_r_52289", conf, reason, 100, raw or {})


def _make_road(osm_id: int, points: np.ndarray, **overrides) -> Road:
    base = {
        "osm_id": osm_id,
        "highway": "primary",
        "points": points,
        "width_m": 7.5,
        "lanes": 2,
        "surface": "asphalt",
        "oneway": False,
        "bridge": False,
        "tunnel": False,
        "layer": 0,
        "name": "Р152",
        "maxspeed_kph": 90.0,
        "priority": 80,
        "drivable": True,
        "material_key": "Asphalt",
        "decal_material": "road_asphalt_2lane",
    }
    base.update(overrides)
    return Road(**base)


def _make_seg_ir(
    segment_id: str = "way100",
    osm_way_id: int = 100,
    pts_xy: np.ndarray | None = None,
    *,
    lanes_forward: int = 1,
    lanes_backward: int = 1,
    width_m: float = 7.5,
    oneway: bool = False,
    bridge: bool = False,
    paved: bool = True,
    drivable: bool = True,
    highway: str = "primary",
    role: str = RoadRole.HIGHWAY.value,
    speed_limit_kph: float = 90.0,
    markings_suppressed: bool = False,
    marking_zones: tuple[MarkingZone, ...] = (),
    lanes: tuple[LaneSpec, ...] | None = None,
) -> RoadSegmentIR:
    if pts_xy is None:
        pts_xy = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64)
    deltas = np.diff(pts_xy, axis=0)
    length_m = float(np.hypot(deltas[:, 0], deltas[:, 1]).sum())
    total_lanes = max(1, lanes_forward + lanes_backward)
    lw = width_m / float(total_lanes)
    if lanes is None:
        built: list[LaneSpec] = []
        for li in range(lanes_forward):
            built.append(
                LaneSpec(
                    index=li,
                    direction_index=li,
                    direction=LaneDirection.FORWARD.value,
                    turn_allowances=("left", "through", "right") if lanes_forward == 1 else ("through",),
                    speed_limit_kph=speed_limit_kph,
                    width_m=lw,
                    can_change_left=False,
                    can_change_right=False,
                    provenance=_prov(),
                )
            )
        for bi in range(lanes_backward):
            built.append(
                LaneSpec(
                    index=lanes_forward + bi,
                    direction_index=bi,
                    direction=LaneDirection.BACKWARD.value,
                    turn_allowances=("left", "through", "right") if lanes_backward == 1 else ("through",),
                    speed_limit_kph=speed_limit_kph,
                    width_m=lw,
                    can_change_left=False,
                    can_change_right=False,
                    provenance=_prov(),
                )
            )
        lanes = tuple(built)

    return RoadSegmentIR(
        segment_id=segment_id,
        osm_way_id=osm_way_id,
        start_node_id=1,
        end_node_id=2,
        node_ids=(1, 2),
        points_xy=pts_xy,
        points_z=np.full(pts_xy.shape[0], 10.0 if bridge else 0.0, dtype=np.float64),
        length_m=length_m,
        highway=highway,
        role=role,
        surface="asphalt" if paved else "gravel",
        paved=paved,
        drivable=drivable,
        bridge=bridge,
        tunnel=False,
        layer=1 if bridge else 0,
        oneway=oneway,
        roundabout=False,
        divided=(not oneway and total_lanes >= 4),
        width_m=width_m,
        lanes_forward=lanes_forward,
        lanes_backward=lanes_backward,
        lanes=lanes,
        speed_limit_kph=speed_limit_kph,
        overtaking_zones=(OvertakingZone(0.0, length_m, True, True, "1.5", "clear_sight"),),
        marking_zones=marking_zones,
        in_settlement=False,
        settlement_name="",
        settlement_kind="",
        road_ref="Р152",
        street_name="",
        priority_rank=80,
        markings_suppressed=markings_suppressed,
    )


class TestGostMaterialsAndTextures:
    def test_all_gost_materials_defined_with_unique_uuids_and_valid_paths(self) -> None:
        mats = build_road_materials_json("test_level")
        required = {
            "m_line_white",
            "m_line_white_discontinue",
            "m_line_white_double",
            "m_line_white_approach",
            "m_line_white_1_11",
            "m_line_white_1_11_forward",
            "m_line_white_1_11_backward",
            "m_marking_bus_A",
            "m_marking_stopline",
            "m_marking_yield_triangles",
            "m_marking_zebra_white",
            "m_marking_zebra_bicolour",
            "m_marking_island_hatch",
            "m_marking_arrow_straight",
            "m_marking_arrow_left",
            "m_marking_arrow_right",
            "m_marking_arrow_straight_left",
            "m_marking_arrow_straight_right",
        }
        assert required.issubset(mats.keys())
        pids = [m["persistentId"] for m in mats.values()]
        assert len(set(pids)) == len(pids)

        # Double solid 1.3 must be white, never yellow, and all marking materials matte (roughnessFactor >= 0.85)
        double_mat = mats["m_line_white_double"]
        assert double_mat["Stages"][0]["baseColorMap"].startswith("/levels/test_level/art/road/")
        assert double_mat["Stages"][0]["baseColorFactor"][0] > 0.85
        assert double_mat["Stages"][0]["baseColorFactor"][2] > 0.85
        for key in required:
            s0 = mats[key]["Stages"][0]
            assert s0.get("roughnessFactor", 0.0) >= 0.85, f"{key} missing matte roughnessFactor >= 0.85"
            assert s0.get("metallicFactor", 1.0) == 0.0, f"{key} should be non-metallic road paint"
            assert "roughnessMap" not in s0, f"{key} roughnessMap can pull roughness below 0.85"

    def test_write_road_materials_synthesizes_deterministic_gost_pngs(self, tmp_path) -> None:
        dir_a = tmp_path / "run_a"
        dir_b = tmp_path / "run_b"
        written = write_road_materials(dir_a, "test_level")
        assert written == [dir_a / "art" / "road" / "main.materials.json"]
        assert written[0].is_file()

        tex_paths_b = write_gost_marking_textures(dir_b)
        assert len(tex_paths_b) >= 30

        # Every /levels/test_level/... texture referenced in main.materials.json exists on disk
        mats = build_road_materials_json("test_level")
        prefix = "/levels/test_level/"
        for mat in mats.values():
            for stage in mat.get("Stages", []):
                for val in stage.values():
                    if isinstance(val, str) and val.startswith(prefix):
                        rel = val.removeprefix(prefix)
                        assert (dir_a / rel).is_file(), f"Missing synthesized texture {rel}"

        # Determinism check: identical PNG bytes across runs
        for pb in tex_paths_b:
            pa = dir_a / "art" / "road" / pb.name
            assert pa.read_bytes() == pb.read_bytes(), f"Non-deterministic texture: {pb.name}"

        # Pixel checks for key GOST patterns
        # 1.3 double line: two outer painted bands and transparent center gap
        dbl_o = np.asarray(Image.open(dir_a / "art" / "road" / "t_gost_1_3_double_o.png"))
        assert dbl_o[:, 20:36].mean() > 150
        assert dbl_o[:, 58:70].mean() < 5
        assert dbl_o[:, 90:108].mean() > 150

        # 1.11 forward vs backward orientation under live-verified non-mirrored BeamNG U-axis
        # (u=1 / PNG right = right-of-travel = forward lane side; u=0 / PNG left = left-of-travel = backward lane side)
        fwd_o = np.asarray(Image.open(dir_a / "art" / "road" / "t_gost_1_11_forward_o.png"))
        bwd_o = np.asarray(Image.open(dir_a / "art" / "road" / "t_gost_1_11_backward_o.png"))
        assert fwd_o[:, 96].min() > 150  # continuous solid on PNG right (world right / forward side)
        assert fwd_o[:, 30].min() < 10   # dashed gaps on PNG left (world left / backward side)
        assert bwd_o[:, 30].min() > 150  # continuous solid on PNG left (world left / backward side)
        assert bwd_o[:, 96].min() < 10   # dashed gaps on PNG right (world right / forward side)

        # 1.14 bicolour zebra contains yellow background band
        bi_b = np.asarray(Image.open(dir_a / "art" / "road" / "t_gost_1_14_zebra_bicolour_b.png"))
        yellow_mask = (bi_b[:, :, 0] > 180) & (bi_b[:, :, 1] > 130) & (bi_b[:, :, 2] < 80)
        assert yellow_mask.sum() > 200

        # 1.18 left vs right arrow asymmetry under live-verified non-mirrored BeamNG U-axis
        # (world left -> u=0 / PNG left; world right -> u=1 / PNG right)
        left_o = np.asarray(Image.open(dir_a / "art" / "road" / "t_gost_1_18_left_o.png"))
        right_o = np.asarray(Image.open(dir_a / "art" / "road" / "t_gost_1_18_right_o.png"))
        w = left_o.shape[1]
        assert left_o[:, : w // 2].sum() > left_o[:, w // 2 :].sum()
        assert right_o[:, w // 2 :].sum() > right_o[:, : w // 2].sum()


class TestLongitudinalGostMarkings:
    def test_all_longitudinal_codes_and_1_11_orientation(self) -> None:
        pts_3d = np.array([[0.0, 0.0, 0.0], [300.0, 0.0, 0.0]], dtype=np.float64)
        zones = (
            MarkingZone(0.0, 300.0, "1.2", "left_edge"),
            MarkingZone(0.0, 300.0, "1.2", "right_edge"),
            MarkingZone(0.0, 70.0, "1.5", "center", solid_side="none"),
            MarkingZone(70.0, 140.0, "1.6", "center", solid_side="none"),
            MarkingZone(140.0, 200.0, "1.1", "center", solid_side="both"),
            MarkingZone(200.0, 250.0, "1.11", "center", solid_side="forward"),
            MarkingZone(250.0, 300.0, "1.11", "center", solid_side="backward"),
        )
        seg_ir = _make_seg_ir(pts_xy=pts_3d[:, :2], speed_limit_kph=90.0, marking_zones=zones)
        objs = generate_segment_gost_markings(seg_ir, "test_level", pts_3d)
        mats = {o["material"] for o in objs}
        assert {
            "m_line_white",
            "m_line_white_discontinue",
            "m_line_white_approach",
            "m_line_white_1_11_forward",
            "m_line_white_1_11_backward",
        }.issubset(mats)

        # Verify 1.6 approach textureLength scales for >60 km/h (8.0 m) vs <=60 km/h (4.0 m)
        approach_hi = [o for o in objs if o["material"] == "m_line_white_approach"]
        assert len(approach_hi) == 1
        assert approach_hi[0]["textureLength"] == pytest.approx(8.0)

        seg_urban = _make_seg_ir(pts_xy=pts_3d[:, :2], speed_limit_kph=60.0, marking_zones=zones)
        objs_urban = generate_segment_gost_markings(seg_urban, "test_level", pts_3d)
        approach_lo = [o for o in objs_urban if o["material"] == "m_line_white_approach"]
        assert approach_lo[0]["textureLength"] == pytest.approx(4.0)

    def test_four_lane_twoway_uses_white_double_solid_1_3_and_lane_dividers(self) -> None:
        pts_3d = np.array([[0.0, 0.0, 0.0], [160.0, 0.0, 0.0]], dtype=np.float64)
        zones = (
            MarkingZone(0.0, 160.0, "1.2", "left_edge"),
            MarkingZone(0.0, 160.0, "1.2", "right_edge"),
            MarkingZone(0.0, 160.0, "1.3", "center", solid_side="both"),
            MarkingZone(0.0, 160.0, "1.5", "lane_divider", lane_boundary_index=0),
            MarkingZone(0.0, 160.0, "1.5", "lane_divider", lane_boundary_index=2),
        )
        seg_ir = _make_seg_ir(
            pts_xy=pts_3d[:, :2],
            lanes_forward=2,
            lanes_backward=2,
            width_m=14.0,
            marking_zones=zones,
        )
        objs = generate_segment_gost_markings(seg_ir, "test_level", pts_3d)
        center = [o for o in objs if o["material"] == "m_line_white_double"]
        assert len(center) == 1
        assert center[0]["nodes"][0][3] == pytest.approx(0.40)
        assert center[0]["nodes"][0][1] == pytest.approx(0.0)
        dividers = [o for o in objs if o["material"] == "m_line_white_discontinue"]
        assert len(dividers) == 2
        ys = sorted(round(d["nodes"][0][1], 2) for d in dividers)
        assert ys == [-3.5, 3.5]

    def test_gentle_curve_keeps_dashed_1_5_while_tight_curve_gets_1_6_and_1_1(self) -> None:
        # Gentle 400 m arc of R = 1600 m (~14 deg total turn) -> dashed 1.5, never blind solid!
        angles = np.linspace(0.0, 0.25, 25)
        gentle_xy = np.column_stack((1600.0 * np.sin(angles), 1600.0 * (1.0 - np.cos(angles))))
        osm = OsmData(
            nodes={i + 1: (float(gentle_xy[i, 0]) * 1e-5 + 41.0, float(gentle_xy[i, 1]) * 1e-5 + 57.0) for i in range(len(gentle_xy))},
            ways=[
                OsmWay(
                    id=501,
                    nodes=list(range(1, len(gentle_xy) + 1)),
                    tags={"highway": "primary", "lanes": "2", "maxspeed": "90", "surface": "asphalt"},
                )
            ],
            relations=[],
        )
        proj = SimpleNamespace(
            geo_to_world=lambda lon, lat: ((lon - 41.0) / 1e-5, (lat - 57.0) / 1e-5),
            geo_to_world_array=lambda lon, lat: ((np.asarray(lon) - 41.0) / 1e-5, (np.asarray(lat) - 57.0) / 1e-5),
        )
        ir = build_road_network_ir(osm, proj)
        seg = ir.segments[0]
        pts_3d = np.column_stack((seg.points_xy, np.zeros(seg.points_xy.shape[0])))
        objs = generate_segment_gost_markings(seg, "test_level", pts_3d)
        center_mats = {o["material"] for o in objs if "_mark_" in o["name"]}
        assert "m_line_white_discontinue" in center_mats
        assert "m_line_white" not in center_mats

    def test_bus_lane_1_23_1_emits_cyrillic_a_decals(self) -> None:
        pts_3d = np.array([[0.0, 0.0, 0.0], [120.0, 0.0, 0.0]], dtype=np.float64)
        lanes = (
            LaneSpec(0, 0, "forward", ("through",), 60.0, 3.5, False, True, _prov()),
            LaneSpec(1, 1, "forward", ("through", "right"), 60.0, 3.5, True, False, _prov(), is_bus_lane=True),
        )
        seg_ir = _make_seg_ir(
            pts_xy=pts_3d[:, :2],
            lanes_forward=2,
            lanes_backward=0,
            oneway=True,
            width_m=7.0,
            speed_limit_kph=60.0,
            lanes=lanes,
            marking_zones=(MarkingZone(0.0, 120.0, "1.23.1", "lane_symbol", lane_boundary_index=1),),
        )
        bus_objs = generate_bus_lane_decals(seg_ir, "test_level", points_3d=pts_3d)
        assert len(bus_objs) >= 2
        assert all(o["material"] == "m_marking_bus_A" for o in bus_objs)
        assert all(o["renderPriority"] == TRANSVERSE_MARKING_RENDER_PRIORITY for o in bus_objs)
        assert all(o["nodes"][0][1] == pytest.approx(-1.75) for o in bus_objs)


class TestSuppressionSplitsAndBridges:
    @pytest.mark.parametrize(
        ("highway", "surface", "width_m", "service", "suppressed"),
        [
            ("track", "gravel", 4.0, "", True),
            ("unclassified", "dirt", 6.0, "", True),
            ("service", "asphalt", 5.5, "driveway", True),
            ("living_street", "asphalt", 5.5, "", True),
            ("residential", "asphalt", 4.4, "", True),
        ],
    )
    def test_unpaved_courtyard_and_narrow_twoway_roads_get_zero_markings(
        self,
        highway: str,
        surface: str,
        width_m: float,
        service: str,
        suppressed: bool,
    ) -> None:
        pts_3d = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], dtype=np.float64)
        seg_ir = _make_seg_ir(
            pts_xy=pts_3d[:, :2],
            highway=highway,
            role=RoadRole.SERVICE_DRIVEWAY.value if service else RoadRole.UNPAVED.value,
            paved=(surface == "asphalt"),
            width_m=width_m,
            lanes_forward=1,
            lanes_backward=1,
            markings_suppressed=suppressed,
            marking_zones=(MarkingZone(0.0, 100.0, "1.5", "center"),),
        )
        assert generate_segment_gost_markings(seg_ir, "test_level", pts_3d, include_arrows=True) == []

    def test_oneway_narrow_split_ramp_like_way55544193_gets_inset_edges_and_gore_island(self) -> None:
        pts_3d = np.array([[0.0, 0.0, 0.0], [66.4, 0.0, 0.0]], dtype=np.float64)
        seg_ir = _make_seg_ir(
            segment_id="way55544193",
            osm_way_id=55544193,
            pts_xy=pts_3d[:, :2],
            lanes_forward=1,
            lanes_backward=0,
            width_m=4.25,
            oneway=True,
            highway="primary",
            role=RoadRole.RAMP.value,
            markings_suppressed=False,
            marking_zones=(
                MarkingZone(0.0, 66.4, "1.2", "left_edge"),
                MarkingZone(0.0, 66.4, "1.2", "right_edge"),
            ),
        )
        objs = generate_segment_gost_markings(seg_ir, "test_level", pts_3d)
        assert len(objs) == 2
        assert all(o["material"] == "m_line_white" for o in objs)
        assert all(o["renderPriority"] == EDGE_LINE_RENDER_PRIORITY for o in objs)
        # Edge offsets remain strictly inside +/- half_width (2.125 m)
        assert all(abs(o["nodes"][0][1]) < 2.125 for o in objs)

        # 1.16.2 splitter island at gore
        island = IslandIR(
            island_id="isl_55544193",
            polygon_xy=((0.0, 0.0), (10.0, 2.5), (10.0, -0.5)),
            kind="splitter",
            gost_code="1.16.2",
            provenance=_prov(),
        )
        isl_objs = generate_island_decals(island, "test_level")
        assert len(isl_objs) == 2
        assert {o["material"] for o in isl_objs} == {"m_marking_island_hatch", "m_line_white"}

    def test_bridge_markings_disable_improved_spline_cap_120m_and_avoid_z_fighting(self) -> None:
        pts_3d = np.column_stack((np.linspace(0.0, 260.0, 53), np.zeros(53), np.full(53, 15.5)))
        seg_ir = _make_seg_ir(
            pts_xy=pts_3d[:, :2],
            bridge=True,
            lanes_forward=1,
            lanes_backward=1,
            width_m=10.0,
            marking_zones=(
                MarkingZone(0.0, 260.0, "1.2", "left_edge"),
                MarkingZone(0.0, 260.0, "1.2", "right_edge"),
                MarkingZone(0.0, 260.0, "1.1", "center", solid_side="both"),
            ),
        )
        objs = generate_segment_gost_markings(seg_ir, "test_level", pts_3d)
        assert len(objs) >= 3  # centerline chunks (<=120 m each; outer edges omitted on bridges)
        for obj in objs:
            assert obj["overObjects"] is True
            assert obj["improvedSpline"] is False
            assert obj["breakAngle"] == pytest.approx(0.5)
            assert obj["decalBias"] == pytest.approx(LONGITUDINAL_MARKING_DECAL_BIAS)
            ns = obj["nodes"]
            assert len(ns) >= 3
            arc_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in itertools.pairwise(ns))
            assert arc_len <= MAX_BRIDGE_SEGMENT_LENGTH_M + 1.0
            for a, b in itertools.pairwise(ns):
                assert math.hypot(b[0] - a[0], b[1] - a[1]) >= 0.5

    def test_long_road_markings_respect_800m_bbox_span_and_crossing_cuts(self) -> None:
        pts_3d = np.array([[0.0, 0.0, 0.0], [1200.0, 0.0, 0.0]], dtype=np.float64)
        cross = _make_road(702, np.array([[600.0, -30.0], [600.0, 30.0]]), highway="secondary", width_m=8.0)
        main = _make_road(100, pts_3d[:, :2], highway="primary", width_m=8.0)
        idx = build_carriageway_index([main, cross])
        seg_ir = _make_seg_ir(
            pts_xy=pts_3d[:, :2],
            marking_zones=(MarkingZone(0.0, 1200.0, "1.5", "center"),),
        )
        objs = generate_segment_gost_markings(seg_ir, "test_level", pts_3d, carriageway_index=idx)
        assert len(objs) >= 2
        for obj in objs:
            coords = np.asarray(obj["nodes"], dtype=np.float64)[:, :3]
            spans = coords.max(axis=0) - coords.min(axis=0)
            assert float(spans.max()) <= MAX_SEGMENT_BBOX_SPAN_M + 1e-6
            assert not any(595.0 < n[0] < 605.0 for n in obj["nodes"])


class TestTransverseAndJunctionMarkings:
    def test_stop_line_1_12_and_yield_line_1_13_placement(self) -> None:
        seg_ir = _make_seg_ir(width_m=7.5)
        sl_stop = StopLineIR("sl_1", seg_ir.segment_id, (90.0, -1.8), (1.0, 0.0), 3.75, "1.12", 10.0, _prov())
        sl_yield = StopLineIR("sl_2", seg_ir.segment_id, (85.0, -1.8), (1.0, 0.0), 3.75, "1.13", 15.0, _prov())

        stop_obj = generate_stop_line_decal(sl_stop, seg_ir, "test_level")
        yield_obj = generate_stop_line_decal(sl_yield, seg_ir, "test_level")
        assert stop_obj is not None and yield_obj is not None
        assert stop_obj["material"] == "m_marking_stopline"
        assert stop_obj["nodes"][0][3] == pytest.approx(0.40)
        assert stop_obj["improvedSpline"] is False
        assert stop_obj["renderPriority"] == TRANSVERSE_MARKING_RENDER_PRIORITY
        assert stop_obj["decalBias"] == pytest.approx(TRANSVERSE_MARKING_DECAL_BIAS)

        assert yield_obj["material"] == "m_marking_yield_triangles"
        assert yield_obj["nodes"][0][3] == pytest.approx(0.50)
        assert yield_obj["improvedSpline"] is False
        assert yield_obj["decalBias"] == pytest.approx(TRANSVERSE_MARKING_DECAL_BIAS)

    def test_crosswalk_1_14_1_white_and_1_14_2_bicolour_selection(self) -> None:
        seg_urban = _make_seg_ir(width_m=8.0, role=RoadRole.URBAN_STREET.value, speed_limit_kph=60.0)
        cw_white = PedestrianCrossingIR(
            "cw_1",
            1,
            seg_urban.segment_id,
            50.0,
            (50.0, 0.0),
            (1.0, 0.0),
            4.0,
            "uncontrolled",
            True,
            False,
            "1.14.1",
            ("5.19.1", "5.19.2"),
            (),
            _prov(ConfidenceLevel.EXPLICIT, "zebra", {"crossing:markings": "zebra"}),
        )
        cw_bi = PedestrianCrossingIR(
            "cw_2",
            2,
            seg_urban.segment_id,
            70.0,
            (70.0, 0.0),
            (1.0, 0.0),
            4.0,
            "uncontrolled",
            True,
            False,
            "1.14.2",
            ("5.19.1", "5.19.2"),
            (),
            _prov(ConfidenceLevel.EXPLICIT, "zebra:bicolour", {"crossing:markings": "zebra:bicolour"}),
        )
        w_obj = generate_crosswalk_decal(cw_white, seg_urban, "test_level")
        b_obj = generate_crosswalk_decal(cw_bi, seg_urban, "test_level")
        assert w_obj is not None and b_obj is not None
        assert w_obj["material"] == "m_marking_zebra_white"
        assert w_obj["textureLength"] == pytest.approx(1.0)
        assert w_obj["nodes"][0][3] == pytest.approx(4.0)
        assert b_obj["material"] == "m_marking_zebra_bicolour"
        assert b_obj["textureLength"] == pytest.approx(2.0)
        assert b_obj["nodes"][0][3] == pytest.approx(6.0)

    def test_lane_turn_arrows_1_18_all_variants_and_travel_alignment(self) -> None:
        assert resolve_arrow_material(("through",)) == ("straight", "m_marking_arrow_straight")
        assert resolve_arrow_material(("left",)) == ("left", "m_marking_arrow_left")
        assert resolve_arrow_material(("right",)) == ("right", "m_marking_arrow_right")
        assert resolve_arrow_material(("through", "left")) == ("straight_left", "m_marking_arrow_straight_left")
        assert resolve_arrow_material(("through", "right")) == ("straight_right", "m_marking_arrow_straight_right")

        pts_xy = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64)
        exp_prov = _prov(ConfidenceLevel.EXPLICIT, "turn:lanes")
        lanes = (
            LaneSpec(0, 0, "forward", ("left",), 60.0, 3.5, False, True, exp_prov, turn_provenance=exp_prov),
            LaneSpec(1, 1, "forward", ("through",), 60.0, 3.5, True, True, exp_prov, turn_provenance=exp_prov),
            LaneSpec(2, 2, "forward", ("through", "right"), 60.0, 3.5, True, False, exp_prov, turn_provenance=exp_prov),
            LaneSpec(3, 0, "backward", ("through", "left"), 60.0, 3.5, False, True, exp_prov, turn_provenance=exp_prov),
            LaneSpec(4, 1, "backward", ("right",), 60.0, 3.5, True, False, exp_prov, turn_provenance=exp_prov),
        )
        seg_ir = _make_seg_ir(
            pts_xy=pts_xy,
            lanes_forward=3,
            lanes_backward=2,
            width_m=17.5,
            speed_limit_kph=60.0,
            lanes=lanes,
        )
        arrows = generate_lane_arrow_decals(seg_ir, "test_level", has_start_junction=True, has_end_junction=True)
        assert len(arrows) == 5
        by_key = {a["name"]: a for a in arrows}
        assert by_key["way100_arrow_l0"]["material"] == "m_marking_arrow_left"
        assert by_key["way100_arrow_l1"]["material"] == "m_marking_arrow_straight"
        assert by_key["way100_arrow_l2"]["material"] == "m_marking_arrow_straight_right"
        assert by_key["way100_arrow_l3"]["material"] == "m_marking_arrow_straight_left"
        assert by_key["way100_arrow_l4"]["material"] == "m_marking_arrow_right"

        # Forward arrows point +X (tail_x < tip_x) and sit on right half (y < 0);
        # backward arrows point -X (tail_x > tip_x) and sit on left half (y > 0)
        for idx in (0, 1, 2):
            ns = by_key[f"way100_arrow_l{idx}"]["nodes"]
            assert ns[-1][0] > ns[0][0]
            assert ns[0][0] >= 75.0
            assert ns[0][1] < 0.0 or idx == 0
        for idx in (3, 4):
            ns = by_key[f"way100_arrow_l{idx}"]["nodes"]
            assert ns[-1][0] < ns[0][0]
            assert ns[-1][0] <= 25.0
            assert ns[0][1] > 0.0

        # generate_lane_markings delegates cleanly when segment_ir is provided
        pts_3d = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], dtype=np.float64)
        road = _make_road(100, pts_xy, lanes=5, width_m=17.5, maxspeed_kph=60.0)
        seg_with_center = _make_seg_ir(
            pts_xy=pts_xy,
            lanes_forward=3,
            lanes_backward=2,
            width_m=17.5,
            speed_limit_kph=60.0,
            lanes=lanes,
            marking_zones=(MarkingZone(0.0, 100.0, "1.3", "center", solid_side="both"),),
        )
        delegated = generate_lane_markings(
            road,
            "test_level",
            pts_3d,
            segment_ir=seg_with_center,
            include_arrows=True,
            has_start_junction_approach=True,
            has_end_junction_approach=True,
        )
        assert any(o["material"] == "m_line_white_double" and o["renderPriority"] == CENTER_LINE_RENDER_PRIORITY for o in delegated)
        assert any(o["material"] == "m_marking_arrow_left" for o in delegated)

    def test_add_network_to_scene_consumes_road_network_ir_end_to_end(self) -> None:
        elev = np.zeros((10, 10), dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-50.0, origin_y=-50.0, cell_size_m=40.0)
        tree = SceneTree(level_id="test_level")

        main_pts = np.array([[0.0, 0.0], [160.0, 0.0]], dtype=np.float64)
        track_pts = np.array([[0.0, 60.0], [160.0, 60.0]], dtype=np.float64)
        r_main = _make_road(101, main_pts, highway="primary", lanes=4, width_m=14.0, maxspeed_kph=60.0)
        r_track = _make_road(
            102,
            track_pts,
            highway="track",
            lanes=1,
            width_m=4.0,
            surface="dirt",
            material_key="Dirt",
            decal_material="m_dirt_road",
        )

        exp_prov = _prov(ConfidenceLevel.EXPLICIT, "turn:lanes")
        seg_main = _make_seg_ir(
            segment_id="way101",
            osm_way_id=101,
            pts_xy=main_pts,
            lanes_forward=2,
            lanes_backward=2,
            width_m=14.0,
            speed_limit_kph=60.0,
            lanes=(
                LaneSpec(0, 0, "forward", ("left", "through"), 60.0, 3.5, False, True, exp_prov, turn_provenance=exp_prov),
                LaneSpec(1, 1, "forward", ("through", "right"), 60.0, 3.5, True, False, exp_prov, turn_provenance=exp_prov),
                LaneSpec(2, 0, "backward", ("through",), 60.0, 3.5, False, True, _prov()),
                LaneSpec(3, 1, "backward", ("through",), 60.0, 3.5, True, False, _prov()),
            ),
            marking_zones=(
                MarkingZone(0.0, 160.0, "1.2", "left_edge"),
                MarkingZone(0.0, 160.0, "1.2", "right_edge"),
                MarkingZone(0.0, 160.0, "1.3", "center", solid_side="both"),
                MarkingZone(0.0, 120.0, "1.5", "lane_divider", lane_boundary_index=0),
                MarkingZone(120.0, 160.0, "1.1", "lane_divider", lane_boundary_index=0),
            ),
        )
        seg_track = _make_seg_ir(
            segment_id="way102",
            osm_way_id=102,
            pts_xy=track_pts,
            lanes_forward=1,
            lanes_backward=0,
            width_m=4.0,
            paved=False,
            highway="track",
            role=RoadRole.UNPAVED.value,
            markings_suppressed=True,
        )
        junc = JunctionIR(
            junction_id="j_2",
            node_id=2,
            xy=(160.0, 0.0),
            z=0.0,
            kind=JunctionKind.T_JUNCTION.value,
            approaches=(
                JunctionApproachIR("way101", 101, True, 270.0, (-1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 2, 2, 14.0, 80, "signal"),
            ),
            maneuvers=(),
            turn_restrictions=(),
            conflict_pairs=(),
            stop_lines=(StopLineIR("sl_101", "way101", (145.0, -3.5), (1.0, 0.0), 7.0, "1.12", 15.0, _prov()),),
            crosswalks=("cw_101",),
            islands=(),
            signalized=True,
            signal_groups=(),
        )
        cw = PedestrianCrossingIR(
            "cw_101",
            99,
            "way101",
            150.0,
            (150.0, 0.0),
            (1.0, 0.0),
            4.0,
            "traffic_signals",
            True,
            True,
            "1.14.2",
            ("5.19.1", "5.19.2"),
            (),
            _prov(ConfidenceLevel.EXPLICIT, "signals"),
        )
        ir = RoadNetworkIR(
            segments=(seg_main, seg_track),
            junctions=(junc,),
            crosswalks=(cw,),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )

        add_network_to_scene(tree, [r_main, r_track], build, include_props=False, network_ir=ir)
        objs = tree.objects[("level_objects", "road_network")]
        mats = {o["material"] for o in objs}
        assert {
            "m_line_white_double",
            "m_line_white",
            "m_line_white_discontinue",
            "m_marking_stopline",
            "m_marking_zebra_bicolour",
            "m_marking_arrow_straight_left",
            "m_marking_arrow_straight_right",
        }.issubset(mats)

        # Zero markings on unpaved track way102
        assert not any(
            o["name"].startswith("way102_") and o["material"] != "m_dirt_road" for o in objs
        )
        # All persistentIds unique
        pids = [o["persistentId"] for o in objs]
        assert len(set(pids)) == len(pids)

        # Direct generate_junction_gost_markings filters out suppressed/unexported segments
        jm = generate_junction_gost_markings(ir, "test_level", exported_osm_ids={101})
        assert {o["material"] for o in jm} == {"m_marking_stopline", "m_marking_zebra_bicolour"}
        assert generate_junction_gost_markings(ir, "test_level", exported_osm_ids={102}) == []

    def test_bridge_markings_split_under_45m_cap(self):
        pts_xy = np.column_stack((np.linspace(0.0, 260.0, 27), np.zeros(27)))
        pts_3d = np.column_stack((pts_xy, np.full(27, 130.0)))
        road = _make_road(501, pts_xy, highway="primary", bridge=True, layer=1, lanes=4, width_m=13.84)
        seg_ir = _make_seg_ir(
            "way501",
            501,
            pts_xy,
            lanes_forward=2,
            lanes_backward=2,
            width_m=13.84,
            bridge=True,
            marking_zones=(
                MarkingZone(0.0, 260.0, "1.3", "center"),
                MarkingZone(0.0, 260.0, "1.2", "left_edge"),
                MarkingZone(0.0, 260.0, "1.2", "right_edge"),
            ),
        )

        gost_decal_objs = generate_segment_gost_markings(seg_ir, "test_level", points_3d=pts_3d)
        legacy_decal_objs = generate_lane_markings(road, "test_level", points_3d=pts_3d)
        assert gost_decal_objs and legacy_decal_objs
        for obj in [*gost_decal_objs, *legacy_decal_objs]:
            nodes = np.asarray(obj["nodes"], dtype=np.float64)[:, :2]
            diffs = np.diff(nodes, axis=0)
            arc_len = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
            assert arc_len <= MAX_BRIDGE_MARKING_SEGMENT_LENGTH_M + 1.0
            assert arc_len >= 4.0
            assert 3 <= len(nodes) <= 26

    def test_arrow_and_island_micro_nodes_sanitized_above_15cm(self) -> None:
        # Reproduce way101374586_0_s1_arrow_l1: dense OSM vertex 0.01 m inside arrow window
        pts_xy = np.array([[0.0, 0.0], [74.51, 0.0], [75.0, 0.0], [81.99, 0.0], [100.0, 0.0]], dtype=np.float64)
        exp_prov = _prov(ConfidenceLevel.EXPLICIT, "turn:lanes")
        lanes = (
            LaneSpec(0, 0, "forward", ("left",), 60.0, 3.5, False, True, exp_prov, turn_provenance=exp_prov),
            LaneSpec(1, 1, "forward", ("through",), 60.0, 3.5, True, False, exp_prov, turn_provenance=exp_prov),
        )
        seg_ir = _make_seg_ir(pts_xy=pts_xy, lanes_forward=2, lanes_backward=0, oneway=True, width_m=7.0, speed_limit_kph=60.0, lanes=lanes)
        arrows = generate_lane_arrow_decals(seg_ir, "test_level", has_end_junction=True)
        assert len(arrows) == 2
        for a in arrows:
            for p0, p1 in itertools.pairwise(a["nodes"]):
                assert math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 0.15 - 1e-6

        # Island polygon with near-duplicate 0.02 m vertex must sanitize cleanly
        island = IslandIR(
            island_id="isl_micro",
            polygon_xy=((0.0, 0.0), (0.02, 0.0), (10.0, 2.5), (10.0, -2.5)),
            kind="splitter",
            gost_code="1.16.2",
            provenance=_prov(),
        )
        isl_objs = generate_island_decals(island, "test_level")
        assert len(isl_objs) == 2
        for obj in isl_objs:
            for p0, p1 in itertools.pairwise(obj["nodes"]):
                assert math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 0.15 - 1e-6

    def test_island_on_ground_approach_of_bridge_junction_stays_over_objects_false(self) -> None:
        seg_bridge = _make_seg_ir(
            "way701",
            701,
            np.array([[100.0, 0.0], [180.0, 0.0]], dtype=np.float64),
            bridge=True,
            width_m=10.0,
        )
        seg_ground = _make_seg_ir(
            "way702",
            702,
            np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64),
            bridge=False,
            width_m=10.0,
        )
        ground_island = IslandIR(
            island_id="isl_ground",
            polygon_xy=((80.0, -1.0), (92.0, 1.5), (92.0, -2.5)),
            kind="splitter",
            gost_code="1.16.2",
            provenance=_prov(),
        )
        junc = JunctionIR(
            junction_id="j_mix",
            node_id=10,
            xy=(100.0, 0.0),
            z=0.0,
            kind=JunctionKind.ONEWAY_SPLIT_MERGE.value,
            approaches=(
                JunctionApproachIR("way701", 701, False, 90.0, (1.0, 0.0), RoadRole.HIGHWAY.value, "primary", 1, 1, 10.0, 80, "none"),
                JunctionApproachIR("way702", 702, True, 270.0, (-1.0, 0.0), RoadRole.HIGHWAY.value, "primary", 1, 1, 10.0, 80, "none"),
            ),
            maneuvers=(),
            turn_restrictions=(),
            conflict_pairs=(),
            stop_lines=(),
            crosswalks=(),
            islands=(ground_island,),
            signalized=False,
            signal_groups=(),
        )
        ir = RoadNetworkIR(
            segments=(seg_bridge, seg_ground),
            junctions=(junc,),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        jm = generate_junction_gost_markings(ir, "test_level", exported_osm_ids={701, 702})
        assert len(jm) == 2
        assert all(obj["overObjects"] is False for obj in jm)

    def test_urban_crossroads_trims_longitudinal_dashes_clear_of_conflict_zone(self) -> None:
        elev = np.zeros((10, 10), dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-50.0, origin_y=-50.0, cell_size_m=50.0)
        tree = SceneTree(level_id="test_level")

        ew_pts = np.array([[0.0, 100.0], [200.0, 100.0]], dtype=np.float64)
        ns_pts = np.array([[100.0, 0.0], [100.0, 200.0]], dtype=np.float64)
        r_ew = _make_road(801, ew_pts, highway="primary", lanes=4, width_m=14.0, maxspeed_kph=60.0)
        r_ns = _make_road(802, ns_pts, highway="secondary", lanes=2, width_m=10.0, maxspeed_kph=60.0)

        seg_ew_w = _make_seg_ir(
            "way801_s0",
            801,
            np.array([[0.0, 100.0], [100.0, 100.0]], dtype=np.float64),
            lanes_forward=2,
            lanes_backward=2,
            width_m=14.0,
            marking_zones=(MarkingZone(0.0, 100.0, "1.5", "lane_divider", lane_boundary_index=0),),
        )
        seg_ew_e = _make_seg_ir(
            "way801_s1",
            801,
            np.array([[100.0, 100.0], [200.0, 100.0]], dtype=np.float64),
            lanes_forward=2,
            lanes_backward=2,
            width_m=14.0,
            marking_zones=(MarkingZone(0.0, 100.0, "1.5", "lane_divider", lane_boundary_index=0),),
        )
        seg_ns_s = _make_seg_ir(
            "way802_s0",
            802,
            np.array([[100.0, 0.0], [100.0, 100.0]], dtype=np.float64),
            lanes_forward=1,
            lanes_backward=1,
            width_m=10.0,
            highway="secondary",
            marking_zones=(MarkingZone(0.0, 100.0, "1.5", "center"),),
        )
        seg_ns_n = _make_seg_ir(
            "way802_s1",
            802,
            np.array([[100.0, 100.0], [100.0, 200.0]], dtype=np.float64),
            lanes_forward=1,
            lanes_backward=1,
            width_m=10.0,
            highway="secondary",
            marking_zones=(MarkingZone(0.0, 100.0, "1.5", "center"),),
        )
        # Assign junction node ids at intersection (100, 100) -> node 999
        from dataclasses import replace as _dc_replace

        seg_ew_w = _dc_replace(seg_ew_w, end_node_id=999)
        seg_ew_e = _dc_replace(seg_ew_e, start_node_id=999)
        seg_ns_s = _dc_replace(seg_ns_s, end_node_id=999)
        seg_ns_n = _dc_replace(seg_ns_n, start_node_id=999)

        junc = JunctionIR(
            junction_id="j_cross",
            node_id=999,
            xy=(100.0, 100.0),
            z=0.0,
            kind=JunctionKind.FOUR_WAY.value,
            approaches=(
                JunctionApproachIR("way801_s0", 801, True, 270.0, (-1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 2, 2, 14.0, 80, "signal"),
                JunctionApproachIR("way801_s1", 801, False, 90.0, (1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 2, 2, 14.0, 80, "signal"),
                JunctionApproachIR("way802_s0", 802, True, 180.0, (0.0, -1.0), RoadRole.COLLECTOR.value, "secondary", 1, 1, 10.0, 60, "signal"),
                JunctionApproachIR("way802_s1", 802, False, 0.0, (0.0, 1.0), RoadRole.COLLECTOR.value, "secondary", 1, 1, 10.0, 60, "signal"),
            ),
            maneuvers=(),
            turn_restrictions=(),
            conflict_pairs=(),
            stop_lines=(),
            crosswalks=(),
            islands=(),
            signalized=True,
            signal_groups=(),
        )
        ir = RoadNetworkIR(
            segments=(seg_ew_w, seg_ew_e, seg_ns_s, seg_ns_n),
            junctions=(junc,),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        add_network_to_scene(tree, [r_ew, r_ns], build, include_props=False, network_ir=ir)
        objs = tree.objects[("level_objects", "road_network")]
        mark_objs = [o for o in objs if "_mark_" in o["name"] or "_line_" in o["name"]]
        assert mark_objs
        # Zero nodes or dashes inside the intersection box [95..105] x [95..105]
        for m in mark_objs:
            for n in m["nodes"]:
                assert math.hypot(n[0] - 100.0, n[1] - 100.0) >= 6.0 - 0.1


class TestRegressionArrowOrientationAndJunctionConsistency:
    def test_arrow_bus_and_yield_png_beamng_uv_orientation(self, tmp_path) -> None:
        write_gost_marking_textures(tmp_path)
        tex_dir = tmp_path / "art" / "road"

        # BeamNG DecalRoad maps nodes[0] -> bottom (y=h) and nodes[1] -> top (y=0).
        # 1.18 straight arrow: arrowhead must be in TOP half (y < h/2) and stem tail in BOTTOM half.
        straight_o = np.asarray(Image.open(tex_dir / "t_gost_1_18_straight_o.png"))
        sh, sw = straight_o.shape
        head_band_width = (straight_o[int(sh * 0.28)] > 100).sum()
        tail_band_width = (straight_o[int(sh * 0.78)] > 100).sum()
        assert head_band_width > tail_band_width * 2
        assert straight_o[int(sh * 0.12), sw // 2] > 150  # tip near top
        assert straight_o[int(sh * 0.85), sw // 2] > 150  # tail near bottom

        # 1.18 left/right & straight_left/straight_right under live-verified non-mirrored BeamNG U-axis:
        # world LEFT -> PNG left (x < w/3); world RIGHT -> PNG right (x > 2w/3)
        for stem, side_is_left in (
            ("t_gost_1_18_left_o.png", True),
            ("t_gost_1_18_right_o.png", False),
            ("t_gost_1_18_straight_left_o.png", True),
            ("t_gost_1_18_straight_right_o.png", False),
        ):
            arr = np.asarray(Image.open(tex_dir / stem))
            h, w = arr.shape
            top_half = arr[: h // 2, :]
            bot_half = arr[h // 2 :, :]
            # Turn branch extends laterally into outer third in top half, NOT in bottom stem half
            if side_is_left:
                assert top_half[:, : w // 3].sum() > bot_half[:, : w // 3].sum() + 5000
                assert top_half[:, : w // 3].sum() > top_half[:, (2 * w) // 3 :].sum()
            else:
                assert top_half[:, (2 * w) // 3 :].sum() > bot_half[:, (2 * w) // 3 :].sum() + 5000
                assert top_half[:, (2 * w) // 3 :].sum() > top_half[:, : w // 3].sum()

        # 1.23.1 Cyrillic 'А': upright (two separated feet at bottom, single narrow apex at top)
        bus_a = np.asarray(Image.open(tex_dir / "t_gost_1_23_1_bus_a_o.png"))
        bh, bw = bus_a.shape
        assert bus_a[int(bh * 0.16), bw // 2] > 150
        assert bus_a[int(bh * 0.84), int(bw * 0.26)] > 150
        assert bus_a[int(bh * 0.84), int(bw * 0.74)] > 150
        assert bus_a[int(bh * 0.84), bw // 2] < 10

        # 1.13 yield triangles under live-verified non-mirrored BeamNG U-axis:
        # bases at u=1 (x -> w, PNG right = junction side), tips at u=0 (x -> 0, PNG left = approaching driver)
        yld = np.asarray(Image.open(tex_dir / "t_gost_1_13_yield_o.png"))
        _yh, yw = yld.shape
        assert (yld[:, int(yw * 0.90)] > 100).sum() > (yld[:, int(yw * 0.12)] > 100).sum() * 3

    def test_oneway_negative_one_and_twoway_backward_lane_alignment_and_stopline(self) -> None:
        proj = SimpleNamespace(
            geo_to_world=lambda lon, lat: ((lon - 41.0) / 1e-5, (lat - 57.0) / 1e-5),
            geo_to_world_array=lambda lon, lat: ((np.asarray(lon) - 41.0) / 1e-5, (np.asarray(lat) - 57.0) / 1e-5),
        )
        # Way 1: oneway=-1 digitized East->West [(100,0)->(0,0)], so traffic flows West->East [(0,0)->(100,0)]
        # Way 2: two-way asymmetric (2 forward + 1 backward) approaching junction at (100, 0)
        # Cross street: North-South through (100, 0)
        def _ll(x: float, y: float) -> tuple[float, float]:
            return (41.0 + x * 1e-5, 57.0 + y * 1e-5)

        osm = OsmData(
            nodes={
                1: _ll(0.0, 0.0),
                2: _ll(100.0, 0.0),
                3: _ll(100.0, 100.0),
                4: _ll(100.0, -100.0),
                5: _ll(200.0, 0.0),
            },
            ways=[
                OsmWay(
                    id=901,
                    nodes=(2, 1),  # digitized against travel!
                    tags={
                        "highway": "primary",
                        "oneway": "-1",
                        "lanes:backward": "2",
                        "turn:lanes:backward": "left|through",
                        "surface": "asphalt",
                    },
                ),
                OsmWay(
                    id=902,
                    nodes=(2, 5),
                    tags={
                        "highway": "primary",
                        "lanes": "3",
                        "lanes:forward": "1",
                        "lanes:backward": "2",
                        "turn:lanes:backward": "left|right",
                        "surface": "asphalt",
                    },
                ),
                OsmWay(id=903, nodes=(4, 2, 3), tags={"highway": "secondary", "lanes": "2", "surface": "asphalt"}),
            ],
            relations=[],
            node_tags={2: {"highway": "traffic_signals"}},
        )
        ir = build_road_network_ir(osm, proj)

        # Verify oneway=-1 reversed node order and applied turn:lanes:backward
        s_oneway = ir.get_segment("way901")
        assert s_oneway is not None
        assert s_oneway.oneway is True
        assert s_oneway.lanes_forward == 2
        assert s_oneway.points_xy[0, 0] == pytest.approx(0.0, abs=0.1)
        assert s_oneway.points_xy[-1, 0] == pytest.approx(100.0, abs=0.1)
        assert s_oneway.lanes[0].turn_allowances == ("left",)
        assert s_oneway.lanes[1].turn_allowances == ("through",)

        arr_ow = generate_lane_arrow_decals(s_oneway, "lvl", has_start_junction=False, has_end_junction=True)
        assert len(arr_ow) == 2
        for a in arr_ow:
            # Travel is +X: nodes[0] (tail) < nodes[-1] (tip)
            assert a["nodes"][-1][0] > a["nodes"][0][0]
        # Left lane sits at y > 0, right lane sits at y < 0
        by_n = {a["name"]: a for a in arr_ow}
        assert by_n["way901_arrow_l0"]["nodes"][0][1] > 0.0
        assert by_n["way901_arrow_l1"]["nodes"][0][1] < 0.0

        # Verify two-way backward lanes on way902 point -X toward junction (100,0) and sit on y > center_offset
        s_twoway = ir.get_segment("way902")
        assert s_twoway is not None
        center_off_902 = s_twoway.half_width_m - s_twoway.lanes_backward * (s_twoway.width_m / 3.0)
        arr_tw = generate_lane_arrow_decals(s_twoway, "lvl", has_start_junction=True, has_end_junction=False)
        assert len(arr_tw) == 2
        for a in arr_tw:
            assert a["nodes"][-1][0] < a["nodes"][0][0]
            assert a["nodes"][0][1] > center_off_902

        # Verify stop lines on two-way road way902 are centered on the approaching backward half (y > 0),
        # NOT straddling the centerline at y = 0
        junc = ir.get_junction(2)
        assert junc is not None
        sl_902 = next(sl for sl in junc.stop_lines if sl.segment_id == "way902")
        assert sl_902.xy[1] > 1.0

    def test_t_junction_reconciles_inferred_arrows_and_avoids_crosswalks_and_islands(self) -> None:
        proj = SimpleNamespace(
            geo_to_world=lambda lon, lat: ((lon - 41.0) / 1e-5, (lat - 57.0) / 1e-5),
            geo_to_world_array=lambda lon, lat: ((np.asarray(lon) - 41.0) / 1e-5, (np.asarray(lat) - 57.0) / 1e-5),
        )

        def _ll(x: float, y: float) -> tuple[float, float]:
            return (41.0 + x * 1e-5, 57.0 + y * 1e-5)

        # 4-lane road (way910) dead-ending at a T-junction (node 20) into cross street (way911):
        # only left & right turns exist (NO straight exit!).
        osm = OsmData(
            nodes={
                10: _ll(0.0, 0.0),
                20: _ll(100.0, 0.0),
                30: _ll(100.0, 100.0),
                40: _ll(100.0, -100.0),
                50: _ll(85.0, 0.0),
            },
            ways=[
                OsmWay(id=910, nodes=(10, 20), tags={"highway": "primary", "lanes": "4", "surface": "asphalt"}),
                OsmWay(id=911, nodes=(40, 20, 30), tags={"highway": "primary", "lanes": "2", "surface": "asphalt"}),
            ],
            relations=[],
            node_tags={
                20: {"highway": "traffic_signals"},
                50: {"highway": "crossing", "crossing": "traffic_signals"},
            },
        )
        ir = build_road_network_ir(osm, proj)
        seg = ir.get_segment("way910")
        assert seg is not None
        # Inferred forward lanes at T-junction must NOT promise 'through' (straight)!
        assert seg.lanes[0].turn_allowances == ("left",)
        assert seg.lanes[1].turn_allowances == ("right",)

        # Stop line must sit upstream of the crosswalk at s=85 (dist_cw=15 -> offset >= 18.5)
        junc = ir.get_junction(20)
        assert junc is not None
        sl = next(s for s in junc.stop_lines if s.segment_id == "way910")
        assert sl.offset_from_junction_m >= 18.0

        # Arrows must be pushed upstream behind stop line & crosswalk, and suppressed if hitting an island
        cw_list = [cw for cw in ir.crosswalks if cw.segment_id == "way910"]
        arrows = generate_lane_arrow_decals(
            seg,
            "lvl",
            has_start_junction=False,
            has_end_junction=True,
            stop_lines=junc.stop_lines,
            crosswalks=cw_list,
        )
        assert len(arrows) == 2
        for a in arrows:
            # Tip x must be upstream (< 80.0 m) of both crosswalk (85 m) and stop line (~81.5 m)
            assert a["nodes"][-1][0] <= 80.0

        # If a channelizing island covers the arrow zone, arrow is suppressed instead of crossing island
        blocking_island = IslandIR(
            island_id="isl_block",
            polygon_xy=((70.0, -8.0), (82.0, -8.0), (82.0, 8.0), (70.0, 8.0)),
            kind="splitter",
            gost_code="1.16.2",
            provenance=_prov(),
        )
        arrows_with_isl = generate_lane_arrow_decals(
            seg,
            "lvl",
            has_start_junction=False,
            has_end_junction=True,
            stop_lines=junc.stop_lines,
            crosswalks=cw_list,
            islands=(blocking_island,),
        )
        assert arrows_with_isl == []

    def test_short_segment_suppresses_arrows_and_reversed_piece_aligns_forward(self) -> None:
        # Segments shorter than 25 m must never emit noisy turn arrows
        short_pts = np.array([[0.0, 0.0], [22.0, 0.0]], dtype=np.float64)
        exp_prov = _prov(ConfidenceLevel.EXPLICIT, "turn:lanes")
        lanes = (
            LaneSpec(0, 0, "forward", ("left",), 60.0, 3.5, False, True, exp_prov, turn_provenance=exp_prov),
            LaneSpec(1, 1, "forward", ("through", "right"), 60.0, 3.5, True, False, exp_prov, turn_provenance=exp_prov),
        )
        short_seg = _make_seg_ir(
            pts_xy=short_pts,
            lanes_forward=2,
            lanes_backward=0,
            oneway=True,
            width_m=7.0,
            speed_limit_kph=60.0,
            lanes=lanes,
        )
        assert generate_lane_arrow_decals(short_seg, "lvl", has_start_junction=True, has_end_junction=True) == []

        # Reversed obj_nodes passed into match_segment_irs_for_piece must normalize forward so arrows point +X
        long_pts = np.array([[0.0, 0.0], [80.0, 0.0]], dtype=np.float64)
        long_seg = _make_seg_ir(
            segment_id="way_ow_rev",
            osm_way_id=955,
            pts_xy=long_pts,
            lanes_forward=2,
            lanes_backward=0,
            oneway=True,
            width_m=7.0,
            speed_limit_kph=60.0,
            lanes=lanes,
            marking_zones=(MarkingZone(0.0, 80.0, "1.5", "lane_divider", lane_boundary_index=0),),
        )
        rev_obj_nodes = np.array([[80.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
        matched = match_segment_irs_for_piece(rev_obj_nodes, [long_seg])
        assert len(matched) == 1
        seg_m, pts_m, s_win = matched[0]
        assert pts_m[0, 0] == pytest.approx(0.0)
        assert pts_m[-1, 0] == pytest.approx(80.0)
        assert s_win == pytest.approx((0.0, 80.0))

        decals = generate_segment_gost_markings(
            seg_m,
            "lvl",
            pts_m,
            s_window_m=s_win,
            include_arrows=True,
            has_end_junction_approach=True,
        )
        arrow_objs = [d for d in decals if "_arrow_" in d["name"]]
        line_objs = [d for d in decals if "_mark_" in d["name"]]
        assert len(arrow_objs) == 2
        assert len(line_objs) >= 1
        for ao in arrow_objs:
            assert ao["nodes"][-1][0] > ao["nodes"][0][0]
            assert ao["decalBias"] == pytest.approx(TRANSVERSE_MARKING_DECAL_BIAS)
        for lo in line_objs:
            assert lo["decalBias"] == pytest.approx(LONGITUDINAL_MARKING_DECAL_BIAS)

    def test_bridge_marking_nodes_avoid_deck_cross_section_seams_like_way172509790(self) -> None:
        # Reproduce exact way172509790 geometry: 20.786 m straight 10-bay bridge clipped by 1.25 m each end.
        # Previously _simplify_bridge_decal_points inserted the exact 0.50 midpoint (2142.76845, 5119.19441),
        # landing 2 micrometers from bridge deck seam #5 and triggering BeamNG float32 65,536x overflow (9665.79 m).
        p0 = np.array([2152.99242, 5117.32683, 120.95358], dtype=np.float64)
        p1 = np.array([2132.54449, 5121.06198, 120.95106], dtype=np.float64)
        pts_3d = np.vstack((p0, 0.5 * (p0 + p1), p1))
        pts_xy = pts_3d[:, :2]
        seg_len = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        seg = _make_seg_ir(
            segment_id="way172509790",
            osm_way_id=172509790,
            pts_xy=pts_xy,
            bridge=True,
            width_m=7.84,
            marking_zones=(MarkingZone(0.0, seg_len, "1.1", "center"),),
        )
        objs = generate_segment_gost_markings(
            seg,
            "ivanovo_shuya_v2",
            pts_3d,
            start_clip_override_m=1.25,
            end_clip_override_m=1.25,
            include_edge_lines=False,
        )
        assert len(objs) == 1
        nodes = np.asarray([[n[0], n[1], n[2]] for n in objs[0]["nodes"]], dtype=np.float64)
        assert nodes.shape[0] >= 3
        assert objs[0]["overObjects"] is True
        assert objs[0]["improvedSpline"] is False

        # Verify deck cross-section seams (bridges.py DECK_STEP_M = 2.0 -> 10 equal bays) are cleared by >= 0.25 m
        n_bays = max(1, round(seg_len / 2.0))
        seams = np.linspace(0.0, seg_len, n_bays + 1)
        u_dir = (p1[:2] - p0[:2]) / seg_len
        for k in range(nodes.shape[0]):
            s_node = float(np.dot(nodes[k, :2] - p0[:2], u_dir))
            min_seam_d = float(np.min(np.abs(seams - s_node)))
            assert min_seam_d >= 0.25, f"bridge marking node {k} at s={s_node:.4f}m too close ({min_seam_d:.4f}m) to deck seam"
        # Also verify interior node is NOT the exact 0.50 midpoint
        mid = 0.5 * (nodes[0, :2] + nodes[-1, :2])
        assert float(np.hypot(nodes[1, 0] - mid[0], nodes[1, 1] - mid[1])) >= 0.25

        # Long 120 m multi-slice bridge (like way488516208): verify BOTH interior AND slice-cut nodes clear 2.0 m seams
        long_pts = np.column_stack(
            (np.linspace(1000.0, 1120.0, 61), np.full(61, 2000.0), np.full(61, 110.5))
        )
        long_seg = _make_seg_ir(
            segment_id="way488516208_test",
            osm_way_id=488516208,
            pts_xy=long_pts[:, :2],
            bridge=True,
            width_m=10.5,
            marking_zones=(MarkingZone(0.0, 120.0, "1.5", "center"),),
        )
        long_objs = generate_segment_gost_markings(
            long_seg,
            "ivanovo_shuya_v2",
            long_pts,
            start_clip_override_m=1.0,
            end_clip_override_m=1.0,
            include_edge_lines=False,
        )
        assert len(long_objs) >= 3
        long_seams = np.linspace(0.0, 120.0, 61)
        for obj in long_objs:
            nd = np.asarray([[n[0], n[1]] for n in obj["nodes"]], dtype=np.float64)
            assert nd.shape[0] >= 3
            for k in range(nd.shape[0]):
                s_k = float(nd[k, 0] - 1000.0)
                assert float(np.min(np.abs(long_seams - s_k))) >= 0.20

    def test_sharp_hairpin_and_duplicate_nodes_sanitized_in_markings(self) -> None:
        from ivanovo2beam.roads.markings import _make_marking_decal, _split_hairpin_runs

        # Direct _split_hairpin_runs splits a < 25 deg hairpin bend into 2 clean non-overlapping runs
        hairpin_pts = np.array(
            [
                [0.0, 0.0, 10.0],
                [15.0, 0.0, 10.0],
                [30.0, 0.0, 10.0],
                [15.0, 1.0, 10.0],  # sharp ~176 deg reversal (dot ~ -0.998)
                [0.0, 2.0, 10.0],
            ],
            dtype=np.float64,
        )
        runs = _split_hairpin_runs(hairpin_pts, min_nodes=2, min_arc_len_m=1.0)
        assert len(runs) == 2
        for r in runs:
            assert r.shape[0] >= 2
            for i in range(1, r.shape[0] - 1):
                v0 = r[i, :2] - r[i - 1, :2]
                v1 = r[i + 1, :2] - r[i, :2]
                dot = float(np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1)))
                assert dot > -0.90

        # Direct _make_marking_decal strips near-duplicate vertices and sharp < 25 deg reversal spikes
        spiky_pts = np.array(
            [
                [0.0, 0.0, 5.0],
                [0.0002, 0.0, 5.0],  # duplicate (< 1 mm)
                [10.0, 0.0, 5.0],
                [10.5, 0.01, 5.0],
                [9.8, 0.02, 5.0],    # sharp reversal spike
                [20.0, 0.0, 5.0],
            ],
            dtype=np.float64,
        )
        obj = _make_marking_decal(
            "test_lvl",
            key="spiky_test",
            nodes_xyz=spiky_pts,
            width_m=0.15,
            material="m_line_white",
            texture_length=6.4,
            render_priority=CENTER_LINE_RENDER_PRIORITY,
            parent="road_network",
            bridge=False,
        )
        out_pts = np.asarray([[n[0], n[1]] for n in obj["nodes"]], dtype=np.float64)
        assert out_pts.shape[0] >= 2
        for i in range(out_pts.shape[0] - 1):
            assert float(np.linalg.norm(out_pts[i + 1] - out_pts[i])) >= 1e-3
        for i in range(1, out_pts.shape[0] - 1):
            v0 = out_pts[i] - out_pts[i - 1]
            v1 = out_pts[i + 1] - out_pts[i]
            dot = float(np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1)))
            assert dot > -0.90


class TestCrosswalkAlignmentAndYieldContainment:
    """Regression tests for skewed crosswalks, carriageway clipping, 1.13 yield containment, and T-junction aprons."""

    def test_crosswalk_axis_perpendicular_to_local_tangent_on_curve_and_diagonal(self) -> None:
        # Curved road turning 60 deg across 100 m
        thetas = np.linspace(0.0, math.radians(60.0), 21)
        radius = 80.0
        pts_curve = np.column_stack((radius * np.sin(thetas), radius * (1.0 - np.cos(thetas))))
        seg_curve = _make_seg_ir("seg_curve", 901, pts_curve, width_m=8.0)

        mid_i = 10
        mid_pt = (float(pts_curve[mid_i, 0]), float(pts_curve[mid_i, 1]))
        t_vec = pts_curve[mid_i + 1] - pts_curve[mid_i - 1]
        t_unit = t_vec / np.linalg.norm(t_vec)

        # Deliberately pass a heading skewed 45 deg and 90 deg from the road tangent
        for skew_deg in (45.0, 90.0):
            ang = math.atan2(float(t_unit[1]), float(t_unit[0])) + math.radians(skew_deg)
            bad_heading = (math.cos(ang), math.sin(ang))
            cw = PedestrianCrossingIR(
                f"cw_skew_{int(skew_deg)}",
                9010 + int(skew_deg),
                seg_curve.segment_id,
                40.0,
                mid_pt,
                bad_heading,
                4.0,
                "traffic_signals",
                True,
                True,
                "1.14.1",
                ("5.19.1", "5.19.2"),
                (),
                _prov(ConfidenceLevel.EXPLICIT, "skew_test"),
            )
            obj = generate_crosswalk_decal(cw, seg_curve, "test_level")
            assert obj is not None
            nds = np.asarray(obj["nodes"], dtype=np.float64)[:, :2]
            axis = nds[-1] - nds[0]
            axis_len = float(np.linalg.norm(axis))
            axis_u = axis / axis_len
            # Crosswalk ribbon axis must be strictly perpendicular to local road tangent (<= 3 deg)
            skew_from_perp = math.degrees(math.asin(min(1.0, abs(float(np.dot(axis_u, t_unit))))))
            assert skew_from_perp <= 3.0, f"skew={skew_from_perp:.2f} deg for input skew={skew_deg}"
            # Must sit strictly inside edge lines (width_m - 2 * 0.30 m)
            assert axis_len <= seg_curve.width_m - 0.60 + 1e-3

        # Diagonal straight road with inferred 4-lane highway width (15.0 m vs rendered 14.0 m)
        pts_diag = np.array([[0.0, 0.0], [70.0, 70.0]], dtype=np.float64)
        seg_diag = _make_seg_ir(
            "seg_diag",
            902,
            pts_diag,
            lanes_forward=2,
            lanes_backward=2,
            width_m=15.0,
            role=RoadRole.HIGHWAY.value,
        )
        cw_diag = PedestrianCrossingIR(
            "cw_diag",
            9020,
            seg_diag.segment_id,
            50.0,
            (35.0, 35.0),
            (1.0, 0.0),  # 45 deg off diagonal road
            4.0,
            "traffic_signals",
            True,
            True,
            "1.14.2",
            ("5.19.1", "5.19.2"),
            (),
            _prov(ConfidenceLevel.INFERRED, "highway"),
        )
        obj_d = generate_crosswalk_decal(cw_diag, seg_diag, "test_level")
        assert obj_d is not None
        nds_d = np.asarray(obj_d["nodes"], dtype=np.float64)[:, :2]
        axis_d = nds_d[-1] - nds_d[0]
        len_d = float(np.linalg.norm(axis_d))
        axis_du = axis_d / len_d
        t_diag = np.array([1.0, 1.0]) / math.sqrt(2.0)
        assert math.degrees(math.asin(min(1.0, abs(float(np.dot(axis_du, t_diag)))))) <= 1.0
        # Clamped inside rendered 14.0 m carriageway (<= 13.4 m)
        assert len_d <= 14.0 - 0.60 + 1e-3

    def test_no_yield_shark_teeth_inside_four_lane_main_road_or_on_main_approach(self) -> None:
        # 4-lane main road running E-W at y=0 (width 14 m => y in [-7, +7])
        main_pts = np.array([[0.0, 0.0], [120.0, 0.0]], dtype=np.float64)
        seg_main = _make_seg_ir(
            "seg_main",
            801,
            main_pts,
            lanes_forward=2,
            lanes_backward=2,
            width_m=14.0,
            role=RoadRole.HIGHWAY.value,
        )
        # Minor side road joining from the north as a short 6 m stub (cannot clear y=+7 m!)
        stub_pts = np.array([[60.0, 0.0], [60.0, 6.0]], dtype=np.float64)
        seg_stub = _make_seg_ir(
            "seg_stub",
            802,
            stub_pts,
            lanes_forward=1,
            lanes_backward=1,
            width_m=7.0,
            role=RoadRole.URBAN_STREET.value,
        )
        # Minor side road joining from the south (long enough: 30 m)
        minor_pts = np.array([[60.0, 0.0], [60.0, -30.0]], dtype=np.float64)
        seg_minor = _make_seg_ir(
            "seg_minor",
            803,
            minor_pts,
            lanes_forward=1,
            lanes_backward=1,
            width_m=7.0,
            role=RoadRole.URBAN_STREET.value,
        )
        # Bad yield lines: one on MAIN approach, one on short stub inside main road (y=+3),
        # one on south minor road initially placed inside main road (y=-3)
        sl_main_bad = StopLineIR("sl_main_bad", seg_main.segment_id, (52.0, -3.5), (1.0, 0.0), 6.5, "1.13", 8.0, _prov())
        sl_stub_bad = StopLineIR("sl_stub_bad", seg_stub.segment_id, (58.2, 3.0), (0.0, -1.0), 3.15, "1.13", 3.0, _prov())
        sl_minor_in = StopLineIR("sl_minor_in", seg_minor.segment_id, (61.7, -3.0), (0.0, 1.0), 3.15, "1.13", 3.0, _prov())
        junc = JunctionIR(
            "j_800",
            800,
            (60.0, 0.0),
            0.0,
            JunctionKind.FOUR_WAY.value,
            (
                JunctionApproachIR("seg_main", 801, True, 270.0, (-1.0, 0.0), RoadRole.HIGHWAY.value, "primary", 2, 2, 14.0, 80, "main"),
                JunctionApproachIR("seg_stub", 802, False, 0.0, (0.0, 1.0), RoadRole.URBAN_STREET.value, "residential", 1, 1, 7.0, 30, "yield"),
                JunctionApproachIR("seg_minor", 803, False, 180.0, (0.0, -1.0), RoadRole.URBAN_STREET.value, "residential", 1, 1, 7.0, 30, "yield"),
            ),
            (),
            (),
            (),
            (sl_main_bad, sl_stub_bad, sl_minor_in),
            (),
            (),
            False,
            (),
        )
        ir = RoadNetworkIR(
            segments=(seg_main, seg_stub, seg_minor),
            junctions=(junc,),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        jm = generate_junction_gost_markings(ir, "test_level", exported_osm_ids={801, 802, 803})
        yields = [o for o in jm if o["material"] == "m_marking_yield_triangles"]
        names = {o["name"] for o in yields}
        # Main-road 1.13 and short-stub inside-carriageway 1.13 must be suppressed
        assert "gost_sl_main_bad" not in names
        assert "gost_sl_stub_bad" not in names
        # South minor road yield line must be pushed cleanly outside main carriageway (y <= -7.0)
        assert "gost_sl_minor_in" in names
        y_obj = next(o for o in yields if o["name"] == "gost_sl_minor_in")
        ys = [float(n[1]) for n in y_obj["nodes"]]
        assert max(ys) <= -7.0, f"yield line leaked into 4-lane main carriageway: ys={ys}"

    def test_stop_line_maintains_gost_gap_from_crosswalk(self) -> None:
        seg = _make_seg_ir("seg_cw_sl", 810, np.array([[0.0, 0.0], [80.0, 0.0]]), lanes_forward=2, lanes_backward=2, width_m=14.0)
        # Crosswalk at x=60, width 6 m => spans x=[57, 63]
        cw = PedestrianCrossingIR(
            "cw_810",
            8100,
            seg.segment_id,
            60.0,
            (60.0, 0.0),
            (1.0, 0.0),
            4.0,
            "traffic_signals",
            True,
            True,
            "1.14.2",
            ("5.19.1", "5.19.2"),
            (),
            _prov(),
        )
        # Stop line initially overlapping the zebra at x=58.0
        sl = StopLineIR("sl_810", seg.segment_id, (58.0, -3.5), (1.0, 0.0), 6.5, "1.12", 22.0, _prov())
        junc = JunctionIR(
            "j_810",
            810,
            (80.0, 0.0),
            0.0,
            JunctionKind.T_JUNCTION.value,
            (JunctionApproachIR("seg_cw_sl", 810, True, 270.0, (-1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 2, 2, 14.0, 80, "signal"),),
            (),
            (),
            (),
            (sl,),
            ("cw_810",),
            (),
            True,
            (),
        )
        ir = RoadNetworkIR(
            segments=(seg,),
            junctions=(junc,),
            crosswalks=(cw,),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        jm = generate_junction_gost_markings(ir, "test_level", exported_osm_ids={810})
        sl_objs = [o for o in jm if o["material"] == "m_marking_stopline"]
        assert len(sl_objs) == 1
        xs = [float(n[0]) for n in sl_objs[0]["nodes"]]
        # Crosswalk spans [57, 63]; stop line must sit >= 1.0 m upstream (x <= 56.0)
        assert max(xs) <= 56.0 + 1e-3, f"stop line too close to crosswalk: xs={xs}"

    def test_t_junction_apron_polygon_has_filleted_curb_returns(self) -> None:
        from ivanovo2beam.roads.junctions import build_intersection_models, compute_junction_apron_polygon

        seg_w = _make_seg_ir("seg_w", 910, np.array([[0.0, 0.0], [50.0, 0.0]]), width_m=10.0, role=RoadRole.ARTERIAL.value)
        seg_e = _make_seg_ir("seg_e", 911, np.array([[50.0, 0.0], [100.0, 0.0]]), width_m=10.0, role=RoadRole.ARTERIAL.value)
        seg_s = _make_seg_ir("seg_s", 912, np.array([[50.0, 0.0], [50.0, -40.0]]), width_m=7.0, role=RoadRole.URBAN_STREET.value)
        junc = JunctionIR(
            "j_t",
            9100,
            (50.0, 0.0),
            0.0,
            JunctionKind.T_JUNCTION.value,
            (
                JunctionApproachIR("seg_w", 910, True, 270.0, (-1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 1, 1, 10.0, 80, "main"),
                JunctionApproachIR("seg_e", 911, False, 90.0, (1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 1, 1, 10.0, 80, "main"),
                JunctionApproachIR("seg_s", 912, False, 180.0, (0.0, -1.0), RoadRole.URBAN_STREET.value, "residential", 1, 1, 7.0, 30, "yield"),
            ),
            (),
            (),
            (),
            (),
            (),
            (),
            False,
            (),
        )
        ir = RoadNetworkIR(
            segments=(seg_w, seg_e, seg_s),
            junctions=(junc,),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        apron = compute_junction_apron_polygon(junc, ir, junc.approaches)
        assert len(apron) >= 8
        models = build_intersection_models(ir)
        assert len(models) == 1
        assert len(models[0].polygon_xy) == len(apron)
        # Ensure rounded curb-return corners actually flare outward (beyond bare intersection box half-widths)
        ys = [p[1] for p in apron]
        assert min(ys) < -5.5
        assert max(ys) >= 4.9




