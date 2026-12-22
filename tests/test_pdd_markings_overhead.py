"""Phase 2 tests: PDD markings, stop-line fix, GOST signage, overhead gantries, 1.34 chevrons, streetlights & trolleybus catenary."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ivanovo2beam.beamng.level import SceneTree
from ivanovo2beam.config import RoadSettings
from ivanovo2beam.gis.projection import BBox, make_projection
from ivanovo2beam.osm.types import OsmData, OsmRelation, OsmWay
from ivanovo2beam.roads.build import build_carriageway_index
from ivanovo2beam.roads.markings import (
    LONGITUDINAL_MARKING_DECAL_BIAS,
    WEAR_OVERLAY_DECAL_BIAS,
    WEAR_OVERLAY_RENDER_PRIORITY,
    generate_asphalt_wear_overlays,
    generate_stop_line_decal,
    resolve_longitudinal_spec,
)
from ivanovo2beam.roads.materials import (
    build_road_materials_json,
    write_road_materials,
)
from ivanovo2beam.roads.network import Road
from ivanovo2beam.roads.props import (
    ROAD_PROPS_GROUP,
    add_roadside_props_to_scene,
)
from ivanovo2beam.roads.semantics import (
    ConfidenceLevel,
    JunctionApproachIR,
    JunctionIR,
    JunctionKind,
    LaneDirection,
    LaneSpec,
    PedestrianCrossingIR,
    RoadNetworkIR,
    RoadRole,
    RoadSegmentIR,
    RuleProvenance,
    SettlementZoneIR,
    SpatialReservationIndex,
    StopLineIR,
    UrbanExportIR,
    build_road_network_ir,
)
from ivanovo2beam.roads.signage import (
    GOST_ATLAS_CELL_PX,
    GOST_SIGN_CATALOG,
    OVERHEAD_MIN_CLEARANCE_M,
    _GALV_CELL,
    _render_cyrillic_board_image,
    build_dynamic_515_1_board,
    build_dynamic_515_2_boards,
    build_gost_p4_atlas_images,
    place_gost_signage_for_network,
    plan_gost_signage,
    plan_overhead_gantries,
)
from ivanovo2beam.roads.trolleybus import (
    TROLLEY_MAT_POLE,
    TROLLEY_MAT_WIRE,
    TROLLEY_WIRE_MAX_HEIGHT_M,
    TROLLEY_WIRE_MIN_HEIGHT_M,
    TROLLEY_WIRE_SPACING_M,
    build_trolleybus_network_geometry,
    export_trolleybus_catenary,
    extract_trolleybus_corridors,
)

_COLLADA_NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


def _prov(conf: ConfidenceLevel = ConfidenceLevel.EXPLICIT, reason: str = "test") -> RuleProvenance:
    return RuleProvenance("test", conf, reason, 100)


def _make_seg(
    seg_id: str,
    osm_id: int,
    pts_xy: np.ndarray,
    *,
    lanes_fwd: int = 1,
    lanes_bwd: int = 1,
    width_m: float = 7.0,
    oneway: bool = False,
    highway: str = "primary",
    role: str = RoadRole.ARTERIAL.value,
    speed_kph: float = 60.0,
    in_settlement: bool = True,
    settlement_name: str = "Иваново",
    street_name: str = "пр. Ленина",
    road_ref: str = "",
    lit: bool | None = None,
    trolley_wire: bool = False,
    trolleybus_routes: tuple[str, ...] = (),
    turn_fwd: tuple[tuple[str, ...], ...] | None = None,
    turn_bwd: tuple[tuple[str, ...], ...] | None = None,
    start_node: int = 1,
    end_node: int = 2,
    bridge: bool = False,
) -> RoadSegmentIR:
    diffs = np.diff(pts_xy[:, :2], axis=0)
    length_m = float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())
    total = max(1, lanes_fwd + lanes_bwd)
    lw = width_m / float(total)
    lanes: list[LaneSpec] = []
    for i in range(lanes_fwd):
        ta = turn_fwd[i] if (turn_fwd and i < len(turn_fwd)) else (("through",) if lanes_fwd > 1 else ("left", "through", "right"))
        lanes.append(
            LaneSpec(
                i,
                i,
                LaneDirection.FORWARD.value,
                ta,
                speed_kph,
                lw,
                i > 0,
                i < lanes_fwd - 1,
                _prov(),
                turn_provenance=_prov(ConfidenceLevel.EXPLICIT if turn_fwd else ConfidenceLevel.INFERRED),
            )
        )
    for bi in range(lanes_bwd):
        ta = turn_bwd[bi] if (turn_bwd and bi < len(turn_bwd)) else (("through",) if lanes_bwd > 1 else ("left", "through", "right"))
        lanes.append(
            LaneSpec(
                lanes_fwd + bi,
                bi,
                LaneDirection.BACKWARD.value,
                ta,
                speed_kph,
                lw,
                bi > 0,
                bi < lanes_bwd - 1,
                _prov(),
                turn_provenance=_prov(ConfidenceLevel.EXPLICIT if turn_bwd else ConfidenceLevel.INFERRED),
            )
        )
    return RoadSegmentIR(
        segment_id=seg_id,
        osm_way_id=osm_id,
        start_node_id=start_node,
        end_node_id=end_node,
        node_ids=(start_node, end_node),
        points_xy=pts_xy,
        points_z=np.full(pts_xy.shape[0], 100.0, dtype=np.float64),
        length_m=length_m,
        highway=highway,
        role=role,
        surface="asphalt",
        paved=True,
        drivable=True,
        bridge=bridge,
        tunnel=False,
        layer=(1 if bridge else 0),
        oneway=oneway,
        roundabout=False,
        divided=(not oneway and total >= 4),
        width_m=width_m,
        lanes_forward=lanes_fwd,
        lanes_backward=lanes_bwd,
        lanes=tuple(lanes),
        speed_limit_kph=speed_kph,
        overtaking_zones=(),
        marking_zones=(),
        in_settlement=in_settlement,
        settlement_name=settlement_name,
        settlement_kind=("city" if in_settlement else ""),
        road_ref=road_ref,
        street_name=street_name,
        priority_rank=80,
        lit=lit,
        trolley_wire=trolley_wire,
        trolleybus_routes=trolleybus_routes,
        provenance={"speed_limit_kph": _prov()},
    )


class TestRoadSemanticsIRSingleSourceOfTruth:
    def test_oneway_minus_one_asymmetric_lanes_lit_and_trolleybus_relation(self) -> None:
        bbox = BBox(40.95, 56.95, 41.05, 57.05)
        proj = make_projection(bbox)

        def _ll(x: float, y: float) -> tuple[float, float]:
            return proj.world_to_geo(x, y)

        osm = OsmData(
            nodes={
                1: _ll(0.0, 0.0),
                2: _ll(120.0, 0.0),
                3: _ll(0.0, 40.0),
                4: _ll(120.0, 40.0),
                5: _ll(0.0, 80.0),
                6: _ll(120.0, 80.0),
            },
            ways=[
                # oneway=-1 reversed geometry with turn:lanes:backward
                OsmWay(
                    101,
                    (1, 2),
                    {
                        "highway": "primary",
                        "oneway": "-1",
                        "lanes": "2",
                        "turn:lanes:backward": "left|through;right",
                        "lit": "yes",
                        "trolley_wire": "yes",
                        "surface": "asphalt",
                    },
                ),
                # Asymmetric 2+1 inferred purely from turn:lanes:forward & turn:lanes:backward
                OsmWay(
                    102,
                    (3, 4),
                    {
                        "highway": "secondary",
                        "turn:lanes:forward": "left|through;right",
                        "turn:lanes:backward": "through",
                        "lit": "no",
                        "surface": "asphalt",
                    },
                ),
                # Member of route=trolleybus relation WITHOUT explicit trolley_wire tag
                OsmWay(
                    103,
                    (5, 6),
                    {
                        "highway": "tertiary",
                        "lanes": "2",
                        "name": "ул. 10 Августа",
                        "surface": "asphalt",
                    },
                ),
            ],
            relations=[
                OsmRelation(
                    9001,
                    (("way", 103, ""), ("way", 101, "")),
                    {"type": "route", "route": "trolleybus", "ref": "3"},
                )
            ],
        )

        ir = build_road_network_ir(osm, proj, RoadSettings())
        s101 = ir.get_segment("way101")
        s102 = ir.get_segment("way102")
        s103 = ir.get_segment("way103")
        assert s101 is not None and s102 is not None and s103 is not None

        # oneway=-1 canonically reverses node order (2 -> 1) and preserves turn:lanes
        assert s101.oneway is True
        assert s101.oneway_reversed is True
        assert s101.start_node_id == 2 and s101.end_node_id == 1
        assert s101.points_xy[0, 0] > s101.points_xy[-1, 0]
        assert s101.lanes_forward == 2 and s101.lanes_backward == 0
        assert s101.lanes[0].turn_allowances == ("left",)
        assert s101.lanes[1].turn_allowances == ("through", "right")
        assert s101.lit is True
        assert s101.trolley_wire is True
        assert "3" in s101.trolleybus_routes

        # Asymmetric 2+1 lanes inferred from turn:lanes:forward/backward
        assert s102.lanes_forward == 2 and s102.lanes_backward == 1
        assert s102.lit is False
        assert s102.trolley_wire is False

        # Trolleybus relation membership marks trolley_wire=True even without tag on way
        assert s103.trolley_wire is True
        assert s103.trolleybus_routes == ("3",)
        assert len(ir.trolleybus_segments()) == 2


class TestStopLineLateralPositioning:
    @pytest.mark.parametrize(
        ("lanes_fwd", "lanes_bwd", "width_m", "oneway", "heading", "y_lo_lim", "y_hi_lim"),
        [
            # 2-lane symmetric (y in [-3.5, +3.5], centerline y=0):
            # Forward (+X) incoming occupies y in [-3.5, 0.0); ZERO bleed into y >= 0!
            (1, 1, 7.0, False, (1.0, 0.0), -3.50, -0.05),
            # Backward (-X) incoming occupies y in (0.0, +3.5]; ZERO bleed into y <= 0!
            (1, 1, 7.0, False, (-1.0, 0.0), 0.05, 3.50),
            # 4-lane symmetric (y in [-7.0, +7.0], centerline y=0):
            (2, 2, 14.0, False, (1.0, 0.0), -7.00, -0.05),
            (2, 2, 14.0, False, (-1.0, 0.0), 0.05, 7.00),
            # Asymmetric 2+1 (width=10.5, half_w=5.25, lane_w=3.5, centerline at y=+1.75):
            # Forward 2 lanes occupy [-5.25, +1.75); backward 1 lane occupies (+1.75, +5.25]
            (2, 1, 10.5, False, (1.0, 0.0), -5.25, 1.70),
            (2, 1, 10.5, False, (-1.0, 0.0), 1.80, 5.25),
            # Asymmetric 3+1 (width=14.0, half_w=7.0, lane_w=3.5, centerline at y=+3.5):
            (3, 1, 14.0, False, (1.0, 0.0), -7.00, 3.45),
            (3, 1, 14.0, False, (-1.0, 0.0), 3.55, 7.00),
            # Oneway 2-lane (width=7.0, y in [-3.5, +3.5]): spans full one-way carriageway
            (2, 0, 7.0, True, (1.0, 0.0), -3.50, 3.50),
        ],
    )
    def test_stop_line_strictly_on_incoming_lanes_even_when_ir_xy_is_on_centerline(
        self,
        lanes_fwd: int,
        lanes_bwd: int,
        width_m: float,
        oneway: bool,
        heading: tuple[float, float],
        y_lo_lim: float,
        y_hi_lim: float,
    ) -> None:
        pts_xy = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64)
        seg = _make_seg(
            "s_sl",
            200,
            pts_xy,
            lanes_fwd=lanes_fwd,
            lanes_bwd=lanes_bwd,
            width_m=width_m,
            oneway=oneway,
        )
        # Deliberately pass centerline xy=(85.0, 0.0) and oversized width_m to reproduce the old bug!
        for code in ("1.12", "1.13"):
            sl = StopLineIR("sl_test", seg.segment_id, (85.0, 0.0), heading, width_m, code, 15.0, _prov())
            decal = generate_stop_line_decal(sl, seg, "test_lvl")
            assert decal is not None
            ys = [float(node[1]) for node in decal["nodes"]]
            assert min(ys) >= y_lo_lim - 1e-3, f"code={code} min_y={min(ys):.3f} < {y_lo_lim}"
            assert max(ys) <= y_hi_lim + 1e-3, f"code={code} max_y={max(ys):.3f} > {y_hi_lim}"
            span = max(ys) - min(ys)
            if oneway:
                assert span >= width_m - 0.50
            else:
                in_lanes = lanes_fwd if heading[0] > 0 else lanes_bwd
                expected_in_w = in_lanes * (width_m / float(lanes_fwd + lanes_bwd))
                assert span == pytest.approx(expected_in_w - 0.35, abs=0.25)


class TestMarkingsReadabilityMaterialsAndWear:
    def test_no_blue_glare_stage1_and_1_3_double_solid_legibility(self, tmp_path: Path) -> None:
        mats = build_road_materials_json("test_lvl")
        for mname in ("m_line_white", "m_line_white_discontinue", "m_line_yellow", "m_line_yellow_double"):
            m = mats[mname]
            # Stage 1 must NOT reference AsphaltRoad_variation_01_d.dds (eliminates blue sky-reflection glare)
            for st in m["Stages"][1:]:
                assert "AsphaltRoad_variation_01_d.dds" not in str(st)
                assert not st.get("baseColorMap")
            s0 = m["Stages"][0]
            assert s0["roughnessFactor"] >= 0.85
            assert s0["metallicFactor"] == 0.0
            if "white" in mname:
                # Warm off-white thermoplastic (~#EAE8E0): R >= G > B
                r, g, b = s0["baseColorFactor"][:3]
                assert 0.88 <= r <= 0.95 and 0.88 <= g <= 0.94 and 0.84 <= b <= 0.91 and r >= b

        # 1.3 double solid vs 1.1 single solid distinction
        spec_1_1 = resolve_longitudinal_spec("1.1")
        spec_1_3 = resolve_longitudinal_spec("1.3")
        assert spec_1_1 is not None and spec_1_3 is not None
        assert spec_1_3.width_m >= spec_1_1.width_m * 2.5
        assert spec_1_3.material == "m_line_white_double"
        assert spec_1_1.material == "m_line_white"

        # Synthesize textures & check crisp double-band separation + dark asphalt gap RGB (no mipmap bleed)
        write_road_materials(tmp_path, "test_lvl")
        from ivanovo2beam.roads._raster import Image

        dbl_o = np.asarray(Image.open(tmp_path / "art" / "road" / "t_gost_1_3_double_o.png"))
        dbl_b = np.asarray(Image.open(tmp_path / "art" / "road" / "t_gost_1_3_double_b.png"))
        w = dbl_o.shape[1]
        # Wide clear center gap (~40% of width) stays transparent AND dark-asphalt colored in RGB
        gap_cols = slice(int(w * 0.34), int(w * 0.66))
        assert dbl_o[:, gap_cols].mean() < 2.0
        assert dbl_b[:, gap_cols, :3].mean() < 120.0  # medium-grey asphalt gap prevents white mipmap collapse!
        # Left & right white thermoplastic bands are bright and crisp
        assert dbl_o[:, int(w * 0.10) : int(w * 0.26)].mean() > 180.0
        assert dbl_o[:, int(w * 0.74) : int(w * 0.90)].mean() > 180.0

        # Asphalt wear/crack/patch/variation overlay materials defined & emitted below markings
        for wm in (
            "m_asphalt_wear_ruts",
            "m_asphalt_cracks_overlay",
            "m_asphalt_patch_strip",
            "m_asphalt_variation_overlay",
            "m_asphalt_damaged_overlay",
        ):
            assert wm in mats
        seg = _make_seg("s_wear", 301, np.array([[0.0, 0.0], [160.0, 0.0]], dtype=np.float64), width_m=10.0)
        wear_objs = generate_asphalt_wear_overlays(seg, "test_lvl")
        assert len(wear_objs) >= 2
        for wo in wear_objs:
            assert wo["renderPriority"] == WEAR_OVERLAY_RENDER_PRIORITY
            assert wo["decalBias"] == pytest.approx(WEAR_OVERLAY_DECAL_BIAS)
            assert wo["decalBias"] < LONGITUDINAL_MARKING_DECAL_BIAS
            assert wo["material"] in mats


class TestGostSignageOverheadGantriesAndChevrons:
    def test_light_galvanized_sign_backs_and_dynamic_515_1_515_2_from_ir(self) -> None:
        base_img, rough_img, metal_img = build_gost_p4_atlas_images()
        gx = _GALV_CELL[0] * GOST_ATLAS_CELL_PX + 20
        gy = _GALV_CELL[1] * GOST_ATLAS_CELL_PX + 20
        r, g, b, a = base_img.getpixel((gx, gy))
        assert a == 255
        # Light galvanized zinc steel (NOT dark black!)
        assert r >= 185 and g >= 190 and b >= 195
        # Matte galvanized zinc steel (avoids blown-out midday sun glare blobs)
        assert 148 <= rough_img.getpixel((gx, gy)) <= 185
        assert metal_img.getpixel((gx, gy)) <= 140

        # Dynamic 5.15.1 & 5.15.2 match exact RoadSegmentIR turn:lanes
        pts = np.array([[0.0, 0.0], [120.0, 0.0]], dtype=np.float64)
        seg_a = _make_seg(
            "s_a",
            401,
            pts,
            lanes_fwd=3,
            lanes_bwd=1,
            width_m=14.0,
            turn_fwd=(("left",), ("through",), ("through", "right")),
        )
        seg_b = _make_seg(
            "s_b",
            402,
            pts,
            lanes_fwd=2,
            lanes_bwd=2,
            width_m=14.0,
            turn_fwd=(("left", "through"), ("right",)),
        )
        b_a = build_dynamic_515_1_board(seg_a, at_end=True)
        b_b = build_dynamic_515_1_board(seg_b, at_end=True)
        assert b_a is not None and b_b is not None
        assert b_a.gost_code == "5.15.1" and b_b.gost_code == "5.15.1"
        assert b_a.lane_turns == (("left",), ("through",), ("through", "right"))
        assert b_b.lane_turns == (("left", "through"), ("right",))
        assert b_a.content_key != b_b.content_key

        img_a = np.asarray(_render_cyrillic_board_image(b_a, b_a.px_width, b_a.px_height))
        img_b = np.asarray(_render_cyrillic_board_image(b_b, b_b.px_width, b_b.px_height))
        # Both are crisp GOST blue with white arrow pixels
        assert (img_a[:, :, 2] > 110).mean() > 0.45
        assert ((img_a[:, :, 0] > 210) & (img_a[:, :, 1] > 210) & (img_a[:, :, 2] > 210)).sum() > 400
        assert img_a.shape != img_b.shape or not np.array_equal(img_a, img_b)

        # Dynamic per-lane 5.15.2 plates match lane count & lateral offsets
        plates_a = build_dynamic_515_2_boards(seg_a, at_end=True)
        assert len(plates_a) == 3
        assert [p[2].lane_turns for p in plates_a] == [(("left",),), (("through",),), (("through", "right"),)]
        # Leftmost lane is further left (smaller local +X) than rightmost lane
        assert plates_a[0][1] < plates_a[1][1] < plates_a[2][1]

    def test_overhead_gantries_clearance_ge_5_2m_and_sign_mounting(self, tmp_path: Path) -> None:
        # 4-lane arterial meeting a 3-arm junction + crosswalk -> П-portal (5.15.2 + 6.10.1) & crosswalk Г-cantilever
        seg_in = _make_seg(
            "seg_in",
            501,
            np.array([[0.0, 0.0], [140.0, 0.0]], dtype=np.float64),
            lanes_fwd=2,
            lanes_bwd=2,
            width_m=14.0,
            highway="trunk",
            role=RoadRole.HIGHWAY.value,
            speed_kph=90.0,
            in_settlement=False,
            settlement_name="",
            turn_fwd=(("left", "through"), ("through", "right")),
            start_node=1,
            end_node=2,
        )
        seg_out_st = _make_seg(
            "seg_out_st",
            502,
            np.array([[140.0, 0.0], [320.0, 0.0]], dtype=np.float64),
            lanes_fwd=2,
            lanes_bwd=2,
            width_m=14.0,
            highway="trunk",
            role=RoadRole.HIGHWAY.value,
            in_settlement=False,
            settlement_name="Шуя",
            start_node=2,
            end_node=3,
        )
        seg_out_l = _make_seg(
            "seg_out_l",
            503,
            np.array([[140.0, 0.0], [140.0, 180.0]], dtype=np.float64),
            lanes_fwd=1,
            lanes_bwd=1,
            width_m=8.0,
            highway="primary",
            role=RoadRole.ARTERIAL.value,
            in_settlement=False,
            settlement_name="Кохма",
            start_node=2,
            end_node=4,
        )
        cw = PedestrianCrossingIR(
            "cw_oh",
            901,
            "seg_in",
            40.0,
            (40.0, 0.0),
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
        junc = JunctionIR(
            "j_2",
            2,
            (140.0, 0.0),
            100.0,
            JunctionKind.T_JUNCTION.value,
            (
                JunctionApproachIR("seg_in", 501, True, 270.0, (-1.0, 0.0), RoadRole.HIGHWAY.value, "trunk", 2, 2, 14.0, 90, "signal"),
                JunctionApproachIR("seg_out_st", 502, False, 90.0, (1.0, 0.0), RoadRole.HIGHWAY.value, "trunk", 2, 2, 14.0, 90, "signal"),
                JunctionApproachIR("seg_out_l", 503, False, 0.0, (0.0, 1.0), RoadRole.ARTERIAL.value, "primary", 1, 1, 8.0, 80, "signal"),
            ),
            (),
            (),
            (),
            (),
            ("cw_oh",),
            (),
            True,
            (),
        )
        settlements = (
            SettlementZoneIR("set_shuya", 10, "Шуя", "town", ((300.0, -50.0), (400.0, -50.0), (400.0, 50.0), (300.0, 50.0)), (300.0, -50.0, 400.0, 50.0), 60.0, True, _prov()),
            SettlementZoneIR("set_kohma", 11, "Кохма", "town", ((100.0, 160.0), (200.0, 160.0), (200.0, 260.0), (100.0, 260.0)), (100.0, 160.0, 200.0, 260.0), 60.0, True, _prov()),
        )
        ir = RoadNetworkIR(
            segments=(seg_in, seg_out_st, seg_out_l),
            junctions=(junc,),
            crosswalks=(cw,),
            bus_stops=(),
            level_crossings=(),
            settlements=settlements,
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )

        g_plans = plan_overhead_gantries(ir)
        assert any(g.kind == "g_cantilever" and g.category == "crosswalk" for g in g_plans)
        assert any(g.kind == "p_portal" and g.category == "lane_direction" for g in g_plans)
        assert any(g.kind == "p_portal" and g.category == "directional" for g in g_plans)
        for g in g_plans:
            assert g.min_sign_bottom_z_m >= OVERHEAD_MIN_CLEARANCE_M

        # Place unchunked to inspect standalone DAE files & exact vertical clearance
        elev = np.full((32, 32), 100.0, dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-50.0, origin_y=-100.0, cell_size_m=20.0)
        tree = SceneTree(level_id="gantry_lvl")
        _, stats = place_gost_signage_for_network(
            tree,
            ir,
            build,
            level_dir=tmp_path,
            batch_chunks=False,
        )
        assert stats["overhead_gantries"] >= 3
        placed_gantries = stats["placed_gantries"]
        for pg in placed_gantries:
            assert pg.clearance_m >= OVERHEAD_MIN_CLEARANCE_M
            rel = pg.shape_name.split("/gantry_lvl/", 1)[1]
            dae_p = tmp_path / rel
            assert dae_p.is_file()
            root = ET.parse(dae_p).getroot()
            # Verify Colmesh-1 columns stay strictly outside carriageway half-width (7.0 m)
            col_geom = next(g for g in root.findall(".//c:geometry", _COLLADA_NS) if g.attrib["id"].endswith("-colmesh"))
            col_vals = [float(v) for v in col_geom.find(".//c:float_array", _COLLADA_NS).text.split()]
            col_xs = [abs(col_vals[i]) for i in range(0, len(col_vals), 3)]
            assert min(col_xs) >= 7.0 + 0.50

    def test_1_34_chevrons_on_sharp_curves_and_t_junctions(self) -> None:
        # 1. Sharp right-turning 90-deg curve (R = 50 m) + sharp left-turning curve + T-junction
        theta_r = np.linspace(math.pi * 0.5, 0.0, 12)  # East -> South (right turn!)
        curve_right_xy = np.column_stack((50.0 * np.cos(theta_r), 50.0 * np.sin(theta_r)))
        theta_l = np.linspace(-math.pi * 0.5, 0.0, 12)  # East -> North (left turn!)
        curve_left_xy = np.column_stack((200.0 + 50.0 * np.cos(theta_l), 50.0 * np.sin(theta_l)))

        seg_r = _make_seg("c_right", 601, curve_right_xy, highway="primary", role=RoadRole.HIGHWAY.value, speed_kph=90.0, in_settlement=False, lit=False)
        seg_l = _make_seg("c_left", 602, curve_left_xy, highway="secondary", role=RoadRole.COLLECTOR.value, speed_kph=60.0, in_settlement=False, lit=False)

        # T-junction: horizontal through road (west+east) + south stem heading North (+Y) into junction (0, 200)
        seg_tw = _make_seg("t_w", 603, np.array([[-100.0, 200.0], [0.0, 200.0]]), start_node=10, end_node=11)
        seg_te = _make_seg("t_e", 604, np.array([[0.0, 200.0], [100.0, 200.0]]), start_node=11, end_node=12)
        seg_stem = _make_seg("t_stem", 605, np.array([[0.0, 100.0], [0.0, 200.0]]), start_node=13, end_node=11)
        junc_t = JunctionIR(
            "j_t",
            11,
            (0.0, 200.0),
            100.0,
            JunctionKind.T_JUNCTION.value,
            (
                JunctionApproachIR("t_w", 603, True, 270.0, (-1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 1, 1, 7.0, 80, "main"),
                JunctionApproachIR("t_e", 604, False, 90.0, (1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 1, 1, 7.0, 80, "main"),
                JunctionApproachIR("t_stem", 605, True, 180.0, (0.0, -1.0), RoadRole.COLLECTOR.value, "secondary", 1, 1, 7.0, 70, "yield"),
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
            segments=(seg_r, seg_l, seg_tw, seg_te, seg_stem),
            junctions=(junc_t,),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )

        plans = plan_gost_signage(ir)
        codes_by_seg: dict[str, set[str]] = {}
        for p in plans:
            codes_by_seg.setdefault(p.segment_id, set()).add(p.gost_code)

        assert "1.34.1" in codes_by_seg.get("c_right", set())
        assert "delineator_c1" in codes_by_seg.get("c_right", set())
        assert "1.34.2" in codes_by_seg.get("c_left", set())
        assert "1.34.3" in codes_by_seg.get("t_stem", set())

        # Verify 1.34.3 sits directly across the T-junction (y > 200 + half_w) facing south back down stem
        t_chev = next(p for p in plans if p.gost_code == "1.34.3")
        assert t_chev.xy[1] > 200.0 + 3.5 + 0.5
        assert t_chev.travel_xy[1] > 0.99

        # Verify catalog has 1.34.1, 1.34.2, 1.34.3, delineator_c1, bridge_reflector
        assert {"1.34.1", "1.34.2", "1.34.3", "delineator_c1", "bridge_reflector"}.issubset(GOST_SIGN_CATALOG.keys())


class TestTrolleybusOverheadCatenary:
    def test_trolleybus_wire_height_spacing_pole_clearance_toggle_and_intersections(self, tmp_path: Path) -> None:
        # Two-way corridor meeting a curved one-way corridor at shared node 2 -> intersection frog + curve pull-offs
        pts_straight = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64)
        theta = np.linspace(math.pi * 0.5, 0.0, 10)
        pts_curve = np.column_stack((100.0 + 40.0 * np.sin(math.pi * 0.5 - theta), 40.0 * (1.0 - np.cos(math.pi * 0.5 - theta))))
        pts_curve[0] = [100.0, 0.0]

        seg_two = _make_seg(
            "tb_two",
            701,
            pts_straight,
            lanes_fwd=2,
            lanes_bwd=2,
            width_m=14.0,
            oneway=False,
            trolley_wire=True,
            trolleybus_routes=("2", "6"),
            start_node=1,
            end_node=2,
        )
        seg_one = _make_seg(
            "tb_one",
            702,
            pts_curve,
            lanes_fwd=2,
            lanes_bwd=0,
            width_m=7.5,
            oneway=True,
            trolley_wire=True,
            trolleybus_routes=("2",),
            start_node=2,
            end_node=3,
        )
        ir = RoadNetworkIR(
            segments=(seg_two, seg_one),
            junctions=(),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )

        # Gently sloped terrain Z(x, y) = 100 + 0.02 * x
        def _z_sampler(xy: np.ndarray) -> np.ndarray:
            return 100.0 + 0.02 * xy[:, 0]

        # 1. Config toggle OFF produces ZERO geometry and ZERO files
        cfg_off = SimpleNamespace(roads=SimpleNamespace(trolleybus_wires=False))
        objs_off, stats_off = export_trolleybus_catenary(
            "tb_off",
            tmp_path / "off",
            network_ir=ir,
            z_sampler=_z_sampler,
            config=cfg_off,
        )
        assert objs_off == []
        assert stats_off["enabled"] is False
        assert stats_off["chunks"] == 0
        assert stats_off["wire_spans"] == 0
        assert not (tmp_path / "off" / "art" / "shapes" / "trolleybus").exists()

        # 2. Config toggle ON builds valid twin contact wires, poles, co-location & intersection
        corridors = extract_trolleybus_corridors(network_ir=ir)
        assert len(corridors) == 2

        # Supply an existing streetlight pole near (26.0, -8.45) to verify pole co-location / reuse
        existing_poles = [(26.0, -8.45)]
        poles, spans, gstats = build_trolleybus_network_geometry(
            corridors,
            z_sampler=_z_sampler,
            network_ir=ir,
            reservation_index=SpatialReservationIndex(),
            existing_pole_positions=existing_poles,
        )
        assert gstats["intersections"] == 1
        assert gstats["reused_poles"] >= 1
        assert gstats["wire_spacing_m"] == pytest.approx(TROLLEY_WIRE_SPACING_M, abs=1e-3)
        assert 0.55 <= gstats["wire_spacing_m"] <= 0.60

        # Verify every contact wire vertex stays strictly within [5.40, 6.00] m above road Z
        contact_spans = [sp for sp in spans if sp.kind == "contact"]
        assert len(contact_spans) >= 12
        for sp in contact_spans:
            for t in (0.0, 0.5, 1.0):
                wx = sp.p0[0] + (sp.p1[0] - sp.p0[0]) * t
                wy = sp.p0[1] + (sp.p1[1] - sp.p0[1]) * t
                wz = sp.p0[2] + (sp.p1[2] - sp.p0[2]) * t - 4.0 * sp.sag_m * t * (1.0 - t)
                road_z = float(_z_sampler(np.array([[wx, wy]]))[0])
                h_above = wz - road_z
                assert math.isfinite(h_above)
                assert TROLLEY_WIRE_MIN_HEIGHT_M - 0.02 <= h_above <= TROLLEY_WIRE_MAX_HEIGHT_M + 0.02, (
                    f"Wire height {h_above:.3f} m out of [5.4, 6.0] m"
                )

        # Verify twin wire pairs on straight corridor are spaced 0.56 m apart
        straight_contacts = [sp for sp in contact_spans if abs(sp.p0[1] - sp.p1[1]) < 0.05 and sp.p0[0] < 90.0]
        ys_unique = sorted({round(sp.p0[1], 3) for sp in straight_contacts})
        # Two-way 4-lane corridor has 2 pairs = 4 distinct wire Y lines!
        assert len(ys_unique) == 4
        assert abs((ys_unique[1] - ys_unique[0]) - TROLLEY_WIRE_SPACING_M) < 0.02
        assert abs((ys_unique[3] - ys_unique[2]) - TROLLEY_WIRE_SPACING_M) < 0.02

        # Verify every new support pole clears every road carriageway by >= 0.70 m
        for pole in poles:
            for seg in (seg_two, seg_one):
                pts = seg.points_xy
                for i in range(pts.shape[0] - 1):
                    ax, ay = float(pts[i, 0]), float(pts[i, 1])
                    bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
                    dx, dy = bx - ax, by - ay
                    l2 = dx * dx + dy * dy
                    t = max(0.0, min(1.0, ((pole.x - ax) * dx + (pole.y - ay) * dy) / l2)) if l2 > 0 else 0.0
                    d = math.hypot(ax + t * dx - pole.x, ay + t * dy - pole.y)
                    assert d >= seg.half_width_m + 0.70 - 1e-3, f"Pole {pole.pole_id} too close to {seg.segment_id}: d={d:.2f}"

        # 3. Export chunked Collada & verify valid XML, materials, finite coords, zero NaN
        objs_on, stats_on = export_trolleybus_catenary(
            "tb_on",
            tmp_path / "on",
            network_ir=ir,
            z_sampler=_z_sampler,
        )
        assert stats_on["enabled"] is True
        assert stats_on["chunks"] >= 1
        assert stats_on["triangles"] > 0
        assert len(objs_on) == stats_on["chunks"]

        mat_doc = json.loads((tmp_path / "on" / "art" / "shapes" / "trolleybus" / "main.materials.json").read_text(encoding="utf-8"))
        assert TROLLEY_MAT_POLE in mat_doc and TROLLEY_MAT_WIRE in mat_doc

        for obj in objs_on:
            rel = obj["shapeName"].split("/tb_on/", 1)[1]
            dae_p = tmp_path / "on" / rel
            assert dae_p.is_file()
            root = ET.parse(dae_p).getroot()
            for fa in root.findall(".//c:float_array", _COLLADA_NS):
                vals = [float(v) for v in (fa.text or "").split()]
                assert vals and all(math.isfinite(v) for v in vals)

    def test_trolleybus_bridge_corridor_wires_stay_above_abutment_deck(self) -> None:
        """Bridge contact wires must interpolate abutment heights instead of diving into the riverbed."""
        from ivanovo2beam.roads.trolleybus import TrolleybusCorridor

        cor = TrolleybusCorridor(
            corridor_id="bridge_test",
            osm_way_id=99001,
            start_node_id=1,
            end_node_id=2,
            points_xy=np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64),
            width_m=10.5,
            oneway=False,
            lanes_forward=2,
            lanes_backward=2,
            bridge=True,
        )

        # Dry banks at x<=5 and x>=95 are 112 m; riverbed across the middle dips 10 m to 102 m.
        def _riverbed_z(xy: np.ndarray) -> np.ndarray:
            xs = xy[:, 0]
            return np.where((xs <= 5.0) | (xs >= 95.0), 112.0, 102.0)

        poles, spans, _ = build_trolleybus_network_geometry(
            [cor],
            z_sampler=_riverbed_z,
        )
        assert poles == []
        contact_spans = [s for s in spans if s.kind == "contact"]
        assert contact_spans
        for sp in contact_spans:
            assert sp.p0[2] >= 112.0 + 5.0, f"Bridge contact wire dipped: {sp.p0}"
            assert sp.p1[2] >= 112.0 + 5.0, f"Bridge contact wire dipped: {sp.p1}"


class TestExpandedUrbanStreetlightsAndNightContract:
    def test_urban_tertiary_lit_residential_crosswalk_and_budget_cap(self, tmp_path: Path) -> None:
        pts_t = np.array([[0.0, 0.0], [220.0, 0.0]], dtype=np.float64)
        pts_r = np.array([[0.0, 80.0], [220.0, 80.0]], dtype=np.float64)
        seg_t = _make_seg("urb_tert", 801, pts_t, highway="tertiary", role=RoadRole.URBAN_STREET.value, in_settlement=True, lit=None)
        seg_r = _make_seg("lit_res", 802, pts_r, highway="residential", role=RoadRole.RESIDENTIAL.value, in_settlement=True, lit=True, street_name="ул. Пушкина")
        cw = PedestrianCrossingIR("cw_lit", 950, "urb_tert", 110.0, (110.0, 0.0), (1.0, 0.0), 4.0, "uncontrolled", True, False, "1.14.1", ("5.19.1", "5.19.2"), (), _prov())
        ir = RoadNetworkIR(
            segments=(seg_t, seg_r),
            junctions=(),
            crosswalks=(cw,),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        roads = [
            Road(801, "tertiary", pts_t, 8.0, 2, "asphalt", False, False, False, 0, "ул. Смирнова", 60.0, 60, True, "Asphalt", "road_asphalt_2lane"),
            Road(802, "residential", pts_r, 6.5, 2, "asphalt", False, False, False, 0, "ул. Пушкина", 40.0, 45, True, "Asphalt", "road_asphalt_2lane"),
        ]
        elev = np.full((32, 32), 100.0, dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-50.0, origin_y=-50.0, cell_size_m=20.0)
        tree = SceneTree(level_id="lights_lvl")

        counts = add_roadside_props_to_scene(
            tree,
            roads,
            build,
            level_dir=tmp_path,
            network_ir=ir,
            reservation_index=SpatialReservationIndex(),
            batch_chunks=True,
            max_spot_lights=6,
        )
        assert counts["poles"] >= 6
        assert 1 <= counts["spot_lights"] <= 6

        spots = [o for o in tree.objects[ROAD_PROPS_GROUP] if o.get("class") == "SpotLight"]
        assert len(spots) == counts["spot_lights"]
        # Aligned with @sky-night contract #13 prefixes and zero shadow cost
        assert any(s["name"].startswith("rusng_lamp_led_") for s in spots)
        assert any(s["name"].startswith("rusng_lamp_courtyard_") for s in spots)
        for sp in spots:
            assert sp["castShadows"] is False
            assert sp["isEnabled"] is False


class TestGostCrossbuckGeometry:
    @staticmethod
    def _point_in_tri_xz(
        px: float,
        pz: float,
        a: tuple[float, float],
        b: tuple[float, float],
        c: tuple[float, float],
    ) -> bool:
        def _sign(p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]) -> float:
            return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])

        d1 = _sign((px, pz), a, b)
        d2 = _sign((px, pz), b, c)
        d3 = _sign((px, pz), c, a)
        has_neg = (d1 < -1e-6) or (d2 < -1e-6) or (d3 < -1e-6)
        has_pos = (d1 > 1e-6) or (d2 > 1e-6) or (d3 > 1e-6)
        return not (has_neg and has_pos)

    @pytest.mark.parametrize(("code", "exp_w", "exp_h"), [("1.3.1", 1.20, 0.70), ("1.3.2", 1.20, 0.85)])
    def test_crossbuck_specs_x_blades_hollow_midpoints_and_lod1_parity(
        self, code: str, exp_w: float, exp_h: float
    ) -> None:
        from ivanovo2beam.roads.signage import _append_sign_geometry

        spec = GOST_SIGN_CATALOG[code]
        assert spec.shape == "crossbuck"
        assert spec.width_m == pytest.approx(exp_w)
        assert spec.height_m == pytest.approx(exp_h)

        mount_z = 2.0
        l0_p, l0_n, l0_u, l0_t = [], [], [], []
        l1_p, l1_n, l1_u, l1_t = [], [], [], []
        col_p, col_n, col_u, col_t = [], [], [], []
        _append_sign_geometry(
            shape="crossbuck",
            width_m=spec.width_m,
            height_m=spec.height_m,
            mount_z_m=mount_z,
            front_uv_rect=spec.uv_rect,
            steel_uv_rect=(0.0, 0.0, 0.125, 0.125),
            double_post=False,
            lod0_pos=l0_p,
            lod0_nrm=l0_n,
            lod0_uv=l0_u,
            lod0_tris=l0_t,
            lod1_pos=l1_p,
            lod1_nrm=l1_n,
            lod1_uv=l1_u,
            lod1_tris=l1_t,
            col_pos=col_p,
            col_nrm=col_n,
            col_uv=col_u,
            col_tris=col_t,
        )

        # More triangles/verts than a single 4-vert rectangular front/back plate + pole.
        # Pole alone is 12 tris on LOD0 (6-sided) and 8 tris on LOD1 (4-sided).
        # Each 3D crossbuck blade emits 12 tris (front + back + 4 side edges).
        min_blade_tris = 24 if code == "1.3.1" else 48
        assert len(l0_t) >= 12 + min_blade_tris
        assert len(l1_t) >= 8 + min_blade_tris

        # Verify NO front-facing triangle covers the hollow top or bottom midpoint (0, mount_z +/- hh).
        hh = spec.height_m * 0.5
        for label, pos, nrm, tris in (("LOD0", l0_p, l0_n, l0_t), ("LOD1", l1_p, l1_n, l1_t)):
            for i0, i1, i2 in tris:
                if nrm[i0][1] < -0.5 and pos[i0][1] <= -0.040:  # front-facing (-Y) sign face, excluding pole
                    a = (pos[i0][0], pos[i0][2])
                    b = (pos[i1][0], pos[i1][2])
                    c = (pos[i2][0], pos[i2][2])
                    assert not self._point_in_tri_xz(0.0, mount_z + hh, a, b, c), (
                        f"{code} {label} front tri covers hollow top midpoint (0, +{hh})"
                    )
                    assert not self._point_in_tri_xz(0.0, mount_z - hh, a, b, c), (
                        f"{code} {label} front tri covers hollow bottom midpoint (0, -{hh})"
                    )

        # Verify atlas cell has transparent background outside blade strips and crisp white center + red tips.
        base_img, _, _ = build_gost_p4_atlas_images()
        x0 = spec.grid_col * GOST_ATLAS_CELL_PX
        y0 = spec.grid_row * GOST_ATLAS_CELL_PX
        assert base_img.getpixel((x0 + 4, y0 + 4))[3] == 0  # transparent corner (zero white bleed)
        # Blade center is white; blade left/right tips are red.
        mid_px = base_img.getpixel((x0 + 128, y0 + 88))
        tip_l_px = base_img.getpixel((x0 + 32, y0 + 88))
        tip_r_px = base_img.getpixel((x0 + 224, y0 + 88))
        assert mid_px[0] > 230 and mid_px[1] > 230 and mid_px[2] > 230
        assert tip_l_px[0] > 180 and tip_l_px[1] < 80 and tip_l_px[2] < 80
        assert tip_r_px[0] > 180 and tip_r_px[1] < 80 and tip_r_px[2] < 80
        if code == "1.3.2":
            chev_px = base_img.getpixel((x0 + 128, y0 + 192))
            assert chev_px[0] > 180 and chev_px[1] < 80 and chev_px[2] < 80

    def test_crossbuck_1_3_2_has_more_tris_than_1_3_1(self) -> None:
        from ivanovo2beam.roads.signage import _append_sign_geometry

        counts: dict[str, int] = {}
        for code in ("1.3.1", "1.3.2"):
            spec = GOST_SIGN_CATALOG[code]
            l0_p, l0_n, l0_u, l0_t = [], [], [], []
            l1_p, l1_n, l1_u, l1_t = [], [], [], []
            c_p, c_n, c_u, c_t = [], [], [], []
            _append_sign_geometry(
                shape="crossbuck",
                width_m=spec.width_m,
                height_m=spec.height_m,
                mount_z_m=2.0,
                front_uv_rect=spec.uv_rect,
                steel_uv_rect=(0.0, 0.0, 0.125, 0.125),
                double_post=False,
                lod0_pos=l0_p,
                lod0_nrm=l0_n,
                lod0_uv=l0_u,
                lod0_tris=l0_t,
                lod1_pos=l1_p,
                lod1_nrm=l1_n,
                lod1_uv=l1_u,
                lod1_tris=l1_t,
                col_pos=c_p,
                col_nrm=c_n,
                col_uv=c_u,
                col_tris=c_t,
            )
            counts[code] = len(l0_t)
        assert counts["1.3.2"] == counts["1.3.1"] + 24


class TestRusNGRebootPddAndStreetlights:
    def test_crosswalk_spatial_deduplication_within_6m(self) -> None:
        from ivanovo2beam.roads.markings import generate_junction_gost_markings

        pts = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64)
        seg_a = _make_seg("seg_a", 901, pts, highway="primary", role=RoadRole.ARTERIAL.value, lanes_fwd=2, lanes_bwd=2, width_m=14.0, in_settlement=True)
        seg_b = _make_seg("seg_b", 902, pts + np.array([0.0, 1.0]), highway="primary", role=RoadRole.ARTERIAL.value, lanes_fwd=2, lanes_bwd=2, width_m=14.0, in_settlement=True)
        # Identical/overlapping crosswalks (like gost_cw_3146743567 & gost_cw_3146743568)
        cw1 = PedestrianCrossingIR("cw_3146743567", 3146743567, "seg_a", 50.0, (50.0, 0.0), (1.0, 0.0), 4.0, "traffic_signals", True, True, "1.14.1", ("5.19.1", "5.19.2"), (), _prov())
        cw2 = PedestrianCrossingIR("cw_3146743568", 3146743568, "seg_b", 50.0, (50.0, 1.5), (1.0, 0.0), 4.0, "traffic_signals", True, True, "1.14.1", ("5.19.1", "5.19.2"), (), _prov())
        # Distinct crosswalk 25 m further down the road must NOT be dropped
        cw3 = PedestrianCrossingIR("cw_far", 3146743569, "seg_a", 75.0, (75.0, 0.0), (1.0, 0.0), 4.0, "traffic_signals", True, True, "1.14.1", ("5.19.1", "5.19.2"), (), _prov())

        ir = RoadNetworkIR(
            segments=(seg_a, seg_b),
            junctions=(),
            crosswalks=(cw1, cw2, cw3),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        decals = generate_junction_gost_markings(ir, "dedup_lvl")
        cw_names = [d["name"] for d in decals if "gost_cw_" in d["name"]]
        assert len(cw_names) == 2
        assert "gost_cw_3146743567" in cw_names
        assert "gost_cw_3146743568" not in cw_names
        assert "gost_cw_far" in cw_names

    def test_street_archetype_and_dense_streetlights_without_lit_tag(self, tmp_path: Path) -> None:
        from ivanovo2beam.roads.props import (
            DEFAULT_MAX_STREETLIGHT_SPOTS,
            STREETLIGHT_SPOT_SPACING_M,
        )
        from ivanovo2beam.roads.semantics import classify_street_archetype

        assert STREETLIGHT_SPOT_SPACING_M == 36.0
        assert DEFAULT_MAX_STREETLIGHT_SPOTS == 1600

        pts = np.array([[0.0, 0.0], [220.0, 0.0]], dtype=np.float64)
        seg_ave = _make_seg("ave", 910, pts, highway="primary", role=RoadRole.ARTERIAL.value, lanes_fwd=2, lanes_bwd=2, width_m=14.0, in_settlement=True, lit=None)
        seg_art = _make_seg("art", 911, pts, highway="secondary", role=RoadRole.ARTERIAL.value, lanes_fwd=1, lanes_bwd=1, width_m=9.0, in_settlement=True, lit=None)
        seg_col = _make_seg("col", 912, pts, highway="tertiary", role=RoadRole.COLLECTOR.value, lanes_fwd=1, lanes_bwd=1, width_m=8.0, in_settlement=False, lit=None)
        seg_res = _make_seg("res", 913, pts, highway="residential", role=RoadRole.RESIDENTIAL.value, lanes_fwd=1, lanes_bwd=1, width_m=6.0, in_settlement=True, lit=None)
        seg_hwy = _make_seg("hwy", 914, pts, highway="trunk", role=RoadRole.HIGHWAY.value, lanes_fwd=2, lanes_bwd=2, width_m=14.0, in_settlement=False, lit=None)

        assert classify_street_archetype(seg_ave) == "avenue"
        assert classify_street_archetype(seg_art) == "arterial"
        assert classify_street_archetype(seg_col) == "collector"
        assert classify_street_archetype(seg_res) == "residential"
        assert classify_street_archetype(seg_hwy) == "highway"

        ir = RoadNetworkIR(
            segments=(seg_ave,),
            junctions=(),
            crosswalks=(),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        roads = [
            Road(910, "primary", pts, 14.0, 4, "asphalt", False, False, False, 0, "пр. Ленина", 60.0, 80, True, "Asphalt", "road_asphalt_4lane"),
        ]
        elev = np.full((32, 32), 100.0, dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-50.0, origin_y=-50.0, cell_size_m=20.0)
        tree = SceneTree(level_id="ave_lights_lvl")
        counts = add_roadside_props_to_scene(
            tree,
            roads,
            build,
            level_dir=tmp_path,
            network_ir=ir,
            reservation_index=SpatialReservationIndex(),
            batch_chunks=True,
        )
        # On a 220 m avenue (from 22 m to 198 m at 36 m spacing), expect >= 5 lit poles & SpotLights
        assert counts["poles"] >= 5
        assert counts["spot_lights"] >= 5
        spots = [o for o in tree.objects[ROAD_PROPS_GROUP] if o.get("class") == "SpotLight"]
        assert spots[0]["outerAngle"] == 132
        assert spots[0]["range"] == 32

    def test_wire_hung_overhead_span_on_urban_avenue_crosswalk(self) -> None:
        pts = np.array([[0.0, 0.0], [120.0, 0.0]], dtype=np.float64)
        seg = _make_seg(
            "lenina",
            920,
            pts,
            highway="primary",
            role=RoadRole.ARTERIAL.value,
            lanes_fwd=2,
            lanes_bwd=2,
            width_m=14.0,
            in_settlement=True,
        )
        cw = PedestrianCrossingIR(
            "cw_lenina",
            9201,
            "lenina",
            60.0,
            (60.0, 0.0),
            (1.0, 0.0),
            4.0,
            "traffic_signals",
            True,
            True,
            "1.14.1",
            ("5.19.1", "5.19.2"),
            (),
            _prov(),
        )
        ir = RoadNetworkIR(
            segments=(seg,),
            junctions=(),
            crosswalks=(cw,),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        plans = plan_overhead_gantries(ir)
        ws = [p for p in plans if p.kind == "wire_span" and p.category == "crosswalk"]
        assert len(ws) == 1
        assert ws[0].min_sign_bottom_z_m >= OVERHEAD_MIN_CLEARANCE_M
        assert len(ws[0].column_world_xy()) == 2
        for cx, cy in ws[0].column_world_xy():
            assert abs(cy) >= seg.half_width_m + 1.0

    def test_russian_curbs_and_cast_iron_railings_clear_of_carriageway(self) -> None:
        from ivanovo2beam.roads.props import build_avenue_curbs_and_railings

        pts = np.array([[0.0, 0.0], [120.0, 0.0]], dtype=np.float64)
        road = Road(
            930,
            "primary",
            pts,
            14.0,
            4,
            "asphalt",
            False,
            False,
            False,
            0,
            "Шереметевский пр.",
            60.0,
            80,
            True,
            "Asphalt",
            "road_asphalt_4lane",
        )
        cw = PedestrianCrossingIR(
            "cw_gap",
            9301,
            "seg_930",
            25.0,
            (25.0, 0.0),
            (1.0, 0.0),
            4.0,
            "uncontrolled",
            True,
            False,
            "1.14.1",
            ("5.19.1",),
            (),
            _prov(),
        )
        ir = RoadNetworkIR(
            segments=(),
            junctions=(),
            crosswalks=(cw,),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        curbs, railings = build_avenue_curbs_and_railings([road], ir)
        assert len(curbs) >= 20
        assert len(railings) >= 8
        # Alternating black & white curb blocks strictly outside half_width (7.0 m)
        assert any(c.is_white for c in curbs) and any(not c.is_white for c in curbs)
        for c in curbs:
            assert abs(c.xy[1]) >= road.half_width_m + 0.15
            assert math.hypot(c.xy[0] - 25.0, c.xy[1]) >= 4.5
        # Low 0.85 m open-frame cast-iron railings set behind curb
        for r in railings:
            assert r.height_m == pytest.approx(0.85)
            assert r.length_m == pytest.approx(2.0)
            assert r.rail_style == "open_frame_graphite"
            assert abs(r.xy[1]) >= road.half_width_m + 0.45

    def test_topology_inferred_turn_arrows_and_junction_priority(self) -> None:
        from ivanovo2beam.roads.junctions import (
            infer_approach_turn_arrows,
            infer_junction_priority_signs,
        )

        # 4-way unsignalized junction: primary (rank 80) E-W vs secondary (rank 70) N-S
        app_w = JunctionApproachIR("w", 1, True, 270.0, (-1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 2, 2, 14.0, 80, "main")
        app_e = JunctionApproachIR("e", 2, False, 90.0, (1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 2, 2, 14.0, 80, "main")
        app_n = JunctionApproachIR("n", 3, False, 0.0, (0.0, 1.0), RoadRole.COLLECTOR.value, "secondary", 1, 1, 8.0, 70, "yield")
        app_s = JunctionApproachIR("s", 4, False, 180.0, (0.0, -1.0), RoadRole.COLLECTOR.value, "secondary", 1, 1, 8.0, 70, "yield")
        junc = JunctionIR(
            "j_prio",
            940,
            (0.0, 0.0),
            100.0,
            JunctionKind.FOUR_WAY.value,
            (app_w, app_e, app_n, app_s),
            (),
            (),
            (),
            (),
            (),
            (),
            False,
            (),
        )
        arrows_w = infer_approach_turn_arrows(junc, app_w, lanes_in=2)
        assert arrows_w == [("through", "left"), ("through", "right")]
        arrows_w3 = infer_approach_turn_arrows(junc, app_w, lanes_in=3)
        assert arrows_w3 == [("left",), ("through",), ("through", "right")]

        prio = infer_junction_priority_signs(junc)
        assert prio["w"] == "2.1" and prio["e"] == "2.1"
        assert prio["n"] == "2.4" and prio["s"] == "2.4"

    def test_weathered_russian_asphalt_and_concrete_pbr_ranges(self) -> None:
        from ivanovo2beam.beamng.materials import MATERIAL_LIBRARY
        from ivanovo2beam.roads.materials import build_road_materials_json

        road_mats = build_road_materials_json("pbr_test")
        asph_stage = road_mats["road_asphalt_2lane"]["Stages"][0]
        r, g, b, _ = asph_stage["baseColorFactor"]
        assert 0.72 <= r <= 0.88 and 0.72 <= g <= 0.88 and 0.70 <= b <= 0.86
        assert 0.78 <= asph_stage["roughnessFactor"] <= 0.90

        conc_stage = road_mats["road1_concrete"]["Stages"][0]
        cr, cg, cb, _ = conc_stage["baseColorFactor"]
        assert 0.50 <= cr <= 0.68 and 0.50 <= cg <= 0.68 and 0.50 <= cb <= 0.68

        assert 100 <= MATERIAL_LIBRARY["Asphalt"].base_color[0] <= 135
        assert 110 <= MATERIAL_LIBRARY["Asphalt_worn"].base_color[0] <= 145
        assert 100 <= MATERIAL_LIBRARY["Concrete"].base_color[0] <= 130

    def test_phase2b_live_pipeline_wiring(self, tmp_path: Path) -> None:
        from ivanovo2beam.roads.markings import generate_junction_gost_markings

        # 1. add_roadside_props_to_scene writes rusng_curb_rail_chunk_*.dae & 3 PBR materials
        pts_w = np.array([[-100.0, 0.0], [0.0, 0.0]], dtype=np.float64)
        pts_e = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64)
        pts_n = np.array([[0.0, 0.0], [0.0, 80.0]], dtype=np.float64)
        pts_s = np.array([[0.0, -80.0], [0.0, 0.0]], dtype=np.float64)

        seg_w = _make_seg("seg_w", 951, pts_w, highway="primary", role=RoadRole.ARTERIAL.value, lanes_fwd=2, lanes_bwd=2, width_m=14.0, in_settlement=True, start_node=1, end_node=10)
        seg_e = _make_seg("seg_e", 952, pts_e, highway="primary", role=RoadRole.ARTERIAL.value, lanes_fwd=2, lanes_bwd=2, width_m=14.0, in_settlement=True, start_node=10, end_node=2)
        seg_n = _make_seg("seg_n", 953, pts_n, highway="secondary", role=RoadRole.COLLECTOR.value, lanes_fwd=1, lanes_bwd=1, width_m=8.0, in_settlement=True, start_node=10, end_node=3)
        seg_s = _make_seg("seg_s", 954, pts_s, highway="secondary", role=RoadRole.COLLECTOR.value, lanes_fwd=1, lanes_bwd=1, width_m=8.0, in_settlement=True, start_node=4, end_node=10)

        junc = JunctionIR(
            "j_wire",
            10,
            (0.0, 0.0),
            100.0,
            JunctionKind.FOUR_WAY.value,
            (
                JunctionApproachIR("seg_w", 951, True, 270.0, (-1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 2, 2, 14.0, 80, "none"),
                JunctionApproachIR("seg_e", 952, False, 90.0, (1.0, 0.0), RoadRole.ARTERIAL.value, "primary", 2, 2, 14.0, 80, "none"),
                JunctionApproachIR("seg_n", 953, False, 0.0, (0.0, 1.0), RoadRole.COLLECTOR.value, "secondary", 1, 1, 8.0, 70, "none"),
                JunctionApproachIR("seg_s", 954, True, 180.0, (0.0, -1.0), RoadRole.COLLECTOR.value, "secondary", 1, 1, 8.0, 70, "none"),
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
        cw_wire = PedestrianCrossingIR(
            "cw_wire", 951, "seg_w", 30.0, (-70.0, 0.0), (1.0, 0.0), 4.0, "traffic_signals",
            True, True, "1.14.2", ("5.19.1", "5.19.2"), (), _prov(),
        )
        ir = RoadNetworkIR(
            segments=(seg_w, seg_e, seg_n, seg_s),
            junctions=(junc,),
            crosswalks=(cw_wire,),
            bus_stops=(),
            level_crossings=(),
            settlements=(),
            rules=(),
            turn_restrictions=(),
            urban=UrbanExportIR((), (), (), (), (), (), (), SpatialReservationIndex()),
        )
        roads = [
            Road(951, "primary", pts_w, 14.0, 4, "asphalt", False, False, False, 0, "пр. Ленина", 60.0, 80, True, "Asphalt", "road_asphalt_4lane"),
            Road(952, "primary", pts_e, 14.0, 4, "asphalt", False, False, False, 0, "пр. Ленина", 60.0, 80, True, "Asphalt", "road_asphalt_4lane"),
        ]
        elev = np.full((32, 32), 100.0, dtype=np.float64)
        build = SimpleNamespace(elevations=elev, origin_x=-150.0, origin_y=-150.0, cell_size_m=20.0)
        tree = SceneTree(level_id="wire_lvl")
        counts = add_roadside_props_to_scene(
            tree,
            roads,
            build,
            level_dir=tmp_path,
            network_ir=ir,
            reservation_index=SpatialReservationIndex(),
            batch_chunks=True,
        )
        assert counts["curb_railing_chunks"] >= 1
        assert counts["avenue_curbs"] >= 10
        assert counts["pedestrian_railings"] >= 4
        props_dir = tmp_path / "art" / "shapes" / "props"
        dae_files = list(props_dir.glob("rusng_curb_rail_chunk_*.dae"))
        assert dae_files and dae_files[0].stat().st_size > 500
        # Verify Torque3D LOD node hierarchy, identity matrices, nulldetail4 & clean material symbols
        dae_xml = dae_files[0].read_text(encoding="utf-8")
        assert '<unit name="meter" meter="1"/>' in dae_xml
        assert 'id="nulldetail4"' in dae_xml
        assert '<matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>' in dae_xml
        assert "_a40" in dae_xml
        assert "-material" not in dae_xml
        assert 'symbol="rusng_curb_white" target="#rusng_curb_white"' in dae_xml
        assert 'bind_vertex_input semantic="CHANNEL1" input_semantic="TEXCOORD" input_set="0"' in dae_xml
        mats = json.loads((props_dir / "main.materials.json").read_text(encoding="utf-8"))
        assert {"rusng_curb_white", "rusng_curb_black", "rusng_cast_iron_railing"}.issubset(mats.keys())
        cr_objs = [o for o in tree.objects[ROAD_PROPS_GROUP] if "rusng_curb_rail_chunk_" in str(o.get("name", ""))]
        assert cr_objs and all(o.get("collisionType") == "None" for o in cr_objs)

        # 2. generate_junction_gost_markings emits inferred 1.18 arrows without OSM turn:lanes
        decals = generate_junction_gost_markings(ir, "wire_lvl")
        inf_arrows = [d for d in decals if "gost_inf_arrow_" in d["name"]]
        assert len(inf_arrows) >= 2

        # 3. plan_gost_signage emits inferred 2.1/2.4 priority signs on unsignalized junction with control="none"
        plans = plan_gost_signage(ir)
        prio_codes = {p.gost_code for p in plans if p.category == "priority" and p.sign_id.startswith("inf_prio")}
        assert prio_codes == {"2.1", "2.4"}
