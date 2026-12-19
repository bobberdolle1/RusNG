"""Offline unit tests for RusNG seamless streaming prototype modules."""

from __future__ import annotations

import json
import math

import pytest

from ivanovo2beam.gis.projection import BBox
from ivanovo2beam.sectors.grid import SectorGrid, SectorId
from ivanovo2beam.streaming import (
    DEFAULT_ORIGIN_LON_LAT,
    DEFAULT_REBASE_THRESHOLD_M,
    IVANOVO_OBLAST_BBOX,
    FloatingOrigin,
    LodTier,
    OriginAnchor,
    PrefetchConfig,
    SectorAssetRecord,
    SectorLRUCache,
    SectorManifest,
    SectorState,
    VehicleState,
    build_sector_manifest,
    float32_ulp,
    make_ivanovo_projection,
    plan_prefetch,
    quat_angular_error_rad,
    quat_from_axis_angle,
    quat_multiply,
    quat_normalize,
    quat_rotate_vec3,
)


class TestFloatingOriginPrecision:
    def test_float32_ulp_matches_engine_limits_reference(self) -> None:
        # Matches beamng_engine_limits.md §C18 (vec3 precision unittest at y=133007.133)
        assert float32_ulp(133_007.133) == pytest.approx(0.015625, rel=0.0, abs=1e-12)
        assert float32_ulp(1_000.0) == pytest.approx(math.ldexp(1.0, -14), abs=1e-12)
        assert float32_ulp(8_000.0) == pytest.approx(math.ldexp(1.0, -11), abs=1e-12)
        assert float32_ulp(10_000.0) == pytest.approx(math.ldexp(1.0, -10), abs=1e-12)
        assert float32_ulp(50_000.0) == pytest.approx(math.ldexp(1.0, -8), abs=1e-12)
        assert float32_ulp(100_000.0) == pytest.approx(math.ldexp(1.0, -7), abs=1e-12)
        assert float32_ulp(220_000.0) == pytest.approx(0.015625, abs=1e-12)
        assert float32_ulp(0.0) > 0.0

    def test_round_trip_precision_float64_and_float32_safe_bubble(self) -> None:
        fo = FloatingOrigin(
            initial_anchor=OriginAnchor(anchor_x=120_000.0, anchor_y=-65_000.0, anchor_z=0.0),
            threshold_m=DEFAULT_REBASE_THRESHOLD_M,
        )
        world_pos = (123_456.789123, -61_234.567891, 118.4321)
        local = fo.world_to_local(world_pos)
        recovered = fo.local_to_world(local)
        for a, b in zip(world_pos, recovered, strict=True):
            assert a == pytest.approx(b, abs=1e-9)

        assert fo.is_float32_safe(local, max_ulp_m=0.0005)
        f32_local = fo.world_to_local_f32(world_pos)
        f32_world = fo.local_to_world(f32_local)
        max_err = max(abs(a - b) for a, b in zip(world_pos, f32_world, strict=True))
        # Inside 8 km bubble, binary32 quantization error stays strictly < 0.25 mm
        assert max_err < 0.00025

        # Contrast with raw un-rebased 220 km edge coordinates (> 3 mm half-ULP error)
        far_pos = (133_007.133, 0.0, 0.0)
        unshifted_fo = FloatingOrigin()
        far_f32 = unshifted_fo.world_to_local_f32(far_pos)
        assert abs(far_f32[0] - far_pos[0]) > 0.005

    def test_threshold_trigger_behavior(self) -> None:
        fo = FloatingOrigin(threshold_m=8_000.0)
        assert not fo.needs_rebase((7_999.9, 0.0, 0.0))
        assert fo.compute_shift((7_999.9, 0.0, 0.0)) is None
        assert fo.needs_rebase((8_000.0, 0.0, 0.0))
        assert fo.needs_rebase((6_000.0, 6_000.0, 0.0))  # hypot = 8485.3 m
        shift = fo.compute_shift((8_000.0, 0.0, 120.0))
        assert shift is not None
        assert shift.epoch == 1
        assert shift.new_anchor.anchor_x == pytest.approx(8_000.0)
        assert shift.new_anchor.anchor_y == pytest.approx(0.0)
        assert shift.new_anchor.anchor_z == pytest.approx(0.0)  # include_z defaults False

    def test_lattice_snapping_aligns_to_terrain_grid(self) -> None:
        fo = FloatingOrigin(threshold_m=8_000.0, snap_grid_m=4.0)
        shift = fo.compute_shift((8_002.7, -1_235.3, 105.0))
        assert shift is not None
        assert shift.new_anchor.anchor_x % 4.0 == pytest.approx(0.0)
        assert shift.new_anchor.anchor_y % 4.0 == pytest.approx(0.0)
        assert shift.new_anchor.anchor_x == pytest.approx(8_004.0)
        assert shift.new_anchor.anchor_y == pytest.approx(-1_236.0)

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="threshold_m"):
            FloatingOrigin(threshold_m=0.0)
        with pytest.raises(ValueError, match="threshold_m"):
            FloatingOrigin(threshold_m=math.nan)
        with pytest.raises(ValueError, match="snap_grid_m"):
            FloatingOrigin(snap_grid_m=-2.0)
        with pytest.raises(ValueError, match="zero-length"):
            quat_normalize((0.0, 0.0, 0.0, 0.0))


class TestVehicleAndCameraRebase:
    def test_vehicle_state_preserved_under_translation_rebase(self) -> None:
        fo = FloatingOrigin(threshold_m=8_000.0, snap_grid_m=4.0)
        heading_q = quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(37.0))
        player = VehicleState(
            vehicle_id="player_etk800",
            position=(8_120.5, 4_015.25, 112.8),
            velocity=(24.5, 18.2, -0.3),
            orientation=heading_q,
            angular_velocity=(0.01, -0.02, 0.15),
            fuel=0.63,
            damage=42.5,
            is_player=True,
        )
        traffic = VehicleState(
            vehicle_id="ai_lada_01",
            position=(8_250.0, 4_100.0, 113.1),
            velocity=(-15.0, -10.5, 0.0),
            orientation=quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(-143.0)),
            fuel=0.81,
            damage=0.0,
            is_player=False,
        )
        cam_pos = (8_112.0, 4_009.0, 115.2)
        world_player_before = fo.local_to_world(player.position)
        world_traffic_before = fo.local_to_world(traffic.position)
        world_cam_before = fo.local_to_world(cam_pos)

        result = fo.rebase(
            player.position,
            vehicles=[player, traffic],
            camera_position=cam_pos,
            camera_orientation=heading_q,
        )
        assert result is not None
        assert fo.epoch == 1
        p_after, t_after = result.vehicle_states

        # World positions remain invariant across shift
        assert fo.local_to_world(p_after.position) == pytest.approx(world_player_before, abs=1e-9)
        assert fo.local_to_world(t_after.position) == pytest.approx(world_traffic_before, abs=1e-9)
        assert result.camera_position is not None
        assert fo.local_to_world(result.camera_position) == pytest.approx(world_cam_before, abs=1e-9)

        # Velocities, angular velocity, orientation, fuel, and damage are preserved verbatim
        assert p_after.velocity == pytest.approx(player.velocity, abs=1e-12)
        assert p_after.angular_velocity == pytest.approx(player.angular_velocity, abs=1e-12)
        assert quat_angular_error_rad(p_after.orientation, player.orientation) < 1e-12
        assert p_after.fuel == pytest.approx(0.63)
        assert p_after.damage == pytest.approx(42.5)
        assert p_after.is_player is True
        assert t_after.velocity == pytest.approx(traffic.velocity, abs=1e-12)
        assert t_after.fuel == pytest.approx(0.81)
        assert t_after.damage == pytest.approx(0.0)
        assert t_after.is_player is False

        # Local radius near zero & JSON payload serializable
        assert result.max_local_radius_after_m < 200.0
        assert result.max_f32_ulp_after_m < 0.0001
        payload = result.to_payload()
        encoded = json.dumps(payload)
        decoded = json.loads(encoded)
        assert decoded["vehicles"][0]["physics_reset"] is False
        assert decoded["vehicles"][0]["id"] == "player_etk800"

    def test_non_identity_rotation_rebase_composes_vectors_and_quaternions(self) -> None:
        fo = FloatingOrigin(threshold_m=8_000.0)
        # Small Earth-curvature-style tilt rotation around Y axis (e.g. ~0.07 deg at 8 km)
        q_shift = quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(0.07))
        q_veh = quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(45.0))
        veh = VehicleState(
            vehicle_id="v1",
            position=(8_000.0, 0.0, 10.0),
            velocity=(30.0, 0.0, 0.0),
            orientation=q_veh,
        )
        res = fo.rebase(veh.position, vehicles=[veh], rotation=q_shift)
        assert res is not None
        v_after = res.vehicle_states[0]
        expected_vel = quat_rotate_vec3(q_shift, veh.velocity)
        expected_q = quat_normalize(quat_multiply(q_shift, q_veh))
        assert v_after.velocity == pytest.approx(expected_vel, abs=1e-12)
        assert quat_angular_error_rad(v_after.orientation, expected_q) < 1e-12

    def test_multi_epoch_220km_drive_zero_drift(self) -> None:
        fo = FloatingOrigin(threshold_m=8_000.0, snap_grid_m=4.0)
        true_world = [0.0, 0.0, 110.0]
        step_x = 1_000.0
        rebase_count = 0
        for _ in range(220):
            true_world[0] += step_x
            local = fo.world_to_local((true_world[0], true_world[1], true_world[2]))
            res = fo.rebase(local)
            if res is not None:
                rebase_count += 1
                local_after = fo.world_to_local((true_world[0], true_world[1], true_world[2]))
                assert math.hypot(local_after[0], local_after[1]) < 4.0
        assert rebase_count == 27  # 220 km / 8 km = 27.5 shifts
        final_local = fo.world_to_local((true_world[0], true_world[1], true_world[2]))
        recovered = fo.local_to_world(final_local)
        assert recovered == pytest.approx(tuple(true_world), abs=1e-9)
        assert fo.is_float32_safe(final_local, max_ulp_m=0.0005)


class TestSectorManifestAndAdjacency:
    def test_shared_projection_and_deterministic_json_roundtrip(self) -> None:
        proj = make_ivanovo_projection()
        assert (proj.origin_lon, proj.origin_lat) == DEFAULT_ORIGIN_LON_LAT
        grid = SectorGrid(size_m=4_000.0)
        ids = [SectorId(ix, iy) for iy in range(-1, 2) for ix in range(-1, 2)]
        manifest_a = build_sector_manifest(ids, grid=grid, projection=proj)
        manifest_b = build_sector_manifest(reversed(ids), grid=grid, projection=proj)
        raw_json = manifest_a.to_json()
        assert raw_json == manifest_b.to_json()

        loaded = SectorManifest.from_dict(json.loads(raw_json))
        assert loaded.to_json() == raw_json
        assert len(loaded) == 9
        assert loaded.total_disk_bytes() == 9 * manifest_a[SectorId(0, 0)].total_disk_bytes

    def test_adjacency_and_bbox_lookup(self) -> None:
        proj = make_ivanovo_projection()
        grid = SectorGrid(size_m=4_000.0)
        ids = [SectorId(ix, iy) for iy in range(0, 3) for ix in range(0, 3)]
        manifest = build_sector_manifest(ids, grid=grid, projection=proj)

        center = SectorId(1, 1)
        assert manifest.neighbors_4(center) == (
            SectorId(0, 1),
            SectorId(1, 0),
            SectorId(1, 2),
            SectorId(2, 1),
        )
        assert len(manifest.neighbors_8(center)) == 8
        assert len(manifest.neighbors_4(SectorId(0, 0))) == 2
        graph = manifest.adjacency_graph(include_diagonals=False)
        assert str(SectorId(1, 1)) in graph[str(SectorId(0, 1))]
        assert str(SectorId(0, 1)) in graph[str(SectorId(1, 1))]

        # Golden sector lies inside the Ivanovo Oblast bbox
        small_bbox = BBox(west=41.09, south=56.90, east=41.15, north=56.93)
        assert IVANOVO_OBLAST_BBOX.contains(*small_bbox.center)
        wide_manifest = build_sector_manifest(
            grid.sectors_in_bounds(-4_000.0, -20_000.0, 24_000.0, 4_000.0),
            grid=grid,
            projection=proj,
        )
        hits = wide_manifest.sectors_for_bbox(small_bbox, proj)
        assert len(hits) >= 1

    def test_rejects_mismatched_record_bounds(self) -> None:
        proj = make_ivanovo_projection()
        grid = SectorGrid(size_m=4_000.0)
        manifest = SectorManifest(
            region_id="ivanovo_oblast",
            grid=grid,
            proj_string=proj.proj_string,
            origin_lon=proj.origin_lon,
            origin_lat=proj.origin_lat,
        )
        bad_record = SectorAssetRecord(
            sector_id=SectorId(0, 0),
            bounds=grid.bounds_of(SectorId(1, 0)),
            center_lon_lat=DEFAULT_ORIGIN_LON_LAT,
            disk_path="bad.rusng_sector",
            sha256="0" * 64,
            terrain_bytes=10,
            geometry_bytes=10,
            vegetation_bytes=10,
            navgraph_bytes=10,
            estimated_ram_bytes=100,
        )
        with pytest.raises(ValueError, match="do not match grid bounds"):
            manifest.add(bad_record)


class TestVelocityPrefetchPlanner:
    def _grid_manifest(self, size_m: float = 1_000.0, half: int = 6) -> SectorManifest:
        grid = SectorGrid(size_m=size_m)
        ids = [SectorId(ix, iy) for iy in range(-half, half + 1) for ix in range(-half, half + 1)]
        return build_sector_manifest(ids, grid=grid)

    def test_eastbound_velocity_prioritizes_east_sectors_ahead_of_west(self) -> None:
        manifest = self._grid_manifest(size_m=1_000.0, half=6)
        cfg = PrefetchConfig(
            active_radius_sectors=1,
            r1_radius_sectors=2,
            r2_radius_sectors=4,
            r3_radius_sectors=6,
            prefetch_horizon_s=60.0,
            max_lookahead_m=4_500.0,
        )
        plan = plan_prefetch(manifest, (500.0, 500.0), velocity_xy=(35.0, 0.0), config=cfg)
        assert plan.center_sector == SectorId(0, 0)
        assert plan.prefetch_ordered[0] == SectorId(0, 0)
        assert plan.lookahead_distance_m == pytest.approx(2_100.0)

        idx = {sid: i for i, sid in enumerate(plan.prefetch_ordered)}
        assert idx[SectorId(1, 0)] < idx[SectorId(-1, 0)]
        assert idx[SectorId(2, 0)] < idx[SectorId(-1, 0)]
        assert plan.ring_assignments[SectorId(0, 0)] == LodTier.R0_PHYSICS
        assert plan.ring_assignments[SectorId(2, 0)] == LodTier.R1_NEAR_VISUAL
        assert plan.ring_assignments[SectorId(4, 0)] == LodTier.R2_MID_VISUAL
        assert plan.ring_assignments[SectorId(6, 0)] == LodTier.R3_HORIZON

    def test_northeast_velocity_prioritizes_diagonal_cone(self) -> None:
        manifest = self._grid_manifest(size_m=1_000.0, half=6)
        cfg = PrefetchConfig(prefetch_horizon_s=80.0, max_lookahead_m=5_000.0)
        plan = plan_prefetch(manifest, (500.0, 500.0), velocity_xy=(30.0, 30.0), config=cfg)
        idx = {sid: i for i, sid in enumerate(plan.prefetch_ordered)}
        assert idx[SectorId(1, 1)] < idx[SectorId(-1, -1)]
        assert idx[SectorId(2, 2)] < idx[SectorId(-1, 0)]

    def test_stationary_falls_back_to_radial_order_and_marks_unload_candidates(self) -> None:
        manifest = self._grid_manifest(size_m=1_000.0, half=6)
        cfg = PrefetchConfig(
            active_radius_sectors=1,
            r1_radius_sectors=2,
            r2_radius_sectors=3,
            r3_radius_sectors=4,
            keep_radius_sectors=2,
        )
        loaded = [SectorId(0, 0), SectorId(1, 0), SectorId(-4, 0), SectorId(0, 5)]
        plan = plan_prefetch(
            manifest,
            (500.0, 500.0),
            velocity_xy=(0.5, 0.0),
            config=cfg,
            loaded_sectors=loaded,
        )
        assert plan.lookahead_distance_m == 0.0
        assert plan.unload_candidates == (SectorId(-4, 0), SectorId(0, 5))


class TestSectorLRUCache:
    def test_lru_eviction_order_and_touch_refresh(self) -> None:
        grid = SectorGrid(size_m=1_000.0)
        manifest = build_sector_manifest(
            [SectorId(i, 0) for i in range(5)],
            grid=grid,
            default_ram_bytes=100,
        )
        cache = SectorLRUCache(budget_bytes=300)
        cache.load(manifest[SectorId(0, 0)])
        cache.load(manifest[SectorId(1, 0)])
        cache.load(manifest[SectorId(2, 0)])
        assert cache.used_bytes == 300

        # Touch sector 0 so sector 1 becomes LRU
        assert cache.touch(SectorId(0, 0)) is True
        res = cache.load(manifest[SectorId(3, 0)])
        assert res.evicted == (SectorId(1, 0),)
        assert SectorId(0, 0) in cache
        assert SectorId(1, 0) not in cache
        assert SectorId(3, 0) in cache
        assert cache.used_bytes == 300
        assert cache.peak_bytes == 300
        assert cache.evictions == 1
        assert cache.hits == 1
        assert cache.misses == 4

    def test_pinned_sectors_are_never_evicted(self) -> None:
        grid = SectorGrid(size_m=1_000.0)
        manifest = build_sector_manifest(
            [SectorId(i, 0) for i in range(4)],
            grid=grid,
            default_ram_bytes=100,
        )
        cache = SectorLRUCache(budget_bytes=200)
        cache.load(manifest[SectorId(0, 0)], pinned=True)
        cache.load(manifest[SectorId(1, 0)], pinned=False)
        res = cache.load(manifest[SectorId(2, 0)], pinned=True)
        assert res.evicted == (SectorId(1, 0),)
        assert cache.state_of(SectorId(0, 0)) == SectorState.PINNED
        assert cache.state_of(SectorId(2, 0)) == SectorState.PINNED
        assert cache.unload(SectorId(0, 0)) is False

        # Loading a 3rd pinned sector over a 2-sector budget reports over_budget without dropping pins
        res_over = cache.load(manifest[SectorId(3, 0)], pinned=True)
        assert res_over.evicted == ()
        assert res_over.over_budget is True
        assert cache.used_bytes == 300


class TestTwoAdjacentSectorHandoff:
    def test_drive_across_two_adjacent_4km_sectors_with_prefetch_lru_and_rebase(self) -> None:
        """Simulate driving east across sector_x0000_y0000 -> sector_x0001_y0000.

        Verifies:
        1. Sector B is prefetched *before* crossing the boundary (zero unloaded gap).
        2. Crossing hands off pins seamlessly without exceeding the 2-sector RAM budget.
        3. Departed Sector A is evicted cleanly once far enough past the boundary.
        4. Floating-origin rebase triggers cleanly at 8 km threshold with intact state.
        """
        grid = SectorGrid(size_m=4_000.0)
        ids = [SectorId(0, 0), SectorId(1, 0), SectorId(2, 0)]
        ram_per_sector = 512 * 1024 * 1024  # 512 MiB
        manifest = build_sector_manifest(
            ids,
            grid=grid,
            default_ram_bytes=ram_per_sector,
        )
        # Budget fits exactly 2 sectors at once (1 GiB).
        cache = SectorLRUCache(budget_bytes=2 * ram_per_sector)
        origin = FloatingOrigin(threshold_m=8_000.0, snap_grid_m=4.0)
        cfg = PrefetchConfig(
            active_radius_sectors=0,
            r1_radius_sectors=1,
            r2_radius_sectors=2,
            r3_radius_sectors=3,
            prefetch_horizon_s=25.0,
            max_lookahead_m=4_000.0,
            keep_radius_sectors=0,
        )

        # Start at x = 3,400 m in sector_x0000_y0000 driving east at 30 m/s (108 km/h).
        player_world = (3_400.0, 2_000.0, 110.0)
        vel = (30.0, 0.0, 0.0)
        heading = quat_from_axis_angle((0.0, 0.0, 1.0), 0.0)
        # Verify initial pose starts cleanly inside Sector 0 with valid local coords.
        assert origin.world_to_local(player_world) == player_world

        # Phase 1: Inside Sector 0, approaching seam (600 m out, 20 s horizon -> 750 m lookahead).
        sec_0 = SectorId(0, 0)
        sec_1 = SectorId(1, 0)
        sec_2 = SectorId(2, 0)
        cache.load(manifest[sec_0], pinned=True)
        plan_approach = plan_prefetch(
            manifest,
            (player_world[0], player_world[1]),
            (vel[0], vel[1]),
            config=cfg,
            loaded_sectors=cache.resident_ids(),
        )
        assert sec_1 in plan_approach.prefetch_ordered
        prefetch_res = cache.load(manifest[sec_1], pinned=False)
        assert not prefetch_res.over_budget
        assert sec_0 in cache and sec_1 in cache

        # Phase 2: Cross seam into Sector 1 (x = 4,050 m) — Sector 1 is ALREADY resident!
        cross_world = (4_050.0, 2_000.0, 110.0)
        assert grid.sector_of(cross_world[0], cross_world[1]) == sec_1
        assert sec_1 in cache  # zero unloaded gap at crossing!
        plan_cross = plan_prefetch(
            manifest,
            (cross_world[0], cross_world[1]),
            (vel[0], vel[1]),
            config=cfg,
            loaded_sectors=cache.resident_ids(),
        )
        handoff_1 = cache.handoff(manifest, sec_0, sec_1, plan_cross, load_ordered_limit=1)
        assert not handoff_1.over_budget
        assert handoff_1.pinned == (sec_1,)
        assert sec_1 in handoff_1.resident
        assert cache.used_bytes <= cache.budget_bytes

        # Phase 3: Advance to x = 8,200 m (Sector 2): trigger floating-origin rebase + evict Sector 0.
        far_world = (8_200.0, 2_000.0, 110.0)
        assert grid.sector_of(far_world[0], far_world[1]) == sec_2
        player_far = VehicleState(
            vehicle_id="player",
            position=origin.world_to_local(far_world),
            velocity=vel,
            orientation=heading,
            fuel=0.69,
            damage=0.0,
            is_player=True,
        )
        plan_2 = plan_prefetch(
            manifest,
            (far_world[0], far_world[1]),
            (vel[0], vel[1]),
            config=cfg,
            loaded_sectors=cache.resident_ids(),
        )
        handoff_2 = cache.handoff(manifest, sec_1, sec_2, plan_2, load_ordered_limit=1)
        assert sec_0 not in handoff_2.resident
        assert sec_2 in handoff_2.pinned
        assert not handoff_2.over_budget
        assert cache.used_bytes <= cache.budget_bytes
        assert cache.peak_bytes <= cache.budget_bytes

        rebase_res = origin.rebase(player_far.position, vehicles=[player_far])
        assert rebase_res is not None
        assert origin.epoch == 1
        p_rebased = rebase_res.vehicle_states[0]
        assert origin.local_to_world(p_rebased.position) == pytest.approx(far_world, abs=1e-9)
        assert p_rebased.velocity == pytest.approx(vel, abs=1e-12)
        assert p_rebased.fuel == pytest.approx(0.69)
        assert p_rebased.damage == pytest.approx(0.0)
        assert rebase_res.max_f32_ulp_after_m < 0.0005
