"""Floating-origin rebase calculator for seamless large-world BeamNG streaming.

Why this module exists
----------------------
BeamNG.drive exposes world positions as 32-bit floats (verified in
``docs/research/beamng_engine_limits.md`` §C18 via ``lua/console/unittests.lua``:
at ``y = 133007.133``, one binary32 ULP is ``2^-23 * 2^17 = 0.015625 m``).
Across the ~220 x 145 km Ivanovo Oblast, raw world coordinates degrade to
~15.6 mm representational precision near the regional edge.

Following the anchor-space pattern documented by ``TecnaGamer/BeamNG.Earth``
— adapted from global ECEF/ENU to RusNG's single flat conformal Transverse
Mercator plane — this module keeps authoritative positions in ``float64`` and
periodically rebases the local BeamNG coordinate frame so every active object,
vehicle, and camera stays inside a ``float32``-safe bubble (default radius
``8,000 m``, worst-case binary32 ULP ``0.488 mm``).

On a flat projected regional plane, an origin shift is a pure translation
(identity rotation), avoiding artificial gravity-tilt adjustments required on a
curved globe. The quaternion transform interface is still supported so future
curvature-aware experiments can pass a non-identity ``rotation`` cleanly.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]  # (w, x, y, z)

IDENTITY_QUAT: Quat = (1.0, 0.0, 0.0, 0.0)

#: Default horizontal rebase threshold in metres (matches BeamNG.Earth's 8 km
#: anchor-space rebase design; keeps binary32 ULP <= 0.488 mm).
DEFAULT_REBASE_THRESHOLD_M: float = 8_000.0

#: Smallest normal IEEE-754 binary32 exponent magnitude (2^-126).
_F32_MIN_NORMAL: float = math.ldexp(1.0, -126)
_F32_SUBNORMAL_ULP: float = math.ldexp(1.0, -149)


def _ensure_finite_vec3(v: Vec3, label: str) -> Vec3:
    if len(v) != 3:
        raise ValueError(f"{label} must have 3 elements, got {len(v)}")
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"{label} must be finite, got {v!r}")
    return (x, y, z)


def _to_f32(value: float) -> float:
    """Round a Python float to IEEE-754 binary32 precision."""
    return float(struct.unpack("<f", struct.pack("<f", float(value)))[0])


def float32_ulp(value: float) -> float:
    """Return the exact IEEE-754 binary32 unit-in-the-last-place at ``value``.

    Args:
        value: Coordinate magnitude in metres.

    Returns:
        Distance in metres between adjacent representable ``float32`` values.
    """
    if not math.isfinite(value):
        raise ValueError(f"value must be finite, got {value!r}")
    mag = abs(float(value))
    if mag < _F32_MIN_NORMAL:
        return _F32_SUBNORMAL_ULP
    exponent = math.floor(math.log2(mag))
    return math.ldexp(1.0, exponent - 23)


def quat_normalize(q: Quat) -> Quat:
    """Return a unit quaternion ``(w, x, y, z)``."""
    w, x, y, z = (float(c) for c in q)
    if not (math.isfinite(w) and math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"quaternion must be finite, got {q!r}")
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 0.0:
        raise ValueError("cannot normalize zero-length quaternion")
    inv = 1.0 / norm
    return (w * inv, x * inv, y * inv, z * inv)


def quat_multiply(a: Quat, b: Quat) -> Quat:
    """Return Hamilton product ``a * b`` for ``(w, x, y, z)`` quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_from_axis_angle(axis: Vec3, angle_rad: float) -> Quat:
    """Build a unit quaternion rotating by ``angle_rad`` around ``axis``."""
    ax, ay, az = _ensure_finite_vec3(axis, "axis")
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm <= 0.0:
        raise ValueError("rotation axis must be non-zero")
    half = 0.5 * float(angle_rad)
    s = math.sin(half) / norm
    return quat_normalize((math.cos(half), ax * s, ay * s, az * s))


def quat_rotate_vec3(q: Quat, v: Vec3) -> Vec3:
    """Rotate 3-vector ``v`` by unit quaternion ``q = (w, x, y, z)``."""
    w, qx, qy, qz = quat_normalize(q)
    vx, vy, vz = _ensure_finite_vec3(v, "vector")
    # t = 2 * cross(q_xyz, v); result = v + w * t + cross(q_xyz, t)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    rx = vx + w * tx + (qy * tz - qz * ty)
    ry = vy + w * ty + (qz * tx - qx * tz)
    rz = vz + w * tz + (qx * ty - qy * tx)
    return (rx, ry, rz)


def quat_angular_error_rad(a: Quat, b: Quat) -> float:
    """Return the shortest unsigned rotation angle in radians between ``a`` and ``b``."""
    aw, ax, ay, az = quat_normalize(a)
    bw, bx, by, bz = quat_normalize(b)
    dot = abs(aw * bw + ax * bx + ay * by + az * bz)
    dot = min(1.0, max(-1.0, dot))
    return 2.0 * math.acos(dot)


def _snap(value: float, grid_m: float) -> float:
    if grid_m <= 0.0:
        return value
    return round(value / grid_m) * grid_m


@dataclass(frozen=True, slots=True)
class OriginAnchor:
    """Authoritative ``float64`` world-plane anchor for the active local frame.

    Attributes:
        anchor_x: World X (metres east of Transverse Mercator origin).
        anchor_y: World Y (metres north of Transverse Mercator origin).
        anchor_z: World Z offset in metres (default ``0.0`` on flat regional plane).
        epoch: Monotonic rebase generation counter.
    """

    anchor_x: float = 0.0
    anchor_y: float = 0.0
    anchor_z: float = 0.0
    epoch: int = 0

    def as_vec3(self) -> Vec3:
        """Return ``(anchor_x, anchor_y, anchor_z)``."""
        return (self.anchor_x, self.anchor_y, self.anchor_z)


@dataclass(frozen=True, slots=True)
class OriginShift:
    """Rigid transform applied atomically when rebasing from one anchor to another.

    Local coordinates transform via::

        p_new = R * (p_old - delta)
        v_new = R * v_old
        q_new = normalize(q_shift * q_old)

    On RusNG's flat Transverse Mercator plane ``R`` is the identity quaternion.
    """

    epoch: int
    prev_anchor: OriginAnchor
    new_anchor: OriginAnchor
    delta: Vec3
    rotation: Quat = IDENTITY_QUAT
    distance_m: float = 0.0

    def to_payload(self) -> dict[str, Any]:
        """Serialize shift parameters as a JSON-safe dictionary for BeamNG Lua."""
        return {
            "epoch": self.epoch,
            "prev_anchor": list(self.prev_anchor.as_vec3()),
            "new_anchor": list(self.new_anchor.as_vec3()),
            "delta": list(self.delta),
            "rotation_wxyz": list(self.rotation),
            "distance_m": self.distance_m,
        }


@dataclass(frozen=True, slots=True)
class VehicleState:
    """Physics/render state of a player or AI traffic vehicle in local coords.

    Attributes:
        vehicle_id: Stable vehicle identifier (BeamNG ``vehId`` string).
        position: Vehicle reference-node position in the current local frame (m).
        velocity: Linear velocity vector (m/s).
        orientation: Unit orientation quaternion ``(w, x, y, z)``.
        angular_velocity: Angular velocity vector (rad/s).
        fuel: Optional fuel level preserved verbatim across rebases.
        damage: Optional accumulated damage preserved verbatim across rebases.
        is_player: Whether this vehicle is the currently focused player vehicle.
    """

    vehicle_id: str
    position: Vec3
    velocity: Vec3 = (0.0, 0.0, 0.0)
    orientation: Quat = IDENTITY_QUAT
    angular_velocity: Vec3 = (0.0, 0.0, 0.0)
    fuel: float | None = None
    damage: float | None = None
    is_player: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _ensure_finite_vec3(self.position, "position"))
        object.__setattr__(self, "velocity", _ensure_finite_vec3(self.velocity, "velocity"))
        object.__setattr__(self, "orientation", quat_normalize(self.orientation))
        object.__setattr__(
            self,
            "angular_velocity",
            _ensure_finite_vec3(self.angular_velocity, "angular_velocity"),
        )


@dataclass(frozen=True, slots=True)
class RebaseResult:
    """Output of an atomic rebase affecting vehicles and camera."""

    shift: OriginShift
    vehicle_states: tuple[VehicleState, ...]
    camera_position: Vec3 | None
    camera_orientation: Quat | None
    max_local_radius_after_m: float
    max_f32_ulp_after_m: float

    def to_payload(self) -> dict[str, Any]:
        """Serialize a Lua-ready rebase command mirroring BeamNG.Earth's cluster shift."""
        return {
            "shift": self.shift.to_payload(),
            "vehicles": [
                {
                    "id": v.vehicle_id,
                    "position": list(v.position),
                    "velocity": list(v.velocity),
                    "orientation_wxyz": list(v.orientation),
                    "angular_velocity": list(v.angular_velocity),
                    "fuel": v.fuel,
                    "damage": v.damage,
                    "is_player": v.is_player,
                    "physics_reset": False,
                }
                for v in self.vehicle_states
            ],
            "camera": (
                None
                if self.camera_position is None
                else {
                    "position": list(self.camera_position),
                    "orientation_wxyz": (
                        list(self.camera_orientation)
                        if self.camera_orientation is not None
                        else list(IDENTITY_QUAT)
                    ),
                }
            ),
            "max_local_radius_after_m": self.max_local_radius_after_m,
            "max_f32_ulp_after_m": self.max_f32_ulp_after_m,
        }


class FloatingOrigin:
    """Manages an authoritative ``float64`` anchor and threshold-based rebasing.

    Args:
        initial_anchor: Starting world-plane anchor (defaults to ``(0, 0, 0)``).
        threshold_m: Horizontal distance from local origin at which a rebase
            triggers. Must be positive and finite.
        snap_grid_m: Optional lattice spacing in metres to snap anchor positions
            onto (e.g. ``4.0`` to align with a ``TerrainBlock`` vertex grid and
            avoid sub-cell heightmap shimmering). ``0.0`` disables snapping.
        include_z: If ``True``, also shift Z during rebases. Defaults to
            ``False`` because Ivanovo Oblast relief (< 200 m) is well within
            sub-millimetre ``float32`` precision vertically.
    """

    def __init__(
        self,
        initial_anchor: OriginAnchor | None = None,
        *,
        threshold_m: float = DEFAULT_REBASE_THRESHOLD_M,
        snap_grid_m: float = 0.0,
        include_z: bool = False,
    ) -> None:
        if not math.isfinite(threshold_m) or threshold_m <= 0.0:
            raise ValueError(f"threshold_m must be positive and finite, got {threshold_m!r}")
        if not math.isfinite(snap_grid_m) or snap_grid_m < 0.0:
            raise ValueError(f"snap_grid_m must be non-negative and finite, got {snap_grid_m!r}")
        self._anchor = initial_anchor if initial_anchor is not None else OriginAnchor()
        self._threshold_m = float(threshold_m)
        self._snap_grid_m = float(snap_grid_m)
        self._include_z = bool(include_z)

    @property
    def anchor(self) -> OriginAnchor:
        """Current authoritative world-plane anchor."""
        return self._anchor

    @property
    def epoch(self) -> int:
        """Current monotonic rebase epoch."""
        return self._anchor.epoch

    @property
    def threshold_m(self) -> float:
        """Rebase trigger radius in metres."""
        return self._threshold_m

    @property
    def snap_grid_m(self) -> float:
        """Lattice snap spacing in metres (``0.0`` if disabled)."""
        return self._snap_grid_m

    def world_to_local(self, world_pos: Vec3) -> Vec3:
        """Convert authoritative ``float64`` world coords to local frame coords."""
        wx, wy, wz = _ensure_finite_vec3(world_pos, "world_pos")
        return (
            wx - self._anchor.anchor_x,
            wy - self._anchor.anchor_y,
            wz - self._anchor.anchor_z,
        )

    def local_to_world(self, local_pos: Vec3) -> Vec3:
        """Convert local frame coords back to authoritative ``float64`` world coords."""
        lx, ly, lz = _ensure_finite_vec3(local_pos, "local_pos")
        return (
            lx + self._anchor.anchor_x,
            ly + self._anchor.anchor_y,
            lz + self._anchor.anchor_z,
        )

    def world_to_local_f32(self, world_pos: Vec3) -> Vec3:
        """Convert world coords to local coords quantized to binary32."""
        lx, ly, lz = self.world_to_local(world_pos)
        return (_to_f32(lx), _to_f32(ly), _to_f32(lz))

    def local_distance_xy(self, local_pos: Vec3) -> float:
        """Return horizontal distance of ``local_pos`` from the local origin."""
        lx, ly, _ = _ensure_finite_vec3(local_pos, "local_pos")
        return math.hypot(lx, ly)

    def is_float32_safe(self, local_pos: Vec3, max_ulp_m: float = 0.001) -> bool:
        """Return whether every axis of ``local_pos`` has binary32 ULP <= ``max_ulp_m``."""
        lx, ly, lz = _ensure_finite_vec3(local_pos, "local_pos")
        return max(float32_ulp(lx), float32_ulp(ly), float32_ulp(lz)) <= max_ulp_m

    def needs_rebase(self, local_pos: Vec3) -> bool:
        """Return ``True`` when ``local_pos`` reaches or exceeds ``threshold_m``."""
        return self.local_distance_xy(local_pos) >= self._threshold_m

    def compute_shift(
        self,
        player_local_pos: Vec3,
        *,
        rotation: Quat = IDENTITY_QUAT,
        force: bool = False,
    ) -> OriginShift | None:
        """Compute the next :class:`OriginShift` if a rebase is needed.

        Does not mutate this :class:`FloatingOrigin`; call :meth:`apply_shift`
        or :meth:`rebase` to commit the anchor change.
        """
        lx, ly, lz = _ensure_finite_vec3(player_local_pos, "player_local_pos")
        dist = math.hypot(lx, ly)
        if not force and dist < self._threshold_m:
            return None

        target_wx = self._anchor.anchor_x + lx
        target_wy = self._anchor.anchor_y + ly
        target_wz = self._anchor.anchor_z + (lz if self._include_z else 0.0)

        new_wx = _snap(target_wx, self._snap_grid_m)
        new_wy = _snap(target_wy, self._snap_grid_m)
        new_wz = _snap(target_wz, self._snap_grid_m) if self._include_z else self._anchor.anchor_z

        delta: Vec3 = (
            new_wx - self._anchor.anchor_x,
            new_wy - self._anchor.anchor_y,
            new_wz - self._anchor.anchor_z,
        )
        new_anchor = OriginAnchor(
            anchor_x=new_wx,
            anchor_y=new_wy,
            anchor_z=new_wz,
            epoch=self._anchor.epoch + 1,
        )
        return OriginShift(
            epoch=new_anchor.epoch,
            prev_anchor=self._anchor,
            new_anchor=new_anchor,
            delta=delta,
            rotation=quat_normalize(rotation),
            distance_m=math.hypot(delta[0], delta[1]),
        )

    def apply_shift(self, shift: OriginShift) -> OriginAnchor:
        """Commit ``shift`` as the active anchor."""
        if shift.prev_anchor != self._anchor:
            raise ValueError(
                f"shift prev_anchor {shift.prev_anchor!r} does not match current anchor {self._anchor!r}"
            )
        self._anchor = shift.new_anchor
        return self._anchor

    @staticmethod
    def transform_position(local_pos: Vec3, shift: OriginShift) -> Vec3:
        """Transform a local position across ``shift``."""
        px, py, pz = _ensure_finite_vec3(local_pos, "local_pos")
        dx, dy, dz = shift.delta
        shifted: Vec3 = (px - dx, py - dy, pz - dz)
        if shift.rotation == IDENTITY_QUAT:
            return shifted
        return quat_rotate_vec3(shift.rotation, shifted)

    @staticmethod
    def transform_vector(vec: Vec3, shift: OriginShift) -> Vec3:
        """Transform a free vector (velocity or angular velocity) across ``shift``."""
        v = _ensure_finite_vec3(vec, "vec")
        if shift.rotation == IDENTITY_QUAT:
            return v
        return quat_rotate_vec3(shift.rotation, v)

    @staticmethod
    def transform_orientation(quat: Quat, shift: OriginShift) -> Quat:
        """Transform a unit orientation quaternion across ``shift``."""
        q = quat_normalize(quat)
        if shift.rotation == IDENTITY_QUAT:
            return q
        return quat_normalize(quat_multiply(shift.rotation, q))

    def transform_vehicle_state(self, state: VehicleState, shift: OriginShift) -> VehicleState:
        """Return a rebased :class:`VehicleState` preserving velocity, fuel, and damage."""
        return VehicleState(
            vehicle_id=state.vehicle_id,
            position=self.transform_position(state.position, shift),
            velocity=self.transform_vector(state.velocity, shift),
            orientation=self.transform_orientation(state.orientation, shift),
            angular_velocity=self.transform_vector(state.angular_velocity, shift),
            fuel=state.fuel,
            damage=state.damage,
            is_player=state.is_player,
        )

    def rebase(
        self,
        player_local_pos: Vec3,
        vehicles: Sequence[VehicleState] = (),
        camera_position: Vec3 | None = None,
        camera_orientation: Quat | None = None,
        *,
        rotation: Quat = IDENTITY_QUAT,
        force: bool = False,
    ) -> RebaseResult | None:
        """Check threshold, advance anchor, and transform all vehicles & camera.

        Returns ``None`` if no rebase is needed and ``force`` is ``False``.
        """
        shift = self.compute_shift(player_local_pos, rotation=rotation, force=force)
        if shift is None:
            return None

        transformed_vehicles = tuple(self.transform_vehicle_state(v, shift) for v in vehicles)
        new_cam_pos = (
            self.transform_position(camera_position, shift)
            if camera_position is not None
            else None
        )
        new_cam_orient = (
            self.transform_orientation(camera_orientation, shift)
            if camera_orientation is not None
            else None
        )

        self.apply_shift(shift)

        radii: list[float] = [self.local_distance_xy(self.transform_position(player_local_pos, shift))]
        ulps: list[float] = []
        for v in transformed_vehicles:
            radii.append(math.hypot(v.position[0], v.position[1]))
            ulps.append(max(float32_ulp(v.position[0]), float32_ulp(v.position[1]), float32_ulp(v.position[2])))
        if new_cam_pos is not None:
            radii.append(math.hypot(new_cam_pos[0], new_cam_pos[1]))
            ulps.append(max(float32_ulp(new_cam_pos[0]), float32_ulp(new_cam_pos[1]), float32_ulp(new_cam_pos[2])))
        if not ulps:
            p_after = self.transform_position(player_local_pos, shift)
            ulps.append(max(float32_ulp(p_after[0]), float32_ulp(p_after[1]), float32_ulp(p_after[2])))

        return RebaseResult(
            shift=shift,
            vehicle_states=transformed_vehicles,
            camera_position=new_cam_pos,
            camera_orientation=new_cam_orient,
            max_local_radius_after_m=max(radii),
            max_f32_ulp_after_m=max(ulps),
        )
